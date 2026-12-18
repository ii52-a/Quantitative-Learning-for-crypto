"""Shared clock and decision service. Neither UI nor model performs matching."""

import json
from copy import deepcopy
from uuid import uuid4

import polars as pl

from quantlab.application import relay
from quantlab.application.account import performance
from quantlab.application.paper import EPS, account, advance, finish, opening, submit
from quantlab.data.bars import MINUTE, aggregate
from quantlab.data.catalog import Snapshot
from quantlab.domain.simulation import Control, Simulation, Step
from quantlab.infrastructure.exposure import overlaps, registry_lock
from quantlab.infrastructure.simulation import append, digest, encode, journal, latest, manifest


def candles(snap, c, clock, period, count):
    left = max(c.start - c.warmup * MINUTE, clock - (count + 1) * period * MINUTE)
    frame = snap.read("1m", left, clock).filter(pl.col("available_at") <= clock)
    if period > 1:
        frame = aggregate(frame, {60: "1h", 240: "4h"}.get(period, f"{period}m"))
    return (
        frame.tail(count)
        .select("open_time", "open", "high", "low", "close", "volume", "available_at")
        .to_dicts()
    )


def observe(snap, c, s):
    s["bars"] = candles(snap, c, s["clock"], s["interval"], s["window"])
    s["account"] = account(c, s)
    s["visible_hash"] = digest(s["bars"])
    return s


def create(root, c: Simulation, channel="cli"):
    snap = Snapshot(root, c.dataset, c.version)
    if c.funding:
        c.funding.check(c.start, c.end, snap.meta["symbol"])
    first = c.start - c.warmup * MINUTE
    frame = snap.read("1m", first, c.end)
    times = frame["open_time"]
    if not (
        frame.height == (c.end - first) // MINUTE
        and times[0] == first
        and times[-1] == c.end - MINUTE
        and (times.diff().drop_nulls() == MINUTE).all()
    ):
        raise ValueError("Require continuous 1m coverage including warmup")
    if not (frame["available_at"] == times + MINUTE).all():
        raise ValueError("Delayed or unavailable minutes cannot be simulated")
    market = {
        k: snap.meta[k] for k in ("source", "symbol", "synthetic", "exchange", "market", "dataset")
    }
    market.update(interval="1m", version=snap.version, start=first, end_exclusive=c.end)
    sid = uuid4().hex
    s = observe(snap, c, opening(c, frame["close"][c.warmup - 1]))
    with registry_lock(root):
        conflicts = list(overlaps(root, market))
        meta = dict(
            id=sid,
            market=market,
            config=c.model_dump(mode="json"),
            channel=channel,
            overlaps=conflicts,
        )
        if c.relay:
            meta["seed"] = relay.seed(root, c)
            relay.attach(snap, c, s, deepcopy(meta["seed"]), False)
        with journal(root, sid, create=True) as db:
            db.execute("INSERT INTO manifest VALUES(?)", (encode(meta),))
            append(db, None, s)
    return view(meta, s)


def marked(state, initial):
    m = state["metrics"]
    return {
        **performance(initial, state["account"]["equity"]),
        "fees": round(m["maker"] + m["taker"], 6),
        "max_drawdown_pct": round(m["max_drawdown_pct"], 6),
        "fills": m["fills"],
    }


def view(meta, state):
    # Exclude other studies and future market metadata from the decision channel.
    market = meta["market"]
    return dict(
        summary=marked(state, meta["config"]["initial"]),
        id=meta["id"],
        symbol=market["symbol"],
        synthetic=market["synthetic"],
        source=market["source"],
        **(
            {"funding_source": meta["config"]["funding"]["source"]}
            if meta["config"].get("funding")
            else {}
        ),
        config={
            k: v
            for k, v in meta["config"].items()
            if k not in ("dataset", "version", "disclosure", "funding")
        },
        **{k: v for k, v in state.items() if k != "_ledger"},
    )


def inspect(root, sid):
    with journal(root, sid) as db:
        return view(manifest(db), latest(db))


def transition(snap, c, s, req, *, blocked=None):
    if req.round != s["round"]:
        raise ValueError("Stale round, inspect again")
    if s["status"] not in ("active", "paused"):
        raise ValueError("Terminal session")
    ledger = relay.detach(c, s, req)
    s.pop("bars")
    s.update(events=[], round=s["round"] + 1)
    if isinstance(req, Control):
        if req.actor != s["owner"] and req.actor != "human":
            raise ValueError("Not the session operator")
        if req.action == "cancel":
            finish(c, s, "cancelled")
        elif req.action == "handover":
            s.update(owner=req.owner, wake="handover")
        elif req.action == "pause" and s["status"] == "active":
            s.update(status="paused", wake="pause")
        elif req.action == "resume" and s["status"] == "paused":
            if s["steps"] >= c.budget:
                raise ValueError("Budget exhausted. Cancel to settle this session.")
            s.update(status="active", wake="resume")
        else:
            raise ValueError("Invalid state transition")
    else:
        if s["status"] != "active" or req.actor != s["owner"]:
            raise ValueError("Check session status and owner")
        if s["steps"] >= c.budget:
            raise ValueError("Decision budget exhausted")
        s.update(
            steps=s["steps"] + 1,
            window=req.window or s["window"],
            interval=req.interval,
            wake="timer" if req.minutes else "consult",
        )
        # An invalid batch cannot partially replace or cancel a resting order.
        candidate = json.loads(encode(s))
        try:
            for action in req.actions:
                submit(c, candidate, action)
        except ValueError as exc:
            s["metrics"]["rejections"] += 1
            s.update(wake="rejected", events=[dict(event="rejected", reason=str(exc))])
            if req.actor == "model":
                s["status"] = "paused"
        else:
            s = candidate
            until = min(c.end, s["clock"] + req.minutes * MINUTE)
            rows = snap.read("1m", s["clock"], until).iter_rows(named=True) if req.minutes else ()
            for row in rows:
                s = advance(c, s, row)
                if s["status"] != "active":
                    break
                if s["events"]:
                    s["wake"] = s["events"][0]["event"]
                    if req.actor == "model" and any(e["event"] == "rejected" for e in s["events"]):
                        s["status"] = "paused"
                    break
        if s["steps"] >= c.budget and s["status"] == "active":
            s.update(status="paused", wake="budget")
    observe(snap, c, s)
    if ledger is not None:
        relay.attach(snap, c, s, ledger, blocked(s["clock"]) if blocked else False)
    return s


def apply(root, sid, req):
    with registry_lock(root), journal(root, sid, write=True) as db:
        meta = manifest(db)
        row = db.execute("SELECT request,state FROM turns WHERE key=?", (req.key,)).fetchone()
        if row:
            if row["request"] != encode(req.model_dump()):
                raise ValueError("Idempotency key conflict")
            return view(meta, json.loads(row["state"]))
        c = Simulation.model_validate(meta["config"])
        s = transition(
            Snapshot(root, c.dataset, c.version),
            c,
            latest(db),
            req,
            blocked=lambda now: relay.contaminated(root, meta, now),
        )
        append(db, req, s)
        return view(meta, s)


def history(root, sid, limit=25, before=None):
    if not 1 <= limit <= 100:
        raise ValueError("Expected limit 1..100")
    with journal(root, sid) as db:
        initial = manifest(db)["config"]["initial"]

        def historical(raw):
            state = json.loads(raw)
            state.pop("_ledger", None)
            state["summary"] = marked(state, initial)
            return state

        return [
            dict(
                request=json.loads(row["request"]),
                state=historical(row["state"]),
            )
            for row in db.execute(
                "SELECT request,state FROM turns WHERE seq < ? ORDER BY seq DESC LIMIT ?",
                (before if before is not None else 2**62, limit),
            )
        ]


def replay(root, sid):
    with journal(root, sid) as db:
        meta = manifest(db)
        c = Simulation.model_validate(meta["config"])
        snap = Snapshot(root, c.dataset, c.version)
        initial = candles(snap, c, c.start, 1, 1)[0]["close"]
        s = observe(snap, c, opening(c, initial))
        if c.relay:
            relay.attach(snap, c, s, deepcopy(meta["seed"]), False)
        previous = meta
        for row in db.execute("SELECT * FROM turns ORDER BY seq"):
            req = json.loads(row["request"])
            if req:
                model = Step if "minutes" in req else Control
                s = transition(
                    snap,
                    c,
                    s,
                    model.model_validate(req),
                    blocked=lambda _now, row=row: json.loads(row["state"])["_ledger"]["blocked"],
                )
            checksum = digest([previous, req, s])
            if checksum != row["checksum"] or encode(s) != row["state"] or row["seq"] != s["round"]:
                raise ValueError(f"Replay mismatch at round {row['seq']}")
            previous = checksum
        return dict(
            id=sid,
            round=s["round"],
            matched=True,
            checksum=previous,
            account=s["account"],
            metrics=s["metrics"],
        )


def closed_trades(timeline):
    """Count transitions to flat, including the close leg of a reversal."""
    qty = 0.0
    trades = 0
    for turn in timeline:
        for event in turn["state"]["events"]:
            if event["event"] != "fill":
                continue
            qty += event["qty"]
            if abs(qty) < EPS:
                qty = 0.0
                trades += 1
    return trades


def report(root, sid):
    with journal(root, sid) as db:
        meta = manifest(db)
        c = Simulation.model_validate(meta["config"])
        s = latest(db)
        m = s["metrics"]
        summary = {**m, **marked(s, c.initial)}
        summary.update(
            exposure_pct=100 * m["held"] / max(1, m["bars"]),
            status=s["status"],
            steps=s["steps"],
        )
        timeline = []
        for row in db.execute("SELECT * FROM turns ORDER BY seq"):
            state = json.loads(row["state"])
            state.pop("bars")
            state.pop("_ledger", None)
            timeline.append(
                dict(request=json.loads(row["request"]), state=state, checksum=row["checksum"])
            )
        summary["trades"] = closed_trades(timeline)
        source = dict(
            type="simulation",
            id=sid,
            title=f"{meta['market']['symbol']} · 历史模拟 · {sid[:8]}",
            channel=meta["channel"],
            symbol=meta["market"]["symbol"],
            interval="1m",
            synthetic=meta["market"]["synthetic"],
        )
        return source, dict(
            **meta,
            summary=summary,
            timeline=timeline,
            assumptions="1m OHLC trade-price proxy, isolated margin, adverse path, simulated fills, "
            + ("historical funding" if c.funding else "UTC 8h fixed funding"),
        )
