"""Precommitted, local action comparisons, never sent to the trading model."""

import json
from copy import deepcopy

from quantlab.application.context import facts
from quantlab.application.paper import account, advance, submit
from quantlab.data.bars import MINUTE
from quantlab.data.catalog import Snapshot
from quantlab.domain.simulation import Leverage, Order, Protection, Simulation, Step
from quantlab.infrastructure.simulation import journal, latest, manifest


def alternatives(c, before, request, atr):
    actions = request.actions
    yield "as_submitted", actions, 0
    yield "unchanged", [], 0
    if actions:
        yield "wait_1m", actions, 1
        yield "wait_3m", actions, 3
    qty = before["qty"]
    if qty:
        yield (
            "exit_now",
            [Order(op="order", side="sell" if qty > 0 else "buy", qty=abs(qty), reduce_only=True)],
            0,
        )
    sizes = [i for i, a in enumerate(actions) if isinstance(a, Order) and not a.reduce_only]
    leverages = [i for i, a in enumerate(actions) if isinstance(a, Leverage)]
    if len(leverages) <= 1:
        reduced = actions.copy()
        if leverages:
            i = leverages[0]
            value = reduced[i].value
            reduced[i] = Leverage(op="leverage", value=max(1, value // 2))
        else:
            value = before["leverage"]
            reduced.insert(0, Leverage(op="leverage", value=max(1, value // 2)))
        if value > 1:
            yield "half_leverage", reduced, 0
    if len(sizes) == 1:
        index = sizes[0]
        order = actions[index]
        sign = 1 if order.side == "buy" else -1
        price = order.limit or before["price"]

        def change(**fields):
            copy = actions.copy()
            copy[index] = Order.model_validate({**order.model_dump(), **fields})
            return copy

        if order.qty >= 2e-8:
            yield "half_size", change(qty=order.qty / 2), 0
        if order.stop and price != order.stop:
            size = before["account"]["equity"] * 0.01 / abs(price - order.stop)
            if 1e-8 <= size <= 1e10:
                yield "size_at_1pct_stop_risk", change(qty=size), 0
        if not qty and not order.limit and not order.stop and not order.take:
            yield "opposite", change(side="sell" if sign > 0 else "buy"), 0
        if atr and 0 < price - sign * 2 * atr <= 1e12:
            yield "stop_2atr", change(stop=price - sign * 2 * atr), 0
    elif qty and atr and not any(isinstance(a, Protection) for a in actions):
        stop = before["price"] - (1 if qty > 0 else -1) * 2 * atr
        if 0 < stop <= 1e12:
            yield (
                "stop_2atr",
                [*actions, Protection(op="protect", stop=stop, take=before["take"])],
                0,
            )


def simulate(c, before, rows, actions, delay):
    state = deepcopy(before)
    for key in ("bars", "_ledger", "reference"):
        state.pop(key, None)
    initial = before["account"]["equity"]
    first = None
    for i, row in enumerate(rows):
        state["events"] = []
        if i == delay:
            try:
                for action in actions:
                    submit(c, state, action)
            except ValueError as exc:
                return dict(status="infeasible", reason=str(exc))
        state = advance(c, state, row)
        if state["events"] and first is None:
            first = state["clock"]
        if state["status"] != "active":
            break
    m = state["metrics"]
    return dict(
        status=state["status"],
        first_event=first,
        pnl=account(c, state)["equity"] - initial,
        end=state["clock"],
        fills=m["fills"] - before["metrics"]["fills"],
        fees=sum(m[k] - before["metrics"][k] for k in ("maker", "taker")),
        drawdown_increase_pp=m["max_drawdown_pct"] - before["metrics"]["max_drawdown_pct"],
        rejections=m["rejections"] - before["metrics"]["rejections"],
    )


def review(root, sid, offset=0, limit=25):
    if offset < 0 or not 1 <= limit <= 100:
        raise ValueError("Expected offset >= 0, limit 1..100")
    with journal(root, sid) as db:
        meta = manifest(db)
        c = Simulation.model_validate(meta["config"])
        if not c.relay:
            raise ValueError("No preregistered relay policy")
        now = latest(db)["clock"]
        snap = Snapshot(root, c.dataset, c.version)
        result = []
        for row in db.execute(
            """SELECT a.state AS prior,b.request,b.state
            FROM turns b JOIN turns a ON a.seq=b.seq-1
            WHERE json_extract(b.request,'$.minutes') IS NOT NULL
            ORDER BY b.seq LIMIT ? OFFSET ?""",
            (limit, offset),
        ):
            before, after = json.loads(row["prior"]), json.loads(row["state"])
            req = Step.model_validate_json(row["request"])
            start = before["clock"]
            end = start + c.relay.primary_minutes * MINUTE
            item = dict(
                round=req.round,
                start=start,
                outcome_end=end,
                requested_minutes=req.minutes,
                elapsed_minutes=(after["clock"] - start) // MINUTE,
                wake=after["wake"],
                actions=len(req.actions),
                references_shown=len(before["reference"]["evidence"]),
                citations=len(req.inquiry.citations) if req.inquiry else 0,
            )
            result.append(item)
            if req.minutes == 0:
                item["status"] = "consult"
                continue
            if end > now:
                item["status"] = "immature" if end <= c.end else "truncated"
                continue
            current = facts(snap, c, before, False)[0]
            atr = current["last_hour"]["atr_bps"] * before["price"] / 10000
            rows = snap.read("1m", start, end).to_dicts()
            local = c.model_copy(update={"end": end})
            arms = {
                name: simulate(local, before, rows, actions, delay)
                for name, actions, delay in alternatives(c, before, req, atr)
            }
            actual = arms["as_submitted"]
            if "pnl" in actual:
                for comparison in arms.values():
                    if "pnl" in comparison:
                        comparison["delta_vs_submitted"] = comparison["pnl"] - actual["pnl"]
            item.update(status="mature", arms=arms)
        return dict(
            id=sid,
            as_of=now,
            version=c.version,
            policy=c.relay.policy,
            primary_minutes=c.relay.primary_minutes,
            scope="local_static",
            decisions=result,
        )


def arm(root, sid):
    from quantlab.application.simulation import replay

    with journal(root, sid) as db:
        meta = manifest(db)
        c = Simulation.model_validate(meta["config"])
        s = latest(db)
        if not c.relay or s["status"] not in ("completed", "liquidated", "risk_stop"):
            raise ValueError("Require finished relay runs")
        actors = set()
        observed = consultations = abstentions = 0
        for row in db.execute("SELECT request,state FROM turns ORDER BY seq"):
            state = json.loads(row["state"])
            request = json.loads(row["request"])
            if state["reference"]["evidence"]:
                observed += 1
            if request and "minutes" in request:
                actors.add((request["actor"], request["model"]))
                if not request["minutes"]:
                    consultations += 1
                elif not request["actions"]:
                    abstentions += 1
        if len(actors) != 1 or next(iter(actors))[0] != "model":
            raise ValueError("Compare single-model sessions only")
        model = next(iter(actors))[1]
        settings = c.model_dump(exclude={"relay": {"access"}, "disclosure": True})
        m = s["metrics"]
        summary = dict(
            id=sid,
            model=model,
            access=c.relay.access,
            status=s["status"],
            synthetic=meta["market"]["synthetic"],
            net_pnl=s["account"]["equity"] - c.initial,
            max_drawdown_pct=m["max_drawdown_pct"],
            fees=m["maker"] + m["taker"],
            decisions=s["steps"],
            consultations=consultations,
            no_action_steps=abstentions,
            fills=m["fills"],
            reference_views=observed,
            exposure_blocked=s["_ledger"]["blocked"],
            output_allowance_used=s["_ledger"]["generated_allowance"],
            replay_checksum=replay(root, sid)["checksum"],
        )
        return settings, summary


def compare(root, baseline, variant):
    """One matched pair can falsify a claim, never approve an experience."""
    a, base = arm(root, baseline)
    b, trial = arm(root, variant)
    if a != b or base["model"] != trial["model"] or base["access"] == trial["access"]:
        raise ValueError(
            "Require the same market, model, parent, budgets and rules with different access"
        )
    delta = {
        k: trial[k] - base[k]
        for k in (
            "net_pnl",
            "max_drawdown_pct",
            "fees",
            "decisions",
            "fills",
            "no_action_steps",
            "consultations",
            "output_allowance_used",
        )
    }
    return dict(scope="paired_sessions", promotion=False, baseline=base, variant=trial, delta=delta)
