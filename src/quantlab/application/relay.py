"""Trust boundary between the model-facing view and the research journal."""

from copy import deepcopy

from quantlab.application.context import facts, record
from quantlab.application.evidence import references, register, update
from quantlab.data.bars import MINUTE
from quantlab.domain.simulation import Simulation, Step
from quantlab.infrastructure.exposure import overlaps, unknown_sources
from quantlab.infrastructure.simulation import journal, latest, manifest


def seed(root, c):
    ledger = dict(
        requests=0, studies={}, generated_allowance=0, show="facts", blocked=False, recent_fills=[]
    )
    if not c.relay.parent:
        return ledger
    from quantlab.application.simulation import replay

    parent = c.relay.parent
    receipt = replay(root, parent)
    with journal(root, parent) as db:
        previous = Simulation.model_validate(manifest(db)["config"])
        state = latest(db)
    if not previous.relay or state["status"] != "completed" or state["clock"] != c.start:
        raise ValueError("Require a completed contiguous relay predecessor")
    settings = {"models", "parent", "access", "token_budget", "max_output_tokens"}
    if (
        c.dataset != previous.dataset
        or c.version != previous.version
        or any(
            getattr(c, k) != getattr(previous, k)
            for k in ("taker", "slippage_bps", "funding_rate", "funding", "filters", "engine")
        )
        or c.relay.model_dump(exclude=settings) != previous.relay.model_dump(exclude=settings)
    ):
        raise ValueError("Incompatible predecessor market, costs or evidence policy")
    old = state["_ledger"]
    ledger.update(
        parent_checksum=receipt["checksum"], studies=old["studies"], blocked=old["blocked"]
    )
    for study in ledger["studies"].values():
        # Separate accounts, no bridging of incomplete research observations.
        study["next_at"] = max(study["next_at"], c.start + 61 * MINUTE)
    return ledger


def lineage(root, meta, *, verify=False):
    from quantlab.application.simulation import replay

    ids = {meta["id"]}
    start = meta["market"]["start"]
    while parent := (meta["config"].get("relay") or {}).get("parent"):
        if parent in ids:
            raise ValueError("Circular session lineage")
        ids.add(parent)
        if verify and replay(root, parent)["checksum"] != meta["seed"]["parent_checksum"]:
            raise ValueError("Predecessor checksum mismatch")
        with journal(root, parent) as db:
            meta = manifest(db)
        start = min(start, meta["market"]["start"])
    return ids, start


def conflicts_for(root, meta, now, *, verify=False):
    sessions, start = lineage(root, meta, verify=verify)
    market = {**meta["market"], "start": start, "end_exclusive": now}
    return (
        x
        for x in overlaps(root, market)
        if x["phase"] != "simulation" or x["study_id"] not in sessions
    )


def contaminated(root, meta, now):
    return bool(unknown_sources(root)) or any(conflicts_for(root, meta, now))


def detach(c, s, req):
    if not c.relay:
        if isinstance(req, Step) and req.inquiry is not None:
            raise ValueError("Relay not enabled")
        return None
    policy = c.relay
    ledger = s.pop("_ledger")
    previous = s.pop("reference")
    # Invalid/timeout replies from the driver are paused as model controls.
    # Reserve their output as well so a retry cannot reset the allowance.
    if req.actor == "model" and (isinstance(req, Step) or req.action == "pause"):
        if req.model not in policy.models:
            raise ValueError("Unregistered model")
        ledger["generated_allowance"] += policy.max_output_tokens
        if ledger["generated_allowance"] > policy.token_budget:
            raise ValueError("Generation allowance exhausted")
    if not isinstance(req, Step):
        return ledger
    inquiry = req.inquiry
    ledger["show"] = inquiry.show if inquiry else "facts"
    if inquiry:
        visible = {x["id"] for x in previous["analogues"] + previous["evidence"]}
        for k in ("market", "account"):
            if k in previous:
                visible.add(previous[k]["id"])
        if any(x.id not in visible for x in inquiry.citations):
            raise ValueError("Citation outside the current observation")
        register(c, ledger, inquiry.probes, s["clock"])
    return ledger


def attach(snap, c, s, ledger, blocked):
    policy = c.relay
    now = s["clock"]
    for event in s["events"]:
        if event["event"] == "fill":
            ledger["recent_fills"].append(
                {k: event[k] for k in ("minute", "qty", "price", "reason", "fee")}
            )
    ledger["recent_fills"] = ledger["recent_fills"][-3:]
    ledger["blocked"] |= blocked
    for study in ledger["studies"].values():
        if study["grade"] == "L5":
            continue
        if ledger["blocked"] or snap.meta["synthetic"]:
            study.update(grade="L5", reason="overlap" if ledger["blocked"] else "synthetic")
        else:
            update(snap, c, study, now)
    remaining = policy.token_budget - ledger["generated_allowance"]
    if s["owner"] == "model" and s["status"] == "active" and remaining < policy.max_output_tokens:
        s.update(status="paused", wake="generation_budget")
    result = dict(
        as_of=now,
        optional=True,
        analogues=[],
        evidence=[],
        remaining=dict(
            output_allowance=remaining,
            decisions=c.budget - s["steps"],
            requests=policy.max_requests - ledger["requests"],
            candidates=policy.max_candidates - len(ledger["studies"]),
        ),
    )
    if policy.access != "plain":
        show = ledger["show"]
        allow = policy.access in ("evidence", "research")
        current, matches = facts(
            snap, c, s, (allow or policy.access == "analogues") and show in ("analogues", "both")
        )
        result.update(
            market=current,
            analogues=matches,
            account=record(
                as_of=now,
                steps=s["steps"],
                equity=s["account"]["equity"],
                peak=s["peak"],
                drawdown_pct=100 * (1 - s["account"]["equity"] / s["peak"]),
                fees=s["metrics"]["maker"] + s["metrics"]["taker"],
                fills=s["metrics"]["fills"],
                held_minutes=s["metrics"]["held"],
                recent_fills=ledger["recent_fills"],
            ),
        )
        if allow and show in ("evidence", "both") and not ledger["blocked"]:
            result["evidence"] = references(ledger, current["last_hour"], now)
    s.update(reference=result, _ledger=ledger)
    return s


def audit(root, sid):
    with journal(root, sid) as db:
        meta = manifest(db)
        s = latest(db)
        if "_ledger" not in s:
            raise ValueError("Require relay session")
        ledger = deepcopy(s["_ledger"])
        for item in ledger["studies"].values():
            item.pop("blocks")
        return dict(
            id=sid,
            market=meta["market"],
            policy=meta["config"]["relay"],
            as_of=s["clock"],
            **ledger,
        )


def evidence_audit(root, sid):
    """Replay the journal, then reconcile evidence with current disclosure history."""
    import json
    from collections import Counter

    from quantlab.application.simulation import replay
    from quantlab.infrastructure.exposure import registry_lock
    from quantlab.infrastructure.simulation import digest

    with registry_lock(root):
        receipt = replay(root, sid)
        with journal(root, sid) as db:
            meta = manifest(db)
            state = latest(db)
            counts = Counter()
            for row in db.execute("SELECT request FROM turns ORDER BY seq"):
                req = json.loads(row[0]) or {}
                inquiry = req.get("inquiry") or {}
                counts.update(x["stance"] for x in inquiry.get("citations", []))
        ledger = state.get("_ledger", {})
        market = {**meta["market"], "end_exclusive": state["clock"]}
        conflicts = list(conflicts_for(root, meta, state["clock"], verify=True))
        unknown = unknown_sources(root)
        blockers = []
        if market["synthetic"]:
            blockers.append("synthetic")
        if conflicts or ledger.get("blocked"):
            blockers.append("overlap")
        if unknown:
            blockers.append("unknown_source")
        if state["status"] != "completed":
            blockers.append("incomplete")
        items = []
        for key, item in sorted(ledger.get("studies", {}).items()):
            if digest(item["spec"]) != key:
                raise ValueError("Evidence definition mismatch")
            eligible = (
                not blockers
                and item["grade"] in {"L3", "L4"}
                and item["available"] <= state["clock"] < item["expires"]
            )
            items.append(
                dict(
                    id=key,
                    eligible=eligible,
                    **{k: v for k, v in item.items() if k not in {"blocks", "regimes"}},
                )
            )
        return dict(
            schema="evidence.audit.v1",
            session=sid,
            market=market,
            checksum=receipt["checksum"],
            as_of=state["clock"],
            costs_hash=digest(
                {
                    k: meta["config"].get(k)
                    for k in (
                        "maker",
                        "taker",
                        "slippage_bps",
                        "funding_rate",
                        "funding",
                        "filters",
                    )
                }
            ),
            blockers=blockers,
            overlaps=conflicts,
            unknown_sources=unknown,
            citations=dict(counts),
            studies=items,
            eligible=sum(x["eligible"] for x in items),
        )
