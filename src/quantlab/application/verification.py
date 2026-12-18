"""Consume an independent market once with the already sealed winner."""

from collections import Counter
from datetime import UTC, datetime

from quantlab.data.catalog import Snapshot
from quantlab.data.service import window
from quantlab.domain.search import SearchPlan, Strategy, digest
from quantlab.infrastructure.exposure import (
    external_results,
    overlaps,
    registry_lock,
    save_external,
    unknown_sources,
    warm_start,
)
from quantlab.infrastructure.search_store import SearchStore

from .backtest import WARMUP
from .directional import execute
from .rules import Signals
from .search import Execution, load


def audit(root, study):
    meta, _, final = load(SearchStore(root, study), limit=0)
    m = meta["market"]
    tests = (
        list(overlaps(root, {**m, "start": m["test_start"]}, study=study))
        if m["test_start"] < m["end_exclusive"]
        else []
    )

    # A later cleanup must never erase contacts recorded when sealing.
    def contact(row):
        phase = "test" if row["phase"] in ("reserved", "sealed") else row["phase"]
        return (
            row["study_id"],
            phase,
            row["start"],
            row["end_exclusive"],
            row.get("dataset"),
            row.get("version"),
        )

    known = {contact(r): r for r in tests}
    for r in (final or {}).get("holdout_overlaps", []):
        if r["phase"] == "sealed" or contact(r) not in known:
            known[contact(r)] = r
    tests = list(known.values())
    development = [
        r
        for r in overlaps(
            root, {**m, "start": warm_start(m), "end_exclusive": m["test_start"]}, study=study
        )
        if r["phase"] in ("external", "reserved", "sealed", "manual")
    ]
    unknown = unknown_sources(root)
    labels = {
        "reserved": "仅预留",
        "sealed": "已封存测试",
        "manual": "手工披露",
        "external": "跨市场测试",
        "development": "训练或验证",
        "experiment": "实验",
        "fill": "映射补全",
        "simulation": "模拟",
    }
    counts = Counter(labels.get(r["phase"], "其他接触") for r in tests + development)
    if unknown:
        counts["未知来源"] = len(unknown)
    if m.get("synthetic"):
        counts["合成行情"] = 1
    return dict(
        unknown_sources=unknown,
        evidence=dict(counts),
        repeated_test=bool(final and any(r["phase"] in ("sealed", "external") for r in tests)),
        independent=bool(
            final and not m.get("synthetic") and not tests and not development and not unknown
        ),
        study_id=study,
        finalized=bool(final),
        holdout_overlaps=tests,
        development_on_holdout=development,
        external=[r for r in external_results(root) if r["study_id"] == study],
    )


def verify(root, study, target, *, channel="cli"):
    meta, _, final = load(SearchStore(root, study), limit=0)
    if not final:
        raise ValueError("Finalize the search before independent verification")
    identity = digest([study, final["trial_id"], target.model_dump()])
    with registry_lock(root):
        for result in external_results(root):
            if result["id"] == identity:
                return result
        snapshot = Snapshot(root, target.dataset, target.version)
        symbol = snapshot.meta["symbol"]
        if symbol == meta["market"]["symbol"]:
            raise ValueError("Cross-market testing requires a different symbol")
        plan = SearchPlan.model_validate(meta["plan"])
        costs = plan.costs
        if costs.risk.funding:
            if not target.funding or target.funding.symbol != symbol:
                raise ValueError(
                    "Historical verification requires the target symbol funding series"
                )
            risk = costs.risk.model_copy(update=dict(funding=target.funding))
            costs = costs.model_copy(update=dict(risk=risk))
        elif target.funding:
            raise ValueError("Sealed study uses fixed funding")
        if target.filters:
            risk = costs.risk.model_copy(update={"filters": target.filters})
            costs = costs.model_copy(update={"risk": risk})
        interval = plan.market.interval
        bars = plan.split.test
        frame = window(snapshot, interval, bars, WARMUP, target.start)
        market = dict(
            **target.model_dump(exclude={"funding", "filters"}),
            symbol=symbol,
            interval=interval,
            source=snapshot.meta["source"],
            synthetic=snapshot.meta["synthetic"],
            end_exclusive=frame["available_at"][-1],
        )
        if unknown_sources(root):
            raise ValueError("Unknown data exposure, cannot certify independence")
        strategy = Strategy.model_validate(final["strategy"])
        higher = sorted(strategy.periods() - {interval})
        conflict = next(overlaps(root, {**market, "start": warm_start(market, higher)}), None)
        if conflict:
            raise ValueError(
                f"Independent window overlaps {conflict['study_id']} ({conflict['phase']})"
            )
        signals = Signals(snapshot, frame, interval, higher)
        spec = Execution(**costs.model_dump(), symbol=symbol, interval=interval)
        trace = {}
        from .directional import Minutes

        tape = Minutes(snapshot, frame.tail(bars))
        summary = execute(
            spec,
            frame.tail(bars),
            signals.events(strategy),
            trace=trace,
            with_metrics=True,
            tape=tape,
            protection=strategy.protection,
        )
        receipt = dict(
            schema_version="quantlab.external.v1",
            id=identity,
            study_id=study,
            plan_id=meta["plan_id"],
            trial_id=final["trial_id"],
            market=market,
            higher=higher,
            warmup=WARMUP,
            costs=costs.model_dump(mode="json"),
            strategy=final["strategy"],
            test=summary.model_dump(),
            cost_sources=dict(
                filters="target" if target.filters else "study",
                fees="study",
                funding="target" if target.funding else "study",
            ),
            ledger=digest(trace["trades"]),
            created_via=channel,
            verified_at=datetime.now(UTC).isoformat(),
        )
        save_external(root, receipt)
        return receipt
