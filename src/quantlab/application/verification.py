"""Consume an independent market once with the already sealed winner."""

from datetime import UTC, datetime

from quantlab.data.catalog import Snapshot
from quantlab.data.service import window
from quantlab.domain.search import SearchPlan, Strategy, digest
from quantlab.infrastructure.exposure import (
    external_results,
    overlaps,
    registry_lock,
    save_external,
)
from quantlab.infrastructure.search_store import SearchStore

from .backtest import WARMUP, execute
from .rules import Signals
from .search import Execution, load


def audit(root, study):
    meta, _, final = load(SearchStore(root, study), limit=0)
    m = meta["market"]
    tests = list(overlaps(root, {**m, "start": m["test_start"]}, study=study))
    development = [
        r
        for r in overlaps(root, {**m, "end_exclusive": m["test_start"]}, study=study)
        if r["phase"] in ("external", "reserved", "sealed")
    ]
    return dict(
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
        interval = plan.market.interval
        bars = plan.split.test
        frame = window(snapshot, interval, bars, WARMUP, target.start)
        market = dict(
            **target.model_dump(),
            symbol=symbol,
            interval=interval,
            source=snapshot.meta["source"],
            synthetic=snapshot.meta["synthetic"],
            end_exclusive=frame["available_at"][-1],
        )
        conflict = next(overlaps(root, market), None)
        if conflict:
            raise ValueError(
                f"Independent window overlaps {conflict['study_id']} ({conflict['phase']})"
            )
        strategy = Strategy.model_validate(final["strategy"])
        higher = sorted(strategy.periods() - {interval})
        signals = Signals(snapshot, frame, interval, higher)
        spec = Execution(**plan.costs.model_dump(), symbol=symbol, interval=interval)
        trace = {}
        from .directional import Minutes

        tape = Minutes(snapshot, frame.tail(bars)) if strategy.direction else None
        summary = execute(spec, frame.tail(bars), signals.events(strategy), trace=trace, tape=tape)
        receipt = dict(
            schema_version="quantlab.external.v1",
            id=identity,
            study_id=study,
            plan_id=meta["plan_id"],
            trial_id=final["trial_id"],
            market=market,
            higher=higher,
            warmup=WARMUP,
            costs=plan.costs.model_dump(),
            strategy=final["strategy"],
            test=summary.model_dump(),
            ledger=digest(trace["trades"]),
            created_via=channel,
            verified_at=datetime.now(UTC).isoformat(),
        )
        save_external(root, receipt)
        return receipt
