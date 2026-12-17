"""Shared service. Each new attempt has a unique ID, even when repeating a scenario."""

import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from uuid import uuid4

from quantlab.domain.experiments import (
    CatalogScenario,
    Experiment,
    MarketScenario,
    Rules,
    Scenario,
    Trial,
)
from quantlab.infrastructure.legacy import prepare, prepare_market
from quantlab.infrastructure.store import TrialStore

logger = logging.getLogger("quantlab.experiments")


class TrialFailed(RuntimeError):
    """A simulation failed after a trial ID was allocated."""


def run(request: Experiment, store: TrialStore, *, should_stop=None) -> Iterator[Trial]:
    if request.parent_trial_id:
        parent = store.get(request.parent_trial_id)
        if parent.study_id != request.study_id:
            raise ValueError("Parent belongs to another study")
        if parent.status != "completed":
            raise ValueError("Parent trial is not complete")

    if request.strategy == "macd.long":
        from quantlab.application.backtest import prepare_batch

        simulate, metadata = prepare_batch(store.path.parent, request)
    elif request.market:
        simulate, metadata = prepare_market(store.path.parent, request.market, request.bars)
    else:
        simulate = prepare(request.bars)
    for params in dict.fromkeys(request.candidates):
        if should_stop and should_stop():
            raise InterruptedError("Experiment cancelled")
        if request.strategy == "macd.long":
            spec = MarketScenario(
                bars=request.bars,
                params=params,
                **metadata,
                **request.model_dump(include=set(Rules.model_fields)),
            )
        elif request.market:
            spec = CatalogScenario(
                strategy=request.strategy, bars=request.bars, params=params, **metadata
            )
        else:
            spec = Scenario(strategy=request.strategy, bars=request.bars, params=params)
        trial = Trial(
            study_id=request.study_id,
            trial_id=uuid4().hex,
            parent_trial_id=request.parent_trial_id,
            origin=request.origin,
            hypothesis=request.hypothesis,
            scenario=spec,
            scenario_id=spec.fingerprint(),
            status="running",
            started_at=datetime.now(UTC),
        )
        store.start(trial)
        context = {"trial_id": trial.trial_id, "study_id": trial.study_id}
        logger.info("trial.started", extra=context)
        try:
            result = simulate(spec)
            if should_stop and should_stop():
                raise InterruptedError("Experiment cancelled")
            terminal = Trial(
                **trial.model_dump(exclude={"status", "completed_at", "summary"}),
                status="completed",
                completed_at=datetime.now(UTC),
                summary=result,
            )
        except (Exception, KeyboardInterrupt) as exc:
            terminal = Trial(
                **trial.model_dump(exclude={"status", "completed_at", "error"}),
                status="failed",
                completed_at=datetime.now(UTC),
                error=type(exc).__name__,
            )
            store.finish(terminal)
            logger.error("trial.failed", extra=context)
            if isinstance(exc, (KeyboardInterrupt, InterruptedError)):
                raise
            raise TrialFailed(f"{trial.trial_id}: {exc}") from exc
        store.finish(terminal)
        logger.info("trial.completed", extra=context)
        yield terminal
