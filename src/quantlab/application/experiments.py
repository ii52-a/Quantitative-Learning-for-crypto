"""Shared service. Each new attempt has a unique ID, even when repeating a scenario."""

import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from uuid import uuid4

from quantlab.application.backtest import prepare_batch
from quantlab.domain.experiments import (
    Experiment,
    IsolatedRisk,
    MarketScenario,
    Rules,
    Trial,
)
from quantlab.infrastructure.activity import Run
from quantlab.infrastructure.store import TrialStore

logger = logging.getLogger("quantlab.experiments")


class TrialFailed(RuntimeError):
    """A simulation failed after a trial ID was allocated."""


def run(
    request: Experiment, store: TrialStore, *, should_stop=None, actor="unknown", channel="cli"
) -> Iterator[Trial]:
    trace = Run(
        store.path.parent,
        store.path,
        request,
        "experiment",
        channel,
        actor,
        store.job_id,
        method=request.strategy,
        workers=1,
        budget=len(set(request.candidates)),
        parent_trial_id=request.parent_trial_id,
        bars=request.bars,
        costs=request.model_dump(include={"fee_rate", "slippage_bps", "leverage", "risk"}),
    )
    with trace.track():
        yield from _batch(request, store, should_stop, trace)


def _batch(request, store, should_stop, trace):
    if request.parent_trial_id:
        parent = store.get(request.parent_trial_id)
        if parent.study_id != request.study_id:
            raise ValueError("Parent belongs to another study")
        if parent.status != "completed":
            raise ValueError("Parent trial is not complete")

    simulate, metadata = prepare_batch(store.path.parent, request)
    trace.pin(
        market={**metadata, "version": metadata["dataset_version"], "higher": request.confirm},
        previous=0,
        target=len(set(request.candidates)),
    )
    for params in dict.fromkeys(request.candidates):
        if should_stop and should_stop():
            raise InterruptedError("Experiment cancelled")
        options = request.model_dump(include=set(Rules.model_fields))
        if request.strategy != "macd.long" or request.risk:
            options.update(risk=request.risk or IsolatedRisk(), execution="isolated_minute_v2")
        spec = MarketScenario(
            strategy=request.strategy,
            bars=request.bars,
            params=params,
            **metadata,
            **options,
        )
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
        store.start(trial, run_id=trace.id)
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
            store.finish(terminal, run_id=trace.id)
            logger.error("trial.failed", extra=context)
            if isinstance(exc, (KeyboardInterrupt, InterruptedError)):
                raise
            raise TrialFailed(f"{trial.trial_id}: {exc}") from exc
        store.finish(terminal, run_id=trace.id)
        logger.info("trial.completed", extra=context)
        yield terminal
