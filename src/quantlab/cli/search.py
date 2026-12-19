"""Machine-readable discovery, planning and execution of P4 studies."""

from pathlib import Path
from typing import Annotated

import typer
import yaml

from quantlab.application.plans import generate, periods
from quantlab.domain.search import SearchPlan
from quantlab.infrastructure.search_store import SearchStore
from quantlab.infrastructure.settings import configure_logging, workspace

from .output import Compact, emit
from .runs import Actor

search = typer.Typer(help="Plan, resume, rank and finalize long, short and reversal strategies.")
Study = Annotated[str, typer.Option("--study")]


def read(path):
    raw = path.read_text(encoding="utf-8")
    from quantlab.application.library import resolve_plan

    plan = (
        SearchPlan.model_validate_json(raw)
        if path.suffix.lower() == ".json"
        else SearchPlan.model_validate(yaml.safe_load(raw))
    )
    return resolve_plan(workspace(), plan)


@search.command()
def plan(
    study: Study,
    symbol: str | None = None,
    dataset: str | None = None,
    interval: str = "1m",
    dataset_version: str | None = None,
    start: Annotated[str | None, typer.Option("--from", help="First decision candle, UTC")] = None,
    direction: Annotated[
        list[str] | None, typer.Option(help="Repeat long|short|both|reverse to search directions")
    ] = None,
    funding_rate: float = 0,
    maintenance: float = 0.005,
    liquidation_fee: float = 0.005,
    allocation: float = 0.9,
    participation: float = 0.1,
    leverage: int = 1,
    fee_rate: float = 0.0004,
    slippage_bps: float = 2.0,
    confirm: list[str] | None = None,
    indicator: list[str] | None = None,
    lengths: Annotated[
        str, typer.Option("--periods", help="Comma list or inclusive START:STOP:STEP")
    ] = "8,12,16",
    method: str = "random",
    budget: int = 20,
    seed: int = 42,
    json_output: Compact = False,
):
    """Print editable JSON. Repeat --indicator ema|rsi|bb|macd|atr and --confirm."""
    name = dataset or (symbol.lower() + "-perp" if symbol else "demo")
    result = generate(
        study,
        name,
        symbol,
        interval,
        confirm or [],
        indicator or ["ema", "macd", "rsi", "bb", "atr"],
        periods(lengths),
        method,
        budget,
        seed,
    )
    payload = result.model_dump()
    payload["market"].update(version=dataset_version, start=start)
    payload["costs"].update(leverage=leverage, fee_rate=fee_rate, slippage_bps=slippage_bps)
    from quantlab.domain.experiments import IsolatedRisk

    payload["costs"]["risk"] = IsolatedRisk(
        funding_rate=funding_rate,
        maintenance=maintenance,
        liquidation_fee=liquidation_fee,
        allocation=allocation,
        participation=participation,
    ).model_dump()
    directions = list(dict.fromkeys(direction or ["long"]))
    if len(directions) > 1:
        payload["space"]["direction"] = directions
    strategy = payload["strategy"]
    strategy["direction"] = directions[0] if len(directions) == 1 else "$direction"
    if any(d != "long" for d in directions):
        bearish = [
            dict(
                op="lt",
                left=dict(indicator="close", interval=tf),
                right=dict(indicator="ema", interval=tf, period=20),
            )
            for tf in confirm or []
        ]
        strategy["short_entry"] = dict(op="all", rules=["$sell", *bearish]) if bearish else "$sell"
        strategy["short_exit"] = "$buy"
    result = SearchPlan.model_validate(payload)
    result.candidates()
    emit(result.model_dump(mode="json", exclude_none=True), json_output)


@search.command()
def validate(path: Path, json_output: Compact = False):
    """Validate the materialized candidate index without accessing markets."""
    from quantlab.application.sampling import selection
    from quantlab.application.scoring import formula

    plan = read(path)
    candidates, higher = plan.candidates()
    emit(
        dict(
            unique=candidates.expansion.get("available", len(candidates)),
            expansion=candidates.expansion,
            sampler=selection(plan, candidates.expansion.get("available", len(candidates))),
            formula=formula(plan),
            higher=higher,
            windows=list(plan.split.windows()),
            test=[plan.split.development, plan.split.development + plan.split.test],
        ),
        json_output,
    )


@search.command()
def run(
    config: Annotated[Path | None, typer.Option()] = None,
    study: str | None = None,
    budget: Annotated[int | None, typer.Option(min=1, max=50000)] = None,
    workers: Annotated[int, typer.Option(min=1, max=32)] = 1,
    json_output: Compact = False,
    actor: Actor = "unknown",
    jsonl: bool = False,
):
    """Run up to a cumulative unique budget. JSONL streams new checkpoints only."""
    from quantlab.application.search import load, report
    from quantlab.application.search import run as execute

    if jsonl and json_output:
        raise ValueError("Choose --json or --jsonl")
    if (config is None) == (study is None):
        raise ValueError("Choose --config FILE or --study NAME to resume")
    if config is not None:
        plan = read(config)
    else:
        meta, _, _ = load(SearchStore(workspace(), study), limit=0)
        plan = SearchPlan.model_validate(meta["plan"])
    if budget is not None:
        plan = plan.model_copy(update={"budget": budget})
    root = workspace()
    configure_logging(root)
    execute(root, plan, workers, (lambda row: emit(row, True)) if jsonl else None, actor=actor)
    if not jsonl:
        emit(report(root, plan.study_id), json_output)


@search.command("list")
def studies(json_output: Compact = False):
    """Discover searches in this workspace."""
    emit(list(SearchStore.studies(workspace())), json_output)


@search.command()
def rank(
    study: Study,
    limit: int = typer.Option(10, min=1, max=1000),
    offset: int = typer.Option(0, min=0),
    json_output: Compact = False,
):
    """Return validation leaders, plan, pinned market and any sealed test result."""
    from quantlab.application.search import report

    emit(report(workspace(), study, limit, offset), json_output)


@search.command()
def trajectory(study: Study, training: bool = False, json_output: Compact = False):
    """Inspect proposal counts, reuse, best scores and sampled parameters."""
    from quantlab.application.search import load

    store = SearchStore(workspace(), study)
    load(store, limit=0)
    emit(store.trajectory(training=training), json_output)


@search.command()
def rerank(
    study: Study,
    scoring: Annotated[Path, typer.Option(help="Scoring YAML or JSON")],
    limit: int = typer.Option(10, min=1, max=1000),
    json_output: Compact = False,
):
    """Compare a different objective on existing validation folds, without rerunning."""
    from quantlab.application.search import rerank as compare
    from quantlab.domain.scoring import Scoring

    cfg = Scoring.model_validate(yaml.safe_load(scoring.read_text(encoding="utf8")))
    emit(compare(workspace(), study, cfg, limit), json_output)


@search.command()
def inspect(
    study: Study,
    json_output: Compact = False,
    trial_id: str | None = None,
    limit: int = typer.Option(50, min=1, max=1000),
    offset: int = typer.Option(0, min=0),
):
    """Read trials in completion order, including ineligible candidates."""
    from quantlab.application.search import load

    meta, records, _ = load(
        SearchStore(workspace(), study), trial_id=trial_id, limit=limit, offset=offset
    )
    if trial_id:
        for row in records:
            if row["trial_id"] == trial_id:
                plan = SearchPlan.model_validate(meta["plan"])
                _, strategy = plan.expand(row["indices"])
                emit(
                    {
                        **row,
                        "strategy": strategy.model_dump(exclude_none=True),
                        "market": meta["market"],
                    },
                    json_output,
                )
                return
        raise LookupError("Unknown search trial")
    emit(records, json_output)


@search.command()
def finalize(study: Study, json_output: Compact = False):
    """Seal a study and test its validation leader. Subsequent reads are cached."""
    from quantlab.application.search import finalize as seal

    root = workspace()
    configure_logging(root)
    emit(seal(root, study), json_output)


@search.command("robustness")
def robustness(study: Study, config: Path | None = None, json_output: Compact = False):
    """Rank development folds only and reprice the leaders under fee and risk shocks."""
    from quantlab.application.robustness import review_study
    from quantlab.domain.robustness import Review

    review = (
        Review.model_validate(yaml.safe_load(config.read_text(encoding="utf-8")))
        if config
        else Review()
    )
    emit(review_study(workspace(), study, review), json_output)


@search.command("audit")
def audit(study: Study, json_output: Compact = False):
    """Find overlapping holdouts, including reuse across versions."""
    from quantlab.application.verification import audit as inspect_exposure

    emit(inspect_exposure(workspace(), study), json_output)


@search.command("verify")
def verify(
    study: Study,
    dataset: Annotated[str, typer.Option()],
    version: Annotated[str, typer.Option()],
    start: Annotated[str, typer.Option("--from")],
    funding_file: Path | None = None,
    filters_file: Path | None = None,
    json_output: Compact = False,
):
    """Test a sealed winner on a pinned independent symbol and record the result."""
    from quantlab.application.verification import verify as check_market
    from quantlab.domain.contract import Filters
    from quantlab.domain.market import timestamp
    from quantlab.domain.robustness import ExternalMarket

    target = ExternalMarket(
        dataset=dataset,
        version=version,
        start=timestamp(start),
        filters=Filters.model_validate(yaml.safe_load(filters_file.read_text(encoding="utf-8")))
        if filters_file
        else None,
        funding=yaml.safe_load(funding_file.read_text(encoding="utf-8")) if funding_file else None,
    )
    emit(check_market(workspace(), study, target), json_output)


@search.command()
def coverage(
    config: Annotated[Path | None, typer.Option()] = None,
    study: str | None = None,
    limit: int = typer.Option(5, min=0, max=1000),
    json_output: Compact = False,
):
    """Count distinct mapped and unseen development windows locally. Never run a trial."""
    from quantlab.application.exploration import coverage as inspect_coverage

    emit(inspect_coverage(workspace(), read(config) if config else None, study, limit), json_output)


@search.command("next")
def preview_next(
    config: Annotated[Path | None, typer.Option()] = None,
    study: str | None = None,
    json_output: Compact = False,
):
    """Preview the actual grid, random or adaptive TPE proposal without modifying a study."""
    from quantlab.application.exploration import next_candidate

    emit(next_candidate(workspace(), read(config) if config else None, study), json_output)


@search.command()
def lookup(evaluation_id: str, json_output: Compact = False):
    """Resolve a mapped development evaluation to indicator specs, rules, costs and folds."""
    from quantlab.infrastructure.mapping import MappingStore

    emit(MappingStore(workspace()).lookup(evaluation_id), json_output)


@search.command()
def desk(config: Path | None = None, json_output: Compact = False):
    """Show shared controls or compile a pinned workbench request for search run."""
    from quantlab.application.workbench import compile_plan, descriptors
    from quantlab.domain.workbench import Desk

    if config is None:
        emit(descriptors(), json_output)
    else:
        request = Desk.model_validate(yaml.safe_load(config.read_text(encoding="utf-8")))
        emit(compile_plan(workspace(), request), json_output)


@search.command("save")
def save_version(
    study: Study,
    trial_id: Annotated[str, typer.Option()],
    name: Annotated[str, typer.Option()],
    request_key: Annotated[str, typer.Option()],
    note: str = "",
    json_output: Compact = False,
):
    """Freeze one candidate by trial ID. Retry with the same request key."""
    from quantlab.application.versions import Save, save

    emit(
        save(
            workspace(),
            Save(study_id=study, trial_id=trial_id, name=name, note=note, request_key=request_key),
            "cli",
        ),
        json_output,
    )


@search.command("versions")
def list_versions(
    limit: int = typer.Option(25, min=1, max=100),
    offset: int = typer.Option(0, min=0),
    json_output: Compact = False,
):
    from quantlab.infrastructure.versions import Versions

    emit(Versions(workspace()).listing(limit, offset), json_output)


@search.command("version")
def read_version(identifier: str, json_output: Compact = False):
    from quantlab.infrastructure.versions import Versions

    emit(Versions(workspace()).get(identifier), json_output)


@search.command("reproduce")
def reproduce(identifier: str, force: bool = False, json_output: Compact = False):
    """Replay the pinned development folds or reuse the saved result."""
    from quantlab.application.versions import backtest

    emit(backtest(workspace(), identifier, force), json_output)


@search.command("tune")
def tune_version(identifier: str, config: Path, json_output: Compact = False):
    """Produce a child search plan. Only the requested axes are unlocked."""
    from quantlab.application.versions import Tune, tune

    request = Tune.model_validate(yaml.safe_load(config.read_text(encoding="utf8")))
    emit(tune(workspace(), identifier, request)["plan"], json_output)


@search.command("version-report")
def version_report(identifier: str, json_output: Compact = False):
    from quantlab.application.versions import archive

    emit(archive(workspace(), identifier, "cli"), json_output)


@search.command()
def refill(
    study: Study, trial_id: str = typer.Option(..., "--trial-id"), json_output: Compact = False
):
    """Replay a pinned candidate and return a single-point plan, without using the holdout."""
    from quantlab.application.replay import refill as replay_fixed

    emit(replay_fixed(workspace(), study, trial_id), json_output)
