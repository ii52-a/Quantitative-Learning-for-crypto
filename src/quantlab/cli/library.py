"""Machine-readable maintenance, factor versioning and strategy inspection."""

from pathlib import Path
from typing import Annotated

import typer
import yaml

from quantlab.application import library
from quantlab.domain.market import interval, timestamp
from quantlab.domain.search import FactorDefinition
from quantlab.infrastructure.registry import Registry
from quantlab.infrastructure.settings import workspace

from .output import Compact, emit

factor = typer.Typer(help="Register immutable, declarative time-series factors.")
mapping = typer.Typer(help="Inspect, migrate, back up and restore the evaluation database.")
strategies = typer.Typer(help="Discover, identify and compare strategies.")
Limit = Annotated[int, typer.Option(min=1, max=1000)]
Offset = Annotated[int, typer.Option(min=0)]
Version = Annotated[int, typer.Option("--version", min=1, max=2147483647)]


def read(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@mapping.command()
def migrate(json_output: Compact = False):
    """Initialize the schema or atomically upgrade F01 with an automatic backup."""
    emit(Registry(workspace()).prepare(), json_output)


@mapping.command()
def check(json_output: Compact = False):
    """Verify integrity, foreign keys, evaluation hashes and signals."""
    emit(Registry(workspace()).check(), json_output)


@mapping.command()
def backup(destination: Path, json_output: Compact = False):
    """Copy a consistent SQLite snapshot to a new file, never overwriting one."""
    emit(Registry(workspace()).backup(destination), json_output)


@mapping.command()
def restore(source: Path, json_output: Compact = False):
    """Restore a verified mapping snapshot to a workspace without a mapping database."""
    emit(Registry(workspace()).restore(source), json_output)


@mapping.command()
def windows(
    dataset: Annotated[str, typer.Option()],
    period: Annotated[str, typer.Option("--interval")],
    start: Annotated[str, typer.Option("--from")],
    end: Annotated[str, typer.Option("--to")],
    limit: Limit = 50,
    offset: Offset = 0,
    json_output: Compact = False,
):
    """List indexed UTC decision starts in [from, to)."""
    emit(
        Registry(workspace()).windows(
            dataset, interval(period), timestamp(start), timestamp(end), limit, offset
        ),
        json_output,
    )


@factor.command()
def register(path: Path, json_output: Compact = False):
    """Register a named YAML or JSON factor version without executing any code."""
    definition = FactorDefinition.model_validate(read(path))
    emit(Registry(workspace()).register(definition), json_output)


@factor.command("list")
def list_factors(limit: Limit = 50, offset: Offset = 0, json_output: Compact = False):
    """List registered names, pinned versions and expression IDs."""
    emit(Registry(workspace()).factors(limit, offset), json_output)


@factor.command()
def inspect(name: str, version: Version, json_output: Compact = False):
    """Return the complete, reusable expression."""
    emit(Registry(workspace()).factor(name, version), json_output)


@factor.command()
def dependencies(name: str, version: Version, json_output: Compact = False):
    """Inspect the factor's shared nodes and leaf inputs."""
    emit(library.dependencies(workspace(), name, version), json_output)


@strategies.command()
def identify(path: Path, interval: str = "1m", json_output: Compact = False):
    """Identify a concrete strategy file with entry and exit (no search axes)."""
    emit(library.identity(workspace(), read(path), interval), json_output)


@strategies.command("inspect")
def inspect_strategy(strategy_id: str, json_output: Compact = False):
    """Export reusable entry and exit rules, with all factor expressions inlined."""
    emit(library.materialize(workspace(), strategy_id), json_output)


@strategies.command()
def diff(first: Path, second: Path, interval: str = "1m", json_output: Compact = False):
    """Compare two concrete strategy files after normalization."""
    a, b = (library.identity(workspace(), read(path), interval) for path in (first, second))
    emit(library.compare(a, b), json_output)


@strategies.command()
def family(family_id: str, limit: Limit = 50, offset: Offset = 0, json_output: Compact = False):
    """Return evaluated strategies with the same parameter-independent structure."""
    emit(Registry(workspace()).members(family_id, limit, offset), json_output)


@strategies.command("using")
def using(
    indicator: str | None = None,
    instance: str | None = None,
    limit: Limit = 50,
    offset: Offset = 0,
    json_output: Compact = False,
):
    """Find strategies by indicator kind or instance ID, including factor dependencies."""
    emit(Registry(workspace()).strategies_using(indicator, instance, limit, offset), json_output)


@strategies.command()
def similar(
    evaluation_id: str,
    limit: Limit = 10,
    scan: int = typer.Option(10000, min=1, max=1000000),
    json_output: Compact = False,
):
    """Rank same-window signed signal similarities. Never merge trials."""
    emit(library.similar(workspace(), evaluation_id, limit, scan), json_output)


@mapping.command("browse")
def browse(
    view: str = "stats",
    filters: Annotated[Path | None, typer.Option(help="YAML or JSON mapping filters")] = None,
    cursor: str | None = None,
    limit: int = typer.Option(30, min=1, max=200),
    json_output: Compact = False,
):
    """Browse stats, windows, families, heatmap or evaluations."""
    from quantlab.application.atlas import Filters
    from quantlab.application.atlas import browse as page

    data = read(filters) if filters else {}
    if not isinstance(data, dict):
        raise ValueError("Expected a filter object")
    emit(
        page(workspace(), view, Filters.model_validate({**data, "cursor": cursor, "limit": limit})),
        json_output,
    )


@mapping.command("plan")
def plan(
    config: Annotated[Path | None, typer.Option()] = None,
    study: str | None = None,
    start: Annotated[str | None, typer.Option("--from")] = None,
    stop: Annotated[str | None, typer.Option("--to")] = None,
    step_bars: int | None = None,
    max_new: int | None = None,
    save: bool = False,
    jsonl: bool = False,
    json_output: Compact = False,
):
    """Preview exact gaps without running trials. JSONL emits targets then the summary."""
    from quantlab.application.coverage import prepare, preview
    from quantlab.domain.scope import Scope

    if (config is None) == (study is None) or (jsonl and json_output):
        raise ValueError("Choose --study or --config, and only one output mode")
    data = read(config) if config else {"study": study}
    if not isinstance(data, dict):
        raise ValueError("Expected a search plan or scope object")
    if "study_id" in data:
        data = {"plan": data}
    for k, v in (("from", start), ("to", stop), ("step_bars", step_bars), ("max_new", max_new)):
        if v is not None:
            data[k] = v
    root = workspace()
    spec = prepare(root, Scope.model_validate(data))
    result = preview(
        root, spec, write=(lambda item: emit({"type": "target", **item}, True)) if jsonl else None
    )
    if save:
        from quantlab.infrastructure.fills import FillStore

        with FillStore(root).session() as ledger:
            result["saved_id"] = ledger.save(spec, result)
    emit({"type": "summary", **result} if jsonl else result, json_output or jsonl)


def execute_fill(action, jsonl, compact, *args, **kwargs):
    if jsonl and compact:
        raise ValueError("Choose only one output mode")
    callback = (lambda row: emit(row, True)) if jsonl else None
    result = action(workspace(), *args, **kwargs, on_event=callback)
    emit({"type": "summary", **result} if jsonl else result, compact or jsonl)


@mapping.command("fill")
def fill_scope(
    scope: Annotated[str, typer.Option(help="Saved scope_id or exact saved_id")],
    max_new: Annotated[int, typer.Option(min=0, max=1000000)],
    workers: Annotated[int | None, typer.Option(min=1, max=4)] = None,
    mode: str = "grid",
    request_key: str | None = None,
    jsonl: bool = False,
    json_output: Compact = False,
):
    """Compute only missing development evaluations. Use grid, round-robin or least-covered."""
    from quantlab.application.fill import fill

    execute_fill(
        fill,
        jsonl,
        json_output,
        scope,
        max_new=max_new,
        workers=workers,
        mode=mode,
        request_key=request_key,
    )


@mapping.command("resume")
def resume_fill(
    run_id: str,
    max_new: Annotated[int | None, typer.Option(min=0, max=1000000)] = None,
    jsonl: bool = False,
    json_output: Compact = False,
):
    """Reconcile first writes and resume with a cumulative new-evaluation budget."""
    from quantlab.application.fill import resume

    execute_fill(resume, jsonl, json_output, run_id, max_new=max_new)


@mapping.command("status")
def fill_status(run_id: str, json_output: Compact = False):
    """Read a fill run and its last exact coverage summary."""
    from quantlab.infrastructure.fills import FillStore

    with FillStore(workspace()).session() as ledger:
        emit(ledger.status(run_id), json_output)
