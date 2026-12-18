"""QuantLab command-line entry point."""

import json
import platform
import sqlite3
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import typer
import yaml
from pydantic import ValidationError
from typer.exceptions import Abort, TyperException

from quantlab.application.experiments import TrialFailed, run
from quantlab.domain.contract import Filters, Funding
from quantlab.domain.experiments import Experiment, IsolatedRisk, Macd, Trial
from quantlab.domain.market import INTERVALS, SOURCES, MarketInput
from quantlab.domain.robustness import ExternalMarket, Review
from quantlab.domain.scope import Scope
from quantlab.domain.search import FactorDefinition, SearchPlan, Strategy
from quantlab.domain.simulation import Control, Simulation, Step
from quantlab.infrastructure.settings import (
    configure_logging,
    load_request,
    workspace,
    workspace_status,
)
from quantlab.infrastructure.store import TrialStore

from .data import data
from .fills import mapping
from .library import factor, strategies
from .output import Compact, emit
from .records import records
from .runs import Actor, runs
from .search import search
from .simulation import simulation
from .workspaces import group as workspace_group

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
    help="QuantLab research with offline samples or versioned local markets.",
)
experiments = typer.Typer(help="Run or read persistent offline trials.")
benchmarks = typer.Typer(help="Benchmark QuantLab research workloads.")
config = typer.Typer(help="Validate inputs without executing a trial.")
app.add_typer(workspace_group, name="workspace")
app.add_typer(search, name="search")
app.add_typer(runs, name="runs")
app.add_typer(mapping, name="mapping")
app.add_typer(factor, name="factor")
app.add_typer(records, name="records")
app.add_typer(simulation, name="simulation")
app.add_typer(data, name="data")
app.add_typer(experiments, name="experiment")
app.add_typer(benchmarks, name="benchmark")
app.add_typer(strategies, name="strategy")
app.add_typer(config, name="config")

MODELS = {
    "risk": IsolatedRisk,
    "funding": Funding,
    "filters": Filters,
    "simulation": Simulation,
    "step": Step,
    "control": Control,
    "search": SearchPlan,
    "scope": Scope,
    "factor": FactorDefinition,
    "robustness": Review,
    "external": ExternalMarket,
    "strategy": Strategy,
    "experiment": Experiment,
    "trial": Trial,
    "macd": Macd,
    "market": MarketInput,
}


@app.command()
def doctor(json_output: Compact = False):
    """Check runtime, installed dependencies and workspace write access."""
    from tempfile import TemporaryFile

    root = workspace()
    root.mkdir(exist_ok=True, parents=True)
    with TemporaryFile(dir=root) as probe:
        probe.write(b"ok")
        probe.flush()
    packages = {
        name: version(name)
        for name in (
            "quantlab-crypto",
            "pydantic",
            "typer",
            "pandas",
            "numpy",
            "polars",
            "duckdb",
        )
    }
    emit(
        {
            "status": "ok",
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            **workspace_status(),
            "packages": packages,
        },
        json_output,
    )


@app.command()
def capabilities(json_output: Compact = False):
    """List machine-readable entry points and limitations."""
    commands = [cmd.name or cmd.callback.__name__ for cmd in app.registered_commands]
    for group in app.registered_groups:
        commands.extend(
            f"{group.name} {cmd.name or cmd.callback.__name__}"
            for cmd in group.typer_instance.registered_commands
        )
    emit(
        {
            "version": version("quantlab-crypto"),
            "commands": commands,
            **workspace_status(),
            "schemas": list(MODELS),
            "intervals": list(INTERVALS),
            "offline_by_default": True,
            "synthetic_only": False,
            "network_commands": [
                "simulation drive",
                "data download",
                "data update",
                "data repair",
                "data query",
                "experiment run",
                "search run",
            ],
            "market_sources": SOURCES,
            "backend": "cpu",
            "trial_formats": ["json", "jsonl"],
            "strategies": [
                "macd.long",
                "macd.short",
                "macd.both",
                "macd.reverse",
                "rules.long",
                "rules.directional",
            ],
            "directional_execution": dict(
                engine="rules/isolated-minute/v2",
                directions=["long", "short", "both", "reverse"],
                resolution="1m",
                risk_schema="risk",
                historical_funding="funding",
                order_filters="filters",
                search_field="strategy.direction",
                experiment_field="strategy",
                short_rules=["short_entry", "short_exit"],
                simulation_reverse=True,
            ),
            "search_methods": ["grid", "random", "tpe"],
            "adaptive_search": {
                "method": "tpe",
                "engine": "Optuna",
                "feedback": "first_train_fold",
                "max_workers": 1,
                "predictive_model_training": False,
            },
            "evaluation_mapping": {
                "strategy": "rules.long",
                "directional_strategy": "rules.directional",
                "scope": "development",
                "schema_version": 2,
                "commands": [
                    name
                    for name in commands
                    if name.startswith(("factor ", "mapping ", "strategy "))
                    or name in ("search coverage", "search next", "search lookup")
                ],
            },
        },
        json_output,
    )


@app.command()
def schema(name: str = typer.Argument("experiment"), json_output: Compact = False):
    """Describe a command input or output using JSON Schema."""
    if name not in MODELS:
        raise ValueError(f"Expected one of {list(MODELS)}")
    emit(MODELS[name].model_json_schema(), json_output)


@strategies.command("list")
def list_strategies(json_output: Compact = False):
    """Show the available strategy, default scenario and parameters."""
    emit(
        [
            {
                "strategy": "macd.long",
                "execution": "next_open_linear_v1",
                "params": Macd().model_dump(),
                "confirm_modes": ["all", "any"],
                "requires_market": False,
                "default_input": "synthetic",
            },
            *[
                dict(
                    strategy=f"macd.{d}",
                    execution="isolated_minute_v2",
                    params=Macd().model_dump(),
                    confirm_modes=["all", "any"],
                    requires_market=False,
                    default_input="synthetic",
                )
                for d in ("short", "both", "reverse")
            ],
            dict(
                strategy="rules.directional",
                command="search run",
                schema="strategy",
                requires_market=True,
                directions=["long", "short", "both", "reverse"],
                risk=IsolatedRisk().model_dump(),
                resolution="1m",
            ),
            {
                "strategy": "rules.long",
                "command": "search run",
                "schema": "strategy",
                "requires_market": True,
            },
        ],
        json_output,
    )


@config.command()
def validate(path: Path, json_output: Compact = False):
    """Validate an experiment YAML or JSON file and expand defaults."""
    emit(load_request(path, None).model_dump(mode="json"), json_output)


@experiments.command("run")
def run_experiment(
    config_path: Annotated[Path | None, typer.Option("--config")] = None,
    study: str | None = None,
    actor: Actor = "unknown",
    origin: str | None = None,
    hypothesis: str | None = None,
    parent: str | None = None,
    bars: int | None = None,
    strategy: str | None = None,
    confirm: Annotated[
        list[str] | None, typer.Option(help="Repeat for higher MACD timeframes")
    ] = None,
    mode: str | None = None,
    fee_rate: float | None = None,
    slippage_bps: float | None = None,
    leverage: int | None = None,
    funding_rate: float | None = None,
    maintenance: float | None = None,
    allocation: float | None = None,
    liquidation_fee: float | None = None,
    participation: float | None = None,
    dataset: str | None = None,
    symbol: str | None = None,
    interval: str | None = None,
    dataset_version: str | None = None,
    start: Annotated[str | None, typer.Option("--from")] = None,
    candidate: Annotated[
        list[str] | None, typer.Option(help="Repeat FAST,SLOW,SIGNAL. Replaces config candidates.")
    ] = None,
    json_output: Compact = False,
    jsonl: bool = False,
):
    """Run a batch. Supply --config or --study, --origin and --hypothesis."""
    if json_output and jsonl:
        raise ValueError("Choose one of --json or --jsonl")
    request = load_request(
        config_path,
        candidate,
        study_id=study,
        origin=origin,
        hypothesis=hypothesis,
        parent_trial_id=parent,
        bars=bars,
        strategy=strategy,
        confirm=confirm,
        mode=mode,
        fee_rate=fee_rate,
        slippage_bps=slippage_bps,
        leverage=leverage,
        risk_overrides=dict(
            funding_rate=funding_rate,
            maintenance=maintenance,
            allocation=allocation,
            liquidation_fee=liquidation_fee,
            participation=participation,
        ),
        market_overrides={
            "dataset": dataset,
            "symbol": symbol,
            "interval": interval,
            "version": dataset_version,
            "start": start,
        },
    )
    root = workspace()
    configure_logging(root)
    records = run(request, TrialStore(root), actor=actor)
    if jsonl:
        for record in records:
            emit(record.model_dump(mode="json"), True)
    else:
        emit([record.model_dump(mode="json") for record in records], json_output)


@experiments.command("list")
def list_trials(
    study: str | None = None,
    limit: int = typer.Option(50, min=1, max=1000),
    offset: int = typer.Option(0, min=0),
    json_output: Compact = False,
):
    """Fetch the latest trials first, optionally filtering by study."""
    records = TrialStore(workspace()).recent(study, limit, offset)
    emit([record.model_dump(mode="json") for record in records], json_output)


@experiments.command()
def inspect(trial_id: str, json_output: Compact = False):
    """Read one trial by its ID."""
    emit(TrialStore(workspace()).get(trial_id).model_dump(mode="json"), json_output)


@benchmarks.command("search")
def profile_search(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    workers: int = typer.Option(1, min=1, max=32),
    repeat: int = typer.Option(3, min=1, max=20),
    gpu: bool = False,
    json_output: Compact = False,
):
    """Compare the reference ledger, optimized CPU and optional CUDA predicates offline."""
    from quantlab.application.profiling import benchmark

    from .search import read

    emit(benchmark(workspace(), read(config), workers, repeat, gpu), json_output)


def failure(code: str, message: str, status: int) -> None:
    print(
        json.dumps({"error": {"code": code, "message": message}}, ensure_ascii=False),
        file=sys.stderr,
    )
    raise SystemExit(status)


def main() -> None:
    try:
        app(standalone_mode=False)
    except (Abort, KeyboardInterrupt):
        failure("interrupted", "Run interrupted", 130)
    except TyperException as exc:
        failure("arguments", exc.format_message(), 2)
    except TrialFailed as exc:
        failure("trial_failed", str(exc), 1)
    except ValidationError as exc:
        errors = exc.errors(include_input=False, include_url=False, include_context=False)
        failure("invalid_config", "; ".join(f"{e['loc']}: {e['msg']}" for e in errors), 2)
    except (ValueError, yaml.YAMLError) as exc:
        failure("invalid_config", str(exc), 2)
    except (LookupError, FileNotFoundError) as exc:
        failure("not_found", str(exc), 3)
    except Exception as exc:
        failure("runtime", str(exc), 1)
