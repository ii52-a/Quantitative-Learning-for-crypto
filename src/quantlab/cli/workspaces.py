"""Offline workspace commands. All transfer operations require explicit paths."""

from pathlib import Path

import typer

from quantlab.infrastructure import exposure, settings, transfer

from .output import Compact, emit

group = typer.Typer(help="Discover, verify, migrate and select workspaces.")


@group.command()
def status(json_output: Compact = False):
    emit(settings.workspace_status(), json_output)


@group.command()
def discover(json_output: Compact = False):
    emit(transfer.discover(), json_output)


@group.command()
def plan(target: Path, sources: list[Path], json_output: Compact = False):
    emit(transfer.plan(sources, target), json_output)


@group.command("import")
def migrate(
    target: Path, sources: list[Path], token: str = typer.Option(...), json_output: Compact = False
):
    emit(transfer.transfer(sources, target, token), json_output)


@group.command()
def verify(target: Path, json_output: Compact = False):
    emit(transfer.verify(target), json_output)


@group.command()
def restore(backup: Path, target: Path, index: int = 0, json_output: Compact = False):
    emit(transfer.restore(backup, index, target), json_output)


@group.command()
def select(target: Path, json_output: Compact = False):
    emit(transfer.select(target), json_output)


@group.command()
def rollback(json_output: Compact = False):
    emit(transfer.select(), json_output)


@group.command()
def disclose(symbol: str, begin: int, end: int, source: str, json_output: Compact = False):
    emit(exposure.disclose(settings.workspace(), symbol, begin, end, source), json_output)


@group.command()
def exposures(json_output: Compact = False):
    root = settings.workspace()
    emit(
        dict(rows=list(exposure.history(root)), unknown=exposure.unknown_sources(root)), json_output
    )
