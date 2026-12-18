"""Shared research catalog and immutable report snapshots."""

import typer

from quantlab.infrastructure.records import ReportStore
from quantlab.infrastructure.settings import workspace

from .output import Compact, emit

records = typer.Typer(help="Browse the workspace catalog and archive research reports.")


@records.command("list")
def list_records(
    scope: str = "all",
    channel: str = "",
    status: str = "",
    q: str = "",
    limit: int = 25,
    offset: int = 0,
    json_output: Compact = False,
):
    """Scope: all, trial, search, verification, simulation, job or report. Use --status active for pending work."""
    from quantlab.application.records import records as query

    emit(
        query(
            workspace(),
            scope=scope,
            channel=channel,
            status=status,
            q=q,
            limit=limit,
            offset=offset,
        ),
        json_output,
    )


@records.command()
def archive(kind: str, identifier: str, json_output: Compact = False, trial_id: str | None = None):
    """Snapshot a trial, search, verification or simulation without re-running it."""
    from quantlab.application.records import freeze

    emit(freeze(workspace(), kind, identifier, channel="cli", trial_id=trial_id), json_output)


@records.command()
def inspect(identifier: str, json_output: Compact = False):
    """Read an archived report by its immutable identifier."""
    emit(ReportStore(workspace()).get(identifier), json_output)
