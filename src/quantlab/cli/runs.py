"""Read the shared activity ledger without changing trial JSONL."""

from time import sleep
from typing import Literal

import typer

from quantlab.infrastructure.activity import Activity
from quantlab.infrastructure.settings import workspace

from .output import Compact, emit

Actor = Literal["agent", "user", "unknown"]
runs = typer.Typer(help="Discover CLI and Web runs and follow their events.")


@runs.command("list")
def listing(
    study: str | None = None,
    actor: Actor | None = None,
    channel: Literal["cli", "web"] | None = None,
    status: str | None = None,
    limit: int = typer.Option(50, min=1, max=200),
    offset: int = typer.Option(0, min=0),
    json_output: Compact = False,
):
    emit(
        Activity(workspace()).listing(
            study=study, actor=actor, channel=channel, status=status, limit=limit, offset=offset
        ),
        json_output,
    )


@runs.command()
def watch(
    run_id: str,
    after: int = typer.Option(0, min=0),
    limit: int = typer.Option(200, min=1, max=500),
    jsonl: bool = False,
    json_output: Compact = False,
):
    """Read a page or follow with --jsonl until the run ends. --after is exclusive."""
    if jsonl and json_output:
        raise ValueError("Choose --json or --jsonl")
    activity = Activity(workspace())
    while True:
        page = activity.events(run_id, after, limit)
        if not jsonl:
            emit(page, json_output)
            return
        for event in page["items"]:
            emit(event, True)
        after = page["next_after"]
        if not page["more"]:
            if page["run"]["status"] != "running":
                return
            sleep(0.4)
