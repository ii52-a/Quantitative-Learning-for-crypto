"""Agent commands for saved mapping scopes and fill runs."""

from time import sleep
from typing import Annotated

import typer

from quantlab.application import fill
from quantlab.application.fill_planning import advise
from quantlab.infrastructure.fills import ACTIVE, FillStore
from quantlab.infrastructure.settings import workspace

from .library import mapping
from .output import Compact, emit

PageSize = Annotated[int, typer.Option(min=1, max=200)]
Offset = Annotated[int, typer.Option(min=0, max=2**63 - 1)]
ScopeKey = Annotated[str, typer.Option(help="Exact saved_id or unambiguous scope_id")]
Budget = Annotated[int | None, typer.Option(min=0, max=1000000)]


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
    max_bytes: Annotated[int | None, typer.Option(min=1, max=2**63 - 1)] = None,
    jsonl: bool = False,
    json_output: Compact = False,
):
    """Compute only missing development evaluations. Use grid, round-robin or least-covered."""

    execute_fill(
        fill.fill,
        jsonl,
        json_output,
        scope,
        max_new=max_new,
        workers=workers,
        mode=mode,
        request_key=request_key,
        max_bytes=max_bytes,
    )


@mapping.command("resume")
def resume_fill(
    run_id: str,
    max_new: Annotated[int | None, typer.Option(min=0, max=1000000)] = None,
    max_bytes: Annotated[int | None, typer.Option(min=1, max=2**63 - 1)] = None,
    jsonl: bool = False,
    json_output: Compact = False,
):
    """Reconcile first writes and resume with a cumulative new-evaluation budget."""

    execute_fill(fill.resume, jsonl, json_output, run_id, max_new=max_new, max_bytes=max_bytes)


@mapping.command("status")
def fill_status(run_id: str, json_output: Compact = False):
    """Read a fill run and its last exact coverage summary."""

    with FillStore(workspace()).session() as ledger:
        emit(ledger.status(run_id), json_output)


@mapping.command("list")
def listing(
    scope: str | None = None,
    state: str | None = None,
    limit: PageSize = 50,
    offset: Offset = 0,
    json_output: Compact = False,
):
    """Discover recent fill runs, optionally by saved scope or current state."""
    with FillStore(workspace()).session() as ledger:
        emit(ledger.listing(limit, offset, scope=scope, state=state), json_output)


@mapping.command("scopes")
def scopes(limit: PageSize = 50, offset: Offset = 0, json_output: Compact = False):
    """List saved plans and their pinned market versions."""
    with FillStore(workspace()).session() as ledger:
        emit(ledger.scopes(limit, offset), json_output)


@mapping.command("watch")
def watch(
    run_id: str,
    after: Offset = 0,
    limit: PageSize = 100,
    jsonl: bool = False,
    json_output: Compact = False,
):
    """Read events strictly after SEQ. JSONL follows an active owner until it stops."""
    if jsonl and json_output:
        raise ValueError("Choose --json or --jsonl")
    with FillStore(workspace()).session() as ledger:
        while True:
            page = ledger.events(run_id, after, limit)
            if not jsonl:
                emit(page, json_output)
                return
            for row in page["items"]:
                emit(row, True)
            after = page["next_after"]
            if not page["more"]:
                if page["run"]["state"] not in ACTIVE:
                    return
                sleep(0.4)


@mapping.command("pause")
def pause(run_id: str, json_output: Compact = False):
    """Stop issuing claims and drain the in-flight batch. Resume explicitly."""
    emit(fill.control(workspace(), run_id, "pausing"), json_output)


@mapping.command("cancel")
def cancel(run_id: str, json_output: Compact = False):
    """Permanently stop a fill run, retaining already committed evaluations."""
    emit(fill.control(workspace(), run_id, "cancelling"), json_output)


@mapping.command("recover")
def recover(follow: bool = False, json_output: Compact = False):
    """Recover abandoned owners once, or supervise this workspace with --follow (JSONL)."""
    while True:
        jobs = fill.recover(workspace())
        if not follow:
            emit(jobs, json_output)
            return
        for job in jobs:
            emit(job, True)
        sleep(2)


@mapping.command("gaps")
def gaps(
    scope: ScopeKey,
    limit: PageSize = 50,
    offset: Offset = 0,
    mode: str = "grid",
    json_output: Compact = False,
):
    """Inspect currently executable gaps and active claims without computing signals."""
    emit(advise(workspace(), scope, "gaps", limit=limit, offset=offset, mode=mode), json_output)


@mapping.command("suggest")
def suggest(
    scope: ScopeKey,
    limit: PageSize = 10,
    max_new: Budget = None,
    mode: str = "least-covered",
    json_output: Compact = False,
):
    """Propose unclaimed targets in execution order using the saved quotas."""
    emit(
        advise(workspace(), scope, "suggest", limit=limit, max_new=max_new, mode=mode), json_output
    )


@mapping.command("estimate")
def estimate(scope: ScopeKey, max_new: Budget = None, json_output: Compact = False):
    """Estimate effort using completed writes on this exact saved plan."""
    emit(advise(workspace(), scope, "estimate", max_new=max_new), json_output)
