"""Read-only activity for the local research workbench."""

import asyncio
from typing import Literal

from fastapi import APIRouter, Header, Query, Request
from fastapi.responses import StreamingResponse

from quantlab.infrastructure.activity import Activity, encode
from quantlab.infrastructure.mapping import MappingStore
from quantlab.infrastructure.settings import workspace

router = APIRouter(prefix="/api")


@router.get("/runs")
def runs(
    study: str | None = None,
    actor: Literal["agent", "user", "unknown"] | None = None,
    channel: Literal["cli", "web"] | None = None,
    status: str | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    return Activity(workspace()).listing(
        study=study, actor=actor, channel=channel, status=status, limit=limit, offset=offset
    )


@router.get("/runs/{run_id}/events")
def events(
    request: Request,
    run_id: str,
    after: int = Query(0, ge=0, le=2**63 - 1),
    limit: int = Query(200, ge=1, le=500),
    tail: bool = False,
    before: int = Query(2**63 - 1, ge=1, le=2**63 - 1),
    last_event_id: int = Header(0, ge=0, le=2**63 - 1),
):
    activity = Activity(workspace())
    stream = "text/event-stream" in request.headers.get("accept", "")
    if stream and (tail or before != 2**63 - 1):
        raise ValueError("Streaming requires forward order")
    first = activity.events(run_id, max(after, last_event_id), limit, tail=tail, before=before)
    if not stream:
        return first

    async def follow():
        page = first
        while not await request.is_disconnected():
            for event in page["items"]:
                yield f"id: {event['seq']}\ndata: {encode(event)}\n\n"
            if not page["more"]:
                if page["run"]["status"] != "running":
                    yield "event: end\ndata: {}\n\n"
                    return
                yield ": heartbeat\n\n"
                await asyncio.sleep(0.5)
            page = await asyncio.to_thread(activity.events, run_id, page["next_after"], limit)

    return StreamingResponse(
        follow(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/mapping/evaluations/{evaluation_id}")
def evaluation(evaluation_id: str):
    return MappingStore(workspace()).lookup(evaluation_id)
