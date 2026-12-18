"""Web access to the same catalog and archives used by quant records."""

import json
from typing import Literal

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel, ConfigDict

from quantlab.application.records import freeze, records, render_html
from quantlab.domain.experiments import TrialId
from quantlab.infrastructure.records import ReportStore
from quantlab.infrastructure.settings import workspace

router = APIRouter(prefix="/api/records")


@router.get("")
def catalog(
    request: Request,
    scope: str = "all",
    main: bool = False,
    channel: str = "",
    status: str = "",
    q: str = "",
    limit: int = Query(25, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    manager = request.app.state.manager
    jobs = manager.catalog() if main or scope in ("all", "job") else []
    return records(
        workspace(),
        scope=scope,
        main=main,
        channel=channel,
        status=status,
        q=q,
        limit=limit,
        offset=offset,
        jobs=jobs,
    )


class Archive(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["trial", "search", "verification", "simulation"]
    identifier: str
    trial_id: TrialId | None = None


@router.post("/reports")
def archive(payload: Archive):
    return freeze(
        workspace(),
        payload.kind,
        payload.identifier,
        channel="web",
        trial_id=payload.trial_id,
    )


@router.get("/reports/{identifier}")
def report(identifier: str, download: Literal["html", "json"] | None = None, preview: bool = False):
    document = ReportStore(workspace()).get(identifier)
    if preview:
        return Response(
            render_html(document),
            media_type="text/html",
            headers={
                "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; sandbox"
            },
        )
    if download is None:
        return document
    html = download == "html"
    return Response(
        render_html(document) if html else json.dumps(document, ensure_ascii=False, indent=2),
        media_type="text/html" if html else "application/json",
        headers={
            "Content-Disposition": f'attachment; filename="QuantLab-{identifier[:16]}.{download}"'
        },
    )
