"""Mapping views and cancellable, offline coverage previews."""

import json
import sqlite3
from contextlib import closing
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request

from quantlab.application import atlas, coverage
from quantlab.domain.market import Version
from quantlab.domain.scope import Scope
from quantlab.infrastructure.maintenance import reader
from quantlab.infrastructure.settings import workspace

from .common import atomic_json

router = APIRouter(prefix="/api/mapping")


@router.get("/evaluations/{key}/detail")
def inspect_evaluation(key: Version, other: Version | None = None):
    return atlas.detail(workspace(), key, other)


@router.get("/evaluations/{key}/similar")
def similar(key: Version):
    return atlas.neighbors(workspace(), key)


@router.get("/{view}")
def browse(view: atlas.View, filters: Annotated[atlas.Filters, Query()]):
    return atlas.browse(workspace(), view, filters)


@router.post("/plans", status_code=202)
def plan(payload: Scope, request: Request):
    spec = coverage.prepare(workspace(), payload)
    return request.app.state.manager.submit("preview", spec)


def run_preview(spec, directory, emit, stop):
    """Only the job owns this disposable item index. No changes to research databases."""
    path = directory / "preview.sqlite3"
    try:
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE targets(id INTEGER PRIMARY KEY,state TEXT,x TEXT,y TEXT,payload TEXT);
                CREATE INDEX by_status ON targets(state,id);
                CREATE INDEX by_cell ON targets(x,y,id);
            """)

            def write(item):
                db.execute(
                    "INSERT INTO targets(state,x,y,payload) VALUES(?,?,?,?)",
                    (
                        item["state"],
                        str(item["x"]),
                        str(item["y"]),
                        json.dumps(item, separators=(",", ":")),
                    ),
                )

            result = coverage.preview(
                workspace(),
                spec,
                progress=lambda p: emit("progress", p),
                stop=stop.is_set,
                write=write,
            )
        atomic_json(directory / "result.json", result)
        return result
    except BaseException:
        path.unlink(missing_ok=True)
        raise


@router.get("/plans/{job_id}/items")
def items(
    request: Request,
    job_id: str,
    state: Literal["mapped", "gap", "blocked", "protected"] | None = None,
    x: str | None = None,
    y: str | None = None,
    after: int = Query(0, ge=0, le=2**63 - 1),
    limit: int = Query(50, ge=1, le=200),
):
    manager = request.app.state.manager
    job = manager.get(job_id)
    if job["kind"] != "preview" or job["status"] != "completed":
        raise HTTPException(409, "预览尚未完成")
    path = manager.directory(job_id) / "preview.sqlite3"
    if not path.is_file():
        raise LookupError("Missing preview items")
    tests = ["id>?"]
    args = [after]
    for col, value in (("state", state), ("x", x), ("y", y)):
        if value is not None:
            tests.append(col + "=?")
            args.append(value)
    with reader(path) as db:
        rows = db.execute(
            "SELECT id,payload FROM targets WHERE " + " AND ".join(tests) + " ORDER BY id LIMIT ?",
            [*args, limit + 1],
        ).fetchall()
    return dict(
        items=[json.loads(row) for _, row in rows[:limit]],
        next_after=rows[limit - 1][0] if len(rows) > limit else None,
    )
