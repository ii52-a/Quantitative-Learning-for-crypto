"""Web controls for the same workspace ledger used by quant mapping."""

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from threading import RLock
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from quantlab.application import coverage, fill
from quantlab.application.fill_view import FillView
from quantlab.domain.mapping import execution_engine
from quantlab.domain.search import SearchPlan, digest
from quantlab.infrastructure.fills import FillStore
from quantlab.infrastructure.settings import workspace

from .common import read_json

router = APIRouter(prefix="/api/mapping/fills")


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    max_new: int | None = Field(None, ge=0, le=coverage.MAX_TARGETS)
    max_bytes: int | None = Field(None, ge=1, le=2**63 - 1)


class Launch(Limits):
    job_id: str
    scope_id: str
    preview_id: str
    request_key: str = Field(min_length=1, max_length=128, pattern=r"\S")
    max_new: int = Field(ge=0, le=coverage.MAX_TARGETS)
    workers: int = Field(ge=1, le=4)
    mode: Literal["grid", "round-robin", "least-covered"]


class FillManager:
    """Bound web coordinators. Only pause owners started by this lifespan."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="web-fill")
        self.lock = RLock()
        self.active = {}
        self.view = FillView()

    def capacity(self):
        if len(self.active) >= 2:
            raise HTTPException(429, "已有两个网页补全任务执行中，请稍后重试")

    def start(self, ledger, run, **options):
        # Wait only for ownership and validation, never for enumeration or calculations.
        if run in self.active:
            raise HTTPException(409, "任务正在执行")
        self.capacity()
        ready = Future()
        root = ledger.root

        def work():
            try:
                with FillStore(root).session() as worker:

                    def started(event):
                        if event["type"] == "started":
                            ready.set_result(worker.status(run))

                    result = fill.run_fill(worker, run, on_event=started, **options)
                    if not ready.done():
                        ready.set_result(result or worker.status(run))
            except Exception as exc:
                if not ready.done():
                    ready.set_exception(exc)
                else:
                    logging.exception("Fill interrupted: %s", run)
            finally:
                with self.lock:
                    self.active.pop(run, None)

        self.active[run] = root
        self.pool.submit(work)
        try:
            return ready.result()
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    def shutdown(self):
        with self.lock:
            for run, root in self.active.items():
                try:
                    fill.control(root, run, "pausing")
                except ValueError:
                    pass
        self.pool.shutdown()
        self.view.close()


def validate_preview(spec, result, payload):
    if result["scope_id"] != payload.scope_id:
        raise HTTPException(409, "所选范围与预览范围不同，请重新预览")
    plan = SearchPlan.model_validate(spec["plan"])
    engine = execution_engine(plan)
    if result.get("preview_id") != payload.preview_id or result["engine"] != engine:
        raise HTTPException(409, "预览版本或计算引擎已变化，请重新预览")
    guards = coverage.protections(
        workspace(), list(coverage.windows(plan, spec["market"], spec["options"]))
    )
    if digest(guards) != result["protection_id"]:
        raise HTTPException(
            409,
            f"留出保护区已变化（合并区间 {result['protection_count']} → {len(guards)}，"
            f"版本 {result['protection_id'][:8]} → {digest(guards)[:8]}），请重新预览",
        )
    if (
        coverage.preview_id(payload.scope_id, spec, guards, result["as_of_ms"], engine)
        != payload.preview_id
    ):
        raise HTTPException(409, "预览配置已变化，请重新预览")


@router.post("", status_code=202)
def launch(payload: Launch, request: Request):
    jobs = request.app.state.manager
    job = jobs.get(payload.job_id)
    if job["kind"] != "preview" or job["status"] != "completed":
        raise HTTPException(409, "请等待缺口预览完成")
    spec = job["config"]
    result = read_json(jobs.directory(payload.job_id) / "result.json")
    manager = request.app.state.fills
    with manager.lock, FillStore(workspace()).session() as ledger:
        existing = ledger.db.execute(
            "SELECT run_id FROM fill_runs WHERE request_key=?", (payload.request_key,)
        ).fetchone()
        if not existing:
            validate_preview(spec, result, payload)
            manager.capacity()
        elif (
            result["scope_id"] != payload.scope_id or result.get("preview_id") != payload.preview_id
        ):
            raise HTTPException(409, "重试请求与原预览不一致")
        saved = ledger.save(spec, result)
        try:
            run, new = fill.enqueue(
                ledger,
                saved,
                payload.max_new,
                payload.workers,
                payload.mode,
                payload.request_key,
                payload.max_bytes,
                channel="web",
            )
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return manager.start(ledger, run, starting=True) if new else ledger.status(run)


@router.get("")
def listing(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    scope: str | None = None,
    state: str | None = None,
):
    store = FillStore(workspace())
    if not store.path.exists():
        return dict(items=[], more=False)
    with store.session() as ledger:
        rows = ledger.listing(limit + 1, offset, scope=scope, state=state)
        return dict(items=rows[:limit], more=len(rows) > limit)


@router.get("/{run}")
def status(run: str):
    with FillStore(workspace()).session() as ledger:
        return ledger.status(run)


@router.get("/{run}/events")
def events(
    run: str,
    after: int | None = Query(None, ge=0, le=2**63 - 1),
    limit: int = Query(50, ge=1, le=200),
):
    with FillStore(workspace()).session() as ledger:
        if after is None:
            row = ledger.db.execute(
                "SELECT seq FROM fill_events WHERE run_id=? ORDER BY seq DESC LIMIT 1 OFFSET ?",
                (run, limit),
            ).fetchone()
            after = row[0] if row else 0
        return ledger.events(run, after, limit)


@router.get("/{run}/coverage")
def coverage_page(
    request: Request,
    run: str,
    x: str | None = None,
    y: str | None = None,
    after: int = Query(0, ge=0, le=2**63 - 1),
    limit: int = Query(50, ge=1, le=200),
    refresh: bool = False,
):
    if (x is None) != (y is None):
        raise HTTPException(422, "请同时提供两个坐标")
    with FillStore(workspace()).session() as ledger:
        return request.app.state.fills.view.page(
            ledger, run, x=x, y=y, after=after, limit=limit, refresh=refresh
        )


@router.post("/{run}/preview", status_code=202)
def preview(request: Request, run: str):
    with FillStore(workspace()).session() as ledger:
        _, spec = ledger.scope(ledger.status(run)["saved_id"])
        spec["options"]["study"] = None
        return request.app.state.manager.submit("preview", spec)


@router.post("/{run}/resume", status_code=202)
def resume(request: Request, run: str, payload: Limits):
    manager = request.app.state.fills
    with manager.lock, FillStore(workspace()).session() as ledger:
        if ledger.status(run)["state"] in {
            "completed",
            "cancelled",
            "running",
            "pausing",
            "cancelling",
        }:
            raise HTTPException(409, "当前状态不能续跑")
        return manager.start(ledger, run, budget=payload.max_new, max_bytes=payload.max_bytes)


@router.post("/{run}/{action}")
def control(run: str, action: Literal["pause", "cancel"]):
    try:
        return fill.control(workspace(), run, {"pause": "pausing", "cancel": "cancelling"}[action])
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
