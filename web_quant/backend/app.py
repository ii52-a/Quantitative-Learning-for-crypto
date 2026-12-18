import asyncio
import os
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from quantlab.infrastructure.audit import AUDIT_DIR, recover_interrupted_runs
from quantlab.infrastructure.settings import workspace_status
from web_quant.backend.common import WEB_ROOT, read_json
from web_quant.backend.fills import FillManager
from web_quant.backend.fills import router as fills_router
from web_quant.backend.jobs import JobManager
from web_quant.backend.mapping import router as mapping_router
from web_quant.backend.records import router as records_router
from web_quant.backend.research import router
from web_quant.backend.runs import router as runs_router
from web_quant.backend.simulation import router as simulation_router

VERSION = version("quantlab-crypto")


@asynccontextmanager
async def lifespan(app):
    status = workspace_status()
    app.state.workspace_at_start = status
    previous = os.environ.get("QUANTLAB_WORKSPACE")
    os.environ["QUANTLAB_WORKSPACE"] = status["workspace"]
    try:
        async with managers(app):
            yield
    finally:
        if previous is None:
            os.environ.pop("QUANTLAB_WORKSPACE", None)
        else:
            os.environ["QUANTLAB_WORKSPACE"] = previous


@asynccontextmanager
async def managers(app):
    recover_interrupted_runs()
    manager = JobManager()
    app.state.manager = manager
    app.state.fills = FillManager()
    try:
        yield
    finally:
        try:
            await asyncio.to_thread(app.state.fills.shutdown)
        finally:
            await asyncio.to_thread(manager.shutdown)


app = FastAPI(title="Quantitative Learning Web", version=VERSION, lifespan=lifespan)
app.include_router(router)
app.include_router(records_router)
app.include_router(simulation_router)
app.include_router(runs_router)
app.include_router(fills_router)
app.include_router(mapping_router)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


def origin_allowed(origin, host):
    return not origin or urlparse(origin).netloc in (host, "127.0.0.1:5173", "localhost:5173")


@app.middleware("http")
async def local_origin(request: Request, call_next):
    if request.method not in ("GET", "HEAD", "OPTIONS") and not origin_allowed(
        request.headers.get("origin"),
        request.headers.get("host"),
    ):
        return JSONResponse({"detail": "请求来源不受支持"}, status_code=403)
    return await call_next(request)


@app.exception_handler(FileNotFoundError)
@app.exception_handler(LookupError)
@app.exception_handler(KeyError)
async def not_found(request, exc):
    return JSONResponse({"detail": "记录不存在"}, status_code=404)


@app.exception_handler(ValueError)
async def invalid_value(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=422)


def manager(request):
    return request.app.state.manager


@app.get("/api/workspace")
def current_workspace():
    status = workspace_status()
    initial = getattr(app.state, "workspace_at_start", status)
    status["override"] = initial["override"]
    status["mismatch"] |= initial["selected"] != status["selected"]
    return status


@app.get("/api/health")
def health():
    return {"status": "ok", "version": VERSION, "runtime": "process", "project": str(WEB_ROOT)}


@app.get("/api/jobs")
def jobs(request: Request):
    return manager(request).list()


@app.get("/api/jobs/{identifier}")
def job(identifier: str, request: Request):
    return manager(request).get(identifier)


@app.post("/api/jobs/{identifier}/cancel")
def cancel_job(identifier: str, request: Request):
    return manager(request).cancel(identifier)


@app.get("/api/jobs/{identifier}/result")
def job_result(identifier: str, request: Request):
    path = manager(request).directory(identifier) / "result.json"
    if not path.exists():
        raise HTTPException(409, "任务尚无完整结果")
    return read_json(path)


@app.get("/api/jobs/{identifier}/trades")
def trades(
    identifier: str,
    request: Request,
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=200),
):
    path = manager(request).directory(identifier) / "trades.json"
    if not path.exists():
        return {"total": 0, "items": []}
    rows = read_json(path)
    return {"total": len(rows), "items": rows[(page - 1) * size : page * size]}


@app.get("/api/jobs/{identifier}/report")
def report(identifier: str, request: Request):
    path = manager(request).directory(identifier) / "report.html"
    if not path.exists():
        raise HTTPException(404, "报告尚未生成")
    return FileResponse(path, media_type="text/html", filename=f"backtest_{identifier[:8]}.html")


@app.websocket("/api/ws/jobs/{identifier}")
async def job_socket(websocket: WebSocket, identifier: str):
    if not origin_allowed(websocket.headers.get("origin"), websocket.headers.get("host")):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    last_version = -1
    try:
        while True:
            try:
                state = await asyncio.to_thread(websocket.app.state.manager.get, identifier)
            except KeyError:
                await websocket.close(code=1008)
                return
            if state["version"] != last_version:
                await websocket.send_json(state)
                last_version = state["version"]
            try:
                await asyncio.wait_for(websocket.receive_text(), timeout=0.25)
            except TimeoutError:
                pass
    except (WebSocketDisconnect, RuntimeError):
        return


@app.get("/api/audits")
def audits():
    result = []
    for path in sorted(AUDIT_DIR.glob("*.status.json"), reverse=True)[:200]:
        try:
            row = read_json(path)
            row["status_file"] = path.name
            row["log_file"] = Path(row["log_path"]).name
            result.append(row)
        except (OSError, ValueError, KeyError):
            continue
    return result


@app.get("/api/audits/{name}")
def download_audit(name: str):
    path = (AUDIT_DIR / name).resolve()
    if (
        path.parent != AUDIT_DIR.resolve()
        or not path.is_file()
        or not (name.endswith(".log.gz") or name.endswith(".status.json"))
    ):
        raise HTTPException(404, "日志不存在")
    return FileResponse(path, filename=path.name)


dist = WEB_ROOT / "frontend" / "dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=str(dist), html=True), name="frontend")
