import asyncio
import json
import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backtest.audit import AUDIT_DIR, recover_interrupted_runs
from core.version import VERSION, VERSION_HISTORY
from Data.data_service import INTERVAL_MAP, SECOND_INTERVAL_TO_SECONDS
from Strategy.parameter_optimizer import get_all_optimizable_params
from Strategy.templates import STRATEGY_REGISTRY
from UI.saved_parameters import read_parameter_file
from web_quant.backend.common import (
    PARAMETERS,
    WEB_ROOT,
    atomic_json,
    clean,
    file_name,
    read_json,
)
from web_quant.backend.jobs import JobManager
from web_quant.backend.models import (
    ArtifactInput,
    BacktestInput,
    HoldoutInput,
    JobInput,
    LiveInput,
    OptimizationInput,
    SaveInput,
    WebBacktest,
)
from web_quant.backend.records import router as records_router
from web_quant.backend.research import router


@asynccontextmanager
async def lifespan(app):
    recover_interrupted_runs()
    manager = JobManager()
    app.state.manager = manager
    try:
        yield
    finally:
        await asyncio.to_thread(manager.shutdown)


app = FastAPI(title="Quantitative Learning Web", version="1.0.0", lifespan=lifespan)
app.include_router(router)
app.include_router(records_router)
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


@app.get("/api/health")
def health():
    return {"status": "ok", "version": VERSION, "runtime": "process", "project": str(WEB_ROOT)}


@app.get("/api/meta")
def metadata():
    strategies = []
    for strategy_class in STRATEGY_REGISTRY.values():
        strategy = strategy_class()
        ranges = get_all_optimizable_params(strategy, include_risk_params=True)
        strategies.append(
            {
                **strategy.get_info(),
                "ranges": [item.to_dict() for group in ranges.values() for item in group],
                "defaults": strategy.get_parameters(),
            }
        )
    defaults = BacktestInput().model_dump()
    session = PARAMETERS / "last_session.json"
    if session.exists():
        try:
            saved = read_json(session)
            original = saved.get("backtest", {})
            mapping = {
                "capital": "initial_capital",
                "data_limit": "data_num",
                "stop_loss": "stop_loss_pct",
                "take_profit": "take_profit_pct",
            }
            for key, value in original.items():
                target = mapping.get(key, key)
                if target == "strategy":
                    value = next(
                        (row["name"] for row in strategies if row["display_name"] == value), value
                    )
                if target in defaults:
                    defaults[target] = value
            defaults["position_size"] = (
                original.get("position_size", defaults["position_size"] * 100) / 100
            )
            defaults["strategy_params"] = saved.get("strategy_params", {})
            defaults = BacktestInput.model_validate(defaults).model_dump()
        except (OSError, ValueError):
            defaults = BacktestInput().model_dump()
    return clean(
        {
            "engine": "legacy",
            "research_api": "/api/research",
            "strategies": strategies,
            "defaults": defaults,
            "intervals": [*SECOND_INTERVAL_TO_SECONDS, *INTERVAL_MAP],
            "symbols": [
                "BTCUSDT",
                "ETHUSDT",
                "SOLUSDT",
                "BNBUSDT",
                "XRPUSDT",
                "DOGEUSDT",
                "ADAUSDT",
                "AVAXUSDT",
                "TRXUSDT",
                "LINKUSDT",
                "LTCUSDT",
                "BCHUSDT",
                "MATICUSDT",
                "WIFUSDT",
                "PEPEUSDT",
                "1000BONKUSDT",
                "SUIUSDT",
                "APTUSDT",
                "ARBUSDT",
                "OPUSDT",
            ],
            "version": VERSION,
            "parameter_directory": str(PARAMETERS),
        }
    )


@app.get("/api/jobs")
def jobs(request: Request):
    return manager(request).list()


@app.post("/api/jobs", status_code=202)
def submit_job(payload: JobInput, request: Request):
    adapters = {
        "backtest": WebBacktest,
        "optimization": OptimizationInput,
        "holdout": HoldoutInput,
    }
    try:
        if payload.kind in adapters:
            settings = adapters[payload.kind].model_validate(payload.config)
            specification = settings.model_dump(mode="json")
        else:
            artifact_settings = ArtifactInput.model_validate(payload.config)
            source_job = artifact_settings.source_job
            handle = manager(request)
            source = handle.get(source_job)
            artifact_directory = handle.directory(source_job)
            if (
                source["status"] != "completed"
                or not (artifact_directory / "artifact.pkl").exists()
            ):
                raise ValueError("请先完成一次普通回测或独立测试")
            specification = {
                **artifact_settings.model_dump(),
                "artifact_directory": str(artifact_directory),
            }
    except ValidationError as exc:
        raise HTTPException(422, detail=json.loads(exc.json())) from exc
    return manager(request).submit(payload.kind, specification)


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


@app.get("/api/parameters")
def parameter_library():
    rows, errors = [], []
    paths = sorted(PARAMETERS.rglob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    for path in paths:
        if path.name in ("last_session.json", "equity_history.json"):
            continue
        try:
            records = read_parameter_file(path)
            for index, row in enumerate(records):
                row["id"] = f"{path.relative_to(PARAMETERS).as_posix()}#{index}"
                if row["context"]:
                    document = read_json(path)
                    row["original_candidate"] = document["params"][index]
            rows.extend(records)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append({"file": path.name, "message": str(exc)})
    return clean({"items": rows, "errors": errors})


@app.post("/api/parameters/save")
def save_parameters(payload: SaveInput, request: Request):
    state = manager(request).get(payload.job_id)
    directory = manager(request).directory(payload.job_id)
    result_path = directory / "result.json"
    if not result_path.exists():
        raise HTTPException(409, "任务尚无可保存的结果")
    result = read_json(result_path)
    name = file_name(payload.name)
    if state["kind"] == "optimization":
        candidates = result["top_results"]
        if not payload.candidates or any(
            index < 0 or index >= len(candidates) for index in payload.candidates
        ):
            raise ValueError("请选择有效的候选参数")
        context = result["selection_context"]
        document = {
            "name": name,
            "created_at": datetime.now().astimezone().isoformat(),
            "strategy": context["strategy"],
            "symbol": context["symbol"],
            "optimization_method": result["optimization_method"],
            "selection_context": context,
            "params": [candidates[index] for index in payload.candidates],
        }
        target = PARAMETERS / (name + ".json")
    elif "configuration" in result:
        document = {
            "name": name,
            "saved_at": datetime.now().astimezone().isoformat(),
            **result["configuration"],
            "strategy": result["strategy"],
            "strategy_params": result["strategy_params"],
        }
        target = PARAMETERS / "custom_strategies" / (name + ".json")
    else:
        raise ValueError("此任务没有可保存的策略配置")
    if target.exists():
        raise HTTPException(409, "同名配置已存在，请换一个名称")
    try:
        atomic_json(target, document, exclusive=True)
    except FileExistsError as exc:
        raise HTTPException(409, "同名配置已存在，请换一个名称") from exc
    return {"path": str(target), "name": name}


@app.get("/api/parameters/download/{relative_path:path}")
def download_parameters(relative_path: str):
    path = (PARAMETERS / relative_path).resolve()
    if (
        not path.is_relative_to(PARAMETERS.resolve())
        or path.suffix != ".json"
        or not path.is_file()
    ):
        raise HTTPException(404, "参数文件不存在")
    return FileResponse(path, media_type="application/json", filename=path.name)


@app.post("/api/parameters/import")
def import_parameters(payload: dict):
    name = file_name(payload["name"])
    # The exclusive hard link must stay on the destination filesystem.
    temporary = PARAMETERS / (".import_" + uuid4().hex + ".tmp")
    try:
        atomic_json(temporary, payload["document"])
        read_parameter_file(temporary)
        target = PARAMETERS / (name + ".json")
        if target.exists():
            raise HTTPException(409, "同名配置已存在，请换一个名称")
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(temporary, target)
        except FileExistsError as exc:
            raise HTTPException(409, "同名配置已存在，请换一个名称") from exc
        return {"path": str(target)}
    finally:
        temporary.unlink(missing_ok=True)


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


@app.get("/api/versions")
def versions():
    return clean({"current": VERSION, "history": VERSION_HISTORY})


@app.get("/api/equity-history")
def equity_history():
    import pandas as pd

    path = PARAMETERS / "equity_history.json"
    points = []
    if path.exists():
        document = read_json(path)
        for item in document.get("points", []):
            timestamp = pd.Timestamp(item["time"])
            if timestamp.tzinfo is None:
                timestamp = timestamp.tz_localize("Asia/Shanghai")
            points.append({"time": int(timestamp.timestamp()), "value": float(item["equity"])})
    # Same-second account refreshes represent updates of the same chart point.
    points = list({point["time"]: point for point in points}.values())
    return {"points": sorted(points, key=lambda point: point["time"])}


@app.post("/api/live/connect", status_code=202)
def connect_live(payload: LiveInput, request: Request):
    return manager(request).submit("live", payload.model_dump())


@app.post("/api/live/{identifier}/{action}")
def command_live(identifier: str, action: str, request: Request):
    if action not in ("start", "stop", "refresh", "disconnect"):
        raise HTTPException(404, "未知操作")
    if action == "disconnect":
        return manager(request).cancel(identifier)
    manager(request).command(identifier, action)
    return {"accepted": True}


dist = WEB_ROOT / "frontend" / "dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=str(dist), html=True), name="frontend")
