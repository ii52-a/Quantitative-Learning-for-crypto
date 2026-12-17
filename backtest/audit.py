"""Compressed, per-run audit logs with durable terminal status."""

import ctypes
import gzip
import json
import math
import os
import threading
import traceback
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from functools import wraps
from pathlib import Path
from time import monotonic
from uuid import uuid4

import pandas as pd

AUDIT_DIR = Path(
    os.environ.get(
        "QUANTLAB_AUDIT_DIR", Path(__file__).resolve().parent.parent / "Logs" / "backtests"
    )
)
_current_run = ContextVar("backtest_audit", default=None)


def _json_value(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return {
            "rows": len(value),
            "start": str(value.index[0]) if len(value) else None,
            "end": str(value.index[-1]) if len(value) else None,
        }
    if hasattr(value, "to_dict"):
        return _json_value(value.to_dict())
    if is_dataclass(value):
        return {field.name: _json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if hasattr(value, "item"):
        return _json_value(value.item())
    return str(value)


def _process_identity(pid):
    """Return a process birth identifier, or None when the process has exited."""
    if os.name == "nt":
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.GetProcessTimes.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
        )
        kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return "unknown" if ctypes.get_last_error() == 5 else None
        try:
            exit_code = wintypes.DWORD()
            if (
                kernel.GetExitCodeProcess(handle, ctypes.byref(exit_code))
                and exit_code.value != 259
            ):
                return None
            times = [wintypes.FILETIME() for _ in range(4)]
            if kernel.GetProcessTimes(handle, *(ctypes.byref(item) for item in times)):
                return str((times[0].dwHighDateTime << 32) + times[0].dwLowDateTime)
            return "unknown"
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        stat = Path(f"/proc/{pid}/stat")
        return stat.read_text().rsplit(")", 1)[1].split()[19] if stat.exists() else "alive"
    except PermissionError:
        return "unknown"
    except ProcessLookupError:
        return None


def _write_status(path, status):
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        temporary.write_text(
            json.dumps(_json_value(status), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def recover_interrupted_runs():
    """Leave active processes alone and flag runs whose owning process disappeared."""
    recovered = []
    for path in AUDIT_DIR.glob("*.status.json"):
        try:
            status = json.loads(path.read_text(encoding="utf-8"))
            if status.get("status") != "running":
                continue
            identity = _process_identity(status["pid"])
            if identity == "unknown" or identity == status.get("process_identity"):
                continue
            status.update(
                status="interrupted",
                recovered_at=datetime.now(UTC).isoformat(),
                reason="Owning process exited before writing a terminal status",
            )
            _write_status(path, status)
            recovered.append(str(path))
        except (OSError, ValueError, KeyError):
            continue
    return recovered


class AuditRun:
    def __init__(self, kind, metadata):
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        self.run_id = (
            datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid4().hex[:8]
        )
        self.path = AUDIT_DIR / f"{self.run_id}_{kind}.log.gz"
        self.status_path = self.path.with_suffix("").with_suffix(".status.json")
        self.status = {
            "run_id": self.run_id,
            "parent_run_id": _current_run.get(),
            "kind": kind,
            "status": "running",
            "pid": os.getpid(),
            "process_identity": _process_identity(os.getpid()),
            "started_at": datetime.now(UTC).isoformat(),
            "log_path": str(self.path),
        }
        self.outcome = None
        self._lock = threading.RLock()
        self._pending = []
        self._last_flush = monotonic()
        self._file = self.path.open("xb")
        self._token = None
        try:
            _write_status(self.status_path, self.status)
            self.event("started", metadata=metadata)
            self._flush()
        except BaseException:
            self._file.close()
            raise

    def __enter__(self):
        self._token = _current_run.set(self.run_id)
        return self

    def event(self, event, **details):
        record = {
            "time": datetime.now(UTC).isoformat(),
            "run_id": self.run_id,
            "event": event,
            **details,
        }
        line = json.dumps(_json_value(record), ensure_ascii=False, allow_nan=False) + "\n"
        with self._lock:
            self._pending.append(line)
            if monotonic() - self._last_flush >= 1 or len(self._pending) >= 256:
                self._flush()

    def _flush(self):
        if self._pending:
            # Complete gzip members keep previously flushed batches readable after a crash.
            self._file.write(gzip.compress("".join(self._pending).encode("utf-8"), compresslevel=3))
            self._file.flush()
            self._pending.clear()
        self._last_flush = monotonic()

    def __exit__(self, exc_type, exc, tb):
        try:
            outcome = self.outcome or "completed"
            if exc is not None:
                outcome = "cancelled" if isinstance(exc, InterruptedError) else "failed"
                self.event(
                    "exception",
                    error=str(exc),
                    traceback="".join(traceback.format_exception(exc_type, exc, tb)),
                )
            self.event("finished", status=outcome)
            self._flush()
            self.status.update(status=outcome, ended_at=datetime.now(UTC).isoformat())
            _write_status(self.status_path, self.status)
        finally:
            self._file.close()
            if self._token is not None:
                _current_run.reset(self._token)


def audited_worker(kind):
    """Capture the full GUI task, including loading data before the engine starts."""

    def decorate(run):
        @wraps(run)
        def wrapped(worker):
            from PyQt5.QtCore import Qt

            metadata = getattr(worker, "config", getattr(worker, "_config", None))
            if metadata is None:
                metadata = {"context": worker.context, "candidate": worker.candidate}
            try:
                audit = AuditRun(kind, metadata)
            except Exception as exc:
                message = f"无法创建审核日志: {exc}"
                if hasattr(worker, "error"):
                    worker.error.emit(message)
                else:
                    worker.result_ready.emit({"error": message})
                return
            with audit:
                worker.audit_log.emit(str(audit.path))
                connections = []

                def failed(text):
                    audit.outcome = "failed"
                    audit.event("error", message=text)

                def cancelled():
                    audit.outcome = "cancelled"
                    audit.event("cancel_requested")

                def result(value):
                    audit.event("result", result=value)
                    if isinstance(value, dict) and any(key.endswith("error") for key in value):
                        audit.outcome = "failed"

                for name in ("progress", "trade_log", "log_message", "iteration_log", "status"):
                    signal = getattr(worker, name, None)
                    if signal is not None:

                        def progress(*args, channel=name):
                            audit.event(channel, values=args)

                        signal.connect(progress, Qt.DirectConnection)
                        connections.append((signal, progress))
                for name, handler in (
                    ("error", failed),
                    ("cancelled", cancelled),
                    ("result_ready", result),
                ):
                    signal = getattr(worker, name, None)
                    if signal is not None:
                        signal.connect(handler, Qt.DirectConnection)
                        connections.append((signal, handler))
                try:
                    return run(worker)
                finally:
                    if worker.isInterruptionRequested() or getattr(worker, "_stopped", False):
                        audit.outcome = "cancelled"
                        audit.event("cancel_requested")
                    for signal, handler in connections:
                        signal.disconnect(handler)

        return wrapped

    return decorate
