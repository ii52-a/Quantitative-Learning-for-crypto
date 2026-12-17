"""Task entry points. Each task runs in a spawned Python process."""

import os
import queue
import threading
import traceback
from pathlib import Path

from quantlab.infrastructure.audit import AuditRun, _process_identity
from web_quant.backend.common import atomic_json, clean


class PipeEvents:
    """Synchronous child-to-parent events, without a Queue feeder to join on exit."""

    def __init__(self, connection):
        self.connection = connection

    def put(self, message, timeout=None):
        self.connection.send(message)

    def cancel_join_thread(self):
        # Kept for the parent-loss path; a Pipe has no background feeder thread.
        pass

    def close(self):
        self.connection.close()


def run_research(kind, spec, directory, emit, stop):
    if kind == "preview":
        from web_quant.backend.mapping import run_preview

        return run_preview(spec, Path(directory), emit, stop)
    if kind in ("search", "experiment"):
        from web_quant.backend.research import run_job

        result = run_job(kind, spec, emit, stop, Path(directory).name)
        atomic_json(Path(directory) / "result.json", result)
        return result
    raise ValueError("Unsupported research job")


def task_entry(kind, spec, directory, events, stop):
    """The only multiprocessing entry point. All API data stays JSON serializable."""
    directory = Path(directory)
    metadata = {key: value for key, value in spec.items() if key not in ("api_key", "api_secret")}
    parent_pid = os.getppid()
    parent_identity = _process_identity(parent_pid)
    orphaned = threading.Event()
    finished = threading.Event()

    def parent_lost():
        identity = _process_identity(parent_pid)
        return identity != "unknown" and identity != parent_identity

    def watch_parent():
        while not finished.wait(0.5):
            if parent_lost():
                orphaned.set()
                stop.set()
                events.cancel_join_thread()
                return

    def enqueue(message):
        while not orphaned.is_set():
            try:
                events.put(message, timeout=0.25)
                return
            except queue.Full:
                if parent_lost():
                    orphaned.set()
                    stop.set()
                    events.cancel_join_thread()

    threading.Thread(target=watch_parent, name="parent-watch", daemon=True).start()
    try:
        with AuditRun("web_" + kind, metadata) as audit:

            def emit(event_type, value):
                audit.event(event_type, value=value)
                enqueue({"type": event_type, "data": clean(value)})

            emit("audit", str(audit.path))
            emit("started", {"pid": os.getpid()})
            try:
                if stop.is_set():
                    raise InterruptedError("任务已取消")
                from quantlab.application.records import result_market

                result = run_research(kind, spec, directory, emit, stop)
                market = result_market(result)
                if stop.is_set():
                    raise InterruptedError("任务已取消")
                emit(
                    "completed",
                    {"has_result": (directory / "result.json").exists(), "market": market},
                )
            except InterruptedError as exc:
                audit.outcome = "interrupted" if orphaned.is_set() else "cancelled"
                if orphaned.is_set():
                    audit.event("parent_lost", parent_pid=parent_pid)
                emit("cancelled", str(exc))
            except Exception as exc:
                audit.outcome = "failed"
                emit("error", {"message": str(exc), "traceback": traceback.format_exc()})
    except Exception as exc:
        enqueue(
            {"type": "error", "data": {"message": str(exc), "traceback": traceback.format_exc()}}
        )
    finally:
        if parent_lost():
            events.cancel_join_thread()
        finished.set()
        events.close()
