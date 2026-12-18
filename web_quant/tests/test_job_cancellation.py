"""Cancellation regressions with real spawned workers and blocked event writers."""

import time
from pathlib import Path

from quantlab.infrastructure.settings import workspace
from web_quant.backend.common import read_json
from web_quant.backend.jobs import TERMINAL, JobManager


def cancellation_worker(kind, spec, directory, events, stop):
    from quantlab.infrastructure import audit

    audit.AUDIT_DIR = Path(directory) / "audit"
    with audit.AuditRun("cancellation_test", {}) as run:
        events.put({"type": "audit", "data": str(run.path)})
        events.put({"type": "started", "data": {"pid": run.status["pid"]}})
        events.put({"type": "progress", "data": {"phase": "ready", "current": 0, "total": 1}})
        mode = spec.get("mode", "complete")
        if mode == "hang":
            time.sleep(3600)  # Deliberately ignore cooperative cancellation.
        elif mode == "terminal_hang":
            events.put({"type": "cancelled", "data": "cancelled before cleanup"})
            time.sleep(3600)
        elif mode == "flood":
            index = 0
            while not stop.is_set():
                events.put(
                    {
                        "type": "progress",
                        "data": {
                            "phase": "ready",
                            "current": index,
                            "total": 1000000,
                            "payload": "x" * 100000,
                        },
                    }
                )
                index += 1
            # A late event must not change the cancellation message/status.
            events.put({"type": "log", "data": "late progress message"})
            run.outcome = "cancelled"
            events.put({"type": "cancelled", "data": "cooperatively cancelled"})
        else:
            events.put({"type": "completed", "data": {"has_result": False}})
    events.close()


def await_state(manager, identifier, predicate, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = manager.get(identifier)
        if predicate(state):
            return state
        assert manager.monitor.is_alive(), "scheduler stopped"
        time.sleep(0.025)
    raise AssertionError(manager.get(identifier))


def ready(manager, identifier):
    return await_state(
        manager, identifier, lambda state: state.get("progress", {}).get("phase") == "ready"
    )


def test_stuck_cancel_has_deadline_releases_slot_and_finalizes_audit(tmp_path):
    manager = JobManager(
        tmp_path / "jobs", max_workers=1, cancel_timeout=0.3, worker_target=cancellation_worker
    )
    try:
        blocked = manager.submit("search", {"study_id": "hang", "mode": "hang"})["id"]
        ready(manager, blocked)
        queued = manager.submit("search", {"study_id": "next"})["id"]
        started = time.monotonic()
        first = manager.cancel(blocked)
        assert first["status"] == "cancelling"
        time.sleep(0.15)
        again = manager.cancel(blocked)
        assert again["cancel_requested_at"] == first["cancel_requested_at"]
        state = await_state(manager, blocked, lambda row: row["status"] == "cancelled", timeout=4)
        assert time.monotonic() - started < 3
        assert state["forced_termination"]
        status_path = Path(state["audit_path"]).with_suffix("").with_suffix(".status.json")
        status = read_json(status_path)
        assert status["status"] == "cancelled"
        assert status["forced_termination"]
        next_state = await_state(manager, queued, lambda row: row["status"] in TERMINAL)
        assert next_state["status"] == "completed"
    finally:
        manager.shutdown()


def test_event_flood_does_not_block_cancel_or_readers(tmp_path):
    manager = JobManager(tmp_path / "jobs", cancel_timeout=2, worker_target=cancellation_worker)
    try:
        identifier = manager.submit("experiment", {"study_id": "flood", "mode": "flood"})["id"]
        ready(manager, identifier)
        time.sleep(0.2)
        started = time.monotonic()
        result = manager.cancel(identifier)
        assert result["status"] == "cancelling"
        assert time.monotonic() - started < 1
        state = await_state(
            manager, identifier, lambda row: row["status"] == "cancelled", timeout=5
        )
        assert state["message"] != "late progress message"
        assert manager.monitor.is_alive()
    finally:
        manager.shutdown()


def test_worker_final_event_cannot_hold_slot_or_shutdown_forever(tmp_path):
    manager = JobManager(
        tmp_path / "jobs",
        max_workers=1,
        cancel_timeout=0.3,
        worker_target=cancellation_worker,
    )
    try:
        identifier = manager.submit(
            "search", {"study_id": "terminal_hang", "mode": "terminal_hang"}
        )["id"]
        await_state(manager, identifier, lambda row: row["status"] == "cancelled")
        following = manager.submit("search", {"study_id": "next"})["id"]
        state = await_state(manager, following, lambda row: row["status"] in TERMINAL, timeout=15)
        assert state["status"] == "completed"
        stuck = manager.submit("experiment", {"study_id": "stuck", "mode": "hang"})["id"]
        ready(manager, stuck)
        started = time.monotonic()
        manager.shutdown()
        assert time.monotonic() - started < 4
        assert not manager.monitor.is_alive()
        assert manager.get(stuck)["status"] == "cancelled"
    finally:
        if not manager._ownership.closed:
            manager.shutdown()


def test_cancellation_message_survives_late_progress_and_terminal_is_final(tmp_path):
    manager = JobManager(tmp_path / "jobs")
    try:
        state = {"id": "unit", "status": "cancelling", "message": "cancel requested", "logs": []}
        manager._consume(state, {"type": "log", "data": "late log"})
        manager._consume(state, {"type": "started", "data": {"pid": 123}})
        assert state["status"] == "cancelling"
        assert state["message"] == "cancel requested"
        manager._consume(state, {"type": "completed", "data": {"has_result": True}})
        assert state["status"] == "cancelled"
        manager._consume(state, {"type": "error", "data": {"message": "late error"}})
        assert state["status"] == "cancelled"
        assert state["has_result"]
    finally:
        manager.shutdown()


def test_api_cancel_responds_then_reaches_terminal_state(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from web_quant.backend import app as api_module

    monkeypatch.setattr(
        api_module,
        "JobManager",
        lambda: JobManager(
            tmp_path / "jobs",
            cancel_timeout=0.3,
            worker_target=cancellation_worker,
        ),
    )
    with TestClient(api_module.app) as client:
        identifier = client.post(
            "/api/research/experiments",
            json=dict(study_id="cancel", origin="user", hypothesis="cancel"),
        ).json()["id"]
        ready(client.app.state.manager, identifier)
        # The custom worker exits normally unless explicitly asked to hang;
        # submit the hung worker through the same manager used by HTTP routes.
        identifier = client.app.state.manager.submit(
            "search", {"study_id": "hang", "mode": "hang"}
        )["id"]
        ready(client.app.state.manager, identifier)
        started = time.monotonic()
        response = client.post("/api/jobs/" + identifier + "/cancel")
        assert response.status_code == 200
        assert response.json()["status"] == "cancelling"
        assert time.monotonic() - started < 1
        with client.websocket_connect("/api/ws/jobs/" + identifier) as socket:
            deadline = time.monotonic() + 5
            while True:
                state = socket.receive_json()
                if state["status"] == "cancelled":
                    break
                assert time.monotonic() < deadline
        assert client.get("/api/jobs/" + identifier).json()["status"] == "cancelled"
        assert client.get("/api/health").status_code == 200


def test_restart_preserves_requested_cancellation_and_waiting_work(tmp_path):
    from web_quant.backend.common import atomic_json

    directory = tmp_path / "jobs" / "cancelled-before-restart"
    atomic_json(
        directory / "job.json",
        {
            "id": directory.name,
            "kind": "experiment",
            "status": "cancelling",
            "version": 1,
            "workspace": str(workspace()),
            "created_at": "2026-11-13T00:00:00+00:00",
            "logs": [],
        },
    )
    waiting = tmp_path / "jobs" / "waiting-before-restart"
    atomic_json(
        waiting / "job.json",
        {
            "id": waiting.name,
            "kind": "search",
            "status": "queued",
            "version": 1,
            "workspace": str(workspace()),
            "created_at": "2026-11-13T00:00:00+00:00",
            "logs": [],
            "config": {},
        },
    )
    manager = JobManager(tmp_path / "jobs", worker_target=cancellation_worker)
    try:
        assert manager.get(directory.name)["status"] == "cancelled"
        state = await_state(manager, waiting.name, lambda row: row["status"] in TERMINAL)
        assert state["status"] == "completed"
    finally:
        manager.shutdown()
