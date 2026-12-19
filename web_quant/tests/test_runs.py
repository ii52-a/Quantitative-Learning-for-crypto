"""F04.1 contract shared by CLI, search, experiments and the Web console."""

import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from threading import Event

import pytest
from fastapi.testclient import TestClient

from quantlab.application import experiments, search
from quantlab.application.plans import generate
from quantlab.data.catalog import ingest
from quantlab.data.sources import sample
from quantlab.domain.experiments import Experiment
from quantlab.infrastructure.activity import Activity, track_cli_task
from quantlab.infrastructure.settings import workspace
from quantlab.infrastructure.store import TrialStore
from web_quant.backend.app import app
from web_quant.backend.research import run_job


@pytest.fixture
def plan():
    ingest(
        workspace(),
        "eth",
        "ETHUSDT",
        "sample",
        sample(6000, 1735689600000),
        periods=["5m"],
        synthetic=True,
    )
    return generate("one", "eth", None, "1m", ["5m"], ["ema"], [6, 9], "grid", 2, 42)


def cli(*args):
    return subprocess.check_output([sys.executable, "-m", "quantlab", *args], text=True, timeout=45)


def test_cursors_lineage_and_reuse(plan):
    root = workspace()
    cfg = root / "input.json"
    cfg.write_text(plan.model_copy(update={"origin": "user"}).model_dump_json())
    rows = [
        json.loads(line)
        for line in cli(
            "search", "run", "--config", str(cfg), "--actor", "agent", "--jsonl"
        ).splitlines()
    ]
    assert len(rows) == 2 and "run_id" not in rows[0]
    web = TestClient(app)
    (first,) = web.get("/api/runs?actor=agent&study=one&channel=cli").json()["items"]
    assert first["origin"] == "user" and first["created"] == 2
    path = "/api/runs/" + first["run_id"] + "/events"
    page = web.get(path + "?limit=2").json()
    assert page["more"] and [r["kind"] for r in page["items"]] == ["started", "pinned"]
    cursor = page["next_after"]
    events = [
        json.loads(line)
        for line in cli(
            "runs", "watch", first["run_id"], "--after", str(cursor), "--jsonl"
        ).splitlines()
    ]
    assert [e["kind"] for e in events] == ["proposed", "checkpoint"] * 2 + ["completed"]
    sse = web.get(
        path + "?limit=1", headers={"accept": "text/event-stream", "last-event-id": str(cursor)}
    ).text
    assert [
        json.loads(s[6:]) for s in sse.splitlines() if s.startswith("data: {") and s != "data: {}"
    ] == events
    assert web.get(path + "?tail=true&limit=2").json()["items"] == events[-2:]
    item = events[1]["payload"]
    assert item["trial_id"] == rows[0]["trial_id"]
    assert (
        web.get("/api/mapping/evaluations/" + item["evaluation_id"]).json()["folds"]
        == rows[0]["folds"]
    )
    assert web.get(path + "?limit=501").status_code == 422
    assert web.get("/api/runs/unknown/events").status_code == 404

    run_job(
        "search",
        {**plan.model_dump(), "origin": "user", "budget": 3},
        lambda *args: None,
        Event(),
        "job",
    )
    (latest,) = json.loads(cli("runs", "list", "--channel", "web", "--json"))["items"]
    assert latest["job_id"] == "job" and latest["parent_run_id"] == first["run_id"]
    assert latest["previous"] == 2 and latest["committed"] == 1
    search.run(root, plan.model_copy(update={"study_id": "two"}))
    (reused,) = Activity(root).listing(study="two")["items"]
    assert reused["created"] == 0 and reused["reused"] == 2 and reused["actor"] == "unknown"


def test_interrupted_outbox_replay_and_resume(plan):
    root = workspace()
    # Exit immediately after commit, before publication. No Python cleanup or finally.
    script = """
import os,sys
from quantlab.application.search import run
from quantlab.domain.search import SearchPlan
from quantlab.infrastructure.activity import Run
from quantlab.infrastructure.settings import workspace
Run._pump=lambda self:None
run(workspace(),SearchPlan.model_validate_json(sys.argv[1]),on_result=lambda row:os._exit(42))
"""
    child = subprocess.run([sys.executable, "-c", script, plan.model_dump_json()], timeout=45)
    assert child.returncode == 42
    activity = Activity(root)
    source = root / "search/one.sqlite3"
    with closing(sqlite3.connect(source)) as db, db:
        pending = db.execute("SELECT * FROM run_outbox").fetchall()
        assert len(pending) == 2
        (old,) = activity.listing()["items"]
        assert old["status"] == "interrupted" and old["committed"] == 1
        # Simulate a lost acknowledgement and re-deliver the same two entries.
        db.executemany("INSERT INTO run_outbox VALUES (?,?,?,?,?)", pending)
    activity.publish(source, old["run_id"])
    assert [e["kind"] for e in activity.events(old["run_id"])["items"]] == [
        "started",
        "pinned",
        "proposed",
        "checkpoint",
        "interrupted",
    ]
    search.run(root, plan)
    new, old = activity.listing()["items"]
    assert new["parent_run_id"] == old["run_id"]
    assert new["committed"] == old["committed"] == 1
    assert search.report(root, "one")["completed"] == 2


def test_experiment_parent_and_failure_without_exception_text(monkeypatch):
    root = workspace()
    store = TrialStore(root)
    req = Experiment(study_id="test", origin="user", hypothesis="public")
    (row,) = experiments.run(req, store, actor="agent")
    activity = Activity(root)

    def fail(*args):
        raise RuntimeError("private text")

    monkeypatch.setattr(experiments, "prepare_batch", fail)
    with pytest.raises(RuntimeError):
        list(experiments.run(req.model_copy(update={"parent_trial_id": row.trial_id}), store))
    new, old = activity.listing()["items"]
    assert new["parent_run_id"] == old["run_id"]
    assert new["status"] == "failed" and not old["created"] and old["committed"] == 1
    assert "private text" not in json.dumps(activity.events(new["run_id"]))


def test_active_lease_and_cancellation(plan):
    root = workspace()
    activity = Activity(root)

    def cancel(row):
        with activity.connect() as db:
            db.execute("UPDATE runs SET heartbeat_ms=0")
        (active,) = activity.listing()["items"]
        assert active["stale"] and active["status"] == "running"
        raise InterruptedError()

    with pytest.raises(InterruptedError):
        search.run(root, plan, on_result=cancel)
    (run,) = activity.listing()["items"]
    assert run["status"] == "cancelled" and run["committed"] == 1


def test_cli_killed_mid_experiment_only_closes_its_trial():
    script = """
import os
from quantlab.application import experiments
from quantlab.domain.experiments import Experiment
from quantlab.infrastructure.store import TrialStore
from quantlab.infrastructure.settings import workspace
prepare=experiments.prepare_batch
experiments.prepare_batch=lambda *args:(lambda spec:os._exit(42), prepare(*args)[1])
list(experiments.run(Experiment(study_id="lost",origin="user",hypothesis="test"),TrialStore(workspace())))
"""
    child = subprocess.run([sys.executable, "-c", script], timeout=45)
    assert child.returncode == 42
    root = workspace()
    activity = Activity(root)
    (run,) = activity.listing()["items"]
    assert run["status"] == "interrupted"
    (trial,) = TrialStore(root).recent("lost", 1)
    assert trial.status == "failed" and trial.error == "OwnerLost"
    assert activity.events(run["run_id"])["items"][-2]["kind"] == "trial_failed"


def test_cli_data_task_visible_in_runs():
    root = workspace()
    web = TestClient(app)
    with track_cli_task(
        root,
        "eth-perp",
        "data_download",
        hypothesis="下载 ETHUSDT 行情",
        symbol="ETHUSDT",
        periods=["1m", "15m"],
    ) as run_id:
        live = web.get("/api/runs?status=running").json()["items"]
        assert any(r["run_id"] == run_id and r["kind"] == "data_download" for r in live)
    done = web.get("/api/runs?study=eth-perp").json()["items"]
    assert len(done) == 1
    assert done[0]["run_id"] == run_id
    assert done[0]["status"] == "completed"
    assert done[0]["channel"] == "cli"
    assert done[0]["actor"] == "agent"
    assert done[0]["symbol"] == "ETHUSDT"
