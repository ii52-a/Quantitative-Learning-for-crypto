"""The same pinned market, trial store and search checkpoints must work in both clients."""

import json
import subprocess
import sys
import time

import pytest
from fastapi.testclient import TestClient

from web_quant.backend import app as backend
from web_quant.backend.jobs import JobManager


def cli(*args):
    result = subprocess.run(
        [sys.executable, "-m", "quantlab", *args, "--json"],
        check=True,
        text=True,
        capture_output=True,
        timeout=45,
    )
    return json.loads(result.stdout)


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "JobManager", lambda: JobManager(tmp_path / "jobs"))
    cli("data", "sample")
    with TestClient(backend.app) as client:
        yield client


def complete(web, response):
    assert response.status_code == 202, response.text
    url = "/api/jobs/" + response.json()["id"]
    for _ in range(300):
        task = web.get(url).json()
        if task["status"] in ("failed", "completed", "cancelled", "interrupted"):
            assert task["status"] == "completed", task.get("error")
            return web.get(url + "/result").json()
        time.sleep(0.1)
    pytest.fail("task timed out")


def test_identical_experiment_and_records(web):
    version = web.get("/api/research/markets").json()[0]["version"]
    payload = {
        "study_id": "web-pair",
        "origin": "user",
        "hypothesis": "same",
        "market": {"dataset": "demo", "interval": "1m", "version": version},
        "bars": 500,
        "confirm": ["5m"],
        "leverage": 1,
        "slippage_bps": 2,
    }
    row = complete(web, web.post("/api/research/experiments", json=payload))["trials"][0]
    assert cli("experiment", "inspect", row["trial_id"]) == row
    other = cli(
        "experiment",
        "run",
        "--study",
        "web-pair",
        "--origin",
        "user",
        "--hypothesis",
        "same",
        "--dataset",
        "demo",
        "--dataset-version",
        version,
        "--confirm",
        "5m",
        "--leverage",
        "1",
        "--slippage-bps",
        "2",
        "--bars",
        "500",
    )[0]
    assert other["scenario_id"] == row["scenario_id"] and other["summary"] == row["summary"]
    assert web.get("/api/research/experiments/" + other["trial_id"]).json() == other
    assert web.get("/api/research/experiments?study=web-pair").json() == [other, row]
    url = "/api/research/experiments"
    child = complete(
        web,
        web.post(
            url, json={**payload, "parent_trial_id": other["trial_id"], "candidates": [{"fast": 8}]}
        ),
    )["trials"][0]
    timeline = web.get(url + "?study=web-pair&lineage=true").json()
    assert [r["created_via"] for r in timeline] == ["web", "cli", "web"]
    assert timeline[0]["changes"]["params"] == [
        other["scenario"]["params"],
        child["scenario"]["params"],
    ]
    trace = web.get(url + "/" + child["trial_id"] + "/replay").json()
    assert trace["summary"] == child["summary"] and len(trace["conditions"]["多 5m"]) == 500


def test_shared_search_budget_and_seal(web):
    plan = cli(
        "search",
        "plan",
        "--study",
        "pair",
        "--periods",
        "6:12:3",
        "--indicator",
        "ema",
        "--budget",
        "2",
    )
    plan["min_trades"] = 0
    url = "/api/research/searches"
    assert complete(web, web.post(url, json=plan))["completed"] == 2
    before = cli("search", "run", "--study", "pair", "--budget", "3")
    assert web.get(url + "/pair").json() == before
    for _ in range(2):
        result = complete(web, web.post(url + "/pair/resume", json={"budget": 4}))
        assert result["completed"] == 4
    assert result == cli("search", "rank", "--study", "pair")
    assert web.get(url + "/pair/trials").json() == cli("search", "inspect", "--study", "pair")
    final = cli("search", "finalize", "--study", "pair")
    assert web.get(url + "/pair").json()["final"] == final
    assert web.post(url + "/pair/resume", json={"budget": 5}).status_code == 422
    assert web.get(url + "/missing").status_code == 404
    assert web.post(url, json={**plan, "strategy": {}}).status_code == 422


def plan_for(study="sample", size=2):
    def condition(period):
        return {
            "op": "cross_up",
            "left": {"indicator": "close"},
            "right": {"indicator": "ema", "period": period},
        }

    return dict(
        study_id=study,
        origin="agent",
        hypothesis="rolling",
        market={"dataset": "demo", "interval": "1m"},
        strategy={
            "entry": {
                "op": "all",
                "rules": [
                    condition("$x"),
                    {"op": "gt", "left": {"indicator": "close", "interval": "5m"}, "right": 0},
                ],
            },
            "exit": {**condition("$y"), "op": "cross_down"},
        },
        method="grid",
        space={"x": list(range(6, 6 + size)), "y": list(range(8, 8 + size))},
        budget=50000,
        min_trades=0,
    )


def test_preflight_progress_replay_and_finalize(web):
    from quantlab.infrastructure.search_store import SearchStore
    from quantlab.infrastructure.settings import workspace

    url = "/api/research/searches"
    study = url + "/sample"
    plan = plan_for()
    plan["space"]["x"].append(6)
    with SearchStore(workspace(), "sample").writer():
        assert "conflict" in web.post(url, json=plan).text
    job = web.post(url, json=plan)
    assert web.post(url, json=plan).status_code == 422
    report = complete(web, job)
    assert report["unique"] == report["completed"] == 4
    assert web.get("/api/jobs/" + job.json()["id"]).json()["progress"]["total"] == 4
    cached = web.post(url, json=plan)
    assert cached.json().get("status") == "completed", cached.text
    assert web.post(url, json={**plan, "seed": 1}).status_code == 422
    assert web.get(url + "?q=rolling&limit=1").json()[0]["created_via"] == "web"
    assert not web.get(url + "?q=rolling&offset=1").json()
    heat = web.get(study + "/heatmap?x=x&y=y").json()
    assert len(heat) == 4 and max(c["score"] for c in heat) == report["ranking"][0]["score"]
    winner = report["ranking"][0]
    replay = study + "/trials/" + winner["trial_id"] + "/replay"
    trace = web.get(replay + "?fold=1").json()
    assert trace["summary"] == winner["folds"][1]["validation"]
    assert trace["times"][-1] < report["market"]["test_start"]
    assert len(trace["equity"]) == 500 and len(trace["conditions"]) == 3
    assert len(trace["trades"]) == trace["summary"]["trades"]
    assert web.get(replay + "?offset=3&limit=7&fold=1").json()["events"] == trace["events"][3:10]
    for query in ["?segment=test", "?fold=2", "?offset=500"]:
        assert web.get(replay + query).status_code == 422
    assert web.post(study + "/finalize", json={"confirm_study": "wrong"}).status_code == 422
    final = web.post(study + "/finalize", json={"confirm_study": "sample"}).json()
    assert final == cli("search", "finalize", "--study", "sample")
    assert web.post(url, json=plan).status_code == 422
    assert web.post(study + "/resume", json={"budget": 5}).status_code == 422
    rejected = subprocess.run(
        [sys.executable, "-m", "quantlab", "search", "run", "--study", "sample", "--budget", "5"],
        capture_output=True,
        text=True,
    )
    assert rejected.returncode and "read-only" in rejected.stderr


def wait_for(condition, timeout=25):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := condition():
            return result
        time.sleep(0.025)
    pytest.fail("timeout waiting for worker")


def test_real_checkpoint_cancel_resume(web):
    manager = web.app.state.manager
    url = "/api/research/searches"
    manager.max_workers = 0
    job = web.post(url, json=plan_for("queued")).json()["id"]
    assert manager.cancel(job)["status"] == "cancelled"
    manager.max_workers = 1
    job = web.post(url, json=plan_for("interrupt", 45)).json()["id"]
    wait_for(lambda: manager.get(job).get("progress", {}).get("current"))
    assert web.post(url + "/interrupt/resume", json={"budget": 5000}).status_code == 422
    manager.cancel(job)
    wait_for(lambda: manager.get(job)["status"] == "cancelled" and job not in manager.active)
    before = web.get(url + "/interrupt/trials?limit=1000").json()
    count = web.get(url + "/interrupt").json()["completed"]
    assert 0 < count < 2025
    assert (
        cli("search", "run", "--study", "interrupt", "--budget", str(count + 1))["completed"]
        == count + 1
    )
    assert before == web.get(url + f"/interrupt/trials?limit={len(before)}").json()


def hold_trial(kind, spec, directory, events, stop):
    # Block at the real transaction boundary so cancellation is deterministic.
    from quantlab.infrastructure.store import TrialStore
    from web_quant.backend.tasks import task_entry

    original = TrialStore.start

    def start(self, trial, **kwargs):
        original(self, trial, **kwargs)
        stop.wait(30)

    TrialStore.start = start
    task_entry(kind, spec, directory, events, stop)


@pytest.mark.parametrize("kill", [False, True])
def test_real_experiment_interruption(web, kill):
    from quantlab.infrastructure.settings import workspace
    from quantlab.infrastructure.store import TrialStore

    manager = web.app.state.manager
    manager.worker_target = hold_trial
    spec = dict(study_id="stop", origin="user", hypothesis="cancel", market={"dataset": "demo"})
    job = web.post("/api/research/experiments", json=spec).json()["id"]
    store = TrialStore(workspace())
    running = wait_for(lambda: store.recent("stop", 1))[0]
    other = running.model_copy(update={"trial_id": "1" * 32})
    store.start(other)
    if kill:
        with manager.lock:
            manager.active[job]["process"].kill()
    else:
        manager.cancel(job)
    wait_for(lambda: job not in manager.active)
    assert manager.get(job)["status"] == ("interrupted" if kill else "cancelled")
    assert store.get(running.trial_id).status == "failed"
    assert store.get(other.trial_id).status == "running"
    (tracked,) = web.get("/api/runs?study=stop").json()["items"]
    assert tracked["job_id"] == job and tracked["committed"] == 0
    assert tracked["status"] == manager.get(job)["status"]
    with pytest.raises(InterruptedError):
        TrialStore(workspace(), job).start(running.model_copy(update={"trial_id": "2" * 32}))


def test_restart_closes_lost_trial(tmp_path):
    from quantlab.application.experiments import run
    from quantlab.domain.experiments import Experiment
    from quantlab.infrastructure.settings import workspace
    from quantlab.infrastructure.store import TrialStore
    from web_quant.backend.common import atomic_json

    root = tmp_path / "restart" / "jobs"
    job = "a" * 32
    store = TrialStore(workspace())
    complete_trial = next(
        run(Experiment(study_id="restart", origin="agent", hypothesis="test", bars=300), store)
    )
    lost = complete_trial.model_copy(
        update=dict(status="running", completed_at=None, summary=None, trial_id="3" * 32)
    )
    TrialStore(workspace(), job).start(lost)
    atomic_json(
        root / job / "job.json",
        dict(
            id=job,
            kind="experiment",
            workspace=str(workspace()),
            created_at="2026-01-01T00:00:00Z",
            status="running",
            config={"study_id": "restart"},
        ),
    )
    manager = JobManager(root)
    try:
        assert manager.get(job)["status"] == "interrupted"
        assert store.get(lost.trial_id).status == "failed"
        assert store.get(complete_trial.trial_id) == complete_trial
    finally:
        manager.shutdown()


def offline_worker(*args):
    from quantlab.data import sources
    from web_quant.backend.tasks import task_entry

    def offline(*args, **kwargs):
        raise RuntimeError("No exchange available")

    sources.download = offline
    task_entry(*args)


def test_fixed_versions_never_fallback(web):
    from quantlab.data.catalog import Snapshot, ingest
    from quantlab.infrastructure.settings import workspace

    root = workspace()
    snap = Snapshot(root, "demo")
    data = snap.read("1m")
    ingest(
        root,
        "gap",
        "ETHUSDT",
        "sample",
        data[[i for i in range(len(data)) if i != len(data) - 40]],
        synthetic=True,
    )
    gap = Snapshot(root, "gap")
    web.app.state.manager.worker_target = offline_worker
    for dataset, version, error in [
        ("demo", "0" * 64, "No such file"),
        ("gap", gap.version, "consecutive"),
        ("unavailable", None, "No exchange"),
        ("demo", snap.version, "Checksum mismatch"),
    ]:
        if version == snap.version:
            with open(snap.files("1m")[-1], "ab") as handle:
                handle.write(b"bad")
        plan = plan_for("failure")
        plan.update(market=dict(dataset=dataset, symbol="ETHUSDT", version=version))
        plan["strategy"]["entry"] = plan["strategy"]["entry"]["rules"][0]
        job = web.post("/api/research/searches", json=plan).json()["id"]
        manager = web.app.state.manager
        wait_for(lambda manager=manager, job=job: manager.get(job)["status"] == "failed")
        assert error in manager.get(job)["message"]
        assert web.get("/api/research/searches/failure").status_code == 404


def serve_until_killed(root, channel):
    manager = JobManager(root, max_workers=1, worker_target=hold_trial)
    spec = dict(study_id="lost", origin="agent", hypothesis="restart", market={"dataset": "demo"})
    running = manager.submit("experiment", spec)
    queued = manager.submit("search", dict(plan_for("retry"), budget=1))
    channel.send((running["id"], queued["id"]))
    channel.close()
    time.sleep(60)


def test_restart_after_service_process_loss(tmp_path):
    import multiprocessing

    from quantlab.infrastructure.settings import workspace
    from quantlab.infrastructure.store import TrialStore

    cli("data", "sample")
    root = tmp_path / "server" / "jobs"
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    server = ctx.Process(target=serve_until_killed, args=(root, child))
    server.start()
    child.close()
    store = TrialStore(workspace())
    try:
        assert parent.poll(20)
        running, queued = parent.recv()
        attempt = wait_for(lambda: store.recent("lost", 1))[0]
        assert attempt.status == "running"
    finally:
        parent.close()
        server.kill()
        server.join(10)
    manager = JobManager(root)
    try:
        assert manager.get(running)["status"] == "interrupted"
        assert store.get(attempt.trial_id).status == "failed"
        wait_for(lambda: manager.get(queued)["status"] == "completed")
        assert cli("search", "rank", "--study", "retry")["completed"] == 1
    finally:
        manager.shutdown()


def test_p6_development_and_sealed_market(web, tmp_path):
    from quantlab.data.catalog import Snapshot, ingest
    from quantlab.infrastructure.settings import workspace

    root = workspace()
    raw = Snapshot(root, "demo").read("1m")
    ingest(root, "btc", "BTCUSDT", "sample", raw, periods=["5m"], synthetic=True)
    url = "/api/research/searches"
    base = url + "/sample"
    result = complete(web, web.post(url, json=plan_for()))
    assert web.post(base + "/robustness", json={}).json() == cli(
        "search", "robustness", "--study", "sample"
    )
    filters = tmp_path / "filters.json"
    filters.write_text(json.dumps(dict(tick=0.01, step=0.001, min_notional=5)))
    payload = dict(
        confirm_study="sample",
        market=dict(
            dataset="btc",
            version=Snapshot(root, "btc").version,
            start=raw["open_time"][-500],
            filters=json.loads(filters.read_text()),
        ),
    )
    assert web.post(base + "/verify", json=payload).status_code == 422
    sealed = cli("search", "finalize", "--study", "sample")
    assert web.post(base + "/verify", json={**payload, "confirm_study": "other"}).status_code == 422
    receipt = web.post(base + "/verify", json=payload).json()
    assert receipt["trial_id"] == sealed["trial_id"] == result["ranking"][0]["trial_id"]
    assert web.get(base + "/audit").json() == cli("search", "audit", "--study", "sample")
    assert (
        cli(
            "search",
            "verify",
            "--study",
            "sample",
            "--dataset",
            "btc",
            "--version",
            payload["market"]["version"],
            "--from",
            str(payload["market"]["start"]),
            "--filters-file",
            str(filters),
        )
        == receipt
    )


def test_chart_preview_pinning_and_quality(web):
    url = "/api/research"
    before = web.get(url + "/markets").json()
    demo = web.get(url + "/candles?period=15m&limit=6").json()
    assert demo["synthetic"] and not demo["version"]
    assert web.get(url + "/markets").json() == before
    saved = web.post(url + "/markets/sample").json()
    assert saved["synthetic"] and saved["dataset"] == "web-demo"
    assert saved["version"] == web.post(url + "/markets/sample").json()["version"]
    params = {"dataset": saved["dataset"], "version": saved["version"], "period": "15m"}
    result = web.get(url + "/candles", params={**params, "limit": 6}).json()
    assert len(result["bars"]) == 6
    for bar, expected in zip(result["bars"], demo["bars"], strict=True):
        assert bar == pytest.approx(expected, rel=1e-12)
    quality = web.get(url + "/markets/quality", params=params).json()
    assert quality["valid"] and quality["rows"] == 3360
    assert web.get(url + "/candles?dataset=demo&period=1m").status_code == 422
    assert web.get(url + "/candles?period=1m&limit=2001").status_code == 422
    assert web.get(url + "/candles", params={**params, "version": "0" * 64}).status_code == 404


def test_fixed_snapshot_backtest_and_trade_markers(web):
    dataset = web.get("/api/research/markets").json()[0]
    ref = {"dataset": "demo", "version": dataset["version"]}
    response = web.post(
        "/api/research/experiments",
        json={
            "study_id": "pinned",
            "origin": "user",
            "hypothesis": "pin",
            "market": {**ref, "interval": "1m"},
            "bars": 500,
        },
    )
    trial = complete(web, response)["trials"][0]
    assert trial["scenario"]["dataset_version"] == ref["version"]
    assert trial["scenario"]["synthetic"]
    result = web.get(f"/api/research/experiments/{trial['trial_id']}/replay").json()
    assert len(result["times"]) == 500
    assert len(result["trades"]) == trial["summary"]["trades"] > 0
    assert result["times"][-1] == dataset["intervals"]["1m"]["last"]


def test_market_upload_rejects_replacement_and_reports_gaps(web):
    url = "/api/research/markets"
    data = {
        "dataset": "upload",
        "period": "1m",
        "symbol": "ETHUSDT",
        "synthetic": True,
        "csv": "open_time,open,high,low,close,volume\n"
        "1735689600000,100,125,90,120,17\n1735689720000,120,130,110,125,11\n",
    }
    res = web.post(url + "/import", json=data)
    assert res.status_code == 201, res.text
    saved = res.json()
    assert saved["source"] == "csv" and saved["synthetic"]
    params = dict(dataset="upload", version=saved["version"], period="1m")
    assert web.get(url + "/quality", params=params).json()["gap_count"] == 1
    assert web.post(url + "/import", json=data).status_code == 422
    assert web.post(url + "/import", json={**data, "csv": "wrong"}).status_code == 422
    assert web.post(url + "/import", json={**data, "dataset": "../bad"}).status_code == 422


def test_pinned_custom_factor_search(web):
    from pathlib import Path

    import yaml

    cli("factor", "register", "configs/factor-strength.yaml")
    plan = yaml.safe_load(Path("configs/search-factor.yaml").read_text(encoding="utf-8"))
    plan.update(min_trades=0, budget=1)
    url = "/api/research/searches"
    result = complete(web, web.post(url, json=plan))
    assert "expression" in result["plan"]["strategy"]["entry"]["left"]
    assert result["market"]["higher"] == ["5m"]
    row = result["ranking"][0]
    assert cli("search", "lookup", row["evaluation_id"])["family_id"] == row["family_id"]
    assert web.get(f"{url}/factor-demo/trials/{row['trial_id']}/replay").status_code == 200
    plan["study_id"] = "missing-factor"
    plan["strategy"]["entry"]["left"]["version"] = 99
    assert web.post(url, json=plan).status_code == 404


def test_only_quantlab_jobs_are_executable(web):
    from importlib.metadata import version

    assert web.get("/api/health").json()["version"] == version("quantlab-crypto")
    assert web.post("/api/jobs", json={"kind": "backtest", "config": {}}).status_code in (404, 405)
    assert (
        web.post(
            "/api/research/experiments",
            json={
                "study_id": "old",
                "origin": "user",
                "hypothesis": "archive",
                "strategy": "legacy.macd_long",
            },
        ).status_code
        == 422
    )
    assert web.get("/api/jobs").json() == []
    assert (
        web.post(
            "/api/research/experiments", headers={"origin": "https://outside.invalid"}, json={}
        ).status_code
        == 403
    )


def test_shared_workbench(web, tmp_path):
    desk = "/api/research/desk"
    assert web.get(desk).json() == cli("search", "desk")
    body = dict(
        study_id="pairdesk",
        market=dict(dataset="demo", interval="1m"),
        train=300,
        validation=300,
        axes=dict(stop=[1, 2]),
        budget=2,
    )
    path = tmp_path / "request.json"
    path.write_text(json.dumps(body))
    data = cli("search", "desk", "--config", str(path))
    assert web.post(desk, json=body).json() == data
    plan = data["plan"]
    url = "/api/research/searches"
    result = complete(web, web.post(url, json=plan))
    assert result["completed"] == 2
    assert complete(web, web.post(url, json=plan)) == result
    path.write_text(json.dumps({**plan, "study_id": "fromcli"}))
    cli("search", "run", "--config", str(path))
    rows = cli("search", "inspect", "--study", "fromcli")
    before = web.get(url + "/pairdesk/trials").json()
    for a, b in zip(rows, before, strict=True):
        assert a["reused"] and a["evaluation_id"] == b["evaluation_id"]

        def replay(row):
            return web.get(f"{url}/{row['study_id']}/trials/{row['trial_id']}/replay").json()

        left, right = replay(a), replay(b)
        assert left["fills"] == right["fills"] and left["equity"] == right["equity"]
        overview = web.get(f"{url}/pairdesk/trials/{b['trial_id']}/replay?overview=true").json()
        assert overview["equity"] == right["equity"]
        assert len(overview["benchmark"]) == 300
    trend = web.get(url + "/pairdesk/trajectory").json()
    assert trend["created"] == 2 and len(trend["points"]) == 2
    scoring = dict(objective="sharpe", limits={"trades": {"low": 999}})
    path.write_text(json.dumps(scoring))
    comparison = web.post(url + "/pairdesk/rerank", json=scoring).json()
    assert comparison == cli("search", "rerank", "--study", "pairdesk", "--scoring", str(path))
    assert comparison["read_only"] and len(comparison["closest"]) == 2
    assert web.get(url + "/pairdesk").json() == result


def test_workspace_versions_across_clients(web, tmp_path):
    url = "/api/research/versions"
    plan = web.post(
        "/api/research/desk",
        json=dict(
            study_id="persist",
            market=dict(dataset="demo"),
            train=120,
            validation=120,
            axes=dict(stop=[1, 2, 3]),
            budget=3,
            min_trades=0,
        ),
    ).json()["plan"]
    drafts = "/api/research/drafts"
    for created in [True, False]:
        assert web.post(drafts + "?source=browser", json=plan).json()["created"] is created
    assert web.get(drafts).json()[0]["source"] == "browser"
    result = complete(web, web.post("/api/research/searches", json=plan))
    trial = result["ranking"][2]["trial_id"]
    payload = dict(study_id="persist", trial_id=trial, name="MACD", request_key="retry")
    saved = web.post(url, json=payload).json()
    key = saved["id"]
    assert (
        cli(
            "search",
            "save",
            "--study",
            "persist",
            "--trial-id",
            trial,
            "--name",
            "MACD",
            "--request-key",
            "retry",
        )
        == saved
    )
    assert cli("search", "versions") == web.get(url).json()
    assert cli("search", "version", key) == web.get(url + "/" + key).json()
    assert cli("search", "reproduce", key, "--force")["folds"] == saved["selected"]["folds"]
    config = tmp_path / "tune.json"
    body = dict(study_id="fresh", ranges=dict(stop=dict(start=1, stop=5, step=0.2)))
    config.write_text(json.dumps(body))
    assert (
        cli("search", "tune", key, str(config))
        == web.post(url + "/" + key + "/tune", json=body).json()["plan"]
    )
    assert cli("search", "version-report", key) == web.post(url + "/" + key + "/archive").json()


def test_candidate_refill(web):
    desk = dict(
        study_id="refill",
        market=dict(dataset="demo", interval="1m"),
        preset="macd_rsi",
        train=500,
        validation=500,
        folds=2,
        test=100,
        fee_pct=0.07,
        axes=dict(fast=[8, 12], stop=[1.5], take=[2]),
        budget=2,
        min_trades=0,
    )
    plan = web.post("/api/research/desk", json=desk).json()["plan"]
    url = "/api/research/searches"
    complete(web, web.post(url, json=plan))
    row = web.get(url + "/refill/trials").json()[1]
    base = url + "/refill/trials/" + row["trial_id"]
    response = web.post(base + "/refill")
    assert response.status_code == 200, response.text
    result = response.json()
    fixed = result["plan"]
    assert result["stability"]["double_fee"] is not None
    verify = cli("search", "refill", "--study", "refill", "--trial-id", row["trial_id"])
    assert verify["segments"] == result["segments"] and verify["stability"] == result["stability"]
    assert result["trial_id"] == row["trial_id"] and len(result["segments"]) == 4
    assert fixed["costs"] == plan["costs"] and fixed["market"] == plan["market"]
    assert fixed["split"] == plan["split"] and fixed["budget"] == 1
    assert {k: v[0] for k, v in fixed["space"].items()} == row["params"]
    complete(web, web.post(url, json=fixed))
    copy = web.get(url + "/" + fixed["study_id"] + "/trials").json()[0]
    assert copy["folds"] == row["folds"] and copy["reused"]
    assert web.get(url + "/refill").json()["final"] is None
    assert web.post(url + "/refill/trials/unknown/refill").status_code == 404
