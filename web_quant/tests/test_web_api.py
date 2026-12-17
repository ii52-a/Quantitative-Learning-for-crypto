"""Integration checks for the migration adapters and independent worker processes."""

import time
from dataclasses import asdict

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from core.config import BacktestConfig
from web_quant.backend import app as api_module
from web_quant.backend.common import read_json
from web_quant.backend.jobs import JobManager


@pytest.fixture
def client(tmp_path, monkeypatch):
    parameters = tmp_path / "parameters"
    parameters.mkdir()
    monkeypatch.setattr(api_module, "PARAMETERS", parameters)
    monkeypatch.setattr(
        api_module, "JobManager", lambda: JobManager(tmp_path / "jobs", max_workers=1)
    )
    with TestClient(api_module.app) as session:
        yield session


def wait_for(client, identifier, timeout=45):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.get("/api/jobs/" + identifier).json()
        if state["status"] in ("completed", "failed", "cancelled", "interrupted"):
            return state
        time.sleep(0.15)
    pytest.fail("Task did not reach a terminal state")


def test_metadata_parameters_validation_and_local_origin(client):
    with pytest.raises(RuntimeError, match="Web"):
        JobManager(client.app.state.manager.root)
    meta = client.get("/api/meta").json()
    assert {row["name"] for row in meta["strategies"]} == {
        "MACDStrategy",
        "MACD30FiveStrategy",
        "OrderFlowWoolStrategy",
        "BreakoutRetestStrategy",
        "MicroPullbackStrategy",
        "FailedBreakoutStrategy",
    }
    assert (
        client.post("/api/jobs", json={"kind": "backtest", "config": {"leverage": 126}}).status_code
        == 422
    )
    assert (
        client.post(
            "/api/jobs",
            headers={"origin": "https://invalid.example"},
            json={"kind": "backtest", "config": {}},
        ).status_code
        == 403
    )
    assert client.get("/api/audits/not-a-log").status_code == 404
    document = {
        "name": "old macd",
        "strategy": "MACDStrategy",
        "symbol": "ETHUSDT",
        "interval": "1min",
        "strategy_params": {"fast_period": 10},
        "leverage": 3,
    }
    response = client.post(
        "/api/parameters/import", json={"name": "old macd", "document": document}
    )
    assert response.status_code == 200
    library = client.get("/api/parameters").json()
    assert library["items"][0]["config"]["leverage"] == 3
    assert (
        client.post(
            "/api/parameters/import", json={"name": "old macd", "document": document}
        ).status_code
        == 409
    )
    assert (
        client.post(
            "/api/parameters/import", json={"name": "../invalid", "document": document}
        ).status_code
        == 422
    )
    assert client.get("/api/parameters/download/old%20macd.json").status_code == 200
    assert client.get("/api/equity-history").json() == {"points": []}
    assert client.get("/api/health", headers={"host": "untrusted.example"}).status_code == 400
    assert client.post("/api/jobs", json={"kind": "enhanced", "config": {}}).status_code == 422
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(
            pool.map(
                lambda _: client.post(
                    "/api/parameters/import", json={"name": "concurrent", "document": document}
                ),
                range(2),
            )
        )
    assert sorted(response.status_code for response in responses) == [200, 409]


def test_spawned_backtest_stream_report_save_and_enhanced(client):
    response = client.post(
        "/api/jobs",
        json={
            "kind": "backtest",
            "config": {
                "symbol": "ETHUSDT",
                "interval": "1min",
                "data_num": 1000,
                "strategy": "MACDStrategy",
                "initial_capital": 100,
                "leverage": 3,
                "position_size": 0.2,
            },
        },
    )
    assert response.status_code == 202, response.text
    identifier = response.json()["id"]
    with client.websocket_connect("/api/ws/jobs/" + identifier) as socket:
        state = socket.receive_json()
        assert state["id"] == identifier
    state = wait_for(client, identifier)
    assert state["status"] == "completed", state.get("error")
    assert state["snapshot"]["current"] == state["snapshot"]["total"]
    assert state["audit_path"].endswith(".log.gz")
    result = client.get("/api/jobs/" + identifier + "/result").json()
    assert result["bars"] == 1350
    assert result["fees"] > 0
    assert result["configuration"]["commission_rate"] == 0.0004
    rows = client.get("/api/jobs/" + identifier + "/trades?size=2").json()
    assert len(rows["items"]) <= 2
    assert rows["total"] == result["metrics"]["total_trades"]
    saved = client.post("/api/parameters/save", json={"name": "snapshot", "job_id": identifier})
    assert saved.status_code == 200, saved.text
    record = client.get("/api/parameters").json()["items"][0]
    assert record["config"]["initial_capital"] == 100
    assert record["config"]["leverage"] == 3
    report = client.post(
        "/api/jobs", json={"kind": "report", "config": {"source_job": identifier}}
    ).json()
    assert wait_for(client, report["id"])["status"] == "completed"
    assert client.get("/api/jobs/" + report["id"] + "/report").status_code == 200
    enhanced = client.post(
        "/api/jobs",
        json={
            "kind": "enhanced",
            "config": {
                "source_job": identifier,
                "run_scenarios": False,
                "run_monte_carlo": True,
                "run_walk_forward": False,
                "n_simulations": 1,
            },
        },
    ).json()
    assert wait_for(client, enhanced["id"])["status"] == "completed"
    assert "monte_carlo" in client.get("/api/jobs/" + enhanced["id"] + "/result").json()


def test_optimization_candidate_apply_format_and_cancel_queue(client):
    job = client.post(
        "/api/jobs",
        json={
            "kind": "optimization",
            "config": {
                "symbol": "ETHUSDT",
                "interval": "1min",
                "data_num": 1000,
                "strategy": "MACDStrategy",
                "opt_method": "随机搜索",
                "iterations": 2,
                "optimization_metric": "total_return",
                "selection_cutoff": "2026-02-02T15:10:00+00:00",
                "param_ranges": [
                    {"name": "fast_period", "min_value": 10, "max_value": 12, "step": 2}
                ],
            },
        },
    ).json()
    queued = client.post(
        "/api/jobs", json={"kind": "backtest", "config": {"data_num": 1000}}
    ).json()
    assert client.post("/api/jobs/" + queued["id"] + "/cancel").status_code == 200
    assert wait_for(client, queued["id"])["status"] == "cancelled"
    state = wait_for(client, job["id"])
    assert state["status"] == "completed", state.get("error")
    result = client.get("/api/jobs/" + job["id"] + "/result").json()
    assert result["selection_context"]["selection_bars"] == 1000
    assert len(result["top_results"]) >= 1
    save = client.post(
        "/api/parameters/save", json={"job_id": job["id"], "name": "selected", "candidates": [0]}
    )
    assert save.status_code == 200, save.text
    saved = client.get("/api/parameters").json()["items"][0]
    assert saved["context"]["selection_end"] == result["selection_context"]["selection_end"]
    assert saved["original_candidate"]["params"] == result["top_results"][0]["params"]


def test_independent_adapter_preserves_boundary_and_results(tmp_path, monkeypatch):
    from web_quant.backend import tasks

    price = [100, 101, 99, 102, 100] * 15
    data = pd.DataFrame(
        {key: price for key in ("open", "high", "low", "close")},
        index=pd.date_range("2026-01-01", periods=len(price), freq="min", tz="UTC"),
    )
    data["volume"] = 100
    requests = []

    class Service:
        def get_test_window(self, symbol, interval, start, end, **callbacks):
            requests.append((symbol, interval, start, end))
            callbacks["status_callback"]("复用本地行情")
            callbacks["progress_callback"](75, 75)
            return data

        def _close_client(self):
            pass

    monkeypatch.setattr(tasks, "UnifiedDataService", Service)
    context = {
        "strategy": "MACDStrategy",
        "selection_end": data.index[0].isoformat(),
        "backtest_config": asdict(BacktestConfig(symbol="TEST", interval="1min")),
    }
    events = []
    import threading

    tasks.run_research(
        "holdout",
        {"context": context, "candidate": {"params": {}}},
        tmp_path,
        lambda kind, value: events.append((kind, value)),
        threading.Event(),
    )
    assert requests[0][2] == data.index[0]
    assert read_json(tmp_path / "result.json")["bars"] == 75
    assert any(kind == "snapshot" and value["current"] == 75 for kind, value in events)
    assert (tmp_path / "artifact.pkl").exists()


def test_simulated_live_session_connect_start_stop_disconnect(client):
    response = client.post(
        "/api/live/connect",
        json={
            "symbol": "ETHUSDT",
            "interval": "1min",
            "strategy": "MACDStrategy",
            "mode": "TEST",
            "api_key": "private-test-value",
            "api_secret": "private-secret-value",
        },
    )
    assert response.status_code == 202, response.text
    identifier = response.json()["id"]
    assert "private-test-value" not in response.text
    assert "private-secret-value" not in response.text

    def await_live(predicate):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            state = client.get("/api/jobs/" + identifier).json()
            assert state["status"] not in ("failed", "interrupted"), state
            if predicate(state.get("live", {})):
                return state
            time.sleep(0.2)
        pytest.fail("Live state did not update")

    state = await_live(lambda live: live.get("connected"))
    assert state["live"]["stats"]["balance"] == 10000
    assert client.post("/api/live/" + identifier + "/start").status_code == 200
    await_live(lambda live: live.get("running"))
    assert client.post("/api/live/" + identifier + "/stop").status_code == 200
    await_live(lambda live: live.get("connected") and not live.get("running"))
    assert client.post("/api/live/" + identifier + "/disconnect").status_code == 200
    final = wait_for(client, identifier)
    assert final["status"] == "cancelled"
    assert not final["live"]["running"]
    assert not final["live"]["connected"]
