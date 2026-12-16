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
