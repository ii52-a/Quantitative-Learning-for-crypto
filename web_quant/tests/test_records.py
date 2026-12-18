"""Regression coverage for the shared workspace catalog and point-in-time reports."""

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from quantlab.infrastructure.settings import workspace
from web_quant.backend import app as backend
from web_quant.tests.test_research import cli, complete

URL = "/api/records"
REPORTS = URL + "/reports"


@pytest.fixture
def web():
    cli("data", "sample")
    with TestClient(backend.app) as client:
        yield client


def test_search_archives_survive_resume_and_seal(web):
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
    plan.update(min_trades=0, hypothesis="<script>unsafe</script>")
    complete(web, web.post("/api/research/searches", json=plan))
    params = {"kind": "search", "identifier": "pair"}
    header = web.post(REPORTS, json=params).json()
    url = REPORTS + "/" + header["id"]
    first = web.get(url).json()
    assert first["data"]["completed"] == 2 and not first["data"].get("final")
    assert cli("records", "archive", "search", "pair") == header
    cli("search", "run", "--study", "pair", "--budget", "3")
    assert web.get(URL + "?scope=search&channel=web").json()["items"][0]["progress"]["current"] == 3
    final = cli("search", "finalize", "--study", "pair")
    second = cli("records", "archive", "search", "pair")
    assert cli("records", "inspect", second["id"])["data"]["final"] == final
    assert web.get(URL + "?scope=report").json()["total"] == 2
    for query in ("", "?scope=search&main=true", "?q=" + header["id"]):
        (main,) = web.get(URL + query).json()["items"]
        assert main["type"] == "search"
        assert sorted(r["type"] for r in main["details"]) == ["job", "report", "report"]
    assert web.get(URL + "?status=sealed").json()["total"] == 1
    assert web.get(url + "?download=json").json() == first
    html = web.get(url + "?download=html")
    assert "attachment" in html.headers["content-disposition"]
    assert html.text.index("净盈亏 USDT") < html.text.index("快照版本")
    assert "测试段未启用" in html.text
    sealed = web.get(REPORTS + "/" + second["id"] + "?preview=true").text
    assert "最终测试 · 已封存" in sealed and "最终测试 · 已封存" not in html.text
    assert "验证段排名" in html.text and "未启用" in html.text
    preview = web.get(url + "?preview=true")
    assert preview.text == html.text and "sandbox" in preview.headers["content-security-policy"]
    assert "<script>" not in html.text and "&lt;script&gt;" in html.text


def test_trials_and_jobs(web):
    result = complete(
        web,
        web.post(
            "/api/research/experiments",
            json={
                "study_id": "pair",
                "origin": "user",
                "hypothesis": "test",
                "bars": 500,
            },
        ),
    )
    trial = result["trials"][0]
    page = web.get(URL + "?channel=web&q=PAIR").json()
    assert page == cli("records", "list", "--channel", "web", "--q", "pair")
    assert page["total"] == 1
    (row,) = page["items"]
    (job,) = row["details"]
    assert row["job_id"] == job["id"] and row["id"] == trial["trial_id"]
    assert job["synthetic"] is True and row["synthetic"] is True
    header = cli("records", "archive", "trial", row["id"])
    assert web.get(REPORTS + "/" + header["id"]).json()["data"] == trial
    with sqlite3.connect(workspace() / "experiments.sqlite3") as db:
        db.execute("DROP TABLE trial_jobs")
    assert web.get(URL + "?scope=trial").status_code == 422
    with sqlite3.connect(workspace() / "experiments.sqlite3") as db:
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='trial_jobs'").fetchone()

    with sqlite3.connect(workspace() / "reports.sqlite3") as db:
        db.execute("UPDATE reports SET body='{}'")
    assert web.get(REPORTS + "/" + header["id"]).status_code == 422


def test_reject_job_archive_and_invalid_requests(web):
    assert web.post(REPORTS, json={"kind": "job", "identifier": "missing"}).status_code == 422
    assert web.get(REPORTS + "/missing").status_code == 404
    assert web.get(URL + "?scope=missing").status_code == 422
    assert web.get(URL + "?offset=-1").status_code == 422


def test_paginate_workspace_jobs_across_restart(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("QUANTLAB_WEB_RUNTIME", str(runtime))
    for index in range(206):
        identifier = f"{index:032d}"
        folder = runtime / "jobs" / identifier
        folder.mkdir(parents=True)
        job = dict(
            id=identifier,
            workspace=str(workspace()),
            kind="search",
            config={},
            status="completed",
            created_at="2025-05-06T12:30:00Z",
        )
        if index == 205:
            job["workspace"] = str(tmp_path / "elsewhere")
        (folder / "job.json").write_text(json.dumps(job))
    for _ in range(2):
        with TestClient(backend.app) as client:
            page = client.get(URL + "?scope=job&offset=200").json()
            assert page["total"] == 205 and len(page["items"]) == 5
            assert page["items"][-1]["id"] == "0" * 32
            assert page == cli("records", "list", "--scope", "job", "--offset", "200")


def test_unranked_single_still_has_a_readable_report(web):
    plan = cli("search", "plan", "--study", "quiet", "--indicator", "ema", "--budget", "1")
    plan.update(
        space={},
        strategy={
            "entry": {"op": "lt", "left": {"indicator": "close"}, "right": 0},
            "exit": {"op": "gt", "left": {"indicator": "close"}, "right": 1},
        },
    )
    complete(web, web.post("/api/research/searches", json=plan))
    info = web.post(REPORTS, json=dict(kind="search", identifier="quiet")).json()
    url = REPORTS + "/" + info["id"]
    data = web.get(url).json()["data"]
    assert not data["ranking"] and not data["final"]
    assert data["unranked"]["folds"][0]["validation"]["trades"] == 0
    html = web.get(url + "?preview=true").text
    assert "没有符合排名条件" in html and "胜率 —" in html
    assert "验证排名第一" not in html and "净盈亏 USDT" in html


def test_group_before_paging_and_match_child(tmp_path):
    from quantlab.application.records import records

    jobs = [
        dict(
            type="job",
            job_kind="search",
            study_id=f"s{i // 2}",
            id=str(i),
            channel="web",
            status="completed",
            time=f"2026-01-01T00:00:{i:02d}Z",
        )
        for i in range(28)
    ]
    first = records(tmp_path, jobs=jobs, limit=12)
    last = records(tmp_path, jobs=jobs, limit=12, offset=12)
    assert first["total"] == last["total"] == 14
    rows = first["items"] + last["items"]
    assert [r["study_id"] for r in rows] == [f"s{i}" for i in reversed(range(14))]
    assert all(len(r["details"]) == 1 for r in rows)
    jobs[0]["message"] = "child-only"
    assert records(tmp_path, jobs=jobs, q="child-only")["items"][0]["id"] == "1"


def test_workspace_ignores_launch_directory(tmp_path, monkeypatch):
    from quantlab.infrastructure.settings import BASE, web_runtime

    monkeypatch.delenv("QUANTLAB_WEB_RUNTIME", raising=False)
    monkeypatch.delenv("QUANTLAB_WORKSPACE")
    expected = workspace(), web_runtime()
    monkeypatch.chdir(tmp_path)
    assert (workspace(), web_runtime()) == expected
    monkeypatch.setenv("QUANTLAB_WORKSPACE", "local-data")
    assert workspace() == BASE / "local-data"
    monkeypatch.setenv("QUANTLAB_WORKSPACE", str(tmp_path / "isolated"))
    with TestClient(backend.app) as client:
        assert (
            client.get("/api/workspace").json()["workspace"]
            == cli("capabilities")["workspace"]
            == str(tmp_path / "isolated")
        )


def test_workspace_selection_pinned_until_restart(tmp_path, monkeypatch):
    from quantlab.infrastructure import settings, transfer
    from web_quant.backend.app import app

    monkeypatch.delenv("QUANTLAB_WORKSPACE")
    monkeypatch.setattr(settings, "BASE", tmp_path)
    root = tmp_path / "workspace"
    root.mkdir(exist_ok=True)
    (root / "test.txt").write_text("original")
    target = tmp_path / "target"
    token = transfer.plan([root], target)["token"]
    transfer.transfer([root], target, token)
    with TestClient(app) as client:
        before = client.get("/api/workspace").json()
        transfer.select(target)
        pinned = client.get("/api/workspace").json()
        assert pinned["workspace_id"] == before["workspace_id"] and pinned["mismatch"]
    assert workspace() == target
    with TestClient(app) as client:
        assert client.get("/api/workspace").json()["workspace"] == str(target)
        transfer.select()
        assert workspace() == target
    assert workspace() == root


def test_cli_log_identity_and_transfer(web, tmp_path):
    from quantlab.infrastructure.exposure import unknown_sources
    from quantlab.infrastructure.transfer import plan

    root = workspace()
    cli(
        "experiment",
        "run",
        "--study",
        "normal",
        "--origin",
        "user",
        "--hypothesis",
        "normal",
        "--bars",
        "500",
    )
    log = root / "logs/quantlab.jsonl"
    text = log.read_text()
    assert text and unknown_sources(root) == []
    assert not plan([root], tmp_path.parent / (tmp_path.name + "-copy"))["sources"][0]["unknown"]
    for content in (text + "{}\n", text.replace('"normal"', '"unknown"'), "\n"):
        log.write_text(content)
        assert unknown_sources(root) == ["logs/quantlab.jsonl"]
    log.write_text(text)
    (root / "extra.jsonl").write_text(text)
    (root / "other.csv").write_text("test")
    assert unknown_sources(root) == ["extra.jsonl", "other.csv"]


def test_job_list_is_lightweight():
    from threading import RLock

    from web_quant.backend.jobs import JobManager

    jobs = object.__new__(JobManager)
    jobs.lock = RLock()
    config = dict(study_id="abc", market=dict(dataset="demo", interval="1m"), funding=[1] * 1095)
    jobs.jobs = {"a": dict(id="a", created_at="now", status="running", config=config)}
    assert jobs.list()[0]["config"] == dict(study_id="abc", market=config["market"])
    assert jobs.get("a")["config"] == config
