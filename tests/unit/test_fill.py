"""Development fills share global mappings but never mutate a research checkpoint."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from quantlab.application import coverage, fill, search
from quantlab.application.plans import generate
from quantlab.data.catalog import Snapshot, ingest
from quantlab.data.sources import sample
from quantlab.domain.scope import Scope
from quantlab.infrastructure.exposure import check_fill_overlap, history, save_external
from quantlab.infrastructure.fills import FillStore
from quantlab.infrastructure.mapping import MappingStore

START = 1735689600000


@pytest.fixture
def plan(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_WORKSPACE", str(tmp_path))
    ingest(
        tmp_path, "eth", "ETHUSDT", "sample", sample(9600, START), periods=["5m"], synthetic=True
    )
    return generate("alpha", "eth", None, "1m", ["5m"], ["ema"], [6, 9, 12], "grid", 3, 42)


def save(root, **kwargs):
    spec = coverage.prepare(root, Scope.model_validate(kwargs))
    result = coverage.preview(root, spec)
    with FillStore(root).session() as ledger:
        saved = ledger.save(spec, result)
    return saved, result


def test_fixed_scope_budget_resume_and_search_reuse(tmp_path, plan, monkeypatch):
    root = tmp_path
    search.run(root, plan)
    before = search.report(root, "alpha")
    saved, preview = save(root, study="alpha")
    (root / "market/eth/HEAD").unlink()
    monkeypatch.setattr("quantlab.data.sources.download", lambda *a, **kw: pytest.fail("network"))
    monkeypatch.setattr(search.Evaluator, "test", lambda *a: pytest.fail("holdout"))
    first = fill.fill(root, preview["scope_id"], max_new=2, workers=1, request_key="a")
    assert first["added"] == 2 and first["reserved"] == 0
    assert first["summary"]["mapped"] == 5 and first["state"] == "budget_exhausted"
    assert first == fill.fill(root, saved, max_new=2, workers=1, request_key="a")
    with pytest.raises(ValueError, match="Idempotency"):
        fill.fill(root, saved, max_new=3, workers=1, request_key="a")
    with pytest.raises(ValueError, match="cumulative"):
        fill.resume(root, first["run_id"], max_new=1)
    end = fill.resume(root, first["run_id"], max_new=6)
    assert end["state"] == "completed" and end["added"] == 6 and end["summary"]["coverage"] == 1
    assert search.report(root, "alpha") == before
    assert fill.fill(root, saved, max_new=10, workers=1)["added"] == 0
    search.run(root, plan.model_copy(update={"budget": 9}))
    records = search.report(root, "alpha")["ranking"]
    assert sum(r["reused"] for r in records) == 6
    assert MappingStore(root).check()["counts"]["signals"] == 9


def test_journal_requires_explicit_channel(tmp_path, plan):
    saved, _ = save(tmp_path, plan=plan)
    with FillStore(tmp_path).session() as ledger:
        run, _ = ledger.create(saved, 1, 1, "grid", "channel-test", channel="web")
        assert ledger.status(run)["channel"] == "web"
        ledger.db.execute("UPDATE fill_events SET detail='{}' WHERE run_id=?", (run,))
        with pytest.raises(ValueError, match="channel"):
            ledger.status(run)


def test_quota_and_pinned_variants(tmp_path, plan):
    saved, preview = save(tmp_path, plan=plan)
    family = preview["families"][0]["family_id"]
    limited, _ = save(tmp_path, plan=plan, family_limits={family: 2})
    assert saved != limited
    with pytest.raises(ValueError, match="saved_id"):
        fill.fill(tmp_path, preview["scope_id"], max_new=9)
    result = fill.fill(tmp_path, limited, max_new=9, workers=1)
    assert result["state"] == "quota_exhausted" and result["added"] == 2
    assert fill.resume(tmp_path, result["run_id"])["added"] == 2
    assert fill.fill(tmp_path, saved, max_new=9, workers=1)["added"] == 7


def test_protected_and_missing_after_save(tmp_path, plan):
    saved, preview = save(tmp_path, plan=plan)
    snap = Snapshot(tmp_path, "eth")
    path = snap.files("5m")[0]
    os.rename(path, path + ".missing")
    blocked = fill.fill(tmp_path, saved, max_new=9, workers=1)
    assert blocked["state"] == "blocked" and blocked["summary"]["blocked"] == 9
    os.rename(path + ".missing", path)
    start = preview["examples"][0]["start_ms"]
    save_external(
        tmp_path,
        dict(
            id="independent",
            study_id="other",
            market=dict(
                symbol="ETHUSDT",
                dataset="other",
                start=start - 850 * 60000,
                end_exclusive=start - 800 * 60000,
            ),
        ),
    )
    final = fill.resume(tmp_path, blocked["run_id"])
    assert final["state"] == "protected" and final["added"] == 0
    assert final["summary"]["protected"] == 9 and final["summary"]["coverage"] is None


def test_new_holdout_during_fill(tmp_path, plan, monkeypatch):
    saved, preview = save(tmp_path, plan=plan)
    start = preview["examples"][0]["start_ms"]
    old = fill.development_report

    def checked(*args):
        with pytest.raises(ValueError, match="active fill"):
            check_fill_overlap(
                tmp_path, dict(symbol="ETHUSDT", test_start=start - 60000, end_exclusive=start)
            )
        return old(*args)

    monkeypatch.setattr(fill, "development_report", checked)

    def event(row):
        if row["type"] == "added":
            save_external(
                tmp_path,
                dict(
                    id="new",
                    study_id="other",
                    market=dict(
                        symbol="ETHUSDT", dataset="other", start=start, end_exclusive=start + 60000
                    ),
                ),
            )

    result = fill.fill(tmp_path, saved, max_new=9, workers=1, on_event=event)
    assert result["added"] == 1 and result["state"] == "protected"
    assert any(phase == "fill" for _, phase, *_ in history(tmp_path))


@pytest.mark.parametrize("stage", ["claimed", "written", "settled"])
def test_crash_reconciliation(tmp_path, plan, stage):
    saved, _ = save(tmp_path, plan=plan)
    program = """
import sys,os
from quantlab.application import fill
from quantlab.infrastructure.fills import Ledger
from quantlab.infrastructure.settings import workspace
def crash(*a,**kw):
    os._exit(77)
if sys.argv[1]=='claimed':
    fill.development_report=crash
elif sys.argv[1]=='written':
    Ledger.settle=crash
else:
    settle=Ledger.settle
    def after(*a,**kw):
        settle(*a,**kw)
        crash()
    Ledger.settle=after
fill.fill(workspace(),sys.argv[2],max_new=2,workers=1)
"""
    result = subprocess.run([sys.executable, "-c", program, stage, saved], timeout=40)
    assert result.returncode == 77
    with FillStore(tmp_path).session() as ledger:
        (run,) = ledger.db.execute("SELECT run_id FROM fill_runs").fetchone()
        token = ledger.db.execute("SELECT seq FROM sqlite_sequence WHERE name='claims'").fetchone()[
            0
        ]
        assert ledger.status(run)["state"] == "interrupted"
    assert MappingStore(tmp_path).check()["counts"]["evaluations"] == int(stage != "claimed")
    if stage == "written":
        (resumed,) = fill.recover(tmp_path)
        assert resumed["recoveries"] == 1
        assert not fill.recover(tmp_path)
    else:
        resumed = fill.resume(tmp_path, run)
    assert resumed["added"] == 2 and resumed["reserved"] == 0
    assert resumed["summary"]["mapped"] == 2
    with FillStore(tmp_path).session() as ledger:
        with pytest.raises(ValueError, match="Expired"):
            ledger.settle(token, "added")
        assert ledger.db.execute("SELECT sum(completed) FROM shards").fetchone()[0] == 2


def test_cli_concurrent_agents_and_two_workers(tmp_path, plan):
    path = tmp_path / "plan.json"
    path.write_text(plan.model_dump_json())

    def cli(*args):
        return json.loads(
            subprocess.check_output(
                [sys.executable, "-m", "quantlab", "mapping", *args, "--json"], timeout=60
            )
        )

    preview = cli("plan", "--config", str(path), "--save")

    def run(mode):
        return cli(
            "fill",
            "--scope",
            preview["saved_id"],
            "--max-new",
            "4",
            "--workers",
            "1",
            "--mode",
            mode,
        )

    with ThreadPoolExecutor(2) as pool:
        jobs = list(pool.map(run, ["round-robin", "least-covered"]))
    assert [j["added"] for j in jobs] == [4, 4]
    assert cli("status", jobs[0]["run_id"]) == jobs[0]
    final = cli("fill", "--scope", preview["scope_id"], "--max-new", "3", "--workers", "2")
    assert final["added"] == 1 and final["state"] == "completed"
    store = MappingStore(tmp_path)
    with store.read() as db:
        assert db.execute(
            "SELECT count(*),count(distinct run_id) FROM evaluation_receipts"
        ).fetchone() == (9, 3)
    assert store.check()["counts"]["evaluations"] == 9


def test_restore_mismatch_fails_closed(tmp_path, plan):
    saved, _ = save(tmp_path, plan=plan)
    store = MappingStore(tmp_path)
    store.prepare()
    backup = tmp_path / "before.sqlite3"
    store.backup(backup)
    result = fill.fill(tmp_path, saved, max_new=1, workers=1)
    store.path.rename(tmp_path / "later.sqlite3")
    store.restore(backup)
    with pytest.raises(ValueError, match="receipts"):
        fill.resume(tmp_path, result["run_id"], max_new=3)
    assert store.check()["counts"]["evaluations"] == 0


def test_fair_scheduling_and_multiwindow_shards(tmp_path, plan):
    mixed = generate("mix", "eth", None, "1m", ["5m"], ["ema", "rsi"], [6, 9], "grid", 3, 42)
    begin = START + 2000 * 60000
    saved, result = save(
        tmp_path, plan=mixed, step_bars=4200, **{"from": begin, "to": begin + 4201 * 60000}
    )
    assert result["target"] == 32 and result["windows"] == 2
    first = fill.fill(tmp_path, saved, max_new=4, workers=1, mode="round-robin")
    second = fill.fill(tmp_path, saved, max_new=4, workers=1, mode="least-covered")
    assert first["shards"] == second["shards"] == 4
    with FillStore(tmp_path).session() as ledger:
        assert ledger.db.execute("SELECT count(distinct start_ms) FROM shards").fetchone()[0] == 2
        assert ledger.db.execute("SELECT count(distinct family) FROM shards").fetchone()[0] == 4
        assert ledger.db.execute("SELECT count(distinct shard) FROM shards").fetchone()[0] == 8


def test_failed_candidates_do_not_consume_budget(tmp_path, plan, monkeypatch):
    saved, _ = save(tmp_path, plan=plan)

    def fail(*args):
        raise ValueError("calculation")

    monkeypatch.setattr(fill, "development_report", fail)
    result = fill.fill(tmp_path, saved, max_new=1, workers=1)
    assert result["state"] == "blocked" and result["summary"]["failed"] == 9
    assert result["added"] == result["reserved"] == 0


def test_pause_in_flight_and_incremental_watch(tmp_path, plan, monkeypatch):
    saved, _ = save(tmp_path, plan=plan)
    real = fill.development_report
    ident = []

    def stop_after_claim(*args):
        with FillStore(tmp_path).session() as ledger:
            job = ledger.listing(1, 0, state="running")[0]
            assert job["reserved"] == 1
            assert ledger.scopes(1, 0)[0]["market"]["symbol"] == "ETHUSDT"
        ident.append(job["run_id"])
        requested = fill.control(tmp_path, ident[-1], "pausing")
        assert requested["state"] == "pausing"
        assert fill.recover(tmp_path) == []
        return real(*args)

    monkeypatch.setattr(fill, "development_report", stop_after_claim)
    paused = fill.fill(tmp_path, saved, max_new=3, workers=1)
    assert paused["state"] == "paused" and paused["added"] == 1 and not paused["reserved"]
    run = ident[0]
    assert fill.recover(tmp_path) == []
    monkeypatch.setattr(fill, "development_report", real)
    result = fill.resume(tmp_path, run)
    assert result["added"] == 3
    with FillStore(tmp_path).session() as ledger:
        cursor = 0
        events = []
        while True:
            page = ledger.events(run, cursor, 2)
            events += page["items"]
            cursor = page["next_after"]
            if not page["more"]:
                break
        assert len(set(e["seq"] for e in events)) == len(events)
        assert [e["event"] for e in events if e["event"] in {"pausing", "added", "paused"}] == [
            "pausing",
            "added",
            "paused",
            "added",
            "added",
        ]
        assert not ledger.events(run, cursor, 1)["items"]
        assert ledger.listing(5, 0, scope=saved, state="budget_exhausted") == [result]


def test_cancel_is_terminal(tmp_path, plan):
    saved, _ = save(tmp_path, plan=plan)

    def cancel(event):
        if event["type"] == "added":
            fill.control(tmp_path, event["run_id"], "cancelling")

    result = fill.fill(tmp_path, saved, max_new=9, workers=1, on_event=cancel)
    assert result["state"] == "cancelled" and result["added"] == 1
    assert fill.control(tmp_path, result["run_id"], "cancelling") == result
    with pytest.raises(ValueError, match="terminal"):
        fill.resume(tmp_path, result["run_id"])
    assert fill.recover(tmp_path) == []
    assert fill.fill(tmp_path, saved, max_new=9, workers=1)["added"] == 8


def test_byte_rollback_resume_and_low_disk(tmp_path, plan, monkeypatch):
    saved, _ = save(tmp_path, plan=plan, max_bytes=1)
    stopped = fill.fill(tmp_path, saved, max_new=2, workers=1)
    assert stopped["state"] == "byte_exhausted" and stopped["metrics"]["charged_bytes"] == 0
    assert not stopped["reserved"] and not stopped["added"]
    assert MappingStore(tmp_path).check()["counts"]["evaluations"] == 0
    run = stopped["run_id"]
    done = fill.resume(tmp_path, run, max_bytes=1_000_000)
    assert done["added"] == 2 and 1000 < done["metrics"]["charged_bytes"] <= 1_000_000
    with pytest.raises(ValueError, match="reduce"):
        fill.resume(tmp_path, run, max_bytes=1)
    monkeypatch.setattr("quantlab.infrastructure.fill_resources.free_bytes", lambda _: 100)
    stopped = fill.resume(tmp_path, run, max_new=3)
    assert stopped["state"] == "disk_low" and stopped["added"] == 2 and not stopped["reserved"]
    assert stopped["metrics"]["charged_bytes"] == done["metrics"]["charged_bytes"]


def test_retry_and_concurrency_control(tmp_path, plan, monkeypatch):
    import sqlite3

    saved, _ = save(tmp_path, plan=plan)
    actual = fill.dispatch
    calls = []

    def contend(*args):
        calls.append(1)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return actual(*args)

    monkeypatch.setattr(fill, "dispatch", contend)
    monkeypatch.setattr(fill, "sleep", lambda seconds: None)
    job = fill.fill(tmp_path, saved, max_new=2, workers=2)
    assert job["added"] == 2 and job["metrics"]["retries"] == 1
    with FillStore(tmp_path).session() as ledger:
        events = ledger.events(job["run_id"], 0, 100)["items"]
        assert {"throttled", "retry"} <= {e["event"] for e in events}

    def busy(*args):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(fill, "dispatch", busy)
    failed = fill.resume(tmp_path, job["run_id"], max_new=3)
    assert failed["state"] == "retry_exhausted" and failed["metrics"]["retries"] == 4
    assert failed["added"] == 2


def test_planning_and_cli_discovery(tmp_path, plan):
    from quantlab.application.fill_planning import advise

    saved, result = save(tmp_path, plan=plan, max_new=2)

    def cli(*args):
        return json.loads(
            subprocess.check_output(
                [sys.executable, "-m", "quantlab", "mapping", *args, "--json"], timeout=40
            )
        )

    assert cli("scopes")[0]["saved_id"] == saved
    items = advise(tmp_path, saved, "gaps", limit=3)
    assert items["next_offset"] == 3 and items["gaps"] == 9
    next_items = advise(tmp_path, saved, "gaps", limit=3, offset=3)
    assert not {x["evaluation_id"] for x in items["items"]}.intersection(
        x["evaluation_id"] for x in next_items["items"]
    )
    proposals = cli("suggest", "--scope", saved)
    assert len(proposals["items"]) == 2
    assert set(proposals["items"][0]["params"]) == {"buy", "sell"}
    assert advise(tmp_path, saved, "estimate")["estimated_bytes"] is None
    assert not MappingStore(tmp_path).path.exists()
    job = fill.fill(tmp_path, saved, max_new=2, workers=1, mode="least-covered")
    estimate = advise(tmp_path, saved, "estimate")
    assert estimate["measured_writes"] == 2 and estimate["estimated_bytes"] > 0
    assert estimate["estimated_seconds"] is not None and estimate["gaps"] == 7
    assert cli("list", "--scope", result["scope_id"])[0] == job
    events = cli("watch", job["run_id"])["items"]
    assert [e["detail"]["evaluation_id"] for e in events if e["event"] == "added"] == [
        p["evaluation_id"] for p in proposals["items"]
    ]
