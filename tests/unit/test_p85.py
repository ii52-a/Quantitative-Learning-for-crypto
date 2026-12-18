"""All data here are fixtures. No exchange or user workspace required."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from quantlab.application import paper
from quantlab.domain.simulation import Order, Simulation
from quantlab.infrastructure import exposure, settings, transfer
from quantlab.infrastructure.records import ReportStore

T = 1735689600000
M = 60000


def config(**kw):
    return Simulation(
        dataset="demo",
        version="a" * 64,
        start=T - M,
        end=T + 2 * M,
        filters=dict(tick=0.25, step=0.1, min_notional=5),
        **kw,
    )


def funding():
    return dict(source="fixture", symbol="ETHUSDT", points=[dict(at=T, rate=0.001, mark=110)])


def bar(t, volume=10):
    return dict(
        open_time=t,
        available_at=t + M,
        volume=volume,
        open=100.0,
        high=100.0,
        low=100.0,
        close=100.0,
    )


@pytest.mark.parametrize("side,entry,cost", [("buy", 100.25, 0.022), ("sell", 99.75, -0.022)])
def test_historical_funding_and_partial(side, entry, cost):
    c = config(funding=funding())
    c.funding.check(c.start, c.end, "ETHUSDT")
    s = paper.opening(c, 100)
    paper.submit(c, s, Order(op="order", side=side, qty=0.3))
    s = paper.advance(c, s, bar(T - M, 2.5))
    assert s["entry"] == pytest.approx(entry) and abs(s["qty"]) == 0.2
    s = paper.advance(c, s, bar(T))
    assert s["metrics"]["funding"] == pytest.approx(cost)
    assert s["events"][-1]["source"] == "fixture"
    s = paper.advance(c, s, bar(T + M))
    assert s["qty"] == 0 and s["metrics"]["fills"] == 2
    assert s["cash"] == pytest.approx(1000 - 0.1 - 0.016 - cost)


def test_reject_bad_terms():
    c = config(funding=funding())
    with pytest.raises(ValueError, match="symbol"):
        c.funding.check(T, T + M, "BTCUSDT")
    with pytest.raises(ValueError, match="coverage"):
        c.funding.check(T, T + 480 * M + 1, "ETHUSDT")
    with pytest.raises(ValueError, match="fixed"):
        config(funding=funding(), funding_rate=0.01)
    with pytest.raises(ValueError, match="aligned"):
        config(funding={**funding(), "points": funding()["points"] * 2})
    s = paper.opening(c, 100)
    for qty, price in [(0.11, 100), (1, 100.1), (0.1, 10)]:
        with pytest.raises(ValueError):
            paper.submit(c, s, Order(op="order", side="buy", qty=qty, limit=price))
    assert s["orders"] == []


def test_disclosures_and_warmup(tmp_path):
    exposure.disclose(tmp_path, "ethusdt", T, T + M, "manual")
    market = dict(
        symbol="ETHUSDT", start=T + M, end_exclusive=T + 2 * M, interval="1m", higher=["1h"]
    )
    assert not list(exposure.overlaps(tmp_path, market))
    assert exposure.warm_start(market) == T - 300 * 60 * M
    market["start"] = T
    assert next(exposure.overlaps(tmp_path, market))["phase"] == "manual"
    assert list(exposure.protected_ranges(tmp_path, "ETHUSDT")) == [(T, T + M)]


def test_wal_backup_rollback_and_corruption(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "BASE", tmp_path)
    monkeypatch.delenv("QUANTLAB_WORKSPACE", raising=False)
    a = tmp_path / "workspace"
    b = tmp_path / "new"
    (a / "workspace").mkdir(parents=True)
    (a / "workspace" / "skip.csv").write_text("skip")
    reports = ReportStore(a)
    reports.archive(dict(id="first", type="trial", title="initial"), {}, "cli")
    with closing(sqlite3.connect(a / "reports.sqlite3")) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("DELETE FROM reports")
        db.commit()
        reports.archive(dict(id="item", type="trial", title="WAL test"), {}, "cli")
        assert (a / "reports.sqlite3-wal").stat().st_size > 0
        proposal = transfer.plan([a], b)
        assert not b.exists() and not proposal["sources"][0]["unknown"]
        result = transfer.transfer([a], b, proposal["token"])
        assert transfer.plan([a], b) == proposal
        assert not (b / "workspace").exists()
        assert transfer.transfer([a], b, proposal["token"])["databases"] == result["databases"]
        assert result["databases"]["reports.sqlite3"]["reports"]["rows"] == 1
        assert (
            transfer.restore(Path(result["backup"]), 0, tmp_path / "restored")["databases"]
            == result["databases"]
        )
        assert transfer.select(b)["workspace"] == str(b)
        monkeypatch.setenv("QUANTLAB_WORKSPACE", str(a))
        assert settings.workspace_status()["mismatch"]
        monkeypatch.delenv("QUANTLAB_WORKSPACE")
        b.rename(tmp_path / "gone")
        assert transfer.select()["workspace"] == str(a)
        (tmp_path / "gone").rename(b)
        (b / "reports.sqlite3").write_bytes(b"broken")
        with pytest.raises(ValueError, match="differs"):
            transfer.transfer([a], b, proposal["token"])


def test_conflict_retains_protection_and_frozen_plan(tmp_path):
    a, b, target = [tmp_path / x for x in ("a", "b", "target")]
    for i, path in enumerate([a, b]):
        path.mkdir()
        (path / "example.txt").write_text(str(i))
    exposure.disclose(b, "ETHUSDT", T, T + M, "legacy")
    token = transfer.plan([a, b], target)["token"]
    (b / "old.csv").write_text("unknown")
    with pytest.raises(ValueError, match="changed"):
        transfer.transfer([a, b], target, token)
    token = transfer.plan([a, b], target)["token"]
    result = transfer.transfer([a, b], target, token)
    assert result["isolated"] and (target / "example.txt").read_text() == "0"
    assert (T, T + M) in exposure.protected_ranges(target, "ETHUSDT")
    assert exposure.unknown_sources(target)


def test_block_active_and_resume(tmp_path):
    a = tmp_path / "source"
    a.mkdir()
    dest = tmp_path / "dest"
    (a / "job.json").write_text(json.dumps(dict(status="running")))
    with pytest.raises(ValueError, match="Active"):
        transfer.transfer([a], dest, transfer.plan([a], dest)["token"])
    assert not dest.exists()
    (a / "job.json").write_text(json.dumps(dict(status="completed")))
    token = transfer.plan([a], dest)["token"]
    assert transfer.transfer([a], dest, token)["token"] == token


def test_interrupted_copy_resumes_without_publishing(tmp_path, monkeypatch):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    for name in ["a", "b"]:
        (source / name).write_text(name)
    token = transfer.plan([source], target)["token"]
    copy = transfer.copy_checked

    def fail(src, dst, key):
        if src == source / "b":
            raise InterruptedError
        copy(src, dst, key)

    monkeypatch.setattr(transfer, "copy_checked", fail)
    with pytest.raises(InterruptedError):
        transfer.transfer([source], target, token)
    assert not target.exists()
    monkeypatch.setattr(transfer, "copy_checked", copy)
    assert len(transfer.transfer([source], target, token)["files"]) == 2


def test_conflicting_snapshot_heads_and_missing_partition(tmp_path):
    from quantlab.data.catalog import Snapshot, ingest
    from quantlab.data.sources import sample

    target = tmp_path / "merged"
    roots = [tmp_path / "first", tmp_path / "second"]
    versions = [
        ingest(root, "demo", "ETHUSDT", "sample", sample(n, T), synthetic=True)["version"]
        for n, root in zip((600, 700), roots, strict=True)
    ]
    proposal = transfer.plan(roots, target)
    assert any(x["file"] == "market/demo/HEAD" for x in proposal["conflicts"])
    transfer.transfer(roots, target, proposal["token"])
    assert Snapshot(target, "demo").version == versions[0]
    assert Snapshot(target, "demo", versions[1]).describe()["intervals"]["1m"]["rows"] == 700
    file = next(roots[1].rglob("*.parquet"))
    file.rename(file.with_suffix(".missing"))
    assert transfer.plan(roots, target)["sources"][1]["issues"]


def test_protect_nonempty_target_and_source(tmp_path):
    source = tmp_path / "source"
    dest = tmp_path / "other"
    source.mkdir()
    dest.mkdir()
    (source / "data").write_text("source")
    (dest / "data").write_text("other")
    with pytest.raises(ValueError, match="Non-empty"):
        transfer.transfer([source], dest, transfer.plan([source], dest)["token"])
    assert (dest / "data").read_text() == "other"
    with pytest.raises(ValueError, match="separate"):
        transfer.plan([source], source / "child")
