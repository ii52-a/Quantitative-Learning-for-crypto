from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from quantlab.data import catalog
from quantlab.data.bars import MINUTE, T, aggregate, normalize
from quantlab.data.catalog import Snapshot, ingest
from quantlab.data.service import query, window
from quantlab.data.sources import import_file, sample
from quantlab.domain.market import timestamp

START = timestamp("2025-01-01")


def seed(root, frame, periods=(), name="demo"):
    return ingest(root, name, "ETHUSDT", "sample", frame, periods=periods, synthetic=True)


def test_append_correction_and_gap_repair_equal_full_rebuild(tmp_path):
    start = timestamp("2025-01-27")
    data = sample(14 * 1440, start)
    periods = ["5m", "30m", "1h", "3d", "1w", "1mo"]
    # A week spans Jan/Feb. Remove one interior bar and append a previously open bucket.
    first = seed(tmp_path, data[:8000].filter(T != start + 10 * MINUTE), periods)
    old = Snapshot(tmp_path, "demo", first["version"])
    assert old.validate("1m")["gaps"] == [
        {"from_ms": start + 10 * MINUTE, "to_ms": start + 11 * MINUTE}
    ]
    assert old.validate("30m")["gaps"] == [{"from_ms": start, "to_ms": start + 30 * MINUTE}]
    assert old.read("30m")["open_time"][0] == start + 30 * MINUTE
    seed(tmp_path, data[8000:])
    seed(tmp_path, data[10:11])
    assert Snapshot(tmp_path, "demo").validate("1m")["valid"]
    before = Snapshot(tmp_path, "demo")
    correction = data[9:10].with_columns(pl.lit(9999.0).alias("high"))
    response = seed(tmp_path, correction)
    assert response["changed_base_partitions"] == 1
    after = Snapshot(tmp_path, "demo")
    assert after.parts("1m")["2025-02"] == before.parts("1m")["2025-02"]
    assert after.read("1w")["high"][0] == 9999
    assert old.read("1m").height == 7999
    assert not old.validate("1m")["valid"]
    assert seed(tmp_path, correction)["version"] == response["version"]
    complete = data.with_columns(
        pl.when(T == start + 9 * MINUTE).then(9999.0).otherwise("high").alias("high")
    )
    seed(tmp_path, complete, periods, "rebuilt")
    other = Snapshot(tmp_path, "rebuilt")
    for period in ["1m", *periods]:
        assert_frame_equal(after.read(period), other.read(period))


def test_calendar_february_and_partial_edges():
    start = timestamp("2024-01-31T23:59Z")
    data = normalize(sample(29 * 1440 + 2, start), "1m", timestamp("2024-03-02"))
    month = aggregate(data, "1mo")
    assert month.height == 1
    assert month.item(0, "open_time") == timestamp("2024-02-01")
    assert month.item(0, "available_at") == timestamp("2024-03-01")
    assert month.item(0, "volume") == data["volume"][1:-1].sum()


def test_alignment_no_lookahead_event_replay_or_stale_close(tmp_path):
    frame = sample(190, START).filter(T != START + 65 * MINUTE)
    seed(tmp_path, frame, ["1h", "5m"])
    snap = Snapshot(tmp_path, "demo")
    aligned = query(snap, "5m", start=START, higher=["1h"])
    assert aligned["1h_close"][:11].null_count() == 11
    assert aligned["1h_new"].sum() == 2
    assert aligned["1h_open_time"][11] == START
    assert aligned.filter(pl.col("available_at") == START + 120 * MINUTE)["1h_close"][0] is None
    assert aligned.filter(pl.col("1h_available_at") > pl.col("available_at")).is_empty()
    page = query(snap, "5m", start=START + 60 * MINUTE, limit=2, higher=["1h"])
    assert not page["1h_new"].any()
    assert_frame_equal(page, aligned.slice(12, 2))
    assert snap.query("1h", as_of=START + 60 * MINUTE - 1).is_empty()
    assert snap.query("1h", as_of=START + 60 * MINUTE).height == 1
    with pytest.raises(ValueError, match="consecutive"):
        window(snap, "1m", 100, 10, START + 20 * MINUTE)


def test_delay_is_propagated(tmp_path):
    frame = sample(65, START).with_columns((T + MINUTE).alias("available_at"))
    frame = frame.with_columns(
        pl.when(T == START + 59 * MINUTE)
        .then(T + MINUTE + 1)
        .otherwise("available_at")
        .alias("available_at")
    )
    seed(tmp_path, frame, ["5m", "1h"])
    snap = Snapshot(tmp_path, "demo")
    assert snap.query("1h", as_of=START + 60 * MINUTE).is_empty()
    assert snap.query("1h", as_of=START + 60 * MINUTE + 1).height == 1
    with pytest.raises(ValueError, match="delayed"):
        window(snap, "1m", 55, 10)


@pytest.mark.parametrize(
    "bad",
    [
        pl.lit(-1).alias("volume"),
        pl.lit(float("nan")).alias("close"),
        pl.lit(1).alias("high"),
        pl.lit(False).alias("is_complete"),
        (T + 1).alias("open_time"),
        T.alias("available_at"),
        (T + 123).alias("close_time"),
    ],
)
def test_invalid_rows_rejected_before_publish(tmp_path, bad):
    with pytest.raises(ValueError):
        seed(tmp_path, sample(60, START).with_columns(bad))
    assert catalog.catalog(tmp_path) == []


def test_duplicates_and_future_and_bad_paths(tmp_path):
    frame = sample(10, START)
    with pytest.raises(ValueError, match="Duplicate"):
        seed(tmp_path, pl.concat([frame, frame]))
    with pytest.raises(ValueError, match="unavailable"):
        normalize(frame, "1m", START + 10 * MINUTE - 1)
    with pytest.raises(ValueError, match="dataset name"):
        seed(tmp_path, frame, name="../escape")
    with pytest.raises(ValueError, match="symbol"):
        ingest(tmp_path, "demo", "a/b", "csv", frame)


def test_checksum_and_atomic_head(tmp_path, monkeypatch):
    frame = sample(60, START)
    version = seed(tmp_path, frame, ["5m"])["version"]
    with monkeypatch.context() as patch:

        def fail(*args):
            raise RuntimeError("simulated failure")

        patch.setattr(catalog, "aggregate", fail)
        with pytest.raises(RuntimeError, match="simulated failure"):
            seed(tmp_path, sample(30, START + 60 * MINUTE))
    snap = Snapshot(tmp_path, "demo")
    assert snap.version == version and snap.read("1m").height == 60
    Path(snap.files("1m")[0]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Checksum"):
        snap.validate("1m")


def test_readonly_standard_import_and_warmup(offline_market, tmp_path):
    db = offline_market / "ETHUSDT_aggerate.db"
    original = db.read_bytes()
    for alias in ("30min", "1W", "1ME"):
        with pytest.raises(ValueError, match="Unsupported interval"):
            import_file(db, alias)
    source, frame = import_file(db, "30m")
    ingest(tmp_path, "standard", "ETHUSDT", source, frame, base="30m", synthetic=True)
    assert original == db.read_bytes()
    snap = Snapshot(tmp_path, "standard")
    start = START + 500 * 30 * MINUTE
    out = window(snap, "30m", 200, 300, start)
    assert out["open_time"][300] == start and len(out) == 500
    assert snap.validate("30m")["valid"]
    with pytest.raises(ValueError, match="consecutive"):
        window(snap, "30m", 200, 300, START)


def test_query_prunes_only_fully_covered_months(tmp_path):
    boundary = timestamp("2025-02-01")
    start = boundary - 5 * MINUTE
    seed(tmp_path, sample(10, start))
    snap = Snapshot(tmp_path, "demo")
    assert len(snap.files("1m", limit=3)) == 1
    assert snap.query("1m", stop=boundary + MINUTE, limit=3)["open_time"].to_list() == [
        boundary - 2 * MINUTE,
        boundary - MINUTE,
        boundary,
    ]
    assert snap.query("1m", as_of=boundary + MINUTE, limit=3)["open_time"].to_list() == [
        boundary - 2 * MINUTE,
        boundary - MINUTE,
        boundary,
    ]
    assert snap.query("1m", start=boundary - MINUTE, limit=2)["open_time"].to_list() == [
        boundary - MINUTE,
        boundary,
    ]
    assert snap.query("1m", start=start + 1, stop=start + 2).is_empty()


def test_import_rejects_mixed_symbols_and_conflicting_sources(tmp_path):
    frame = sample(5, START)
    seed(tmp_path, frame)
    with pytest.raises(ValueError, match="symbol"):
        seed(tmp_path, frame.with_columns(pl.lit("BTCUSDT").alias("symbol")))
    with pytest.raises(ValueError, match="source"):
        ingest(tmp_path, "demo", "ETHUSDT", "csv", frame)
