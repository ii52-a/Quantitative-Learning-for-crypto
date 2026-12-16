"""Reproducible offline smoke benchmark for immutable market partitions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from quantlab.data.bars import MINUTE
from quantlab.data.catalog import Snapshot, ingest
from quantlab.data.sources import sample
from quantlab.domain.market import timestamp


def measure(root: Path, count=1_000_000):
    start = timestamp("2023-01-01")
    frame = sample(count, start)
    periods = ["5m", "15m", "30m", "1h", "4h"]
    tick = perf_counter()
    first = ingest(root, "bench", "TESTUSDT", "sample", frame, periods=periods, synthetic=True)
    full = perf_counter() - tick
    extra = sample(1, start + count * MINUTE)
    tick = perf_counter()
    updated = ingest(root, "bench", "TESTUSDT", "sample", extra, synthetic=True)
    elapsed = perf_counter() - tick
    snap = Snapshot(root, "bench")
    tick = perf_counter()
    result = snap.query("1m", limit=2000)
    query = perf_counter() - tick
    if result.height != 2000 or result["open_time"][-1] != start + count * MINUTE:
        raise RuntimeError("Incorrect final window")
    if updated["changed_base_partitions"] != 1 or updated["intervals"]["1m"]["rows"] != count + 1:
        raise RuntimeError("Unexpected incremental write")
    return {
        "minutes": count,
        "derived": periods,
        "partitions": first["changed_base_partitions"],
        "full_seconds": full,
        "append_one_seconds": elapsed,
        "latest_2000_seconds": query,
    }


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(measure(Path(tmp))))
