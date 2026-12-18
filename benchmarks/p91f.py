"""P9.1F synthetic catalog and task payload check. Never opens a user workspace."""

import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from threading import RLock
from time import perf_counter

from quantlab.application.records import records
from quantlab.infrastructure.search_store import SearchStore, _catalog_summary


def measure(query, cold=False):
    times = []
    for _ in range(20):
        if cold:
            _catalog_summary.cache_clear()
        start = perf_counter()
        query()
        times.append((perf_counter() - start) * 1000)
    return round(median(times), 2), round(sorted(times)[18], 2)


def seed(root, i):
    name = f"s{i}"
    store = SearchStore(root, name)
    with store.writer():
        store.save(
            dict(
                plan=dict(study_id=name, hypothesis=name, method="grid", origin="user", budget=9),
                market=dict(symbol="ETHUSDT", interval="1m", synthetic=True),
                created_via="cli",
                unique=9,
            )
        )
    return store


def main():
    from web_quant.backend.jobs import JobManager

    with TemporaryDirectory() as directory:
        root = Path(directory)

        def query():
            return records(root, limit=12)

        for i in range(1, 1001):
            seed(root, i)
            if i in (10, 100, 1000):
                assert query()["total"] == i
                print(i, measure(query, True), measure(query), flush=True)
    jobs = object.__new__(JobManager)
    jobs.lock = RLock()
    series = [dict(timestamp=1700000000000 + i * 28800000, rate=0.0001) for i in range(1095)]
    jobs.jobs = {
        i: dict(
            id=str(i),
            created_at=str(i),
            status="completed",
            config=dict(study_id=str(i), risk=dict(funding=series)),
        )
        for i in range(200)
    }

    def body(rows):
        return len(json.dumps(rows, separators=(",", ":")).encode())

    print(
        "bytes",
        body(list(jobs.jobs.values())),
        body(jobs.list()),
        "ms",
        measure(lambda: body(jobs.list())),
    )


if __name__ == "__main__":
    main()
