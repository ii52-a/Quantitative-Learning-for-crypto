"""F02.4 offline scale test. All databases are disposable synthetic fixtures."""

import argparse
import json
import platform
import random
import sqlite3
import sys
from hashlib import sha256, shake_128
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import polars as pl

from quantlab.application.library import similar
from quantlab.domain.mapping import ISOLATED_ENGINE, from_rules, identify
from quantlab.domain.search import Costs, Split, Strategy, digest
from quantlab.infrastructure.mapping_schema import store_strategy
from quantlab.infrastructure.registry import Registry

START = 1735689600000
MINUTE = 60000
SPLIT = Split()
COSTS = Costs.model_validate(Costs().model_dump()).model_dump()
SNAP = dict(
    dataset="scale",
    symbol="TESTUSDT",
    source="sample",
    synthetic=True,
    version=digest("f02.4-synthetic-v1"),
    interval="1m",
)


def context(index):
    start = START + index * MINUTE
    test = start + SPLIT.development * MINUTE
    return dict(
        engine=ISOLATED_ENGINE,
        costs=COSTS,
        split=SPLIT.model_dump(),
        warmup=300,
        market=dict(**SNAP, start=start, test_start=test, end_exclusive=test + SPLIT.test * MINUTE),
    )


def rule(index):
    series = dict(indicator="rsi", period=2 + index % 100)
    return Strategy(
        entry=dict(op="lt", left=series, right=20 + (index // 100) / 10),
        exit=dict(op="gt", left=series, right=70),
    )


def fixture_report(n):
    # Full-size deterministic report payloads, not simulated trades.
    def segment(bars, offset):
        pnl = round(((n * 17 + offset) % 1_000_003 - 500000) / 10000, 4)
        return dict(
            symbol=SNAP["symbol"],
            k_line="1m",
            bars=bars,
            initial=1000.0,
            final=round(1000 + pnl, 4),
            net_pnl=pnl,
            gross_pnl=round(pnl + 4, 4),
            fees=4.0,
            return_pct=round(pnl / 10, 4),
            trades=8,
            win=4,
            lose=4,
            breakeven=0,
            win_rate=50.0,
            avg_trade=round(pnl / 8, 6),
            stopped=False,
            max_drawdown_pct=round(6 + (n % 71) / 10, 2),
            exposure_pct=50.0,
            forced_exit=False,
        )

    return [
        dict(train=segment(SPLIT.train, i), validation=segment(SPLIT.validation, i + 7))
        for i in range(SPLIT.folds)
    ]


def populate(root, width):
    """90 full windows plus ten times width sparse windows. No live workspace."""
    store = Registry(root)
    if store.path.exists():
        raise FileExistsError("The benchmark needs an unused mapping database")
    store.prepare()
    size = 100 * width
    bits_per_row = ceil(SPLIT.development / 2)
    # Each byte stores two four-bit decisions. No bar has both signs.
    lut = bytes([0] * 240 + [1, 2, 4, 8, 16, 32, 64, 128] * 2)
    tick = perf_counter()
    with store.session() as db:
        db.execute("PRAGMA cache_size=-131072")
        with db:
            db.execute(
                "INSERT INTO snapshots VALUES (1,?,?,?,?,?)",
                (
                    SNAP["dataset"],
                    bytes.fromhex(SNAP["version"]),
                    SNAP["source"],
                    SNAP["symbol"],
                    True,
                ),
            )
            db.execute(
                "INSERT INTO execution_configs VALUES (1,?,?)",
                (ISOLATED_ENGINE, json.dumps(COSTS, sort_keys=True)),
            )
            db.execute(
                "INSERT INTO splits VALUES (1,?,?,?,?)",
                (SPLIT.train, SPLIT.validation, SPLIT.folds, SPLIT.test),
            )
            db.executemany(
                "INSERT INTO windows VALUES (?,1,'1m',?,?,?,300,1)",
                (
                    (
                        w + 1,
                        START + w * MINUTE,
                        START + (w + SPLIT.development + SPLIT.test) * MINUTE,
                        START + (w + SPLIT.development) * MINUTE,
                    )
                    for w in range(90 + 10 * width)
                ),
            )
            strategies = []
            for i in range(width):
                mapping = from_rules(*identify(rule(i), "1m"), context(0))
                sid = store_strategy(db, mapping)
                if sid != i + 1:
                    raise RuntimeError("Unexpected strategy collision")
                strategies.append(mapping.strategy_id)
        for first in range(0, size, 5000):
            reports, evaluations, signals = [], [], []
            for i in range(first, min(first + 5000, size)):
                w = i // width if i < 90 * width else 90 + i - 90 * width
                j = i % width
                key = bytes.fromhex(digest([context(w), strategies[j]]))
                folds = json.dumps(fixture_report(i), sort_keys=True, allow_nan=False)
                bits = shake_128(key).digest(bits_per_row).translate(lut)
                reports.append((i + 1, sha256(folds.encode()).digest(), folds))
                evaluations.append((i + 1, key, j + 1, w + 1, i + 1))
                signals.append((i + 1, bits, sha256(bits).digest()))
            with db:
                db.executemany("INSERT INTO reports VALUES (?,?,?)", reports)
                db.executemany("INSERT INTO evaluations VALUES (?,?,?,?,1,?)", evaluations)
                db.executemany("INSERT INTO signals VALUES (?,?,?)", signals)
            if len(evaluations) + first == size or (first + 5000) % 100000 == 0:
                print(
                    f"Seeded {first + len(evaluations):,} in {perf_counter() - tick:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        seconds = perf_counter() - tick
        try:
            pages = dict(db.execute("SELECT name,sum(pgsize) FROM dbstat GROUP BY name"))
        except sqlite3.OperationalError as exc:
            if "no such table: dbstat" not in str(exc):
                raise
            pages = None
    print("Checking all mappings", file=sys.stderr, flush=True)
    tick = perf_counter()
    check = store.check()
    if any(check["counts"][k] != size for k in ("evaluations", "reports", "signals")):
        raise RuntimeError("Incomplete fixture")
    return dict(
        rows=size,
        width=width,
        seed_seconds=seconds,
        check_seconds=perf_counter() - tick,
        check=check,
        db_bytes=store.path.stat().st_size,
        pages_bytes=pages,
    )


def timings(operation, count):
    """One warm-up, then nearest-rank percentiles. Validation is outside the clock."""
    operation()
    values = []
    for _ in range(count):
        tick = perf_counter()
        operation()
        values.append((perf_counter() - tick) * 1000)
    values.sort()
    return dict(
        n=count,
        p50_ms=round(values[ceil(count * 0.5) - 1], 3),
        p95_ms=round(values[ceil(count * 0.95) - 1], 3),
        max_ms=round(values[-1], 3),
    )


def reads(root, width, repeat):
    store = Registry(root)
    size = 100 * width
    windows = 90 + 10 * width
    offset = windows - 50
    rng = random.Random(42)
    with store.read() as db:
        dense = db.execute("SELECT hash FROM evaluations WHERE id=1").fetchone()[0].hex()
        family = db.execute("SELECT family FROM strategies WHERE id=1").fetchone()[0].hex()
        keys = [
            db.execute("SELECT hash FROM evaluations WHERE id=?", (k,)).fetchone()[0].hex()
            for k in rng.sample(range(1, size + 1), min(size, 40000))
        ]
    if store.lookup(dense)["folds"] != fixture_report(0):
        raise RuntimeError("Incorrect report")
    out = dict(
        lookup=timings(lambda: store.lookup(rng.choice(keys)), repeat * 5),
        family_page=timings(lambda: store.members(family, 50, 0), repeat),
        indicator_page=timings(lambda: store.strategies_using("rsi", None, 50, 0), repeat),
    )
    for n in (500, 10000, 50000):
        if n > size:
            continue
        expected = set(keys[: n * 4 // 5])
        mixed = keys[: n * 4 // 5] + [digest(["miss", i]) for i in range(n // 5)]
        rng.shuffle(mixed)
        if store.known(mixed) != expected:
            raise RuntimeError("Incorrect fingerprint coverage")
        out[f"known_{n}"] = timings(lambda keys=mixed: store.known(keys), repeat)
    end = START + windows * MINUTE

    def page(start, skip):
        return store.windows("scale", "1m", start, end, 50, skip)

    cursor = START + offset * MINUTE
    last = page(START, offset)
    if len(last) != 50 or last != page(cursor, 0) or page(START, 0)[0]["evaluations"] != width:
        raise RuntimeError("Window page mismatch")
    out["first_page"] = timings(lambda: page(START, 0), repeat)
    out["deep_offset"] = timings(lambda: page(START, offset), repeat)
    out["deep_seek"] = timings(lambda: page(cursor, 0), repeat)
    if similar(root, dense, 10, width)["scanned"] != width - 1:
        raise RuntimeError("Incomplete comparison")
    out["similar"] = timings(lambda: similar(root, dense, 10, width), repeat)
    return out


# Project exactly the same seven columns into SQLite and Zstandard Parquet.
# Integer units of 0.0001 percentage points avoid cross-engine summation drift.
PROJECTION = """
 SELECT e.id, e.strategy_id, e.window_id, e.execution_id, e.report_id, w.start_ms,
        CAST(round(json_extract(r.folds,'$[0].validation.return_pct')*10000) AS INTEGER) AS ret
 FROM evaluations e JOIN windows w ON w.id=e.window_id JOIN reports r ON r.id=e.report_id
"""


def analytics(root, size, repeat):
    from contextlib import closing

    store = Registry(root)
    path = root / "projection.sqlite3"
    parts = root / "projection"
    parts.mkdir()
    query = """SELECT CAST(floor(start_ms/86400000.0) AS BIGINT) AS day_id,
             count(*), sum(ret), min(ret), max(ret) FROM {} GROUP BY 1 ORDER BY 1"""
    with store.read() as source, closing(sqlite3.connect(path)) as flat, duckdb.connect() as lake:
        lake.execute("SET threads=4")
        flat.execute(
            "CREATE TABLE facts(id INTEGER PRIMARY KEY,strategy_id INTEGER,window_id INTEGER,execution_id INTEGER,report_id INTEGER,start_ms INTEGER,ret INTEGER)"
        )
        tick = perf_counter()
        cursor = source.execute(PROJECTION)
        columns = [c[0] for c in cursor.description]
        with flat:
            while batch := cursor.fetchmany(50000):
                flat.executemany("INSERT INTO facts VALUES(?,?,?,?,?,?,?)", batch)
        materialize = perf_counter() - tick
        tick = perf_counter()
        cursor = flat.execute("SELECT * FROM facts")
        index = 0
        while batch := cursor.fetchmany(50000):
            pl.DataFrame(batch, schema=columns, orient="row").write_parquet(
                parts / f"{index}.parquet", compression="zstd"
            )
            index += 1
        export = perf_counter() - tick
        lake.read_parquet(str(parts / "*.parquet")).create_view("facts")

        def raw():
            return source.execute(query.format("(" + PROJECTION + ")")).fetchall()

        def compact():
            return flat.execute(query.format("facts")).fetchall()

        def columnar():
            return lake.execute(query.format("facts")).fetchall()

        reference = raw()
        if (
            sum(r[1] for r in reference) != size
            or reference != compact()
            or reference != columnar()
        ):
            raise RuntimeError("Daily rollups differ")
        return dict(
            daily_digest=digest(reference),
            days=len(reference),
            sqlite_projection_bytes=path.stat().st_size,
            parquet_bytes=sum(p.stat().st_size for p in parts.iterdir()),
            sqlite_projection_seconds=materialize,
            parquet_from_projection_seconds=export,
            raw_sqlite=timings(raw, min(3, repeat)),
            flat_sqlite=timings(compact, repeat),
            parquet_duckdb=timings(columnar, repeat),
        )


def _init_writers(barrier):
    global _start
    _start = barrier


def _study(root, plan):
    from quantlab.application.search import run

    rows = []
    _start.wait(timeout=120)
    t = perf_counter()
    run(root, plan, on_result=rows.append)
    return dict(
        start=t,
        stop=perf_counter(),
        reused=sum(r["reused"] for r in rows),
        completed=len(rows),
        ledger=digest([(r["evaluation_id"], r["folds"]) for r in rows]),
    )


def writers(root, width, side=16):
    from concurrent.futures import ProcessPoolExecutor, wait
    from multiprocessing import get_context

    from quantlab.application.exploration import coverage
    from quantlab.application.plans import generate
    from quantlab.data.catalog import ingest
    from quantlab.data.sources import sample

    store = Registry(root)
    market = ingest(
        root, "workload", "TESTUSDT", "sample", sample(6000, START), periods=["5m"], synthetic=True
    )
    plan = generate(
        "probe", "workload", None, "1m", ["5m"], ["ema"], range(5, 5 + side), "grid", side**2, 42
    )
    plan = plan.model_copy(
        update=dict(market=plan.market.model_copy(update=dict(version=market["version"])))
    )
    ctx = get_context("spawn")
    results = []
    with store.read() as db:
        key = db.execute("SELECT hash FROM evaluations WHERE id=1").fetchone()[0].hex()
    base = width * 100
    for n, shared in [(1, False), (2, False), (4, False), (4, True)]:
        plans = [
            plan.model_copy(
                update=dict(
                    study_id=f"writer-{n}-{int(shared)}-{i}",
                    costs=Costs(slippage_bps=20 if shared else 2 * n + i),
                )
            )
            for i in range(n)
        ]
        before = coverage(root, plans[0], None, 1)
        if before["uncovered"] != side**2:
            raise RuntimeError("Unexpected shared evaluation context")
        samples = []
        with ProcessPoolExecutor(
            max_workers=n, mp_context=ctx, initializer=_init_writers, initargs=(ctx.Barrier(n),)
        ) as pool:
            futures = [pool.submit(_study, root, p) for p in plans]
            pending = set(futures)
            while pending:
                _, pending = wait(pending, timeout=0.02)
                t = perf_counter()
                store.lookup(key)
                samples.append((t, (perf_counter() - t) * 1000))
            rows = [f.result() for f in futures]
        start = min(r["start"] for r in rows)
        stop = max(r["stop"] for r in rows)
        latencies = sorted(v for t, v in samples if start <= t <= stop)
        after = coverage(root, None, plans[0].study_id, 1)
        hits = sum(r["reused"] for r in rows)
        new = side**2 * (1 if shared else n)
        base += new
        with store.read() as db:
            count = db.execute("SELECT count(*) FROM evaluations").fetchone()[0]
        if (
            count != base
            or after["mapped"] != side**2
            or after["uncovered"]
            or hits != side**2 * n - new
            or any(r["completed"] != side**2 for r in rows)
            or (shared and len({r["ledger"] for r in rows}) != 1)
        ):
            raise RuntimeError("Incorrect result under concurrent writes")
        results.append(
            dict(
                processes=n,
                shared=shared,
                committed=n * side**2,
                created=new,
                reused=hits,
                elapsed_s=stop - start,
                committed_per_s=n * side**2 / (stop - start),
                read_samples=len(latencies),
                read_p95_ms=latencies[ceil(len(latencies) * 0.95) - 1] if latencies else None,
            )
        )
    return results


def preview(root):
    """Time full plan expansion and identity derivation separately from SQL membership."""
    from quantlab.application.exploration import coverage
    from quantlab.application.plans import generate

    plan = generate(
        "wide", "workload", None, "1m", ["5m"], ["ema"], range(5, 105), "grid", 10000, 42
    )
    tick = perf_counter()
    result = coverage(root, plan, None, 5)
    elapsed = perf_counter() - tick
    if (
        result["unique_evaluations"] != 10000
        or result["mapped"] != 256
        or result["uncovered"] != 9744
    ):
        raise RuntimeError("Wide-plan coverage mismatch")
    return dict(
        seconds=elapsed,
        unique=result["unique_evaluations"],
        mapped=result["mapped"],
        uncovered=result["uncovered"],
    )


def measure(root, seed, repeat):
    width = seed["width"]
    out = dict(
        schema="quantlab.mapping-scale.v1",
        synthetic=True,
        python=platform.python_version(),
        sqlite=sqlite3.sqlite_version,
        duckdb=duckdb.__version__,
        polars=pl.__version__,
        seed=seed,
    )
    print("Measuring indexed reads", file=sys.stderr, flush=True)
    out["read"] = reads(root, width, repeat)
    print("Comparing analytical projections", file=sys.stderr, flush=True)
    out["analysis"] = analytics(root, seed["rows"], repeat)
    print("Racing real studies", file=sys.stderr, flush=True)
    out["writers"] = writers(root, width)
    out["coverage"] = preview(root)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--width", type=int, default=10000, help="Distinct strategies, 100 evaluations each"
    )
    parser.add_argument("--repeat", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.width <= 10000 or args.repeat < 1:
        parser.error("Expected 1..10000 strategies and positive repeats")
    with TemporaryDirectory(prefix="quantlab-f024-") as tmp:
        root = Path(tmp)
        print(json.dumps(measure(root, populate(root, args.width), args.repeat), indent=2))
