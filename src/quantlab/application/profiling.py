"""Isolated, offline benchmark. Never append to a user's study or score the test set."""

import importlib
import json
import os
import platform
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from itertools import batched, islice
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from quantlab.data.catalog import Snapshot
from quantlab.domain.search import SearchPlan, digest
from quantlab.infrastructure.search_store import SearchStore

from .accelerator import CudaRules
from .directional import execute
from .sampling import proposals
from .search import Evaluator, pin, scheduled


def elapsed(start):
    return (perf_counter() - start) * 1000


def peak():
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        return round(usage.ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024), 2)
    except ImportError:
        return None


class Meter(Evaluator):
    def __init__(self, root, plan, market, mode):
        importlib.import_module("quantlab.application.account")
        start = perf_counter()
        super().__init__(root, plan, market)
        self.times = Counter(load=elapsed(start))
        self.engine = partial(execute, fast=mode != "reference")
        if mode == "reference":
            self.signals.evaluate = self.signals.evaluate.__wrapped__
        self.gpu = CudaRules() if mode == "cuda" else None

    def segment(self, events, left, right, protection=None):
        trace = {}
        start = perf_counter()
        summary = self.engine(
            self.spec,
            self.frame[left:right],
            events[left:right],
            trace=trace,
            with_metrics=True,
            tape=self.tape,
            protection=protection,
        )
        self.times["matching"] += elapsed(start)
        start = perf_counter()
        self.ledger.update(bytes.fromhex(digest(trace["trades"])))
        self.ledger.update(trace["equity"].tobytes())
        self.ledger.update(trace["drawdown"].tobytes())
        self.trades += len(trace["trades"])
        self.times["audit"] += elapsed(start)
        return summary.model_dump()

    def measure(self, key, indices):
        start = perf_counter()
        params, strategy = self.plan.expand(indices)
        self.times["expansion"] += elapsed(start)
        start = perf_counter()
        events = (
            self.gpu.events(self.signals, strategy) if self.gpu else self.signals.events(strategy)
        )
        self.times["indicators_rules"] += elapsed(start)
        self.ledger = sha256(events.tobytes())
        self.trades = 0
        row = dict(
            candidate=key,
            trial_id=key,
            indices=indices,
            params=params,
            **self.metrics(events, strategy.protection),
        )
        row.update(ledger=self.ledger.hexdigest(), trades=self.trades)
        times = self.times
        self.times = Counter()
        return row, times, peak()


def init_meter(*args):
    global _meter
    _meter = Meter(*args)


def batch(items):
    return [_meter.measure(*item) for item in items]


def echo(payload):
    return payload


def measure(root, plan, market, mode, workers, boot):
    start = perf_counter()
    candidates, _ = plan.candidates()
    phases = Counter(index=elapsed(start))
    records = []
    keys = islice(proposals(plan, candidates, records), plan.budget)
    work = ((key, candidates[key]) for key in keys)
    args = (root, plan, market, mode)
    pool = None
    meter = None
    maximum = 0
    ipc = []
    ledger = sha256()
    trades = 0
    with TemporaryDirectory() as tmp:
        store = SearchStore(Path(tmp), "scratch")
        session = store.session() if mode != "reference" else nullcontext()
        with store.writer(), session:
            store.save(dict(plan=plan.model_dump(mode="json"), market=market))
            if workers == 1:
                meter = Meter(*args)
                results = (meter.measure(k, v) for k, v in work)
            else:
                pool = ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=get_context("spawn"),
                    initializer=init_meter,
                    initargs=args,
                )
                results = scheduled(pool, batch, batched(work, 4), workers)
            first = perf_counter()
            try:
                for row, times, rss in results:
                    if not records:
                        phases["first_result"] = elapsed(first)
                    phases.update(times)
                    maximum = max(maximum, rss or 0)
                    trades += row["trades"]
                    ledger.update(bytes.fromhex(digest(row)))
                    start = perf_counter()
                    store.checkpoint(row)
                    phases["persistence"] += elapsed(start)
                    records.append(dict(candidate=row["candidate"], train_score=row["train_score"]))
                # Probe the same serialized result after the queue has drained.
                if pool:
                    for _ in range(7):
                        start = perf_counter()
                        pool.submit(echo, row).result()
                        ipc.append(elapsed(start))
            finally:
                if pool:
                    pool.shutdown()
    total = elapsed(boot)
    return dict(
        mode=mode,
        workers=workers,
        wall_ms=total,
        throughput=len(records) * 1000 / total,
        phases_ms=dict(phases),
        ipc_roundtrip_ms=median(ipc) if ipc else None,
        main_peak_mib=peak(),
        max_worker_peak_mib=maximum if pool else None,
        candidates=len(records),
        trades=trades,
        ledger=ledger.hexdigest(),
        cuda=meter.gpu.stats if meter and meter.gpu else None,
    )


def tree_rss(pid):
    """Sum RSS for the private benchmark process group, counting shared pages per process."""
    if not sys.platform.startswith("linux"):
        return 0
    pages = 0
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if os.getpgid(int(proc.name)) == pid:
                pages += int((proc / "statm").read_text().split()[1])
        except (OSError, IndexError):
            continue
    return pages * os.sysconf("SC_PAGE_SIZE")


def launch(root, plan, market, mode, workers):
    payload = dict(
        root=str(root), plan=plan.model_dump(mode="json"), market=market, mode=mode, workers=workers
    )
    start = perf_counter()
    with subprocess.Popen(
        [sys.executable, "-m", __name__],
        text=True,
        start_new_session=sys.platform.startswith("linux"),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as child:
        done = threading.Event()
        rss = 0

        def monitor():
            nonlocal rss
            while not done.wait(0.01):
                rss = max(rss, tree_rss(child.pid))

        sampler = threading.Thread(target=monitor, daemon=True)
        sampler.start()
        try:
            output, error = child.communicate(json.dumps(dict(payload, boot=start)))
        except BaseException:
            child.kill()
            raise
        finally:
            done.set()
            sampler.join()
    if child.returncode:
        raise RuntimeError(error[-1500:] or "Benchmark process stopped")
    result = json.loads(output)
    result["sampled_tree_peak_mib"] = round(rss / 2**20, 2) if rss else None
    return result


def benchmark(root, plan, workers, repeat, gpu):
    if not 1 <= workers <= 32 or not 1 <= repeat <= 20:
        raise ValueError("Expected 1..32 workers and 1..20 repetitions")
    if plan.method in ("tpe", "anneal", "evolution", "hybrid", "auto") and workers != 1:
        raise ValueError("Use one worker for adaptive search")
    # Resolve HEAD once locally. No network or synthetic fallback.
    snapshot = Snapshot(root, plan.market.dataset, plan.market.version)
    plan = plan.model_copy(
        update=dict(market=plan.market.model_copy(update=dict(version=snapshot.version)))
    )
    start = perf_counter()
    _, higher = plan.candidates()
    market = pin(root, plan, higher)
    pin_ms = elapsed(start)
    variants = [("reference", 1), ("cpu", 1)]
    if workers > 1:
        variants.append(("cpu", workers))
    if gpu:
        variants.append(("cuda", 1))
    comparisons = []
    expected = None
    for mode, count in variants:
        runs = []
        for _ in range(repeat):
            row = launch(root, plan, market, mode, count)
            if row.get("unavailable"):
                break
            if expected is None:
                expected = row["ledger"]
            if expected != row["ledger"]:
                raise ValueError(f"{mode}/{count}: per-trade, signal, equity or summary mismatch")
            runs.append(row)
        if runs:
            wall = median(r["wall_ms"] for r in runs)
            comparisons.append(
                dict(
                    mode=mode,
                    workers=count,
                    median_ms=wall,
                    speedup=comparisons[0]["median_ms"] / wall if comparisons else 1.0,
                    candidates_per_second=runs[0]["candidates"] * 1000 / wall,
                    verified=True,
                    runs=runs,
                )
            )
        else:
            comparisons.append(dict(mode=mode, verified=False, unavailable=row["unavailable"]))
    cpu = Path("/proc/cpuinfo")
    quota = Path("/sys/fs/cgroup/cpu.max")
    return dict(
        schema_version="quantlab.benchmark.v1",
        market=market,
        plan=plan.model_dump(mode="json"),
        pin_ms=pin_ms,
        ledger=expected,
        repeat=repeat,
        variants=comparisons,
        hardware=dict(
            cpu=next(
                (
                    line.split(":", 1)[-1].strip()
                    for line in cpu.read_text().splitlines()
                    if line.startswith("model name")
                ),
                platform.processor(),
            )
            if cpu.exists()
            else platform.processor(),
            cpu_quota=quota.read_text().strip() if quota.exists() else None,
            logical_cpus=os.cpu_count(),
            python=platform.python_version(),
            platform=platform.platform(),
            packages={k: version(k) for k in ("polars", "numpy", "pandas", "numba", "duckdb")},
        ),
    )


if __name__ == "__main__":
    request = json.load(sys.stdin)
    request["root"] = Path(request["root"])
    request["plan"] = SearchPlan.model_validate(request["plan"])
    importlib.import_module("quantlab.application.account")
    cold = elapsed(request["boot"])
    try:
        result = measure(**request)
        result["phases_ms"]["cold_start"] = cold
    except (ImportError, RuntimeError, OSError) as exc:
        if request["mode"] != "cuda":
            raise
        result = {"unavailable": str(exc)}
    print(json.dumps(result, allow_nan=False))
