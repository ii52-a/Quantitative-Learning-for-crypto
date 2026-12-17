"""Finite development-only fills. Child processes have no authority to commit results."""

import sqlite3
from collections import Counter
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack
from heapq import heapify, heappop, heappush
from itertools import groupby, islice
from multiprocessing import get_context
from time import monotonic, sleep

from filelock import Timeout

from quantlab.data.bars import now_ms
from quantlab.domain.mapping import describe
from quantlab.domain.search import SearchPlan, digest
from quantlab.infrastructure.exposure import protected_ranges, registry_lock
from quantlab.infrastructure.fill_resources import ResourceLimit, Resources
from quantlab.infrastructure.fills import ACTIVE, REQUESTS, FillStore
from quantlab.infrastructure.mapping import MappingStore

from . import coverage
from .backtest import WARMUP
from .search import Evaluator, development_report

MODES = ("grid", "round-robin", "least-covered")
CHUNK = 500


class Inventory:
    """One byte per normalized target. Preserve only dimensions and sparse shard progress."""

    def __init__(self, normalized):
        self.scope, self.markets, self.strategies, _, self.context = normalized
        self.starts = {m["start"]: i for i, m in enumerate(self.markets)}
        self.ids = sorted(self.strategies, key=lambda k: (self.strategies[k]["family_id"], k))
        self.order = {sid: i for i, sid in enumerate(self.ids)}
        self.flags = [bytearray(len(self.ids)) for _ in self.markets]
        self.groups = []
        left = 0
        for family, group in groupby(self.ids, lambda sid: self.strategies[sid]["family_id"]):
            right = left + sum(1 for _ in group)
            self.groups.append((family, left, right))
            left = right

    def observe(self, row):
        state = row["state"]
        line = self.flags[self.starts[row["start_ms"]]]
        line[self.order[row["strategy_id"]]] = {
            "gap": 1,
            "mapped": 2,
            "blocked": 3,
            "protected": 0,
        }[state]

    def positions(self, mode):
        if mode == "grid":
            for i, line in enumerate(self.flags):
                for j, flag in enumerate(line):
                    if flag == 1:
                        yield i, j
            return
        heap = []
        for i, line in enumerate(self.flags):
            for g, (_, left, right) in enumerate(self.groups):
                pos = line.find(b"\x01", left, right)
                if pos < 0:
                    continue
                total = right - left - line.count(0, left, right)
                hits = line.count(2, left, right)
                priority = hits / total if mode == "least-covered" else 0
                heap.append((priority, i, g, pos, hits, total))
        heapify(heap)
        while heap:
            priority, i, g, pos, hits, total = heappop(heap)
            yield i, pos
            nxt = self.flags[i].find(b"\x01", pos + 1, self.groups[g][2])
            if nxt >= 0:
                priority = (hits + 1) / total if mode == "least-covered" else priority + 1
                heappush(heap, (priority, i, g, nxt, hits + 1, total))

    def candidates(self, mode, exhausted):
        for i, j in self.positions(mode):
            sid = self.ids[j]
            item = self.strategies[sid]
            family = item["family_id"]
            if family in exhausted:
                continue
            market = self.markets[i]
            eid = digest([{**self.context, "market": market}, sid])
            begin = min(
                coverage.warmup_start(market, tf) for tf in [market["interval"], *item["higher"]]
            )
            yield dict(
                eid=eid,
                market=market,
                indices=item["indices"],
                higher=item["higher"],
                family=family,
                begin=begin,
                shard=f"{i}/{family}/{j // CHUNK}",
            )


class Calculator:
    """Keep the signal cache local to one process and one pinned window."""

    def __init__(self, root, plan):
        self.root = root
        self.plan = plan
        self.evaluator = None
        self.current = None

    def compute(self, item):
        key = (item["market"]["start"], item["higher"])
        if key != self.current:
            market = {**item["market"], "higher": item["higher"]}
            self.evaluator = Evaluator(self.root, self.plan, market)
            self.current = key
        _, strategy = self.plan.expand(item["indices"])
        return development_report(self.evaluator, strategy)


def init_worker(root, plan):
    global _worker
    _worker = Calculator(root, plan)


def compute(item):
    return _worker.compute(item)


def submitter(stack, root, plan, workers):
    if workers == 1:
        local = Calculator(root, plan)

        def submit(item):
            future = Future()
            try:
                future.set_result(local.compute(item))
            except Exception as exc:
                future.set_exception(exc)
            return future

        return submit
    pool = stack.enter_context(
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=init_worker,
            initargs=(root, plan),
        )
    )
    return lambda item: pool.submit(compute, item)


def summary(result):
    return {
        k: result[k]
        for k in (
            "target",
            "unique",
            "mapped",
            "coverage",
            "gaps",
            "blocked",
            "protected",
            "reasons",
        )
    }


def dispatch(ledger, db, run, plan, options, batch, submit, exhausted, on_event, meter):
    """Lock buckets in a stable order, reserve, compute outside transactions, then settle."""
    root = ledger.root
    store = MappingStore(root)
    counts = Counter()
    events = []
    with ExitStack() as locks:
        keys = {item["eid"][:2] for item in batch}
        started = monotonic()
        held = {}
        for k in sorted(keys):
            lock = store.key_lock(k)
            locks.enter_context(lock.acquire(timeout=0.75))
            held[k] = lock
        for item in batch:
            ledger.reconcile(db, item["eid"])
        queued = []
        with registry_lock(root).acquire(timeout=0.75):
            meter.wait_ms = (monotonic() - started) * 1000
            meter.check()
            read_start = monotonic()
            guards = list(protected_ranges(root, plan.market.symbol))
            for item in batch:
                key = item["eid"]
                if db.execute(
                    "SELECT 1 FROM evaluations WHERE hash=?", (bytes.fromhex(key),)
                ).fetchone():
                    counts["reused"] += 1
                    continue
                if any(
                    item["begin"] < end and start < item["market"]["test_start"]
                    for start, end in guards
                ):
                    continue
                meter.read_ms = (monotonic() - read_start) * 1000
                family = item["family"]
                token = ledger.claim(run, item, options["family_limits"].get(family))
                if token is None:
                    exhausted.add(family)
                    continue
                queued.append((item, token))
        pending = [(item, token, submit(item)) for item, token in queued]
        for item, token, future in pending:
            key = item["eid"]
            try:
                folds, bits = future.result()
            except (ValueError, LookupError, FileNotFoundError, ArithmeticError) as exc:
                ledger.settle(token, "failed", str(exc))
                outcome = "failed"
                exhausted.discard(item["family"])
            else:
                _, strategy = plan.expand(item["indices"])
                mapping = describe(plan, item["market"], strategy, WARMUP)
                if mapping.evaluation_id != key:
                    raise ValueError("Evaluation identity changed during fill")
                _, _, hit = store.resolve(
                    db,
                    mapping,
                    lambda folds=folds: folds,
                    signature=lambda bits=bits: bits,
                    receipt=(run, token, now_ms()),
                    lock=held[key[:2]],
                    resources=meter,
                )
                outcome = "reused" if hit else "added"
                ledger.settle(token, outcome)
            counts[outcome] += 1
            events.append(dict(type=outcome, run_id=run, evaluation_id=key))
    if on_event:
        for event in events:
            on_event(event)
    return counts


def execute(ledger, db, job, spec, normalized, on_event, meter):
    root, run = ledger.root, job["run_id"]
    plan = SearchPlan.model_validate(spec["plan"])
    opts = spec["options"]
    inventory = Inventory(normalized)
    exhausted = set()
    remaining = job["max_new"] - job["added"]
    stats = Counter()
    last_poll = 0

    def stopping():
        nonlocal last_poll
        now = monotonic()
        if now - last_poll < 0.2:
            return False
        last_poll = now
        return ledger.state(run) in REQUESTS

    meter.check()
    coverage.preview(root, spec, normalized=normalized, write=inventory.observe, stop=stopping)
    with ExitStack() as stack:
        submit = submitter(stack, root, plan, job["workers"])
        items = inventory.candidates(job["mode"], exhausted)
        while remaining and ledger.state(run) == "running":
            meter.check()
            batch = list(islice(items, min(remaining, meter.width)))
            if not batch:
                break
            delta = dispatch(ledger, db, run, plan, opts, batch, submit, exhausted, on_event, meter)
            stats.update(delta)
            remaining -= delta["added"]
            meter.sample()
    if ledger.state(run) in REQUESTS:
        return "stopped", None
    # Do not infer completion from the cursor: other writers and protection rules may change.
    final = summary(coverage.preview(root, spec, normalized=normalized, stop=stopping))
    final.update(failed=stats["failed"], concurrent_hits=stats["reused"])
    if not final["target"]:
        state = "protected"
    elif not final["gaps"]:
        state = "blocked" if final["blocked"] else "completed"
    elif not remaining:
        state = "budget_exhausted"
    elif stats["failed"]:
        state = "blocked"
    elif exhausted:
        state = "quota_exhausted"
    else:
        state = "incomplete"
    return state, final


def transient(exc):
    if isinstance(exc, (Timeout, BrokenProcessPool)):
        return True
    return isinstance(exc, sqlite3.OperationalError) and (
        getattr(exc, "sqlite_errorcode", 0) & 255 in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}
        or "database is locked" in str(exc).lower()
    )


def supervised(ledger, db, run, spec, normalized, on_event, meter):
    """Rebuild from receipts after transient contention, never blindly replay a batch."""
    while True:
        try:
            if ledger.state(run) in REQUESTS:
                return "stopped", None
            return execute(ledger, db, ledger.status(run), spec, normalized, on_event, meter)
        except (
            ResourceLimit,
            InterruptedError,
            Timeout,
            BrokenProcessPool,
            sqlite3.OperationalError,
        ) as exc:
            ledger.recover(db, run)
            ledger.verify_receipts(db, run)
            if ledger.state(run) in REQUESTS:
                return "stopped", None
            if isinstance(exc, ResourceLimit):
                return str(exc), None
            if getattr(exc, "sqlite_errorcode", 0) & 255 == sqlite3.SQLITE_FULL:
                return "disk_low", None
            if not transient(exc):
                raise
            if meter.retries >= 4:
                return "retry_exhausted", None
            meter.retries += 1
            delay = 0.1 * 2 ** (meter.retries - 1)
            meter.sample(force=True, retry=True)
            with ledger.db:
                ledger.event(
                    run, "retry", attempt=meter.retries, reason=type(exc).__name__, delay=delay
                )
            sleep(delay)


def reconcile(ledger, run, job, store):
    if not store.path.exists() and (job["added"] or job["reserved"]):
        raise ValueError("Missing mapping database. Restore both ledgers before resuming")
    if store.path.exists():
        with store.session() as db:
            ledger.recover(db, run)
            ledger.verify_receipts(db, run)


def finish_control(ledger, run):
    job = ledger.status(run)
    reconcile(ledger, run, job, MappingStore(ledger.root))
    ledger.change(run, "stopped", summary=job["summary"])
    return ledger.status(run)


def control(root, run, action):
    """Record the request atomically with respect to claims. Drain an abandoned run here."""
    with FillStore(root).session() as ledger:
        ledger.request(run, action)
        try:
            owner = ledger.owner(run).acquire()
        except Timeout:
            return ledger.status(run)
        with owner:
            if ledger.state(run) in REQUESTS:
                return finish_control(ledger, run)
            return ledger.status(run)


def run_fill(
    ledger, run, *, budget=None, max_bytes=None, on_event=None, automatic=False, starting=False
):
    root = ledger.root
    try:
        owner = ledger.owner(run).acquire()
    except Timeout as exc:
        if automatic:
            return None
        raise ValueError("Fill already running") from exc
    with owner:
        job = ledger.status(run)
        if automatic and job["state"] not in ACTIVE:
            return None
        if job["state"] in REQUESTS:
            return finish_control(ledger, run)
        if starting and job["state"] != "queued":
            return job
        if job["state"] == "cancelled":
            raise ValueError("Cancelled fills are terminal")
        if budget is not None and not job["max_new"] <= budget <= coverage.MAX_TARGETS:
            raise ValueError("Resume requires a non-decreasing cumulative budget <= 1000000")
        if max_bytes is not None and not (job["max_bytes"] or 1) <= max_bytes <= 2**63 - 1:
            raise ValueError("Cannot reduce the cumulative byte budget")
        row, spec = ledger.scope(job["saved_id"])
        store = MappingStore(root)
        reconcile(ledger, run, job, store)
        if automatic and job["recoveries"] >= 3:
            ledger.change(run, "retry_exhausted")
            return ledger.status(run)
        state = ledger.change(
            run, "running", budget=budget, max_bytes=max_bytes, automatic=automatic
        )
        if state != "running":
            return ledger.status(run)
        try:
            if on_event:
                on_event(dict(type="started", run_id=run, scope_id=row["scope_id"]))

            def poll(phase, current, total, unique):
                if (current % 256 == 0 or current == total) and ledger.state(run) in REQUESTS:
                    raise InterruptedError("Control requested")

            normalized = coverage.normalize(spec, poll)
            if row["engine"] != normalized[4]["engine"] or normalized[0] != row["scope_id"]:
                raise ValueError("Scope or engine changed. Save a new preview")
            spec["options"]["study"] = None
            store.prepare()
            with store.session() as db:
                db.execute("PRAGMA busy_timeout=750")
                meter = Resources(ledger, db, ledger.status(run), spec["options"]["max_seconds"])
                meter.sample(force=True)
                state, final = supervised(ledger, db, run, spec, normalized, on_event, meter)
                meter.sample(force=True)
                ledger.change(run, state, summary=final)
                return ledger.status(run)
        except BaseException as exc:
            if ledger.state(run) in REQUESTS and isinstance(exc, InterruptedError):
                return finish_control(ledger, run)
            reconcile(ledger, run, ledger.status(run), store)
            ledger.change(run, "interrupted")
            raise


def recover(root):
    """One sweep. Only unfinished owners can be replaced, never resume a paused run."""
    if not FillStore(root).path.exists():
        return []
    results = []
    with FillStore(root).session() as ledger:
        rows = ledger.db.execute("""SELECT run_id FROM fill_runs
            WHERE state IN ('running','pausing','cancelling') ORDER BY created_ms""").fetchall()
        for (run,) in rows:
            try:
                result = run_fill(ledger, run, automatic=True)
            except (ValueError, LookupError, OSError, sqlite3.Error) as exc:
                result = dict(run_id=run, error=str(exc))
            if result:
                results.append(result)
    return results


def fill(
    root,
    scope,
    *,
    max_new,
    workers=None,
    mode="grid",
    request_key=None,
    on_event=None,
    max_bytes=None,
):
    """Start one explicitly budgeted run. Repeating a request key is a read."""
    with FillStore(root).session() as ledger:
        run, new = enqueue(ledger, scope, max_new, workers, mode, request_key, max_bytes)
        return (
            run_fill(ledger, run, on_event=on_event, starting=True) if new else ledger.status(run)
        )


def enqueue(ledger, scope, max_new, workers, mode, request_key, max_bytes, *, channel="cli"):
    if type(max_new) is not int or not 0 <= max_new <= coverage.MAX_TARGETS:
        raise ValueError("Expected 0..1000000 new evaluations")
    if mode not in MODES:
        raise ValueError(f"Choose a scheduling mode from {MODES}")
    if request_key is not None and not 1 <= len(request_key.strip()) <= 128:
        raise ValueError("Expected a nonempty idempotency key up to 128 characters")
    row, spec = ledger.scope(scope)
    opts = spec["options"]
    workers = workers if workers is not None else opts["workers"]
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("Expected 1..4 fill workers")
    limit = opts["max_bytes"] if max_bytes is None else max_bytes
    if limit is not None and not 1 <= limit <= 2**63 - 1:
        raise ValueError("Expected a positive SQLite byte limit")
    return ledger.create(
        row["saved_id"], max_new, workers, mode, request_key, limit, channel=channel
    )


def resume(root, run, *, max_new=None, max_bytes=None, on_event=None):
    with FillStore(root).session() as ledger:
        ledger.status(run)
        return run_fill(ledger, run, budget=max_new, max_bytes=max_bytes, on_event=on_event)
