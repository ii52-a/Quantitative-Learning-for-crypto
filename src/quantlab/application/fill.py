"""Finite development-only fills. Child processes have no authority to commit results."""

from collections import Counter
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import ExitStack
from heapq import heapify, heappop, heappush
from itertools import groupby, islice
from multiprocessing import get_context
from time import monotonic

from filelock import Timeout

from quantlab.data.bars import now_ms
from quantlab.domain.mapping import ENGINE, describe
from quantlab.domain.search import SearchPlan, digest
from quantlab.infrastructure.exposure import protected_ranges, registry_lock
from quantlab.infrastructure.fills import FillStore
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


def dispatch(ledger, db, run, plan, options, batch, submit, exhausted, on_event):
    """Lock buckets in a stable order, reserve, compute outside transactions, then settle."""
    root = ledger.root
    store = MappingStore(root)
    counts = Counter()
    events = []
    with ExitStack() as locks:
        keys = {item["eid"][:2] for item in batch}
        held = {k: locks.enter_context(store.key_lock(k)) for k in sorted(keys)}
        for item in batch:
            ledger.reconcile(db, item["eid"])
        queued = []
        with registry_lock(root):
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
                )
                outcome = "reused" if hit else "added"
                ledger.settle(token, outcome)
            counts[outcome] += 1
            events.append(dict(type=outcome, run_id=run, evaluation_id=key))
    if on_event:
        for event in events:
            on_event(event)
    return counts


def execute(ledger, db, job, spec, normalized, on_event):
    root, run = ledger.root, job["run_id"]
    plan = SearchPlan.model_validate(spec["plan"])
    opts = spec["options"]
    inventory = Inventory(normalized)
    deadline = monotonic() + opts["max_seconds"] if opts["max_seconds"] else None
    coverage.preview(root, spec, normalized=normalized, write=inventory.observe)
    exhausted = set()
    remaining = job["max_new"] - job["added"]
    stats = Counter()
    stop = None
    with ExitStack() as stack:
        submit = submitter(stack, root, plan, job["workers"])
        items = inventory.candidates(job["mode"], exhausted)
        while remaining:
            if deadline is not None and monotonic() >= deadline:
                stop = "time_exhausted"
                break
            batch = list(islice(items, min(remaining, job["workers"])))
            if not batch:
                break
            delta = dispatch(ledger, db, run, plan, opts, batch, submit, exhausted, on_event)
            stats.update(delta)
            remaining -= delta["added"]
    # Do not infer completion from the cursor: other writers and protection rules may change.
    final = summary(coverage.preview(root, spec, normalized=normalized))
    final.update(failed=stats["failed"], concurrent_hits=stats["reused"])
    if not final["target"]:
        state = "protected"
    elif not final["gaps"]:
        state = "blocked" if final["blocked"] else "completed"
    elif not remaining:
        state = "budget_exhausted"
    elif stop:
        state = stop
    elif stats["failed"]:
        state = "blocked"
    elif exhausted:
        state = "quota_exhausted"
    else:
        state = "incomplete"
    ledger.change(run, state, summary=final)
    return ledger.status(run)


def run_fill(ledger, run, *, budget=None, on_event=None):
    root = ledger.root
    # OS releases the run and bucket leases together on coordinator death. No worker writes.
    try:
        owner = ledger.owner(run).acquire()
    except Timeout as exc:
        raise ValueError("Fill already running") from exc
    with owner:
        job = ledger.status(run)
        if budget is not None and not job["max_new"] <= budget <= coverage.MAX_TARGETS:
            raise ValueError("Resume requires a non-decreasing cumulative budget <= 1000000")
        row, spec = ledger.scope(job["saved_id"])
        normalized = coverage.normalize(spec)
        if row["engine"] != ENGINE or normalized[0] != row["scope_id"]:
            raise ValueError("Scope or engine changed. Save a new preview")
        # Frozen plans remain executable even if the original local checkpoint was archived.
        spec["options"]["study"] = None
        store = MappingStore(root)
        if not store.path.exists() and (job["added"] or job["reserved"]):
            raise ValueError("Missing mapping database. Restore both ledgers before resuming")
        store.prepare()
        with store.session() as db:
            ledger.recover(db, run)
            ledger.verify_receipts(db, run)
            ledger.change(run, "running", budget=budget)
            try:
                if on_event:
                    on_event(dict(type="started", run_id=run, scope_id=row["scope_id"]))
                return execute(ledger, db, ledger.status(run), spec, normalized, on_event)
            except BaseException:
                ledger.recover(db, run)
                ledger.change(run, "interrupted")
                raise


def fill(root, scope, *, max_new, workers=None, mode="grid", request_key=None, on_event=None):
    """Start one explicitly budgeted run. Repeating a request key is a read."""
    if type(max_new) is not int or not 0 <= max_new <= coverage.MAX_TARGETS:
        raise ValueError("Expected 0..1000000 new evaluations")
    if mode not in MODES:
        raise ValueError(f"Choose a scheduling mode from {MODES}")
    if request_key is not None and not 1 <= len(request_key.strip()) <= 128:
        raise ValueError("Expected a nonempty idempotency key up to 128 characters")
    with FillStore(root).session() as ledger:
        row, spec = ledger.scope(scope)
        opts = spec["options"]
        workers = workers if workers is not None else opts["workers"]
        if type(workers) is not int or not 1 <= workers <= 4:
            raise ValueError("Expected 1..4 fill workers")
        if opts["max_bytes"] is not None:
            raise ValueError(
                "Preview estimates signal bytes only. Save a scope without max_bytes for execution"
            )
        run, new = ledger.create(row["saved_id"], max_new, workers, mode, request_key)
        return run_fill(ledger, run, on_event=on_event) if new else ledger.status(run)


def resume(root, run, *, max_new=None, on_event=None):
    with FillStore(root).session() as ledger:
        ledger.status(run)
        return run_fill(ledger, run, budget=max_new, on_event=on_event)
