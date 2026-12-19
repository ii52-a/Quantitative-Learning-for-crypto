"""Search a pinned snapshot; expose the final chronological holdout only once."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import batched, islice
from multiprocessing import get_context
from uuid import uuid4

from quantlab.data.catalog import Snapshot
from quantlab.data.service import resolve, shift, window
from quantlab.domain.mapping import describe
from quantlab.domain.search import Costs, SearchPlan, digest
from quantlab.infrastructure.activity import Run
from quantlab.infrastructure.exposure import check_fill_overlap, overlaps, registry_lock
from quantlab.infrastructure.mapping import MappingStore
from quantlab.infrastructure.search_store import SearchStore

from .backtest import WARMUP, aligned_history
from .directional import execute
from .rules import Signals
from .sampling import proposals, selection, transition
from .scoring import formula, score_folds, weights


class Execution(Costs):
    symbol: str
    interval: str


def pin(root, plan, higher):
    count = plan.split.development + plan.split.test
    snapshot = resolve(root, plan.market, count, higher=higher, warmup=WARMUP)
    frame = window(snapshot, plan.market.interval, count, WARMUP, plan.market.start)
    from .directional import Minutes

    Minutes(snapshot, frame.tail(count))
    if plan.costs.risk.funding:
        plan.costs.risk.funding.check(
            frame["open_time"][WARMUP], frame["available_at"][-1], snapshot.meta["symbol"]
        )
    # A broken higher interval must not permanently pin an unusable version.
    for tf in higher:
        aligned_history(
            snapshot, tf, frame["open_time"][WARMUP], frame["available_at"].to_numpy()[WARMUP - 1 :]
        )
    return dict(
        dataset=snapshot.meta["dataset"],
        version=snapshot.version,
        source=snapshot.meta["source"],
        synthetic=snapshot.meta["synthetic"],
        symbol=snapshot.meta["symbol"],
        interval=plan.market.interval,
        start=frame["open_time"][WARMUP],
        test_start=frame["open_time"][-plan.split.test]
        if plan.split.test
        else frame["available_at"][-1],
        end_exclusive=frame["available_at"][-1],
        higher=higher,
    )


class Evaluator:
    def __init__(self, root, plan, market, *, final=False):
        self.plan = plan
        self.market = market
        self.mapping = MappingStore(root)
        self.spec = Execution(
            **plan.costs.model_dump(), symbol=market["symbol"], interval=market["interval"]
        )
        snapshot = Snapshot(root, market["dataset"], market["version"])
        bars = plan.split.development + (plan.split.test if final else 0)
        history = window(snapshot, self.spec.interval, bars, WARMUP, market["start"])
        self.frame = history.tail(bars)
        from .directional import Minutes

        self.tape = Minutes(snapshot, self.frame)
        self.signals = Signals(snapshot, history, self.spec.interval, market["higher"])

    def segment(self, events, left, right, protection=None):
        return execute(
            self.spec,
            self.frame[left:right],
            events[left:right],
            with_metrics=True,
            tape=self.tape,
            protection=protection,
        ).model_dump()

    def evaluate(self, strategy):
        events = self.signals.events(strategy)
        return self.metrics(events, strategy.protection)

    def metrics(self, events, protection=None):
        return self.score_folds(self.fold_results(events, protection))

    def fold_results(self, events, protection=None):
        return [
            dict(
                train=self.segment(events, a, b, protection),
                validation=self.segment(events, b, c, protection),
            )
            for a, b, c in self.plan.split.windows()
        ]

    def score_folds(self, folds):
        return score_folds(self.plan, folds)

    def test(self, strategy):
        events = self.signals.events(strategy)
        return self.segment(
            events, self.plan.split.development, len(self.frame), strategy.protection
        )


def load(store, **filters):
    state = store.read(**filters)
    if not state:
        raise LookupError("Unknown search study")
    return state


def report(root, study, limit=10, offset=0):
    meta, ranked, final = load(SearchStore(root, study), ranked=True, limit=limit, offset=offset)
    return {
        **meta,
        "final": final,
        "ranking": ranked,
        "remaining": meta["unique"] - meta["completed"],
        "exhausted": meta["unique"] == meta["completed"],
    }


def rerank(root, study, scoring, limit=10):
    """Reorder the frozen sample only. Never alter selection, resume state or holdout."""
    from heapq import nsmallest

    store = SearchStore(root, study)
    meta, _, _ = load(store, limit=0)
    plan = SearchPlan.model_validate(meta["plan"]).model_copy(update={"scoring": scoring})
    counts = dict(completed=0, eligible=0)
    closest = []

    def eligible():
        for row in store.scan():
            counts["completed"] += 1
            folds = row["folds"]
            if "analytics" not in folds[0]["validation"]:
                if not row.get("validation_scores") and (
                    set(scoring.limits) | set(weights(plan))
                ) & {"sharpe", "payoff", "profit_factor"}:
                    raise ValueError("旧记录缺少权益或交易统计，请另建研究复算")
                for f, g in zip(folds, row.get("validation_scores", []), strict=False):
                    f["validation"]["analytics"] = {**g["metrics"], "missing": g["missing"]}
            updated = score_folds(plan, folds)
            result = dict(
                trial_id=row["trial_id"],
                candidate=row["candidate"],
                params=row["params"],
                score=updated["score"],
                validation_scores=updated["validation_scores"],
                distance=updated["distance"],
                exclusions=updated["exclusions"],
            )
            if updated["eligible"]:
                counts["eligible"] += 1
                yield result
            elif not counts["eligible"]:
                closest.append(result)
                closest.sort(key=lambda r: (r["distance"], r["candidate"]))
                del closest[3:]

    ranking = nsmallest(limit, eligible(), key=lambda r: (-r["score"], r["candidate"]))
    return dict(
        **counts,
        study_id=study,
        ranking=ranking,
        closest=[] if ranking else closest,
        scoring=scoring.model_dump(),
        formula=formula(plan),
        read_only=True,
    )


def finalize(root, study):
    store = SearchStore(root, study)
    with store.writer():
        meta, ranked, final = load(store, ranked=True, limit=1)
        if final:
            return final
        plan = SearchPlan.model_validate(meta["plan"])
        if not plan.split.test:
            raise ValueError("本次学习未预留测试段，无法封存")
        if not ranked:
            raise ValueError("No eligible candidates")
        winner = ranked[0]
        _, strategy = plan.expand(winner["indices"])
        evaluator = Evaluator(root, plan, meta["market"], final=True)
        final = dict(
            study_id=study,
            market=meta["market"],
            trial_id=winner["trial_id"],
            strategy=strategy.model_dump(exclude_none=True),
            params=winner["params"],
            validation_score=winner["score"],
            test=evaluator.test(strategy),
        )
        with registry_lock(root):
            holdout = {**meta["market"], "start": meta["market"]["test_start"]}
            final["holdout_overlaps"] = list(overlaps(root, holdout, study=study))
            store.finish(final)
        return final


def init_worker(root, plan, market):
    global _worker
    _worker = Evaluator(root, plan, market)


def evaluate_worker(batch):
    with _worker.mapping.session() as db:
        return [evaluate_one(_worker, key, indices, db) for key, indices in batch]


def development_report(evaluator, strategy):
    """Shared signal encoding and development folds for normal searches and gap fills."""
    import numpy as np

    events = evaluator.signals.events(strategy)
    folds = evaluator.fold_results(events, strategy.protection)
    masks = events[:, :4]
    bits = np.packbits(masks.astype(bool, copy=False)).tobytes()
    return folds, bits


def evaluate_one(evaluator, key, indices, db):
    params, strategy = evaluator.plan.expand(indices)
    mapping = describe(evaluator.plan, evaluator.market, strategy, WARMUP)

    def compute():
        nonlocal bits
        folds, bits = development_report(evaluator, strategy)
        return folds

    bits = None
    folds, report_id, reused = evaluator.mapping.resolve(
        db, mapping, compute, signature=lambda: bits
    )
    # Legacy mappings predate close-to-close moments. Verify the old summaries
    # before deriving additional metrics without overwriting the original report.
    replayed = "analytics" not in folds[0]["train"]
    enriched = folds
    if replayed:
        enriched = evaluator.fold_results(evaluator.signals.events(strategy), strategy.protection)
        prior = [
            {name: {k: v for k, v in m.items() if k != "analytics"} for name, m in fold.items()}
            for fold in enriched
        ]
        if prior != folds:
            raise ValueError("历史评估复算不一致")
    metrics = evaluator.score_folds(enriched)
    metrics["folds"] = folds
    return (
        key,
        params,
        dict(
            **metrics,
            metrics_replayed=replayed,
            strategy_id=mapping.strategy_id,
            family_id=mapping.family_id,
            evaluation_id=mapping.evaluation_id,
            report_id=report_id,
            reused=reused,
        ),
    )


def scheduled(pool, work, batches, workers):
    """Keep two batches per process in flight, committing in proposal order."""
    pending = deque()
    for batch in batches:
        pending.append(pool.submit(work, batch))
        if len(pending) >= 2 * workers:
            yield from pending.popleft().result()
    for future in pending:
        yield from future.result()


def evaluations(root, plan, market, candidates, keys, workers):
    MappingStore(root).prepare()
    if workers == 1:
        evaluator = Evaluator(root, plan, market)
        with evaluator.mapping.session() as db:
            for key in keys:
                yield evaluate_one(evaluator, key, candidates[key], db)
        return
    # Transfer only indices. Persistent worker evaluators share masks across batches.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=init_worker,
        initargs=(root, plan, market),
    ) as pool:
        batches = batched(((k, candidates[k]) for k in keys), 4)
        yield from scheduled(pool, evaluate_worker, batches, workers)


def identity(plan):
    canonical = SearchPlan.model_validate(plan.model_dump())
    return digest(canonical.model_dump(exclude={"budget"}))


def same_plan(meta, key):
    return meta["plan_id"] == key


def preflight(root, plan):
    """Check the immutable plan, lock and cumulative budget before queuing."""
    if plan.parent_version:
        from .versions import check_parent

        check_parent(root, plan)
    store = SearchStore(root, plan.study_id)
    with store.writer():
        state = store.read(ranked=True, limit=0)
        if state:
            meta, _, final = state
            if final:
                raise ValueError("Finalized study is read-only")
            if not same_plan(meta, identity(plan)):
                raise ValueError("Study plan changed; use a new study_id")
            if meta["completed"] >= min(plan.budget, meta["unique"]):
                return report(root, plan.study_id)
        else:
            store.candidates(plan, identity(plan))


def run(
    root,
    plan,
    workers=1,
    on_result=None,
    *,
    check=None,
    on_start=None,
    channel="cli",
    actor="unknown",
    job_id=None,
):
    if not 1 <= workers <= 32 or (
        plan.method in ("tpe", "anneal", "evolution", "hybrid", "auto") and workers != 1
    ):
        raise ValueError("Choose 1..32 workers, or 1 for adaptive or automatic search")
    if plan.parent_version:
        from .versions import check_parent

        check_parent(root, plan)
    store = SearchStore(root, plan.study_id)
    key_id = identity(plan)
    run = Run(
        root,
        store.path,
        plan,
        "search",
        channel,
        actor,
        job_id,
        plan_id=key_id,
        method=plan.method,
        seed=plan.seed,
        score_version=plan.scoring.version if plan.scoring else "net-return-minus-drawdown/v1",
        scoring=plan.scoring.model_dump() if plan.scoring else None,
        budget=plan.budget,
        workers=workers,
        costs=plan.costs.model_dump(),
        split=plan.split.model_dump(),
        min_trades=plan.min_trades,
        drawdown_weight=plan.drawdown_weight,
    )
    with store.writer(), run.track():
        state = store.read(history=True)
        if state:
            meta, records, final = state
            if not same_plan(meta, key_id):
                raise ValueError("Study plan changed; use a new study_id")
            if final:
                raise ValueError("Finalized study is read-only")
            candidates, _ = store.candidates(plan, key_id)
            if plan.budget > meta["plan"]["budget"]:
                meta["plan"]["budget"] = plan.budget
                meta["expansion"] = candidates.expansion
                store.save(meta)
        else:
            candidates, higher = store.candidates(plan, key_id)
            market = pin(root, plan, higher)
            meta = dict(
                plan_id=key_id,
                validation_windows=[
                    dict(
                        start=shift(market["start"], market["interval"], b),
                        end=shift(market["start"], market["interval"], c),
                    )
                    for _, b, c in plan.split.windows()
                ],
                expansion=candidates.expansion,
                sampler=selection(plan, candidates.expansion.get("available", len(candidates))),
                formula=formula(plan),
                plan=plan.model_dump(mode="json"),
                market=market,
                unique=candidates.expansion.get("available", len(candidates)),
                created_via=channel,
            )
            with registry_lock(root):
                check_fill_overlap(root, market)
                store.save(meta)
            records = []
        sampler = meta.get("sampler") or selection(plan, len(candidates))
        effective = plan.model_copy(update={"method": sampler["method"]})
        run.pin(
            sampler=sampler,
            expansion=candidates.expansion,
            market=meta["market"],
            previous=len(records),
            unique=candidates.expansion.get("available", len(candidates)),
            target=min(len(candidates), plan.budget),
        )
        if check:
            check()
        if on_start:
            on_start(len(records), min(len(candidates), plan.budget))
        count = min(len(candidates), plan.budget) - len(records)
        if count <= 0:
            run.skip("budget_satisfied")
            return

        sources = {}
        states = {}

        def keys():
            for key in islice(
                proposals(effective, candidates, records, sources=sources, states=states), count
            ):
                store.propose(run.id, key, candidates[key])
                yield key

        with store.session():
            for key, params, metrics in evaluations(
                root, plan, meta["market"], candidates, keys(), workers
            ):
                if check:
                    check()
                record = dict(
                    study_id=plan.study_id,
                    trial_id=uuid4().hex,
                    candidate=key,
                    proposal=sources.pop(key, effective.method),
                    params=params,
                    indices=candidates[key],
                    **metrics,
                )
                if key in states:
                    record["annealing"] = transition(states.pop(key), key, record["train_score"])
                store.checkpoint(record, run_id=run.id)
                records.append(dict(candidate=key, train_score=record["train_score"]))
                if on_result:
                    on_result({**record, "market": meta["market"], "plan_id": meta["plan_id"]})
