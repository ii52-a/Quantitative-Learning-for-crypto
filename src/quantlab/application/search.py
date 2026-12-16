"""Search a pinned snapshot; expose the final chronological holdout only once."""

from concurrent.futures import ProcessPoolExecutor
from itertools import batched, islice
from multiprocessing import get_context
from statistics import mean
from uuid import uuid4

from quantlab.data.catalog import Snapshot
from quantlab.data.service import resolve, window
from quantlab.domain.search import Costs, SearchPlan, digest
from quantlab.infrastructure.search_store import SearchStore

from .backtest import WARMUP, aligned_history, execute
from .rules import Signals
from .sampling import proposals


class Execution(Costs):
    symbol: str
    interval: str


def pin(root, plan, higher):
    count = plan.split.development + plan.split.test
    snapshot = resolve(root, plan.market, count, higher=higher, warmup=WARMUP)
    frame = window(snapshot, plan.market.interval, count, WARMUP, plan.market.start)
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
        test_start=frame["open_time"][-plan.split.test],
        end_exclusive=frame["available_at"][-1],
        higher=higher,
    )


class Evaluator:
    def __init__(self, root, plan, market, *, final=False):
        self.plan = plan
        self.spec = Execution(
            **plan.costs.model_dump(), symbol=market["symbol"], interval=market["interval"]
        )
        snapshot = Snapshot(root, market["dataset"], market["version"])
        bars = plan.split.development + (plan.split.test if final else 0)
        history = window(snapshot, self.spec.interval, bars, WARMUP, market["start"])
        self.frame = history.tail(bars)
        self.signals = Signals(snapshot, history, self.spec.interval, market["higher"])

    def segment(self, events, left, right):
        return execute(self.spec, self.frame[left:right], events[left:right]).model_dump()

    def evaluate(self, strategy):
        events = self.signals.events(strategy)
        folds = [
            dict(train=self.segment(events, a, b), validation=self.segment(events, b, c))
            for a, b, c in self.plan.split.windows()
        ]

        def score(summary):
            return summary["return_pct"] - self.plan.drawdown_weight * summary["max_drawdown_pct"]

        # Later rolling training windows overlap prior validation bars.
        # Adaptive proposals must only observe the initial training prefix.
        eligible = all(f["validation"]["trades"] >= self.plan.min_trades for f in folds)
        return dict(
            folds=folds,
            train_score=score(folds[0]["train"]),
            score=mean(score(f["validation"]) for f in folds),
            eligible=eligible,
        )

    def test(self, strategy):
        events = self.signals.events(strategy)
        return self.segment(events, self.plan.split.development, len(self.frame))


def load(store, **filters):
    state = store.read(**filters)
    if not state:
        raise LookupError("Unknown search study")
    return state


def report(root, study, limit=10, offset=0):
    meta, ranked, final = load(SearchStore(root, study), ranked=True, limit=limit, offset=offset)
    return {**meta, "final": final, "ranking": ranked}


def finalize(root, study):
    store = SearchStore(root, study)
    with store.writer():
        meta, ranked, final = load(store, ranked=True, limit=1)
        if final:
            return final
        if not ranked:
            raise ValueError("No eligible candidates")
        winner = ranked[0]
        plan = SearchPlan.model_validate(meta["plan"])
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
        store.finish(final)
        return final


def init_worker(root, plan, market):
    global _worker
    _worker = Evaluator(root, plan, market)


def evaluate_worker(strategy):
    return _worker.evaluate(strategy)


def evaluations(root, plan, market, candidates, keys, workers):
    if workers == 1:
        evaluator = Evaluator(root, plan, market)
        for key in keys:
            params, strategy = plan.expand(candidates[key])
            yield key, params, evaluator.evaluate(strategy)
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=init_worker,
            initargs=(root, plan, market),
        ) as pool:
            for batch in batched(keys, workers * 2):
                expanded = [plan.expand(candidates[key]) for key in batch]
                results = pool.map(evaluate_worker, [s for _, s in expanded])
                for key, (params, _), result in zip(batch, expanded, results, strict=True):
                    yield key, params, result


def run(root, plan, workers=1, on_result=None):
    if not 1 <= workers <= 32 or (plan.method == "tpe" and workers != 1):
        raise ValueError("Choose 1..32 workers, or 1 for adaptive TPE")
    candidates, higher = plan.candidates()
    store = SearchStore(root, plan.study_id)
    identity = digest(plan.model_dump(exclude={"budget"}))
    with store.writer():
        state = store.read(history=True)
        if state:
            meta, records, final = state
            if meta["plan_id"] != identity:
                raise ValueError("Study plan changed; use a new study_id")
            if final:
                raise ValueError("Finalized study is read-only")
            if plan.budget > meta["plan"]["budget"]:
                meta["plan"]["budget"] = plan.budget
                store.save(meta)
        else:
            market = pin(root, plan, higher)
            meta = dict(
                plan_id=identity,
                plan=plan.model_dump(mode="json"),
                market=market,
                unique=len(candidates),
            )
            store.save(meta)
            records = []
        count = min(len(candidates), plan.budget) - len(records)
        if count <= 0:
            return
        keys = islice(proposals(plan, candidates, records), count)
        for key, params, metrics in evaluations(
            root, plan, meta["market"], candidates, keys, workers
        ):
            record = dict(
                study_id=plan.study_id,
                trial_id=uuid4().hex,
                candidate=key,
                params=params,
                indices=candidates[key],
                **metrics,
            )
            store.checkpoint(record)
            records.append(dict(candidate=key, train_score=record["train_score"]))
            if on_result:
                on_result({**record, "market": meta["market"], "plan_id": identity})
