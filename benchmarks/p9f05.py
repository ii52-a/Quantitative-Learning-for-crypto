"""Replay budget-matched samplers against a fixed exhaustive synthetic evaluation."""

import json
import tracemalloc
from itertools import islice
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from quantlab.application.sampling import proposals
from quantlab.application.search import Evaluator, pin
from quantlab.application.workbench import compile_plan
from quantlab.data.preview import create_preview
from quantlab.domain.search import SearchPlan
from quantlab.domain.workbench import Desk

METHODS = ("grid", "random", "tpe", "anneal", "evolution", "hybrid", "auto")


def compare(root, interval, bars):
    request = Desk(
        study_id="reference",
        market=dict(dataset="web-demo", interval=interval),
        preset="ema",
        axes=dict(entry=[5, 9, 12, 20, 26], exit=[5, 9, 12, 20, 26]),
        train=bars,
        validation=bars,
        folds=2,
        test=60,
        budget=10,
    )
    plan = SearchPlan.model_validate(compile_plan(root, request)["plan"])
    candidates, higher = plan.candidates()
    evaluator = Evaluator(root, plan, pin(root, plan, higher))
    table = {k: evaluator.evaluate(plan.expand(v)[1]) for k, v in candidates.items()}
    best = max((r["score"] for r in table.values() if r["eligible"]), default=None)
    trials = []
    for method in METHODS:
        for seed in (7, 42, 101):
            variant = plan.model_copy(update=dict(method=method, seed=seed))
            records = []
            selected = []
            tracemalloc.start()
            start = perf_counter()
            for k in islice(proposals(variant, candidates, records), variant.budget):
                row = table[k]
                records.append(dict(candidate=k, train_score=row["train_score"]))
                if row["eligible"]:
                    selected.append(row["score"])
            seconds = perf_counter() - start
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            winner = max(selected, default=None)
            trials.append(
                dict(
                    method=method,
                    seed=seed,
                    attempts=len(records),
                    accepted=len(selected),
                    best=winner,
                    gap=best - winner if selected else None,
                    median=median(selected) if selected else None,
                    sampler_ms=round(1000 * seconds, 3),
                    peak_python_bytes=peak,
                )
            )
    return dict(
        interval=interval,
        bars=bars,
        grid_size=len(table),
        optimum=best,
        valid=sum(r["eligible"] for r in table.values()),
        runs=trials,
    )


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        root = Path(folder)
        create_preview(root)
        print(
            json.dumps(
                dict(
                    synthetic=True,
                    source="web-demo",
                    scenarios=[compare(root, tf, n) for tf in ("1m", "15m") for n in (500, 1000)],
                ),
                indent=2,
            )
        )
