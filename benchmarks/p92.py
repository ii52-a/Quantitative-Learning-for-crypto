"""Budget-matched synthetic comparison. Each run uses a fresh mapping store."""

import json
from pathlib import Path
from statistics import median, pstdev
from tempfile import TemporaryDirectory
from time import perf_counter

from quantlab.application.plans import generate
from quantlab.application.search import report, run
from quantlab.data.catalog import ingest
from quantlab.data.sources import sample
from quantlab.domain.market import timestamp
from quantlab.domain.search import SearchPlan
from quantlab.infrastructure.search_store import SearchStore


def measure(method, seed, budget):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        ingest(
            root, "demo", "ETHUSDT", "sample", sample(3000, timestamp("2025-01-01")), synthetic=True
        )
        template = generate(
            "reference", "demo", None, "1m", [], ["ema"], [5, 9, 12, 20, 26], method, budget, seed
        )
        plan = SearchPlan.model_validate(
            {**template.model_dump(), "split": dict(train=1000, validation=500, folds=1, test=0)}
        )
        start = perf_counter()
        run(root, plan)
        elapsed = perf_counter() - start
        result = report(root, "reference")
        best = result["ranking"][0]
        stats = SearchStore(root, "reference").trajectory()
        return dict(
            method=result["sampler"]["method"],
            seconds=round(elapsed, 3),
            seed=seed,
            coverage=result["completed"] / result["unique"],
            best=best["score"],
            candidate=best["candidate"],
            proposals=stats["proposals"],
            created=stats["created"],
        )


def main():
    baseline = measure("grid", 42, 25)
    print(json.dumps(baseline), flush=True)
    for method in ("grid", "random", "tpe", "anneal", "auto"):
        runs = [measure(method, seed, 10) for seed in (7, 42, 101)]
        print(
            json.dumps(
                dict(
                    method=method,
                    median_seconds=median(r["seconds"] for r in runs),
                    hits=sum(r["best"] == baseline["best"] for r in runs),
                    std=pstdev(r["best"] for r in runs),
                    runs=runs,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
