"""Measure live coverage index creation, external updates and repeated HTTP queries."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from fastapi.testclient import TestClient

from benchmarks.mapping_scale import timings
from quantlab.application import coverage, fill
from quantlab.application.plans import generate
from quantlab.data.catalog import ingest
from quantlab.data.sources import sample
from quantlab.domain.scope import Scope
from quantlab.infrastructure.fills import FillStore
from web_quant.backend.app import app


def measure(root, width, windows, repeat, direction=None):
    start = 1735689600000
    ingest(root, "eth", "ETHUSDT", "sample", sample(9600, start), periods=["5m"], synthetic=True)
    plan = generate("live", "eth", None, "1m", ["5m"], ["ema"], range(5, 5 + width), "grid", 3, 42)
    if direction:
        plan = plan.model_copy(update={"strategy": {**plan.strategy, "direction": direction}})
    begin = start + 3000 * 60000
    spec = coverage.prepare(
        root, Scope.model_validate({"plan": plan, "from": begin, "to": begin + windows * 60000})
    )
    result = coverage.preview(root, spec)
    with FillStore(root).session() as ledger:
        saved = ledger.save(spec, result)
        run, _ = fill.enqueue(ledger, saved, 1, 1, "grid", None, None)
    with (
        patch.dict(
            os.environ, QUANTLAB_WORKSPACE=str(root), QUANTLAB_WEB_RUNTIME=str(root / "runtime")
        ),
        TestClient(app) as web,
    ):
        url = f"/api/mapping/fills/{run}/coverage?limit=15"

        def read():
            return web.get(url).raise_for_status()

        tick = perf_counter()
        first = read().json()
        cold = perf_counter() - tick
        if first["mapped"] or first["target"] + first["protected"] != width**2 * windows:
            raise RuntimeError("Invalid initial coverage")
        # Use a second scope to write into the first window, leaving its siblings protected.
        single = coverage.prepare(root, Scope.model_validate({"plan": plan, "from": begin}))
        with FillStore(root).session() as ledger:
            other = ledger.save(single, coverage.preview(root, single))
        fill.fill(root, other, max_new=3, workers=1)
        tick = perf_counter()
        latest = read().json()
        update = perf_counter() - tick
        if latest["mapped"] != 3 or sum(c["mapped"] for c in latest["cells"]) != 3:
            raise RuntimeError("Missing external mappings")
        return dict(
            engine=result["engine"],
            direction=direction or "legacy",
            targets=result["unique"],
            protected=latest["protected"],
            cold_seconds=cold,
            update_seconds=update,
            repeated=timings(read, repeat),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=10)
    parser.add_argument("--windows", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--direction", choices=("long", "short", "both", "reverse"))
    args = parser.parse_args()
    if not 2 <= args.width <= 100 or not 1 <= args.windows <= 100 or args.repeat < 1:
        parser.error("Expected width 2..100, windows 1..100 and positive repeat")
    with TemporaryDirectory() as tmp:
        print(
            json.dumps(
                measure(Path(tmp), args.width, args.windows, args.repeat, args.direction), indent=2
            )
        )
