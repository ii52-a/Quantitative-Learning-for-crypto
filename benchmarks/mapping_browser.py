"""Reproduce mapping API latencies with an isolated synthetic F02.4 registry."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from fastapi.testclient import TestClient

from benchmarks.mapping_scale import populate, timings
from quantlab.application.atlas import _page
from web_quant.backend.app import app


def measure(root, repeat):
    with patch.dict(os.environ, QUANTLAB_WORKSPACE=str(root)):
        client = TestClient(app)
        start = perf_counter()
        stats = client.get("/api/mapping/stats").raise_for_status().json()
        results = {
            "initial_stats_seconds": round(perf_counter() - start, 3),
            "rows": stats["evaluations"],
            "db_bytes": stats["db_bytes"],
            "parquet_bytes": sum(
                p.stat().st_size for p in (root / "mapping-analysis").glob("*.parquet")
            ),
        }
        for view in ("evaluations", "windows", "heatmap", "stats", "families"):
            url = "/api/mapping/" + view

            def request(url=url):
                return client.get(url).raise_for_status()

            def uncached(request=request):
                _page.cache_clear()
                return request()

            results[view] = dict(query=timings(uncached, repeat), cached=timings(request, repeat))
        client.close()
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=100)
    parser.add_argument("--repeat", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.width <= 10000 or args.repeat < 1:
        parser.error("Expected 1..10000 strategies and positive repeat")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        populate(root, args.width)
        print(json.dumps(measure(root, args.repeat), indent=2))
