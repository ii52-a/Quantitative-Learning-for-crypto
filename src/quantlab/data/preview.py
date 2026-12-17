"""Deterministic offline series shared by the chart preview and opt-in sample dataset."""

from functools import lru_cache

import numpy as np
import polars as pl
from filelock import FileLock

from .bars import MINUTE, aggregate, normalize, now_ms
from .catalog import Snapshot, Writer, dataset_path

PERIODS = ("1m", "5m", "15m", "30m", "1h", "4h")
NAME = "web-demo"


@lru_cache(maxsize=len(PERIODS))
def preview(period: str) -> pl.DataFrame:
    if period not in PERIODS:
        raise ValueError("Unsupported preview interval")
    if period != "1m":
        return aggregate(preview("1m"), period)
    rng = np.random.default_rng(52)
    count = 35 * 1440
    changes = rng.normal(0, 0.00085, count)
    close = 2800 * np.exp(changes.cumsum())
    opens = np.r_[2800, close[:-1]]
    frame = pl.DataFrame(
        {
            "open_time": 1735689600000 + np.arange(count) * MINUTE,
            "open": opens,
            "high": np.maximum(opens, close) + rng.exponential(0.9, count),
            "low": np.minimum(opens, close) - rng.exponential(0.9, count),
            "close": close,
            "volume": rng.lognormal(4, 1.3, count) * (1 + abs(changes) * 500),
        }
    )
    return normalize(frame, period, now_ms())


def create_preview(root):
    """Never append to or replace an existing dataset, including a concurrent import."""
    path = dataset_path(root, NAME)
    path.mkdir(parents=True, exist_ok=True)
    with FileLock(path / ".write.lock", timeout=30):
        if (path / "HEAD").exists():
            snapshot = Snapshot(root, NAME)
            if snapshot.meta.get("generator") != "web-demo-v1":
                raise ValueError("web-demo 已存在，请使用已有数据集")
            return snapshot.describe()
        metadata = {
            "base": "1m",
            "symbol": "ETHUSDT",
            "source": "sample",
            "synthetic": True,
            "exchange": "local",
            "market": "unspecified",
            "generator": "web-demo-v1",
        }
        return Writer(root, NAME, metadata).publish(PERIODS, preview("1m"))
