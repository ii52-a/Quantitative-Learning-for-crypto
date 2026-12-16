"""Adapters for single-process probes of the legacy execution rules."""
from contextlib import closing, contextmanager
from hashlib import sha256
import json
from pathlib import Path
import platform
import sqlite3
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import pandas as pd

from Config import ApiConfig, BackConfig
from Data.kline_process import KlineProcess
from Strategy.CTA import cta_macd_strategy as engine
from Strategy.data_service import Dataservice
from .market import DATASET, SYMBOL, WARMUP, seed_market, synthetic_bars

DEFAULT = (12, 26, 9)
BARS = 2000


@contextmanager
def market(bars):
    with TemporaryDirectory(prefix="legacy-benchmark-") as tmp:
        seed_market(Path(tmp), bars)
        with patch.object(ApiConfig, "LOCAL_DATA_SQLITE_DIR", tmp):
            yield


def simulate(bars, params=DEFAULT):
    # Keep the default constructor on the reference path.
    core = None if params == DEFAULT else engine.BaseMacd(*params)
    strategy = engine.StrategyMacd(SYMBOL, "30min", number=bars, core=core, legacy=True)
    if (strategy.core.fast, strategy.core.slow, strategy.core.signal) != params:
        raise RuntimeError("Unexpected legacy MACD parameters")
    summary = strategy.main()
    if summary["bars"] != bars or summary["stopped"]:
        raise RuntimeError("Legacy simulation did not complete the requested range")
    return summary, strategy.positionControl.trades


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


def normalize(trade):
    return {key: value.tz_convert("UTC").isoformat() if isinstance(value, pd.Timestamp)
            else value for key, value in trade.items()}


def scenario(bars, params):
    return {
        "schema": "phase0.legacy.v1", "dataset": DATASET, "synthetic": True,
        "symbol": SYMBOL, "interval": "30min", "bars": bars, "warmup": WARMUP,
        "strategy": "legacy.macd_long", "params": dict(zip(("fast", "slow", "signal"), params)),
        "initial_usdt": 1000, "leverage": BackConfig.SET_LEVERAGE,
        "fee_rate": BackConfig.OPEN_FEE_RADIO,
        "execution": "legacy_same_close_entry_notional_fees",
    }


def snapshot():
    with market(BARS):
        summary, trades = simulate(BARS)
        raw = Dataservice.get_data(SYMBOL, "30min", BARS)
    ledger = [normalize(t) for t in trades]
    if not ledger or len(ledger) != summary["trades"]:
        raise RuntimeError("Expected a nonempty, reconciled ledger")
    return {
        "scenario": scenario(BARS, DEFAULT),
        "data_sha256": sha256(raw.reset_index().to_json(orient="split", date_unit="ms").encode()).hexdigest(),
        "summary": summary, "ledger_sha256": digest(ledger),
        "first_trade": ledger[0], "last_trade": ledger[-1],
    }


def aggregate(frame):
    with closing(sqlite3.connect(":memory:")) as db:
        rows = KlineProcess._agg_kline(frame, "30min", db.cursor())
        if rows != len(frame) // 30:
            raise RuntimeError(f"Unexpected aggregate count {rows}")
        return rows


def measure(operation, repeat):
    operation()  # warm cache and exclude first-use setup
    samples = []
    for _ in range(repeat):
        start = perf_counter_ns()
        operation()
        samples.append(round((perf_counter_ns() - start) / 1e6, 3))
    return {"median_ms": median(samples), "samples_ms": samples}


def benchmark(bars, repeat):
    with market(bars):
        def read():
            frame = Dataservice.get_data(SYMBOL, "30min", bars)
            if len(frame) != bars + WARMUP:
                raise RuntimeError("Unexpected query length")
            return frame

        frame = read()
        minutes = synthetic_bars(bars * 3, minutes=1)
        summary, _ = simulate(bars)
        stages = {
            "sqlite_read": measure(read, repeat),
            "aggregate_1m_to_30m": measure(lambda: aggregate(minutes), repeat),
            "macd": measure(lambda: Dataservice.macd_data(frame), repeat),
            "backtest_end_to_end": measure(lambda: simulate(bars), repeat),
        }
    return {
        "scenario": scenario(bars, DEFAULT), "repeats": repeat, "warmup_runs": 1,
        "aggregate_input_rows": len(minutes), "summary": summary, "stages": stages,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "pandas": pd.__version__, "sqlite": sqlite3.sqlite_version,
                    "machine": platform.machine(), "os": platform.system()},
    }
