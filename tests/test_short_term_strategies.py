from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Strategy.base import Bar, Position, Signal, StrategyContext
from Strategy.short_term import MACD30FiveStrategy, BreakoutRetestStrategy, MicroPullbackStrategy, FailedBreakoutStrategy
from Strategy.templates import STRATEGY_REGISTRY
from UI.saved_parameters import read_parameter_file
from backtest.engine import BacktestEngine
from core.config import BacktestConfig
from core.constants import PositionSide, SignalType


def context():
    stamp = datetime(2026, 1, 1)
    return StrategyContext("ETHUSDT", "1min", Position(PositionSide.EMPTY, 0, 0, stamp),
                           10000, 10000, 100, stamp, extra={"execution_mode": "backtest"})


def test_only_requested_strategies_and_presets_are_available():
    assert set(STRATEGY_REGISTRY) == {"MACDStrategy", "MACD30FiveStrategy", "OrderFlowWoolStrategy",
                                    "BreakoutRetestStrategy", "MicroPullbackStrategy", "FailedBreakoutStrategy"}
    root = Path(__file__).resolve().parents[1] / "saved_params"
    for path in root.rglob("*.json"):
        if path.name not in ("equity_history.json", "last_session.json"):
            for row in read_parameter_file(path):
                assert row["strategy"] in STRATEGY_REGISTRY


@pytest.mark.parametrize("direction", [1, -1])
def test_cost_and_open_gap_filters(direction):
    strategy = MicroPullbackStrategy()
    signal = Signal(SignalType.OPEN_LONG if direction == 1 else SignalType.OPEN_SHORT, 100,
                    stop_loss=100 - direction * .2, extra={"atr": .1})
    config = BacktestConfig(commission_rate=.0004, slippage=.0001)
    accepted = strategy.prepare_entry(signal, 100, config)
    assert accepted is not None
    assert accepted.extra["estimated_net_rr"] >= 1.5
    assert accepted.take_profit == pytest.approx(100 + direction * .6)
    assert strategy.prepare_entry(signal, 100, BacktestConfig(commission_rate=.002)) is None
    assert strategy.prepare_entry(signal, 100 + direction, config) is None
    signal.extra["target_limit"] = 100 + direction * .4
    assert strategy.prepare_entry(signal, 100, config) is None


def test_each_entry_setup_has_explicit_structure_stop():
    ctx = context()
    breakout = BreakoutRetestStrategy()
    breakout.initialize(ctx)
    breakout.direction = 1
    breakout.count = 100
    breakout.five.extend([{"high": 100, "low": 99}] * 20)
    candle = Bar(ctx.timestamp, 100.02, 100.2, 99.99, 100.12, 100)
    assert breakout._candidate(candle, .1, {"close": 100.1}) is None
    breakout.count += 1
    signal = breakout._candidate(candle, .1, None)
    assert signal.type == SignalType.OPEN_LONG
    assert signal.stop_loss < candle.low
    assert breakout.armed is None
    micro = MicroPullbackStrategy()
    micro.initialize(ctx)
    micro.direction = 1
    micro.bars.extend([(100, 99.9, 100)] * 3)
    signal = micro._candidate(candle, .1, None)
    assert signal.type == SignalType.OPEN_LONG
    assert signal.stop_loss == pytest.approx(99.88)
    failed = FailedBreakoutStrategy()
    failed.initialize(ctx)
    failed.fast = failed.slow = 100
    failed.bars.extend([(100.5, 99.5, 100)] * 20)
    candle = Bar(ctx.timestamp, 99.5, 99.65, 99.45, 99.6, 100)
    signal = failed._candidate(candle, .1, None)
    assert signal.type == SignalType.OPEN_LONG
    assert signal.stop_loss < candle.low
    assert failed.prepare_entry(signal, candle.close, BacktestConfig()) is not None


def test_time_exit_and_parameter_constraints():
    strategy = MicroPullbackStrategy()
    ctx = context()
    strategy.initialize(ctx)
    ctx.position = Position(PositionSide.LONG, 1, 100, ctx.timestamp, stop_loss=99.8)
    candle = Bar(pd.Timestamp("2026-01-01 00:02"), 100, 100.01, 99.99, 100, 100)
    assert strategy.on_bar(candle, ctx).signal.type == SignalType.CLOSE_LONG
    assert strategy.set_parameters({"trend_fast": 70, "trend_slow": 60})
    assert strategy.set_parameters({"no_progress_bars": 10, "max_hold_bars": 5})


def test_macd_preview_is_causal_and_repeatable():
    assert MACD30FiveStrategy().set_parameters({"fast_period": 30, "slow_period": 20})
    size = 600
    prices = 100 + np.sin(np.arange(size) / 17) * 3
    data = pd.DataFrame({"open": prices, "close": prices, "high": prices + .1, "low": prices - .1},
                        index=pd.date_range("2026-01-01", periods=size, freq="5min"))
    config = BacktestConfig(interval="5min", leverage=1, position_size=.1)
    full = BacktestEngine(MACD30FiveStrategy(), config).run(data)
    prefix = BacktestEngine(MACD30FiveStrategy(), config).run(data.iloc[:400])
    assert full.trades
    pd.testing.assert_series_equal(full.equity_curve.iloc[:400], prefix.equity_curve)
