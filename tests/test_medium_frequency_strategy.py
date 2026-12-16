from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Strategy.base import Bar, BaseStrategy, Position, Signal, StrategyContext, StrategyResult
from Strategy.medium_frequency import MediumFrequencyPullbackStrategy
from UI.saved_parameters import read_parameter_file
from backtest.engine import BacktestEngine
from core.config import BacktestConfig
from core.constants import PositionSide, SignalType


def context(interval="5min"):
    return StrategyContext("ETHUSDT", interval, Position(PositionSide.EMPTY, 0, 0, datetime(2026, 1, 1)),
                           10000, 10000, 100, datetime(2026, 1, 1), extra={"execution_mode": "backtest"})


def bar(stamp, price=100):
    return Bar(pd.Timestamp(stamp), price, price + .1, price - .1, price, 100)


def test_complete_closed_groups_only_and_missing_bars():
    strategy = MediumFrequencyPullbackStrategy({"trend_fast": 2, "trend_slow": 3, "slope_bars": 1})
    strategy.initialize(context())
    for stamp in pd.date_range("2026-01-01", periods=5, freq="5min"):
        strategy.on_bar(bar(stamp), context())
        assert strategy._trend_count == 0
    strategy.on_bar(bar("2026-01-01 00:25"), context())
    assert strategy._trend_count == 1
    for stamp in pd.date_range("2026-01-01 00:35", periods=5, freq="5min"):
        strategy.on_bar(bar(stamp), context())
    assert strategy._trend_count == 1
    for stamp in pd.date_range("2026-01-01 01:00", periods=6, freq="5min"):
        strategy.on_bar(bar(stamp), context())
    assert strategy._trend_count == 2
    with pytest.raises(ValueError, match="5分钟"):
        strategy.initialize(context("30min"))


class NextOpenExample(BaseStrategy):
    execution_timing = "next_bar_open"

    def initialize(self, context):
        self.count = 0

    def on_bar(self, bar, context):
        self.count += 1
        signal = Signal(SignalType.OPEN_LONG, bar.close, extra={"initial_stop_distance": 2}) if self.count == 1 else None
        return StrategyResult(signal=signal)


def test_next_open_execution_uses_fill_for_stop_and_handles_gap():
    data = pd.DataFrame({"open": [100, 110, 100], "high": [101, 113, 101],
                         "low": [99, 109, 99], "close": [100, 112, 100]},
                        index=pd.date_range("2026-01-01", periods=3, freq="5min"))
    result = BacktestEngine(NextOpenExample(), BacktestConfig(interval="5min", leverage=1,
                            slippage=.001, commission_rate=.0004)).run(data)
    assert result.trades[0].timestamp == data.index[1]
    assert result.trades[0].price == pytest.approx(110 * 1.001)
    assert result.trades[0].stop_loss == pytest.approx(110 * 1.001 - 2)
    assert result.completed_trades[0].exit_price == pytest.approx(100 * .999)
    assert not BacktestEngine(NextOpenExample(), BacktestConfig(interval="5min")).run(data.iloc[:1]).trades


@pytest.mark.parametrize("direction", [1, -1])
def test_profile_loads_and_runs_both_directions_without_future_data(direction):
    # Retired strategy remains independently testable without an active preset.
    profile = {"params": MediumFrequencyPullbackStrategy().get_parameters(),
               "config": {"symbol": "ETHUSDT", "interval": "5min", "leverage": 1}}
    strategy = MediumFrequencyPullbackStrategy(profile["params"])
    assert strategy.get_parameters() == profile["params"]
    count = 700
    price = 100 + direction * (.02 * np.arange(count) + .3 * np.sin(np.arange(count) / 3))
    data = pd.DataFrame({"open": price - direction * .03, "close": price,
                         "high": price + (.04 if direction == 1 else .8),
                         "low": price - (.8 if direction == 1 else .04), "volume": 100},
                        index=pd.date_range("2026-01-01", periods=count, freq="5min"))
    config = BacktestConfig(**profile["config"])
    result = BacktestEngine(strategy, config).run(data)
    assert result.trades
    assert result.trades[0].side == ("OPEN_LONG" if direction == 1 else "OPEN_SHORT")
    assert result.trades[0].price == pytest.approx(data.loc[result.trades[0].timestamp, "open"] * (1 + direction * config.slippage))
    prefix = BacktestEngine(MediumFrequencyPullbackStrategy(profile["params"]), config).run(data.iloc[:500])
    pd.testing.assert_series_equal(result.equity_curve.iloc[:500], prefix.equity_curve)
    assert np.isfinite(result.equity_curve).all()
