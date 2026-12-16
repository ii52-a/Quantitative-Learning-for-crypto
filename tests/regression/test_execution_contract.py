"""Execution and accounting contracts."""
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

from benchmarks.market import SYMBOL, synthetic_bars
from Data.kline_process import KlineProcess
from Strategy.CTA.cta_macd_strategy import StrategyMacd
from Strategy.CTA.CTA_MACD_CORE import BaseMacd
from Strategy.PositionContral.Position import Position
from Strategy.StrategyTypes import PositionChange, PositionSet, PositionSignal
from Strategy.data_service import Dataservice


@pytest.fixture
def directed(monkeypatch):
    # Signal at bar 1. A gap distinguishes the next open from the signal close.
    frame = synthetic_bars(5)
    frame["open"] = [90, 90, 103, 101, 120]
    frame["close"] = [90, 100, 101, 120, 125]
    frame["high"] = frame[["open", "close"]].max(axis=1) + 1
    frame["low"] = frame[["open", "close"]].min(axis=1) - 1
    frame["MACD_HIST"] = [-1, 1, 1, 1, 1]
    monkeypatch.setattr(Dataservice, "get_data", lambda *args: frame)
    monkeypatch.setattr(Dataservice, "macd_data", lambda raw, **kwargs: raw)
    return StrategyMacd(SYMBOL, "30min", len(frame))


def test_cancel_with_position(directed):
    result = directed.main(should_stop=iter([False, False, True]).__next__)
    assert result["stopped"] and result["trades"] == 1
    trade = directed.positionControl.trades[0]
    times = directed.core.macd_data.close_time
    assert (trade["close"], trade["close_time"]) == (101, times.iloc[2])


def test_cancel_reports_processed_bars(directed):
    result = directed.main(should_stop=iter([False, False, True]).__next__)
    assert result["stopped"]
    assert result["bars"] == 3


def test_fill_after_signal(directed):
    directed.main()
    trade = directed.positionControl.trades[0]
    frame = directed.core.macd_data
    assert (trade["open"], trade["open_time"]) == (103, frame.index[2])


def test_interior_gap():
    minutes = synthetic_bars(60, minutes=1)
    minutes = minutes.drop(minutes.index[10])
    with closing(sqlite3.connect(":memory:")) as conn:
        KlineProcess._agg_kline(minutes, "30min", conn.cursor())
        rows = conn.execute("SELECT timestamp FROM kline_30min ORDER BY timestamp").fetchall()
    first = int(minutes.index[0].timestamp() * 1000)
    second = first + 30 * 60_000
    assert rows == [(second,)]


def test_start_time_has_history(offline_market):
    start = pd.Timestamp("2025-01-10", tz="UTC")
    frame = Dataservice.get_data(SYMBOL, "30min", 200, start_time=start)
    assert len(frame) == 500 and frame.index.is_monotonic_increasing
    assert ((frame.index < start).sum(), (frame.index >= start).sum()) == (300, 200)
    assert frame.index[300] == start


def test_exit_notional():
    position = Position(SYMBOL, leverage=5, fee_rate=0.0004)
    position.execute(PositionSet(PositionChange.OPEN, 1000, 100, 1, direction=1))
    result = position.execute(PositionSet(PositionChange.FULL, 1000, 120, 2))
    assert result.if_full
    # 50 units. Open fee 2, close fee 2.4.
    assert result.trade_fee == pytest.approx(4.4)
    assert result.trade_pnl == pytest.approx(995.6)


def test_scale_in_average():
    position = Position(SYMBOL, leverage=1, fee_rate=0)
    for time, price in enumerate((100, 200)):
        position.execute(PositionSet(PositionChange.OPEN, 1000, price, time, direction=1))
    assert position.get_nominal_value == 2000
    assert position.get_avg_price == pytest.approx(2000 / 15)


def test_zero_crossing():
    core = BaseMacd()
    core.symbol = SYMBOL
    core.macd_data = synthetic_bars(5)
    core.macd_data["MACD_HIST"] = [-1, 0, 0, 1, 1]
    events = [(i, signal.direction) for i in range(1, 5) if (signal := core.run_step(i))]
    assert events == [(3, PositionSignal.LONG)]


def test_future_prices_leave_past_indicators_unchanged():
    frame = synthetic_bars(1000)
    prefix = Dataservice.macd_data(frame.iloc[:500])
    frame.loc[frame.index[500:], "close"] *= 10
    extended = Dataservice.macd_data(frame)
    pd.testing.assert_frame_equal(prefix, extended.loc[prefix.index], check_exact=True)


def test_macd_reference_after_warmup():
    # TA-Lib MACD(12,26,9) reference, fixed PCG64 input. Legacy seeding differs at 33.
    prices = pd.Series(100 + np.random.default_rng(42).normal(size=500).cumsum())
    hist = Dataservice.macd(prices)[2]
    assert hist.iloc[33] == pytest.approx(0.2887657382992425)
    assert hist.iloc[300] == pytest.approx(-0.28254294559711035, abs=1e-10, rel=0)


def test_appending_bars_preserves_decisions_and_closed_trades(monkeypatch):
    """Keep the same warmup and compare the common prefix before forced settlement."""
    frame = synthetic_bars(1300)

    def run(n):
        monkeypatch.setattr(Dataservice, "get_data", lambda *args: frame.iloc[:300 + n])
        strategy = StrategyMacd(SYMBOL, "30min", n)
        decisions = []
        step = strategy.core.run_step

        def capture(i):
            signal = step(i)
            if signal is not None:
                decisions.append((i, signal.direction, signal.execution_price, signal.execution_time))
            return signal

        monkeypatch.setattr(strategy.core, "run_step", capture)
        strategy.main()
        return decisions, strategy.positionControl.trades

    short, short_trades = run(500)
    long, long_trades = run(1000)
    assert short and short == [event for event in long if event[0] < 500]
    cutoff = frame.close_time.iloc[799]
    settled = [t for t in short_trades if t["close_time"] < cutoff]
    assert settled and settled == [t for t in long_trades if t["close_time"] < cutoff]
