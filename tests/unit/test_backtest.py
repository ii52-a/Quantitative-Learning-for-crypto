from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest

from quantlab.application.backtest import Confirmation, Indicators, crossings, signal_masks
from quantlab.application.directional import Minutes, execute, masks
from quantlab.data.bars import MINUTE
from quantlab.data.catalog import Snapshot, ingest
from quantlab.data.sources import sample
from quantlab.domain.experiments import Experiment, Macd, MarketScenario
from quantlab.domain.market import timestamp

START = timestamp("2025-01-01")


def spec(**options):
    return MarketScenario(
        dataset="test",
        strategy="macd.long",
        risk={"allocation": 0.5},
        dataset_version="a" * 64,
        source="sample",
        synthetic=True,
        symbol="ETHUSDT",
        interval="1m",
        params=Macd(),
        bars=30,
        start=START,
        end_exclusive=START + 30 * MINUTE,
        confirm=options.pop("confirm", ()),
        mode=options.pop("mode", "all"),
        leverage=1,
        **options,
    )


def candles():
    times = np.arange(30) * MINUTE + START
    return pl.DataFrame(
        {
            "open_time": times,
            "close_time": times + MINUTE - 1,
            "open": [90.0, 100.0, 110.0, 120.0] + [100.0] * 26,
            "close": [90.0, 90.0, 115.0] + [100.0] * 27,
        }
    )


def trade(case, events):
    frame = candles().with_columns(
        high=pl.max_horizontal("open", "close"),
        low=pl.min_horizontal("open", "close"),
        volume=pl.lit(1000.0),
        available_at=pl.col("close_time") + 1,
    )
    tape = Minutes(Mock(read=Mock(return_value=frame)), frame)
    return execute(case, frame, masks("long", dict(entry=events > 0, exit=events < 0)), tape=tape)


def test_next_open_costs_and_equity():
    result = trade(spec(fee_rate=0.001, slippage_bps=10), np.array([1, 0, -1] + [0] * 27))
    qty = 500 / 1.001 / 90
    fee = qty * (100.1 + 120 * 0.999) * 0.001
    assert result.fees == pytest.approx(fee)
    assert result.net_pnl == pytest.approx(qty * (120 * 0.999 - 100.1) - fee)
    assert result.trades == 1 and not result.forced_exit
    assert result.max_drawdown_pct == pytest.approx(100 * qty * (100.1 - 90 + 0.1001) / 1000)
    assert result.exposure_pct == pytest.approx(100 * 3 / 30)


def test_final_signal_ignored_and_open_trade_settled():
    case = spec(fee_rate=0, slippage_bps=0)
    events = np.zeros(30)
    events[-1] = 1
    assert trade(case, events).trades == 0
    events[1] = 1
    result = trade(case, events)
    assert result.forced_exit and result.trades == 1
    assert result.final == pytest.approx(1000 - 500 * 10 / 90)


def test_indicator_reference_and_future_invariance():
    def reference(xs, period):
        values = np.full(len(xs), np.nan)
        start = np.flatnonzero(np.isfinite(xs))[0]
        seed = start + period - 1
        values[seed] = xs[start : seed + 1].mean()
        for i in range(seed + 1, len(xs)):
            values[i] = values[i - 1] + (xs[i] - values[i - 1]) * 2 / (period + 1)
        return values

    values = 100 + np.random.default_rng(12).normal(size=1000).cumsum()
    indicator = Indicators(values)
    for params in [Macd(), Macd(fast=8), Macd()]:
        hist = indicator.histogram(params)
        line = reference(values, params.fast) - reference(values, params.slow)
        expected = line - reference(line, params.signal)
        np.testing.assert_allclose(hist, expected, atol=1e-11)
        np.testing.assert_array_equal(Indicators(values[:500]).histogram(params), hist[:500])
    assert crossings(np.array([-1, 0, 0, 1, 1, 0, -1]))[1:].tolist() == [0, 0, 1, 0, 0, -1]


def test_confirmation_modes_do_not_filter_exit():
    hist = np.array([-1] * 300 + [1, 0, -1, 1])
    a, b = Mock(), Mock()
    a.bullish.return_value = np.array([True, False, False, True])
    b.bullish.return_value = np.array([False, False, False, True])
    for mode, expected in [("all", [0, 0, 0, 1]), ("any", [1, 0, 0, 1])]:
        events = signal_masks(hist, [a, b], spec(mode=mode, confirm=("5m", "15m")), {})
        assert events[:, 0].tolist() == expected
        assert events[:, 1].tolist() == [0, 0, 1, 0]


def test_higher_only_when_closed_and_future_mutation(tmp_path):
    raw = sample(1510, START)
    first = START + 1500 * MINUTE
    decisions = first + np.arange(1, 11) * MINUTE

    def load(data):
        ingest(tmp_path, "test", "ETHUSDT", "sample", data, periods=["5m"], synthetic=True)
        return Confirmation.read(Snapshot(tmp_path, "test"), "5m", first, decisions)

    original = load(raw)
    assert original.indices.tolist() == [299] * 4 + [300] * 5 + [301]
    changed = load(
        raw.with_columns(
            pl.when(pl.col("open_time") >= first + 4 * MINUTE)
            .then(pl.col(c) * 2)
            .otherwise(pl.col(c))
            .alias(c)
            for c in ["open", "high", "low", "close"]
        )
    )
    np.testing.assert_array_equal(original.bullish(Macd())[:4], changed.bullish(Macd())[:4])
    with pytest.raises(ValueError, match="continuous"):
        Confirmation.read(Snapshot(tmp_path, "test"), "5m", first - 5 * MINUTE, decisions)


@pytest.mark.parametrize(
    "options",
    [
        dict(confirm=["1m"]),
        dict(candidates=[{"slow": 293, "signal": 9}]),
        dict(confirm=["5min", "5m"]),
        dict(leverage=0),
        dict(fee_rate=-1),
        dict(slippage_bps=10000),
        dict(strategy="legacy.macd_long", confirm=["5m"]),
    ],
)
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        Experiment(
            study_id="test",
            hypothesis="test",
            origin="agent",
            market={"dataset": "sample"},
            **options,
        )


def test_macd_reference_after_warmup():
    values = 100 + np.random.default_rng(42).normal(size=500).cumsum()
    hist = Indicators(values).histogram(Macd())
    assert hist[33] == pytest.approx(0.2887657382992425)
    assert hist[300] == pytest.approx(-0.28254294559711035, abs=1e-10, rel=0)


def test_performance_uses_net_equity_once():
    from quantlab.application.account import performance

    assert performance(1000, 1000) == dict(initial=1000, final=1000, net_pnl=0, return_pct=0)
    result = trade(spec(fee_rate=0.001, slippage_bps=0), np.array([1, 0, 0, -1] + [0] * 26))
    assert result.net_pnl == pytest.approx(-result.fees)
    assert result.return_pct == pytest.approx(round(-result.fees / 10, 4))
    assert result.trades == 1
