from itertools import islice

import numpy as np
import polars as pl
import pytest

from quantlab.application.backtest import Indicators
from quantlab.application.plans import generate, periods
from quantlab.application.rules import Signals, indicator
from quantlab.application.sampling import proposals
from quantlab.application.search import Evaluator, finalize, pin, report, run
from quantlab.data.catalog import Snapshot, ingest
from quantlab.data.service import window
from quantlab.data.sources import sample
from quantlab.domain.experiments import Macd
from quantlab.domain.market import timestamp
from quantlab.domain.search import SearchPlan, Series, Strategy
from quantlab.infrastructure.search_store import SearchStore

START = timestamp("2025-01-01")
UP = {"op": "cross_up", "left": {"indicator": "close"}, "right": 100}
DOWN = {**UP, "op": "cross_down"}


def plan(**options):
    data = dict(
        study_id="case",
        origin="agent",
        hypothesis="test",
        market={"dataset": "demo"},
        strategy={"entry": {**UP, "right": "$threshold"}, "exit": DOWN},
        space={"threshold": [98, 99, 100, 101, 102, 102]},
        min_trades=0,
        split=dict(train=150, validation=100, folds=2, test=100),
    )
    return SearchPlan.model_validate({**data, **options})


def publish(root, name="demo", frame=None):
    if frame is None:
        frame = sample(3000, START)
    ingest(root, name, "ETHUSDT", "sample", frame, periods=["5m"], synthetic=True)


def test_indicators_reference():
    close = np.array([10.0, 12.0, 11.0, 13.0, 13.0])
    frame = pl.DataFrame(dict(close=close, high=close + 1, low=close - 1))
    legs = Indicators(close)

    def values(name):
        return indicator(frame, legs, Series(indicator=name, period=2))

    np.testing.assert_allclose(values("ema")[1:3], [11, 11])
    np.testing.assert_allclose(values("rsi")[2:4], [200 / 3, 600 / 7])
    np.testing.assert_allclose(values("atr")[2:], [2.5, 2.75, 2.375])
    np.testing.assert_allclose(values("bb_upper")[1:], [13, 12.5, 14, 13])
    np.testing.assert_allclose(values("bb_lower")[1:], [9, 10.5, 10, 13])
    np.testing.assert_allclose(values("bb_middle")[1:], [11, 11.5, 12, 13])
    flat = pl.DataFrame({"close": np.ones(5)})
    np.testing.assert_allclose(indicator(flat, None, Series(indicator="rsi", period=2))[2:], 50)


def test_macd_and_cache():
    close = np.arange(400, dtype=float) ** 1.5
    history = pl.DataFrame(
        dict(close=close, open_time=np.arange(400), available_at=np.arange(400) + 1)
    )
    signals = Signals(None, history, "1m", [])

    def line(name):
        return signals.values(Series(indicator=name))

    np.testing.assert_allclose(line("macd") - line("macd_signal"), line("macd_hist"))
    np.testing.assert_allclose(line("macd_hist"), Indicators(close).histogram(Macd())[299:])
    assert signals.values.cache_info().hits == 1


def test_nested_vote_and_exit_priority():
    close = np.array([99.0] * 300 + [100.0, 100.0, 101.0, 102.0, 98.0])
    idx = np.arange(len(close))
    history = pl.DataFrame(dict(close=close, open_time=idx, available_at=idx + 1))
    signals = Signals(None, history, "1m", [])
    vote = dict(op="vote", minimum=2, rules=[UP, dict(op="not", rules=[DOWN]), DOWN])
    strategy = Strategy(entry=dict(op="all", rules=[vote, UP]), exit=dict(op="any", rules=[DOWN]))
    np.testing.assert_array_equal(signals.events(strategy), [0, 0, 1, 0, -1])
    np.testing.assert_array_equal(signals.events(Strategy(entry=UP, exit=UP)), [0, 0, -1, 0, 0])


@pytest.mark.parametrize(
    "entry",
    [
        dict(op="not", rules=[UP, DOWN]),
        dict(op="vote", rules=[UP], minimum=2),
        dict(op="any", rules=[]),
        {**UP, "op": "eval"},
        {**UP, "left": dict(indicator="ema", period=0)},
        {**UP, "left": dict(indicator="rsi", period=300)},
        {**UP, "left": dict(indicator="macd", macd=dict(fast=30))},
        {**UP, "left": dict(indicator="close", interval="2m")},
    ],
)
def test_invalid_rules(entry):
    with pytest.raises(ValueError):
        Strategy(entry=entry, exit=DOWN)


def test_validation_and_grid():
    p = plan()
    candidates, higher = p.candidates()
    assert len(candidates) == 5 and not higher
    assert list(proposals(p, candidates, [])) == list(candidates)
    assert list(p.split.windows()) == [(0, 150, 250), (100, 250, 350)]
    assert periods("4:10:2") == [4, 6, 8, 10]
    with pytest.raises(ValueError):
        periods("2:6:0")
    with pytest.raises(ValueError):
        plan(space={}).candidates()
    with pytest.raises(ValueError):
        plan(space={"a": [0] * 250, "b": [1] * 201})
    with pytest.raises(ValueError):
        plan(
            market=dict(dataset="demo", interval="5m"),
            strategy=dict(entry={**UP, "left": dict(indicator="close", interval="1m")}, exit=DOWN),
            space={},
        ).candidates()
    assert len(plan(strategy=dict(entry=UP, exit=DOWN), space={}).candidates()[0]) == 1


@pytest.mark.parametrize("method", ["tpe", "random", "grid"])
def test_resume_identical_to_uninterrupted(method):
    p = generate("test", "demo", None, "1m", ["5m"], ["ema", "rsi"], [5, 10, 15], method, 20, 42)
    candidates, higher = p.candidates()
    assert higher == ["5m"]

    def extend(records, n):
        for key in islice(proposals(p, candidates, records), n):
            records.append(dict(candidate=key, train_score=int(key[:4], 16)))
        return records

    first = extend([], 11)
    resumed = extend(first.copy(), 30)
    assert resumed == extend([], 36)
    assert len({r["candidate"] for r in resumed}) == 36


def test_causal_alignment_and_holdout_isolation(tmp_path):
    raw = sample(3000, START)
    publish(tmp_path, frame=raw)
    snap = Snapshot(tmp_path, "demo")
    history = window(snap, "1m", 450, 300)
    signals = Signals(snap, history, "1m", ["5m"])
    high = signals.values(Series(indicator="close", interval="5m"))
    np.testing.assert_array_equal(high[:5], [raw["close"][2549]] * 5)
    assert high[5] == raw["close"][2554]
    p = plan()
    meta = pin(tmp_path, p, ["5m"])
    assert meta["test_start"] == raw["open_time"][2900]
    dev = Evaluator(tmp_path, p, meta)
    assert len(dev.frame) == 350
    strategy = Strategy(
        entry=dict(
            op="gt",
            left=dict(indicator="close"),
            right=dict(indicator="ema", interval="5m", period=5),
        ),
        exit=DOWN,
    )
    baseline = dev.evaluate(strategy)
    for start in [2900, 2700]:
        changed = raw.with_columns(
            pl.when(pl.col("open_time") >= raw["open_time"][start])
            .then(pl.col(k) * 1.1)
            .otherwise(pl.col(k))
            .alias(k)
            for k in ["open", "close", "low", "high"]
        )
        name = f"alt{start}"
        publish(tmp_path, name, changed)
        other = plan(market=dict(dataset=name))
        new = Evaluator(tmp_path, other, pin(tmp_path, other, ["5m"])).evaluate(strategy)
        assert new["train_score"] == baseline["train_score"]
        if start == 2900:
            assert new == baseline
        else:
            assert new["folds"] != baseline["folds"]


def test_durable_interrupt_and_snapshot(tmp_path):
    publish(tmp_path)
    p = plan()

    def interrupt(row):
        assert row["market"]["synthetic"]
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, p, on_result=interrupt)
    first = report(tmp_path, "case")
    assert first["completed"] == 1
    (tmp_path / "market/demo/HEAD").unlink()
    run(tmp_path, p)
    result = report(tmp_path, "case")
    assert result["completed"] == 5 and result["market"] == first["market"]
    assert result["ranking"] == sorted(
        result["ranking"], key=lambda x: (-x["score"], x["candidate"])
    )
    assert result["final"] is None
    with pytest.raises(ValueError, match="plan changed"):
        run(tmp_path, plan(seed=50))
    final = finalize(tmp_path, "case")
    assert final["trial_id"] == result["ranking"][0]["trial_id"]
    assert final["test"]["bars"] == 100
    assert finalize(tmp_path, "case") == final
    with pytest.raises(ValueError, match="read-only"):
        run(tmp_path, p)


def test_no_eligible_trials(tmp_path):
    publish(tmp_path)
    run(tmp_path, plan(min_trades=999))
    assert report(tmp_path, "case")["ranking"] == []
    assert len(SearchStore(tmp_path, "case").read(limit=2)[1]) == 2
    with pytest.raises(ValueError, match="No eligible"):
        finalize(tmp_path, "case")


def test_nested_search_parameters_and_inactive_dedup():
    p = plan(
        strategy=dict(entry="$signal", exit=DOWN),
        space=dict(signal=[UP, {**UP, "right": "$level"}], level=[98, 99]),
    )
    candidates, _ = p.candidates()
    assert len(candidates) == 3
    active, _ = p.expand(dict(signal=0, level=1))
    assert set(active) == {"signal"}
    with pytest.raises(ValueError, match="cyclic"):
        plan(strategy=dict(entry="$signal", exit=DOWN), space=dict(signal=["$signal"])).candidates()


def test_failed_data_preflight_does_not_pin_study(tmp_path):
    publish(tmp_path)
    p = plan(
        strategy=dict(
            entry=dict(op="gt", left={"indicator": "close", "interval": "15m"}, right=1), exit=DOWN
        ),
        space={},
    )
    with pytest.raises(LookupError):
        run(tmp_path, p)
    assert SearchStore(tmp_path, "case").read() is None
