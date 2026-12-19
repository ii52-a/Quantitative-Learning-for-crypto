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
    events = signals.events(strategy)
    assert events.shape == (5, 5)
    np.testing.assert_array_equal(events[:, 0], [0, 0, 1, 0, 0])
    np.testing.assert_array_equal(events[:, 1], [0, 0, 0, 0, 1])
    from quantlab.application.directional import decision

    ambiguous = signals.events(Strategy(entry=UP, exit=UP))[2]
    assert ambiguous.tolist() == [1, 1, 0, 0, 0]
    assert decision(None, {"qty": 0}, ambiguous, 1) is None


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


@pytest.mark.parametrize(
    "method", ["tpe", "random", "grid", "anneal", "auto", "hybrid", "evolution"]
)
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


def test_shared_mapping_reuses_folds_but_rescores(tmp_path, monkeypatch):
    from quantlab.application.exploration import coverage
    from quantlab.infrastructure.mapping import MappingStore

    publish(tmp_path)
    first = plan(budget=2)
    run(tmp_path, first)
    prior = SearchStore(tmp_path, "case").read()[1]
    assert all(not row["reused"] for row in prior)
    other = plan(study_id="web", budget=2, min_trades=1000, drawdown_weight=0)
    info = coverage(tmp_path, other, None, 2)
    assert info["mapped"] == 2 and info["uncovered"] == 3
    assert len(info["uncovered_examples"]) == 2
    with monkeypatch.context() as patch:
        patch.setattr(Signals, "events", lambda *_: pytest.fail("must not simulate again"))
        run(tmp_path, other, channel="web")
    current = SearchStore(tmp_path, "web").read()[1]
    for old, new in zip(prior, current, strict=True):
        assert old["trial_id"] != new["trial_id"] and new["reused"]
        assert old["evaluation_id"] == new["evaluation_id"]
        assert old["folds"] == new["folds"]
        assert not new["eligible"] and old["eligible"]
        assert new["train_score"] == old["folds"][0]["train"]["return_pct"]
    change = plan(study_id="other", costs={"leverage": 3}, budget=1)
    run(tmp_path, change)
    assert not SearchStore(tmp_path, "other").read()[1][0]["reused"]
    store = MappingStore(tmp_path)
    with store.session() as db, db:
        assert db.execute("pragma foreign_key_check").fetchall() == []
        assert db.execute("SELECT count(*) FROM evaluations").fetchone()[0] == 3
        db.execute("UPDATE reports SET folds='[]'")
    with pytest.raises(ValueError, match="Damaged"):
        store.lookup(prior[0]["evaluation_id"])


def test_mapping_equivalence_and_isolation(tmp_path):
    from quantlab.domain.mapping import describe

    publish(tmp_path)
    p = plan()
    market = pin(tmp_path, p, [])
    hist = dict(op="gt", left=dict(indicator="macd_hist"), right=0)
    explicit = dict(op="gt", left=dict(indicator="macd_hist", interval="1m", macd=Macd()), right=0)
    a = Strategy(entry=dict(op="all", rules=[UP, hist]), exit=DOWN)
    b = Strategy(entry=dict(op="all", rules=[explicit, UP]), exit=DOWN)
    mapping = describe(p, market, a, 300)
    assert mapping == describe(p, market, b, 300)
    assert len(mapping.indicators) == 2
    for field, value in [
        ("start", 0),
        ("version", "f" * 64),
        ("source", "okx"),
        ("symbol", "OTHER"),
    ]:
        assert describe(p, {**market, field: value}, a, 300).evaluation_id != mapping.evaluation_id
    assert describe(p, market, a, 301) != mapping
    assert describe(p, market, Strategy(entry=DOWN, exit=a.entry), 300) != mapping
    assert describe(plan(costs=dict(fee_rate=0.001)), market, a, 300) != mapping
    assert describe(plan(split=dict(folds=1)), market, a, 300) != mapping


def test_concurrent_mapping_and_failed_attempt(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from quantlab.domain.mapping import describe
    from quantlab.infrastructure.mapping import MappingStore

    publish(tmp_path)
    p = plan()
    _, strategy = p.expand({"threshold": 0})
    mapping = describe(p, pin(tmp_path, p, []), strategy, 300)
    store = MappingStore(tmp_path)
    store.prepare()

    def failure():
        raise InterruptedError()

    with store.session() as db, pytest.raises(InterruptedError):
        store.resolve(db, mapping, failure)
    assert not store.known([mapping.evaluation_id])
    calls = []

    def calculate():
        calls.append(True)
        return [{"train": {}, "validation": {}}]

    def worker():
        with store.session() as db:
            return store.resolve(db, mapping, calculate)[2]

    with ThreadPoolExecutor(2) as pool:
        results = [pool.submit(worker) for _ in range(2)]
        assert sorted(f.result() for f in results) == [False, True]
    assert len(calls) == 1


def test_validation_metrics_and_limits():
    from math import sqrt

    from quantlab.application.scoring import analytics, score_folds

    a = analytics(100, [110, 99, 99], [10, -2, 6], "1d")
    assert a["payoff"] == 4 and a["profit_factor"] == 8
    assert a["sharpe"] == pytest.approx(0, abs=1e-10)
    assert analytics(100, [110, 110], [10], "1d")["sharpe"] == pytest.approx(sqrt(365 / 2))
    assert analytics(100, [110, 110], [10], "1d")["missing"]["payoff"] == "无亏损交易"
    assert analytics(100, [100, 100], [], "1m")["missing"]["sharpe"] == "零波动"
    assert analytics(100, [100], [], "1m")["missing"]["sharpe"] == "数据不足"
    m = dict(
        return_pct=6,
        max_drawdown_pct=2,
        win_rate=50,
        trades=3,
        isolated=dict(status="completed"),
        analytics=a,
    )
    folds = [
        dict(train=m, validation=m),
        dict(train={**m, "return_pct": 999}, validation={**m, "return_pct": 2}),
    ]
    for objective, value in [
        ("return_pct", 4),
        ("composite", 2),
        ("risk_return", 2),
        ("payoff", 4),
        ("sharpe", 0),
    ]:
        result = score_folds(plan(scoring=dict(objective=objective)), folds)
        assert result["eligible"] and result["score"] == pytest.approx(value, abs=1e-10)
    cfg = dict(
        objective="custom",
        weights=dict(return_pct=2, max_drawdown_pct=-1),
        limits=dict(return_pct=dict(low=3), trades=dict(high=3)),
    )
    result = score_folds(plan(scoring=cfg), folds)
    assert result["train_score"] == 10 and result["score"] == 6
    assert not result["eligible"] and len(result["exclusions"]) == 1
    assert result["validation_scores"][0]["contributions"] == dict(
        return_pct=12, max_drawdown_pct=-2
    )
    folds[0]["validation"] = {**m, "max_drawdown_pct": 0}
    result = score_folds(plan(scoring=dict(objective="risk_return")), folds)
    assert (
        result["score"] is None and not result["eligible"] and "零回撤" in str(result["exclusions"])
    )
    for bad in (
        dict(objective="custom"),
        dict(limits={"trades": {"low": 10, "high": 1}}),
        dict(objective="custom", weights={"payoff": 0}),
    ):
        with pytest.raises(ValueError):
            plan(scoring=bad)


@pytest.mark.parametrize("method", ["auto", "anneal", "tpe", "hybrid", "evolution"])
def test_adaptive_history_and_rerank(tmp_path, method, monkeypatch):
    from quantlab.application.exploration import next_candidate
    from quantlab.application.search import rerank
    from quantlab.domain.scoring import Scoring

    publish(tmp_path)
    p = plan(method=method, budget=2, scoring=dict(objective="return_pct"))
    run(tmp_path, p)
    run(tmp_path, p.model_copy(update={"budget": 3}))
    expected = next_candidate(tmp_path, None, "case")["proposal"]["candidate"]
    run(tmp_path, p.model_copy(update={"budget": 10}))
    store = SearchStore(tmp_path, "case")
    rows = store.read()[1]
    assert len(rows) == 5 and rows[3]["candidate"] == expected
    saved = report(tmp_path, "case")
    assert saved["exhausted"] and saved["remaining"] == 0 and saved["expansion"]["duplicates"] == 1
    assert len(saved["validation_windows"]) == 2
    if method == "auto":
        assert saved["sampler"]["method"] == "random"
    if method == "anneal":
        assert rows[0]["annealing"]["accepted"]
        assert rows[-1]["annealing"]["best_score"] == max(r["train_score"] for r in rows)
        assert rows[-1]["annealing"]["temperature"] == pytest.approx(0.97**4)
        assert store.trajectory()["annealing"] == rows[-1]["annealing"]
    monkeypatch.setattr(Signals, "events", lambda *_: pytest.fail("unexpected matching"))
    compare = rerank(tmp_path, "case", Scoring(limits={"trades": {"low": 10000}}))
    assert compare["ranking"] == [] and len(compare["closest"]) == 3
    assert report(tmp_path, "case") == saved
    run(
        tmp_path,
        p.model_copy(
            update={
                "study_id": "other",
                "budget": 10,
                "scoring": Scoring(limits={"trades": {"low": 10000}}),
            }
        ),
    )
    other = report(tmp_path, "other")
    assert other["eligible"] == 0 and len(other["closest"]) == 3
    assert all(r["reused"] and r["exclusions"] for r in other["closest"])


def test_null_training_feedback():
    p = plan(method="tpe", space={"threshold": list(range(90, 102))})
    candidates, _ = p.candidates()
    records = []
    sources = {}
    for key in proposals(p, candidates, records, sources=sources):
        records.append(dict(candidate=key, train_score=None))
    assert len(records) == 12 and "adaptive" not in sources.values()


def test_auto_month_and_pinned_feedback():
    from quantlab.application.sampling import selection

    p = plan(market={"dataset": "demo", "interval": "1mo"}, method="auto", budget=6)
    assert selection(p, 6)["method"] == "grid"
    assert selection(p, 7)["method"] == "tpe"
    assert selection(p, 7)["minutes_per_trial"] == 43200 * 500


def test_original_fold_reuse_requires_checked_replay(tmp_path, monkeypatch):
    from quantlab.application.search import rerank
    from quantlab.domain.scoring import Scoring
    from quantlab.infrastructure.mapping import MappingStore

    publish(tmp_path)
    original = Evaluator.segment

    def legacy(*args, **kwargs):
        result = original(*args, **kwargs)
        result.pop("analytics")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Evaluator, "segment", legacy)
        run(tmp_path, plan(budget=1))
    old = SearchStore(tmp_path, "case").read()[1][0]
    mapping = MappingStore(tmp_path)
    before = mapping.lookup(old["evaluation_id"])
    run(tmp_path, plan(study_id="new", budget=1, scoring={"objective": "sharpe"}))
    new = SearchStore(tmp_path, "new").read()[1][0]
    assert new["metrics_replayed"] and new["reused"]
    assert new["folds"] == old["folds"] and mapping.lookup(old["evaluation_id"]) == before
    result = rerank(tmp_path, "new", Scoring(objective="sharpe"))
    assert result["eligible"] == int(new["eligible"])


@pytest.mark.parametrize(
    ("override", "leverage", "reason"),
    [
        (dict(trades=2, return_pct=999), 1, "交易数"),
        ({}, 4, "杠杆"),
        (dict(max_drawdown_pct=21), 1, "最大回撤"),
        (dict(isolated={"status": "liquidated"}), 1, "强平"),
    ],
)
def test_hard_limits_before_scoring(override, leverage, reason):
    from quantlab.application.scoring import score_folds

    p = plan(min_trades=5, costs=dict(leverage=leverage), safety={})
    ok = dict(
        trades=5, return_pct=25, max_drawdown_pct=20, win_rate=50, isolated={"status": "completed"}
    )
    for segment in ("train", "validation"):
        folds = [dict(train=ok, validation=ok) for _ in range(2)]
        folds[1][segment] = {**ok, **override}
        out = score_folds(p, folds)
        assert not out["eligible"] and out["score"] is None
        assert reason in str(out["exclusions"])
        assert out["train_score"] == (5 if leverage == 1 else None)
        if segment == "validation":
            assert out["validation_scores"][1]["contributions"] == {}


def test_sealed_prices_do_not_change_search(tmp_path):
    raw = sample(3000, START)
    changed = raw.with_columns(
        pl.when(pl.col("open_time") >= raw["open_time"][2900])
        .then(pl.col(k) * 1.2)
        .otherwise(pl.col(k))
        .alias(k)
        for k in ("open", "high", "low", "close")
    )
    histories = []
    for name, frame in (("base", raw), ("changed", changed)):
        publish(tmp_path, name, frame)
        p = plan(study_id=name, market={"dataset": name}, safety={}, method="anneal")
        rows = []
        run(tmp_path, p, on_result=rows.append)
        histories.append(
            [(r["candidate"], r["train_score"], r["score"], r["eligible"]) for r in rows]
        )
    assert histories[0] and histories[0] == histories[1]
