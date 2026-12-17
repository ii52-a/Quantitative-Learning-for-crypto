import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantlab.application.library import compare, identity
from quantlab.application.rules import Signals, calculate
from quantlab.data.catalog import Snapshot, ingest
from quantlab.data.service import window
from quantlab.data.sources import sample
from quantlab.domain.mapping import expand_rules
from quantlab.domain.market import timestamp
from quantlab.domain.search import Expression, Factor, FactorDefinition, Strategy, digest
from quantlab.infrastructure.registry import Registry


def make_legacy(root, corrupt=False):
    # A literal F01 layout. This fixture deliberately predates normalization.
    store = Registry(root)
    spec = {"indicator": "close", "interval": "1m"}
    indicator = digest(spec)
    left = {"indicator_id": indicator}
    exit_rule = dict(op="gt", left=left, right=70.0)
    single = dict(op="lt", left=left, right=30.0)
    rules = dict(
        entry=dict(op="all", rules=[single, {**single, "right": 40.0}], minimum=None),
        exit=exit_rule,
    )
    sid = digest(rules)
    context = dict(
        engine="rules.long/next-open-linear/v1",
        warmup=300,
        market=dict(
            dataset="demo",
            interval="1m",
            start=0,
            test_start=120000000,
            end_exclusive=150000000,
            version="a" * 64,
            symbol="ETHUSDT",
            source="sample",
            synthetic=True,
        ),
        split=dict(train=1000, validation=500, test=500, folds=2),
        costs=dict(initial_usdt=1000, leverage=1, fee_rate=0.0004, slippage_bps=2),
    )
    key = digest([context, sid])
    with store.session() as db, db:
        db.executescript("""
          CREATE TABLE indicators(id TEXT PRIMARY KEY,spec TEXT);
          CREATE TABLE strategies(id TEXT PRIMARY KEY,rules TEXT);
          CREATE TABLE strategy_indicators(strategy_id TEXT REFERENCES strategies(id),
            indicator_id TEXT REFERENCES indicators(id),PRIMARY KEY(strategy_id,indicator_id));
          CREATE TABLE reports(id TEXT PRIMARY KEY,folds TEXT);
          CREATE TABLE evaluations(id TEXT PRIMARY KEY,strategy_id TEXT REFERENCES strategies(id),
            context TEXT,report_id TEXT REFERENCES reports(id));
          CREATE INDEX by_strategy ON evaluations(strategy_id);
        """)
        db.execute("insert into indicators values (?,?)", (indicator, json.dumps(spec)))
        db.execute("insert into strategies values (?,?)", (sid, json.dumps(rules)))
        db.execute("insert into strategy_indicators values (?,?)", (sid, indicator))
        db.execute("insert into reports values (?,?)", (digest([]), "[1]" if corrupt else "[]"))
        db.execute(
            "insert into evaluations values (?,?,?,?)", (key, sid, json.dumps(context), digest([]))
        )
    return store, key


def test_migrate_preserves_legacy_and_restores(tmp_path):
    store, key = make_legacy(tmp_path)
    assert store.check()["version"] == 1
    result = store.prepare()
    assert result["previous"] == 1
    backup = Path(result["backup"])
    assert backup.is_file()
    assert store.prepare()["previous"] == 2
    row = store.lookup(key)
    assert row["strategy"]["entry"]["op"] == "all"
    assert store.strategy(row["strategy_id"])["strategy"] == row["strategy"]
    assert store.strategy(row["canonical_strategy_id"])["strategy"]["entry"]["op"] == "lt"
    current = store.lookup(row["canonical_evaluation_id"])
    assert current["strategy"]["entry"]["op"] == "lt"
    assert row["report_id"] == current["report_id"]
    assert store.check()["counts"]["aliases"] == 1
    assert store.windows("demo", "1m", 0, 1, 10, 0)[0]["evaluations"] == 1
    assert not store.windows("demo", "1m", -1, 0, 10, 0)
    old = Registry(tmp_path / "old")
    assert old.restore(backup)["version"] == 1
    assert old.prepare()["previous"] == 1
    assert old.lookup(key) == row
    with pytest.raises(ValueError, match="without mapping"):
        old.restore(backup)
    fresh = tmp_path / "new.sqlite3"
    assert store.backup(fresh)["version"] == 2
    with pytest.raises(FileExistsError):
        store.backup(fresh)
    recovered = Registry(tmp_path / "restored")
    recovered.restore(fresh)
    assert recovered.lookup(key) == row


def test_corruption_aborts_migration_and_restore(tmp_path):
    store, _ = make_legacy(tmp_path, corrupt=True)
    with pytest.raises(ValueError, match="Damaged"):
        store.prepare()
    with store.session() as db:
        assert db.execute("pragma user_version").fetchone() == (0,)
        assert db.execute("select count(*) from evaluations").fetchone() == (1,)
    dest = Registry(tmp_path / "recovery")
    with pytest.raises(ValueError, match="Damaged"):
        dest.restore(store.path)
    assert not dest.path.exists()


CLOSE = {"indicator": "close"}
RSI = {"indicator": "rsi", "period": 14}
UP = dict(op="lt", left=RSI, right=30)
OUT = dict(op="gt", left=RSI, right=70)


def test_identity_and_families(tmp_path):
    def identify(entry):
        return identity(tmp_path, dict(entry=entry, exit=OUT), "1m")

    a = identify(UP)
    for alternative in [
        dict(op="gt", left=30, right=RSI),
        dict(op="not", rules=[{**UP, "op": "ge"}]),
        dict(op="all", rules=[UP, {**UP, "right": 40}, UP]),
        dict(op="not", rules=[dict(op="not", rules=[UP])]),
    ]:
        assert identify(alternative) == a
    b = identify({**UP, "left": {**RSI, "period": 21}, "right": 40})
    assert compare(a, b)["same_family"] and not compare(a, b)["same_strategy"]
    both = identify(
        dict(op="all", rules=[UP, dict(op="gt", left={"indicator": "macd_hist"}, right=0)])
    )
    assert not compare(a, both)["same_family"]
    assert compare(a, both)["changed_rules"] == ["entry"]
    assert identify(dict(op="vote", minimum=2, rules=[UP, UP]))["strategy_id"] != a["strategy_id"]
    assert identify(dict(op="any", rules=[UP, {**UP, "right": 20}])) == a
    assert not (tmp_path / "mapping.sqlite3").exists()


@pytest.mark.parametrize(
    "expr",
    [
        dict(op="lead", args=[CLOSE], window=1),
        dict(op="delay", args=[CLOSE], window=-1),
        dict(op="diff", args=[CLOSE], window=0),
        dict(op="div", args=[CLOSE, 0]),
        dict(op="rolling_mean", args=[CLOSE], window=5, center=True),
        dict(op="delay", args=[RSI], window=299),
        dict(op="log", args=[dict(indicator="future")]),
        dict(op="add", args=[1, 2]),
        dict(op="quantile", args=[CLOSE], window=5, q=1.1),
    ],
)
def test_reject_invalid_factor(expr):
    with pytest.raises(ValueError):
        Factor(indicator="factor", expression=expr)


def test_dag_versions_and_order(tmp_path):
    store = Registry(tmp_path)
    first = dict(op="diff", args=[CLOSE], window=2)
    args = [first, dict(op="mul", args=[first, 2])]

    def register(children, version):
        return store.register(
            FactorDefinition(name="x", version=version, expression=dict(op="add", args=children))
        )

    a = register(args, 1)
    assert a["created"] and not register(args[::-1], 1)["created"]
    with pytest.raises(ValueError, match="immutable"):
        register([first, 3], 1)
    assert register([first, 3], 2)["factor_id"] != a["factor_id"]
    assert store.factor("x", 1)["factor_id"] == a["factor_id"]
    assert store.check()["counts"]["factor_nodes"] == 7
    with store.session() as db, db:
        db.execute("UPDATE factor_nodes SET body='0' WHERE id=1")
    with pytest.raises(ValueError, match="Damaged"):
        store.check()


def test_native_and_mixed_clock_alignment(tmp_path):
    raw = sample(3000, timestamp("2025-01-01"))
    ingest(tmp_path, "demo", "ETHUSDT", "sample", raw, periods=["5m"], synthetic=True)
    snap = Snapshot(tmp_path, "demo")
    signals = Signals(snap, window(snap, "1m", 450, 300), "1m", ["5m"])
    prior = dict(op="delay", args=[{**CLOSE, "interval": "5m"}], window=1)
    expr = dict(op="sub", args=[CLOSE, prior])
    spec = Factor(indicator="factor", expression=expr)
    values = signals.values(spec)
    np.testing.assert_allclose(values[:5], raw["close"][2549:2554].to_numpy() - raw["close"][2544])
    assert values[5] == pytest.approx(raw["close"][2554] - raw["close"][2549])
    signals.values(Factor(indicator="factor", expression=dict(op="div", args=[CLOSE, prior])))
    assert signals.raw.cache_info().hits >= 2
    bad = Factor(indicator="factor", expression=dict(op="diff", args=[expr], window=1))
    with pytest.raises(ValueError, match="one native"):
        Strategy(entry={**UP, "left": bad}, exit=OUT).periods("1m")
    invalid = Factor(
        indicator="factor",
        expression=dict(op="div", args=[CLOSE, dict(op="sub", args=[CLOSE, CLOSE])]),
    )
    with pytest.raises(ValueError, match="Invalid factor"):
        signals.values(invalid)


def test_rolling_causal_math():
    x = np.arange(1, 13, dtype=float)
    y = x**2
    for op in (
        "abs",
        "log",
        "rolling_mean",
        "rolling_std",
        "rolling_sum",
        "rolling_min",
        "rolling_max",
        "delay",
        "diff",
        "quantile",
        "zscore",
        "correlation",
        "covariance",
    ):
        binary = op in ("correlation", "covariance")
        expr = Expression(
            op=op,
            args=[CLOSE, RSI] if binary else [CLOSE],
            window=None if op in ("abs", "log") else 4,
            q=0.25 if op == "quantile" else None,
        )
        result = calculate(expr, [x, y] if binary else [x])
        smaller = calculate(expr, [x[:-2], y[:-2]] if binary else [x[:-2]])
        np.testing.assert_allclose(result[:-2], smaller, equal_nan=True)
        assert np.isfinite(result[-1])
        if op == "covariance":
            assert result[-1] == pytest.approx(np.cov(x[-4:], y[-4:], ddof=0)[0, 1])
        if op == "quantile":
            assert result[-1] == pd.Series(x[-4:]).quantile(0.25)


def test_flattened_group_export_round_trip(tmp_path):
    def group(first):
        return dict(
            op="all",
            rules=[
                dict(op="lt", left=dict(indicator="ema", period=period), right=2000)
                for period in range(first, first + 40)
            ],
        )

    data = dict(entry=dict(op="all", rules=[group(2), group(42)]), exit=OUT)
    before = identity(tmp_path, data, "1m")
    assert len(before["strategy"]["entry"]["rules"]) == 80
    expanded = expand_rules(before["strategy"], before["indicators"], regroup=True)
    assert identity(tmp_path, expanded, "1m") == before
