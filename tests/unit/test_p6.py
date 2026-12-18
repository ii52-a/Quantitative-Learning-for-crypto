"""P6 acceptance tests. Do not access user studies or live data."""

from itertools import product
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest

from quantlab.application.accelerator import predicate
from quantlab.application.directional import Minutes, execute, masks
from quantlab.application.plans import generate
from quantlab.application.profiling import benchmark
from quantlab.application.robustness import frontier, review_study
from quantlab.application.search import Execution, finalize, report, run
from quantlab.application.stress import simulate
from quantlab.application.verification import audit, verify
from quantlab.data.catalog import Snapshot, ingest
from quantlab.data.sources import sample
from quantlab.domain.market import timestamp
from quantlab.domain.robustness import ExternalMarket, Review, Stress
from quantlab.domain.search import SearchPlan, Strategy, digest
from quantlab.infrastructure.search_store import SearchStore

START = timestamp("2025-01-01")


def publish(root, dataset="eth", symbol="ETHUSDT"):
    raw = sample(3000, START)
    ingest(root, dataset, symbol, "sample", raw, periods=["5m"], synthetic=True)
    return Snapshot(root, dataset)


def plan(study="one", dataset="eth"):
    p = generate(study, dataset, None, "1m", ["5m"], ["ema"], [5, 10, 20], "grid", 9, 42)
    return SearchPlan.model_validate(
        {
            **p.model_dump(),
            "min_trades": 0,
            "split": dict(train=250, validation=150, folds=2, test=100),
        }
    )


@pytest.mark.parametrize("leverage,fee,slip", [(1, 0, 0), (5, 0.0004, 2), (125, 0.003, 50)])
def test_same_fills_equity_and_summary(leverage, fee, slip):
    spec = Execution(
        symbol="ETHUSDT", interval="1m", leverage=leverage, fee_rate=fee, slippage_bps=slip
    )
    frame = sample(400, START).with_columns(close_time=pl.col("open_time") + 59999)
    frame = frame.with_columns(available_at=pl.col("close_time") + 1)
    tape = Minutes(Mock(read=Mock(return_value=frame)), frame)
    rng = np.random.default_rng(42)
    for events in [
        np.zeros(400),
        np.ones(400),
        -np.ones(400),
        *[rng.integers(-1, 2, 400) for _ in range(10)],
    ]:
        a, b = {}, {}
        events = masks("long", dict(entry=events > 0, exit=events < 0))
        expected = execute(spec, frame, events, tape=tape, trace=a, fast=False)
        assert execute(spec, frame, events, tape=tape, trace=b) == expected
        assert a["trades"] == b["trades"]
        for key in ["equity", "drawdown"]:
            np.testing.assert_array_equal(a[key], b[key])


def test_conditional_order_and_lazy_expansion():
    p = plan()
    rule = {"op": "gt", "left": {"indicator": "close"}, "right": "$a"}

    def branch(n):
        return SearchPlan.model_validate(
            {
                **p.model_dump(),
                "strategy": {"entry": "$selector", "exit": {**rule, "right": 0}},
                "space": {
                    "a": list(range(n)),
                    "b": list(range(n, 2 * n)),
                    "selector": [rule, {**rule, "right": "$b"}],
                },
            }
        )

    small = branch(4)
    expected = {}
    for i, j, k in product(range(4), range(4), range(2)):
        indices = dict(a=i, b=j, selector=k)
        strategy = small.expand(indices)[1]
        expected.setdefault(
            digest(
                ["long", {"entry": strategy.entry.model_dump(), "exit": strategy.exit.model_dump()}]
            ),
            indices,
        )
    candidates, _ = small.candidates()
    assert list(candidates.items()) == list(expected.items())
    large = branch(300)
    assert len(large.candidates()[0]) == 600
    assert all(len(indices) == 2 for indices in large.assignments())


def test_accelerator_zero_plateaus_and_nested_vote():
    values = np.array([0.0, 0.0, 1.0, 0.0, -1.0, -1.0, 0.0, 2.0])
    rule = dict(op="cross_up", left=dict(indicator="close"), right=0)
    down = {**rule, "op": "cross_down"}
    node = Strategy(
        entry=dict(op="vote", rules=[rule, dict(op="not", rules=[down])], minimum=2), exit=down
    )
    assert np.flatnonzero(predicate(node.entry, lambda _: values, np)).tolist() == [7]
    assert np.flatnonzero(predicate(node.exit, lambda _: values, np)).tolist() == [4]


def test_benchmark_is_offline_and_does_not_create_studies(tmp_path):
    publish(tmp_path)
    result = benchmark(tmp_path, plan(), 2, 1, False)
    assert not list(SearchStore.studies(tmp_path))
    assert [v["workers"] for v in result["variants"]] == [1, 1, 2]
    for variant in result["variants"]:
        r = variant["runs"][0]
        assert r["ledger"] == result["ledger"] and r["candidates"] == 9
        assert r["phases_ms"]["persistence"] > 0 and r["phases_ms"]["cold_start"] > 0
        assert r["trades"] > 0
    assert r["ipc_roundtrip_ms"] > 0


def test_pareto_ties_and_dominance():
    triples = [(5, 1, 2), (5, 1, 2), (4, 1, 2), (4, 2, 1), (5, 0, 4), (6, -1, 5)]
    rows = [
        dict(validation=dict(mean_return_pct=a, worst_return_pct=b, max_drawdown_pct=c))
        for a, b, c in triples
    ]
    frontier(rows)
    assert [r["pareto"] for r in rows] == [True, True, False, True, False, True]


def test_robustness_preserves_sealed_leader_and_ignores_test(tmp_path, monkeypatch):
    publish(tmp_path)
    run(tmp_path, plan())
    before = report(tmp_path, "one")
    original = Snapshot.query

    def guarded(self, *args, **kwargs):
        frame = original(self, *args, **kwargs)
        assert frame["open_time"][-1] < before["market"]["test_start"]
        return frame

    monkeypatch.setattr(Snapshot, "query", guarded)
    review = review_study(
        tmp_path, "one", Review(min_total_trades=0, fee_multipliers=[1, 2], stress={})
    )
    assert review["eligible"] == 9 and review["pareto_count"] >= 1
    first = review["ranking"][0]
    assert first["neighborhood"]["observed"] >= 2
    assert first["fee_shocks"][0]["folds"] == first["validation_folds"]
    assert len(first["stress"]) == 2
    assert first["validation"]["return_std_pct"] >= 0
    assert "test" not in first
    assert report(tmp_path, "one") == before
    empty = review_study(tmp_path, "one", Review(min_total_trades=100000))
    assert empty["excluded"] == {"total_trades": 9} and not empty["ranking"]
    with pytest.raises(ValueError):
        Review(fee_multipliers=[-1])


def test_versioned_funding_liquidation_and_liquidity():
    times = START + (np.arange(4) - 2) * 60000
    frame = pl.DataFrame(
        dict(
            open_time=times,
            available_at=times + 60000,
            open=[100.0] * 4,
            high=[100.0] * 4,
            low=[99.0] * 4,
            close=[100.0] * 4,
            volume=[1.0, 1.0, 100.0, 100.0],
        )
    )
    events = masks("long", dict(entry=np.array([1, 0, 0, 0]), exit=np.array([0, 0, 1, 0])))
    spec = Execution(symbol="ETHUSDT", interval="1m", fee_rate=0, leverage=5, slippage_bps=0)
    stress = Stress(funding=dict(rate_bps=10), liquidity=dict(max_participation=0.1))

    def run(frame):
        return simulate(
            spec, frame, events, stress, tape=Minutes(Mock(read=Mock(return_value=frame)), frame)
        )

    result = run(frame)
    assert result["funding_paid"] == 0.01 and result["capped_entries"] == 1
    assert result["final"] == 999.99
    forced = run(frame.with_columns(low=pl.Series([100.0, 50.0, 100.0, 100.0])))
    assert forced["liquidations"] == 1 and forced["liquidation_penalties"] > 0
    assert forced["funding_paid"] == 0 and forced["final"] >= 998
    with pytest.raises(ValueError):
        Stress(margin={"version": "unsupported"})


def test_sealed_holdout_audit_and_independent_verification(tmp_path):
    eth = publish(tmp_path)
    btc = publish(tmp_path, "btc", "BTCUSDT")
    run(tmp_path, plan())
    market = ExternalMarket(dataset="btc", version=btc.version, start=START + 2500 * 60000)
    with pytest.raises(ValueError, match="Finalize"):
        verify(tmp_path, "one", market)
    assert audit(tmp_path, "one")["holdout_overlaps"] == []
    first = finalize(tmp_path, "one")
    result = verify(tmp_path, "one", market)
    assert result["trial_id"] == first["trial_id"] and result["test"]["bars"] == 100
    assert verify(tmp_path, "one", market) == result
    assert audit(tmp_path, "one")["external"] == [result]
    with pytest.raises(ValueError, match="different symbol"):
        verify(
            tmp_path, "one", ExternalMarket(dataset="eth", version=eth.version, start=market.start)
        )
    run(tmp_path, plan("two"))
    assert audit(tmp_path, "two")["holdout_overlaps"][0]["phase"] == "sealed"
    assert finalize(tmp_path, "two")["holdout_overlaps"][0]["study_id"] == "one"
    with pytest.raises(ValueError, match="overlaps"):
        verify(tmp_path, "two", market)
    run(tmp_path, plan("three", "btc"))
    assert audit(tmp_path, "three")["development_on_holdout"][0]["phase"] == "external"
    assert len(list((tmp_path / "verification").glob("*.json"))) == 1


def test_resume_reuses_only_verified_index(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing

    publish(tmp_path)
    p = plan()
    run(tmp_path, p.model_copy(update={"budget": 1}))
    with monkeypatch.context() as patch:
        patch.setattr(SearchPlan, "candidates", lambda self: pytest.fail("redundant expansion"))
        run(tmp_path, p.model_copy(update={"budget": 3}))
    store = SearchStore(tmp_path, "one")
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("UPDATE candidate_index SET payload=x'00'")
    run(tmp_path, p)
    assert report(tmp_path, "one")["completed"] == 9


def test_archive_audit_and_candidate(tmp_path):
    from quantlab.application.records import freeze, render_html
    from quantlab.infrastructure.records import ReportStore

    publish(tmp_path)
    run(tmp_path, plan().model_copy(update={"budget": 3}))
    selected = report(tmp_path, "one")["ranking"][2]
    original = freeze(tmp_path, "search", "one", channel="web", trial_id=selected["trial_id"])
    frozen = ReportStore(tmp_path).get(original["id"])
    assert frozen["data"]["completed"] == 3
    run(tmp_path, plan())
    run(tmp_path, plan("other"))
    assert audit(tmp_path, "one")["evidence"]["仅预留"] == 1
    finalize(tmp_path, "other")
    assert not audit(tmp_path, "one")["repeated_test"]
    finalize(tmp_path, "one")
    SearchStore(tmp_path, "other").path.rename(tmp_path / "removed.db")
    h = freeze(tmp_path, "search", "one", channel="cli", trial_id=selected["trial_id"])
    doc = ReportStore(tmp_path).get(h["id"])
    assert ReportStore(tmp_path).get(original["id"]) == frozen
    assert doc["data"]["completed"] == 9
    assert doc["data"]["selected"] == frozen["data"]["selected"] == selected
    assert doc["data"]["audit"]["evidence"]["已封存测试"] == 1
    html = render_html(doc)
    assert "重复测试" in html and "所选候选 · " + selected["trial_id"] in html
    assert "不能确认独立性" in html and "合成行情" in html
    with pytest.raises(LookupError):
        freeze(tmp_path, "search", "one", channel="cli", trial_id="0" * 32)


def test_target_filters(tmp_path):
    from quantlab.application.records import freeze, render_html
    from quantlab.infrastructure.records import ReportStore

    publish(tmp_path)
    entry = dict(op="gt", left=dict(indicator="close"), right=0)
    strategy = dict(entry=entry, exit={**entry, "op": "lt"})
    run(
        tmp_path,
        SearchPlan.model_validate({**plan().model_dump(), "strategy": strategy, "space": {}}),
    )
    finalize(tmp_path, "one")
    receipts = []
    for dataset, tick, step, minimum in [("btc", 0.01, 0.001, 0), ("sol", 1, 0.1, 1e9)]:
        snap = publish(tmp_path, dataset, dataset.upper() + "USDT")
        filters = dict(tick=tick, step=step, min_notional=minimum)
        target = ExternalMarket(
            dataset=dataset, version=snap.version, start=START + 2500 * 60000, filters=filters
        )
        result = verify(tmp_path, "one", target)
        assert result == verify(tmp_path, "one", target)
        assert result["cost_sources"]["filters"] == "target"
        assert result["costs"]["risk"]["filters"] == filters
        header = freeze(tmp_path, "verification", result["id"], channel="cli")
        assert "目标合约" in render_html(ReportStore(tmp_path).get(header["id"]))
        receipts.append(result)
        with pytest.raises(ValueError, match="overlaps"):
            verify(tmp_path, "one", target.model_copy(update={"filters": None}))
    assert receipts[0]["test"]["trades"] > 0
    assert receipts[1]["test"]["trades"] == 0


def test_bounds_and_proposals(tmp_path):
    from quantlab.domain.experiments import Rules
    from quantlab.domain.search import Costs

    for cls in (Rules, Costs):
        cls(fee_rate=0.05, slippage_bps=500)
        for opts in (dict(fee_rate=0.05001), dict(slippage_bps=501)):
            with pytest.raises(ValueError):
                cls(**opts)
    for interval in (1, 2, 4, 12, 24):
        with pytest.raises(ValueError):
            Stress(funding={"interval_hours": interval})
    assert (
        Stress(liquidity={"version": "prior_volume_entry.v1"}).liquidity.version
        == "minute_volume_entry.v1"
    )
    assert Stress(funding={"interval_hours": 8}).funding.interval_hours == 8
    publish(tmp_path)
    for method in ("grid", "random", "tpe"):
        p = plan(method).model_copy(update={"method": method})
        run(tmp_path, p)
        stats = SearchStore(tmp_path, method).trajectory()
        assert sum(stats["proposals"].values()) == stats["total"] == 9
        if method == "tpe":
            assert 0 < stats["proposals"]["startup"] <= 5
            assert set(stats["proposals"]) <= {
                "startup",
                "adaptive",
                "duplicate_fallback",
                "invalid_fallback",
            }
        else:
            assert stats["proposals"] == {method: 9}


def test_catalog_refresh_and_rollback(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing

    from benchmarks.p91f import seed
    from quantlab.application.records import records
    from quantlab.infrastructure import search_store

    store = seed(tmp_path, 1)
    seed(tmp_path, 2)
    first = records(tmp_path, limit=1)
    assert first["total"] == 2
    index = tmp_path / "search" / ".catalog-v1"
    assert index.is_file()
    search_store._catalog_summary.cache_clear()
    with monkeypatch.context() as m:
        m.setattr(search_store, "_summary", Mock(side_effect=AssertionError("unexpected db read")))
        assert records(tmp_path, limit=1, offset=1)["items"] != first["items"]
    index.write_bytes(b"truncated")
    assert records(tmp_path, limit=1) == first
    assert index.read_bytes() != b"truncated"
    with closing(sqlite3.connect(store.path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("UPDATE study SET final='{}'")
        db.rollback()
        assert not records(tmp_path, status="sealed")["total"]
        db.execute("UPDATE study SET final='{}'")
        db.commit()
        assert records(tmp_path, status="sealed")["total"] == 1
    search_store._catalog_summary.cache_clear()
    assert records(tmp_path, status="sealed")["total"] == 1


def test_clean_workspace_lifecycle(tmp_path, monkeypatch):
    import logging

    from quantlab.application import experiments, simulation
    from quantlab.application.records import freeze
    from quantlab.domain.experiments import Experiment
    from quantlab.domain.simulation import Simulation, Step
    from quantlab.infrastructure import settings, transfer
    from quantlab.infrastructure.exposure import unknown_sources
    from quantlab.infrastructure.store import TrialStore

    root = tmp_path / "original"
    eth = publish(root)
    btc = publish(root, "btc", "BTCUSDT")
    logger = logging.getLogger("quantlab")
    for key, value in (("handlers", []), ("propagate", False), ("level", logging.INFO)):
        monkeypatch.setattr(logger, key, value)
    settings.configure_logging(root)
    try:
        request = Experiment(
            study_id="before",
            origin="user",
            hypothesis="fixture",
            bars=500,
            market=dict(dataset="eth", version=eth.version),
        )
        assert list(experiments.run(request, TrialStore(root)))
    finally:
        for handler in logger.handlers:
            handler.close()
    run(root, plan())
    freeze(root, "search", "one", channel="web")
    finalize(root, "one")
    target = ExternalMarket(dataset="btc", version=btc.version, start=START + 2500 * 60000)
    unknown = root / "unknown.csv"
    unknown.write_text("fixture")
    with pytest.raises(ValueError, match="Unknown data"):
        verify(root, "one", target)
    unknown.rename(tmp_path / "unknown.csv")
    assert verify(root, "one", target)["cost_sources"]["filters"] == "study"
    c = Simulation(
        dataset="eth", version=eth.version, start=START + 500 * 60000, end=START + 505 * 60000
    )
    session = simulation.create(root, c)
    sid = session["id"]
    simulation.apply(
        root, sid, Step(round=0, key="test", actor="human", reason="test", risk="test", minutes=5)
    )
    assert simulation.replay(root, sid)["matched"]
    dest = tmp_path / "copy"
    proposal = transfer.plan([root], dest)
    transfer.transfer([root], dest, proposal["token"])
    assert unknown_sources(dest) == []
    assert audit(root, "one") == audit(dest, "one")
    assert simulation.replay(dest, sid)["matched"]
