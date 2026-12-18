"""P8.4 execution, search, fill, and replay use the same pinned minute market."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from quantlab.application import atlas, coverage, fill, fill_planning, replay, search, simulation
from quantlab.application.directional import Minutes, execute, settings
from quantlab.application.experiments import run
from quantlab.application.robustness import review_study
from quantlab.application.verification import verify
from quantlab.data.bars import MINUTE
from quantlab.data.catalog import Snapshot, ingest
from quantlab.data.sources import sample
from quantlab.domain.experiments import Experiment
from quantlab.domain.mapping import ISOLATED_ENGINE, describe
from quantlab.domain.robustness import ExternalMarket, Review
from quantlab.domain.scope import Scope
from quantlab.domain.search import SearchPlan, Strategy
from quantlab.domain.simulation import Step
from quantlab.infrastructure.exposure import save_external
from quantlab.infrastructure.fills import FillStore
from quantlab.infrastructure.mapping import MappingStore
from quantlab.infrastructure.store import TrialStore

T = 1735689600000
UP = dict(op="cross_up", left=dict(indicator="close"), right=dict(indicator="ema", period=8))
DOWN = {**UP, "op": "cross_down"}
MODES = ["long", "short", "both", "reverse"]


def publish(root, name="demo", symbol="ETHUSDT"):
    ingest(root, name, symbol, "sample", sample(4800, T), periods=["5m", "15m"], synthetic=True)
    return Snapshot(root, name)


def plan(**kwargs):
    return SearchPlan.model_validate(
        {
            **dict(
                study_id="directions",
                origin="agent",
                hypothesis="parity",
                market=dict(dataset="demo", interval="5m"),
                strategy=dict(entry=UP, exit=DOWN, direction="$d"),
                costs=dict(leverage=2, risk=dict(funding_rate=0.0001)),
                min_trades=0,
                split=dict(train=101, validation=50, folds=1, test=30),
                space=dict(d=MODES),
            ),
            **kwargs,
        }
    )


def minute_market(root, values, *, start=T, volume=None, high=None, low=None):
    close = [100.0, 100.0, 100.0, *map(float, values)]
    n = len(close)
    data = pl.DataFrame(
        dict(
            open_time=start + np.arange(-3, n - 3) * MINUTE,
            open=close,
            close=close,
            high=close if high is None else [100.0] * 3 + high,
            low=close if low is None else [100.0] * 3 + low,
            volume=[1000.0] * 3 + volume if volume else [1000.0] * n,
        )
    )
    ingest(root, "x", "ETHUSDT", "sample", data, synthetic=True)
    snap = Snapshot(root, "x")
    frame = snap.read("1m", start)
    return snap, frame, Minutes(snap, frame)


def execution(**opts):
    return search.Execution(
        **{
            "symbol": "ETHUSDT",
            "interval": "1m",
            "leverage": 1,
            "fee_rate": 0.0,
            "slippage_bps": 0.0,
            "risk": {"allocation": 0.5},
            **opts,
        }
    )


def events(n, mode, *signals):
    result = np.zeros((n, 5), dtype=np.int8)
    result[:, 4] = MODES.index(mode)
    for i, *columns in signals:
        result[i, columns] = 1
    return result


def test_short_funding_and_next_open(tmp_path):
    _, frame, tape = minute_market(tmp_path, [110, 100, 95, 90], start=T - 2 * MINUTE)
    trace = {}
    summary = execute(
        execution(risk=dict(allocation=0.55, funding_rate=0.001)),
        frame,
        events(4, "short", (0, 2), (2, 3), (3, 2)),
        tape=tape,
        trace=trace,
    )
    (trade,) = trace["trades"]
    assert trade["side"] == "short" and trade["open"] == 100 and trade["close"] == 90
    assert trade["qty"] == pytest.approx(5)
    assert summary.isolated.funding_paid == -0.475
    assert summary.net_pnl == 50.475 and not summary.forced_exit
    assert summary.isolated.short_net == summary.net_pnl


@pytest.mark.parametrize("mode,entry_index", [("reverse", 2), ("both", 3)])
def test_reverse_or_wait(tmp_path, mode, entry_index):
    _, frame, tape = minute_market(tmp_path, [100] * 5)
    trace = {}
    summary = execute(
        execution(fee_rate=0.001, slippage_bps=2),
        frame,
        events(5, mode, (0, 0), (1, 1, 2)),
        with_metrics=True,
        tape=tape,
        trace=trace,
    )
    first, second = trace["trades"]
    assert first["side"] == "long" and second["side"] == "short"
    assert second["open_time"] == T + entry_index * MINUTE
    assert first["close_time"] == T + 2 * MINUTE
    assert summary.fees == pytest.approx(sum(f["fee"] for f in trace["fills"]), abs=1e-6)
    assert summary.net_pnl == pytest.approx(sum(t["pnl"] for t in trace["trades"]), abs=2e-6)
    assert summary.isolated.fills == 4 and summary.forced_exit
    assert summary.trades == 2 and summary.lose == 2
    assert summary.analytics["profit_factor"] == 0 and summary.analytics["payoff"] is None


def test_ambiguous_entry_and_partial_reverse(tmp_path):
    _, frame, tape = minute_market(tmp_path, [100] * 4, volume=[1000, 1000, 10, 1000])
    assert execute(execution(), frame, events(4, "both", (0, 0, 2)), tape=tape).trades == 0
    result = execute(execution(), frame, events(4, "reverse", (0, 0), (1, 2)), tape=tape)
    assert result.isolated.long_trades == 1 and result.isolated.short_trades == 0
    assert result.isolated.capped_orders == 1 and result.isolated.fills == 3
    result = execute(execution(), frame, events(4, "both", (0, 0), (1, 1, 2), (2, 3)), tape=tape)
    assert result.isolated.short_trades == 0


@pytest.mark.parametrize("side,price", [(0, 70.0), (2, 130.0)])
def test_intrabar_liquidation_and_risk_stop(tmp_path, side, price):
    _, frame, tape = minute_market(
        tmp_path,
        [100] * 5,
        high=[100.0, max(price, 100.0), 100.0, 100.0, 100.0],
        low=[100.0, min(price, 100.0), 100.0, 100.0, 100.0],
    )
    e = events(5, "reverse", (0, side), (2, 2 - side))
    result = execute(execution(leverage=10), frame, e, tape=tape)
    assert result.isolated.liquidations == 1 and result.isolated.liquidation_penalties > 0
    assert result.trades == 1 and result.final >= 500
    limited = execution(leverage=10, risk=dict(max_drawdown=0.05))
    result = execute(limited, frame, e, tape=tape)
    assert result.isolated.status == "risk_stop" and result.isolated.liquidations == 0


def test_simulation_journal_exact_fill_parity(tmp_path):
    snap, frame, tape = minute_market(tmp_path, [100, 101, 102, 99, 98], start=T - 2 * MINUTE)
    spec = execution(
        fee_rate=0.0004, slippage_bps=2, risk=dict(funding_rate=0.0001, allocation=0.5)
    )
    trace = {}
    result = execute(spec, frame, events(5, "reverse", (0, 0), (1, 2)), tape=tape, trace=trace)
    c = settings(spec, frame).model_copy(
        update=dict(dataset="x", version=snap.version, window=2, warmup=3)
    )
    s = simulation.create(tmp_path, c)
    fills = []
    for i in range(5):
        actions = []
        size = 0.5 * s["account"]["equity"] / (1 + spec.fee_rate) / s["price"]
        if i == 1:
            actions = [dict(op="order", side="buy", qty=size)]
        if i == 2:
            actions = [dict(op="reverse", qty=size)]
        req = Step(
            round=i,
            key=f"k{i}",
            actor="human",
            reason="alignment",
            risk="isolated",
            minutes=1,
            actions=actions,
        )
        s = simulation.apply(tmp_path, s["id"], req)
        fills.extend(f for f in s["events"] if f["event"] == "fill")
    assert fills == trace["fills"]
    assert round(s["cash"], 6) == result.final
    assert round(s["metrics"]["funding"], 6) == result.isolated.funding_paid
    assert simulation.replay(tmp_path, s["id"])["matched"]


@pytest.mark.parametrize("mode", MODES)
def test_fast_and_full_minute_paths(tmp_path, mode):
    snap = publish(tmp_path)
    frame = snap.read("15m")
    tape = Minutes(snap, frame)
    rng = np.random.default_rng(12)
    e = events(len(frame), mode)
    e[:, 0:4] = rng.random((len(frame), 4)) < 0.1
    spec = execution(interval="15m", leverage=3, risk=dict(funding_rate=0.0005))
    a, b = {}, {}
    assert execute(spec, frame, e, tape=tape, trace=a) == execute(
        spec, frame, e, tape=tape, fast=False, trace=b
    )
    assert a["fills"] == b["fills"] and a["trades"] == b["trades"]
    np.testing.assert_array_equal(a["equity"], b["equity"])
    np.testing.assert_array_equal(a["drawdown"], b["drawdown"])


def test_four_direction_scope_fill_resume_search_and_replay(tmp_path):
    publish(tmp_path)
    p = plan()
    spec = coverage.prepare(tmp_path, Scope(plan=p))
    view = coverage.preview(tmp_path, spec)
    assert view["gaps"] == 4 and view["signature_bytes"] == 4 * 76
    assert view["engine"] == ISOLATED_ENGINE and len(view["families"]) == 4
    with FillStore(tmp_path).session() as store:
        saved = store.save(spec, view)
    assert fill_planning.advise(tmp_path, saved, "estimate")["signature_bytes"] == 304
    first = fill.fill(tmp_path, saved, max_new=1, workers=1, request_key="dirs")
    assert first["added"] == 1
    assert fill.resume(tmp_path, first["run_id"], max_new=4)["added"] == 4
    assert coverage.preview(tmp_path, spec)["mapped"] == 4
    search.run(tmp_path, p, actor="agent")
    rows = search.report(tmp_path, p.study_id)["ranking"]
    assert len(rows) == 4 and all(r["reused"] for r in rows)
    assert MappingStore(tmp_path).check()["counts"]["signals"] == 4
    for row in rows:
        mode = row["params"]["d"]
        result = replay.candidate(tmp_path, p.study_id, row["trial_id"], 0, "validation", 0, 50)
        assert result["summary"]["isolated"]["direction"] == mode
        (item,) = atlas.browse(tmp_path, "evaluations", atlas.Filters(direction=mode))["items"]
        details = atlas.detail(tmp_path, item["evaluation_id"])
        fork = SearchPlan.model_validate(details["plan"])
        _, strategy = fork.expand({})
        assert (
            describe(fork, details["context"]["market"], strategy, 300).evaluation_id
            == row["evaluation_id"]
        )
    assert review_study(tmp_path, p.study_id, Review(min_total_trades=0, stress={}))["ranking"]
    assert search.finalize(tmp_path, p.study_id)["test"]["isolated"]
    other = publish(tmp_path, "btc", "BTCUSDT")
    target = ExternalMarket(dataset="btc", version=other.version, start=T + 2000 * MINUTE)
    assert verify(tmp_path, p.study_id, target)["test"]["isolated"]


def test_missing_minutes_blocks_preview(tmp_path):
    snap = publish(tmp_path)
    data = snap.read("5m")
    ingest(tmp_path, "five", "ETHUSDT", "sample", data, base="5m", synthetic=True)
    p = plan(market=dict(dataset="five", interval="5m"))
    view = coverage.preview(tmp_path, coverage.prepare(tmp_path, Scope(plan=p)))
    assert view["blocked"] == 4 and view["reasons"]["missing_minutes"] == 4


def test_short_only_and_asymmetric_conditions():
    with pytest.raises(ValueError):
        Strategy(entry=UP, exit=DOWN, direction="reverse", short_entry=UP)
    with pytest.raises(ValueError):
        plan(
            strategy=dict(entry=UP, exit=DOWN, direction="$d"), space=dict(d=["short", None])
        ).candidates()
    short = {**DOWN, "left": dict(indicator="close", interval="1h")}
    strategy = Strategy(short_entry=short, short_exit=UP, direction="short")
    assert strategy.periods("5m") == {"1h"}
    p = plan(strategy=dict(entry=UP, exit=DOWN, short_entry=short, short_exit=UP, direction="$d"))
    assert p.candidates()[1] == ["1h"]
    assert p.expand({"d": 0})[1].periods("5m") == set()


@pytest.mark.parametrize("mode", MODES)
def test_macd_experiment_replay(tmp_path, mode):
    publish(tmp_path)
    request = Experiment(
        study_id="test",
        hypothesis="test",
        origin="agent",
        market=dict(dataset="demo"),
        bars=600,
        confirm=["5m"],
        strategy="macd." + mode,
        risk=dict(allocation=0.4),
    )
    (trial,) = run(request, TrialStore(tmp_path), actor="agent")
    assert trial.scenario.execution == "isolated_minute_v2"
    result = replay.experiment(tmp_path, trial.trial_id, 0, 600)
    assert result["summary"]["isolated"]["direction"] == mode
    if mode in ("long", "short"):
        assert all(t["side"] == mode for t in result["trades"])


def test_inactive_axes_do_not_consume_budget():
    raw = yaml.safe_load(Path("configs/p8-directional.yaml").read_text())
    p = SearchPlan.model_validate(raw)
    index, _ = p.candidates()
    assert len(index) == 12
    for indices in index.values():
        params, strategy = p.expand(indices)
        assert ("short_span" in params) == (strategy.direction != "long")
        assert ("long_span" in params) == (strategy.direction != "short")
    raw["strategy"]["direction"] = "short"
    del raw["space"]["direction"]
    fixed = SearchPlan.model_validate(raw)
    assert len(fixed.candidates()[0]) == 2


def test_short_rule_warmup_protects_only_active_families(tmp_path):
    publish(tmp_path)
    short = {**DOWN, "left": dict(indicator="close", interval="5m")}
    p = plan(
        market=dict(dataset="demo", interval="1m"),
        strategy=dict(entry=UP, exit=DOWN, short_entry=short, short_exit=UP, direction="$d"),
    )
    spec = coverage.prepare(tmp_path, Scope(plan=p))
    start = coverage.preview(tmp_path, spec)["examples"][0]["start_ms"]
    save_external(
        tmp_path,
        dict(
            id="independent",
            study_id="other",
            market=dict(
                symbol="ETHUSDT",
                dataset="other",
                start=start - 600 * MINUTE,
                end_exclusive=start - 580 * MINUTE,
            ),
        ),
    )
    view = coverage.preview(tmp_path, spec)
    assert view["protected"] == 3 and view["gaps"] == 1


def test_rejected_reversal_leaves_no_pending_order(tmp_path):
    snap, frame, _ = minute_market(tmp_path, [100, 100, 10, 10])
    config = settings(execution(), frame).model_copy(
        update=dict(dataset="x", version=snap.version, window=2, warmup=3)
    )
    s = simulation.create(tmp_path, config)
    for i, actions in enumerate(
        [[dict(op="order", side="buy", qty=1)], [dict(op="reverse", qty=20)], []]
    ):
        s = simulation.apply(
            tmp_path,
            s["id"],
            Step(
                round=i,
                key=f"k{i}",
                actor="human",
                reason="reversal",
                risk="margin",
                minutes=1,
                actions=actions,
            ),
        )
        if i:
            assert s["qty"] == 0 and not s["orders"]
            assert s["metrics"]["rejections"] == 1


def test_p85_history_replay_and_import(tmp_path):
    from quantlab.infrastructure import transfer

    root = tmp_path / "original"
    snap, frame, tape = minute_market(root, [100] * 4, start=T - 2 * MINUTE)
    spec = execution(
        risk=dict(
            allocation=0.5,
            funding=dict(
                source="fixture", symbol="ETHUSDT", points=[dict(at=T, rate=0.001, mark=110)]
            ),
            filters=dict(tick=0.01, step=0.1, min_notional=10),
        )
    )
    signals = events(4, "long", (0, 0))
    summary = execute(spec, frame, signals, tape=tape)
    assert summary == execute(spec, frame, signals, tape=tape, fast=False)
    assert summary.isolated.funding_paid == 0.55 and summary.trades == 1
    c = settings(spec, frame).model_copy(
        update=dict(dataset="x", version=snap.version, window=2, warmup=3)
    )
    s = simulation.create(root, c)
    assert "funding" not in s["config"]
    for i in range(4):
        s = simulation.apply(
            root,
            s["id"],
            Step(
                round=i,
                key=f"m{i}",
                actor="human",
                reason="test",
                risk="test",
                minutes=1,
                actions=[dict(op="order", side="buy", qty=5)] if i == 1 else [],
            ),
        )
    assert round(s["cash"], 6) == summary.final
    original = simulation.replay(root, s["id"])
    target = tmp_path / "target"
    plan = transfer.plan([root], target)
    assert plan["sources"][0]["exposures"][0][1] == "simulation"
    transfer.transfer([root], target, plan["token"])
    assert simulation.replay(target, s["id"]) == original
    assert transfer.verify(target)["token"] == plan["token"]


def test_workspace_preserves_mapping_and_ranking(tmp_path):
    from quantlab.infrastructure import transfer

    source = tmp_path / "source"
    target = tmp_path / "target"
    publish(source)
    p = plan()
    search.run(source, p, actor="agent")
    before = search.report(source, p.study_id)["ranking"]
    proposal = transfer.plan([source], target)
    receipt = transfer.transfer([source], target, proposal["token"])
    assert receipt["databases"]["mapping.sqlite3"]["evaluations"]["rows"] == 4
    assert search.report(target, p.study_id)["ranking"] == before
    assert MappingStore(target).check()["counts"]["signals"] == 4


def test_history_identity_and_independent_symbol(tmp_path):
    publish(tmp_path)

    def rates(symbol, rate):
        return dict(
            source="fixture",
            symbol=symbol,
            points=[dict(at=T + i * 480 * MINUTE, mark=100, rate=rate) for i in range(11)],
        )

    p = plan(costs=dict(risk=dict(funding=rates("ETHUSDT", 0.001))))
    search.run(tmp_path, p, actor="agent")
    search.finalize(tmp_path, p.study_id)
    other = publish(tmp_path, "btc", "BTCUSDT")
    args = dict(dataset="btc", version=other.version, start=T + 2000 * MINUTE)
    with pytest.raises(ValueError, match="target symbol"):
        verify(tmp_path, p.study_id, ExternalMarket(**args))
    verified = verify(tmp_path, p.study_id, ExternalMarket(**args, funding=rates("BTCUSDT", 0.002)))
    assert verified["costs"]["risk"]["funding"]["symbol"] == "BTCUSDT"
    assert "funding" not in verified["market"]
    changed = plan(costs=dict(risk=dict(funding=rates("ETHUSDT", 0.003))))
    assert (
        coverage.preview(tmp_path, coverage.prepare(tmp_path, Scope(plan=changed)))["mapped"] == 0
    )


@pytest.mark.parametrize("side,signal,price", [("long", 0, 99), ("short", 2, 101)])
def test_protection_same_minute_partial_fill(tmp_path, side, signal, price):
    from quantlab.domain.search import Protection

    _, frame, tape = minute_market(
        tmp_path,
        [100] * 4,
        high=[100.0, 103.0, 100.0, 100.0],
        low=[100.0, 97.0, 100.0, 100.0],
        volume=[1000.0, 10.0, 1000.0, 1000.0],
    )
    traces = []
    for fast in (True, False):
        trace = {}
        execute(
            execution(),
            frame,
            events(4, side, (0, signal), (1, signal)),
            tape=tape,
            trace=trace,
            fast=fast,
            protection=Protection(stop=1, take=2, cooldown=1),
        )
        traces.append(trace)
        (trade,) = trace["trades"]
        assert trade["close_type"] == "stop" and trade["close"] == price
        assert trade["qty"] == 1
    assert traces[0]["fills"] == traces[1]["fills"]
    np.testing.assert_array_equal(traces[0]["equity"], traces[1]["equity"])


def test_protection_gap_and_reverse(tmp_path):
    from quantlab.domain.search import Protection

    _, frame, tape = minute_market(tmp_path, [100, 100, 100, 110])
    trace = {}
    execute(
        execution(),
        frame,
        events(4, "reverse", (0, 0), (1, 2)),
        tape=tape,
        trace=trace,
        protection=Protection(stop=1),
    )
    assert [(r["side"], r["close"]) for r in trace["trades"]] == [("long", 100), ("short", 110)]
    assert trace["trades"][1]["close_type"] == "stop"


def test_volume_timing_sensitivity(tmp_path):
    results = []
    for i, volume in enumerate(([10.0, 1000.0, 1000.0, 1000.0], [1000.0, 10.0, 1000.0, 1000.0])):
        _, frame, tape = minute_market(tmp_path / str(i), [100, 100, 110, 110], volume=volume)
        trace = {}
        summary = execute(
            execution(), frame, events(4, "long", (0, 0), (2, 1)), tape=tape, trace=trace
        )
        results.append((trace["trades"][0]["qty"], summary.net_pnl))
    assert results == [(5, 50), (1, 10)]
