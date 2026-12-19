import pytest

from quantlab.application import replay, search
from quantlab.application.workbench import compile_plan
from quantlab.data.preview import create_preview
from quantlab.domain.search import SearchPlan
from quantlab.domain.workbench import Desk
from quantlab.infrastructure.activity import Activity
from quantlab.infrastructure.mapping import MappingStore


def request(**kwargs):
    return Desk(study_id="desk", market={"dataset": "web-demo", "interval": "15m"}, **kwargs)


def test_space():
    params, stats = request(
        axes=dict(
            fast=[9, 9, 12],
            slow=[10, 20],
            signal=[9],
            stop=dict(start="0.1", stop="0.3", step="0.1"),
        )
    ).expand()
    assert stats == dict(valid=9, duplicates=6, rejected={"快线须小于慢线": 3})
    assert params["space"]["stop"] == [0.1, 0.2, 0.3]
    for step in (0, -1):
        with pytest.raises(ValueError):
            request(axes=dict(stop=dict(start=1, stop=2, step=step))).expand()
    with pytest.raises(ValueError):
        request(axes=dict(fast=[])).expand()


@pytest.mark.parametrize("preset", ["macd", "rsi", "ema", "boll", "sma", "dual", "atr"])
def test_presets(preset):
    for direction in ("long", "short", "both", "reverse"):
        d = request(preset=preset, direction=direction)
        params, _ = d.expand()
        plan = SearchPlan(
            study_id=d.study_id, origin=d.origin, hypothesis=preset, market=d.market, **params
        )
        assert len(plan.candidates()[0]) == 1


def test_desk(tmp_path):
    sample = create_preview(tmp_path)
    d = request(
        start_day="2025-01-10",
        end_day="2025-01-11",
        offset_minutes=480,
        budget=10,
        direction="reverse",
        atr=True,
        axes=dict(
            stop=[0.5, 1],
            take=[1],
            trail=[1],
            hold=[5],
            cooldown=[1],
            breakeven=[0.2],
            fast=[12, 27],
            slow=[26],
        ),
    )
    high = compile_plan(tmp_path, request(fee_pct=5, slippage_bps=500))
    assert high["plan"]["costs"]["fee_rate"] == 0.05
    for invalid in (dict(fee_pct=5.01), dict(slippage_bps=501)):
        with pytest.raises(ValueError):
            request(**invalid)
    compiled = compile_plan(tmp_path, d)
    assert compiled["window"]["bars"] == 192
    assert compiled["window"]["start"] == 1736438400000
    plan = SearchPlan.model_validate(compiled["plan"])
    assert plan.costs.fee_rate == 0.0004 and plan.market.version == sample["version"]
    assert plan.budget == len(plan.candidates()[0]) == 2
    rows = []
    search.run(tmp_path, plan, on_result=rows.append)
    assert len({r["evaluation_id"] for r in rows}) == 2
    for r in rows:
        data = replay.candidate(tmp_path, "desk", r["trial_id"], 0, "validation", 0, 1000)
        assert data["summary"] == r["folds"][0]["validation"]
        assert data["fills"]
        m = MappingStore(tmp_path).lookup(r["evaluation_id"])["context"]["market"]
        assert m["test_start"] == m["end_exclusive"] == compiled["window"]["end"]
    assert MappingStore(tmp_path).check()["status"] == "ok"
    activity = Activity(tmp_path)
    first = activity.events(activity.listing()["items"][0]["run_id"])
    assert first["items"][-1]["progress"] == dict(current=2, total=2)
    assert all(e["study_id"] == "desk" for e in first["items"])
    with pytest.raises(ValueError, match="预留"):
        search.finalize(tmp_path, "desk")
    repeat = []
    search.run(tmp_path, plan.model_copy(update={"study_id": "repeat"}), on_result=repeat.append)
    assert all(r["reused"] for r in repeat)
    different = []
    search.run(
        tmp_path,
        plan.model_copy(
            update={"study_id": "fee", "costs": plan.costs.model_copy(update={"fee_rate": 0.001})}
        ),
        on_result=different.append,
    )
    assert not any(r["reused"] for r in different)
    with pytest.raises(ValueError, match="预热"):
        compile_plan(tmp_path, request(start_day="2025-01-01", end_day="2025-01-02"))


def test_disabled_protection_shares_identity():
    from quantlab.domain.mapping import identify
    from quantlab.domain.search import Strategy

    d = request(atr=True, axes=dict(stop=[0, 1], atr_period=[10, 14]))
    params, stats = d.expand()
    plan = SearchPlan(
        study_id=d.study_id, origin=d.origin, hypothesis="atr", market=d.market, **params
    )
    assert stats["valid"] == len(plan.candidates()[0]) == 3
    assert stats["duplicates"] == 1
    for indices in plan.candidates()[0].values():
        values, strategy = plan.expand(indices)
        assert bool(values["stop"]) == bool(strategy.protection)
        restored = Strategy.model_validate_json(strategy.model_dump_json())
        assert identify(strategy, "15m") == identify(restored, "15m")


def test_joint_budget(tmp_path):
    create_preview(tmp_path)
    d = request(
        preset="macd_rsi",
        method="auto",
        budget=3,
        axes=dict(
            fast=list(range(2, 32)),
            slow=list(range(12, 42)),
            signal=list(range(2, 22)),
            period=list(range(2, 22)),
            threshold=list(range(30, 70)),
            stop=[1, 2, 3],
            take=[2, 4, 6],
        ),
    )
    compiled = compile_plan(tmp_path, d)
    plan = SearchPlan(**compiled["plan"])
    assert (
        compiled["valid"]
        == sum(i < j for i in range(2, 32) for j in range(12, 42)) * 20 * 20 * 40 * 9
    )
    first, _ = plan.candidates()
    assert len(first) == 3
    more, _ = plan.model_copy(update={"budget": 6}).candidates()
    assert len(more) == 6 and set(first) < set(more)
    for key in more:
        params, _ = plan.expand(more[key])
        assert params["fast"] < params["slow"]
    rows = []
    search.run(tmp_path, plan, on_result=rows.append)
    search.run(tmp_path, plan.model_copy(update={"budget": 6}), on_result=rows.append)
    assert len(rows) == len({r["candidate"] for r in rows}) == 6


@pytest.mark.parametrize(
    "preset, axes",
    [
        ("macd_rsi", dict(fast=[21, 9], slow=[20, 26], signal=[9, 280], threshold=[45, 55])),
        ("rsi", dict(lower=[30, 60], upper=[50, 70], short_low=[30, 60], short_high=[50, 70])),
    ],
)
def test_ranked_space_matches_exhaustive(preset, axes):
    d = request(
        preset=preset,
        direction="both",
        atr=True,
        axes=dict(**axes, stop=[0, 1], take=[2, 0], atr_period=[7, 14]),
    )
    params, stats = d.expand()
    plan = SearchPlan(
        study_id=d.study_id,
        origin=d.origin,
        hypothesis=preset,
        market=d.market,
        budget=50000,
        **params,
    )
    exhaustive, _ = plan.candidates()
    sampled, _ = plan.model_copy(update={"numeric_grid": True, "method": "random"}).candidates()
    assert stats["valid"] == len(exhaustive) == len(sampled)
    assert set(exhaustive) == set(sampled)


def test_window_guards(tmp_path):
    create_preview(tmp_path)
    d = request(axes=dict(fast=[9, 12]), folds=3, test=100)
    result = compile_plan(tmp_path, d)
    plan = SearchPlan(**result["plan"])
    assert plan.min_trades == 5 and plan.safety.leverage_cap == 3
    assert plan.split.development == 2000 and plan.split.validation == 333
    with pytest.raises(ValueError, match="上限"):
        compile_plan(tmp_path, d.model_copy(update={"leverage": 4}))
    with pytest.raises(ValueError, match="至少"):
        compile_plan(tmp_path, d.model_copy(update={"folds": 50}))


@pytest.mark.parametrize("method", ["hybrid", "evolution"])
def test_adaptive_stream_resume(method):
    from itertools import islice

    from quantlab.application.sampling import proposals

    d = request(
        preset="macd_rsi",
        method=method,
        axes=dict(
            fast=list(range(3, 20)),
            slow=list(range(20, 60)),
            signal=list(range(3, 20)),
            period=list(range(5, 20)),
        ),
    )
    params, _ = d.expand()

    def extend(records, budget):
        p = SearchPlan(
            study_id="resume",
            origin="agent",
            market=d.market,
            hypothesis="resume",
            method=method,
            budget=budget,
            **params,
        )
        candidates, _ = p.candidates()
        assert len(candidates) == budget + 63
        for k in islice(proposals(p, candidates, records), budget - len(records)):
            records.append(dict(candidate=k, train_score=int(k[:4], 16)))
        return records

    assert extend(extend([], 8), 20) == extend([], 20)
