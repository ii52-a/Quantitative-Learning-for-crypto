"""Read-only traces using the exact pinned evaluator and execution path."""

from quantlab.domain.experiments import Experiment, MarketScenario
from quantlab.domain.search import Factor, Group, SearchPlan, Series
from quantlab.infrastructure.search_store import SearchStore
from quantlab.infrastructure.store import TrialStore

from .backtest import WARMUP, prepare_batch
from .directional import execute
from .search import Evaluator, load


def pack(trace, summary, expected, offset, limit):
    if summary.model_dump() != expected:
        raise ValueError("Replay mismatch: recorded metrics differ from the pinned run")
    frame = trace["frame"]
    if offset >= len(frame):
        raise ValueError("Replay offset outside the selected segment")
    page = slice(offset, offset + limit)
    chunk = frame[page]
    first = chunk["open_time"][0]
    last = chunk["close_time"][-1]
    return dict(
        warmup=WARMUP,
        summary=summary.model_dump(),
        offset=offset,
        times=chunk["open_time"].to_list(),
        close=chunk["close"].to_list(),
        events=trace["events"][page].tolist(),
        equity=trace["equity"][page].tolist(),
        drawdown=trace["drawdown"][page].tolist(),
        conditions={key: values[page].tolist() for key, values in trace["conditions"].items()},
        fills=[e for e in trace.get("fills", []) if first <= e["minute"] <= last],
        trades=[t for t in trace["trades"] if t["open_time"] <= last and t["close_time"] >= first],
    )


def candidate(root, study, trial_id, fold, segment, offset, limit, *, overview=False):
    meta, rows, _ = load(SearchStore(root, study), trial_id=trial_id)
    if not rows:
        raise LookupError("Unknown candidate")
    row = rows[0]
    plan = SearchPlan.model_validate(meta["plan"])
    if not 0 <= fold < plan.split.folds or segment not in ("train", "validation"):
        raise ValueError("Choose a training or validation fold")
    a, b, c = list(plan.split.windows())[fold]
    region = slice(a, b) if segment == "train" else slice(b, c)
    _, strategy = plan.expand(row["indices"])
    evaluator = Evaluator(root, plan, meta["market"])
    events = evaluator.signals.events(strategy)
    trace = {"conditions": {}}

    def collect(node, label):
        if isinstance(node, Group):
            for i, child in enumerate(node.rules):
                collect(child, f"{label}.{i + 1}")
        else:
            tf = node.left.interval or evaluator.spec.interval
            right = node.right
            rhs = (
                f"{right.interval or evaluator.spec.interval} {right.indicator}"
                if isinstance(right, (Series, Factor))
                else str(right)
            )
            trace["conditions"][f"{label} {tf} {node.left.indicator} {node.op} {rhs}"] = (
                evaluator.signals.evaluate(node)[1:][region]
            )

    labels = dict(entry="多头入场", exit="多头退出", short_entry="空头入场", short_exit="空头退出")
    for k, node in strategy.active():
        collect(node, labels[k])
    summary = execute(
        evaluator.spec,
        evaluator.frame[region],
        events[region],
        trace=trace,
        with_metrics="analytics" in row["folds"][fold][segment],
        tape=evaluator.tape,
        protection=strategy.protection,
    )
    if overview:
        if summary.model_dump() != row["folds"][fold][segment]:
            raise ValueError("Replay mismatch")
        import numpy as np

        frame = trace["frame"]
        samples = np.linspace(0, len(frame) - 1, min(len(frame), 1200), dtype=int)
        times = frame["open_time"].to_numpy()
        initial = plan.costs.initial_usdt
        benchmark = initial * frame["close"].to_numpy()[samples] / frame["open"][0]
        counts = {}
        for fill in trace["fills"]:
            index = max(0, int(np.searchsorted(times[samples], fill["minute"], side="right")) - 1)
            key = (index, fill["reason"] == "entry")
            counts[key] = counts.get(key, 0) + 1
        return dict(
            times=times[samples].tolist(),
            bars=len(frame),
            end=frame["available_at"][-1],
            benchmark=benchmark.tolist(),
            equity=trace["equity"][samples].tolist(),
            drawdown=trace["drawdown"][samples].tolist(),
            fills=[dict(index=i, entry=e, count=n) for (i, e), n in counts.items()],
        )
    return dict(
        strategy=strategy.model_dump(exclude_none=True),
        **pack(trace, summary, row["folds"][fold][segment], offset, limit),
    )


def experiment(root, trial_id, offset, limit):
    trial = TrialStore(root).get(trial_id)
    spec = trial.scenario
    if trial.status != "completed" or not isinstance(spec, MarketScenario):
        raise ValueError("Only completed market experiments can be replayed")
    request = Experiment(
        study_id=trial.study_id,
        origin=trial.origin,
        hypothesis=trial.hypothesis,
        bars=spec.bars,
        strategy=spec.strategy,
        risk=spec.risk,
        leverage=spec.leverage,
        slippage_bps=spec.slippage_bps,
        fee_rate=spec.fee_rate,
        confirm=spec.confirm,
        mode=spec.mode,
        candidates=(spec.params,),
        market=dict(
            dataset=spec.dataset,
            version=spec.dataset_version,
            start=spec.start,
            interval=spec.interval,
            symbol=spec.symbol,
        ),
    )
    run, market = prepare_batch(root, request)
    if any(getattr(spec, key) != value for key, value in market.items()):
        raise ValueError("Replay snapshot differs from the recorded scenario")
    trace = {}
    summary = run(spec, trace=trace)
    return pack(trace, summary, trial.summary.model_dump(), offset, limit)


def refill(root, study, trial_id):
    """Independently replay indexed and single-point rules against one development pin."""
    from statistics import mean, pstdev
    from uuid import uuid4

    from quantlab.domain.mapping import describe
    from quantlab.domain.search import digest

    meta, rows, _ = load(SearchStore(root, study), trial_id=trial_id)
    if not rows:
        raise LookupError("研究中没有该候选")
    row = rows[0]
    original = SearchPlan.model_validate(meta["plan"])
    market = meta["market"]
    params, rules = original.expand(row["indices"])
    if (
        params != row["params"]
        or describe(original, market, rules, WARMUP).evaluation_id != row["evaluation_id"]
    ):
        raise ValueError("候选与原始研究不一致")
    fixed = SearchPlan.model_validate(
        {
            **original.model_dump(),
            "study_id": "single-" + uuid4().hex,
            "market": {k: market[k] for k in ("dataset", "symbol", "interval", "version", "start")},
            "method": "grid",
            "budget": 1,
            "numeric_grid": False,
            "space": {k: [v[row["indices"][k]]] for k, v in original.space.items()},
        }
    )
    candidates, _ = fixed.candidates()
    _, selected = fixed.expand(candidates[next(iter(candidates))])
    if rules != selected:
        raise ValueError("回填规则变化，已停止复算")

    fee_returns = []

    def traces(plan, strategy):
        evaluator = Evaluator(root, plan, market)
        events = evaluator.signals.events(strategy)
        for i, (a, b, c) in enumerate(plan.split.windows()):
            for segment, region in (("train", slice(a, b)), ("validation", slice(b, c))):
                trace = {}
                expected = row["folds"][i][segment]
                actual = execute(
                    evaluator.spec,
                    evaluator.frame[region],
                    events[region],
                    trace=trace,
                    tape=evaluator.tape,
                    protection=strategy.protection,
                    with_metrics="analytics" in expected,
                ).model_dump()
                if plan is fixed and segment == "validation" and 0 < plan.costs.fee_rate <= 0.025:
                    stressed = evaluator.spec.model_copy(
                        update={"fee_rate": plan.costs.fee_rate * 2}
                    )
                    fee_returns.append(
                        execute(
                            stressed,
                            evaluator.frame[region],
                            events[region],
                            tape=evaluator.tape,
                            protection=strategy.protection,
                        ).return_pct
                    )
                if actual != expected:
                    raise ValueError(f"第 {i + 1} 折 {segment} 汇总与原记录不一致")
                yield dict(
                    fold=i + 1,
                    segment=segment,
                    fills=len(trace["fills"]),
                    fingerprint=digest(trace["fills"]),
                )

    reference = list(traces(original, rules))
    if reference != list(traces(fixed, selected)):
        raise ValueError("回填后的逐笔成交与原候选回放不一致")
    returns = [fold["validation"]["return_pct"] for fold in row["folds"]]
    adjacent = []
    for indices, score in SearchStore(root, study).eligible_points():
        if (
            indices.keys() == row["indices"].keys()
            and sum(abs(i - row["indices"][k]) for k, i in indices.items()) == 1
        ):
            adjacent.append(score)
    return dict(
        stability=dict(
            worst=min(returns),
            mean=mean(returns),
            deviation=pstdev(returns),
            double_fee=mean(fee_returns) if fee_returns else None,
            neighbors=len(adjacent),
            neighbor_mean=mean(adjacent) if adjacent else None,
        ),
        plan=fixed.model_dump(mode="json"),
        trial_id=trial_id,
        segments=reference,
        fills=sum(s["fills"] for s in reference),
        eligible=row["eligible"],
    )
