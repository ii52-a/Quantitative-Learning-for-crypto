"""Development-only sensitivity report. No changes to the P4 selection rule."""

from collections import Counter
from itertools import groupby
from statistics import mean, pstdev

from quantlab.domain.search import SearchPlan
from quantlab.infrastructure.search_store import SearchStore

from .directional import execute
from .search import Evaluator, load
from .stress import simulate


def statistics(row, review, min_trades=None):
    valid = [f["validation"] for f in row["folds"]]
    returns = [m["return_pct"] for m in valid]
    trades = sum(m["trades"] for m in valid)
    worst = min(returns)
    reasons = []
    if any(m["isolated"]["status"] != "completed" for f in row["folds"] for m in f.values()):
        reasons.append("risk_termination")
    elif not row["eligible"]:
        below = min_trades is None or any(m["trades"] < min_trades for m in valid)
        reasons.append("per_fold_trades" if below else "ranking_constraints")
    if trades < review.min_total_trades:
        reasons.append("total_trades")
    if review.worst_fold_floor_pct is not None and worst < review.worst_fold_floor_pct:
        reasons.append("worst_fold")
    deviation = pstdev(returns)
    return dict(
        trial_id=row["trial_id"],
        candidate=row["candidate"],
        indices=row["indices"],
        active=sorted(row["params"]),
        exclusions=reasons,
        validation=dict(
            score=row["score"],
            mean_return_pct=mean(returns),
            worst_return_pct=worst,
            return_std_pct=deviation,
            max_drawdown_pct=max(m["max_drawdown_pct"] for m in valid),
            total_trades=trades,
            robust_score=None
            if row["score"] is None
            else row["score"] - review.stability_weight * deviation,
        ),
    )


def frontier(rows):
    """3 objectives in O(n log n). Tied points do not dominate one another."""

    def objectives(row):
        v = row["validation"]
        return -v["mean_return_pct"], -v["worst_return_pct"], v["max_drawdown_pct"]

    ordered = sorted(rows, key=objectives)
    ranks = {v: i for i, v in enumerate(sorted({objectives(r)[1] for r in rows}), 1)}
    tree = [float("inf")] * (1 + len(ranks))
    for (_, worst, risk), group in groupby(ordered, key=objectives):
        idx = ranks[worst]
        best = float("inf")
        while idx:
            best = min(best, tree[idx])
            idx -= idx & -idx
        for row in group:
            row["pareto"] = best > risk
        idx = ranks[worst]
        while idx < len(tree):
            tree[idx] = min(tree[idx], risk)
            idx += idx & -idx


def neighbors(leader, rows):
    names = leader["active"]
    adjacent = []
    for other in rows:
        if other["active"] != names:
            continue
        distance = sum(abs(other["indices"][key] - leader["indices"][key]) for key in names)
        if distance == 1:
            adjacent.append(other["validation"]["score"])
    return dict(
        observed=len(adjacent),
        mean_score=mean(adjacent) if adjacent else None,
        worst_score=min(adjacent, default=None),
    )


def review_study(root, study, review):
    store = SearchStore(root, study)
    meta, _, _ = load(store, ranked=True, limit=0)
    plan = SearchPlan.model_validate(meta["plan"])
    if any(m * plan.costs.fee_rate > 0.05 for m in review.fee_multipliers):
        raise ValueError("Stressed fee rate must not exceed 5%")
    eligible = []
    excluded = Counter()
    for start in range(0, meta["completed"], 200):
        for row in load(store, offset=start, limit=min(meta["completed"] - start, 200))[1]:
            stats = statistics(row, review, plan.min_trades)
            if stats["exclusions"]:
                excluded.update(stats["exclusions"])
            else:
                eligible.append(stats)
    frontier(eligible)
    eligible.sort(key=lambda r: (not r["pareto"], -r["validation"]["robust_score"], r["candidate"]))
    leaders = eligible[: review.limit]
    if leaders:
        evaluator = Evaluator(root, plan, meta["market"])
    for leader in leaders:
        leader["neighborhood"] = neighbors(leader, eligible)
        params, strategy = plan.expand(leader["indices"])
        events = evaluator.signals.events(strategy)
        row = load(store, trial_id=leader["trial_id"])[1][0]
        leader.update(
            params=params,
            training=[f["train"] for f in row["folds"]],
            validation_folds=[f["validation"] for f in row["folds"]],
            fee_shocks=[],
        )
        for multiplier in review.fee_multipliers:
            spec = evaluator.spec.model_copy(update={"fee_rate": plan.costs.fee_rate * multiplier})
            folds = [
                execute(
                    spec,
                    evaluator.frame[b:c],
                    events[b:c],
                    with_metrics=True,
                    tape=evaluator.tape,
                    protection=strategy.protection,
                ).model_dump()
                for _, b, c in plan.split.windows()
            ]
            avg = mean(f["return_pct"] for f in folds)
            leader["fee_shocks"].append(
                dict(
                    multiplier=multiplier,
                    fee_rate=spec.fee_rate,
                    folds=folds,
                    mean_return_pct=avg,
                    delta_pct_points=avg - leader["validation"]["mean_return_pct"],
                )
            )
        if review.stress:
            leader["stress"] = [
                simulate(
                    evaluator.spec,
                    evaluator.frame[b:c],
                    events[b:c],
                    review.stress,
                    tape=evaluator.tape,
                    protection=strategy.protection,
                )
                for _, b, c in plan.split.windows()
            ]
    return dict(
        study_id=study,
        market=meta["market"],
        plan_id=meta["plan_id"],
        costs=plan.costs.model_dump(),
        split=plan.split.model_dump(),
        config=review.model_dump(mode="json"),
        completed=meta["completed"],
        eligible=len(eligible),
        excluded=dict(excluded),
        pareto_count=sum(r["pareto"] for r in eligible),
        ranking=leaders,
    )
