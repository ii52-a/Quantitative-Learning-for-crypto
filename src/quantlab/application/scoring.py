"""Scores are computed from development data only. No inferred infinities."""

from math import isfinite, sqrt
from statistics import mean

import numpy as np

from quantlab.domain.scoring import Scoring

LABELS = dict(
    return_pct="净收益率 %",
    max_drawdown_pct="最大回撤 %",
    payoff="盈亏比",
    profit_factor="利润因子",
    sharpe="夏普比率",
    risk_return="风险收益比",
    trades="交易数",
    win_rate="胜率 %",
)


def analytics(initial, equity, pnls, interval):
    """One close-to-close observation per decision bar, including initial cash."""
    values = np.asarray(equity, dtype=float)
    gains = [p for p in pnls if p > 0]
    losses = [-p for p in pnls if p < 0]
    payoff = factor = sharpe = None
    missing = {}
    if not gains or not losses:
        missing["payoff"] = "无成交" if not pnls else "无盈利交易" if not gains else "无亏损交易"
    else:
        payoff = mean(gains) / mean(losses)
    if losses:
        factor = sum(gains) / sum(losses)
    else:
        missing["profit_factor"] = "无亏损交易" if pnls else "无成交"
    if interval == "1mo":
        periods = 12
    else:
        periods = 365 * 1440 / (int(interval[:-1]) * dict(m=1, h=60, d=1440, w=10080)[interval[-1]])
    previous = np.r_[initial, values[:-1]]
    if len(values) < 2:
        missing["sharpe"] = "数据不足"
    elif np.any(previous <= 0):
        missing["sharpe"] = "期初权益非正"
    else:
        returns = values / previous - 1
        deviation = float(np.std(returns, ddof=1))
        if deviation <= 1e-12:
            missing["sharpe"] = "零波动"
        else:
            sharpe = round(float(np.mean(returns)) * sqrt(periods) / deviation, 10)
    return dict(
        sharpe=sharpe,
        payoff=payoff,
        profit_factor=factor,
        missing=missing,
        interval=interval,
        periods_per_year=periods,
        risk_free=0,
    )


def weights(plan):
    cfg = plan.scoring or Scoring()
    if cfg.objective == "custom":
        return dict(sorted(cfg.weights.items()))
    if cfg.objective == "composite":
        return dict(return_pct=1, max_drawdown_pct=-plan.drawdown_weight)
    return {cfg.objective: 1}


def formula(plan):
    if plan.scoring and plan.scoring.objective == "sharpe":
        return "夏普比率（逐根权益收益均值 ÷ 样本标准差 × 年化平方根，无风险利率 0）"
    if plan.scoring and plan.scoring.objective == "payoff":
        return "平均净盈利 ÷ 平均净亏损绝对值"
    if plan.scoring and plan.scoring.objective == "risk_return":
        return "净收益率 ÷ 最大回撤"
    return " + ".join(f"{w:g} × {LABELS[k]}" for k, w in weights(plan).items()).replace("+ -", "− ")


def grade(plan, summary, validation):
    extra = summary.get("analytics") or {}
    missing = dict(extra.get("missing", {}))
    data = {k: summary.get(k, extra.get(k)) for k in LABELS}
    dd = summary["max_drawdown_pct"]
    if dd:
        data["risk_return"] = summary["return_pct"] / abs(dd)
    else:
        missing["risk_return"] = "零回撤"
    if not summary["trades"]:
        data["win_rate"] = None
        missing["win_rate"] = "无成交"
    for k, v in data.items():
        if v is None:
            missing.setdefault(k, "旧记录缺少指标")
    failures = []
    gap = 0.0
    if plan.safety:
        checks = [
            ("交易数", summary["trades"], plan.min_trades, "<"),
            ("杠杆", plan.costs.leverage, plan.safety.leverage_cap, ">"),
            ("最大回撤 %", dd, plan.safety.drawdown_pct, ">"),
        ]
        for label, value, limit, op in checks:
            if value < limit if op == "<" else value > limit:
                failures.append(f"{label} {value:g} {op} {limit:g}")
                gap += abs(value - limit) / max(limit, 1)
        status = summary["isolated"]["status"]
        if status != "completed":
            failures.append("强平" if status == "liquidated" else "风控停止")
            gap += 1
        if failures:
            return dict(
                score=None,
                metrics=data,
                missing=missing,
                contributions={},
                reasons=failures,
                distance=gap,
            )
    parts = {k: None if data[k] is None else w * data[k] for k, w in weights(plan).items()}
    score = None if None in parts.values() else sum(parts.values())
    reasons = []
    distance = 0.0
    if score is None or not isfinite(score):
        score = None
        reasons.extend(f"{LABELS[k]}未定义（{missing[k]}）" for k, v in parts.items() if v is None)
        if not reasons:
            reasons.append("分数超出范围")
        distance += 1
    if validation:
        if summary["trades"] < plan.min_trades:
            reasons.append(f"交易数 {summary['trades']} < {plan.min_trades}")
            distance += (plan.min_trades - summary["trades"]) / plan.min_trades
        for k, bounds in (plan.scoring or Scoring()).limits.items():
            v = data[k]
            if v is None:
                reasons.append(f"{LABELS[k]}未定义（{missing[k]}）")
                distance += 1
                continue
            for limit, op in ((bounds.low, "<"), (bounds.high, ">")):
                if limit is not None and (v < limit if op == "<" else v > limit):
                    reasons.append(f"{LABELS[k]} {v:.6g} {op} {limit:g}")
                    distance += abs(limit - v) / max(abs(limit), 1)
    return dict(
        score=score,
        metrics=data,
        missing=missing,
        contributions=parts,
        reasons=list(dict.fromkeys(reasons)),
        distance=distance,
    )


def score_folds(plan, folds):
    train = grade(plan, folds[0]["train"], False)
    grades = [grade(plan, f["validation"], True) for f in folds]
    reasons = []
    distance = 0
    for i, (fold, g) in enumerate(zip(folds, grades, strict=True), 1):
        if plan.safety:
            training = train if i == 1 else grade(plan, fold["train"], False)
            reasons.extend(f"第 {i} 折训练{r}" for r in training["reasons"])
            distance += training["distance"]
        for name, m in () if plan.safety else fold.items():
            status = m["isolated"]["status"]
            if status != "completed":
                reasons.append(
                    f"第 {i} 折{'训练' if name == 'train' else '验证'}{'强平' if status == 'liquidated' else '风控停止'}"
                )
                distance += 1
        reasons.extend(f"第 {i} 折验证{r}" for r in g["reasons"])
        distance += g["distance"]
    scores = [g["score"] for g in grades]
    return dict(
        folds=folds,
        train_score=train["score"],
        validation_scores=grades,
        score=mean(scores) if None not in scores and not (plan.safety and reasons) else None,
        eligible=not reasons,
        exclusions=reasons,
        distance=distance,
    )
