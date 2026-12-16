"""Generate editable entry/exit branches for exploratory research."""

from quantlab.domain.search import SearchPlan


def periods(text):
    if ":" not in text:
        return list(dict.fromkeys(map(int, text.split(","))))
    start, stop, step = map(int, text.split(":"))
    if not 2 <= start <= stop <= 299 or step < 1:
        raise ValueError("Expected inclusive START:STOP:STEP within 2..299")
    return list(range(start, stop + 1, step))


def branch(indicator, n, entry):
    price = {"indicator": "close"}
    op = "cross_up" if entry else "cross_down"
    if indicator == "ema":
        return dict(op=op, left=price, right=dict(indicator="ema", period=n))
    if indicator == "macd":
        line = dict(indicator="macd_hist", macd=dict(fast=n, slow=2 * n + 2, signal=9))
        return dict(op=op, left=line, right=0)
    if indicator == "rsi":
        return dict(op=op, left=dict(indicator="rsi", period=n), right=30 if entry else 70)
    if indicator == "bb":
        return dict(
            op=op, left=price, right=dict(indicator="bb_lower" if entry else "bb_upper", period=n)
        )
    if indicator == "atr":
        return dict(
            op=op, left=dict(indicator="atr", period=n), right=dict(indicator="atr", period=2 * n)
        )
    raise ValueError("Expected ema, macd, rsi, bb or atr")


def generate(study, dataset, symbol, interval, confirm, indicators, lengths, method, budget, seed):
    space = {
        key: [branch(name, n, entry) for name in indicators for n in lengths]
        for key, entry in [("buy", True), ("sell", False)]
    }
    filters = [
        dict(
            op="gt",
            left=dict(indicator="close", interval=tf),
            right=dict(indicator="ema", interval=tf, period=20),
        )
        for tf in confirm
    ]
    entry = {"op": "all", "rules": ["$buy", *filters]} if filters else "$buy"
    plan = SearchPlan(
        study_id=study,
        origin="agent",
        hypothesis="Compare independent signal and exit families under fixed costs",
        market=dict(dataset=dataset, symbol=symbol, interval=interval),
        strategy=dict(entry=entry, exit="$sell"),
        space=space,
        method=method,
        budget=budget,
        seed=seed,
    )
    plan.candidates()
    return plan
