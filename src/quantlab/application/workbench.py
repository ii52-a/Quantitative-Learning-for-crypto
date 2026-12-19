"""Compile one CLI/Web request against a fixed local market without writing studies."""

from datetime import UTC, date, datetime

from quantlab.data.bars import bounds
from quantlab.data.catalog import Snapshot
from quantlab.data.service import shift
from quantlab.domain.scoring import SafetyLimits
from quantlab.domain.search import SearchPlan
from quantlab.domain.workbench import ATR, COMMON, PRESETS, Desk

from .backtest import WARMUP


def descriptors():
    return dict(
        presets={
            k: {**v, "relations": [r.model_dump() for r in v.get("relations", [])]}
            for k, v in PRESETS.items()
        },
        common=COMMON,
        atr=ATR,
        warmup=WARMUP,
        schema=Desk.model_json_schema(),
        dependencies=dict(
            atr_period=["stop", "take"],
            zero_filter=["macd"],
            breakout=["boll"],
            outer_exit=["boll"],
            crossing=["rsi"],
        ),
        exclusive=[["start_day", "market.start"], ["risk.funding", "risk.funding_rate"]],
    )


def stamp(ms):
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d %H:%M")


def inspect_window(root, d):
    tf = d.market.interval
    snap = Snapshot(root, d.market.dataset, d.market.version)
    meta = snap.describe()
    stats = meta["intervals"].get(tf)
    if not stats or not stats["rows"]:
        raise ValueError("缺少所选周期行情，请到行情中心补齐")
    if d.market.symbol and d.market.symbol != meta["symbol"]:
        raise ValueError("交易对与快照不符")
    if bool(d.start_day) != bool(d.end_day):
        raise ValueError("请同时选择学习起止日期")
    if d.test and d.test < 30:
        raise ValueError("留出段设为 0 或至少 30 根")
    if d.market.start is not None and not 0 <= d.market.start <= 253402300799999:
        raise ValueError("无效的行情起点")
    if d.start_day:
        if d.market.start is not None:
            raise ValueError("学习日期与固定起点不能同时设置")

        def midnight(day):
            return (
                day.toordinal() - date(1970, 1, 1).toordinal()
            ) * 86400000 - d.offset_minutes * 60000

        start = midnight(d.start_day)
        end = midnight(d.end_day) + 86400000
        if end <= start or start < 0 or d.end_day.year >= 9999:
            raise ValueError("学习日期范围无效")
        if bounds(start, end - 1, tf) != (start, end):
            raise ValueError("日期与 K 线边界不齐，请切换 UTC 或缩短周期")
        if tf == "1mo":
            count = (
                (d.end_day.year - d.start_day.year) * 12 + d.end_day.month - d.start_day.month + 1
            )
        else:
            count = (end - start) // (shift(start, tf, 1) - start)
        train = count * d.train_pct // 100
        validation = count - train
    else:
        train, validation = d.train, d.validation
        count = train + validation
        start = d.market.start
        if start is None:
            start = shift(stats["last"], tf, 1 - count - d.test)
        end = shift(start, tf, count)
    if min(train, validation) < 30 or count + d.test > 1000000:
        raise ValueError("训练和验证各需至少 30 根，合计含留出不超过 100 万根")
    # Preserve the selected date range. Put leftover bars in training.
    validation, remainder = divmod(validation, d.folds)
    train += remainder
    if validation < 30:
        raise ValueError("每个滚动验证窗口至少需 30 根，请减少窗口数或增加行情")
    warm = shift(start, tf, -WARMUP)
    finish = shift(end, tf, d.test)

    def check(period, left, right, label):
        def missing(a, b):
            raise ValueError(f"{label}缺口 · {stamp(a)} 至 {stamp(b)} UTC，请补齐行情或调整区间")

        if period not in meta["intervals"]:
            missing(left, right)
        # The preview needs timestamps only. Avoid materializing millions of OHLCV rows.
        import polars as pl

        files = snap.files(period, left, right)
        if not files:
            missing(left, right)
        data = (
            pl.scan_parquet(files, hive_partitioning=False)
            .filter(pl.col("open_time").is_between(left, right, closed="left"))
            .select("open_time", "close_time", "available_at")
            .collect()
        )
        if data.is_empty():
            missing(left, right)
        if data["open_time"][0] != left:
            missing(left, data["open_time"][0])
        gap = (data["open_time"].shift(-1) != data["close_time"] + 1).arg_true()
        if len(gap):
            i = gap[0]
            missing(data["close_time"][i] + 1, data["open_time"][i + 1])
        if data["close_time"][-1] + 1 != right:
            missing(data["close_time"][-1] + 1, right)
        if (data["available_at"] != data["close_time"] + 1).any():
            raise ValueError("存在延迟发布的行情，无法逐分钟撮合")

    check(tf, warm, start, "预热")
    check(tf, start, finish, "决策 K 线")
    if tf != "1m":
        check("1m", start, finish, "1m 撮合")
    if d.risk.funding:
        d.risk.funding.check(start, finish, meta["symbol"])
    return (
        dict(
            dataset=d.market.dataset,
            interval=tf,
            symbol=meta["symbol"],
            version=snap.version,
            start=start,
        ),
        dict(train=train, validation=validation, folds=d.folds, test=d.test),
        dict(
            warmup=warm,
            start=start,
            validation=shift(start, tf, train),
            end=end,
            finish=finish,
            bars=count,
            source=meta["source"],
            synthetic=meta["synthetic"],
        ),
    )


def compile_plan(root, d: Desk):
    params, stats = d.expand()
    market, split, period = inspect_window(root, d)
    safety = d.safety or (SafetyLimits() if stats["valid"] > 1 else None)
    if safety and d.leverage > safety.leverage_cap:
        raise ValueError(
            f"当前杠杆 {d.leverage} 倍超过优化上限 {safety.leverage_cap} 倍，请降低杠杆"
        )
    plan = SearchPlan(
        study_id=d.study_id,
        origin=d.origin,
        market=market,
        split=split,
        **params,
        costs=dict(
            risk=d.risk,
            fee_rate=float(d.fee_pct / 100),
            leverage=d.leverage,
            slippage_bps=d.slippage_bps,
        ),
        method=d.method,
        scoring=d.scoring,
        safety=safety,
        min_trades=5 if safety and "min_trades" not in d.model_fields_set else d.min_trades,
        drawdown_weight=d.drawdown_weight,
        budget=min(d.budget, stats["valid"]),
        seed=d.seed,
        hypothesis=PRESETS[d.preset]["name"]
        + " · "
        + dict(long="仅多", short="仅空", both="双向", reverse="反手")[d.direction],
    )
    plan.costs.risk.check(plan.costs)
    from .sampling import selection
    from .scoring import formula

    return dict(
        plan=plan.model_dump(mode="json"),
        window=period,
        sampler=selection(plan, stats["valid"]),
        formula=formula(plan),
        **stats,
    )
