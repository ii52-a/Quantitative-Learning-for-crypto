"""Public parameter descriptors and deterministic workbench expansion."""

from datetime import date
from decimal import Decimal
from math import prod
from typing import Literal

from pydantic import Field

from .experiments import Direction, IsolatedRisk, Model, Origin, StudyId
from .large_space import blocks
from .market import MarketInput
from .scope import Range
from .scoring import Method, SafetyLimits, Scoring
from .search import Relation


def axis(label, default, low=2, high=299, step=1, values=None, unit="根"):
    return dict(
        label=label,
        default=default,
        min=low,
        max=high,
        step=step,
        type="integer" if step == 1 else "number",
        values=values or [default],
        unit=unit,
    )


def threshold(label, default=0):
    return axis(label, default, -1e9, 1e9, 0.01, unit="价格")


COMMON = {
    "stop": axis("止损", 0, 0, 99.99, 0.1, unit="%"),
    "take": axis("止盈", 0, 0, 99.99, 0.1, unit="%"),
    "trail": axis("移动止损", 0, 0, 99.99, 0.1, unit="%"),
    "breakeven": axis("保本触发", 0, 0, 99.99, 0.1, unit="%"),
    "hold": axis("最长持仓", 0, 0, 1000000),
    "cooldown": axis("平仓冷却", 0, 0, 1000000),
}
PRESETS = {
    "macd": dict(
        name="MACD 金叉死叉",
        axes={
            "fast": axis("快线", 12, values=[6, 9, 12, 15]),
            "slow": axis("慢线", 26, 3, 299, values=[20, 26, 32]),
            "signal": axis("信号线", 9, values=[6, 9]),
            "buy": threshold("上穿阈值"),
            "sell": threshold("下穿阈值"),
        },
        relations=[
            Relation(left="fast", right="slow"),
            Relation(left="slow", right="signal", sum_limit=301),
        ],
    ),
    "ema": dict(
        name="EMA 趋势跟踪",
        axes={
            "entry": axis("入场周期", 9, values=[6, 9, 12, 15, 18]),
            "exit": axis("离场周期", 12, values=[9, 12, 15, 18]),
        },
    ),
    "rsi": dict(
        name="RSI 超卖反弹",
        axes={
            "period": axis("周期", 14),
            "lower": axis("低位", 30, 0, 100, 0.1, [20, 25, 30, 35], "点"),
            "upper": axis("高位", 70, 0, 100, 0.1, [60, 65, 70, 75], "点"),
            "short_low": axis("空头平仓", 30, 0, 100, 0.1, unit="点"),
            "short_high": axis("空头入场", 70, 0, 100, 0.1, unit="点"),
        },
        relations=[
            Relation(left="lower", right="upper"),
            Relation(left="short_low", right="short_high"),
        ],
    ),
    "boll": dict(
        name="布林带",
        axes={
            "period": axis("周期", 20, values=list(range(10, 34, 2))),
            "down": axis("下轨倍数", 2, 0.01, 100, 0.1, unit="σ"),
            "up": axis("上轨倍数", 2, 0.01, 100, 0.1, unit="σ"),
        },
    ),
    "sma": dict(name="SMA 简单均线", axes={"period": axis("周期", 20, values=[10, 15, 20, 30])}),
    "dual": dict(
        name="双均线交叉",
        axes={
            "fast": axis("快线", 9, values=[6, 9, 12]),
            "slow": axis("慢线", 26, values=[20, 26, 32]),
        },
        relations=[Relation(left="fast", right="slow")],
    ),
    "atr": dict(
        name="ATR 通道突破",
        axes={
            "period": axis("均线周期", 20, values=[10, 20, 30]),
            "volatility": axis("ATR 周期", 14),
            "width": axis("通道倍数", 2, 0.01, 100, 0.1, [1, 1.5, 2], "× ATR"),
        },
    ),
}
PRESETS["macd_rsi"] = dict(
    name="MACD + RSI 趋势确认",
    axes={
        **{k: PRESETS["macd"]["axes"][k] for k in ("fast", "slow", "signal")},
        "period": axis("RSI 周期", 14, values=[7, 14, 21]),
        "threshold": axis("RSI 分界", 50, 0, 100, 0.1, [45, 50, 55], "点"),
    },
    relations=PRESETS["macd"]["relations"],
)
ATR = axis("ATR 周期", 14)


class Desk(Model):
    study_id: StudyId
    market: MarketInput
    origin: Origin = "user"
    preset: Literal["macd", "ema", "rsi", "boll", "sma", "dual", "atr", "macd_rsi"] = "macd"
    direction: Direction = "long"
    axes: dict[str, list[Decimal] | Range] = Field(default_factory=dict, max_length=32)
    method: Method = "grid"
    safety: SafetyLimits | None = Field(None, exclude_if=lambda v: v is None)
    scoring: Scoring | None = Field(None, exclude_if=lambda v: v is None)
    min_trades: int = Field(1, ge=0, le=1000000)
    drawdown_weight: float = Field(1, ge=0, le=10000)
    budget: int = Field(1, ge=1, le=50000)
    seed: int = Field(42, ge=0, le=2**32 - 1)
    start_day: date | None = None
    end_day: date | None = None
    offset_minutes: int = Field(0, ge=-720, le=840)
    train: int = Field(1000, ge=30, le=1000000)
    validation: int = Field(1000, ge=30, le=1000000)
    folds: int = Field(1, ge=1, le=100)
    train_pct: int = Field(70, ge=1, le=99)
    test: int = Field(0, ge=0, le=1000000)
    fee_pct: Decimal = Field(Decimal("0.04"), ge=0, le=5)
    leverage: int = Field(1, ge=1, le=125)
    slippage_bps: float = Field(2, ge=0, le=500)
    risk: IsolatedRisk = IsolatedRisk()
    zero_filter: bool = False
    crossing: bool = True
    breakout: bool = False
    outer_exit: bool = False
    atr: bool = False

    def expand(self):
        if (
            (self.zero_filter and self.preset != "macd")
            or ((self.breakout or self.outer_exit) and self.preset != "boll")
            or (not self.crossing and self.preset != "rsi")
        ):
            raise ValueError("所选策略与过滤或穿越方式不匹配")
        preset = PRESETS[self.preset]
        fields = {**preset["axes"], **COMMON}
        if self.atr:
            fields["atr_period"] = ATR
        if self.axes.keys() - fields.keys():
            raise ValueError("未知策略参数")
        space = {}
        raw = 1

        def ref(k):
            nonlocal raw
            if k in space:
                return "$" + k
            desc = fields[k]
            values = self.axes.get(k, [desc["default"]])
            if isinstance(values, Range):
                if values.start > values.stop:
                    raise ValueError(f"{desc['label']} 最小值不能大于最大值")
                if desc["type"] == "integer" and any(
                    x != int(x) for x in (values.start, values.stop, values.step)
                ):
                    raise ValueError(f"{desc['label']} 需使用整数范围和步长")
                values = values.values()
            raw *= len(values)
            if not values or len(values) > 50000:
                raise ValueError("单个参数须为 1 至 50,000 组")
            if any(
                not desc["min"] <= v <= desc["max"] or (desc["type"] == "integer" and v != int(v))
                for v in values
            ):
                raise ValueError(
                    f"{desc['label']} 需在 {desc['min']} 至 {desc['max']} 之间，周期必须为整数"
                )
            space[k] = list(dict.fromkeys(int(v) if v == int(v) else float(v) for v in values))
            return "$" + k

        def rule(op, left, right):
            return dict(op=op, left=left, right=right)

        close = dict(indicator="close")

        def side(short):
            up, down = ("cross_down", "cross_up") if short else ("cross_up", "cross_down")
            gt, lt = ("lt", "gt") if short else ("gt", "lt")
            if self.preset in ("macd", "macd_rsi"):
                params = {k: ref(k) for k in ("fast", "slow", "signal")}
                hist = dict(indicator="macd_hist", macd=params)

                def level(k):
                    return ref(k) if k in self.axes and self.axes[k] != [0] else 0

                entry = rule(up, hist, level("sell" if short else "buy"))
                if self.preset == "macd_rsi":
                    line = dict(indicator="rsi", period=ref("period"))
                    entry = dict(op="all", rules=[entry, rule(gt, line, ref("threshold"))])
                if self.zero_filter:
                    entry = dict(
                        op="all", rules=[entry, rule(gt, dict(indicator="macd", macd=params), 0)]
                    )
                return entry, rule(down, hist, level("buy" if short else "sell"))
            if self.preset == "ema":
                return (
                    rule(
                        up, close, dict(indicator="ema", period=ref("exit" if short else "entry"))
                    ),
                    rule(
                        down, close, dict(indicator="ema", period=ref("entry" if short else "exit"))
                    ),
                )
            if self.preset == "dual":
                fast = dict(indicator="ema", period=ref("fast"))
                slow = dict(indicator="ema", period=ref("slow"))
                return rule(up, fast, slow), rule(down, fast, slow)
            period = ref("period")
            if self.preset == "sma":
                mean = dict(
                    indicator="factor",
                    expression=dict(op="rolling_mean", args=[close], window=period),
                )
                return rule(up, close, mean), rule(down, close, mean)
            if self.preset == "atr":
                mean = dict(indicator="ema", period=period)
                width = dict(
                    op="mul", args=[dict(indicator="atr", period=ref("volatility")), ref("width")]
                )
                edge = dict(
                    indicator="factor",
                    expression=dict(op="sub" if short else "add", args=[mean, width]),
                )
                return rule(up, close, edge), rule(down, close, mean)
            if self.preset == "rsi":
                line = dict(indicator="rsi", period=period)
                return (
                    rule(
                        up if self.crossing else lt, line, ref("short_high" if short else "lower")
                    ),
                    rule(up if self.crossing else gt, line, ref("short_low" if short else "upper")),
                )

            def band(upper):
                return dict(
                    indicator="bb_upper" if upper else "bb_lower",
                    period=period,
                    deviations=ref("up" if upper else "down"),
                )

            upper = self.breakout != short
            target = (
                band(not upper) if self.outer_exit else dict(indicator="bb_middle", period=period)
            )
            return rule(up, close, band(upper)), rule(down if self.breakout else up, close, target)

        strategy = dict(direction=self.direction)
        if self.direction != "short":
            strategy["entry"], strategy["exit"] = side(False)
        if self.direction != "long":
            strategy["short_entry"], strategy["short_exit"] = side(True)
        protection = {k: ref(k) for k in COMMON if k in self.axes and self.axes[k] != [0]}
        if self.atr:
            if not ("stop" in protection or "take" in protection):
                raise ValueError("ATR 模式需要设置止损或止盈倍数")
            protection["atr_period"] = ref("atr_period")
        if protection:
            strategy["protection"] = protection
        inactive = self.axes.keys() - space.keys()
        if any(self.axes[k] != [fields[k]["default"]] for k in inactive):
            raise ValueError(
                "当前方向或模式未使用 " + ", ".join(fields[k]["label"] for k in sorted(inactive))
            )
        relations = [r for r in preset.get("relations", []) if r.left in space and r.right in space]
        count = prod(map(len, space.values()))
        _, valid, reasons, dormant = blocks(space, relations)
        large = count > 50000
        if large and self.method not in ("auto", "random", "grid", "hybrid", "evolution"):
            raise ValueError("超过 5 万组请使用自动、随机、网格、进化或全局探索后细化")
        return dict(
            **({"numeric_grid": True} if large else {}),
            strategy=strategy,
            space=space,
            relations=relations,
        ), dict(valid=valid, duplicates=raw - count + dormant, rejected=reasons)
