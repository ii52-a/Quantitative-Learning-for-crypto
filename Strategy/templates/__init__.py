"""
策略模板实现

包含多种主流交易策略
"""

import pandas as pd
from collections import deque
from typing import Any

from Strategy.base import (
    BaseStrategy,
    StrategyContext,
    StrategyResult,
    Signal,
    Bar,
    StrategyParameter,
)
from Strategy.indicators import MACD, RSI, BollingerBands, MovingAverage, ATR
from core.constants import SignalType, PositionSide


class MACDStrategy(BaseStrategy):
    """MACD趋势跟踪策略（支持双向交易）

    策略逻辑：
    做多模式：
    1. HIST从负变正（金叉）-> 开多
    2. HIST从正变负（死叉）-> 平多

    做空模式：
    1. HIST从正变负（死叉）-> 开空
    2. HIST从负变正（金叉）-> 平空

    双向模式：
    1. 金叉 -> 开多/平空
    2. 死叉 -> 开空/平多

    适用场景：趋势行情
    风险等级：中等
    """

    name = "MACDStrategy"
    display_name = "MACD趋势策略"
    description = "基于MACD指标的趋势跟踪策略，支持做多/做空/双向交易"
    strategy_type = "trend_following"
    risk_level = "medium"

    parameters = [
        StrategyParameter(
            name="trade_mode",
            display_name="交易模式",
            description="交易方向：long_only=仅做多, short_only=仅做空, both=双向",
            value_type=str,
            default_value="long_only",
            options=["long_only", "short_only", "both"],
        ),
        StrategyParameter(
            name="hist_filter",
            display_name="HIST过滤",
            description="MACD柱状图过滤阈值",
            value_type=float,
            default_value=0.0,
            min_value=0.0,
            max_value=10.0,
        ),
        StrategyParameter(
            name="fast_period",
            display_name="快线周期",
            description="MACD快线EMA周期",
            value_type=int,
            default_value=12,
            min_value=5,
            max_value=50,
        ),
        StrategyParameter(
            name="slow_period",
            display_name="慢线周期",
            description="MACD慢线EMA周期",
            value_type=int,
            default_value=26,
            min_value=10,
            max_value=100,
        ),
        StrategyParameter(
            name="signal_period",
            display_name="信号线周期",
            description="MACD信号线周期",
            value_type=int,
            default_value=9,
            min_value=3,
            max_value=20,
        ),
    ]

    def __init__(self, params: dict[str, Any] | None = None):
        super().__init__(params)
        self._macd: MACD | None = None
        self._prices: list[float] = []
        self._prev_hist: float | None = None

    def initialize(self, context: StrategyContext) -> None:
        self._macd = MACD(
            fast_period=self._params.get("fast_period", 12),
            slow_period=self._params.get("slow_period", 26),
            signal_period=self._params.get("signal_period", 9),
        )
        self._prices = []
        self._prev_hist = None
        self._initialized = True

    def on_bar(self, bar: Bar, context: StrategyContext) -> StrategyResult:
        self._prices.append(bar.close)

        min_data = self._params.get("slow_period", 26) + self._params.get("signal_period", 9) + 5

        if len(self._prices) < min_data:
            return StrategyResult(log=f"数据收集中: {len(self._prices)}/{min_data}")

        prices = pd.Series(self._prices[-200:])
        macd_line, signal_line, hist = self._macd.calculate(prices)

        curr_hist = float(hist.iloc[-1])
        curr_macd = float(macd_line.iloc[-1])
        curr_signal = float(signal_line.iloc[-1])

        signal = None
        hist_filter = self._params.get("hist_filter", 0.0)
        trade_mode = self._params.get("trade_mode", "long_only")

        if self._prev_hist is not None:
            golden_cross = self._prev_hist <= 0 and curr_hist > 0
            death_cross = self._prev_hist >= 0 and curr_hist < 0

            has_long = context.position.side == PositionSide.LONG
            has_short = context.position.side == PositionSide.SHORT
            has_position = context.has_position

            if trade_mode == "long_only":
                if golden_cross and abs(curr_hist) > hist_filter and not has_position:
                    signal = Signal(
                        type=SignalType.OPEN_LONG,
                        price=bar.close,
                        reason=f"MACD金叉做多 (HIST: {self._prev_hist:.4f} -> {curr_hist:.4f})",
                    )
                elif death_cross and has_long:
                    signal = Signal(
                        type=SignalType.CLOSE_LONG,
                        price=bar.close,
                        reason=f"MACD死叉平多 (HIST: {self._prev_hist:.4f} -> {curr_hist:.4f})",
                    )

            elif trade_mode == "short_only":
                if death_cross and abs(curr_hist) > hist_filter and not has_position:
                    signal = Signal(
                        type=SignalType.OPEN_SHORT,
                        price=bar.close,
                        reason=f"MACD死叉做空 (HIST: {self._prev_hist:.4f} -> {curr_hist:.4f})",
                    )
                elif golden_cross and has_short:
                    signal = Signal(
                        type=SignalType.CLOSE_SHORT,
                        price=bar.close,
                        reason=f"MACD金叉平空 (HIST: {self._prev_hist:.4f} -> {curr_hist:.4f})",
                    )

            elif trade_mode == "both":
                if golden_cross and abs(curr_hist) > hist_filter:
                    if has_short:
                        signal = Signal(
                            type=SignalType.CLOSE_SHORT,
                            price=bar.close,
                            reason=f"MACD金叉平空 (HIST: {self._prev_hist:.4f} -> {curr_hist:.4f})",
                        )
                        self._pending_open_long = True
                    elif not has_position:
                        signal = Signal(
                            type=SignalType.OPEN_LONG,
                            price=bar.close,
                            reason=f"MACD金叉做多 (HIST: {self._prev_hist:.4f} -> {curr_hist:.4f})",
                        )

                elif death_cross and abs(curr_hist) > hist_filter:
                    if has_long:
                        signal = Signal(
                            type=SignalType.CLOSE_LONG,
                            price=bar.close,
                            reason=f"MACD死叉平多 (HIST: {self._prev_hist:.4f} -> {curr_hist:.4f})",
                        )
                        self._pending_open_short = True
                    elif not has_position:
                        signal = Signal(
                            type=SignalType.OPEN_SHORT,
                            price=bar.close,
                            reason=f"MACD死叉做空 (HIST: {self._prev_hist:.4f} -> {curr_hist:.4f})",
                        )

                if not has_position:
                    if getattr(self, "_pending_open_long", False):
                        signal = Signal(
                            type=SignalType.OPEN_LONG,
                            price=bar.close,
                            reason=f"MACD金叉做多 (延迟)",
                        )
                        self._pending_open_long = False
                    elif getattr(self, "_pending_open_short", False):
                        signal = Signal(
                            type=SignalType.OPEN_SHORT,
                            price=bar.close,
                            reason=f"MACD死叉做空 (延迟)",
                        )
                        self._pending_open_short = False

        self._prev_hist = curr_hist

        return StrategyResult(
            signal=signal,
            indicators={
                "macd": curr_macd,
                "signal": curr_signal,
                "hist": curr_hist,
            },
            log=f"MACD={curr_macd:.2f}, Signal={curr_signal:.2f}, HIST={curr_hist:.4f}",
        )

    def get_required_data_count(self) -> int:
        return self._params.get("slow_period", 26) + self._params.get("signal_period", 9) + 10


class OrderFlowWoolStrategy(BaseStrategy):
    """订单流-薅羊毛策略 v2.0

    核心逻辑：
    1. 自动选择涨幅榜前N的交易对
    2. 在上涨超买区不断小额分批做空
    3. 动量越强则加仓价差越小（贴得更紧）
    4. 将成本价尽可能逼近涨幅局部最高点
    5. 回调盈利立刻平仓薅羊毛
    """

    name = "OrderFlowWoolStrategy"
    display_name = "订单流-薅羊毛策略"
    description = "涨幅榜自动选币，动态价差加仓做空，捕捉暴涨后的回撤薅羊毛"
    strategy_type = "order_flow"
    risk_level = "high"

    parameters = [
        # 选币参数
        StrategyParameter(
            name="auto_select_symbol",
            display_name="自动选币",
            description="自动选择涨幅榜前N的币种",
            value_type=bool,
            default_value=True,
        ),
        StrategyParameter(
            name="top_gainers_count",
            display_name="涨幅榜前N",
            description="从涨幅榜前N名中选择",
            value_type=int,
            default_value=10,
            min_value=3,
            max_value=30,
        ),
        StrategyParameter(
            name="min_gain_pct",
            display_name="最低涨幅%",
            description="最低涨幅要求",
            value_type=float,
            default_value=3.0,
            min_value=1.0,
            max_value=20.0,
        ),
        # 开仓参数
        StrategyParameter(
            name="initial_position_pct",
            display_name="初始仓位%",
            description="首次开仓比例",
            value_type=float,
            default_value=5.0,
            min_value=1.0,
            max_value=20.0,
        ),
        StrategyParameter(
            name="overbought_rsi",
            display_name="超买RSI阈值",
            description="RSI超过此值视为超买",
            value_type=float,
            default_value=70.0,
            min_value=60.0,
            max_value=90.0,
        ),
        StrategyParameter(
            name="momentum_bars",
            display_name="动量K线数",
            description="动量判断窗口",
            value_type=int,
            default_value=3,
            min_value=2,
            max_value=10,
        ),
        StrategyParameter(
            name="min_momentum_pct",
            display_name="最低动量%",
            description="最低动量要求才开仓",
            value_type=float,
            default_value=0.5,
            min_value=0.1,
            max_value=5.0,
        ),
        # 加仓参数（动态价差）
        StrategyParameter(
            name="base_price_gap_pct",
            display_name="基础加仓价差%",
            description="价格上涨此比例后加仓",
            value_type=float,
            default_value=0.5,
            min_value=0.1,
            max_value=2.0,
        ),
        StrategyParameter(
            name="gap_shrink_factor",
            display_name="价差收缩系数",
            description="动量越强价差越小(贴得更紧)",
            value_type=float,
            default_value=0.5,
            min_value=0.1,
            max_value=1.0,
        ),
        StrategyParameter(
            name="add_position_pct",
            display_name="加仓比例%",
            description="每次加仓比例",
            value_type=float,
            default_value=3.0,
            min_value=1.0,
            max_value=15.0,
        ),
        StrategyParameter(
            name="add_position_growth",
            display_name="加仓递增系数",
            description="每次加仓比例递增",
            value_type=float,
            default_value=1.2,
            min_value=1.0,
            max_value=2.0,
        ),
        StrategyParameter(
            name="max_add_count",
            display_name="最大加仓次数",
            description="单次持仓最大加仓次数",
            value_type=int,
            default_value=8,
            min_value=1,
            max_value=20,
        ),
        # 止盈参数
        StrategyParameter(
            name="take_profit_pct",
            display_name="止盈%",
            description="盈利达到此比例平仓",
            value_type=float,
            default_value=1.5,
            min_value=0.3,
            max_value=10.0,
        ),
        StrategyParameter(
            name="trailing_enable_pct",
            display_name="追踪启动%",
            description="盈利达到此比例启动追踪",
            value_type=float,
            default_value=2.0,
            min_value=0.5,
            max_value=10.0,
        ),
        StrategyParameter(
            name="trailing_callback_pct",
            display_name="追踪回调%",
            description="从最高盈利回调此比例平仓",
            value_type=float,
            default_value=0.5,
            min_value=0.1,
            max_value=5.0,
        ),
        # 止损参数
        StrategyParameter(
            name="hard_stop_loss_pct",
            display_name="硬止损%",
            description="最大亏损比例",
            value_type=float,
            default_value=5.0,
            min_value=1.0,
            max_value=15.0,
        ),
        # 其他参数
        StrategyParameter(
            name="cooldown_bars",
            display_name="平仓冷却K线",
            description="平仓后等待K线数",
            value_type=int,
            default_value=2,
            min_value=0,
            max_value=10,
        ),
    ]

    def __init__(self, params: dict[str, Any] | None = None):
        super().__init__(params)
        self._closes: deque[float] = deque(maxlen=720)
        self._volumes: deque[float] = deque(maxlen=720)
        self._peak_price: float = 0.0
        self._lowest_price: float = 0.0
        self._last_add_price: float = 0.0
        self._add_count: int = 0
        self._cooldown_left: int = 0
        self._max_profit_pct: float = 0.0
        self._rsi = RSI(period=14)
        self._pending_orders: list[dict] = []

    def initialize(self, context: StrategyContext) -> None:
        self._closes.clear()
        self._volumes.clear()
        self._peak_price = 0.0
        self._lowest_price = 0.0
        self._last_add_price = 0.0
        self._add_count = 0
        self._cooldown_left = 0
        self._max_profit_pct = 0.0
        self._pending_orders = []

    def on_bar(self, bar: Bar, context: StrategyContext) -> StrategyResult:
        self._closes.append(bar.close)
        self._volumes.append(bar.volume)

        momentum_bars = int(self._params.get("momentum_bars", 3))
        if len(self._closes) < max(30, momentum_bars + 2):
            return StrategyResult(log="数据不足")

        # 获取参数
        overbought_rsi = float(self._params.get("overbought_rsi", 70.0))
        initial_position_pct = float(self._params.get("initial_position_pct", 5.0)) / 100
        min_momentum_pct = float(self._params.get("min_momentum_pct", 0.5))
        base_gap_pct = float(self._params.get("base_price_gap_pct", 0.5))
        gap_shrink = float(self._params.get("gap_shrink_factor", 0.5))
        add_position_pct = float(self._params.get("add_position_pct", 3.0)) / 100
        add_growth = float(self._params.get("add_position_growth", 1.2))
        max_add_count = int(self._params.get("max_add_count", 8))
        take_profit_pct = float(self._params.get("take_profit_pct", 1.5))
        trailing_enable_pct = float(self._params.get("trailing_enable_pct", 2.0))
        trailing_callback_pct = float(self._params.get("trailing_callback_pct", 0.5))
        hard_stop_loss_pct = float(self._params.get("hard_stop_loss_pct", 5.0))
        cooldown_bars = int(self._params.get("cooldown_bars", 2))

        # 计算指标
        closes_window = list(self._closes)
        recent = closes_window[-(momentum_bars + 1) :]
        momentum_pct = max(0.0, (recent[-1] - recent[0]) / recent[0] * 100)
        recent_closes = closes_window[-momentum_bars:]
        consecutive_up = all(
            recent_closes[i] > recent_closes[i - 1] for i in range(1, len(recent_closes))
        )

        rsi_value = float(self._rsi.calculate(pd.Series(closes_window[-60:])).iloc[-1])
        in_overbought = rsi_value >= overbought_rsi

        signal = None
        indicators = {
            "momentum_pct": momentum_pct,
            "rsi": rsi_value,
            "peak_price": self._peak_price,
            "lowest_price": self._lowest_price,
            "add_count": self._add_count,
            "max_profit_pct": self._max_profit_pct,
        }

        if not context.has_position:
            if self._cooldown_left > 0:
                self._cooldown_left -= 1
                return StrategyResult(
                    signal=None,
                    indicators=indicators,
                    log=f"冷却中({self._cooldown_left}), RSI={rsi_value:.1f}",
                )

            # 开仓条件：连续上涨 + 超买 + 动量足够
            if consecutive_up and in_overbought and momentum_pct >= min_momentum_pct:
                signal = Signal(
                    type=SignalType.OPEN_SHORT,
                    price=bar.close,
                    reason=f"薅羊毛开仓: RSI={rsi_value:.1f} 动量={momentum_pct:.2f}%",
                    extra={"position_pct": initial_position_pct},
                )
                self._peak_price = bar.close
                self._lowest_price = bar.close
                self._last_add_price = bar.close
                self._add_count = 0
                self._max_profit_pct = 0.0
                self._pending_orders = []

                # 生成挂单计划
                self._generate_pending_orders(
                    bar.close,
                    momentum_pct,
                    base_gap_pct,
                    gap_shrink,
                    add_position_pct,
                    add_growth,
                    max_add_count,
                )

        elif context.position.side == PositionSide.SHORT:
            # 更新价格跟踪
            self._peak_price = max(self._peak_price, bar.close)
            self._lowest_price = (
                min(self._lowest_price, bar.close) if self._lowest_price > 0 else bar.close
            )

            # 计算当前盈亏
            entry_price = context.position.entry_price
            current_pnl_pct = (entry_price - bar.close) / entry_price * 100
            self._max_profit_pct = max(self._max_profit_pct, current_pnl_pct)

            # 硬止损检查
            adverse_move_pct = (bar.close - entry_price) / entry_price * 100
            if adverse_move_pct >= hard_stop_loss_pct:
                signal = Signal(
                    type=SignalType.CLOSE_SHORT,
                    price=bar.close,
                    reason=f"硬止损: 上涨{adverse_move_pct:.2f}%",
                )
                self._reset_state(cooldown_bars)
                return StrategyResult(signal=signal, indicators=indicators, log=f"硬止损触发")

            # 止盈检查
            if current_pnl_pct >= take_profit_pct or self._max_profit_pct >= trailing_enable_pct:
                # 检查是否启动追踪
                if self._max_profit_pct >= trailing_enable_pct:
                    # 追踪模式：从最高盈利回调
                    profit_drawdown = self._max_profit_pct - current_pnl_pct
                    if profit_drawdown >= trailing_callback_pct:
                        signal = Signal(
                            type=SignalType.CLOSE_SHORT,
                            price=bar.close,
                            reason=f"追踪止盈: 最高{self._max_profit_pct:.2f}% 当前{current_pnl_pct:.2f}%",
                        )
                        self._reset_state(cooldown_bars)
                else:
                    # 直接止盈
                    signal = Signal(
                        type=SignalType.CLOSE_SHORT,
                        price=bar.close,
                        reason=f"止盈: {current_pnl_pct:.2f}%",
                    )
                    self._reset_state(cooldown_bars)

            # 加仓检查：仍在超买区 + 价格继续上涨
            if not signal and in_overbought and self._add_count < max_add_count:
                # 动态计算加仓价差：动量越强价差越小
                dynamic_gap = base_gap_pct * (gap_shrink ** min(self._add_count, 5))
                add_gap_hit = bar.close >= self._last_add_price * (1 + dynamic_gap / 100)

                if add_gap_hit:
                    # 计算加仓比例：递增
                    current_add_pct = add_position_pct * (add_growth**self._add_count)
                    signal = Signal(
                        type=SignalType.OPEN_SHORT,
                        price=bar.close,
                        reason=f"加仓#{self._add_count + 1}: 价差{dynamic_gap:.2f}% 比例{current_add_pct * 100:.1f}%",
                        extra={"add_position_pct": current_add_pct},
                    )
                    self._last_add_price = bar.close
                    self._add_count += 1

        log_msg = f"RSI={rsi_value:.1f} 动量={momentum_pct:.2f}% 峰值={self._peak_price:.4f} 低点={self._lowest_price:.4f}"
        if context.has_position:
            entry_price = context.position.entry_price
            pnl_pct = (entry_price - bar.close) / entry_price * 100
            log_msg += f" 盈亏={pnl_pct:.2f}% 加仓#{self._add_count}"

        return StrategyResult(signal=signal, indicators=indicators, log=log_msg)

    def _generate_pending_orders(
        self,
        current_price: float,
        momentum_pct: float,
        base_gap: float,
        gap_shrink: float,
        add_pct: float,
        add_growth: float,
        max_count: int,
    ) -> None:
        """生成挂单计划"""
        self._pending_orders = []
        for i in range(max_count):
            gap = base_gap * (gap_shrink ** min(i, 5))
            order_price = current_price * (1 + (i + 1) * gap / 100)
            order_pct = add_pct * (add_growth**i)
            self._pending_orders.append(
                {
                    "price": order_price,
                    "position_pct": order_pct,
                    "gap_pct": gap,
                }
            )

    def _reset_state(self, cooldown_bars: int) -> None:
        """重置状态"""
        self._peak_price = 0.0
        self._lowest_price = 0.0
        self._last_add_price = 0.0
        self._add_count = 0
        self._max_profit_pct = 0.0
        self._cooldown_left = cooldown_bars
        self._pending_orders = []

    def get_pending_orders(self) -> list[dict]:
        """获取挂单计划"""
        return self._pending_orders

    def get_required_data_count(self) -> int:
        momentum_bars = int(self._params.get("momentum_bars", 3))
        return max(25, momentum_bars + 20)


from Strategy.short_term import (
    MACD30FiveStrategy,
    BreakoutRetestStrategy,
    MicroPullbackStrategy,
    FailedBreakoutStrategy,
)

STRATEGY_REGISTRY = {
    cls.name: cls
    for cls in (
        MACDStrategy,
        OrderFlowWoolStrategy,
        MACD30FiveStrategy,
        BreakoutRetestStrategy,
        MicroPullbackStrategy,
        FailedBreakoutStrategy,
    )
}


def get_strategy(name: str, params: dict[str, Any] | None = None) -> BaseStrategy:
    if name not in STRATEGY_REGISTRY:
        raise ValueError(f"未知的策略: {name}")
    return STRATEGY_REGISTRY[name](params)


def list_strategies() -> list[dict[str, Any]]:
    return [get_strategy(name).get_info() for name in STRATEGY_REGISTRY]
