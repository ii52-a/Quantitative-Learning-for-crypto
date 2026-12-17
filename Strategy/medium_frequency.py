"""Closed 30-minute trend, 5-minute pullback entries; backtest candidate."""

from collections import deque
from datetime import timedelta

import pandas as pd

from core.constants import PositionSide, SignalType
from Strategy.base import BaseStrategy, Signal, StrategyParameter, StrategyResult


def parameter(name, label, kind, default, minimum, maximum):
    return StrategyParameter(name, label, label, kind, default, minimum, maximum)


class MediumFrequencyPullbackStrategy(BaseStrategy):
    name = "MediumFrequencyPullbackStrategy"
    display_name = "中频趋势回踩（30分钟＋5分钟）"
    description = "已收盘30分钟趋势过滤，5分钟回踩突破，次根开盘成交及ATR止损；研究候选，仅支持回测"
    strategy_type = "trend_following"
    risk_level = "medium"
    execution_timing = "next_bar_open"
    backtest_only = True
    parameters = [
        StrategyParameter(
            "trade_mode",
            "交易方向",
            "交易方向",
            str,
            "both",
            options=["both", "long_only", "short_only"],
        ),
        parameter("trend_fast", "30分钟快EMA", int, 20, 2, 100),
        parameter("trend_slow", "30分钟慢EMA", int, 60, 3, 200),
        parameter("slope_bars", "慢EMA斜率回看根数", int, 3, 1, 20),
        parameter("entry_ema", "5分钟回踩EMA", int, 20, 2, 100),
        parameter("pullback_bars", "回踩回看根数", int, 3, 1, 12),
        parameter("breakout_bars", "突破回看根数", int, 3, 1, 20),
        parameter("atr_period", "5分钟ATR周期", int, 14, 2, 100),
        parameter("stop_atr", "初始止损ATR倍数", float, 1.5, 0.1, 10.0),
        parameter("trail_activation_r", "移动止损启动盈利R", float, 1.5, 0.1, 10.0),
        parameter("trail_atr", "移动止损ATR倍数", float, 2.5, 0.1, 10.0),
        parameter("max_hold_bars", "最长持仓5分钟根数", int, 144, 1, 576),
    ]

    def set_parameters(self, params):
        proposed = {**self._params, **params}
        if proposed.get("trend_fast", 20) >= proposed.get("trend_slow", 60):
            return ["30分钟快EMA周期必须小于慢EMA周期"]
        return super().set_parameters(params)

    def initialize(self, context):
        if context.interval not in ("5min", "5m"):
            raise ValueError("中频趋势回踩策略必须使用5分钟K线，内部合成30分钟趋势")
        if context.extra.get("execution_mode") != "backtest":
            raise ValueError("中频趋势回踩策略当前仅支持回测")
        self._partial = []
        self._last_time = None
        self._trend_fast = self._trend_slow = self._entry_ema = None
        self._slow_history = deque(maxlen=self._params["slope_bars"] + 1)
        self._trend_count = 0
        self._direction = 0
        self._bars = deque(maxlen=max(self._params["pullback_bars"], self._params["breakout_bars"]))
        self._ranges = deque(maxlen=self._params["atr_period"])
        self._previous_close = None
        self._count = 0
        self._position_key = None
        self._initialized = True

    @staticmethod
    def _ema(previous, price, period):
        return price if previous is None else previous + 2 / (period + 1) * (price - previous)

    def _update_trend(self, bar):
        # Input timestamps denote bar OPEN times. At :25/:55 all six constituent
        # 5-minute bars have closed; partial or gapped groups are never consumed.
        stamp = pd.Timestamp(bar.timestamp)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("UTC")
        stamp = stamp.tz_convert("UTC")
        bucket = stamp.floor("30min")
        consecutive = self._last_time is None or stamp - self._last_time == timedelta(minutes=5)
        if not consecutive:
            self._partial.clear()
            self._direction = 0
        if stamp == bucket:
            self._partial = [bar]
        elif self._partial and consecutive:
            self._partial.append(bar)
        if stamp == bucket + timedelta(minutes=25):
            if len(self._partial) == 6:
                p = self._params
                self._trend_fast = self._ema(self._trend_fast, bar.close, p["trend_fast"])
                self._trend_slow = self._ema(self._trend_slow, bar.close, p["trend_slow"])
                self._slow_history.append(self._trend_slow)
                self._trend_count += 1
                self._direction = 0
                if self._trend_count >= p["trend_slow"] + p["slope_bars"]:
                    if self._trend_fast > self._trend_slow > self._slow_history[0]:
                        self._direction = 1
                    elif self._trend_fast < self._trend_slow < self._slow_history[0]:
                        self._direction = -1
            self._partial.clear()
        self._last_time = stamp
        return consecutive

    def on_bar(self, bar, context):
        p = self._params
        if not self._update_trend(bar):
            self._bars.clear()
            self._ranges.clear()
        self._count += 1
        previous_close = self._previous_close if self._previous_close is not None else bar.close
        self._ranges.append(
            max(bar.high - bar.low, abs(bar.high - previous_close), abs(bar.low - previous_close))
        )
        self._previous_close = bar.close
        self._entry_ema = self._ema(self._entry_ema, bar.close, p["entry_ema"])
        atr = sum(self._ranges) / len(self._ranges)
        signal = None
        if context.has_position:
            position = context.position
            direction = 1 if position.side == PositionSide.LONG else -1
            key = (position.entry_time, position.side)
            if self._position_key != key:
                self._position_key = key
                self._initial_risk = abs(position.entry_price - position.stop_loss)
                self._extreme = position.entry_price
                self._trail_active = False
            self._extreme = (
                max(self._extreme, bar.high) if direction == 1 else min(self._extreme, bar.low)
            )
            if (
                direction * (self._extreme - position.entry_price)
                >= p["trail_activation_r"] * self._initial_risk
            ):
                self._trail_active = True
            if self._trail_active:
                candidate = self._extreme - direction * p["trail_atr"] * atr
                # Updated after this bar's stop checks; effective from NEXT bar.
                position.stop_loss = (
                    max(position.stop_loss, candidate)
                    if direction == 1
                    else min(position.stop_loss, candidate)
                )
                # A close already through the newly calculated stop requires a
                # next-open exit; never pretend that stop was active intrabar.
                trail_exit = direction * (bar.close - position.stop_loss) <= 0
            else:
                trail_exit = False
            elapsed = (
                pd.Timestamp(bar.timestamp) - pd.Timestamp(position.entry_time)
            ).total_seconds() + 300
            if self._direction != direction or elapsed >= p["max_hold_bars"] * 300 or trail_exit:
                reason = (
                    "移动止损收盘确认"
                    if trail_exit
                    else (
                        "达到最长持仓" if elapsed >= p["max_hold_bars"] * 300 else "30分钟趋势失效"
                    )
                )
                signal = Signal(
                    SignalType.CLOSE_LONG if direction == 1 else SignalType.CLOSE_SHORT,
                    bar.close,
                    reason=reason,
                )
        else:
            self._position_key = None
            previous = list(self._bars)
            ready = (
                len(previous) >= max(p["pullback_bars"], p["breakout_bars"])
                and len(self._ranges) == p["atr_period"]
                and self._count >= p["entry_ema"]
                and atr > 0
            )
            direction = self._direction
            if (
                ready
                and direction
                and p["trade_mode"] != ("short_only" if direction == 1 else "long_only")
            ):
                pullback = previous[-p["pullback_bars"] :]
                breakout = previous[-p["breakout_bars"] :]
                touched = any(
                    low <= ema if direction == 1 else high >= ema for high, low, ema in pullback
                )
                crossed = (
                    bar.close > max(high for high, _, _ in breakout)
                    if direction == 1
                    else bar.close < min(low for _, low, _ in breakout)
                )
                if touched and crossed:
                    signal = Signal(
                        SignalType.OPEN_LONG if direction == 1 else SignalType.OPEN_SHORT,
                        bar.close,
                        reason="30分钟趋势＋5分钟回踩突破",
                        extra={"initial_stop_distance": p["stop_atr"] * atr},
                    )
        self._bars.append((bar.high, bar.low, self._entry_ema))
        return StrategyResult(
            signal=signal,
            indicators={
                "trend_direction": self._direction,
                "trend_fast": self._trend_fast,
                "trend_slow": self._trend_slow,
                "entry_ema": self._entry_ema,
                "atr": atr,
            },
            log=f"30分钟趋势={self._direction} ATR={atr:.6f}",
        )

    def get_required_data_count(self):
        return (self._params["trend_slow"] + self._params["slope_bars"] + 1) * 6
