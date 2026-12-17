"""Causal multi-timeframe research strategies. New variants are backtest-only."""

from collections import deque
from dataclasses import replace
from datetime import timedelta

import pandas as pd

from core.constants import PositionSide, SignalType
from Strategy.base import BaseStrategy, Signal, StrategyParameter, StrategyResult


def number(name, label, kind, default, low, high):
    return StrategyParameter(name, label, label, kind, default, low, high)


def ema(old, price, period):
    return price if old is None else old + 2 / (period + 1) * (price - old)


class ClosedGroup:
    def __init__(self, source_minutes, target_minutes):
        self.step, self.target = source_minutes, target_minutes
        self.rows = []
        self.previous = None

    def push(self, bar):
        stamp = pd.Timestamp(bar.timestamp)
        stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
        bucket = stamp.floor(f"{self.target}min")
        contiguous = self.previous is None or stamp - self.previous == timedelta(minutes=self.step)
        if not contiguous:
            self.rows.clear()
        if stamp == bucket:
            self.rows = [bar]
        elif self.rows:
            self.rows.append(bar)
        self.previous = stamp
        closed = None
        if stamp == bucket + timedelta(minutes=self.target - self.step):
            if len(self.rows) == self.target // self.step:
                closed = {
                    "open": self.rows[0].open,
                    "high": max(row.high for row in self.rows),
                    "low": min(row.low for row in self.rows),
                    "close": bar.close,
                }
            self.rows.clear()
        return closed, contiguous


class MACD30FiveStrategy(BaseStrategy):
    name = "MACD30FiveStrategy"
    display_name = "MACD 30＋5提前确认"
    description = (
        "用已收盘30分钟EMA状态预览当前30分钟HIST，连续两根已收盘5分钟同侧确认；次根开盘执行"
    )
    execution_timing = "next_bar_open"
    required_interval = "5min"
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
        number("fast_period", "30分钟快EMA", int, 12, 5, 50),
        number("slow_period", "30分钟慢EMA", int, 26, 10, 100),
        number("signal_period", "30分钟信号EMA", int, 9, 3, 20),
        number("confirm_bars", "5分钟连续确认根数", int, 2, 1, 6),
        number("hist_filter", "HIST绝对值门槛", float, 0.0, 0.0, 10.0),
    ]

    def set_parameters(self, params):
        proposed = {**self._params, **params}
        if proposed.get("fast_period", 12) >= proposed.get("slow_period", 26):
            return ["MACD快线周期必须小于慢线周期"]
        return super().set_parameters(params)

    def initialize(self, context):
        if (
            context.interval not in ("5min", "5m")
            or context.extra.get("execution_mode") != "backtest"
        ):
            raise ValueError("MACD 30＋5当前仅支持5分钟回测")
        self.group = ClosedGroup(5, 30)
        self.fast = self.slow = self.signal = None
        self.closed_count = self.sign = self.streak = self.confirmed = self.want_entry = 0

    def on_bar(self, bar, context):
        p = self._params
        closed, contiguous = self.group.push(bar)
        fast, slow = (
            ema(self.fast, bar.close, p["fast_period"]),
            ema(self.slow, bar.close, p["slow_period"]),
        )
        dif = fast - slow
        preview_signal = ema(self.signal, dif, p["signal_period"])
        hist = dif - preview_signal
        ready = self.closed_count >= p["slow_period"] + p["signal_period"]
        if not contiguous:
            self.streak = self.sign = self.want_entry = 0
        valid_preview = bool(self.group.rows) or closed is not None
        sign = (
            (1 if hist > p["hist_filter"] else -1 if hist < -p["hist_filter"] else 0)
            if ready and valid_preview
            else 0
        )
        self.streak = self.streak + 1 if sign and sign == self.sign else (1 if sign else 0)
        self.sign = sign
        if self.streak >= p["confirm_bars"] and sign != self.confirmed:
            self.confirmed = self.want_entry = sign
        if closed is not None:
            self.fast, self.slow, self.signal = fast, slow, preview_signal
            self.closed_count += 1
        signal = None
        if context.has_position:
            direction = 1 if context.position.side == PositionSide.LONG else -1
            if self.confirmed and self.confirmed != direction:
                signal = Signal(
                    SignalType.CLOSE_LONG if direction == 1 else SignalType.CLOSE_SHORT,
                    bar.close,
                    reason="30分钟预览HIST反向经5分钟连续确认",
                )
        elif self.want_entry:
            direction = self.want_entry
            self.want_entry = 0
            if p["trade_mode"] != ("short_only" if direction == 1 else "long_only"):
                signal = Signal(
                    SignalType.OPEN_LONG if direction == 1 else SignalType.OPEN_SHORT,
                    bar.close,
                    reason="30分钟预览HIST经5分钟连续确认",
                )
        return StrategyResult(
            signal=signal,
            indicators={
                "preview_hist": hist,
                "confirm_count": self.streak,
                "confirmed_direction": self.confirmed,
                "closed_30m_count": self.closed_count,
            },
        )

    def get_required_data_count(self):
        return (self._params["slow_period"] + self._params["signal_period"] + 1) * 6


class ShortTermBase(BaseStrategy):
    execution_timing = "next_bar_open"
    required_interval = "1min"
    backtest_only = True
    strategy_type = "trend_following"
    parameters = [
        StrategyParameter(
            "trade_mode",
            "交易方向",
            "交易方向",
            str,
            "both",
            options=["both", "long_only", "short_only"],
        ),
        number("trend_fast", "5分钟快EMA", int, 20, 2, 60),
        number("trend_slow", "5分钟慢EMA", int, 60, 3, 120),
        number("lookback", "关键位置回看根数", int, 20, 5, 60),
        number("atr_period", "1分钟ATR周期", int, 14, 3, 50),
        number("stop_buffer_atr", "结构止损缓冲ATR", float, 0.2, 0.05, 1.0),
        number("min_stop_atr", "最小止损ATR倍数", float, 0.8, 0.2, 3.0),
        number("max_stop_pct", "最大价格止损百分比", float, 0.35, 0.05, 1.0),
        number("reward_r", "目标盈利R倍数", float, 3.0, 1.5, 5.0),
        number("min_net_rr", "最低扣费后目标盈亏比", float, 1.5, 1.01, 3.0),
        number("no_progress_bars", "未推进退出根数", int, 3, 1, 10),
        number("progress_r", "要求最低推进R", float, 0.5, 0.1, 1.5),
        number("max_hold_bars", "最长持仓分钟", int, 15, 3, 60),
        number("cooldown_bars", "信号后冷却分钟", int, 5, 1, 30),
    ]

    def set_parameters(self, params):
        proposed = {**self._params, **params}
        if proposed.get("trend_fast", 20) >= proposed.get("trend_slow", 60):
            return ["快EMA周期必须小于慢EMA周期"]
        if proposed.get("no_progress_bars", 3) > proposed.get("max_hold_bars", 15):
            return ["未推进退出根数不能超过最长持仓时间"]
        return super().set_parameters(params)

    def initialize(self, context):
        if (
            context.interval not in ("1min", "1m")
            or context.extra.get("execution_mode") != "backtest"
        ):
            raise ValueError("短线策略当前仅支持1分钟回测")
        if self._params["trend_fast"] >= self._params["trend_slow"]:
            raise ValueError("快EMA必须小于慢EMA")
        self.group = ClosedGroup(1, 5)
        self.fast = self.slow = self.entry_ema = self.previous_close = None
        self.slow_history = deque(maxlen=4)
        self.five = deque(maxlen=self._params["lookback"])
        self.bars = deque(maxlen=max(3, self._params["lookback"]))
        self.ranges = deque(maxlen=self._params["atr_period"])
        self.count = self.five_count = self.direction = self.cooldown = 0
        self.armed = self.position_key = None

    def prepare_entry(self, signal, fill, config):
        """Recheck structure and estimated net reward after next-open gaps/slippage."""
        p = self._params
        direction = 1 if signal.type == SignalType.OPEN_LONG else -1
        risk = direction * (fill - signal.stop_loss)
        if (
            risk <= 0
            or risk / fill * 100 > p["max_stop_pct"]
            or risk < signal.extra["atr"] * p["min_stop_atr"]
        ):
            return None
        target = fill + direction * p["reward_r"] * risk
        limit = signal.extra.get("target_limit")
        if limit is not None and direction * (limit - target) < 0:
            return None
        if min(signal.stop_loss, target) <= 0:
            return None
        # Entry fill already includes entry slippage. Model exit slippage and
        # entry/exit commissions using their respective traded notionals.
        target_fill = target * (1 - direction * config.slippage)
        stop_fill = signal.stop_loss * (1 - direction * config.slippage)
        net_win = direction * (target_fill - fill) - config.commission_rate * (fill + target_fill)
        net_loss = direction * (fill - stop_fill) + config.commission_rate * (fill + stop_fill)
        net_rr = net_win / net_loss if net_loss > 0 else 0
        if net_rr < p["min_net_rr"]:
            return None
        return replace(
            signal, take_profit=target, extra={**signal.extra, "estimated_net_rr": net_rr}
        )

    def _candidate(self, bar, atr, closed):
        raise NotImplementedError

    def on_bar(self, bar, context):
        p = self._params
        self.count += 1
        closed, contiguous = self.group.push(bar)
        if not contiguous:
            self.bars.clear()
            self.ranges.clear()
            self.armed = None
            self.direction = 0
        previous = self.previous_close if self.previous_close is not None else bar.close
        self.ranges.append(
            max(bar.high - bar.low, abs(bar.high - previous), abs(bar.low - previous))
        )
        atr = sum(self.ranges) / len(self.ranges)
        self.previous_close = bar.close
        self.entry_ema = ema(self.entry_ema, bar.close, 20)
        if closed:
            self.fast = ema(self.fast, closed["close"], p["trend_fast"])
            self.slow = ema(self.slow, closed["close"], p["trend_slow"])
            self.slow_history.append(self.slow)
            self.five_count += 1
            self.direction = 0
            if self.five_count >= p["trend_slow"] + 3:
                self.direction = (
                    1
                    if self.fast > self.slow > self.slow_history[0]
                    else -1
                    if self.fast < self.slow < self.slow_history[0]
                    else 0
                )
        self.cooldown = max(0, self.cooldown - 1)
        signal = None
        if context.has_position:
            position = context.position
            direction = 1 if position.side == PositionSide.LONG else -1
            key = (position.entry_time, position.side)
            if self.position_key != key:
                self.position_key = key
                self.risk = abs(position.entry_price - position.stop_loss)
                self.peak_r = 0.0
            self.peak_r = max(
                self.peak_r,
                direction
                * ((bar.high if direction == 1 else bar.low) - position.entry_price)
                / self.risk,
            )
            age = (
                int(
                    (
                        pd.Timestamp(bar.timestamp) - pd.Timestamp(position.entry_time)
                    ).total_seconds()
                    / 60
                )
                + 1
            )
            if age >= p["max_hold_bars"] or (
                age >= p["no_progress_bars"] and self.peak_r < p["progress_r"]
            ):
                signal = Signal(
                    SignalType.CLOSE_LONG if direction == 1 else SignalType.CLOSE_SHORT,
                    bar.close,
                    reason="短线时间退出",
                )
        else:
            self.position_key = None
            if (
                not self.cooldown
                and len(self.ranges) == p["atr_period"]
                and len(self.bars) >= 3
                and self.five_count >= p["trend_slow"] + 3
            ):
                signal = self._candidate(bar, atr, closed)
                if signal:
                    direction = 1 if signal.type == SignalType.OPEN_LONG else -1
                    if p["trade_mode"] == ("short_only" if direction == 1 else "long_only"):
                        signal = None
                    else:
                        self.cooldown = p["cooldown_bars"]
        if closed:
            self.five.append(closed)
        self.bars.append((bar.high, bar.low, self.entry_ema))
        return StrategyResult(
            signal=signal,
            indicators={"trend_direction": self.direction, "atr": atr},
            log=f"5分钟趋势={self.direction} ATR={atr:.6f}",
        )

    def entry(self, bar, atr, direction, extreme, target_limit=None):
        return Signal(
            SignalType.OPEN_LONG if direction == 1 else SignalType.OPEN_SHORT,
            bar.close,
            stop_loss=extreme - direction * self._params["stop_buffer_atr"] * atr,
            reason=self.display_name,
            extra={"atr": atr, "target_limit": target_limit},
        )

    def get_required_data_count(self):
        return (self._params["trend_slow"] + 4) * 5


class BreakoutRetestStrategy(ShortTermBase):
    name = "BreakoutRetestStrategy"
    display_name = "短线·首次突破回踩"
    description = (
        "5分钟顺势突破此前20根高低点，5分钟内首次回踩并收回；结构止损，3R目标，扣费门槛，时间退出"
    )

    def _candidate(self, bar, atr, closed):
        if self.armed:
            direction, level, armed_at = self.armed
            if self.count - armed_at > 5 or self.direction != direction:
                self.armed = None
            elif self.count > armed_at and (
                bar.low <= level + 0.2 * atr if direction == 1 else bar.high >= level - 0.2 * atr
            ):
                self.armed = None  # Exactly one retest attempt per breakout.
                if direction * (bar.close - level) > 0 and direction * (bar.close - bar.open) > 0:
                    return self.entry(bar, atr, direction, bar.low if direction == 1 else bar.high)
        if closed and len(self.five) == self._params["lookback"] and self.direction:
            level = (
                max(row["high"] for row in self.five)
                if self.direction == 1
                else min(row["low"] for row in self.five)
            )
            if self.direction * (closed["close"] - level) > 0:
                self.armed = self.direction, level, self.count


class MicroPullbackStrategy(ShortTermBase):
    name = "MicroPullbackStrategy"
    display_name = "短线·顺势微回踩"
    description = "5分钟趋势过滤，1分钟前三根触及EMA20后突破微结构；结构止损，扣费后目标盈亏比门槛"

    def _candidate(self, bar, atr, closed):
        previous = list(self.bars)[-3:]
        direction = self.direction
        if (
            direction == 1
            and any(low <= average for _, low, average in previous)
            and bar.close > max(high for high, _, _ in previous)
        ):
            return self.entry(bar, atr, 1, min(low for _, low, _ in previous))
        if (
            direction == -1
            and any(high >= average for high, _, average in previous)
            and bar.close < min(low for _, low, _ in previous)
        ):
            return self.entry(bar, atr, -1, max(high for high, _, _ in previous))


class FailedBreakoutStrategy(ShortTermBase):
    name = "FailedBreakoutStrategy"
    display_name = "短线·区间假突破收回"
    strategy_type = "mean_reversion"
    description = (
        "5分钟均线接近时等待1分钟区间假突破并收回；止损放假突破极值外，区间另一端必须容纳目标"
    )

    def _candidate(self, bar, atr, closed):
        if abs(self.fast - self.slow) > 0.75 * atr or len(self.bars) < self._params["lookback"]:
            return None
        upper = max(high for high, _, _ in self.bars)
        lower = min(low for _, low, _ in self.bars)
        if bar.high > upper and lower < bar.close < upper and bar.close < bar.open:
            return self.entry(bar, atr, -1, bar.high, lower)
        if bar.low < lower and lower < bar.close < upper and bar.close > bar.open:
            return self.entry(bar, atr, 1, bar.low, upper)
