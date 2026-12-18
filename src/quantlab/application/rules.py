"""Evaluate closed-bar expression trees on a common decision clock."""

import operator
from functools import lru_cache

import numpy as np
import pandas as pd
from numba import njit

from quantlab.domain.experiments import Macd
from quantlab.domain.search import Factor, Group, Series

from .backtest import WARMUP, Indicators, aligned_history, crossings


@njit(cache=True)
def wilder(values, period):
    result = np.full(len(values), np.nan)
    result[period - 1] = values[:period].mean()
    for i in range(period, len(values)):
        result[i] = result[i - 1] + (values[i] - result[i - 1]) / period
    return result


def indicator(frame, legs, spec):
    name = spec.indicator
    n = spec.period
    close = frame["close"].to_numpy()
    if name == "ema":
        return legs.leg(n)
    if name.startswith("macd"):
        params = spec.macd or Macd()
        if name == "macd_hist":
            return legs.histogram(params)
        line = legs.leg(params.fast) - legs.leg(params.slow)
        return line if name == "macd" else line - legs.histogram(params)
    if name == "rsi":
        delta = np.diff(close)
        gain = wilder(np.maximum(delta, 0), n)
        total = wilder(np.abs(delta), n)
        ratio = np.divide(gain, total, out=np.full_like(gain, 0.5), where=total != 0)
        return np.r_[np.nan, 100 * ratio]
    if name == "atr":
        high, low = frame["high"].to_numpy(), frame["low"].to_numpy()
        tr = np.maximum(high[1:], close[:-1]) - np.minimum(low[1:], close[:-1])
        return np.r_[np.nan, wilder(tr, n)]
    if name.startswith("bb_"):
        rolling = pd.Series(close).rolling(n)
        middle = rolling.mean().to_numpy()
        if name == "bb_middle":
            return middle
        width = rolling.std(ddof=0).to_numpy() * (spec.deviations or 2)
        return middle + width if name == "bb_upper" else middle - width
    return frame[name].to_numpy()


class Signals:
    """Include one prior observation for crossings, never emit orders during warmup."""

    def __init__(self, snapshot, history, main, higher):
        self.main = main
        first = history["open_time"][WARMUP]
        ticks = history["available_at"].to_numpy()[WARMUP - 1 :]
        self.frames = {main: (history, slice(WARMUP - 1, None))}
        for tf in higher:
            self.frames[tf] = aligned_history(snapshot, tf, first, ticks)
        self.legs = {
            tf: Indicators(frame["close"].to_numpy()) for tf, (frame, _) in self.frames.items()
        }
        self.values = lru_cache(maxsize=48)(self._values)
        # Frozen AST nodes give structural sharing even across different factors.
        self.raw = lru_cache(maxsize=min(64, 64_000_000 // (8 * len(history))))(self._raw)
        # Cache immutable predicates as well as indicator series. Bound the extra
        # masks to roughly 32 MiB per evaluator even for million-bar studies.
        self.evaluate = lru_cache(maxsize=min(128, 32_000_000 // len(ticks)))(self.evaluate)

    def _values(self, spec):
        tf = spec.interval or self.main
        if isinstance(spec, Factor):
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                clock, values = self.raw(spec.expression, tf)
            result = values if clock is None else values[self.frames[clock][1]]
        else:
            frame, index = self.frames[tf]
            result = indicator(frame, self.legs[tf], spec)[index]
        if not np.isfinite(result).all():
            raise ValueError(f"Invalid {tf} {spec.indicator} values")
        return result

    def _raw(self, node, default):
        if isinstance(node, float):
            return None, node
        if isinstance(node, Series):
            tf = node.interval or default
            return tf, indicator(self.frames[tf][0], self.legs[tf], node)
        parts = [self.raw(a, default) for a in node.args]
        clocks = {clock for clock, values in parts if not np.isscalar(values)}
        if len(clocks) == 1 and None not in clocks:
            clock = next(iter(clocks))
            args = [a for _, a in parts]
        else:
            if node.window:
                raise ValueError("Mixed-clock trailing window")
            clock = None
            args = [a if tf is None else a[self.frames[tf][1]] for tf, a in parts]
        values = calculate(node, args)
        if not np.isfinite(values[node.history() - 1 if clock else 0 :]).all():
            raise ValueError(f"Invalid factor output for {node.op}")
        return clock, values

    def evaluate(self, node):
        if isinstance(node, Group):
            children = [self.evaluate(sub) for sub in node.rules]
            if node.op == "not":
                return ~children[0]
            if node.op == "vote":
                return np.sum(children, axis=0) >= node.minimum
            return (np.all if node.op == "all" else np.any)(children, axis=0)
        left = self.values(node.left)
        right = self.values(node.right) if isinstance(node.right, (Series, Factor)) else node.right
        if node.op.startswith("cross_"):
            return crossings(left - right) == (1 if node.op == "cross_up" else -1)
        return getattr(operator, node.op)(left, right)

    def events(self, strategy):
        from .directional import masks

        result = masks(strategy.direction, {k: self.evaluate(v)[1:] for k, v in strategy.active()})
        return self.with_atr(strategy, result)

    def with_atr(self, strategy, result):
        if strategy.protection and strategy.protection.atr_period:
            atr = self.values(Series(indicator="atr", period=strategy.protection.atr_period))
            return np.column_stack((result, atr[1:]))
        return result


def calculate(node, args):
    """Operate on one native clock, or on aligned inputs for mixed arithmetic."""
    op = node.op
    x = args[0]
    if op in ("add", "sub", "mul", "div"):
        func = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}[op]
        return func(*args)
    if op == "log":
        return np.log(x)
    if op == "abs":
        return np.abs(x)
    n = node.window
    if op in ("delay", "diff"):
        prior = np.full(len(x), np.nan)
        prior[n:] = x[:-n]
        return prior if op == "delay" else x - prior
    roll = pd.Series(x).rolling(n, min_periods=n)
    if op == "zscore":
        return (x - roll.mean().to_numpy()) / roll.std(ddof=0).to_numpy()
    if op == "quantile":
        return roll.quantile(node.q).to_numpy()
    if op == "covariance":
        return roll.cov(pd.Series(args[1]), ddof=0).to_numpy()
    if op == "correlation":
        return roll.corr(pd.Series(args[1])).to_numpy()
    if op == "rolling_std":
        return roll.std(ddof=0).to_numpy()
    return getattr(roll, op.removeprefix("rolling_"))().to_numpy()
