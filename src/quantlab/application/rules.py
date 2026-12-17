"""Evaluate closed-bar expression trees on a common decision clock."""

import operator
from functools import lru_cache

import numpy as np
import pandas as pd
from numba import njit

from quantlab.domain.experiments import Macd
from quantlab.domain.search import Group, Series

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
        # Cache immutable predicates as well as indicator series. Bound the extra
        # masks to roughly 32 MiB per evaluator even for million-bar studies.
        self.evaluate = lru_cache(maxsize=min(128, 32_000_000 // len(ticks)))(self.evaluate)

    def _values(self, spec):
        tf = spec.interval or self.main
        frame, index = self.frames[tf]
        result = indicator(frame, self.legs[tf], spec)[index]
        if not np.isfinite(result).all():
            raise ValueError(f"Invalid {tf} {spec.indicator} values")
        return result

    def evaluate(self, node):
        if isinstance(node, Group):
            children = [self.evaluate(sub) for sub in node.rules]
            if node.op == "not":
                return ~children[0]
            if node.op == "vote":
                return np.sum(children, axis=0) >= node.minimum
            return (np.all if node.op == "all" else np.any)(children, axis=0)
        left = self.values(node.left)
        right = self.values(node.right) if isinstance(node.right, Series) else node.right
        if node.op.startswith("cross_"):
            return crossings(left - right) == (1 if node.op == "cross_up" else -1)
        return getattr(operator, node.op)(left, right)

    def events(self, strategy):
        entry = self.evaluate(strategy.entry)
        leave = self.evaluate(strategy.exit)
        return np.where(leave, -1, entry.astype(np.int8))[1:]
