"""Closed-bar MACD signals and sparse next-open fills for linear long positions."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from quantlab.data.bars import bounds, gaps
from quantlab.data.service import resolve, shift, window
from quantlab.domain.experiments import Experiment, Macd, MarketScenario, MarketSummary

WARMUP = 300


def ema(values, period):
    """Seed with the first SMA, then use the compiled recursive EWM implementation."""
    seed = period - 1
    series = values[seed:].copy()
    series[0] = values[:period].mean()
    result = np.full(len(values), np.nan)
    result[seed:] = pd.Series(series).ewm(span=period, adjust=False).mean().to_numpy()
    return result


class Indicators:
    """Cache shared EMA legs across candidates, bounded independently of batch size."""

    def __init__(self, prices):
        self.leg = lru_cache(maxsize=6)(lambda period: ema(prices, period))

    def histogram(self, params: Macd):
        diff = self.leg(params.fast) - self.leg(params.slow)
        start = params.slow - 1
        diff[start:] -= ema(diff[start:], params.signal)
        return diff


def crossings(hist):
    """A zero plateau retains the preceding nonzero sign without firing an event."""
    signs = np.sign(np.nan_to_num(hist))
    last = np.maximum.accumulate(np.where(signs != 0, np.arange(len(hist)), 0))
    state = signs[last]
    return (np.diff(state, prepend=0) / 2).astype(np.int8)


def aligned_history(snapshot, tf, first, decisions):
    boundary = bounds(first, first, tf)[0]
    begin = shift(boundary, tf, -WARMUP)
    last = int(decisions[-1])
    stop = bounds(last, last, tf)[0]
    frame = snapshot.read(tf, begin, stop)
    if (
        frame.is_empty()
        or frame["open_time"][0] != begin
        or frame["close_time"][-1] + 1 != stop
        or not gaps(frame).is_empty()
        or not frame["available_at"].is_sorted()
    ):
        raise ValueError(f"Need continuous {tf} confirmation history with {WARMUP} warmup bars")
    # Delayed data never becomes visible retroactively. Reject stale higher states.
    indices = np.searchsorted(frame["available_at"].to_numpy(), decisions, side="right") - 1
    expected = np.searchsorted(frame["close_time"].to_numpy() + 1, decisions, side="right") - 1
    if (indices != expected).any() or indices.min() < 0:
        raise ValueError(f"Delayed {tf} confirmation data")
    return frame, indices


@dataclass
class Confirmation:
    indicators: Indicators
    indices: np.ndarray

    @classmethod
    def read(cls, snapshot, tf, first, decisions):
        frame, indices = aligned_history(snapshot, tf, first, decisions)
        return cls(Indicators(frame["close"].to_numpy()), indices)

    def bullish(self, params, *, short=False):
        values = self.indicators.histogram(params)[self.indices]
        if not np.isfinite(values).all():
            raise ValueError("Insufficient MACD confirmation history")
        return values < 0 if short else values > 0


def signals(hist, confirmations, params, mode):
    events = crossings(hist)[WARMUP:]
    if confirmations:
        allowed = np.full(len(events), mode == "all", dtype=bool)
        for item in confirmations:
            if mode == "all":
                allowed &= item.bullish(params)
            else:
                allowed |= item.bullish(params)
        events[(events > 0) & ~allowed] = 0
    return events


def execute(spec: MarketScenario, frame, events, *, trace=None, tape=None):
    if events.ndim == 2:
        from . import directional

        return directional.execute(spec, frame, events, trace=trace, tape=tape, fast=False)
    from .account import Account

    account = Account(spec.initial_usdt, spec.leverage, spec.fee_rate)
    opens = frame["open"].to_numpy()
    closes = frame["close"].to_numpy()
    times = frame["open_time"].to_numpy()
    slip = spec.slippage_bps / 10000
    equity = np.empty(len(frame) + 1)
    equity[0] = spec.initial_usdt
    held = 0
    start = 0

    def mark(stop):
        nonlocal held
        segment = equity[1 + start : 1 + stop]
        segment[:] = account.all_usdt
        if account.status:
            position = account
            segment += (closes[start:stop] / position.avg_price - 1) * position.nominal
            held += stop - start

    def fill(buy, price, time):
        price = float(price) * (1 + slip if buy else 1 - slip)
        if buy:
            account.enter(price, int(time))
        else:
            account.exit(spec.symbol, price, int(time))

    # A signal on the last candle has no executable open within the experiment.
    for i in np.flatnonzero(events[:-1]):
        buy = events[i] > 0
        if buy == account.status or (buy and account.all_usdt <= 0):
            continue
        stop = i + 1
        mark(stop)
        fill(buy, opens[stop], times[stop])
        start = stop
    mark(len(frame))
    forced = account.status
    if forced:
        fill(False, closes[-1], frame["close_time"][-1])
        equity[-1] = account.all_usdt
    drawdown = 1 - equity / np.maximum.accumulate(equity)
    if trace is not None:
        trace.update(
            trades=account.trades,
            equity=equity[1:],
            drawdown=drawdown[1:] * 100,
            events=events,
            frame=frame,
        )
    return MarketSummary(
        **account.summary(spec.symbol, spec.interval, len(frame)),
        max_drawdown_pct=round(float(drawdown.max()) * 100, 6),
        exposure_pct=round(held * 100 / len(frame), 6),
        forced_exit=forced,
    )


def prepare_batch(root, request: Experiment):
    market = request.market
    if market is None:
        from quantlab.data.sources import experiment_sample

        market = experiment_sample(root, request.bars + WARMUP)
    snapshot = resolve(root, market, request.bars, higher=request.confirm, warmup=WARMUP)
    history = window(snapshot, market.interval, request.bars, WARMUP, market.start)
    frame = history.tail(request.bars)
    first = frame["open_time"][0]
    decisions = frame["available_at"].to_numpy()
    main = Indicators(history["close"].to_numpy())
    confirmations = [Confirmation.read(snapshot, tf, first, decisions) for tf in request.confirm]

    tape = None
    if request.strategy != "macd.long" or request.risk:
        from .directional import Minutes

        tape = Minutes(snapshot, frame)

    def run(spec, *, trace=None):
        if spec.execution == "isolated_minute_v2":
            from .directional import masks

            direction = spec.strategy.split(".")[1]
            raw = crossings(main.histogram(spec.params))[WARMUP:]
            conditions = {}

            def allowed(short):
                flags = [item.bullish(spec.params, short=short) for item in confirmations]
                for tf, mask in zip(request.confirm, flags, strict=True):
                    conditions[("空 " if short else "多 ") + tf] = mask
                return (np.all if spec.mode == "all" else np.any)(flags, axis=0) if flags else True

            actions = {}
            if direction != "short":
                actions.update(entry=(raw > 0) & allowed(False), exit=raw < 0)
            if direction != "long":
                actions.update(short_entry=(raw < 0) & allowed(True), short_exit=raw > 0)
            if trace is not None:
                trace["conditions"] = conditions
            from .directional import execute as isolated

            return isolated(spec, frame, masks(direction, actions), tape=tape, trace=trace)
        events = signals(main.histogram(spec.params), confirmations, spec.params, spec.mode)
        if trace is not None:
            trace["conditions"] = {
                tf: item.bullish(spec.params)
                for tf, item in zip(request.confirm, confirmations, strict=True)
            }
        return execute(spec, frame, events, trace=trace)

    return run, dict(
        dataset=snapshot.meta["dataset"],
        dataset_version=snapshot.version,
        symbol=snapshot.meta["symbol"],
        source=snapshot.meta["source"],
        synthetic=snapshot.meta["synthetic"],
        interval=market.interval,
        start=first,
        end_exclusive=int(decisions[-1]),
    )
