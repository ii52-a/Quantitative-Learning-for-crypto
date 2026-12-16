"""Time-aware access shared by CLI and research adapters."""

import polars as pl

from quantlab.domain.market import INTERVALS, SOURCES, interval

from .bars import align, bounds, gaps, now_ms
from .catalog import Snapshot, dataset_path


def query(
    snapshot: Snapshot, period: str, *, start=None, stop=None, limit=100, as_of=None, higher=()
):
    period = interval(period)
    higher = list(dict.fromkeys(interval(value) for value in higher))
    frame = snapshot.query(period, start=start, stop=stop, limit=limit, as_of=as_of)
    if frame.is_empty() or not higher:
        return frame
    previous = snapshot.query(period, stop=frame["open_time"][0], limit=1, as_of=as_of)
    left = pl.concat([previous, frame])
    if not left["available_at"].is_sorted():
        raise ValueError("Decision availability must be monotonic")
    for tf in higher:
        if INTERVALS.index(tf) <= INTERVALS.index(period):
            raise ValueError("Alignment requires a higher interval")
        first = left["open_time"][0]
        last = left["available_at"][-1]
        prior = snapshot.query(tf, stop=first, as_of=last, limit=1)
        context = pl.concat([prior, snapshot.read(tf, first, last)])
        if not context["available_at"].is_sorted():
            raise ValueError("Out-of-order higher-timeframe availability")
        left = align(left, context, tf)
    return left.tail(frame.height)


def window(snapshot: Snapshot, period: str, bars: int, warmup: int, start: int | None = None):
    """Read a contiguous decision window plus strictly preceding indicator history."""
    if bars <= 0 or warmup < 0:
        raise ValueError("Invalid bar count or warmup")
    if start is None:
        frame = snapshot.query(period, limit=bars + warmup)
    else:
        requested = snapshot.query(period, start=start, limit=bars)
        if requested.is_empty() or requested["open_time"][0] != start:
            raise ValueError("No candle at the specified start")
        if warmup:
            history = snapshot.query(period, stop=start, limit=warmup)
            frame = pl.concat([history, requested])
        else:
            frame = requested
    if len(frame) != bars + warmup or not gaps(frame).is_empty():
        raise ValueError(f"Need {bars} consecutive bars with {warmup} preceding warmup bars")
    if (frame["available_at"] != frame["close_time"] + 1).any():
        raise ValueError("Execution cannot use delayed decision candles")
    return frame


def shift(time: int, period: str, count: int) -> int:
    """Calendar-aware movement between UTC bucket boundaries."""
    if not count:
        return time
    unit = period.lstrip("0123456789")
    offset = f"{int(period.removesuffix(unit)) * count}{unit}"
    return pl.select(
        pl.lit(time).cast(pl.Datetime("ms")).dt.offset_by(offset).dt.epoch("ms")
    ).item()


def resolve(root, market, limit, *, stop=None, as_of=None, higher=(), warmup=0):
    """Pin a local snapshot or hydrate the exact closed window needed by a reader."""
    from .sources import download

    name = market.dataset
    snapshot = None
    if market.version or (dataset_path(root, name) / "HEAD").exists():
        snapshot = Snapshot(root, name, market.version)
        if market.symbol and snapshot.meta["symbol"] != market.symbol:
            raise ValueError("Dataset symbol mismatch")
        if market.version or snapshot.meta["source"] not in SOURCES:
            return snapshot
    symbol = market.symbol or (snapshot.meta["symbol"] if snapshot else None)
    if not symbol:
        raise FileNotFoundError(f"Unknown dataset {name}. Supply --symbol to create it")
    period = market.interval
    higher = [interval(tf) for tf in higher]
    if any(INTERVALS.index(tf) <= INTERVALS.index(period) for tf in higher):
        raise ValueError("Alignment requires a higher interval")
    now = now_ms()
    cutoff = now if as_of is None else min(now, as_of)
    end = bounds(cutoff, cutoff, period)[0]
    if stop is not None:
        floor, ceil = bounds(stop, stop, period)
        end = min(end, floor if floor == stop else ceil)
    if market.start is None:
        first = shift(end, period, -limit)
    else:
        floor, ceil = bounds(market.start, market.start, period)
        if warmup and floor != market.start:
            raise ValueError("Backtest start must be on a candle boundary")
        first = floor if floor == market.start else ceil
        requested = shift(first, period, limit)
        if warmup and requested > end:
            raise ValueError("Backtest includes unclosed candles")
        end = min(end, requested)
    if first >= end:
        raise ValueError("No closed candles in requested range")
    begin = shift(first, period, -warmup)
    for tf in higher:
        # Queries need the preceding close. Experiments need independent EMA history.
        begin = min(begin, shift(bounds(first, first, tf)[0], tf, -(warmup or 1)))
    result = download(root, name, symbol, begin, end, [period, *higher], strict=True)
    return Snapshot(root, result["dataset"], result["version"])
