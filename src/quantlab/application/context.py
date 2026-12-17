"""Only completed minute bars. All normalizers use a trailing window or fixed units."""

import numpy as np

from quantlab.data.bars import MINUTE
from quantlab.infrastructure.simulation import digest

NAMES = ("return_bps", "vol_bps", "atr_bps", "position", "efficiency", "volume_z")
SCALES = np.array([100, 10, 10, 0.25, 0.25, 2])
LOOKBACK = 60


def prefix(snap, start, stop):
    frame = snap.read("1m", start, stop)
    if frame.height != (stop - start) // MINUTE or frame["available_at"].max() > stop:
        raise ValueError("Incomplete or unavailable context")
    return frame


def divide(x, y, default=0.0):
    return np.divide(x, y, out=np.full(x.shape, default, dtype=float), where=y > 0)


def features(frame, ends):
    """Rows at exclusive integer indices. Include one previous close for true range."""
    indices = np.asarray(ends, dtype=int)[:, None] - np.arange(LOOKBACK, 0, -1)
    if indices.min() < 1:
        raise ValueError("Insufficient feature history")
    high, low, close, volume = (frame[k].to_numpy() for k in ("high", "low", "close", "volume"))
    h, low, v = high[indices], low[indices], volume[indices]
    previous, current = close[indices - 1], close[indices]
    last = current[:, -1]
    delta = last - previous[:, 0]
    tr = np.maximum(h, previous) - np.minimum(low, previous)
    floor = low.min(axis=1)
    return np.column_stack(
        (
            10000 * delta / previous[:, 0],
            10000 * (current / previous - 1).std(axis=1),
            10000 * tr[:, -14:].mean(axis=1) / last,
            divide(last - floor, h.max(axis=1) - floor, 0.5),
            divide(abs(delta), abs(current - previous).sum(axis=1)),
            divide(v[:, -1] - v.mean(axis=1), v.std(axis=1)),
        )
    ).round(8)


def record(**values):
    return dict(id=digest(values), **values)


def facts(snap, c, s, analogues):
    now = s["clock"]
    start = max(c.start - c.warmup * MINUTE, now - 43201 * MINUTE)
    f = prefix(snap, start, now)
    n = f.height
    close = f["close"].to_numpy()
    last = close[-1]
    spans = {}
    for minutes in (60, 240, 1440, 10080, 43200):
        if n > minutes:
            prices = close[-minutes:]
            spans[str(minutes)] = dict(
                return_bps=round(float(10000 * (last / close[-minutes - 1] - 1)), 4),
                from_peak_bps=round(float(10000 * (last / prices.max() - 1)), 4),
                from_low_bps=round(float(10000 * (last / prices.min() - 1)), 4),
            )
    point = features(f, [n])[0]
    current = record(
        as_of=now,
        start=start,
        spans_minutes=spans,
        last_hour=dict(zip(NAMES, point.tolist(), strict=True)),
    )
    matches = []
    # Prevent overlap between the historical outcome and today's feature window.
    # Select by distance alone, before reading outcomes. One example per UTC day.
    ends = np.arange(n - 121, 60, -121) if analogues else np.array([])
    if ends.size:
        vectors = features(f, ends)
        distance = np.linalg.norm((vectors - point) / SCALES, axis=1)
        days = set()
        for i in np.argsort(distance, kind="stable"):
            if distance[i] > 2.0 or len(matches) == 3:
                break
            j = int(ends[i])
            t = start + j * MINUTE
            if t // 86400000 in days:
                continue
            days.add(t // 86400000)
            matches.append(
                record(
                    as_of=t,
                    outcome_end=t + 60 * MINUTE,
                    distance=round(float(distance[i]), 4),
                    last_hour=dict(zip(NAMES, vectors[i].tolist(), strict=True)),
                    next_hour_close_change_bps=round(
                        float(10000 * (close[j + 59] / close[j - 1] - 1)), 4
                    ),
                )
            )
    return current, matches


def applies(conditions, point):
    return all((point[x["feature"]] >= x["value"]) == (x["comparison"] == "ge") for x in conditions)
