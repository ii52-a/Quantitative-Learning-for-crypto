"""Canonical UTC milliseconds and causal bar operations."""

from time import time_ns

import polars as pl

from quantlab.domain.market import interval

MINUTE = 60_000
PRICES = ["open", "high", "low", "close"]
EXTRA = [
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
]
SCHEMA = {
    "open_time": pl.Int64,
    **dict.fromkeys(PRICES + ["volume"], pl.Float64),
    "close_time": pl.Int64,
    **dict.fromkeys(EXTRA, pl.Float64),
    "available_at": pl.Int64,
}
T = pl.col("open_time")
A = pl.col("available_at")


def now_ms() -> int:
    return time_ns() // 1_000_000


def bucket(time: pl.Expr, period: str) -> pl.Expr:
    return time.cast(pl.Datetime("ms")).dt.truncate(interval(period)).dt.epoch("ms")


def end(time: pl.Expr, period: str) -> pl.Expr:
    return time.cast(pl.Datetime("ms")).dt.offset_by(interval(period)).dt.epoch("ms")


def bounds(first: int, last: int, period: str) -> tuple[int, int]:
    return pl.select(
        bucket(pl.lit(first), period).alias("start"),
        end(bucket(pl.lit(last), period), period).alias("end"),
    ).row(0)


def normalize(frame: pl.DataFrame, period: str, as_of: int) -> pl.DataFrame:
    """Reject malformed inputs before publishing any partition. Gaps are reported separately."""
    if frame.is_empty():
        raise ValueError("Empty market input")
    if "timestamp" in frame.columns and "open_time" not in frame.columns:
        frame = frame.rename({"timestamp": "open_time"})
    missing = set(["open_time", *PRICES, "volume"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if "is_complete" in frame.columns:
        flags = frame["is_complete"].cast(pl.String).str.to_lowercase()
        if not flags.is_in(["true", "1"]).fill_null(False).all():
            raise ValueError("Incomplete input bar")
    try:
        for name in ("open_time", "close_time", "available_at"):
            if (
                name in frame.columns
                and frame[name].dtype.is_float()
                and (frame[name] % 1 != 0).any()
            ):
                raise ValueError(f"Fractional {name}")
        frame = frame.select(
            pl.col(key).cast(dtype)
            if key in frame.columns
            else pl.lit(None, dtype=dtype).alias(key)
            for key, dtype in SCHEMA.items()
            if key in frame.columns or key in EXTRA
        )
        if "close_time" not in frame.columns:
            frame = frame.with_columns((end(T, period) - 1).alias("close_time"))
        if "available_at" not in frame.columns:
            frame = frame.with_columns((pl.col("close_time") + 1).alias("available_at"))
    except pl.exceptions.PolarsError as exc:
        raise ValueError(f"Invalid bar column: {exc}") from exc
    frame = frame.select(list(SCHEMA))
    required = [n for n in SCHEMA if n not in EXTRA]
    if frame.select(pl.any_horizontal(pl.col(required).is_null()).any()).item():
        raise ValueError("Missing required bar value")
    if frame.select(((T < 0) | (T >= as_of) | (A > as_of)).any()).item():
        raise ValueError("Future or unavailable bar")
    tests = {
        "off_grid": T != bucket(T, period),
        "wrong_close": pl.col("close_time") != end(T, period) - 1,
        "early_availability": A <= pl.col("close_time"),
        "invalid_price": pl.any_horizontal((pl.col(PRICES) <= 0) | ~pl.col(PRICES).is_finite()),
        "invalid_ohlc": (pl.col("high") < pl.max_horizontal(PRICES))
        | (pl.col("low") > pl.min_horizontal(PRICES)),
        "invalid_volume": pl.any_horizontal(
            (pl.col(["volume", *EXTRA]) < 0) | ~pl.col(["volume", *EXTRA]).is_finite()
        ),
        "excess_taker": (pl.col("taker_buy_base_asset_volume") > pl.col("volume"))
        | (pl.col("taker_buy_quote_asset_volume") > pl.col("quote_asset_volume")),
        "fractional_trades": pl.col("number_of_trades") % 1 != 0,
    }
    counts = frame.select(expr.sum().alias(name) for name, expr in tests.items()).row(0, named=True)
    invalid = {k: v for k, v in counts.items() if v}
    if invalid:
        raise ValueError(f"Invalid bars: {invalid}")
    if frame["open_time"].n_unique() != frame.height:
        raise ValueError("Duplicate open_time within input")
    return frame.sort("open_time")


def gaps(frame: pl.DataFrame) -> pl.DataFrame:
    prev_end = pl.col("close_time").shift() + 1
    return frame.select(prev_end.alias("from_ms"), T.alias("to_ms")).filter(
        pl.col("from_ms") < pl.col("to_ms")
    )


def aggregate(minutes: pl.DataFrame, period: str) -> pl.DataFrame:
    """Only normalized, unique, sorted 1m data may enter this reducer."""
    grouped = minutes.group_by(bucket(T, period).alias("open_time"), maintain_order=True).agg(
        pl.len().cast(pl.Int64).alias("count"),
        pl.col("open").first(),
        pl.col("high").max(),
        pl.col("low").min(),
        pl.col("close").last(),
        pl.col("volume").sum(),
        pl.col("close_time").last(),
        A.max(),
        *(pl.when(pl.col(n).null_count() == 0).then(pl.col(n).sum()).alias(n) for n in EXTRA),
    )
    return grouped.filter(pl.col("count") * MINUTE == end(T, period) - T).select(list(SCHEMA))


def align(decisions: pl.DataFrame, higher: pl.DataFrame, period: str) -> pl.DataFrame:
    """Expose only completed higher candles. Never carry a candle across a missing close."""
    period = interval(period)
    left = decisions.sort("available_at", maintain_order=True)
    right = higher.sort("available_at", maintain_order=True).select(
        A.alias("seen"),
        T.alias("source"),
        pl.col("close").alias("price"),
        end(pl.col("close_time") + 1, period).alias("expires"),
    )
    joined = left.join_asof(right, left_on="available_at", right_on="seen", strategy="backward")
    valid = A < pl.col("expires")
    return joined.select(
        *left.columns,
        pl.when(valid).then("source").alias(f"{period}_open_time"),
        pl.when(valid).then("price").alias(f"{period}_close"),
        pl.when(valid).then("seen").alias(f"{period}_available_at"),
        (valid & pl.col("source").ne_missing(pl.col("source").shift()))
        .fill_null(False)
        .alias(f"{period}_new"),
    )
