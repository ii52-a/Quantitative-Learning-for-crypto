import numpy as np
import pandas as pd


def synthetic_bars(count: int, minutes: int = 30) -> pd.DataFrame:
    """Integer-cent waves plus deterministic noise, anchored at midnight UTC."""
    index = pd.date_range(
        "2025-01-01", periods=count, freq=f"{minutes}min", tz="UTC", name="timestamp"
    )
    i = np.arange(count, dtype=np.int64)
    cents = 200000 + 24 * (40 - abs(i % 80 - 40)) + 17 * abs(i % 34 - 17) + (i * 173 % 251)
    close = cents / 100
    prices = np.r_[close[0], close[:-1]]
    volume = 10 + i % 7
    close_ms = index.as_unit("ms").asi8 + minutes * 60_000 - 1
    return pd.DataFrame(
        {
            "open": prices,
            "high": np.maximum(prices, close) + 1,
            "low": np.minimum(prices, close) - 1,
            "close": close,
            "volume": volume,
            "close_time": pd.to_datetime(close_ms, unit="ms", utc=True),
            "quote_asset_volume": volume * close,
            "number_of_trades": 20 + i % 11,
            "taker_buy_base_asset_volume": volume / 2,
            "taker_buy_quote_asset_volume": volume * close / 2,
        },
        index=index,
    )
