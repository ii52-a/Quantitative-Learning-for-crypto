"""Legacy field aliases with complete UTC minute buckets."""

import pandas as pd

ALIASES = dict(
    quote_volume="quote_asset_volume",
    trades="number_of_trades",
    taker_buy_base="taker_buy_base_asset_volume",
    taker_buy_quote="taker_buy_quote_asset_volume",
)


class KlineAggregator:
    @staticmethod
    def aggregate(data, interval):
        ops = dict(open="first", high="max", low="min", close="last", volume="sum")
        for key in ops:
            if key not in data:
                raise ValueError(f"Missing {key}")
        frame = data.rename(columns=ALIASES).sort_index()
        if frame.index.has_duplicates or not frame.index.equals(frame.index.floor("min")):
            raise ValueError("Expected distinct minute opens")
        if interval == "1w":
            # Week opens are Mondays at 00:00 UTC.
            buckets = frame.index.normalize() - pd.to_timedelta(frame.index.weekday, unit="D")
            expected = 10080
        else:
            buckets = frame.index.floor(interval)
            expected = pd.tseries.frequencies.to_offset(interval).nanos // 60_000_000_000
        for key in ALIASES.values():
            if key in frame:
                frame[key] = pd.to_numeric(frame[key])
                ops[key] = lambda x: x.sum(min_count=expected)
        grouped = frame.groupby(buckets)
        return grouped.agg(ops).loc[grouped.size() == expected]
