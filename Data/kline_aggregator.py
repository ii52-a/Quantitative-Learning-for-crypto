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
        expected = pd.Timedelta(interval) // pd.Timedelta(minutes=1)
        for key in ALIASES.values():
            if key in frame:
                frame[key] = pd.to_numeric(frame[key])
                ops[key] = lambda x: x.sum(min_count=expected)
        grouped = frame.resample(interval, origin="epoch")
        return grouped.agg(ops).loc[grouped.size() == expected]
