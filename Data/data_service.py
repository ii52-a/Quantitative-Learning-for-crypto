"""Compatibility boundary for saved SQLite studies. New requests use QuantLab snapshots."""

from dataclasses import dataclass

import pandas as pd
from binance.client import Client

from .database import DatabaseConfig, DatabaseManager
from .kline_aggregator import ALIASES, KlineAggregator
from .rate_limiter import shared

INTERVAL_MAP = {
    x.replace("m", "min"): x
    for x in ("1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d", "3d", "1w")
}
SECOND_INTERVAL_TO_SECONDS = {}


def kline_duration(interval):
    # Legacy intervals use fixed-duration weeks, not calendar offsets.
    if interval.endswith("w"):
        interval = f"{int(interval[:-1]) * 7}d"
    return pd.Timedelta(pd.tseries.frequencies.to_offset(interval).nanos, unit="ns")


@dataclass
class DataServiceConfig:
    enable_rate_limit: bool = True


class DataSourceError(RuntimeError):
    pass


class RegionRestrictedError(DataSourceError):
    pass


def merge(*frames):
    rows = [f for f in frames if not f.empty]
    if not rows:
        return pd.DataFrame()
    data = pd.concat(rows)
    return data[~data.index.duplicated(keep="last")].sort_index()


def snapshot_frame(snapshot, bars, interval):
    """Use the same UTC index and provenance for selection, replay and holdout."""
    result = pd.DataFrame(bars.to_dicts())
    if result.empty:
        return result
    result.index = pd.to_datetime(result.pop("open_time"), unit="ms", utc=True)
    ref = dict(
        dataset=snapshot.meta["dataset"], source=snapshot.meta["source"], version=snapshot.version
    )
    result.attrs.update(
        source=ref["source"],
        version=ref["version"],
        snapshot={**ref, "synthetic": snapshot.meta["synthetic"]},
        selection_source=dict(
            **ref, kind="snapshot", symbol=snapshot.meta["symbol"], interval=interval
        ),
    )
    return result


class UnifiedDataService:
    MAX_API_LIMIT = 1000

    def __init__(self, config=None):
        self.db_manager = DatabaseManager(DatabaseConfig())
        self._rate_limiter = shared() if config is None or config.enable_rate_limit else None
        self.client = None

    def _get_client(self):
        if self.client is None:
            self.client = Client(ping=False, requests_params={"timeout": 15})
        return self.client

    def _close_client(self):
        if self.client:
            self.client.close_connection()
            self.client = None

    def _fetch_history_page(self, operation, stop, **params):
        for attempt in range(3):
            if self._rate_limiter:
                self._rate_limiter.wait(stop)
            if stop and stop():
                raise InterruptedError("已取消")
            try:
                return self._get_client().futures_klines(**params)
            except Exception as exc:
                code = getattr(exc, "status_code", None)
                if code == 451 or "restricted location" in str(exc).lower():
                    raise RegionRestrictedError(str(exc)) from exc
                if code != 429 or not self._rate_limiter:
                    raise
                self._rate_limiter.cooldown(float(exc.response.headers.get("Retry-After", 3)))
                if attempt == 2:
                    raise

    def save_to_database(self, data, symbol, interval, replace=True):
        if data.empty:
            return
        frame = data.rename(columns=ALIASES).copy()
        frame["timestamp"] = frame.index.as_unit("ms").asi8
        frame["close_time"] = frame.timestamp + kline_duration(interval).value // 1000000 - 1
        frame = frame.reindex(
            columns=[
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "close_time",
                *ALIASES.values(),
            ]
        )
        self.db_manager.save(frame, symbol, interval, replace)

    def get_klines_from_database(self, symbol, interval, count, end=None):
        last = (end if end is not None else pd.Timestamp.now(tz="UTC")) - kline_duration(interval)
        return self.db_manager.read(symbol, interval, count, last.value // 1000000).rename(
            columns=ALIASES
        )

    def _get_base_data_for_aggregation(self, symbol, interval, count, end):
        size = kline_duration(interval) // kline_duration("1min")
        return self.get_klines_from_database(symbol, "1min", (count + 1) * size, end)

    def get_klines_via_aggregation(self, symbol, interval, count, end=None):
        raw = self._get_base_data_for_aggregation(symbol, interval, count, end)
        if raw.empty or interval == "1min":
            return raw
        rows = KlineAggregator.aggregate(raw, interval).tail(count)
        self.save_to_database(rows, symbol, interval, False)
        return rows

    def _remote(self, symbol, interval, first, last, count, stop):
        records = self._fetch_history_page(
            "history",
            stop,
            symbol=symbol,
            interval=INTERVAL_MAP[interval],
            startTime=first.value // 1000000,
            endTime=last.value // 1000000,
            limit=count,
        )
        if not records:
            return pd.DataFrame()
        rows = pd.DataFrame(
            [row[:11] for row in records],
            columns=[
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "close_time",
                *ALIASES.values(),
            ],
        ).apply(pd.to_numeric)
        rows.index = pd.to_datetime(rows.pop("timestamp"), unit="ms", utc=True)
        return rows.sort_index().loc[first:last]

    def get_klines_from_api_batch(self, symbol, interval, count, end=None, stop=None):
        step = kline_duration(interval)
        last = (end or pd.Timestamp.now(tz="UTC")).floor(step) - step
        first = last - (count - 1) * step
        pages = []
        while first <= last:
            n = min(self.MAX_API_LIMIT, (last - first) // step + 1)
            page = self._remote(symbol, interval, first, first + (n - 1) * step, n, stop)
            if page.empty:
                break
            pages.append(page)
            first += n * step
        return merge(*pages)

    def _sqlite_source(self, symbol, interval):
        path, table = self.db_manager.location(symbol, interval)
        return dict(
            kind="sqlite", path=str(path.resolve()), table=table, symbol=symbol, interval=interval
        )

    def get_klines(
        self, symbol, interval, count, prefer_database=True, end_time=None, should_stop=None
    ):
        local = self.get_klines_from_database(symbol, interval, count, end_time)
        if len(local) < count and interval != "1min":
            local = merge(
                self.get_klines_via_aggregation(symbol, interval, count, end_time), local
            ).tail(count)
        if len(local) >= count and prefer_database:
            local.attrs["selection_source"] = self._sqlite_source(symbol, interval)
            return local
        if local.empty and symbol.endswith("USDT") and interval in INTERVAL_MAP:
            from quantlab.data.service import resolve
            from quantlab.domain.market import MarketInput
            from quantlab.infrastructure.settings import workspace

            cutoff = end_time.value // 1000000 if end_time is not None else None
            market = MarketInput(
                dataset=symbol.lower() + "-perp", symbol=symbol, interval=INTERVAL_MAP[interval]
            )
            snap = resolve(workspace(), market, count, as_of=cutoff)
            frame = snap.query(market.interval, as_of=cutoff, limit=count)
            return snapshot_frame(snap, frame, interval)
        try:
            remote = self.get_klines_from_api_batch(symbol, interval, count, end_time, should_stop)
            self.save_to_database(remote, symbol, interval)
            local = merge(local, remote).tail(count)
        except InterruptedError:
            raise
        except (RuntimeError, TimeoutError, OSError):
            if local.empty:
                raise
        if len(local) < count:
            local.attrs["data_warning"] = f"请求 {count} 根，仅有 {len(local)} 根"
        local.attrs["selection_source"] = self._sqlite_source(symbol, interval)
        return local

    def get_backtest_data(self, symbol, interval, count, should_stop=None):
        return self.get_klines(symbol, interval, count + 350, should_stop=should_stop)

    def get_test_window(
        self,
        symbol,
        interval,
        start,
        end,
        should_stop=None,
        status_callback=None,
        progress_callback=None,
        selection_source=None,
    ):
        step = kline_duration(interval)
        end = min(end, pd.Timestamp.now(tz="UTC")).floor(step)
        expected = pd.date_range(start, end, freq=step, inclusive="left")
        if not len(expected) or start.floor(step) != start:
            raise DataSourceError("无完整测试区间")
        if selection_source is not None:
            if selection_source.get("kind") == "snapshot":
                from quantlab.data.catalog import Snapshot
                from quantlab.infrastructure.settings import workspace

                snap = Snapshot(
                    workspace(), selection_source["dataset"], selection_source["version"]
                )
                if (
                    selection_source["source"] != snap.meta["source"]
                    or selection_source["symbol"] != symbol
                    or snap.meta["symbol"] != symbol
                    or selection_source["interval"] != interval
                ):
                    raise DataSourceError("选参与留出行情来源不一致")
                rows = snap.read(
                    INTERVAL_MAP[interval], start.value // 1000000, end.value // 1000000
                )
                if rows.is_empty() or (rows["available_at"] > rows["close_time"] + 1).any():
                    raise DataSourceError("选参快照缺少及时可用的留出行情")
                result = snapshot_frame(snap, rows, interval)
            else:
                if selection_source != self._sqlite_source(symbol, interval):
                    raise DataSourceError("选参与留出行情来源不一致")
                result = self.get_klines_from_database(symbol, interval, len(expected), end)
            if not expected.equals(result.index):
                raise DataSourceError("选参来源未覆盖完整留出区间，请更新行情并重新选参")
            result.attrs["selection_source"] = selection_source
            return result
        self.get_klines_via_aggregation(symbol, interval, len(expected), end)
        local = self.get_klines_from_database(symbol, interval, len(expected), end)
        missing = expected.difference(local.index)
        if status_callback:
            status_callback(f"需补齐 {len(missing)} 根")
        while len(missing):
            first = missing[0]
            last = missing[missing <= first + (self.MAX_API_LIMIT - 1) * step][-1]
            page = self._remote(
                symbol, interval, first, last, (last - first) // step + 1, should_stop
            )
            self.save_to_database(page, symbol, interval, False)
            missing = missing[missing > last]
            if progress_callback:
                progress_callback(len(expected) - len(missing), len(expected))
        result = self.get_klines_from_database(symbol, interval, len(expected), end)
        covered = expected.intersection(result.index)
        if len(covered) != len(expected):
            raise DataSourceError(f"测试行情不完整 {len(covered)}/{len(expected)}")
        return result.loc[expected]


def get_data_service(config=None):
    return UnifiedDataService(config)
