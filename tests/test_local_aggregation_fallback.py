from datetime import timedelta

import pandas as pd
import pytest

from Data.database import DatabaseConfig, DatabaseManager
from Data.data_service import DataServiceConfig, DataSourceError, RegionRestrictedError, UnifiedDataService
from Data.kline_aggregator import KlineAggregator


def minute_bars(count=30):
    return pd.DataFrame({
        "open": range(100, 100 + count),
        "high": range(102, 102 + count),
        "low": range(99, 99 + count),
        "close": range(101, 101 + count),
        "volume": [2] * count,
    }, index=pd.date_range("2026-01-01", periods=count, freq="min", tz="UTC"))


def test_sqlite_aliases_preserve_extended_statistics():
    data = minute_bars()
    for name in ("quote_volume", "trades", "taker_buy_base", "taker_buy_quote"):
        data[name] = 3
    result = KlineAggregator.aggregate(data, "15min")
    assert len(result) == 2
    assert result.iloc[0]["open"] == 100
    assert result.iloc[0]["close"] == 115
    assert result.iloc[0]["high"] == 116
    assert result.iloc[0]["low"] == 99
    assert result.iloc[0]["volume"] == 30
    for name in ("quote_asset_volume", "number_of_trades",
                 "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume"):
        assert result.iloc[0][name] == 45


def test_ohlcv_only_and_api_string_statistics():
    data = minute_bars()
    result = KlineAggregator.aggregate(data, "15min")
    assert set(result.columns) == set(data.columns)
    data["quote_asset_volume"] = "3.5"
    assert KlineAggregator.aggregate(data, "15min").iloc[0]["quote_asset_volume"] == 52.5
    with pytest.raises(ValueError, match="close"):
        KlineAggregator.aggregate(data.drop(columns="close"), "15min")


@pytest.fixture
def service(tmp_path):
    svc = UnifiedDataService(DataServiceConfig(enable_rate_limit=False))
    svc.db_manager = DatabaseManager(DatabaseConfig(base_dir=tmp_path))
    svc.save_to_database(minute_bars(), "TEST", "1min")
    return svc


@pytest.mark.parametrize("prefer_db", [True, False])
@pytest.mark.parametrize("failure", ["restricted", "empty", "timeout"])
def test_fallback_keeps_aggregation_without_target_table(service, monkeypatch, prefer_db, failure):
    def api(*args):
        if failure == "restricted":
            raise RegionRestrictedError("restricted location")
        if failure == "timeout":
            raise TimeoutError("timeout")
        return pd.DataFrame()
    monkeypatch.setattr(service, "get_klines_from_api_batch", api)
    result = service.get_klines("TEST", "15min", 5000, prefer_database=prefer_db)
    assert len(result) == 2
    assert result.index.is_unique
    assert "5000" in result.attrs["data_warning"]
    assert result.iloc[0]["close"] == 115


def test_sufficient_local_aggregation_never_calls_api(service, monkeypatch):
    def forbidden(*args):
        pytest.fail("Local data was sufficient; API should not be called")
    monkeypatch.setattr(service, "get_klines_from_api_batch", forbidden)
    assert len(service.get_klines("TEST", "15min", 2)) == 2


def test_no_local_data_preserves_region_error(service, monkeypatch):
    def denied(*args):
        raise RegionRestrictedError("restricted location")
    monkeypatch.setattr(service, "get_klines_from_api_batch", denied)
    with pytest.raises(RegionRestrictedError):
        service.get_klines("MISSING", "15min", 5000)


@pytest.mark.parametrize("limit", [500, 5000])
def test_region_error_at_client_creation_is_not_swallowed(service, monkeypatch, limit):
    def denied():
        raise RuntimeError("Service unavailable from a restricted location")
    monkeypatch.setattr(service, "_get_client", denied)
    with pytest.raises(RegionRestrictedError):
        service.get_klines_from_api_batch("TEST", "15min", limit)


def test_remote_overlap_replaces_local_without_duplicate_bars(service, monkeypatch):
    remote = KlineAggregator.aggregate(minute_bars(), "15min").tail(1)
    remote.loc[:, "close"] = 999
    monkeypatch.setattr(service, "get_klines_from_api_batch", lambda *args: remote)
    result = service.get_klines("TEST", "15min", 3)
    assert len(result) == 2
    assert result.iloc[-1]["close"] == 999
    assert result.index.is_unique


def test_aggregation_is_saved_and_next_read_skips_recomputation(service, monkeypatch):
    first = service.get_klines("TEST", "15min", 2)
    stored = service.get_klines_from_database("TEST", "15min", 2)
    assert len(stored) == 2
    pd.testing.assert_frame_equal(first[["open", "close", "volume"]],
                                  stored[["open", "close", "volume"]],
                                  check_dtype=False, check_names=False, check_freq=False)
    def forbidden(*args):
        pytest.fail("Persisted candles should be read without aggregation or API")
    monkeypatch.setattr(service, "get_klines_via_aggregation", forbidden)
    monkeypatch.setattr(service, "get_klines_from_api_batch", forbidden)
    assert len(service.get_klines("TEST", "15min", 2)) == 2


def test_aggregation_preserves_existing_target_candle(service):
    direct = KlineAggregator.aggregate(minute_bars(), "15min").head(1)
    direct.loc[:, "close"] = 777
    service.save_to_database(direct, "TEST", "15min")
    result = service.get_klines("TEST", "15min", 2)
    assert result.iloc[0]["close"] == 777
    stored = service.get_klines_from_database("TEST", "15min", 2)
    assert len(stored) == 2
    assert stored.iloc[0]["close"] == 777


def test_partial_and_gapped_candles_are_not_persisted(service, monkeypatch):
    data = minute_bars(47).iloc[1:].drop(minute_bars(47).index[20])
    # 00:00 starts late, 00:15 has a gap, 00:30 is complete, 00:45 ends early.
    monkeypatch.setattr(service, "_get_base_data_for_aggregation", lambda *args: data)
    result = service.get_klines_via_aggregation("TEST", "15min", 10)
    assert list(result.index) == [pd.Timestamp("2026-01-01 00:30", tz="UTC")]
    assert len(service.get_klines_from_database("TEST", "15min", 10)) == 1


def test_client_does_not_ping_spot_api_before_futures_request(service, monkeypatch):
    import Data.data_service as module
    calls = []
    sentinel = object()
    def client(**kwargs):
        calls.append(kwargs)
        return sentinel
    monkeypatch.setattr(module, "Client", client)
    assert service._get_client() is sentinel
    assert calls[0]["ping"] is False


def test_selection_cutoff_and_holdout_do_not_overlap(service, monkeypatch):
    boundary = pd.Timestamp("2026-01-01 00:15", tz="UTC")
    end = pd.Timestamp("2026-01-01 00:45:30", tz="UTC")
    selected = service.get_klines("TEST", "15min", 1, end_time=boundary)
    assert selected.index[-1] + timedelta(minutes=15) == boundary

    def raw_candle(timestamp):
        start = timestamp.value // 1_000_000
        return [start, "100", "101", "99", "100", "1", start + 899999, "100", 1, "1", "100", "0"]

    calls = []

    class Client:
        def futures_klines(self, **params):
            calls.append(params)
            return [raw_candle(boundary + timedelta(minutes=15)), raw_candle(end.floor("15min"))]

    monkeypatch.setattr(service, "_get_client", Client)
    test = service.get_test_window("TEST", "15min", boundary, end)
    assert list(test.index) == list(pd.date_range(boundary, periods=2, freq="15min"))
    assert selected.index.intersection(test.index).empty
    assert calls[0]["startTime"] == calls[0]["endTime"] == test.index[-1].value // 1_000_000
    service.get_test_window("TEST", "15min", boundary, end)
    assert len(calls) == 1  # Cached closed candles cover the second request.
    restarted = UnifiedDataService(DataServiceConfig(enable_rate_limit=False))
    restarted.db_manager = service.db_manager
    monkeypatch.setattr(restarted, "_get_client", lambda: pytest.fail("已落库行情不应再次联网"))
    reused = restarted.get_test_window("TEST", "15min", boundary, end)
    pd.testing.assert_frame_equal(reused[["open", "high", "low", "close", "volume"]],
                                  test[["open", "high", "low", "close", "volume"]])


def test_holdout_reports_missing_candles_instead_of_using_a_shortened_window(service, monkeypatch):
    class Client:
        def futures_klines(self, **params):
            return []

    monkeypatch.setattr(service, "_get_client", Client)
    with pytest.raises(DataSourceError, match="1/2"):
        service.get_test_window("TEST", "15min", pd.Timestamp("2026-01-01 00:15Z"),
                                pd.Timestamp("2026-01-01 00:45Z"))


def test_holdout_merges_nearby_gaps_and_waits_for_next_request(service, monkeypatch):
    from types import SimpleNamespace
    from Data import rate_limiter
    from Data.rate_limiter import RateLimiter, RateLimitConfig

    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(rate_limiter, "time", SimpleNamespace(
        monotonic=lambda: now[0], time=lambda: now[0], sleep=sleep,
    ))
    service._rate_limiter = RateLimiter(RateLimitConfig(requests_per_second=1, min_request_interval=0))
    monkeypatch.setattr(service, "MAX_API_LIMIT", 4)
    start = pd.Timestamp("2026-01-02 00:00Z")
    end = start + timedelta(minutes=8)
    local = minute_bars(8)
    local.index = pd.date_range(start, periods=8, freq="min")
    service.save_to_database(local.iloc[[1, 3, 5]], "TEST", "1min")
    calls = []

    class Client:
        def futures_klines(self, **params):
            calls.append((now[0], params))
            return [
                [timestamp, "200", "201", "199", "200", "1", timestamp + 59999, "200", 1, "1", "200", "0"]
                for timestamp in range(params["startTime"], params["endTime"] + 1, 60_000)
            ]

    monkeypatch.setattr(service, "_get_client", Client)
    frame = service.get_test_window("TEST", "1min", start, end)
    assert list(frame.index) == list(local.index)
    assert frame.iloc[[1, 3, 5]]["close"].tolist() == local.iloc[[1, 3, 5]]["close"].tolist()
    assert [params["limit"] for _, params in calls] == [3, 4]
    assert calls[1][0] - calls[0][0] >= 1
    service.get_test_window("TEST", "1min", start, end)
    assert len(calls) == 2


@pytest.mark.parametrize("cancel", [False, True])
def test_history_cooldown_is_shared_and_wait_is_cancellable(monkeypatch, cancel):
    from types import SimpleNamespace
    from Data import rate_limiter

    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(rate_limiter, "_global_rate_limiter", None)
    monkeypatch.setattr(rate_limiter, "time", SimpleNamespace(
        monotonic=lambda: now[0], time=lambda: now[0], sleep=sleep,
    ))
    first = UnifiedDataService()
    reopened = UnifiedDataService()
    calls = []

    class TooManyRequests(Exception):
        status_code = 429
        response = SimpleNamespace(headers={"Retry-After": "3"})

    class Client:
        def futures_klines(self, **params):
            calls.append(now[0])
            if len(calls) == 1:
                raise TooManyRequests()
            return []

    monkeypatch.setattr(first, "_get_client", Client)
    monkeypatch.setattr(reopened, "_get_client", Client)
    if cancel:
        with pytest.raises(InterruptedError):
            first._fetch_history_page("holdout_klines", lambda: now[0] >= 0.2)
        assert calls == [0]
        assert reopened._fetch_history_page("holdout_klines", None) == []
    else:
        assert first._fetch_history_page("holdout_klines", None) == []
    assert len(calls) == 2
    assert calls[1] >= 3
