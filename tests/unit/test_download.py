from unittest.mock import Mock

import pytest

from quantlab.data import sources
from quantlab.data.bars import MINUTE
from quantlab.data.catalog import Snapshot
from quantlab.domain.market import timestamp

START = timestamp("2025-01-01")


def response(*indices):
    data = Mock()
    data.json.return_value = [
        [
            START + i * MINUTE,
            "100.01",
            "101.0",
            "99",
            "100.2",
            "21.3",
            START + (i + 1) * MINUTE - 1,
            "2130",
            22,
            "10.1",
            "1010",
            "0",
        ]
        for i in indices
    ]
    return data


def test_download_resume_repair_and_boundaries(tmp_path, monkeypatch):
    calls = Mock(side_effect=[response(0, 1), response(3, 4), response(5, 6), response(2)])
    monkeypatch.setattr(sources.requests.Session, "get", calls)
    monkeypatch.setattr(sources.time, "sleep", lambda _: None)
    sources.download(tmp_path, "demo", "BTCUSDT", START, START + 5 * MINUTE, ["5m"])
    first = Snapshot(tmp_path, "demo")
    assert first.read("5m").is_empty()
    assert first.validate("1m")["gap_count"] == 1
    sources.update(tmp_path, "demo", START + 7 * MINUTE)
    assert sources.update(tmp_path, "demo", START + 7 * MINUTE)["changed_base_partitions"] == 0
    assert sources.update(tmp_path, "demo", repair=True)["valid"]
    snap = Snapshot(tmp_path, "demo")
    assert snap.read("1m").height == 7
    assert snap.read("5m")["volume"][0] == pytest.approx(106.5)
    assert snap.meta["source"] == "binance" and not snap.meta["synthetic"]
    ranges = [
        (c.kwargs["params"]["startTime"], c.kwargs["params"]["endTime"])
        for c in calls.call_args_list
    ]
    assert ranges == [
        (START + i * MINUTE, START + j * MINUTE - 1) for i, j in [(0, 5), (2, 5), (5, 7), (2, 3)]
    ]


def test_overlapping_page_detected(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sources.requests.Session, "get", Mock(side_effect=[response(0, 1), response(1, 2)])
    )
    monkeypatch.setattr(sources.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="overlapping"):
        sources.download(tmp_path, "demo", "ETHUSDT", START, START + 3 * MINUTE)
    assert not (tmp_path / "market/demo/HEAD").exists()


def test_no_open_bar_download(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "now_ms", lambda: START + MINUTE - 1)
    with pytest.raises(ValueError, match="closed bars"):
        sources.download(tmp_path, "demo", "ETHUSDT", START, START + MINUTE)


def swap_response(source, *indices):
    okx = source == "okx"
    rows = [
        [
            str(START + i * MINUTE),
            "100",
            "102",
            "99",
            "101",
            *(["500", "50", "5010", "1"] if okx else ["50", "5010"]),
        ]
        for i in indices
    ]
    data = Mock()
    data.json.return_value = {"code": "0" if okx else "00000", "data": rows[::-1] if okx else rows}
    return data


def test_cache_first_fallback_and_isolation(tmp_path, monkeypatch):
    from quantlab.data.service import resolve
    from quantlab.domain.market import MarketInput

    blocked = sources.requests.HTTPError("451")
    calls = Mock(
        side_effect=[
            blocked,
            swap_response("okx", 0, 1),
            blocked,
            sources.requests.Timeout(),
            swap_response("bitget", 0, 1, 2),
        ]
    )
    monkeypatch.setattr(sources.requests.Session, "get", calls)
    market = MarketInput(dataset="eth", symbol="ETHUSDT", start=START)
    first = resolve(tmp_path, market, 2)
    assert first.meta["exchange"] == "okx"
    assert first.read("1m")["volume"].to_list() == [50, 50]
    assert resolve(tmp_path, market, 2).version == first.version
    assert calls.call_count == 2
    next_snap = resolve(tmp_path, market, 3)
    assert next_snap.meta["source"] == "bitget"
    assert next_snap.meta["dataset"] == "eth-bitget"
    assert next_snap.read("1m").height == 3
    assert Snapshot(tmp_path, "eth").version == first.version
    assert resolve(tmp_path, market, 3).version == next_snap.version
    assert (
        resolve(tmp_path, market.model_copy(update={"version": first.version}), 3).version
        == first.version
    )
    assert [c.args[0].split("/")[2] for c in calls.call_args_list] == [
        "fapi.binance.com",
        "www.okx.com",
        "fapi.binance.com",
        "www.okx.com",
        "api.bitget.com",
    ]
    assert calls.call_args_list[3].kwargs["params"]["before"] == START + 2 * MINUTE - 1


def test_only_missing_minutes_and_local_aggregation(tmp_path, monkeypatch):
    from quantlab.data.service import resolve
    from quantlab.domain.market import MarketInput

    calls = Mock(side_effect=[response(1, 3), response(0), response(2), response(4)])
    monkeypatch.setattr(sources.requests.Session, "get", calls)
    sources.download(tmp_path, "eth", "ETHUSDT", START + MINUTE, START + 4 * MINUTE)
    first = resolve(tmp_path, MarketInput(dataset="eth", start=START), 5)
    assert first.validate("1m")["valid"]
    market = MarketInput(dataset="eth", start=START, interval="5m")
    snap = resolve(tmp_path, market, 1)
    assert snap.read("5m")["volume"][0] == pytest.approx(106.5)
    assert calls.call_count == 4
    for i, c in zip((0, 2, 4), calls.call_args_list[1:], strict=True):
        assert c.kwargs["params"]["startTime"] == START + i * MINUTE
        assert c.kwargs["params"]["endTime"] == START + (i + 1) * MINUTE - 1


def test_backtest_prefetch_and_reuse(tmp_path, monkeypatch):
    from quantlab.application.backtest import prepare_batch
    from quantlab.domain.experiments import Experiment
    from quantlab.domain.market import MarketInput

    def prepare_market(root, market, bars):
        return prepare_batch(
            root,
            Experiment(
                study_id="prefetch", origin="agent", hypothesis="prefetch", market=market, bars=bars
            ),
        )

    calls = Mock(return_value=response(*range(330)))
    monkeypatch.setattr(sources.requests.Session, "get", calls)
    market = MarketInput(dataset="new", symbol="ETHUSDT", start=START + 300 * MINUTE)
    _, info = prepare_market(tmp_path, market, 30)
    assert info["start"] == market.start and info["source"] == "binance"
    assert prepare_market(tmp_path, market, 30)[1] == info
    assert calls.call_count == 1
    assert calls.call_args.kwargs["params"]["startTime"] == START
    assert calls.call_args.kwargs["params"]["endTime"] == START + 330 * MINUTE - 1


def test_exhausted_sources_no_synthetic_substitution(tmp_path, monkeypatch):
    bad = swap_response("okx", 0)
    bad.json.return_value["data"][0][-1] = "0"
    calls = Mock(side_effect=[response(), bad, swap_response("bitget", 1)])
    monkeypatch.setattr(sources.requests.Session, "get", calls)
    with pytest.raises(sources.Unavailable, match="binance.*okx.*bitget"):
        sources.download(tmp_path, "eth", "ETHUSDT", START, START + MINUTE)
    assert not (tmp_path / "market/eth/HEAD").exists()


def test_parallel_readers_fill_once(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    calls = Mock(return_value=response(0, 1))
    monkeypatch.setattr(sources.requests.Session, "get", calls)

    def read(_):
        return sources.download(tmp_path, "eth", "ETHUSDT", START, START + 2 * MINUTE)["version"]

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert len(set(pool.map(read, range(3)))) == 1
    assert calls.call_count == 1


def test_as_of_alignment_fetches_context_and_no_future(tmp_path, monkeypatch):
    from quantlab.data.service import query, resolve
    from quantlab.domain.market import MarketInput

    calls = Mock(return_value=response(*range(7)))
    monkeypatch.setattr(sources.requests.Session, "get", calls)
    market = MarketInput(dataset="eth", symbol="ETHUSDT")
    cutoff = START + 7 * MINUTE + 10
    snap = resolve(tmp_path, market, 2, as_of=cutoff, higher=["5m"])
    frame = query(snap, "1m", limit=2, as_of=cutoff, higher=["5m"])
    assert frame["open_time"].to_list() == [START + 5 * MINUTE, START + 6 * MINUTE]
    assert frame["5m_new"].to_list() == [False, False]
    assert calls.call_args.kwargs["params"]["startTime"] == START
    assert calls.call_args.kwargs["params"]["endTime"] == START + 7 * MINUTE - 1


def test_multiframe_fetch_includes_warmup_per_period(tmp_path, monkeypatch):
    from quantlab.application.backtest import prepare_batch
    from quantlab.domain.experiments import Experiment

    request = Experiment(
        study_id="warmup",
        origin="agent",
        hypothesis="test",
        bars=30,
        market={"dataset": "eth", "symbol": "ETHUSDT", "start": START + 1502 * MINUTE},
        confirm=["3m", "5m"],
    )
    calls = Mock(side_effect=[response(*range(1000)), response(*range(1000, 1532))])
    monkeypatch.setattr(sources.requests.Session, "get", calls)
    monkeypatch.setattr(sources.time, "sleep", lambda _: None)
    _, metadata = prepare_batch(tmp_path, request)
    assert calls.call_args_list[0].kwargs["params"]["startTime"] == START
    assert calls.call_args_list[-1].kwargs["params"]["endTime"] == START + 1532 * MINUTE - 1
    assert metadata["start"] == request.market.start
    assert prepare_batch(tmp_path, request)[1] == metadata
    assert calls.call_count == 2
