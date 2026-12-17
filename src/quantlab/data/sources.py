"""Offline fixtures, read-only import and public futures minute history."""

import re
import sqlite3
import time
from contextlib import closing
from itertools import pairwise
from pathlib import Path

import polars as pl
import requests
from filelock import FileLock
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from quantlab.domain.market import SOURCES, interval

from .bars import MINUTE, SCHEMA, gaps, normalize, now_ms
from .catalog import Snapshot, dataset_path, ingest, write

ENDPOINT = "https://fapi.binance.com/fapi/v1/klines"


def sample(count: int, start: int) -> pl.DataFrame:
    from .synthetic import synthetic_bars

    raw = synthetic_bars(count, minutes=1)
    offset = pl.Series("open_time", range(start, start + count * MINUTE, MINUTE))
    return pl.DataFrame({k: raw[k].to_numpy() for k in raw if k != "close_time"}).with_columns(
        offset
    )


def import_file(path: Path, period: str):
    """No user SQL, no writes to the legacy database."""
    period = interval(period)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".csv":
        try:
            return "csv", pl.read_csv(path, glob=False, infer_schema=False)
        except pl.exceptions.PolarsError as exc:
            raise ValueError(f"Malformed CSV: {exc}") from exc
    if path.suffix.lower() not in (".sqlite", ".sqlite3", ".db"):
        raise ValueError("Expected .csv, .db, .sqlite or .sqlite3")
    legacy = {"1w": "1W", "1mo": "1ME"}.get(period, period.replace("m", "min"))
    candidates = ["kline"] if period == "1m" else [f"kline_{legacy}", f"kline_{period}"]
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("PRAGMA query_only=ON")
        tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        for table in candidates:
            if table in tables:
                return "sqlite", pl.read_database(
                    f'SELECT * FROM "{table}"', conn, infer_schema_length=None
                )
    raise ValueError(f"No legacy table for {period}, expected {candidates}")


class Unavailable(RuntimeError):
    """The exchange could not serve the requested range."""


class InvalidPage(RuntimeError):
    """A non-progressing Binance response."""


def pages(session, symbol, start, stop):
    """Fetch [start, stop), always advancing past the final open of the previous page."""
    cursor = start
    while cursor < stop:
        response = session.get(
            ENDPOINT,
            params={
                "symbol": symbol,
                "interval": "1m",
                "startTime": cursor,
                "endTime": stop - 1,
                "limit": 1000,
            },
            timeout=(5, 30),
        )
        response.raise_for_status()
        rows = response.json()
        if not isinstance(rows, list) or not rows:
            raise Unavailable(f"No klines returned for {symbol} at {cursor}")
        if any(not isinstance(row, list) or len(row) != 12 for row in rows):
            raise Unavailable("Malformed Binance response")
        times = [int(row[0]) for row in rows]
        if times[0] < cursor or times[-1] >= stop or any(a >= b for a, b in pairwise(times)):
            raise InvalidPage("Unordered, overlapping or out-of-range Binance page")
        yield pl.DataFrame([row[:11] for row in rows], schema=list(SCHEMA)[:11], orient="row")
        cursor = times[-1] + MINUTE
        if cursor < stop:
            time.sleep(0.3)


def swap_pages(session, source, symbol, start, stop):
    if not symbol.endswith("USDT") or not symbol[:-4].isalnum():
        raise Unavailable("Fallback requires a USDT perpetual symbol")
    okx = source == "okx"
    cursor = start
    while cursor < stop:
        count = min(100 if okx else 200, (stop - cursor) // MINUTE)
        end = cursor + count * MINUTE
        if okx:
            url = "https://www.okx.com/api/v5/market/history-candles"
            params = dict(instId=f"{symbol[:-4]}-USDT-SWAP", bar="1m", before=cursor - 1, after=end)
        else:
            url = "https://api.bitget.com/api/v2/mix/market/history-candles"
            params = dict(
                symbol=symbol,
                productType="USDT-FUTURES",
                granularity="1m",
                startTime=cursor,
                endTime=end,
            )
        response = session.get(url, params={**params, "limit": count}, timeout=(5, 30))
        response.raise_for_status()
        body = response.json()
        rows = body.get("data") if isinstance(body, dict) else None
        if not isinstance(rows, list) or not rows or body.get("code") != ("0" if okx else "00000"):
            raise Unavailable(f"No valid {source} candles at {cursor}")
        if any(not isinstance(row, list) or len(row) != (9 if okx else 7) for row in rows):
            raise Unavailable(f"Malformed {source} page")
        if okx:
            if any(row[8] != "1" for row in rows):
                raise Unavailable("Unconfirmed OKX candle")
            # vol is contracts, volCcy is base units, volCcyQuote is USDT.
            rows = [row[:5] + row[6:8] for row in reversed(rows)]
        times = [int(row[0]) for row in rows]
        if times != list(range(cursor, end, MINUTE)):
            raise Unavailable(f"Incomplete or unordered {source} page at {cursor}")
        yield pl.DataFrame(rows, schema=[*list(SCHEMA)[:6], "quote_asset_volume"], orient="row")
        cursor = end
        if cursor < stop:
            time.sleep(0.12)


def missing_ranges(snapshot, start, stop):
    """Return only uncovered minute spans, including leading and trailing gaps."""
    if snapshot is None:
        return [(start, stop)]
    files = snapshot.files("1m", start, stop)
    if not files:
        return [(start, stop)]
    frame = (
        pl.scan_parquet(files, hive_partitioning=False)
        .select("open_time", "close_time")
        .filter(pl.col("open_time").is_between(start, stop, closed="left"))
        .collect()
    )
    if frame.is_empty():
        return [(start, stop)]
    ranges = [
        (start, frame["open_time"][0]),
        *gaps(frame).iter_rows(),
        (frame["close_time"][-1] + 1, stop),
    ]
    return [(first, last) for first, last in ranges if first < last]


def _validated_pages(session, source, symbol, first, last, strict):
    cursor = first
    stream = (
        pages(session, symbol, first, last)
        if source == "binance"
        else swap_pages(session, source, symbol, first, last)
    )
    try:
        for raw in stream:
            page = normalize(raw, "1m", now_ms())
            if strict and (page["open_time"][0] != cursor or not gaps(page).is_empty()):
                raise Unavailable(f"Missing minutes from {cursor}")
            cursor = page["open_time"][-1] + MINUTE
            yield page
    except InvalidPage as exc:
        if not strict:
            raise
        raise Unavailable(str(exc)) from exc
    except (requests.RequestException, ValueError, TypeError, pl.exceptions.PolarsError) as exc:
        raise Unavailable(str(exc)) from exc


def _fill(root, name, symbol, source, ranges, periods, strict):
    with requests.Session() as session:
        retry = Retry(
            total=2,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods={"GET"},
        )
        session.mount("https://", HTTPAdapter(max_retries=retry))
        batch = []
        for first, last in ranges:
            for page in _validated_pages(session, source, symbol, first, last, strict):
                batch.append(page)
                if len(batch) == 45:
                    result = ingest(root, name, symbol, source, pl.concat(batch), periods=periods)
                    batch.clear()
        if batch:
            result = ingest(root, name, symbol, source, pl.concat(batch), periods=periods)
    return result


def download(root, name, symbol, start, stop, periods=(), *, strict=False, pinned=False):
    if not re.fullmatch("[A-Z0-9_]{2,32}", symbol):
        raise ValueError("Expected uppercase exchange symbol")
    periods = [interval(period) for period in periods]
    cutoff = now_ms() // MINUTE * MINUTE
    stop = cutoff if stop is None else stop
    if (
        start is None
        or start < 0
        or start % MINUTE
        or stop % MINUTE
        or stop > cutoff
        or start >= stop
    ):
        raise ValueError("Use a nonempty, minute-aligned range of closed bars")
    path = dataset_path(root, name)
    path.mkdir(parents=True, exist_ok=True)
    # Serialize cache checks and HTTP fills per logical dataset. Snapshot reads and
    # publication use independent paths, so pinned replays never wait for HTTP.
    with FileLock(path / ".fetch.lock"):
        return _cached_download(root, name, symbol, start, stop, periods, strict, pinned)


def _cached_download(root, name, symbol, start, stop, periods, strict, pinned):
    primary = Snapshot(root, name) if (dataset_path(root, name) / "HEAD").exists() else None
    if primary and (primary.meta["source"] not in SOURCES or primary.meta["symbol"] != symbol):
        raise ValueError("Download requires a matching exchange dataset")
    venues = [primary.meta["source"]] if pinned and primary else SOURCES
    attempts = []
    errors = []
    for source in venues:
        target = name
        snap = primary
        if primary and primary.meta["source"] != source:
            target = f"{name[:72]}-{source}"
            snap = (
                Snapshot(root, target) if (dataset_path(root, target) / "HEAD").exists() else None
            )
            if snap and (snap.meta["source"] != source or snap.meta["symbol"] != symbol):
                errors.append(f"{source}: dataset name conflict")
                continue
        ranges = missing_ranges(snap, start, stop)
        if not ranges:
            if set(periods) - set(snap.meta["partitions"]):
                return write(root, target, periods)
            return {**snap.describe(), "changed_base_partitions": 0}
        attempts.append((source, ranges))
    for source, ranges in attempts:
        # A long download may have checkpointed the original venue before failing.
        if not primary and (dataset_path(root, name) / "HEAD").exists():
            primary = Snapshot(root, name)
        target = (
            name if not primary or primary.meta["source"] == source else f"{name[:72]}-{source}"
        )
        try:
            return _fill(root, target, symbol, source, ranges, periods, strict)
        except Unavailable as exc:
            errors.append(f"{source}: {exc}")
    raise Unavailable(" | ".join(errors))


def update(root, name, stop=None, *, repair=False):
    snapshot = Snapshot(root, name)
    if snapshot.meta["source"] not in SOURCES:
        raise ValueError("Re-import local rows instead.")
    symbol = snapshot.meta["symbol"]
    info = snapshot.describe()["intervals"]["1m"]
    if repair:
        download(root, name, symbol, info["first"], info["last"] + MINUTE, pinned=True)
        return Snapshot(root, name).validate("1m")
    start = info["last"] + MINUTE
    end = stop if stop is not None else now_ms() // MINUTE * MINUTE
    if start == end:
        return {**snapshot.describe(), "changed_base_partitions": 0}
    return download(root, name, symbol, start, end, pinned=True)


def experiment_sample(root, count):
    """Pin a reproducible offline input. Never replace an existing user dataset."""
    from quantlab.domain.market import MarketInput, timestamp

    name = f"quantlab-synthetic-v1-{count}"
    path = dataset_path(root, name)
    path.mkdir(exist_ok=True, parents=True)
    with FileLock(path / ".sample.lock", timeout=60):
        if not (path / "HEAD").exists():
            ingest(
                root,
                name,
                "ETHUSDT",
                "sample",
                sample(count, timestamp("2025-01-01")),
                synthetic=True,
                create_only=True,
            )
        snap = Snapshot(root, name)
        if (
            snap.meta["source"] != "sample"
            or not snap.meta["synthetic"]
            or snap.meta["symbol"] != "ETHUSDT"
            or snap.describe()["intervals"]["1m"]["rows"] != count
        ):
            raise ValueError("Synthetic dataset name already in use")
    return MarketInput(dataset=name, version=snap.version, interval="1m")
