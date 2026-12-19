"""Market CLI. Import the columnar runtime only for data commands."""

from pathlib import Path
from typing import Annotated

import typer

from quantlab.infrastructure.settings import workspace

from .output import Compact, emit

data = typer.Typer(
    help="Versioned bars. Exchange queries fetch missing closed bars. Versions are offline."
)
Dataset = Annotated[str, typer.Option("--dataset", help="Local dataset name")]
Start = Annotated[
    str | None, typer.Option("--from", help="Inclusive UTC ISO time or epoch milliseconds")
]
Stop = Annotated[
    str | None, typer.Option("--to", help="Exclusive UTC ISO time or epoch milliseconds")
]
Intervals = Annotated[
    list[str] | None, typer.Option("--interval", help="Repeat for each output interval")
]


@data.command("sample")
def sample_data(
    dataset: Dataset = "demo",
    symbol: str = "ETHUSDT",
    bars: int = typer.Option(10080, min=1, max=1_000_000),
    start: Start = "2025-01-01",
    periods: Intervals = None,
    json_output: Compact = False,
):
    """Generate deterministic offline minute candles."""
    from quantlab.data.catalog import ingest
    from quantlab.data.sources import sample
    from quantlab.domain.market import timestamp

    emit(
        ingest(
            workspace(),
            dataset,
            symbol,
            "sample",
            sample(bars, timestamp(start)),
            periods=periods or ["5m", "15m", "30m", "1h", "4h"],
            synthetic=True,
        ),
        json_output,
    )


@data.command("import")
def import_data(
    path: Path,
    dataset: Dataset,
    symbol: Annotated[str, typer.Option()],
    interval: str = "1m",
    synthetic: bool = False,
    json_output: Compact = False,
):
    """Merge CSV or a SQLite table. --interval describes the input candles."""
    from quantlab.data.catalog import ingest
    from quantlab.data.sources import import_file

    source, frame = import_file(path, interval)
    emit(
        ingest(workspace(), dataset, symbol, source, frame, base=interval, synthetic=synthetic),
        json_output,
    )


@data.command("list")
def list_data(json_output: Compact = False):
    from quantlab.data.catalog import catalog

    emit(catalog(workspace()), json_output)


@data.command("inspect")
def inspect_data(dataset: Dataset, version: str | None = None, json_output: Compact = False):
    from quantlab.data.catalog import Snapshot

    emit(Snapshot(workspace(), dataset, version).describe(), json_output)


@data.command()
def validate(
    dataset: Dataset, interval: str = "1m", version: str | None = None, json_output: Compact = False
):
    """Verify checksums, prices and continuity. Exit 4 on gaps."""
    from quantlab.data.catalog import Snapshot

    result = Snapshot(workspace(), dataset, version).validate(interval)
    emit(result, json_output)
    if not result["valid"]:
        raise SystemExit(4)


@data.command("aggregate")
def aggregate_data(dataset: Dataset, periods: Intervals = None, json_output: Compact = False):
    """Materialize complete UTC candles from one-minute data."""
    from quantlab.data.catalog import write

    emit(write(workspace(), dataset, periods or ["5m", "15m", "30m", "1h", "4h"]), json_output)


@data.command("query")
def query_data(
    dataset: Dataset,
    interval: str = "1m",
    start: Start = None,
    stop: Stop = None,
    as_of: str | None = None,
    symbol: str | None = None,
    version: str | None = None,
    align: Annotated[list[str] | None, typer.Option(help="Higher interval, repeatable")] = None,
    limit: int = typer.Option(100, min=1, max=10000),
    json_output: Compact = False,
):
    """Read ascending candles, optionally with as-of higher timeframe closes."""
    from quantlab.data.service import query, resolve
    from quantlab.domain.market import MarketInput, timestamp

    market = MarketInput(
        dataset=dataset, symbol=symbol, interval=interval, version=version, start=start
    )
    snapshot = resolve(
        workspace(), market, limit, stop=timestamp(stop), as_of=timestamp(as_of), higher=align or ()
    )
    frame = query(
        snapshot,
        interval,
        start=timestamp(start),
        stop=timestamp(stop),
        as_of=timestamp(as_of),
        limit=limit,
        higher=align or (),
    )
    emit(
        {
            "dataset": snapshot.meta["dataset"],
            "source": snapshot.meta["source"],
            "version": snapshot.version,
            "synthetic": snapshot.meta["synthetic"],
            "symbol": snapshot.meta["symbol"],
            "interval": interval,
            "rows": frame.to_dicts(),
        },
        json_output,
    )


@data.command()
def download(
    dataset: Dataset,
    symbol: Annotated[str, typer.Option()],
    start: Start,
    stop: Stop = None,
    periods: Intervals = None,
    json_output: Compact = False,
):
    """Download missing closed 1m candles via Binance, OKX, Bitget. No credentials required."""
    from quantlab.data.sources import download as fetch
    from quantlab.domain.market import timestamp
    from quantlab.infrastructure.activity import track_cli_task

    root = workspace()
    with track_cli_task(
        root,
        dataset,
        "data_download",
        hypothesis=f"下载 {symbol} 行情 ({start} ~ {stop or 'now'})",
        symbol=symbol,
        periods=list(periods or ()),
    ):
        result = fetch(root, dataset, symbol, timestamp(start), timestamp(stop), periods or ())
    emit(result, json_output)


@data.command()
def update(dataset: Dataset, stop: Stop = None, json_output: Compact = False):
    """Continue exchange history from the next unseen minute."""
    from quantlab.data.sources import update as sync
    from quantlab.domain.market import timestamp
    from quantlab.infrastructure.activity import track_cli_task

    root = workspace()
    with track_cli_task(root, dataset, "data_update", hypothesis=f"更新 {dataset} 行情"):
        result = sync(root, dataset, timestamp(stop))
    emit(result, json_output)


@data.command()
def repair(dataset: Dataset, json_output: Compact = False):
    """Fetch only the internal gaps of an existing exchange dataset."""
    from quantlab.data.sources import update as sync
    from quantlab.infrastructure.activity import track_cli_task

    root = workspace()
    with track_cli_task(root, dataset, "data_repair", hypothesis=f"补齐 {dataset} 缺口"):
        result = sync(root, dataset, repair=True)
    emit(result, json_output)
    if not result["valid"]:
        raise SystemExit(4)
