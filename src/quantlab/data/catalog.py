"""Immutable Parquet partitions, a single atomic HEAD per dataset, and snapshot reads."""

import json
import re
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import duckdb
import numpy as np
import polars as pl
from filelock import FileLock

from quantlab.domain.market import SOURCES, interval

from .bars import MINUTE, SCHEMA, T, aggregate, bounds, gaps, normalize, now_ms


def dataset_path(root: Path, name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name):
        raise ValueError("Invalid dataset name")
    return root / "market" / name


def atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


class Snapshot:
    def __init__(self, root: Path, name: str, version: str | None = None):
        self.path = dataset_path(root, name)
        self.version = version or (self.path / "HEAD").read_text().strip()
        if not re.fullmatch("[0-9a-f]{64}", self.version):
            raise ValueError("Invalid dataset version")
        payload = (self.path / "versions" / f"{self.version}.json").read_bytes()
        if sha256(payload).hexdigest() != self.version:
            raise ValueError("Corrupt dataset manifest")
        self.meta = json.loads(payload)

    def parts(self, period: str) -> dict:
        key = interval(period)
        if key not in self.meta["partitions"]:
            raise LookupError(f"Interval {key} not found. Run quant data aggregate first")
        return self.meta["partitions"][key]

    def files(self, period, start=None, stop=None, *, limit=None, as_of=None):
        # A partial boundary partition may contribute zero usable rows. Only count
        # fully covered partitions toward LIMIT, so gaps or delayed bars never truncate results.
        selected = []
        covered = 0
        reverse = limit is not None and start is None
        for _, part in sorted(self.parts(period).items(), reverse=reverse):
            if start is not None and part["last"] < start:
                continue
            if stop is not None and part["first"] >= stop:
                continue
            if as_of is not None and part["first"] >= as_of:
                continue
            path = self.path / part["file"]
            with path.open("rb") as stream:
                checksum = file_digest(stream, "sha256").hexdigest()
            if checksum != part["digest"]:
                raise ValueError(f"Checksum mismatch: {path.name}")
            selected.append(str(path))
            if (
                (start is None or start <= part["first"])
                and (stop is None or stop > part["last"])
                and (as_of is None or part.get("max_available", float("inf")) <= as_of)
            ):
                covered += part["rows"]
                if limit is not None and covered >= limit:
                    break
        return selected

    def describe(self):
        result = {k: v for k, v in self.meta.items() if k != "partitions"}
        result["version"] = self.version
        result["intervals"] = {}
        for key, parts in self.meta["partitions"].items():
            result["intervals"][key] = {
                "rows": sum(p["rows"] for p in parts.values()),
                "first": min((p["first"] for p in parts.values()), default=None),
                "last": max((p["last"] for p in parts.values()), default=None),
                "partitions": len(parts),
            }
        return result

    def read(self, period, start=None, stop=None):
        files = self.files(period, start, stop)
        if not files:
            return pl.DataFrame(schema=SCHEMA)
        plan = pl.scan_parquet(files, hive_partitioning=False)
        if start is not None:
            plan = plan.filter(T >= start)
        if stop is not None:
            plan = plan.filter(T < stop)
        return plan.collect()

    def query(self, period, *, start=None, stop=None, limit=100, as_of=None):
        """Select earliest rows from start, otherwise latest, always return ascending."""
        if start is not None and stop is not None and stop <= start:
            raise ValueError("Expected from < to")
        if limit < 1:
            raise ValueError("Expected a positive query limit")
        cutoff = now_ms() if as_of is None else as_of
        files = self.files(period, start, stop, limit=limit, as_of=cutoff)
        if not files:
            return pl.DataFrame(schema=SCHEMA)
        sql = "SELECT * FROM read_parquet(?, hive_partitioning=false) WHERE available_at <= ?"
        args = [files, cutoff]
        if start is not None:
            sql += " AND open_time >= ?"
            args.append(start)
        if stop is not None:
            sql += " AND open_time < ?"
            args.append(stop)
        sql += " ORDER BY open_time " + ("ASC" if start is not None else "DESC") + " LIMIT ?"
        with duckdb.connect(config={"threads": 2}) as db:
            columns = db.execute(sql, [*args, limit]).fetchnumpy()
        # Preserve missing optional fields without boxing millions of Python rows.
        result = {}
        for name, values in columns.items():
            if np.ma.isMaskedArray(values):
                result[name] = pl.Series(values.data).set(
                    pl.Series(np.ma.getmaskarray(values)), None
                )
            else:
                result[name] = values
        frame = pl.DataFrame(result, schema=SCHEMA)
        return frame if start is not None else frame.reverse()

    def validate(self, period):
        frame = self.read(period)
        if frame.is_empty():
            raise ValueError(f"No complete {period} bars")
        if not frame["open_time"].is_sorted():
            raise ValueError("Unsorted partitions")
        checked = normalize(frame, period, now_ms())
        holes = gaps(checked).to_dicts()
        # A missing minute can drop even the first or last complete output bucket.
        if interval(period) != self.meta["base"]:
            base = self.describe()["intervals"][self.meta["base"]]
            first_start, first_end = bounds(base["first"], base["first"], period)
            last_start, last_end = bounds(base["last"], base["last"], period)
            begin = first_start if first_start == base["first"] else first_end
            finish = last_end if last_end == base["last"] + MINUTE else last_start
            if begin < frame["open_time"][0]:
                holes.insert(0, {"from_ms": begin, "to_ms": frame["open_time"][0]})
            if finish > frame["close_time"][-1] + 1:
                holes.append({"from_ms": frame["close_time"][-1] + 1, "to_ms": finish})
        return {
            "dataset": self.meta["dataset"],
            "version": self.version,
            "interval": period,
            "rows": frame.height,
            "valid": not holes,
            "gap_count": len(holes),
            "gaps": holes[:100],
        }


def catalog(root: Path):
    return [
        Snapshot(root, p.parent.name).describe() for p in sorted((root / "market").glob("*/HEAD"))
    ]


class Writer(Snapshot):
    """Private working copy. A writer lock covers read/merge/publish, never network I/O."""

    def __init__(self, root, name, metadata):
        path = dataset_path(root, name)
        if (path / "HEAD").exists():
            super().__init__(root, name)
            if metadata and any(self.meta.get(k) != v for k, v in metadata.items()):
                raise ValueError("Dataset source, market, symbol or base interval changed")
        elif metadata:
            self.path = path
            self.meta = {"dataset": name, **metadata, "partitions": {metadata["base"]: {}}}
        else:
            raise LookupError(f"Dataset {name} does not exist")

    def merge(self, period, frame):
        parts = self.parts(period)
        changes = []
        months = T.cast(pl.Datetime("ms")).dt.strftime("%Y-%m").alias("_month")
        for chunk in frame.with_columns(months).partition_by("_month", maintain_order=True):
            month = chunk["_month"][0]
            incoming = chunk.drop("_month")
            if month in parts:
                old = pl.read_parquet(self.path / parts[month]["file"])
                combined = (
                    pl.concat([old, incoming]).unique("open_time", keep="last").sort("open_time")
                )
                if combined.equals(old):
                    continue
            else:
                combined = incoming
            changes.append((incoming["open_time"][0], incoming["open_time"][-1]))
            folder = self.path / period / month
            folder.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=folder, delete=False) as tmp:
                combined.rechunk().write_parquet(tmp, compression="zstd")
            temp = Path(tmp.name)
            digest = sha256(temp.read_bytes()).hexdigest()
            dest = folder / f"{digest}.parquet"
            temp.replace(dest)
            parts[month] = {
                "file": dest.relative_to(self.path).as_posix(),
                "digest": digest,
                "first": combined["open_time"][0],
                "last": combined["open_time"][-1],
                "rows": combined.height,
                "max_available": combined["available_at"].max(),
            }
        return changes

    def publish(self, requested, frame):
        base = self.meta["base"]
        partitions = self.meta["partitions"]
        requested = {interval(tf) for tf in requested} - {base}
        if requested and base != "1m":
            raise ValueError("Aggregation requires a 1m source dataset")
        changes = self.merge(base, frame) if frame is not None else []
        for tf in sorted(requested | (set(partitions) - {base})):
            if tf not in partitions:
                partitions[tf] = {}
                self.merge(tf, aggregate(self.read(base), tf))
            else:
                # Include adjacent months for weeks or 3-day buckets crossing a boundary.
                for first, last in changes:
                    start, stop = bounds(first, last, tf)
                    self.merge(tf, aggregate(self.read(base, start, stop), tf))
        payload = json.dumps(self.meta, sort_keys=True, separators=(",", ":")).encode()
        self.version = sha256(payload).hexdigest()
        atomic(self.path / "versions" / f"{self.version}.json", payload)
        atomic(self.path / "HEAD", self.version.encode())
        return {**self.describe(), "changed_base_partitions": len(changes)}


def ingest(
    root, name, symbol, source, frame, *, base="1m", periods=(), synthetic=False, create_only=False
):
    base = interval(base)
    if not re.fullmatch("[A-Z0-9_]{2,32}", symbol):
        raise ValueError("Expected uppercase exchange symbol")
    if source == "sample" and not synthetic:
        raise ValueError("Sample data must be marked synthetic")
    if "symbol" in frame.columns and not (frame["symbol"] == symbol).fill_null(False).all():
        raise ValueError("Input contains missing or mismatched symbols")
    frame = normalize(frame, base, now_ms())
    meta = {
        "base": base,
        "symbol": symbol,
        "source": source,
        "synthetic": synthetic,
        "exchange": source if source in SOURCES else "local",
        "market": {"binance": "usdm_futures", "okx": "usdt_swap", "bitget": "usdt_futures"}.get(
            source, "unspecified"
        ),
    }
    return write(root, name, periods, meta, frame, create_only=create_only)


def write(root, name, periods, metadata=None, frame=None, *, create_only=False):
    path = dataset_path(root, name)
    path.mkdir(parents=True, exist_ok=True)
    with FileLock(path / ".write.lock", timeout=30):
        if create_only and (path / "HEAD").exists():
            raise ValueError("该数据集已存在，请使用新名称")
        return Writer(root, name, metadata).publish(periods, frame)
