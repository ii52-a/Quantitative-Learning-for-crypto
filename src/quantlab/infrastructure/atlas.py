"""Rebuildable read model for the mapping browser. Never used for search decisions."""

import json
from contextlib import contextmanager
from functools import lru_cache
from hashlib import file_digest
from uuid import uuid4

import duckdb
import polars as pl
from filelock import FileLock

from quantlab.data.bars import now_ms
from quantlab.data.catalog import atomic
from quantlab.domain.search import digest

from .mapping import MappingStore
from .mapping_schema import VERSION

FORMAT = 3
# Keep the fact table narrow. All dimensions are immutable in the append-only registry.
TABLES = {
    "windows": """SELECT w.id wid,w.start_ms,CASE WHEN p.test=0 THEN w.end_ms ELSE w.test_start_ms END AS test_start_ms,w.end_ms,w.interval period,
        w.warmup,m.dataset,m.symbol,m.source,m.synthetic,lower(hex(m.version)) AS version,
        p.train,p.validation,p.folds,p.test
        FROM windows w JOIN snapshots m ON m.id=w.snapshot_id JOIN splits p ON p.id=w.split_id
        WHERE w.id>? ORDER BY w.id""",
    "strategies": """SELECT s.id sid,lower(hex(s.family)) family_id,
        json_extract(s.rules,'$.direction') direction,
        '|'||group_concat(DISTINCT i.kind)||'|' kinds,
        '|'||group_concat(DISTINCT json_extract(i.spec,'$.interval'))||'|' periods
        FROM strategies s JOIN strategy_indicators b ON b.strategy_id=s.id
        JOIN indicators i ON i.id=b.indicator_id WHERE s.id>? GROUP BY s.id ORDER BY s.id""",
    "execution_configs": """SELECT id cid,engine,CAST(json_extract(costs,'$.fee_rate') AS REAL) fee_rate,
        CAST(json_extract(costs,'$.slippage_bps') AS REAL) slippage_bps,
        json_extract(costs,'$.leverage') leverage FROM execution_configs WHERE id>? ORDER BY id""",
    "evaluations": """SELECT e.id eid,e.strategy_id sid,e.window_id wid,e.execution_id cid,e.report_id rid,
        (SELECT avg(json_extract(value,'$.validation.return_pct')) FROM json_each(r.folds)) mean_return
        FROM evaluations e JOIN reports r ON r.id=e.report_id WHERE e.id>? ORDER BY e.id""",
}


@lru_cache(maxsize=512)
def checksum(path, size, mtime_ns, inode):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def signature(path):
    st = path.stat()
    return checksum(path, st.st_size, st.st_mtime_ns, st.st_ino)


def watermark(db):
    last = db.execute("SELECT id,hash FROM evaluations ORDER BY id DESC LIMIT 1").fetchone()
    return (last[0], last[1].hex()) if last else (0, None)


def previous(db, path, identity, high):
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_bytes())
        if doc["identity"] != identity or doc["high"] > high or not doc["high"]:
            return None
        last = db.execute("SELECT hash FROM evaluations WHERE id=?", (doc["high"],)).fetchone()
        if not last or last[0].hex() != doc["last"]:
            return None
        if doc["digest"] != digest(doc["tables"]):
            return None
        for name in TABLES:
            for part in doc["tables"][name]["parts"]:
                file = path.parent / part["name"]
                if file.parent != path.parent or signature(file) != part["sha256"]:
                    return None
        return doc
    except (KeyError, TypeError, OSError, ValueError):
        return None


def write_parts(db, directory, table, state):
    cursor = db.execute(TABLES[table], (state["max_id"],))
    names = [c[0] for c in cursor.description]
    while rows := cursor.fetchmany(50000):
        frame = pl.DataFrame(rows, schema=names, orient="row", infer_schema_length=None)
        if table == "strategies":
            frame = frame.with_columns(
                pl.col("kinds", "periods").cast(pl.String).str.replace_all(",", "|")
            )
        file = directory / (uuid4().hex + ".parquet")
        frame.write_parquet(file, compression="zstd")
        if pl.scan_parquet(file).select(pl.len()).collect().item() != len(rows):
            raise ValueError("Incomplete mapping projection")
        state["parts"].append(dict(name=file.name, sha256=signature(file), rows=len(rows)))
        state["max_id"] = rows[-1][0]


def sync(root):
    """Publish a consistent snapshot by replacing only the manifest after all files validate."""
    store = MappingStore(root)
    if not store.path.exists():
        return None
    directory = root / "mapping-analysis"
    directory.mkdir(exist_ok=True)
    manifest = directory / "manifest.json"
    with FileLock(directory / "sync.lock", timeout=180), store.read() as db:
        high, last = watermark(db)
        st = store.path.stat()
        identity = [VERSION, FORMAT, st.st_dev, st.st_ino]
        doc = previous(db, manifest, identity, high) if high else None
        if high and (not doc or doc["high"] != high):
            tables = doc["tables"] if doc else {name: dict(max_id=0, parts=[]) for name in TABLES}
            for name, table in tables.items():
                write_parts(db, directory, name, table)
            doc = dict(
                identity=identity,
                high=high,
                last=last,
                tables=tables,
                digest=digest(tables),
                published_ms=now_ms(),
            )
            atomic(manifest, json.dumps(doc).encode())
    return doc


@contextmanager
def projection(root, doc):
    directory = root / "mapping-analysis"
    with duckdb.connect(config={"threads": 4}) as lake:
        for name, state in doc["tables"].items():
            files = [str(directory / p["name"]) for p in state["parts"]]
            lake.read_parquet(files, hive_partitioning=False).create_view(name)
        lake.execute("""CREATE VIEW atlas AS SELECT * FROM evaluations
                     JOIN windows USING(wid) JOIN strategies USING(sid) JOIN execution_configs USING(cid)""")
        yield lake
