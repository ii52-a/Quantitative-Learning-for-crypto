"""Bounded, filter-aware navigation of development mappings."""

import json
from base64 import urlsafe_b64decode, urlsafe_b64encode
from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator

from quantlab.domain.experiments import Model
from quantlab.domain.mapping import expand_rules, merkle
from quantlab.domain.market import DatasetName, Version
from quantlab.domain.search import digest
from quantlab.infrastructure.atlas import projection, sync
from quantlab.infrastructure.maintenance import reader
from quantlab.infrastructure.mapping import MappingStore, binary

from .library import compare, similar

View = Literal["stats", "windows", "families", "heatmap", "evaluations"]


class Filters(Model):
    source: str | None = None
    symbol: str | None = None
    dataset: DatasetName | None = None
    version: Version | None = None
    synthetic: bool | None = None
    period: str | None = None
    higher: str | None = None
    start_ms: int | None = None
    stop_ms: int | None = None
    family_id: Version | None = None
    indicator: str | None = Field(None, pattern="^[a-z_]+$")
    warmup: int | None = None
    train: int | None = None
    validation: int | None = None
    folds: int | None = None
    test: int | None = None
    engine: str | None = None
    direction: Literal["legacy", "long", "short", "both", "reverse"] | None = None
    fee_rate: float | None = None
    slippage_bps: float | None = None
    leverage: int | None = None
    wid: int | None = None
    cid: int | None = None
    cursor: str | None = Field(None, max_length=1024)
    limit: int = Field(30, ge=1, le=200)

    @model_validator(mode="after")
    def bounds(self):
        if self.start_ms is not None and self.stop_ms is not None and self.stop_ms <= self.start_ms:
            raise ValueError("Expected start_ms < stop_ms")
        return self


def query(db, sql, args=()):
    cursor = db.execute(sql, args)
    names = [c[0] for c in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


def filters(params, high):
    tests = ["eid<=?"]
    args = [high]
    for key, value in params.items():
        if key in ("indicator", "higher"):
            field = "kinds" if key == "indicator" else "periods"
            tests.append(f"contains({field},?)")
            if key == "higher":
                tests.append("period<>?")
                args.extend(["|" + value + "|", value])
            else:
                args.append("|" + value + "|")
        else:
            tests.append({"start_ms": "start_ms>=?", "stop_ms": "start_ms<?"}.get(key, key + "=?"))
            args.append(value)
    return "SELECT * FROM atlas WHERE " + " AND ".join(tests), args


def cursor_for(binding, high, keys):
    return urlsafe_b64encode(json.dumps([binding, high, keys]).encode()).decode()


def position(token, binding, high):
    if token is None:
        return high, []
    try:
        expected, cap, keys = json.loads(urlsafe_b64decode(token))
        if (
            expected == binding
            and type(cap) is int
            and 0 < cap <= high
            and isinstance(keys, list)
            and len(keys) == 2
            and type(keys[0]) is int
            and (type(keys[1]) is int or isinstance(keys[1], str))
        ):
            return cap, keys
    except (TypeError, ValueError):
        pass
    raise ValueError("Cursor does not match the mapping view")


def hydrate(root, rows):
    if not rows:
        return
    with MappingStore(root).read() as db:
        slots = ",".join("?" for _ in rows)
        ids = {
            n: (key.hex(), sid.hex())
            for n, key, sid in db.execute(
                f"""SELECT e.id,e.hash,s.hash FROM evaluations e JOIN strategies s ON s.id=e.strategy_id
                WHERE e.id IN ({slots})""",
                [r["eid"] for r in rows],
            )
        }
    for row in rows:
        row["evaluation_id"], row["strategy_id"] = ids[row["eid"]]


# A score can only be aggregated within the same execution and window.
METRICS = """count(*) evaluations,count(distinct sid) strategies,
    CASE WHEN min(wid)=max(wid) AND min(cid)=max(cid) THEN avg(mean_return) END mean_return"""


def browse(root, view: View, options: Filters):
    path = MappingStore(root).path
    size = sum(p.stat().st_size for p in [path, path.with_name(path.name + "-wal")] if p.exists())
    base = dict(db_bytes=size, items=[], next_cursor=None, high=0, published_ms=None)
    if view not in ("stats", "heatmap", "evaluations", "families", "windows"):
        raise ValueError("Unknown mapping view")
    doc = sync(root)
    if not doc:
        if view == "stats":
            base.update(evaluations=0, windows=0, strategies=0, reports=0, families=0)
        return base
    return {**_page(root, view, options, json.dumps(doc)), "db_bytes": size}


@lru_cache(maxsize=96)
def _page(root, view, options, manifest):
    # Immutable Parquet objects make the generation itself part of the cache key.
    params = options.model_dump(exclude={"cursor", "limit"}, exclude_none=True)
    doc = json.loads(manifest)
    base = dict(items=[], next_cursor=None)
    with projection(root, doc) as db:
        binding = digest([view, params, doc["identity"]])
        high, keys = position(options.cursor, binding, doc["high"])
        base.update(high=high, published_ms=doc["published_ms"])
        source, args = filters(params, high)
        prefix = f"WITH selected AS NOT MATERIALIZED ({source}) "
        if view == "stats":
            base.update(
                query(
                    db,
                    prefix
                    + """SELECT count(*) evaluations,count(distinct sid) strategies,
                count(distinct wid) windows,count(distinct rid) reports,count(distinct family_id) families
                FROM selected""",
                    args,
                )[0]
            )
            return base
        if view == "heatmap":
            base["items"] = query(
                db,
                prefix
                + f""", x AS (SELECT DISTINCT start_ms FROM selected ORDER BY 1 DESC LIMIT 14),
                y AS (SELECT family_id FROM selected JOIN x USING(start_ms) GROUP BY 1 ORDER BY count(*) DESC,1 LIMIT 12)
                SELECT start_ms,family_id,{METRICS} FROM selected JOIN x USING(start_ms) JOIN y USING(family_id)
                GROUP BY 1,2 ORDER BY 1,2""",
                args,
            )
            return base
        if view == "families":
            sql = f"SELECT family_id, count(distinct wid) windows, max(start_ms) last_ms,{METRICS} FROM selected GROUP BY family_id"
            columns = ("last_ms", "family_id")
        elif view == "windows":
            sql = f"""SELECT * FROM windows JOIN
                (SELECT wid,{METRICS} FROM selected GROUP BY wid) AS totals USING(wid)"""
            columns = ("start_ms", "wid")
        elif view == "evaluations":
            sql = "SELECT eid,start_ms FROM selected"
            columns = ("start_ms", "eid")
        else:
            raise ValueError("Unknown mapping view")
        a, b = columns
        where = f"WHERE ({a},{b}) < (?,?)" if keys else ""
        rows = query(
            db,
            prefix + f"SELECT * FROM ({sql}) {where} ORDER BY {a} DESC,{b} DESC LIMIT ?",
            [*args, *keys, options.limit + 1],
        )
        if len(rows) > options.limit:
            rows.pop()
            base["next_cursor"] = cursor_for(binding, high, [rows[-1][k] for k in columns])
        if view == "evaluations":
            if rows:
                marks = ",".join("?" for _ in rows)
                rows = query(
                    db,
                    f"SELECT * EXCLUDE(rid,sid) FROM atlas WHERE eid IN ({marks}) ORDER BY start_ms DESC,eid DESC",
                    [r["eid"] for r in rows],
                )
                hydrate(root, rows)
        return {**base, "items": rows}


def detail(root, key, other=None):
    store = MappingStore(root)
    row = store.lookup(key)
    canonical = row.get("canonical_evaluation_id", key)
    with store.read() as db:
        aliases = [
            x[0].hex()
            for x in db.execute(
                """SELECT old_hash FROM aliases a JOIN evaluations e ON e.id=a.evaluation_id
               WHERE e.hash=?""",
                (binary(canonical),),
            )
        ]
    runs = []
    activity = root / "activity.sqlite3"
    if activity.exists():
        with reader(activity) as db:
            for run, study, trial in db.execute(
                """SELECT r.run_id,r.study_id,v.trial_id FROM run_evaluations v
                JOIN runs r USING(run_id) WHERE evaluation_id=? ORDER BY r.rowid DESC LIMIT 100""",
                (canonical,),
            ):
                runs.append(dict(run_id=run, study_id=study, trial_id=trial))
    rules = expand_rules(row["strategy"], row["indicators"], regroup=True)
    graphs = []
    for spec in row["indicators"].values():
        if "expression" in spec:
            node, nodes = merkle(spec["expression"])
            graphs.append(dict(root=node, nodes=nodes))
    ctx = row["context"]
    market = ctx["market"]
    plan = dict(
        study_id="review-" + canonical[:10],
        origin="user",
        hypothesis="Review pinned development rules",
        market={k: market[k] for k in ("dataset", "interval", "start", "version", "symbol")},
        costs=ctx["costs"],
        split=ctx["split"],
        strategy=rules,
        budget=1,
    )
    return dict(
        **row,
        aliases=aliases,
        runs=runs,
        graphs=graphs,
        plan=plan,
        comparison=compare(store.lookup(other), row) if other else None,
    )


def neighbors(root, key):
    try:
        return similar(root, key, 10, 10000)
    except LookupError:
        return dict(recommendations=[], reason="没有开发段信号签名，历史记录可能早于签名功能")
