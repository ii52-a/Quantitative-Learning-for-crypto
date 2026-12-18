"""Normalized storage for development evaluations, keyed by binary SHA-256."""

import json
from itertools import chain

from quantlab.domain.mapping import merkle, shape
from quantlab.domain.search import digest

from .search_store import encode

VERSION = 3
CORE_TABLES = ("evaluations", "strategy_indicators", "strategies", "indicators", "reports")
SCHEMA = """
CREATE TABLE factor_nodes(
 id INTEGER PRIMARY KEY, hash BLOB NOT NULL UNIQUE, body TEXT NOT NULL
);
CREATE TABLE factor_edges(
 node_id INTEGER NOT NULL REFERENCES factor_nodes, position INTEGER NOT NULL,
 child_id INTEGER NOT NULL REFERENCES factor_nodes, PRIMARY KEY(node_id, position)
) WITHOUT ROWID;
CREATE INDEX input_nodes ON factor_edges(child_id,node_id);
CREATE TABLE factor_versions(
 name TEXT NOT NULL, version INTEGER NOT NULL CHECK(version>0),
 root_id INTEGER NOT NULL REFERENCES factor_nodes, history INTEGER NOT NULL,
 PRIMARY KEY(name,version)
) WITHOUT ROWID;
CREATE TABLE factor_definitions(
 id INTEGER PRIMARY KEY, hash BLOB NOT NULL UNIQUE, template TEXT NOT NULL
);
CREATE TABLE indicators(
 id INTEGER PRIMARY KEY, hash BLOB NOT NULL UNIQUE,
 definition_id INTEGER NOT NULL REFERENCES factor_definitions,
 root_id INTEGER NOT NULL REFERENCES factor_nodes, kind TEXT NOT NULL, spec TEXT NOT NULL
);
CREATE INDEX indicator_kind ON indicators(kind,id);
CREATE TABLE strategies(
 id INTEGER PRIMARY KEY, hash BLOB NOT NULL UNIQUE, family BLOB NOT NULL, rules TEXT NOT NULL
);
CREATE INDEX by_family ON strategies(family,id);
CREATE TABLE strategy_indicators(
 strategy_id INTEGER NOT NULL REFERENCES strategies, indicator_id INTEGER NOT NULL REFERENCES indicators,
 direct INTEGER NOT NULL CHECK(direct IN (0,1)), PRIMARY KEY(strategy_id, indicator_id)
) WITHOUT ROWID;
CREATE INDEX by_indicator ON strategy_indicators(indicator_id,strategy_id);
CREATE TABLE snapshots(
 id INTEGER PRIMARY KEY, dataset TEXT NOT NULL, version BLOB NOT NULL, source TEXT NOT NULL,
 symbol TEXT NOT NULL, synthetic INTEGER NOT NULL, UNIQUE(dataset,version,source,symbol,synthetic)
);
CREATE TABLE splits(
 id INTEGER PRIMARY KEY, train INTEGER NOT NULL, validation INTEGER NOT NULL,
 folds INTEGER NOT NULL, test INTEGER NOT NULL, UNIQUE(train,validation,folds,test)
);
CREATE TABLE windows(
 id INTEGER PRIMARY KEY, snapshot_id INTEGER NOT NULL REFERENCES snapshots, interval TEXT NOT NULL,
 start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL, test_start_ms INTEGER NOT NULL,
 warmup INTEGER NOT NULL, split_id INTEGER NOT NULL REFERENCES splits,
 CHECK(start_ms < test_start_ms AND test_start_ms < end_ms),
 UNIQUE(snapshot_id,interval,start_ms,end_ms,test_start_ms,warmup,split_id)
);
CREATE INDEX by_start ON windows(start_ms,end_ms);
CREATE TABLE execution_configs(
 id INTEGER PRIMARY KEY, engine TEXT NOT NULL, costs TEXT NOT NULL, UNIQUE(engine,costs)
);
CREATE TABLE reports(id INTEGER PRIMARY KEY, hash BLOB NOT NULL UNIQUE, folds TEXT NOT NULL);
CREATE TABLE evaluations(
 id INTEGER PRIMARY KEY, hash BLOB NOT NULL UNIQUE,
 strategy_id INTEGER NOT NULL REFERENCES strategies, window_id INTEGER NOT NULL REFERENCES windows,
 execution_id INTEGER NOT NULL REFERENCES execution_configs, report_id INTEGER NOT NULL REFERENCES reports,
 UNIQUE(strategy_id,window_id,execution_id)
);
CREATE INDEX by_window ON evaluations(window_id,execution_id,strategy_id);
CREATE TABLE signals(
 evaluation_id INTEGER PRIMARY KEY REFERENCES evaluations, bits BLOB NOT NULL, checksum BLOB NOT NULL
);
"""


def create(db):
    # executescript would break atomic schema creation.
    for stmt in SCHEMA.split(";"):
        if stmt.strip():
            db.execute(stmt)
    db.execute(f"PRAGMA user_version={VERSION}")


def intern(db, table, keys, values, **extra):
    # Names originate exclusively from the constant schema and calls below.
    fields = (*keys, *extra)
    where = " AND ".join(f"{k}=?" for k in keys)
    row = db.execute(f"SELECT id FROM {table} WHERE {where}", values).fetchone()
    if row:
        return row[0], False
    slots = ",".join("?" for _ in fields)
    result = db.execute(
        f"INSERT INTO {table} ({','.join(fields)}) VALUES ({slots})", (*values, *extra.values())
    )
    return result.lastrowid, True


def store_tree(db, expr):
    root, nodes = merkle(expr)
    ids = {}
    for key, body in nodes.items():
        current, new = intern(
            db, "factor_nodes", ("hash",), (bytes.fromhex(key),), body=encode(body)
        )
        ids[key] = current
        if new and isinstance(body, dict):
            db.executemany(
                "INSERT INTO factor_edges VALUES(?,?,?)",
                ((current, i, ids[child]) for i, child in enumerate(body.get("args", []))),
            )
    return ids[root]


def read_tree(db, root):
    memo = {}

    def build(node):
        if node in memo:
            return memo[node]
        key, raw = db.execute("SELECT hash,body FROM factor_nodes WHERE id=?", (node,)).fetchone()
        body = json.loads(raw)
        if digest(body) != key.hex():
            raise ValueError("Damaged factor node")
        if isinstance(body, dict) and "args" in body:
            rows = db.execute(
                """SELECT c.hash,c.id FROM factor_edges e
               JOIN factor_nodes c ON c.id=e.child_id WHERE e.node_id=? ORDER BY position""",
                (node,),
            ).fetchall()
            if [k.hex() for k, _ in rows] != body["args"] or any(i >= node for _, i in rows):
                raise ValueError("Damaged factor dependencies")
            body["args"] = [build(i) for _, i in rows]
        memo[node] = body
        return body

    return build(root)


def indicator_specs(spec):
    yield spec
    if spec["indicator"] == "factor":
        _, nodes = merkle(spec["expression"])
        for node in nodes.values():
            if isinstance(node, dict) and "indicator" in node:
                yield node


def store_strategy(db, mapping):
    strategy, new = intern(
        db,
        "strategies",
        ("hash",),
        (bytes.fromhex(mapping.strategy_id),),
        family=bytes.fromhex(mapping.family_id),
        rules=encode(mapping.strategy),
    )
    if not new:
        return strategy
    seen = set()
    for spec in chain.from_iterable(map(indicator_specs, mapping.indicators.values())):
        key = digest(spec)
        if key in seen:
            continue
        seen.add(key)
        template = (
            shape(spec) if spec["indicator"] == "factor" else {"indicator": spec["indicator"]}
        )
        definition, _ = intern(
            db,
            "factor_definitions",
            ("hash",),
            (bytes.fromhex(digest(template)),),
            template=encode(template),
        )
        root = store_tree(db, spec.get("expression", spec))
        instance, _ = intern(
            db,
            "indicators",
            ("hash",),
            (bytes.fromhex(key),),
            definition_id=definition,
            root_id=root,
            kind=spec["indicator"],
            spec=encode(spec),
        )
        db.execute(
            "INSERT INTO strategy_indicators VALUES(?,?,?)",
            (strategy, instance, key in mapping.indicators),
        )
    return strategy


def store_evaluation(db, mapping, folds, report_id):
    context = mapping.context
    market = context["market"]
    split = context["split"]
    sid = store_strategy(db, mapping)
    snapshot, _ = intern(
        db,
        "snapshots",
        ("dataset", "version", "source", "symbol", "synthetic"),
        (
            market["dataset"],
            bytes.fromhex(market["version"]),
            market["source"],
            market["symbol"],
            market["synthetic"],
        ),
    )
    partition, _ = intern(
        db,
        "splits",
        ("train", "validation", "folds", "test"),
        (split["train"], split["validation"], split["folds"], split["test"]),
    )
    window, _ = intern(
        db,
        "windows",
        ("snapshot_id", "interval", "start_ms", "end_ms", "test_start_ms", "warmup", "split_id"),
        (
            snapshot,
            market["interval"],
            market["start"],
            market["end_exclusive"],
            # Format 3 requires an interior marker. For test=0 encode the last
            # included millisecond. Readers restore the exclusive end from split.test.
            market["test_start"] if split["test"] else market["end_exclusive"] - 1,
            context["warmup"],
            partition,
        ),
    )
    execution, _ = intern(
        db,
        "execution_configs",
        ("engine", "costs"),
        (context["engine"], json.dumps(context["costs"], sort_keys=True, allow_nan=False)),
    )
    report, _ = intern(db, "reports", ("hash",), (bytes.fromhex(report_id),), folds=encode(folds))
    eid, new = intern(
        db,
        "evaluations",
        ("hash",),
        (bytes.fromhex(mapping.evaluation_id),),
        strategy_id=sid,
        window_id=window,
        execution_id=execution,
        report_id=report,
    )
    if (
        not new
        and db.execute("SELECT report_id FROM evaluations WHERE id=?", (eid,)).fetchone()[0]
        != report
    ):
        raise ValueError("Equivalent strategies have conflicting historical results")
    return eid


def load_evaluation(db, key):
    row = db.execute(
        """
      SELECT s.hash,r.hash,r.folds,c.engine,c.costs,m.dataset,m.version,m.source,m.symbol,m.synthetic,
        w.interval,w.start_ms,w.end_ms,w.test_start_ms,w.warmup,p.train,p.validation,p.folds,p.test
      FROM evaluations e
      JOIN strategies s ON e.strategy_id=s.id JOIN reports r ON e.report_id=r.id
      JOIN execution_configs c ON e.execution_id=c.id JOIN windows w ON e.window_id=w.id
      JOIN snapshots m ON w.snapshot_id=m.id JOIN splits p ON p.id=w.split_id
      WHERE e.hash=?
    """,
        (bytes.fromhex(key),),
    ).fetchone()
    if row is None:
        return None
    (
        sid,
        rid,
        raw,
        engine,
        costs,
        dataset,
        version,
        source,
        symbol,
        synthetic,
        interval,
        start,
        end,
        test_start,
        warmup,
        train,
        validation,
        count,
        test,
    ) = row
    if not test and test_start != end - 1:
        raise ValueError("Damaged empty test window")
    market = dict(
        dataset=dataset,
        version=version.hex(),
        source=source,
        symbol=symbol,
        synthetic=bool(synthetic),
        interval=interval,
        start=start,
        end_exclusive=end,
        test_start=test_start if test else end,
    )
    context = dict(
        engine=engine,
        costs=json.loads(costs),
        market=market,
        warmup=warmup,
        split=dict(train=train, validation=validation, folds=count, test=test),
    )
    folds = json.loads(raw)
    if digest([context, sid.hex()]) != key or digest(folds) != rid.hex():
        raise ValueError("Damaged evaluation mapping")
    return dict(
        evaluation_id=key, strategy_id=sid.hex(), report_id=rid.hex(), context=context, folds=folds
    )


def read_strategy(db, key):
    row = db.execute(
        "SELECT id,rules,family FROM strategies WHERE hash=?", (bytes.fromhex(key),)
    ).fetchone()
    if row is None:
        raise LookupError("Unknown strategy")
    sid, raw, family = row
    rules = json.loads(raw)
    indicators = {
        h.hex(): json.loads(spec)
        for h, spec in db.execute(
            """
        SELECT hash,spec FROM indicators i JOIN strategy_indicators si ON i.id=si.indicator_id
        WHERE si.strategy_id=? AND si.direct=1 ORDER BY hash""",
            (sid,),
        )
    }
    validate_strategy(key, rules, indicators)
    return dict(strategy=rules, indicators=indicators, strategy_id=key, family_id=family.hex())


def validate_strategy(key, rules, indicators):
    def refs(node):
        if "rules" in node:
            for child in node["rules"]:
                yield from refs(child)
        else:
            for side in (node["left"], node["right"]):
                if isinstance(side, dict):
                    yield side["indicator_id"]

    if (
        digest(rules) != key
        or set(
            chain.from_iterable(
                refs(node)
                for name, node in rules.items()
                if name not in ("direction", "protection")
            )
        )
        != set(indicators)
        or any(digest(spec) != i for i, spec in indicators.items())
    ):
        raise ValueError("Damaged strategy mapping")
