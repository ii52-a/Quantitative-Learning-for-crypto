"""Transactional F01 migration and offline recovery of the mapping database only."""

import json
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from quantlab.domain.mapping import canonical, family_id, from_rules, merkle, shape, signature_size
from quantlab.domain.search import Costs, Expression, digest

from .mapping_schema import (
    LEGACY,
    VERSION,
    create,
    indicator_specs,
    load_evaluation,
    read_strategy,
    read_tree,
    store_evaluation,
    validate_strategy,
)


def version(db):
    number = db.execute("PRAGMA user_version").fetchone()[0]
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if number == VERSION and set(LEGACY).issubset(tables) and "windows" in tables:
        return VERSION
    if number == 0 and tables == set(LEGACY):
        return 1
    if number == 0 and not tables:
        return 0
    raise ValueError("Unsupported mapping database")


def basic_check(db):
    if (
        db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
        or db.execute("PRAGMA foreign_key_check").fetchone()
    ):
        raise ValueError("Mapping integrity check failed")


def legacy_rows(db):
    query = """SELECT e.id,e.context,e.strategy_id,s.rules,e.report_id,r.folds
             FROM evaluations e JOIN strategies s ON e.strategy_id=s.id
             JOIN reports r ON e.report_id=r.id"""
    for key, raw, sid, body, rid, results in db.execute(query):
        context = json.loads(raw)
        rules = json.loads(body)
        folds = json.loads(results)
        specs = {
            i: json.loads(spec)
            for i, spec in db.execute(
                """
            SELECT id,spec FROM strategy_indicators JOIN indicators ON indicator_id=id WHERE strategy_id=?""",
                (sid,),
            )
        }
        validate_strategy(sid, rules, specs)
        if digest([context, sid]) != key or digest(folds) != rid:
            raise ValueError("Damaged legacy evaluation")
        normalized = {k: canonical(v) for k, v in rules.items()}
        mapping = from_rules(
            normalized,
            specs,
            {**context, "costs": Costs.model_validate(context["costs"]).model_dump()},
        )
        previous_rules = body if mapping.strategy_id != sid else None
        costs = context["costs"]
        previous_costs = (
            json.dumps(costs) if digest(costs) != digest(mapping.context["costs"]) else None
        )
        yield mapping, folds, rid, key, previous_rules, previous_costs


def migrate(db, source):
    """A separate read connection sees the original schema until the transaction commits."""
    basic_check(source)
    for name in LEGACY:
        db.execute(f"ALTER TABLE {name} RENAME TO old_{name}")
    create(db)
    count = 0
    for mapping, folds, rid, key, rules, costs in legacy_rows(source):
        eid = store_evaluation(db, mapping, folds, rid)
        if mapping.evaluation_id != key:
            db.execute(
                "INSERT INTO aliases VALUES (?,?,?,?)", (bytes.fromhex(key), eid, rules, costs)
            )
        count += 1
    if count != source.execute("SELECT count(*) FROM evaluations").fetchone()[0]:
        raise ValueError("Missing referenced historical results")
    for name in LEGACY:
        db.execute(f"DROP TABLE old_{name}")
    check(db)


def historical(key, row, details, body, costs):
    """Reconstruct the F01 response from just the fields changed during migration."""
    rules = json.loads(body) if body else details["strategy"]
    ctx = row["context"].copy()
    if costs:
        ctx["costs"] = json.loads(costs)
    sid = digest(rules)
    validate_strategy(sid, rules, details["indicators"])
    if digest([ctx, sid]) != key:
        raise ValueError("Damaged historical alias")
    normalized = {k: canonical(v) for k, v in rules.items()}
    current = {**ctx, "costs": Costs.model_validate(ctx["costs"]).model_dump()}
    if digest([current, digest(normalized)]) != row["evaluation_id"]:
        raise ValueError("Historical mapping mismatch")
    return {
        **row,
        **details,
        "canonical_evaluation_id": row["evaluation_id"],
        "canonical_strategy_id": row["strategy_id"],
        "context": ctx,
        "evaluation_id": key,
        "strategy": rules,
        "strategy_id": sid,
    }


def check_factors(db):
    for (node,) in db.execute("SELECT id FROM factor_nodes"):
        read_tree(db, node)
    for root, history in db.execute("SELECT root_id,history FROM factor_versions"):
        if Expression.model_validate(read_tree(db, root)).history() != history:
            raise ValueError("Damaged factor history")
    for key, kind, raw, root, template, definition in db.execute(
        """SELECT i.hash,i.kind,i.spec,n.hash,d.template,d.hash FROM indicators i
           JOIN factor_nodes n ON n.id=i.root_id JOIN factor_definitions d ON d.id=i.definition_id"""
    ):
        spec = json.loads(raw)
        expected = shape(spec) if kind == "factor" else {"indicator": kind}
        if (
            digest(spec) != key.hex()
            or spec["indicator"] != kind
            or merkle(spec.get("expression", spec))[0] != root.hex()
            or digest(expected) != definition.hex()
            or json.loads(template) != expected
        ):
            raise ValueError("Damaged indicator definition")


def check(db):
    basic_check(db)
    number = version(db)
    if not number:
        raise ValueError("No mapping schema")
    counts = {table: db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in LEGACY}
    if number == 1:
        if sum(1 for _ in legacy_rows(db)) != counts["evaluations"]:
            raise ValueError("Incomplete legacy mappings")
    else:
        for (key,) in db.execute("SELECT hash FROM evaluations"):
            if load_evaluation(db, key.hex()) is None:
                raise ValueError("Missing evaluation")
        check_factors(db)
        for sid, key in db.execute("SELECT id,hash FROM strategies"):
            data = read_strategy(db, key.hex())
            if family_id(data["strategy"], data["indicators"]) != data["family_id"]:
                raise ValueError("Damaged family mapping")
            expected = {
                digest(item)
                for spec in data["indicators"].values()
                for item in indicator_specs(spec)
            }
            linked = {
                k.hex()
                for (k,) in db.execute(
                    """SELECT hash FROM strategy_indicators si JOIN indicators i
                    ON i.id=si.indicator_id WHERE si.strategy_id=?""",
                    (sid,),
                )
            }
            if linked != expected:
                raise ValueError("Damaged strategy dependencies")
        for key, body, costs, current in db.execute(
            """SELECT old_hash,rules,costs,e.hash FROM aliases a
              JOIN evaluations e ON e.id=a.evaluation_id"""
        ):
            row = load_evaluation(db, current.hex())
            details = read_strategy(db, row["strategy_id"])
            historical(key.hex(), row, details, body, costs)
        for bits, checksum, bars, engine in db.execute(
            """SELECT bits,checksum,p.train+p.folds*p.validation,c.engine FROM signals s
               JOIN evaluations e ON e.id=s.evaluation_id JOIN windows w ON w.id=e.window_id
               JOIN splits p ON p.id=w.split_id JOIN execution_configs c ON c.id=e.execution_id"""
        ):
            if len(bits) != signature_size(engine, bars) or sha256(bits).digest() != checksum:
                raise ValueError("Damaged signal signature")
        for table in (
            "windows",
            "execution_configs",
            "snapshots",
            "factor_nodes",
            "factor_versions",
            "factor_edges",
            "factor_definitions",
            "splits",
            "aliases",
            "signals",
        ):
            counts[table] = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    return dict(status="ok", version=number, counts=counts)


def reader(path):
    return closing(
        sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    )


def copy_database(source, target, *, verify=True):
    target = Path(target)
    target.parent.mkdir(exist_ok=True, parents=True)
    # Refuse overwrites, including concurrent backups to the same destination.
    target.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(target)) as dest:
            source.backup(dest)
            dest.execute("PRAGMA journal_mode=DELETE")
            if verify:
                return check(dest)
            basic_check(dest)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
