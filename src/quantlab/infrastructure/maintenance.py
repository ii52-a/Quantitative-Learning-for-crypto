"""Integrity checks and offline recovery of the mapping database only."""

import json
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from quantlab.domain.mapping import family_id, merkle, shape, signature_size
from quantlab.domain.search import Expression, digest

from .mapping_schema import (
    CORE_TABLES,
    VERSION,
    indicator_specs,
    load_evaluation,
    read_strategy,
    read_tree,
)


def version(db):
    number = db.execute("PRAGMA user_version").fetchone()[0]
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if number == VERSION and set(CORE_TABLES).issubset(tables) and "windows" in tables:
        return VERSION
    if number == 0 and not tables:
        return 0
    raise ValueError("Unsupported mapping database")


def basic_check(db):
    if (
        db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
        or db.execute("PRAGMA foreign_key_check").fetchone()
    ):
        raise ValueError("Mapping integrity check failed")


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
    counts = {
        table: db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in CORE_TABLES
    }
    for (key,) in db.execute("SELECT hash FROM evaluations"):
        if load_evaluation(db, key.hex()) is None:
            raise ValueError("Missing evaluation")
    check_factors(db)
    for sid, key in db.execute("SELECT id,hash FROM strategies"):
        data = read_strategy(db, key.hex())
        if family_id(data["strategy"], data["indicators"]) != data["family_id"]:
            raise ValueError("Damaged family mapping")
        expected = {
            digest(item) for spec in data["indicators"].values() for item in indicator_specs(spec)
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
