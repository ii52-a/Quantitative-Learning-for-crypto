"""Shared deterministic evaluation mappings. Never store sealed test signals here."""

import re
import sqlite3
from contextlib import closing, contextmanager
from hashlib import sha256
from itertools import batched
from time import monotonic
from uuid import uuid4

from filelock import FileLock

from quantlab.domain.search import digest

from . import maintenance
from .fill_resources import database_bytes
from .mapping_schema import (
    VERSION,
    create,
    load_evaluation,
    read_strategy,
    store_evaluation,
)


def binary(key):
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise LookupError("Unknown fingerprint")
    return bytes.fromhex(key)


class MappingStore:
    def __init__(self, root):
        self.path = root / "mapping.sqlite3"
        self.locks = root / ".mapping-locks"

    def prepare(self):
        self.locks.mkdir(parents=True, exist_ok=True)
        backup = None
        with FileLock(self.locks / "schema.lock", timeout=300), self.session() as db, db:
            old = maintenance.version(db)
            if old != VERSION:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("BEGIN IMMEDIATE")
                if old == 1:
                    backup = self.path.with_name(f"mapping.f01-{uuid4().hex}.sqlite3")
                    with maintenance.reader(self.path) as source:
                        maintenance.copy_database(source, backup, verify=False)
                        maintenance.migrate(db, source)
                else:
                    create(db)
        return dict(previous=old, version=VERSION, backup=str(backup) if backup else None)

    @contextmanager
    def session(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            yield db

    @contextmanager
    def read(self):
        if not self.path.is_file():
            raise LookupError("Mapping database not initialized")
        with maintenance.reader(self.path) as db:
            db.execute("BEGIN")
            if maintenance.version(db) != VERSION:
                raise ValueError("Run quant mapping migrate to upgrade the mapping database")
            yield db

    def check(self):
        if not self.path.exists():
            raise LookupError("Mapping database not initialized")
        with maintenance.reader(self.path) as db:
            db.execute("BEGIN")
            return maintenance.check(db)

    def backup(self, target):
        if not self.path.is_file():
            raise LookupError("Mapping database not initialized")
        with maintenance.reader(self.path) as source:
            return {**maintenance.copy_database(source, target), "backup": str(target)}

    def restore(self, source):
        if not source.is_file():
            raise LookupError("Backup not found")
        self.locks.mkdir(parents=True, exist_ok=True)
        with FileLock(self.locks / "schema.lock", timeout=30), maintenance.reader(source) as db:
            if self.path.exists():
                raise ValueError("Restore requires a workspace without mapping.sqlite3")
            # A failed validation leaves no partial live database.
            tmp = self.path.with_name(f".restore-{uuid4().hex}.sqlite3")
            try:
                result = maintenance.copy_database(db, tmp)
                tmp.replace(self.path)
            finally:
                tmp.unlink(missing_ok=True)
            return {**result, "restored": str(self.path)}

    def key_lock(self, key):
        return FileLock(self.locks / (key[:2] + ".lock"), timeout=300)

    def resolve(
        self, db, mapping, calculate, *, signature=None, receipt=None, lock=None, resources=None
    ):
        key = mapping.evaluation_id
        with lock or self.key_lock(key):
            saved = load_evaluation(db, key)
            if saved:
                return saved["folds"], saved["report_id"], True
            folds = calculate()
            report_id = digest(folds)
            bits = signature() if signature else None
            with db:
                if resources:
                    started = monotonic()
                db.execute("BEGIN IMMEDIATE")
                if resources:
                    resources.wait_ms += (monotonic() - started) * 1000
                before = database_bytes(db) if resources else None
                eid = store_evaluation(db, mapping, folds, report_id)
                if bits is not None:
                    db.execute(
                        "INSERT INTO signals VALUES(?,?,?)", (eid, bits, sha256(bits).digest())
                    )
                if receipt is not None:
                    db.execute("""CREATE TABLE IF NOT EXISTS evaluation_receipts(
                        evaluation_id INTEGER PRIMARY KEY REFERENCES evaluations,
                        run_id TEXT NOT NULL, token INTEGER NOT NULL, written_ms INTEGER NOT NULL
                    )""")
                    db.execute(
                        "CREATE INDEX IF NOT EXISTS receipt_owner ON evaluation_receipts(run_id)"
                    )
                    db.execute("INSERT INTO evaluation_receipts VALUES(?,?,?,?)", (eid, *receipt))
                if resources:
                    resources.charge(db, before, folds, bits)
            return folds, report_id, False

    def known(self, keys):
        if not self.path.exists():
            return set()
        with self.read() as db:
            found = set()
            for group in batched(keys, 500):
                marks = ",".join("?" for _ in group)
                found.update(
                    row[0].hex()
                    for row in db.execute(
                        f"SELECT hash FROM evaluations WHERE hash IN ({marks})",
                        tuple(map(binary, group)),
                    )
                )
            return found

    def lookup(self, key):
        with self.read() as db:
            alias = db.execute(
                """SELECT e.hash,a.rules,a.costs FROM aliases a
                JOIN evaluations e ON e.id=a.evaluation_id WHERE a.old_hash=?""",
                (binary(key),),
            ).fetchone()
            current = alias[0].hex() if alias else key
            row = load_evaluation(db, current)
            if not row:
                raise LookupError("Unknown evaluation ID")
            details = read_strategy(db, row["strategy_id"])
            if alias:
                return maintenance.historical(key, row, details, *alias[1:])
            return {**row, **details}

    def windows(self, dataset, interval, start, end, limit, offset):
        """Index the half-open range of decision starts, not the report creation time."""
        if end <= start:
            raise ValueError("Expected from < to")
        with self.read() as db:
            db.row_factory = sqlite3.Row
            return [
                {**row, "synthetic": bool(row["synthetic"])}
                for row in db.execute(
                    """
              SELECT m.dataset, lower(hex(m.version)) version, m.symbol,m.source,m.synthetic,
                     w.interval,w.start_ms,w.test_start_ms,w.end_ms,w.warmup,
                     p.train,p.validation,p.folds,p.test,
                     (SELECT count(*) FROM evaluations e WHERE e.window_id=w.id) evaluations
              FROM snapshots m JOIN windows w ON w.snapshot_id=m.id JOIN splits p ON w.split_id=p.id
              WHERE m.dataset=? AND w.interval=? AND w.start_ms>=? AND w.start_ms<?
              ORDER BY w.start_ms,w.id LIMIT ? OFFSET ?""",
                    (dataset, interval, start, end, limit, offset),
                )
            ]
