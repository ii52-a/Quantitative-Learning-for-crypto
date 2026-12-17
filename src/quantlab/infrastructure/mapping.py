"""Workspace-wide development results. No study-specific ranks or holdouts."""

import json
import sqlite3
from contextlib import closing, contextmanager

from filelock import FileLock

from quantlab.domain.search import digest

from .search_store import encode

SCHEMA = """
CREATE TABLE IF NOT EXISTS indicators(id TEXT PRIMARY KEY, spec TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS strategies(id TEXT PRIMARY KEY, rules TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS strategy_indicators(
    strategy_id TEXT NOT NULL REFERENCES strategies(id),
    indicator_id TEXT NOT NULL REFERENCES indicators(id),
    PRIMARY KEY(strategy_id, indicator_id)
);
CREATE TABLE IF NOT EXISTS reports(id TEXT PRIMARY KEY, folds TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS evaluations(
    id TEXT PRIMARY KEY, strategy_id TEXT NOT NULL REFERENCES strategies(id),
    context TEXT NOT NULL, report_id TEXT NOT NULL REFERENCES reports(id)
);
CREATE INDEX IF NOT EXISTS by_strategy ON evaluations(strategy_id);
"""


class MappingStore:
    def __init__(self, root):
        self.path = root / "mapping.sqlite3"
        self.locks = root / ".mapping-locks"

    def prepare(self):
        self.locks.mkdir(parents=True, exist_ok=True)
        with (
            FileLock(self.locks / "schema.lock", timeout=30),
            closing(sqlite3.connect(self.path, timeout=30)) as db,
        ):
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def session(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            yield db

    @staticmethod
    def _read(db, key):
        row = db.execute(
            """
            SELECT e.strategy_id, e.context, e.report_id, r.folds FROM evaluations e
            JOIN reports r ON r.id=e.report_id WHERE e.id=?
        """,
            (key,),
        ).fetchone()
        if not row:
            return None
        strategy_id, context, report_id, folds = row
        context, folds = json.loads(context), json.loads(folds)
        if digest([context, strategy_id]) != key or digest(folds) != report_id:
            raise ValueError("Damaged evaluation mapping")
        return dict(
            evaluation_id=key,
            strategy_id=strategy_id,
            context=context,
            report_id=report_id,
            folds=folds,
        )

    def resolve(self, db, mapping, calculate):
        key = mapping.evaluation_id
        # Bounded lock files, shared by CLI/Web workers. Never hold a DB write lock
        # while computing indicators or running a simulation.
        with FileLock(self.locks / (key[:2] + ".lock"), timeout=300):
            saved = self._read(db, key)
            if saved:
                return saved["folds"], saved["report_id"], True
            folds = calculate()
            report_id = digest(folds)
            with db:
                db.executemany(
                    "INSERT OR IGNORE INTO indicators VALUES (?,?)",
                    ((i, encode(spec)) for i, spec in mapping.indicators.items()),
                )
                db.execute(
                    "INSERT OR IGNORE INTO strategies VALUES (?,?)",
                    (mapping.strategy_id, encode(mapping.strategy)),
                )
                db.executemany(
                    "INSERT OR IGNORE INTO strategy_indicators VALUES (?,?)",
                    ((mapping.strategy_id, i) for i in mapping.indicators),
                )
                db.execute("INSERT OR IGNORE INTO reports VALUES (?,?)", (report_id, encode(folds)))
                db.execute(
                    "INSERT INTO evaluations VALUES (?,?,?,?)",
                    (key, mapping.strategy_id, encode(mapping.context), report_id),
                )
            return folds, report_id, False

    def known(self, keys):
        if not self.path.exists():
            return set()
        from itertools import batched

        with self.session() as db:
            found = set()
            for group in batched(keys, 500):
                placeholders = ",".join("?" for _ in group)
                found.update(
                    row[0]
                    for row in db.execute(
                        f"SELECT id FROM evaluations WHERE id IN ({placeholders})", group
                    )
                )
            return found

    def lookup(self, key):
        if self.path.exists():
            with self.session() as db:
                row = self._read(db, key)
                if row:
                    strategy = row["strategy_id"]
                    rules = json.loads(
                        db.execute(
                            "SELECT rules FROM strategies WHERE id=?", (strategy,)
                        ).fetchone()[0]
                    )
                    indicators = {
                        i: json.loads(spec)
                        for i, spec in db.execute(
                            """
                        SELECT id,spec FROM indicators JOIN strategy_indicators
                        ON indicator_id=id WHERE strategy_id=? ORDER BY id
                    """,
                            (strategy,),
                        )
                    }
                    if digest(rules) != strategy or any(
                        digest(spec) != i for i, spec in indicators.items()
                    ):
                        raise ValueError("Damaged strategy mapping")
                    return dict(**row, strategy=rules, indicators=indicators)
        raise LookupError("Unknown evaluation ID")
