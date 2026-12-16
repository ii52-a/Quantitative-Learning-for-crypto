"""A search has one writer. Each completed candidate is a separate durable checkpoint."""

import json
import sqlite3
from contextlib import closing, contextmanager

from filelock import FileLock
from pydantic import TypeAdapter

from quantlab.domain.experiments import StudyId


def encode(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=False)


class SearchStore:
    def __init__(self, root, study):
        name = TypeAdapter(StudyId).validate_python(study)
        self.path = root / "search" / f"{name}.sqlite3"

    @staticmethod
    def studies(root):
        for path in sorted((root / "search").glob("*.sqlite3")):
            with closing(sqlite3.connect(path)) as db:
                row = db.execute(
                    "SELECT metadata, final IS NOT NULL, (SELECT count(*) FROM results) FROM study"
                ).fetchone()
                if row:
                    meta = json.loads(row[0])
                    plan = meta["plan"]
                    yield dict(
                        study_id=plan["study_id"],
                        market=meta["market"],
                        method=plan["method"],
                        budget=plan["budget"],
                        unique=meta["unique"],
                        completed=row[2],
                        finalized=bool(row[1]),
                    )

    @contextmanager
    def writer(self):
        self.path.parent.mkdir(exist_ok=True, parents=True)
        with FileLock(str(self.path) + ".lock", timeout=0):
            with closing(sqlite3.connect(self.path)) as db:
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS study (
                        id INTEGER PRIMARY KEY CHECK (id=1), metadata TEXT NOT NULL, final TEXT
                    );
                    CREATE TABLE IF NOT EXISTS results (
                        trial_id TEXT PRIMARY KEY, candidate TEXT UNIQUE NOT NULL,
                        payload TEXT NOT NULL
                    );
                """)
            yield

    def save(self, metadata):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO study VALUES (1,?,NULL) ON CONFLICT(id) DO UPDATE SET metadata=excluded.metadata",
                (encode(metadata),),
            )

    def checkpoint(self, record):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO results VALUES (?,?,?)",
                (record["trial_id"], record["candidate"], encode(record)),
            )

    def finish(self, final):
        with closing(sqlite3.connect(self.path)) as db, db:
            if (
                db.execute(
                    "UPDATE study SET final=? WHERE final IS NULL", (encode(final),)
                ).rowcount
                != 1
            ):
                raise ValueError("Search already finalized")

    def read(self, *, history=False, ranked=False, trial_id=None, limit=50, offset=0):
        if not self.path.is_file():
            return None
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("BEGIN")
            row = db.execute("SELECT metadata,final FROM study").fetchone()
            if not row:
                return None
            meta = json.loads(row[0])
            if history:
                records = [
                    dict(candidate=key, train_score=score)
                    for key, score in db.execute(
                        "SELECT candidate,json_extract(payload,'$.train_score') FROM results ORDER BY rowid"
                    )
                ]
            else:
                args = (limit, offset)
                sql = "SELECT payload FROM results ORDER BY rowid LIMIT ? OFFSET ?"
                if ranked:
                    meta["completed"], meta["eligible"] = db.execute(
                        "SELECT count(*),count(*) FILTER (WHERE json_extract(payload,'$.eligible')) FROM results"
                    ).fetchone()
                    sql = """SELECT payload FROM results WHERE json_extract(payload,'$.eligible')
                        ORDER BY json_extract(payload,'$.score') DESC, candidate LIMIT ? OFFSET ?"""
                elif trial_id is not None:
                    sql = "SELECT payload FROM results WHERE trial_id=?"
                    args = (trial_id,)
                records = [json.loads(r[0]) for r in db.execute(sql, args)]
            return meta, records, json.loads(row[1]) if row[1] else None
