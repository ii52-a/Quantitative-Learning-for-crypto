"""Workspace-local fill ledger. Only the coordinator writes, workers return pure reports."""

import json
import sqlite3
from contextlib import closing, contextmanager
from uuid import uuid4

from filelock import FileLock, Timeout

from quantlab.data.bars import now_ms
from quantlab.domain.search import digest

from .mapping import MappingStore
from .search_store import encode

SCHEMA = """
CREATE TABLE IF NOT EXISTS scopes(
    saved_id TEXT PRIMARY KEY, scope_id TEXT NOT NULL, spec TEXT NOT NULL,
    engine TEXT NOT NULL, targets INTEGER NOT NULL, saved_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS by_scope ON scopes(scope_id);
CREATE TABLE IF NOT EXISTS fill_runs(
    run_id TEXT PRIMARY KEY, saved_id TEXT NOT NULL REFERENCES scopes,
    request_key TEXT UNIQUE, request_hash TEXT NOT NULL, mode TEXT NOT NULL,
    workers INTEGER NOT NULL, max_new INTEGER NOT NULL, added INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL, created_ms INTEGER NOT NULL, updated_ms INTEGER NOT NULL,
    summary TEXT, CHECK(added BETWEEN 0 AND max_new)
);
CREATE TABLE IF NOT EXISTS shards(
    run_id TEXT NOT NULL REFERENCES fill_runs, shard TEXT NOT NULL, start_ms INTEGER NOT NULL,
    family TEXT NOT NULL, completed INTEGER NOT NULL DEFAULT 0, updated_ms INTEGER NOT NULL,
    PRIMARY KEY(run_id,shard)
);
CREATE TABLE IF NOT EXISTS claims(
    token INTEGER PRIMARY KEY AUTOINCREMENT, eid BLOB UNIQUE NOT NULL, run_id TEXT NOT NULL,
    shard TEXT NOT NULL, family TEXT NOT NULL, claimed_ms INTEGER NOT NULL,
    symbol TEXT NOT NULL, begin_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL,
    FOREIGN KEY(run_id,shard) REFERENCES shards
);
CREATE INDEX IF NOT EXISTS by_owner ON claims(run_id);
CREATE TABLE IF NOT EXISTS fill_results(
    run_id TEXT NOT NULL REFERENCES fill_runs, eid BLOB NOT NULL, shard TEXT NOT NULL,
    family TEXT NOT NULL, disposition TEXT NOT NULL, reason TEXT, observed_ms INTEGER NOT NULL,
    PRIMARY KEY(run_id,eid)
);
CREATE INDEX IF NOT EXISTS by_quota ON shards(run_id,family);
CREATE TABLE IF NOT EXISTS fill_events(
    seq INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES fill_runs,
    event TEXT NOT NULL, detail TEXT NOT NULL, occurred_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS by_run ON fill_events(run_id,seq);
CREATE TABLE IF NOT EXISTS fill_exposures(
    run_id TEXT NOT NULL REFERENCES fill_runs, start_ms INTEGER NOT NULL, market TEXT NOT NULL,
    begin_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL, PRIMARY KEY(run_id,start_ms)
);
"""


class FillStore:
    def __init__(self, root):
        self.root = root
        self.path = root / "fills.sqlite3"

    @contextmanager
    def session(self):
        self.root.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with FileLock(self.root / "fills-schema.lock", timeout=30):
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript(SCHEMA)
            yield Ledger(self.root, db)


class Ledger:
    def __init__(self, root, db):
        self.root = root
        self.db = db

    def save(self, spec, summary):
        scope = summary["scope_id"]
        saved = digest([scope, spec])
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO scopes VALUES(?,?,?,?,?,?)",
                (saved, scope, encode(spec), summary["engine"], summary["unique"], now_ms()),
            )
        return saved

    def scope(self, key):
        rows = self.db.execute(
            "SELECT * FROM scopes WHERE saved_id=? OR scope_id=? LIMIT 2", (key, key)
        ).fetchall()
        if not rows:
            raise LookupError("Unknown scope. Run mapping plan --save first")
        if len(rows) > 1:
            raise ValueError("Multiple saved plans for this scope. Pass the exact saved_id")
        row = rows[0]
        spec = json.loads(row["spec"])
        if digest([row["scope_id"], spec]) != row["saved_id"]:
            raise ValueError("Damaged saved scope")
        return row, spec

    def event(self, run, kind, **detail):
        self.db.execute(
            "INSERT INTO fill_events(run_id,event,detail,occurred_ms) VALUES(?,?,?,?)",
            (run, kind, encode(detail), now_ms()),
        )

    def create(self, saved, budget, workers, mode, request_key):
        fingerprint = digest([saved, budget, workers, mode])
        run = uuid4().hex
        stamp = now_ms()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute(
                "SELECT run_id,request_hash FROM fill_runs WHERE request_key=?", (request_key,)
            ).fetchone()
            if row:
                if row["request_hash"] != fingerprint:
                    raise ValueError("Idempotency key already used with different input")
                return row["run_id"], False
            self.db.execute(
                """INSERT INTO fill_runs(run_id,saved_id,request_key,request_hash,mode,workers,
                   max_new,state,created_ms,updated_ms) VALUES(?,?,?,?,?,?,?,'queued',?,?)""",
                (run, saved, request_key, fingerprint, mode, workers, budget, stamp, stamp),
            )
            self.event(run, "queued", max_new=budget)
        return run, True

    def owner(self, run):
        return FileLock(self.root / f"fill-{run}.lock", timeout=0)

    def status(self, run):
        row = self.db.execute(
            """SELECT run_id,saved_id,scope_id,mode,workers,max_new,added,state,
                created_ms,updated_ms,summary,
                (SELECT count(*) FROM claims WHERE run_id=r.run_id) reserved,
                (SELECT count(*) FROM shards WHERE run_id=r.run_id) shards
                FROM fill_runs r JOIN scopes USING(saved_id) WHERE run_id=?""",
            (run,),
        ).fetchone()
        if not row:
            raise LookupError("Unknown fill run")
        result = dict(row)
        if result["state"] == "running":
            try:
                with self.owner(run):
                    result["state"] = "interrupted"
            except Timeout:
                pass
        if result["summary"]:
            result["summary"] = json.loads(result["summary"])
        return result

    def change(self, run, state, *, budget=None, summary=None):
        with self.db:
            self.db.execute(
                """UPDATE fill_runs SET state=?,updated_ms=?,max_new=coalesce(?,max_new),
                summary=? WHERE run_id=?""",
                (state, now_ms(), budget, encode(summary) if summary else None, run),
            )
            self.event(run, state, max_new=budget, summary=summary)

    def claim(self, run, item, family_limit):
        """Caller holds both the mapping bucket and the shared exposure registry."""
        eid = bytes.fromhex(item["eid"])
        family = item["family"]
        m = item["market"]
        shard = item["shard"]
        stamp = now_ms()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute(
                """SELECT state,max_new-added-(SELECT count(*) FROM claims WHERE run_id=?) free
                FROM fill_runs WHERE run_id=?""",
                (run, run),
            ).fetchone()
            if row["state"] != "running" or row["free"] <= 0:
                return None
            if family_limit is not None:
                used = self.db.execute(
                    """SELECT (SELECT coalesce(sum(completed),0) FROM shards WHERE run_id=? AND family=?)
                        + (SELECT count(*) FROM claims
                        WHERE run_id=? AND family=?)""",
                    (run, family, run, family),
                ).fetchone()[0]
                if used >= family_limit:
                    return None
            self.db.execute(
                """INSERT OR IGNORE INTO shards(run_id,shard,start_ms,family,updated_ms)
                   VALUES(?,?,?,?,?)""",
                (run, shard, m["start"], family, stamp),
            )
            token = self.db.execute(
                """INSERT INTO claims(eid,run_id,shard,family,claimed_ms,symbol,begin_ms,end_ms)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (eid, run, shard, family, stamp, m["symbol"], item["begin"], m["test_start"]),
            ).lastrowid
            self.db.execute(
                """INSERT INTO fill_exposures VALUES(?,?,?,?,?)
                ON CONFLICT(run_id,start_ms) DO UPDATE SET begin_ms=min(begin_ms,excluded.begin_ms)""",
                (run, m["start"], encode(m), item["begin"], m["test_start"]),
            )
            return token

    def settle(self, token, disposition, reason=None):
        """Charge a durable first write exactly once. Stale tokens cannot advance a shard."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute("SELECT * FROM claims WHERE token=?", (token,)).fetchone()
            if not row:
                raise ValueError("Expired fill claim")
            run, key = row["run_id"], row["eid"]
            stamp = now_ms()
            self.db.execute("DELETE FROM claims WHERE token=?", (token,))
            if disposition != "released":
                self.db.execute(
                    """INSERT INTO fill_results VALUES(?,?,?,?,?,?,?)
                    ON CONFLICT(run_id,eid) DO UPDATE SET disposition=excluded.disposition,
                    reason=excluded.reason,observed_ms=excluded.observed_ms
                    WHERE fill_results.disposition!='added'""",
                    (run, key, row["shard"], row["family"], disposition, reason, stamp),
                )
                if disposition == "added":
                    self.db.execute(
                        "UPDATE shards SET completed=completed+1,updated_ms=? WHERE run_id=? AND shard=?",
                        (stamp, run, row["shard"]),
                    )
            self.db.execute(
                "UPDATE fill_runs SET added=added+?,updated_ms=? WHERE run_id=?",
                (int(disposition == "added"), stamp, run),
            )
            self.event(run, disposition, evaluation_id=key.hex(), token=token, reason=reason)

    def reconcile(self, db, key):
        """Holding the same bucket lock proves no previous coordinator can still commit."""
        eid = bytes.fromhex(key)
        row = self.db.execute("SELECT run_id,token FROM claims WHERE eid=?", (eid,)).fetchone()
        if not row:
            return
        receipt = None
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='evaluation_receipts'").fetchone():
            receipt = db.execute(
                """SELECT run_id,token FROM evaluation_receipts r JOIN evaluations e
                ON r.evaluation_id=e.id WHERE e.hash=?""",
                (eid,),
            ).fetchone()
        self.settle(row["token"], "added" if receipt == tuple(row) else "released")

    def verify_receipts(self, db, run):
        count = 0
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='evaluation_receipts'").fetchone():
            count = db.execute(
                "SELECT count(*) FROM evaluation_receipts WHERE run_id=?", (run,)
            ).fetchone()[0]
        if count != self.status(run)["added"]:
            raise ValueError(
                "Fill receipts do not match. Restore the mapping and fill ledgers together"
            )

    def recover(self, db, run):
        pending = self.db.execute("SELECT eid FROM claims WHERE run_id=?", (run,)).fetchall()
        for row in pending:
            key = row[0].hex()
            with MappingStore(self.root).key_lock(key):
                self.reconcile(db, key)
