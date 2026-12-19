"""Durable run events. Each checkpoint and its outbox entry share a transaction."""

import json
import sqlite3
from contextlib import closing, contextmanager
from threading import Event, Thread
from time import time_ns
from uuid import uuid4

from filelock import FileLock, Timeout

from .search_store import SearchStore

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(
    run_id TEXT PRIMARY KEY, parent_run_id TEXT, study_id TEXT, job_id TEXT,
    kind TEXT, channel TEXT, actor TEXT, origin TEXT, status TEXT,
    started_ms INTEGER, heartbeat_ms INTEGER, ended_ms INTEGER,
    info TEXT, pinned TEXT, committed INTEGER DEFAULT 0, reused INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS by_study ON runs(study_id,kind,started_ms);
CREATE INDEX IF NOT EXISTS by_status ON runs(status);
CREATE TABLE IF NOT EXISTS run_events(
    seq INTEGER PRIMARY KEY, run_id TEXT, event_key TEXT, occurred_ms INTEGER,
    kind TEXT, payload TEXT, UNIQUE(run_id,event_key)
);
CREATE INDEX IF NOT EXISTS by_run ON run_events(run_id,seq);
CREATE TABLE IF NOT EXISTS run_evaluations(
    run_id TEXT, trial_id TEXT PRIMARY KEY, evaluation_id TEXT, disposition TEXT
);
CREATE INDEX IF NOT EXISTS by_evaluation ON run_evaluations(evaluation_id);
"""
OUTBOX = """
CREATE TABLE IF NOT EXISTS run_outbox(
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, occurred_ms INTEGER,
    kind TEXT, payload TEXT
);
CREATE INDEX IF NOT EXISTS pending_run ON run_outbox(run_id,id);
"""


def now():
    return time_ns() // 1_000_000


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def enqueue(db, run_id, kind, payload):
    db.execute(
        "INSERT INTO run_outbox(run_id,occurred_ms,kind,payload) VALUES (?,?,?,?)",
        (run_id, now(), kind, encode(payload)),
    )


def append(db, run_id, key, stamp, kind, payload):
    return db.execute(
        "INSERT INTO run_events(run_id,event_key,occurred_ms,kind,payload) VALUES (?,?,?,?,?) "
        "ON CONFLICT(run_id,event_key) DO NOTHING",
        (run_id, key, stamp, kind, payload),
    ).rowcount


class Activity:
    def __init__(self, root):
        self.root = root
        self.path = root / "activity.sqlite3"
        self.locks = root / ".run-locks"

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def prepare(self):
        self.locks.mkdir(parents=True, exist_ok=True)
        with FileLock(self.locks / "schema.lock"), self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    def lease(self, run_id):
        return FileLock(self.locks / (run_id + ".lock"), timeout=0)

    def publish(self, source, run_id):
        """Retry after lost acknowledgements without counting any trial twice."""
        with closing(sqlite3.connect(source, timeout=15)) as local:
            while True:
                batch = local.execute(
                    "SELECT id,occurred_ms,kind,payload FROM run_outbox WHERE run_id=? "
                    "ORDER BY id LIMIT 256",
                    (run_id,),
                ).fetchall()
                with self.connect() as db:
                    committed = reused = 0
                    for key, stamp, kind, payload in batch:
                        if not append(db, run_id, str(key), stamp, kind, payload):
                            continue
                        if kind == "checkpoint":
                            item = json.loads(payload)
                            disposition = item["disposition"]
                            db.execute(
                                "INSERT INTO run_evaluations VALUES (?,?,?,?)",
                                (run_id, item["trial_id"], item.get("evaluation_id"), disposition),
                            )
                            committed += 1
                            reused += disposition == "reused"
                    db.execute(
                        "UPDATE runs SET committed=committed+?, reused=reused+?, heartbeat_ms=? "
                        "WHERE run_id=? AND status='running'",
                        (committed, reused, now(), run_id),
                    )
                if batch:
                    with local:
                        local.execute(
                            "DELETE FROM run_outbox WHERE run_id=? AND id<=?",
                            (run_id, batch[-1][0]),
                        )
                if len(batch) < 256:
                    break

    def finish(self, source, run_id, status, error=None):
        if source is not None and source.exists():
            self.publish(source, run_id)
        if error == "GeneratorExit":
            with self.connect() as db:
                row = db.execute(
                    "SELECT committed,info,kind FROM runs WHERE run_id=?", (run_id,)
                ).fetchone()
            if (
                row["kind"] == "experiment"
                and row["committed"] == json.loads(row["info"])["budget"]
            ):
                status, error = "completed", None
        stamp = now()
        with self.connect() as db:
            if db.execute(
                "UPDATE runs SET status=?,ended_ms=?,heartbeat_ms=? WHERE run_id=? AND status='running'",
                (status, stamp, stamp, run_id),
            ).rowcount:
                append(db, run_id, "end", stamp, status, encode({"error": error} if error else {}))

    def recover(self):
        # A missing heartbeat alone is insufficient proof of process death.
        with self.connect() as db:
            active = db.execute(
                "SELECT run_id,kind,study_id,channel FROM runs WHERE status='running'"
            ).fetchall()
        for run_id, kind, study, channel in active:
            try:
                with self.lease(run_id):
                    with self.connect() as db:
                        if not db.execute(
                            "SELECT 1 FROM runs WHERE run_id=? AND status='running'", (run_id,)
                        ).fetchone():
                            continue
                    if kind == "search":
                        source = SearchStore(self.root, study).path
                    elif kind == "experiment":
                        source = self.root / "experiments.sqlite3"
                    else:
                        source = None
                    if kind == "experiment" and channel == "cli" and source and source.exists():
                        self._close_lost_trial(source, run_id)
                    self.finish(source, run_id, "interrupted", "OwnerLost")
            except Timeout:
                continue

    def _close_lost_trial(self, source, run_id):
        # MACD trials are sequential. Only the last proposal can still be in flight.
        from datetime import UTC, datetime

        from .store import TrialStore

        self.publish(source, run_id)
        with self.connect() as db:
            last = db.execute(
                "SELECT kind,payload FROM run_events WHERE run_id=? ORDER BY seq DESC LIMIT 1",
                (run_id,),
            ).fetchone()
        if last and last["kind"] == "proposed":
            store = TrialStore(self.root)
            trial = store.get(json.loads(last["payload"])["trial_id"])
            if trial.status == "running":
                store.finish(
                    trial.model_copy(
                        update=dict(
                            status="failed", error="OwnerLost", completed_at=datetime.now(UTC)
                        )
                    ),
                    run_id=run_id,
                )

    @staticmethod
    def summary(row):
        data = dict(row)
        info = json.loads(data.pop("info"))
        pinned = json.loads(data.pop("pinned") or "{}")
        return {
            **data,
            **info,
            **pinned,
            "stale": data["status"] == "running" and now() - data["heartbeat_ms"] > 5000,
            "created": data["committed"] - data["reused"] if data["kind"] == "search" else 0,
        }

    def listing(self, *, study=None, actor=None, channel=None, status=None, limit=50, offset=0):
        if not self.path.exists():
            return {"items": [], "total": 0}
        self.recover()
        clauses, args = [], []
        for column, value in (
            ("study_id", study),
            ("actor", actor),
            ("channel", channel),
            ("status", status),
        ):
            if value:
                clauses.append(column + "=?")
                args.append(value)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self.connect() as db:
            db.execute("BEGIN")
            total = db.execute("SELECT count(*) FROM runs" + where, args).fetchone()[0]
            rows = db.execute(
                "SELECT * FROM runs" + where + " ORDER BY rowid DESC LIMIT ? OFFSET ?",
                (*args, limit, offset),
            )
            return {"items": [self.summary(row) for row in rows], "total": total}

    def events(self, run_id, after=0, limit=200, *, tail=False, before=2**63 - 1):
        if not self.path.exists():
            raise LookupError("Unknown run")
        self.recover()
        with self.connect() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if not row:
                raise LookupError("Unknown run")
            run = self.summary(row)
            order = "DESC" if tail else "ASC"
            rows = db.execute(
                "SELECT seq,run_id,occurred_ms,kind,payload FROM run_events WHERE run_id=? "
                f"AND seq>? AND seq<? ORDER BY seq {order} LIMIT ?",
                (run_id, after, before, limit + 1),
            ).fetchall()
            items = [{**event, "payload": json.loads(event["payload"])} for event in rows[:limit]]
            if tail:
                items.reverse()
        # Keep progress as of each committed event, even on paginated reconnects.
        if items:
            with self.connect() as db:
                done = db.execute(
                    "SELECT count(*) FROM run_events WHERE run_id=? AND kind='checkpoint' AND seq<?",
                    (run_id, items[0]["seq"]),
                ).fetchone()[0]
            for item in items:
                done += int(item["kind"] == "checkpoint")
                item.update(
                    study_id=run["study_id"],
                    actor=run["actor"],
                    channel=run["channel"],
                    progress=dict(
                        current=min(done + run.get("previous", 0), run["target"])
                        if "target" in run
                        else done,
                        total=run.get("target", run.get("budget")),
                    ),
                    event=item["payload"].get("disposition", item["kind"]),
                )
        if run["kind"] == "search":
            path = SearchStore(self.root, run["study_id"]).path
            if path.exists():
                with closing(sqlite3.connect(path)) as db:
                    run["sealed"] = bool(
                        db.execute("SELECT 1 FROM study WHERE final IS NOT NULL").fetchone()
                    )
        return dict(
            run=run,
            items=items,
            more=len(rows) > limit,
            next_after=items[-1]["seq"] if items else after,
        )


class Run:
    """One lease per invocation, including independent runs of the same study."""

    def __init__(self, root, source, request, kind, channel, actor, job_id, **info):
        self.activity = Activity(root)
        self.source = source
        self.id = uuid4().hex
        self.request = request
        self.kind = kind
        self.channel = channel
        self.actor = actor
        self.job_id = job_id
        self.info = dict(hypothesis=request.hypothesis, **info)
        self.stop = Event()

    def _pump(self):
        while not self.stop.wait(0.4):
            try:
                self.activity.publish(self.source, self.id)
            except sqlite3.OperationalError:
                # Retry transient contention. Final delivery is synchronous.
                continue

    @contextmanager
    def track(self):
        activity = self.activity
        activity.prepare()
        with closing(sqlite3.connect(self.source)) as local:
            local.executescript(OUTBOX)
        activity.recover()
        with activity.lease(self.id):
            stamp = now()
            with activity.connect() as db:
                if self.kind == "search":
                    parent = db.execute(
                        "SELECT run_id FROM runs WHERE study_id=? AND kind='search' AND pinned IS NOT NULL ORDER BY rowid DESC LIMIT 1",
                        (self.request.study_id,),
                    ).fetchone()
                else:
                    parent = db.execute(
                        "SELECT run_id FROM run_evaluations WHERE trial_id=?",
                        (self.request.parent_trial_id,),
                    ).fetchone()
                db.execute(
                    """INSERT INTO runs(run_id,parent_run_id,study_id,job_id,kind,channel,actor,
                       origin,status,started_ms,heartbeat_ms,info) VALUES (?,?,?,?,?,?,?,?,'running',?,?,?)""",
                    (
                        self.id,
                        parent[0] if parent else None,
                        self.request.study_id,
                        self.job_id,
                        self.kind,
                        self.channel,
                        self.actor,
                        self.request.origin,
                        stamp,
                        stamp,
                        encode(self.info),
                    ),
                )
                append(db, self.id, "start", stamp, "started", encode(self.info))
            thread = Thread(target=self._pump, daemon=True)
            thread.start()
            status, error = "completed", None
            try:
                yield self
            except BaseException as exc:
                error = type(exc).__name__
                if isinstance(exc, InterruptedError):
                    status = "cancelled"
                elif isinstance(exc, (KeyboardInterrupt, GeneratorExit, SystemExit)):
                    status = "interrupted"
                else:
                    status = "failed"
                raise
            finally:
                self.stop.set()
                thread.join()
                activity.finish(self.source, self.id, status, error)

    def skip(self, reason):
        with self.activity.connect() as db:
            append(db, self.id, "skip", now(), "skipped", encode(dict(reason=reason)))

    def pin(self, **metadata):
        with self.activity.connect() as db:
            payload = encode(metadata)
            db.execute("UPDATE runs SET pinned=? WHERE run_id=?", (payload, self.id))
            append(db, self.id, "pin", now(), "pinned", payload)


@contextmanager
def track_cli_task(root, study_id, kind, *, actor="agent", **info):
    """Track non-search CLI tasks (e.g. data download/update/repair) in activity.sqlite3."""
    activity = Activity(root)
    activity.prepare()
    run_id = uuid4().hex
    stop = Event()

    def heartbeat():
        while not stop.wait(2.0):
            try:
                with activity.connect() as db:
                    db.execute(
                        "UPDATE runs SET heartbeat_ms=? WHERE run_id=? AND status='running'",
                        (now(), run_id),
                    )
            except sqlite3.OperationalError:
                continue

    with activity.lease(run_id):
        stamp = now()
        with activity.connect() as db:
            db.execute(
                """INSERT INTO runs(run_id,parent_run_id,study_id,job_id,kind,channel,actor,
                   origin,status,started_ms,heartbeat_ms,info) VALUES (?,NULL,?,NULL,?,'cli',?,
                   'agent','running',?,?,?)""",
                (run_id, study_id, kind, actor, stamp, stamp, encode(info)),
            )
            append(db, run_id, "start", stamp, "started", encode(info))
        thread = Thread(target=heartbeat, daemon=True)
        thread.start()
        status, error = "completed", None
        try:
            yield run_id
        except BaseException as exc:
            error = type(exc).__name__
            if isinstance(exc, InterruptedError):
                status = "cancelled"
            elif isinstance(exc, (KeyboardInterrupt, GeneratorExit, SystemExit)):
                status = "interrupted"
            else:
                status = "failed"
            raise
        finally:
            stop.set()
            thread.join()
            activity.finish(None, run_id, status, error)
