"""Disk accounting for committed development evaluations and local worker pressure."""

import shutil
from time import monotonic

from .search_store import encode

RESERVE = 64 * 1024 * 1024
LOW_SPACE = 4 * RESERVE


class ResourceLimit(Exception):
    """The current mapping transaction must roll back before releasing its claim."""


def free_bytes(root):
    return shutil.disk_usage(root).free


def charged_bytes(db, run):
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='fill_storage'").fetchone():
        row = db.execute("SELECT charged FROM fill_storage WHERE run_id=?", (run,)).fetchone()
        if row:
            return row[0]
    return 0


def database_bytes(db):
    return db.execute(
        "SELECT page_count*page_size FROM pragma_page_count,pragma_page_size"
    ).fetchone()[0]


class Resources:
    def __init__(self, ledger, db, job, seconds):
        self.ledger = ledger
        self.db = db
        self.run = job["run_id"]
        self.initial_added = job["added"]
        self.maximum = job["workers"]
        self.width = self.maximum
        self.limit = job["max_bytes"]
        self.started = monotonic()
        self.seconds = seconds
        self.healthy = self.retries = 0
        self.last = None
        self.wait_ms = self.read_ms = 0
        self.free = free_bytes(ledger.root)

    def charge(self, db, before, folds, bits):
        """Called under BEGIN IMMEDIATE. No other writer's page growth is charged."""
        db.execute("""CREATE TABLE IF NOT EXISTS fill_storage(
            run_id TEXT PRIMARY KEY, charged INTEGER NOT NULL)""")
        db.execute("INSERT OR IGNORE INTO fill_storage VALUES(?,0)", (self.run,))
        payload = len(encode(folds).encode()) + len(bits)
        used = charged_bytes(db, self.run)
        # Even if compressed/deduplicated payload fits in existing pages, bill its full size.
        db.execute("UPDATE fill_storage SET charged=? WHERE run_id=?", (used + payload, self.run))
        total = used + max(payload, database_bytes(db) - before)
        if self.limit is not None and total > self.limit:
            raise ResourceLimit("byte_exhausted")
        if free_bytes(self.ledger.root) < RESERVE:
            raise ResourceLimit("disk_low")
        db.execute("UPDATE fill_storage SET charged=? WHERE run_id=?", (total, self.run))

    def check(self):
        self.free = free_bytes(self.ledger.root)
        if self.free < RESERVE:
            raise ResourceLimit("disk_low")
        if self.seconds is not None and monotonic() - self.started >= self.seconds:
            raise ResourceLimit("time_exhausted")

    def sample(self, *, force=False, retry=False):
        now = monotonic()
        previous = self.width
        self.free = free_bytes(self.ledger.root)
        if retry or self.wait_ms >= 100 or self.read_ms >= 100 or self.free < LOW_SPACE:
            self.width = max(1, self.width // 2)
            self.healthy = 0
        elif self.width < self.maximum:
            self.healthy += 1
            if self.healthy >= 8:
                self.width += 1
                self.healthy = 0
        event = (
            "throttled" if self.width < previous else "expanded" if self.width > previous else None
        )
        if not event and not force and self.last is not None and now - self.last < 0.5:
            return
        paths = [self.ledger.root / name for name in ("mapping.sqlite3", "fills.sqlite3")]

        def size(path):
            try:
                return path.stat().st_size
            except FileNotFoundError:
                return 0

        values = dict(
            workers_active=self.width,
            attempt_added=self.ledger.db.execute(
                "SELECT added FROM fill_runs WHERE run_id=?", (self.run,)
            ).fetchone()[0]
            - self.initial_added,
            free_bytes=self.free,
            charged_bytes=charged_bytes(self.db, self.run),
            retries=self.retries,
            database_bytes=sum(size(p) for p in paths),
            wal_bytes=sum(size(p.with_name(p.name + "-wal")) for p in paths),
            elapsed_ms=int((now - self.started) * 1000),
            wait_ms=round(self.wait_ms, 2),
            read_ms=round(self.read_ms, 2),
        )
        self.ledger.metrics(self.run, values, event=event)
        self.last = now
