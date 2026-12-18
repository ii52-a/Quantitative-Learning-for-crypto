"""A session has one immutable manifest and an append-only, transactional decision journal."""

import json
import re
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from hashlib import sha256


def encode(value):
    return json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def digest(value):
    return sha256(encode(value).encode()).hexdigest()


@contextmanager
def journal(root, sid, *, create=False, write=False, immutable=False):
    if not re.fullmatch("[a-f0-9]{32}", sid):
        raise LookupError("Invalid session ID")
    folder = root / "simulations" / sid
    path = folder / "journal.sqlite3"
    if create:
        folder.mkdir(parents=True, exist_ok=False)
    elif not path.is_file():
        raise LookupError("Unknown simulation")
    with (
        closing(
            sqlite3.connect(path.resolve().as_uri() + "?immutable=1", uri=True)
            if immutable
            else sqlite3.connect(path, timeout=30)
        ) as db,
        db,
    ):
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE" if write or create else "BEGIN")
        if create:
            db.execute("CREATE TABLE manifest (body TEXT NOT NULL)")
            db.execute("""CREATE TABLE turns (
            seq INTEGER PRIMARY KEY, key TEXT UNIQUE, request TEXT, state TEXT NOT NULL,
            stamp TEXT NOT NULL, checksum TEXT NOT NULL)""")
        yield db


def manifest(db):
    return json.loads(db.execute("SELECT body FROM manifest").fetchone()[0])


def latest(db):
    return json.loads(db.execute("SELECT state FROM turns ORDER BY seq DESC LIMIT 1").fetchone()[0])


def append(db, request, state):
    req = request.model_dump() if request else None
    prior = db.execute("SELECT checksum FROM turns ORDER BY seq DESC LIMIT 1").fetchone()
    checksum = digest([prior[0] if prior else manifest(db), req, state])
    db.execute(
        "INSERT INTO turns VALUES(?,?,?,?,?,?)",
        (
            state["round"],
            request.key if request else None,
            encode(req),
            encode(state),
            datetime.now(UTC).isoformat(),
            checksum,
        ),
    )


def entries(root, *, immutable=False):
    for path in (root / "simulations").glob("*/journal.sqlite3"):
        if not re.fullmatch("[a-f0-9]{32}", path.parent.name):
            continue
        with journal(root, path.parent.name, immutable=immutable) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='manifest'").fetchone():
                continue
            meta = manifest(db)
            state = latest(db)
            stamp = db.execute("SELECT stamp FROM turns ORDER BY seq DESC LIMIT 1").fetchone()[0]
            market = meta["market"]
            yield dict(
                type="simulation",
                id=path.parent.name,
                channel=meta["channel"],
                title=market["symbol"] + " · 历史模拟",
                symbol=market["symbol"],
                synthetic=market["synthetic"],
                interval="1m",
                status=state["status"],
                time=stamp,
                progress=dict(
                    current=state["metrics"]["bars"],
                    total=(meta["config"]["end"] - meta["config"]["start"]) // 60000,
                ),
                dataset=market["dataset"],
                version=market["version"],
                start=market["start"],
                end_exclusive=state["clock"],
            )
