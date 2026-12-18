"""Append-only workspace strategy versions and their separate execution history."""

import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import Field, model_validator

from quantlab.domain.experiments import Model

from .research_schema import initialize, ready
from .search_store import encode


class SimulationReceipt(Model):
    """Internal receipt from a version-bound runner. Never accept browser P&L."""

    session: str = Field(pattern="^[a-f0-9]{32}$")
    fingerprint: str = Field(pattern="^[a-f0-9]{64}$")
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    status: Literal["completed", "failed", "cancelled"]
    overlap: bool
    return_pct: float | None = None

    @model_validator(mode="after")
    def valid(self):
        if self.end <= self.start or (self.status == "completed") != (self.return_pct is not None):
            raise ValueError("Invalid simulation receipt")
        return self


DDL = (
    "CREATE TABLE simulations (session TEXT PRIMARY KEY, version TEXT NOT NULL REFERENCES versions(id), body TEXT NOT NULL)",
    "CREATE INDEX simulation_version ON simulations(version)",
    "CREATE TABLE drafts (id TEXT PRIMARY KEY, source TEXT NOT NULL, created TEXT NOT NULL, body TEXT NOT NULL)",
    """CREATE TABLE versions (
        id TEXT PRIMARY KEY, family TEXT NOT NULL, revision INTEGER NOT NULL,
        request_key TEXT NOT NULL UNIQUE, signature TEXT NOT NULL, body TEXT NOT NULL,
        UNIQUE(family,revision))""",
    """CREATE TABLE executions (
        id TEXT PRIMARY KEY, version TEXT NOT NULL REFERENCES versions(id),
        body TEXT NOT NULL)""",
    "CREATE INDEX execution_version ON executions(version)",
)


class Versions:
    def __init__(self, root):
        self.path = root / "strategies.sqlite3"

    @contextmanager
    def connection(self, write=False):
        if not write and not self.path.exists():
            raise LookupError("策略版本不存在")
        if write:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            if write:
                initialize(db, "strategy", DDL)
                db.execute("BEGIN IMMEDIATE")
            else:
                db.execute("BEGIN")
                if not ready(db, "strategy"):
                    raise LookupError("策略版本不存在")
            yield db

    def save(self, key, signature, build):
        with self.connection(True) as db:
            row = db.execute(
                "SELECT signature,body FROM versions WHERE request_key=?", (key,)
            ).fetchone()
            if row:
                if row[0] != signature:
                    raise ValueError("请求键已用于不同的保存内容")
                return json.loads(row[1])
            data = build()
            family = data.pop("family") or uuid4().hex
            revision = db.execute(
                "SELECT coalesce(max(revision),0)+1 FROM versions WHERE family=?", (family,)
            ).fetchone()[0]
            identifier = uuid4().hex
            data.update(
                id=identifier,
                family=family,
                revision=revision,
                created_at=datetime.now(UTC).isoformat(),
            )
            db.execute(
                "INSERT INTO versions VALUES(?,?,?,?,?,?)",
                (identifier, family, revision, key, signature, encode(data)),
            )
            return data

    def record_simulation(self, identifier, receipt: SimulationReceipt):
        with self.connection(True) as db:
            row = db.execute(
                "SELECT json_extract(body,'$.fingerprint') FROM versions WHERE id=?", (identifier,)
            ).fetchone()
            if not row or row[0] != receipt.fingerprint:
                raise ValueError("模拟与策略版本不匹配")
            body = encode(receipt.model_dump())
            db.execute(
                "INSERT OR IGNORE INTO simulations VALUES(?,?,?)",
                (receipt.session, identifier, body),
            )
            if db.execute(
                "SELECT version,body FROM simulations WHERE session=?", (receipt.session,)
            ).fetchone() != (identifier, body):
                raise ValueError("模拟已绑定其他版本或结果")

    @staticmethod
    def _tests(db, identifier):
        return [
            json.loads(row[0])
            for row in db.execute(
                "SELECT body FROM simulations WHERE version=? ORDER BY rowid DESC", (identifier,)
            )
        ]

    def get(self, identifier):
        with self.connection() as db:
            row = db.execute("SELECT body FROM versions WHERE id=?", (identifier,)).fetchone()
            if not row:
                raise LookupError("策略版本不存在")
            return dict(
                **json.loads(row[0]),
                tests=self._tests(db, identifier),
                executions=[
                    json.loads(r[0])
                    for r in db.execute(
                        "SELECT body FROM executions WHERE version=? ORDER BY rowid DESC",
                        (identifier,),
                    )
                ],
            )

    def listing(self, limit, offset):
        if not self.path.exists():
            return dict(total=0, items=[])
        with self.connection() as db:
            total = db.execute("SELECT count(*) FROM versions").fetchone()[0]
            items = [
                json.loads(row[0])
                for row in db.execute(
                    "SELECT body FROM versions ORDER BY rowid DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                )
            ]
            return dict(
                total=total,
                items=[
                    {
                        k: v[k]
                        for k in (
                            "id",
                            "name",
                            "revision",
                            "family",
                            "parent",
                            "market",
                            "validation",
                            "created_at",
                            "trial_id",
                            "study_id",
                        )
                    }
                    | {"tests": self._tests(db, v["id"])}
                    for v in items
                ],
            )

    def log(self, identifier, **result):
        event = dict(id=uuid4().hex, time=datetime.now(UTC).isoformat(), **result)
        with self.connection(True) as db:
            db.execute(
                "INSERT INTO executions VALUES(?,?,?)", (event["id"], identifier, encode(event))
            )
        return event

    def import_draft(self, plan, source):
        from quantlab.domain.search import digest

        identifier = digest(plan)
        with self.connection(True) as db:
            cursor = db.execute(
                "INSERT OR IGNORE INTO drafts VALUES(?,?,?,?)",
                (identifier, source, datetime.now(UTC).isoformat(), encode(plan)),
            )
            return dict(id=identifier, created=bool(cursor.rowcount))

    def drafts(self):
        if not self.path.exists():
            return []
        with self.connection() as db:
            return [
                dict(id=k, source=s, at=t, config=json.loads(raw))
                for k, s, t, raw in db.execute("SELECT * FROM drafts ORDER BY rowid DESC")
            ]
