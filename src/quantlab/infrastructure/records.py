"""Read existing journals in place. Only explicitly archived reports are copied."""

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256

from quantlab.infrastructure.settings import web_runtime


def trial_entries(root, identifier=None):
    path = root / "experiments.sqlite3"
    if not path.is_file():
        return
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        # Old trials have no channel binding. Never create tables on a catalog read.
        owned = db.execute("SELECT 1 FROM sqlite_master WHERE name='trial_jobs'").fetchone()
        owner = "job_id" if owned else "NULL"
        join = "LEFT JOIN trial_jobs USING(trial_id)" if owned else ""
        where = "WHERE trial_id=?" if identifier else ""
        payload = "payload" if identifier else "NULL"
        rows = db.execute(
            f"""
            SELECT trial_id, study_id, status, {owner},
                json_extract(payload,'$.hypothesis'),
                json_extract(payload,'$.origin'),
                coalesce(json_extract(payload,'$.completed_at'),json_extract(payload,'$.started_at')),
                json_extract(payload,'$.scenario.symbol'),
                json_extract(payload,'$.scenario.interval'),
                json_extract(payload,'$.scenario.synthetic'), {payload}
            FROM trials {join} {where}
        """,
            (identifier,) if identifier else (),
        )
        for (
            trial,
            study,
            status,
            job,
            title,
            origin,
            stamp,
            symbol,
            interval,
            synthetic,
            body,
        ) in rows:
            yield dict(
                **({"payload": body} if identifier else {}),
                type="trial",
                id=trial,
                study_id=study,
                title=title,
                status=status,
                job_id=job or None,
                channel="unknown" if job is None else "web" if job else "cli",
                origin=origin,
                time=stamp,
                symbol=symbol,
                interval=interval,
                synthetic=None if synthetic is None else bool(synthetic),
            )


def job_entries(root, directory=None):
    """Validate persisted job identity and ownership before display or recovery."""
    for path in (directory or web_runtime() / "jobs").glob("*/job.json"):
        try:
            state = json.loads(path.read_bytes())
            if not isinstance(state, dict) or not {"id", "kind", "status"} <= state.keys():
                continue
            if state["id"] != path.parent.name or state.get("workspace", str(root)) != str(root):
                continue
            # Early job journals can be missing timestamps, including during crash recovery.
            if not state.get("created_at"):
                state["created_at"] = (
                    state.get("started_at")
                    or datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
                )
                state["estimated_start"] = True
            yield state
        except (OSError, ValueError, KeyError):
            continue


class ReportStore:
    def __init__(self, root):
        self.path = root / "reports.sqlite3"

    def entries(self):
        if self.path.exists():
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='reports'").fetchone():
                    for (header,) in db.execute("SELECT header FROM reports"):
                        yield json.loads(header)

    def get(self, identifier):
        if self.path.exists():
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
                row = db.execute(
                    "SELECT header, body FROM reports WHERE id=?", (identifier,)
                ).fetchone()
                if row:
                    if sha256(row[1].encode()).hexdigest() != identifier:
                        raise ValueError("Report checksum mismatch")
                    return {"record": json.loads(row[0]), **json.loads(row[1])}
        raise LookupError("Unknown report")

    def archive(self, source, data, channel):
        body = json.dumps(
            {"schema": "quantlab.report.v1", "source": source, "data": data},
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
        )
        identifier = sha256(body.encode()).hexdigest()
        header = dict(
            type="report",
            id=identifier,
            channel=channel,
            time=datetime.now(UTC).isoformat(),
            title=source["title"],
            study_id=source.get("study_id"),
            symbol=source.get("symbol"),
            interval=source.get("interval"),
            synthetic=source.get("synthetic"),
            source_id=source["id"],
            source_type=source["type"],
            job_kind=source.get("job_kind"),
            status="archived",
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS reports (id TEXT PRIMARY KEY, header TEXT, body TEXT)"
            )
            db.execute(
                "INSERT OR IGNORE INTO reports VALUES (?,?,?)",
                (identifier, json.dumps(header, ensure_ascii=False), body),
            )
            stored = db.execute("SELECT header FROM reports WHERE id=?", (identifier,)).fetchone()
        return json.loads(stored[0])
