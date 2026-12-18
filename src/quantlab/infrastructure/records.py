"""Read existing journals in place. Only explicitly archived reports are copied."""

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256

from quantlab.infrastructure.settings import web_runtime

from .research_schema import initialize, ready


def trial_entries(root, identifier=None):
    path = root / "experiments.sqlite3"
    if not path.is_file():
        return
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        if not ready(db, "experiment"):
            raise ValueError("Unsupported experiment schema")
        where = "WHERE trial_id=?" if identifier else ""
        payload = "payload" if identifier else "NULL"
        rows = db.execute(
            f"""
            SELECT trial_id, study_id, status, job_id,
                json_extract(payload,'$.hypothesis'),
                json_extract(payload,'$.origin'),
                coalesce(json_extract(payload,'$.completed_at'),json_extract(payload,'$.started_at')),
                json_extract(payload,'$.scenario.symbol'),
                json_extract(payload,'$.scenario.interval'),
                json_extract(payload,'$.scenario.synthetic'), {payload}
            FROM trials JOIN trial_jobs USING(trial_id) {where}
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
                channel="web" if job else "cli",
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
            if state["id"] != path.parent.name or state.get("workspace") != str(root):
                continue
            if not state.get("created_at") or state["kind"] not in (
                "experiment",
                "search",
                "preview",
            ):
                continue
            yield state
        except (OSError, ValueError, KeyError):
            continue


class ReportStore:
    def __init__(self, root):
        self.path = root / "reports.sqlite3"

    def entries(self):
        if self.path.exists():
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
                if ready(db, "report"):
                    for (header,) in db.execute("SELECT header FROM reports"):
                        yield json.loads(header)

    def get(self, identifier):
        if self.path.exists():
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
                if not ready(db, "report"):
                    raise LookupError("Unknown report")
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
            {"schema": "quantlab.report.v2", "source": source, "data": data},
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
            status="archived",
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            initialize(
                db,
                "report",
                (
                    "CREATE TABLE reports (id TEXT PRIMARY KEY, header TEXT NOT NULL, body TEXT NOT NULL)",
                ),
            )
            db.execute(
                "INSERT OR IGNORE INTO reports VALUES (?,?,?)",
                (identifier, json.dumps(header, ensure_ascii=False), body),
            )
            stored = db.execute("SELECT header FROM reports WHERE id=?", (identifier,)).fetchone()
        return json.loads(stored[0])
