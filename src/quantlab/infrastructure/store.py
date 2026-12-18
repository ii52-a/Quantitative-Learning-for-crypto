"""Small transactional study index. No market data is stored here."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from quantlab.domain.experiments import Trial

from .activity import enqueue
from .research_schema import initialize


class TrialStore:
    def __init__(self, workspace: Path, job_id: str | None = None):
        self.job_id = job_id
        workspace.mkdir(parents=True, exist_ok=True)
        self.path = workspace / "experiments.sqlite3"
        with closing(sqlite3.connect(self.path)) as db:
            initialize(
                db,
                "experiment",
                (
                    """CREATE TABLE trials(
                    trial_id TEXT PRIMARY KEY,
                    study_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload TEXT NOT NULL
                )""",
                    """CREATE INDEX by_study ON trials(study_id)""",
                    """CREATE TABLE trial_jobs(trial_id TEXT PRIMARY KEY,job_id TEXT NOT NULL)""",
                    """CREATE INDEX by_job ON trial_jobs(job_id)""",
                    """CREATE TABLE interrupted_jobs(job_id TEXT PRIMARY KEY)""",
                ),
            )

    def get(self, trial_id: str) -> Trial:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT payload FROM trials WHERE trial_id=?", (trial_id,)).fetchone()
        if not row:
            raise LookupError(f"Unknown trial {trial_id}")
        return Trial.model_validate_json(row[0])

    def recent(self, study_id: str | None, limit: int, offset: int = 0) -> list[Trial]:
        sql = "SELECT payload FROM trials"
        params = []
        if study_id is not None:
            sql += " WHERE study_id=?"
            params.append(study_id)
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                sql + " ORDER BY rowid DESC LIMIT ? OFFSET ?", (*params, limit, offset)
            )
            return [Trial.model_validate_json(row[0]) for row in rows]

    def lineage(self, study_id, limit, offset):
        """Decorate only the requested page without altering the CLI trial contract."""
        trials = self.recent(study_id, limit, offset)
        if not trials:
            return []
        ids = [t.trial_id for t in trials]
        parents = {t.parent_trial_id for t in trials if t.parent_trial_id}
        with closing(sqlite3.connect(self.path)) as db:
            slots = ",".join("?" for _ in ids)
            owners = dict(
                db.execute(
                    f"SELECT trial_id,job_id FROM trial_jobs WHERE trial_id IN ({slots})", ids
                )
            )
            previous = {}
            if parents:
                slots = ",".join("?" for _ in parents)
                previous = {
                    key: Trial.model_validate_json(payload).scenario.model_dump()
                    for key, payload in db.execute(
                        f"SELECT trial_id,payload FROM trials WHERE trial_id IN ({slots})",
                        tuple(parents),
                    )
                }
        rows = []
        for t in trials:
            before = previous.get(t.parent_trial_id)
            changes = {}
            if before:
                current = t.scenario.model_dump()
                for key in sorted(before.keys() | current.keys()):
                    if before.get(key) != current.get(key):
                        changes[key] = [before.get(key), current.get(key)]
            owner = owners[t.trial_id]
            rows.append(
                dict(
                    **t.model_dump(mode="json"),
                    changes=changes,
                    created_via="web" if owner else "cli",
                )
            )
        return rows

    def start(self, trial: Trial, *, run_id=None) -> None:
        if trial.status != "running":
            raise ValueError("Expected running trial")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO trials VALUES (?, ?, ?, ?)",
                (trial.trial_id, trial.study_id, trial.status, trial.model_dump_json()),
            )

            if self.job_id:
                if db.execute(
                    "SELECT 1 FROM interrupted_jobs WHERE job_id=?", (self.job_id,)
                ).fetchone():
                    raise InterruptedError("Job is no longer running")
            # An empty owner identifies CLI attempts, absent rows predate tracking.
            db.execute("INSERT INTO trial_jobs VALUES (?,?)", (trial.trial_id, self.job_id or ""))

            if run_id:
                enqueue(
                    db,
                    run_id,
                    "proposed",
                    dict(trial_id=trial.trial_id, params=trial.scenario.params.model_dump()),
                )

    def interrupt(self, job_id, reason):
        """Fence a lost worker and close only its still-running attempts."""
        if not job_id:
            raise ValueError("Missing Web job ID")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR IGNORE INTO interrupted_jobs VALUES (?)", (job_id,))
            pending = db.execute(
                """SELECT payload FROM trials JOIN trial_jobs USING(trial_id)
                                  WHERE job_id=? AND status='running'""",
                (job_id,),
            ).fetchall()
            for (row,) in pending:
                failed = Trial.model_validate_json(row).model_copy(
                    update=dict(status="failed", error=reason, completed_at=datetime.now(UTC))
                )
                db.execute(
                    "UPDATE trials SET status='failed',payload=? WHERE trial_id=?",
                    (failed.model_dump_json(), failed.trial_id),
                )

    def finish(self, trial: Trial, *, run_id=None) -> None:
        if trial.status == "running":
            raise ValueError("Expected terminal trial")
        with closing(sqlite3.connect(self.path)) as db, db:
            updated = db.execute(
                "UPDATE trials SET status=?, payload=? WHERE trial_id=? AND status='running'",
                (trial.status, trial.model_dump_json(), trial.trial_id),
            )
            if updated.rowcount != 1:
                raise RuntimeError("Trial missing or already finished")
            if run_id:
                if trial.status == "failed":
                    enqueue(
                        db, run_id, "trial_failed", dict(trial_id=trial.trial_id, error=trial.error)
                    )
                else:
                    enqueue(
                        db,
                        run_id,
                        "checkpoint",
                        dict(
                            trial_id=trial.trial_id,
                            params=trial.scenario.params.model_dump(),
                            disposition="experiment",
                            return_pct=trial.summary.return_pct,
                            trades=trial.summary.trades,
                            drawdown=trial.summary.max_drawdown_pct,
                        ),
                    )
