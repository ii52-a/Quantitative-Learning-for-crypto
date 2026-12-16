"""Small transactional study index. No market data is stored here."""

import sqlite3
from contextlib import closing
from pathlib import Path

from quantlab.domain.experiments import Trial


class TrialStore:
    def __init__(self, workspace: Path):
        workspace.mkdir(parents=True, exist_ok=True)
        self.path = workspace / "experiments.sqlite3"
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS trials(
                    trial_id TEXT PRIMARY KEY,
                    study_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS by_study ON trials(study_id);
            """)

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

    def start(self, trial: Trial) -> None:
        if trial.status != "running":
            raise ValueError("Expected running trial")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO trials VALUES (?, ?, ?, ?)",
                (trial.trial_id, trial.study_id, trial.status, trial.model_dump_json()),
            )

    def finish(self, trial: Trial) -> None:
        if trial.status == "running":
            raise ValueError("Expected terminal trial")
        with closing(sqlite3.connect(self.path)) as db, db:
            updated = db.execute(
                "UPDATE trials SET status=?, payload=? WHERE trial_id=? AND status='running'",
                (trial.status, trial.model_dump_json(), trial.trial_id),
            )
            if updated.rowcount != 1:
                raise RuntimeError("Trial missing or already finished")
