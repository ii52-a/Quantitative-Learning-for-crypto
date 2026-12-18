"""Research journals are created atomically and never upgraded in place."""

SCHEMAS = {
    "strategy": (1, {"versions", "executions", "drafts", "simulations"}),
    "fill": (
        2,
        {
            "scopes",
            "fill_runs",
            "fill_runtime",
            "shards",
            "claims",
            "fill_results",
            "fill_events",
            "fill_exposures",
        },
    ),
    "report": (2, {"reports"}),
    "experiment": (2, {"trials", "trial_jobs", "interrupted_jobs"}),
    "search": (2, {"study", "results", "activity", "candidate_index"}),
}


def ready(db, kind):
    version, required = SCHEMAS[kind]
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    current = db.execute("PRAGMA user_version").fetchone()[0]
    if not tables and current == 0:
        return False
    if current != version or not required <= tables:
        raise ValueError(f"Unsupported {kind} schema. Use a fresh workspace.")
    return True


def initialize(db, kind, ddl):
    with db:
        db.execute("BEGIN IMMEDIATE")
        if ready(db, kind):
            return
        for statement in ddl:
            db.execute(statement)
        db.execute(f"PRAGMA user_version={SCHEMAS[kind][0]}")
