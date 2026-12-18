"""A foreign journal must fail before any schema creation or in-place changes."""

import sqlite3
from contextlib import closing

import pytest

from quantlab.infrastructure.exposure import history
from quantlab.infrastructure.fills import FillStore
from quantlab.infrastructure.records import ReportStore, trial_entries
from quantlab.infrastructure.search_store import SearchStore
from quantlab.infrastructure.store import TrialStore
from quantlab.infrastructure.transfer import inspect_db
from quantlab.infrastructure.versions import Versions


@pytest.mark.parametrize("version", [0, 1, 99])
@pytest.mark.parametrize("kind", ["experiment", "search", "report", "fill", "strategy"])
def test_reject_foreign_research_journal(tmp_path, version, kind):
    search = SearchStore(tmp_path, "demo")
    reports = ReportStore(tmp_path)
    path = {
        "experiment": tmp_path / "experiments.sqlite3",
        "search": search.path,
        "report": reports.path,
        "strategy": Versions(tmp_path).path,
        "fill": tmp_path / "fills.sqlite3",
    }[kind]
    path.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE sentinel (data TEXT)")
        db.execute("INSERT INTO sentinel VALUES('preserve')")
        db.execute(f"PRAGMA user_version={version}")
    before = path.read_bytes()
    with pytest.raises(ValueError, match=f"Unsupported {kind}"):
        inspect_db(path)
    with pytest.raises(ValueError, match=f"Unsupported {kind}"):
        if kind == "strategy":
            Versions(tmp_path).listing(10, 0)
        elif kind == "search":
            search.read()
        elif kind == "fill":
            list(history(tmp_path))
        elif kind == "report":
            list(reports.entries())
        else:
            list(trial_entries(tmp_path))
    with pytest.raises(ValueError, match=f"Unsupported {kind}"):
        if kind == "strategy":
            Versions(tmp_path).import_draft({}, "test")
        elif kind == "search":
            with search.writer():
                pytest.fail("writer opened a foreign journal")
        elif kind == "fill":
            with FillStore(tmp_path).session():
                pytest.fail("opened a foreign fill journal")
        elif kind == "report":
            reports.archive(dict(id="x", type="trial", title="demo"), {}, "cli")
        else:
            TrialStore(tmp_path)
    assert path.read_bytes() == before
