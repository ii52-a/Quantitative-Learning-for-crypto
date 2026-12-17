"""Workspace-local exposure index. Include pre-P6 studies without migration."""

import json
import sqlite3
from contextlib import closing

from filelock import FileLock

from quantlab.data.catalog import atomic
from quantlab.infrastructure.search_store import SearchStore, encode


def registry_lock(root):
    root.mkdir(exist_ok=True, parents=True)
    return FileLock(str(root / "holdouts.lock"), timeout=30)


def external_results(root):
    for path in sorted((root / "verification").glob("*.json")):
        yield json.loads(path.read_bytes())


def save_external(root, receipt):
    directory = root / "verification"
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / (receipt["id"] + ".json")
    if path.exists():
        raise ValueError("Verification already recorded")
    atomic(path, encode(receipt).encode())


def history(root):
    from quantlab.infrastructure.simulation import entries

    for session in entries(root):
        yield session["id"], "simulation", session, session["start"], session["end_exclusive"]
    for study in SearchStore.studies(root):
        market = study["market"]
        yield study["study_id"], "development", market, market["start"], market["test_start"]
        phase = "sealed" if study["finalized"] else "reserved"
        yield study["study_id"], phase, market, market["test_start"], market["end_exclusive"]
    for receipt in external_results(root):
        market = receipt["market"]
        yield receipt["study_id"], "external", market, market["start"], market["end_exclusive"]
    path = root / "experiments.sqlite3"
    if path.exists():
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for (
                study,
                scenario,
            ) in db.execute("""SELECT DISTINCT study_id,json_extract(payload,'$.scenario')
                FROM trials WHERE json_extract(payload,'$.scenario.start') IS NOT NULL"""):
                market = json.loads(scenario)
                yield study, "experiment", market, market["start"], market["end_exclusive"]


def overlaps(root, market, *, study=None):
    """Compare UTC ranges even across dataset aliases, versions and timeframes."""
    for owner, phase, other, left, right in history(root):
        if other["symbol"] != market["symbol"]:
            continue
        if owner == study and phase in ("development", "reserved", "sealed"):
            continue
        begin = max(left, market["start"])
        end = min(right, market["end_exclusive"])
        if begin < end:
            yield dict(
                study_id=owner,
                phase=phase,
                dataset=other["dataset"],
                version=other.get("version", other.get("dataset_version")),
                start=begin,
                end_exclusive=end,
            )
