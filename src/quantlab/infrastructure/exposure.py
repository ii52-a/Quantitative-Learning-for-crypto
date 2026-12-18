"""Workspace-local exposure index."""

import json
import sqlite3
from contextlib import closing

from filelock import FileLock

from quantlab.data.catalog import atomic
from quantlab.infrastructure.search_store import SearchStore, encode

from .research_schema import ready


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


def check_fill_overlap(root, market):
    """Call under registry_lock before reserving a new research holdout."""
    if market["test_start"] == market["end_exclusive"]:
        return
    path = root / "fills.sqlite3"
    if not path.is_file():
        return
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if not ready(db, "fill"):
            return
        owner = db.execute(
            """SELECT run_id FROM claims WHERE symbol=? AND begin_ms<? AND end_ms>? LIMIT 1""",
            (market["symbol"], market["end_exclusive"], market["test_start"]),
        ).fetchone()
        if owner:
            raise ValueError(f"Holdout overlaps an active fill. Finish or resume {owner[0]}")


def protected_ranges(root, symbol):
    for _, phase, market, start, end in history(root, include_fills=False):
        if (
            phase in {"reserved", "external", "sealed", "manual"}
            and market["symbol"].upper() == symbol.upper()
        ):
            yield start, end


def history(root, *, include_fills=True, immutable=False):
    mode = "?immutable=1" if immutable else "?mode=ro"
    for entry in disclosures(root):
        for row in entry["rows"]:
            if include_fills or row[1] != "fill":
                yield tuple(row)
    fills = root / "fills.sqlite3"
    if include_fills and fills.is_file():
        with closing(sqlite3.connect(fills.resolve().as_uri() + mode, uri=True)) as db:
            if ready(db, "fill"):
                for owner, raw, start, end in db.execute(
                    "SELECT run_id,market,begin_ms,end_ms FROM fill_exposures"
                ):
                    yield owner, "fill", json.loads(raw), start, end
    from quantlab.infrastructure.simulation import entries

    for session in entries(root, immutable=immutable):
        yield session["id"], "simulation", session, session["start"], session["end_exclusive"]
    for study in SearchStore.studies(root, immutable=immutable):
        market = study["market"]
        yield study["study_id"], "development", market, warm_start(market), market["test_start"]
        if market["test_start"] == market["end_exclusive"]:
            continue
        phase = "sealed" if study["finalized"] else "reserved"
        yield study["study_id"], phase, market, market["test_start"], market["end_exclusive"]
    for receipt in external_results(root):
        market = receipt["market"]
        yield (
            receipt["study_id"],
            "external",
            market,
            warm_start(market, receipt.get("higher", ())),
            market["end_exclusive"],
        )
    path = root / "experiments.sqlite3"
    if path.exists():
        with closing(sqlite3.connect(path.resolve().as_uri() + mode, uri=True)) as db:
            if not ready(db, "experiment"):
                return
            for (
                study,
                scenario,
            ) in db.execute("""SELECT DISTINCT study_id,json_extract(payload,'$.scenario')
                FROM trials WHERE json_extract(payload,'$.scenario.start') IS NOT NULL"""):
                market = json.loads(scenario)
                yield study, "experiment", market, warm_start(market), market["end_exclusive"]


def overlaps(root, market, *, study=None):
    """Compare UTC ranges even across dataset aliases, versions and timeframes."""
    for owner, phase, other, left, right in history(root):
        if other["symbol"].upper() != market["symbol"].upper():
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


def disclosures(root):
    for path in sorted((root / "disclosures").glob("*.json")):
        yield json.loads(path.read_bytes())


def unknown_sources(root, files=None):
    if files is None:
        files = (
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.suffix.lower() in {".csv", ".jsonl"}
        )
    found = {name for name in files if name.lower().endswith((".csv", ".jsonl"))}
    for item in disclosures(root):
        found.update(item.get("unknown", []))
    return sorted(found)


def disclose(root, symbol, begin, end, source):
    from quantlab.infrastructure.simulation import digest

    if not symbol.strip() or not source.strip() or not 0 <= begin < end:
        raise ValueError("Expected symbol, source and UTC [begin,end) milliseconds")
    m = dict(symbol=symbol.upper().strip(), dataset=source.strip(), start=begin, end_exclusive=end)
    key = digest(m)
    with registry_lock(root):
        atomic(
            root / "disclosures" / (key + ".json"),
            encode(dict(rows=[[key, "manual", m, begin, end]])).encode(),
        )
    return dict(id=key, market=m)


def warm_start(market, higher=()):
    from quantlab.data.bars import bounds
    from quantlab.data.service import shift
    from quantlab.domain.market import interval

    start = market["start"]
    if "interval" not in market:
        return start
    periods = {
        interval(x)
        for x in (
            market["interval"],
            *market.get("higher", ()),
            *market.get("confirm", ()),
            *higher,
        )
    }
    return min(shift(bounds(start, start, tf)[0], tf, -300) for tf in periods)
