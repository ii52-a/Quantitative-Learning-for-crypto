"""Offline transfer. Never open a source database in writable mode."""

import json
import os
import shutil
import sqlite3
from contextlib import closing
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from quantlab.data.catalog import atomic

from . import settings
from .exposure import history, unknown_sources
from .research_schema import ready
from .simulation import digest, encode

RECEIPT = ".quantlab-import.json"
ACTIVE = {"running", "pausing", "cancelling", "queued", "starting"}
DATABASES = (".sqlite3", ".sqlite", ".db")
MARKERS = {
    "strategies.sqlite3",
    "market",
    "simulations",
    "search",
    "verification",
    "mapping.sqlite3",
    "reports.sqlite3",
    "experiments.sqlite3",
    "activity.sqlite3",
    "fills.sqlite3",
}


def checksum(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def save(path, data):
    atomic(path, encode(data).encode())


def inventory(root):
    if not root.is_dir():
        raise FileNotFoundError(str(root))
    files = {}
    nested = []
    for folder, dirs, names in os.walk(root, onerror=raise_error):
        base = Path(folder)
        for name in dirs + names:
            if (base / name).is_symlink():
                raise ValueError(f"Symlink in workspace: {base / name}")
        parts = base.relative_to(root).parts
        if (
            parts
            and parts[0] not in MARKERS | {".isolated", "web", "logs", "disclosures"}
            and (base.name == "workspace" or MARKERS.intersection(names + dirs))
        ):
            nested.append(str(base))
            dirs.clear()
            continue
        for name in sorted(names):
            if parts == ("search",) and name == ".catalog-v1":
                continue
            if name.endswith((".lock", "-shm")):
                continue
            path = base / name
            if not path.is_file():
                raise ValueError(f"Not a regular file: {path}")
            files[path.relative_to(root).as_posix()] = [path.stat().st_size, checksum(path)]
    return dict(path=str(root), files=dict(sorted(files.items())), nested=sorted(nested))


def raise_error(exc):
    raise exc


def discover():
    found = []
    todo = [
        settings.BASE / "workspace",
        settings.workspace(),
    ]
    seen = set()
    while todo:
        path = todo.pop().resolve()
        if path in seen or not path.is_dir():
            continue
        seen.add(path)
        item = inventory(path)
        todo.extend(map(Path, item["nested"]))
        found.append(
            dict(
                path=str(path),
                files=len(item["files"]),
                nested=item["nested"],
                purpose="candidate" if path == settings.workspace() else "review",
            )
        )
    return found


def snapshots(source):
    root = Path(source["path"])
    files = source["files"]
    issues = []
    data = []
    for name, (_, key) in files.items():
        parts = Path(name).parts
        if len(parts) == 3 and parts[0] == "market" and parts[-1] == "HEAD":
            version = (root / name).read_text().strip()
            if f"market/{parts[1]}/versions/{version}.json" not in files:
                issues.append(name)
        if (
            len(parts) != 4
            or parts[0] != "market"
            or parts[2] != "versions"
            or not name.endswith(".json")
        ):
            continue
        m = json.loads((root / name).read_bytes())
        if key != Path(name).stem or m["dataset"] != parts[1]:
            issues.append(name)
        data.append(
            dict(
                dataset=m["dataset"],
                version=key,
                synthetic=m["synthetic"],
                source=m["source"],
                intervals=sorted(m["partitions"]),
            )
        )
        for group in m["partitions"].values():
            for part in group.values():
                file = f"market/{parts[1]}/" + part["file"]
                if file not in files or files[file][1] != part["digest"]:
                    issues.append(file)
    return data, issues


def dependencies(root, rows):
    refs = {(m["dataset"], m.get("version", m.get("dataset_version"))) for _, _, m, _, _ in rows}
    saved = root / "strategies.sqlite3"
    if saved.is_file():
        with closing(sqlite3.connect(saved.as_uri() + "?immutable=1", uri=True)) as db:
            if ready(db, "strategy"):
                refs.update(
                    db.execute(
                        "SELECT json_extract(body,'$.market.dataset'),json_extract(body,'$.market.version') FROM versions"
                    )
                )
    db_path = root / "mapping.sqlite3"
    if db_path.is_file():
        with closing(sqlite3.connect(db_path.as_uri() + "?immutable=1", uri=True)) as db:
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='snapshots'"
            ).fetchone():
                refs.update(db.execute("SELECT dataset, lower(hex(version)) FROM snapshots"))
    return sorted(
        f"market/{dataset}/versions/{version}.json" for dataset, version in refs if version
    )


def plan(paths, target):
    roots = [Path(p).resolve() for p in paths]
    target = Path(target).resolve()
    if (
        not roots
        or len(set(roots)) != len(roots)
        or any(r == target or r in target.parents or target in r.parents for r in roots)
    ):
        raise ValueError("Require distinct sources and a separate target")
    sources = []
    seen = {}
    conflicts = []
    size = 0
    for root in roots:
        item = inventory(root)
        if not item["files"]:
            raise ValueError("Empty source")
        item["snapshots"], item["issues"] = snapshots(item)
        item["unknown"] = unknown_sources(root, item["files"], immutable=True)
        item["purpose"] = (
            "test-candidate"
            if any(part.lower() in {"test", "tests", "tmp", "scratch"} for part in root.parts[-2:])
            else "unclassified"
        )
        item["pending_wal"] = [
            k for k, v in item["files"].items() if k.endswith(("-wal", "-journal")) and v[0]
        ]
        if not item["pending_wal"]:
            rows = list(history(root, immutable=True))
            item["dependencies"] = dependencies(root, rows)
            item["exposures"] = [
                (owner, phase, m["symbol"], a, b) for owner, phase, m, a, b in rows
            ]
        for name, (length, key) in item["files"].items():
            size += length
            if seen.setdefault(name, key) != key:
                conflicts.append(dict(source=str(root), file=name))
        sources.append(item)
    for item in sources:
        item["issues"].extend(k for k in item.get("dependencies", []) if k not in seen)
    data = dict(
        schema="workspace.v1",
        sources=sources,
        target=str(target),
        conflicts=conflicts,
        estimated_bytes=3 * size,
    )
    return dict(**data, token=digest(data))


def inspect_db(path, normalize=False):
    with closing(
        sqlite3.connect(path if normalize else path.as_uri() + "?immutable=1", uri=not normalize)
    ) as db:
        if normalize:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            db.execute("PRAGMA journal_mode=DELETE")
        if db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError(f"Broken database references {path}")
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError(f"Corrupt database {path}")
        kind = {
            "reports.sqlite3": "report",
            "strategies.sqlite3": "strategy",
            "experiments.sqlite3": "experiment",
            "fills.sqlite3": "fill",
        }.get(path.name)
        if path.parent.name == "search":
            kind = "search"
        if kind and not ready(db, kind):
            raise ValueError(f"Empty {kind} database")
        if path.name == "mapping.sqlite3":
            from .maintenance import check, version

            if not version(db):
                raise ValueError("Empty mapping database")
            if normalize:
                check(db)
        tables = {}
        for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'"):
            q = '"' + name.replace('"', '""') + '"'
            if name in {"runs", "trials", "fill_runs"}:
                col = "state" if name == "fill_runs" else "status"
                if any(row[0] in ACTIVE for row in db.execute(f"SELECT DISTINCT {col} FROM {q}")):
                    raise ValueError(f"Active tasks in {path}")
            h = sha256()
            count = 0
            for row in db.execute(f"SELECT * FROM {q}"):
                h.update(repr(row).encode() + b"\n")
                count += 1
            tables[name] = dict(rows=count, digest=h.hexdigest())
        return tables


def copy_checked(src, dst, expected):
    if dst.exists() and checksum(dst) == expected:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    # An interrupted copy leaves a single partial file at its expected path.
    # Only copy into a private staging or backup directory, never over a hard link.
    if dst.exists():
        dst.unlink()
    with src.open("rb") as source, dst.open("xb") as target:
        shutil.copyfileobj(source, target)
    if checksum(dst) != expected:
        raise ValueError(f"Source changed: {src}")


def verify(root, token=None):
    root = Path(root).resolve()
    receipt = json.loads((root / RECEIPT).read_bytes())
    if token and receipt["token"] != token:
        raise ValueError("Different import")
    actual = inventory(root)["files"]
    if (
        receipt["seal"] != digest({k: v for k, v in receipt.items() if k != "seal"})
        or not receipt["files"]
        or not receipt["databases"].keys() <= actual.keys()
    ):
        raise ValueError("Invalid import manifest")
    actual.pop(RECEIPT, None)
    if actual != receipt["files"]:
        raise ValueError("Workspace differs from import manifest")
    for name, stats in receipt["databases"].items():
        if inspect_db(root / name) != stats:
            raise ValueError(f"Record mismatch: {name}")
    return receipt


def merge(sources, dest, token):
    databases = {}
    isolated = []
    unresolved = []
    exposures = []
    required = set()
    for i, source in enumerate(sources):
        root = Path(source)
        for path in root.rglob("*"):
            if path.name.endswith(DATABASES):
                inspect_db(path, True)
            elif (path.name == "job.json" or path.name.endswith(".status.json")) and json.loads(
                path.read_bytes()
            ).get("status") in ACTIVE:
                raise ValueError("Active Web job")
        files = inventory(root)["files"]
        unresolved.extend(unknown_sources(root, files))
        rows = list(history(root))
        required.update(dependencies(root, rows))
        # Keep connected non-market ledgers together if any one of them conflicts.
        quarantine = any(
            not k.startswith("market/")
            and k != RECEIPT
            and (dest / k).exists()
            and checksum(dest / k) != v[1]
            for k, v in files.items()
        )
        if quarantine:
            exposures.extend(
                [[f"archive-{i}/{owner}", phase, m, a, b] for owner, phase, m, a, b in rows]
            )
        for name, (_, key) in files.items():
            if name == RECEIPT:
                continue
            out = dest / name
            if (
                out.exists()
                and checksum(out) == key
                and (not quarantine or name.startswith("market/"))
            ):
                continue
            if out.exists() or (quarantine and not name.startswith("market/")):
                isolated.append(dict(source=i, file=name))
                out = dest / ".isolated" / token / str(i) / name
            copy_checked(root / name, out, key)
            if name.endswith(DATABASES):
                stats = inspect_db(root / name)
                if inspect_db(out) != stats:
                    raise ValueError(f"Database copy mismatch: {name}")
                databases[out.relative_to(dest).as_posix()] = stats
    if exposures or unresolved:
        save(dest / "disclosures" / (token + ".json"), dict(rows=exposures, unknown=unresolved))
    receipt = dict(
        token=token, isolated=isolated, databases=databases, files=inventory(dest)["files"]
    )
    if not required <= receipt["files"].keys():
        raise ValueError("Missing referenced snapshot")
    receipt["seal"] = digest(receipt)
    save(dest / RECEIPT, receipt)
    return verify(dest, token)


def transfer(paths, target, token):
    proposal = plan(paths, target)
    if proposal["token"] != token or any(x["issues"] for x in proposal["sources"]):
        raise ValueError("Plan changed or incomplete market snapshot")
    dest = Path(proposal["target"])
    dest.parent.mkdir(exist_ok=True, parents=True)
    backup = dest.with_name(dest.name + ".backup-" + token)
    lock = Path(str(dest) + ".transfer.lock")
    if lock.is_symlink():
        raise ValueError("Invalid transfer lock")
    with FileLock(lock, timeout=0):
        if dest.exists() and any(dest.iterdir()):
            if not (dest / RECEIPT).is_file():
                raise ValueError("Non-empty target without matching import")
            return dict(**verify(dest, token), backup=str(backup))
        if backup.is_symlink():
            raise ValueError("Invalid backup")
        backup.mkdir(exist_ok=True, mode=0o700)
        if any(path.is_symlink() for path in backup.rglob("*")):
            raise ValueError("Invalid backup contents")
        with TemporaryDirectory(dir=dest.parent) as temp:
            copies = []
            for i, item in enumerate(proposal["sources"]):
                source = Path(item["path"])
                frozen = backup / str(i)
                for name, (_, key) in item["files"].items():
                    copy_checked(source / name, frozen / name, key)
                checked = inventory(frozen)
                if checked["nested"] or checked["files"] != item["files"]:
                    raise ValueError("Backup mismatch")
                copies.append(shutil.copytree(frozen, Path(temp) / str(i)))
            save(backup / "plan.json", proposal)
            stage = Path(temp) / "merged"
            stage.mkdir(mode=0o700)
            result = merge(copies, stage, token)
            if plan(paths, target) != proposal:
                raise ValueError("Source changed during transfer")
            if dest.exists():
                dest.rmdir()
            stage.rename(dest)
            return dict(**result, backup=str(backup))


def restore(backup, index, target):
    backup = Path(backup).resolve()
    saved = json.loads((backup / "plan.json").read_bytes())
    if saved.pop("token") != digest(saved) or not 0 <= index < len(saved["sources"]):
        raise ValueError("Invalid backup plan or index")
    src = backup / str(index)
    if src.is_symlink() or inventory(src)["files"] != saved["sources"][index]["files"]:
        raise ValueError("Damaged backup")
    item = plan([src], target)
    return transfer([src], target, item["token"])


def select(target=None):
    with FileLock(str(settings.BASE / ".quantlab-selection.lock"), timeout=1):
        old = settings.selection()
        if target is not None:
            path = Path(target).resolve()
            verify(path)
            state = dict(path=str(path), previous=old.get("path"))
        else:
            if not old.get("path"):
                raise ValueError("No previous selection")
            state = dict(path=old.get("previous"))
        save(settings.BASE / ".quantlab-selection.json", state)
        return settings.workspace_status()
