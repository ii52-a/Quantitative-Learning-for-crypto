"""A search has one writer. Each completed candidate is a separate durable checkpoint."""

import json
import sqlite3
from contextlib import closing, contextmanager, nullcontext
from datetime import UTC, datetime
from functools import lru_cache
from hashlib import sha256

from filelock import FileLock, Timeout
from pydantic import TypeAdapter

from quantlab.domain.experiments import StudyId
from quantlab.domain.search import CandidateIndex

from .research_schema import initialize, ready


def encode(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=False)


class SearchStore:
    def __init__(self, root, study):
        name = TypeAdapter(StudyId).validate_python(study)
        self._session = None
        self.path = root / "search" / f"{name}.sqlite3"

    @staticmethod
    def studies(root, *, activity=False, immutable=False):
        directory = root / "search"
        paths = sorted(directory.glob("*.sqlite3"))
        if activity and not immutable:
            yield from _catalog(directory, paths)
            return
        for path in paths:
            result = _summary(path, activity, immutable)
            if result:
                yield result

    @contextmanager
    def writer(self):
        self.path.parent.mkdir(exist_ok=True, parents=True)
        lock = FileLock(str(self.path) + ".lock", timeout=0)
        try:
            lease = lock.acquire()
        except Timeout as exc:
            raise ValueError(f"Search writer conflict: {self.path.stem} 正在写入") from exc
        with lease:
            with closing(sqlite3.connect(self.path)) as db:
                initialize(
                    db,
                    "search",
                    (
                        """CREATE TABLE study (
                        id INTEGER PRIMARY KEY CHECK (id=1), metadata TEXT NOT NULL, final TEXT
                    )""",
                        """CREATE TABLE activity (
                        id INTEGER PRIMARY KEY CHECK (id=1), updated TEXT NOT NULL
                    )""",
                        """CREATE TABLE candidate_index (
                        id INTEGER PRIMARY KEY CHECK(id=1), signature TEXT, checksum TEXT, payload BLOB
                    )""",
                        """CREATE TABLE results (
                        trial_id TEXT PRIMARY KEY, candidate TEXT UNIQUE NOT NULL,
                        payload TEXT NOT NULL
                    )""",
                    ),
                )
            yield

    def candidates(self, plan, plan_id):
        """Reuse only the validated strategy index, never prices, test data or scores."""
        signature = "quantlab.index.v2:" + plan_id
        if plan.numeric_grid:
            signature += f":{plan.budget}"
        with closing(sqlite3.connect(self.path)) as db, db:
            row = db.execute(
                "SELECT checksum,payload FROM candidate_index WHERE signature=?", (signature,)
            ).fetchone()
            if row and sha256(row[1]).hexdigest() == row[0]:
                higher, rows, expansion = json.loads(row[1])
                return CandidateIndex(sorted(plan.space), rows, expansion), higher
            candidates, higher = plan.candidates()
            payload = encode([higher, candidates.rows, candidates.expansion]).encode()
            db.execute(
                "INSERT OR REPLACE INTO candidate_index VALUES (1,?,?,?)",
                (signature, sha256(payload).hexdigest(), payload),
            )
            return candidates, higher

    @staticmethod
    def _touch(db):
        db.execute("INSERT OR REPLACE INTO activity VALUES (1,?)", (datetime.now(UTC).isoformat(),))

    def save(self, metadata):
        with closing(sqlite3.connect(self.path)) as db, db:
            self._touch(db)
            db.execute(
                "INSERT INTO study VALUES (1,?,NULL) ON CONFLICT(id) DO UPDATE SET metadata=excluded.metadata",
                (encode(metadata),),
            )

    @contextmanager
    def session(self):
        # One connection per writer, still one durable commit per candidate.
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            self._session = db
            try:
                yield
            finally:
                self._session = None

    def propose(self, run_id, key, indices):
        from .activity import enqueue

        with self._session as db:
            enqueue(db, run_id, "proposed", dict(candidate=key, indices=indices))

    def checkpoint(self, record, *, run_id=None):
        connection = (
            nullcontext(self._session) if self._session else closing(sqlite3.connect(self.path))
        )
        with connection as db, db:
            self._touch(db)
            db.execute(
                "INSERT INTO results VALUES (?,?,?)",
                (record["trial_id"], record["candidate"], encode(record)),
            )

            if run_id:
                from .activity import enqueue

                fields = (
                    "trial_id",
                    "candidate",
                    "params",
                    "strategy_id",
                    "family_id",
                    "evaluation_id",
                    "eligible",
                    "score",
                    "train_score",
                )
                validations = [fold["validation"] for fold in record["folds"]]
                enqueue(
                    db,
                    run_id,
                    "checkpoint",
                    dict(
                        **{key: record[key] for key in fields},
                        proposal=record.get("proposal"),
                        annealing=record.get("annealing"),
                        exclusions=record.get("exclusions", []),
                        metrics_replayed=record.get("metrics_replayed", False),
                        disposition="reused" if record["reused"] else "created",
                        trades=sum(f["trades"] for f in validations),
                        drawdown=max(f["max_drawdown_pct"] for f in validations),
                    ),
                )

    def finish(self, final):
        with closing(sqlite3.connect(self.path)) as db, db:
            if (
                db.execute(
                    "UPDATE study SET final=? WHERE final IS NULL", (encode(final),)
                ).rowcount
                != 1
            ):
                raise ValueError("Search already finalized")
            self._touch(db)

    def read(self, *, history=False, ranked=False, trial_id=None, limit=50, offset=0):
        if not self.path.is_file():
            return None
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("BEGIN")
            if not ready(db, "search"):
                return None
            row = db.execute("SELECT metadata,final FROM study").fetchone()
            if not row:
                return None
            meta = json.loads(row[0])
            if history:
                records = [
                    dict(candidate=key, train_score=score)
                    for key, score in db.execute(
                        "SELECT candidate,json_extract(payload,'$.train_score') FROM results ORDER BY rowid"
                    )
                ]
            else:
                args = (limit, offset)
                sql = "SELECT payload FROM results ORDER BY rowid LIMIT ? OFFSET ?"
                if ranked:
                    meta["completed"], meta["eligible"] = db.execute(
                        "SELECT count(*),count(*) FILTER (WHERE json_extract(payload,'$.eligible')) FROM results"
                    ).fetchone()
                    if not meta["eligible"] and meta["completed"] and limit:
                        meta["closest"] = [
                            json.loads(raw)
                            for (raw,) in db.execute("""
                            SELECT payload FROM results WHERE json_type(payload,'$.distance') IS NOT NULL
                            ORDER BY json_extract(payload,'$.distance'), candidate LIMIT 3""")
                        ]
                    sql = """SELECT payload FROM results WHERE json_extract(payload,'$.eligible')
                        ORDER BY json_extract(payload,'$.score') DESC, candidate LIMIT ? OFFSET ?"""
                elif trial_id is not None:
                    sql = "SELECT payload FROM results WHERE trial_id=?"
                    args = (trial_id,)
                records = [json.loads(r[0]) for r in db.execute(sql, args)]
            return meta, records, json.loads(row[1]) if row[1] else None

    def scan(self):
        """Stream an immutable view of completed rows, including exclusions."""
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for (raw,) in db.execute("SELECT payload FROM results ORDER BY rowid"):
                yield json.loads(raw)

    def eligible_points(self):
        """Only read evaluated index coordinates and scores for local sensitivity."""
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for indices, score in db.execute("""SELECT json_extract(payload,'$.indices'),
                json_extract(payload,'$.score') FROM results WHERE json_extract(payload,'$.eligible')"""):
                yield json.loads(indices), score

    def trajectory(self, *, training=False):
        """Read consistent, bounded sparkline data without transferring full reports."""
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("BEGIN")
            total = db.execute("SELECT count(*) FROM results").fetchone()[0]
            stride = max(1, (total + 599) // 600)
            points = []
            best = None
            proposals = {}
            replayed = reused = eligible = 0
            last = None
            rows = db.execute(
                """SELECT json_extract(payload,?),json_extract(payload,'$.eligible'),
            json_extract(payload,'$.reused'),json_extract(payload,'$.params'),json_extract(payload,'$.proposal'),json_extract(payload,'$.annealing'),json_extract(payload,'$.metrics_replayed') FROM results ORDER BY rowid""",
                ("$.train_score" if training else "$.score",),
            )
            for i, (score, ok, hit, params, proposal, state, replay) in enumerate(rows, 1):
                replayed += int(bool(replay))
                last = state
                if training:
                    ok = score is not None
                kind = proposal or "unknown"
                proposals[kind] = proposals.get(kind, 0) + 1
                if ok:
                    eligible += 1
                    best = score if best is None else max(score, best)
                reused += int(bool(hit))
                if i == 1 or i % stride == 0 or i == total:
                    points.append(
                        dict(
                            i=i,
                            score=score,
                            best=best,
                            params={
                                k: v
                                for k, v in json.loads(params).items()
                                if type(v) in (int, float)
                            },
                        )
                    )
            return dict(
                proposals=proposals,
                training=training,
                metrics_replayed=replayed,
                annealing=json.loads(last) if last else None,
                points=points,
                total=total,
                eligible=eligible,
                best=best,
                reused=reused,
                created=total - reused,
            )

    def heatmap(self, x, y):
        """Best eligible validation score at each pair of active axis values."""
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                """
                SELECT json_extract(payload,?),json_extract(payload,?),
                    max(json_extract(payload,'$.score')),count(*)
                FROM results WHERE json_extract(payload,'$.eligible')
                    AND json_type(payload,?) IS NOT NULL AND json_type(payload,?) IS NOT NULL
                GROUP BY 1,2 ORDER BY 1,2
            """,
                (f'$.indices."{x}"', f'$.indices."{y}"', f'$.params."{x}"', f'$.params."{y}"'),
            )
            return [dict(x=i, y=j, score=score, count=count) for i, j, score, count in rows]


def _generation(path):
    # Never cache a live WAL or a hot rollback journal. Replacement and restore
    # can preserve mtime, so include file identity and metadata change time.
    if (
        path.with_name(path.name + "-wal").exists()
        or path.with_name(path.name + "-journal").exists()
    ):
        return None
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_ctime_ns, st.st_mtime_ns, st.st_size


@lru_cache(maxsize=8192)
def _catalog_summary(path, generation):
    return _summary(path, True, False)


def _summary(path, activity, immutable):
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?immutable=1", uri=True)
        if immutable
        else sqlite3.connect(path)
    ) as db:
        db.execute("BEGIN")
        if not ready(db, "search"):
            return None
        row = db.execute(
            "SELECT metadata, final IS NOT NULL, (SELECT count(*) FROM results) FROM study"
        ).fetchone()
        if row:
            meta = json.loads(row[0])
            plan = meta["plan"]
            timing = {}
            if activity:
                (timing["updated_at"],) = db.execute("SELECT updated FROM activity").fetchone()
            return dict(
                **timing,
                study_id=plan["study_id"],
                market=meta["market"],
                method=plan["method"],
                hypothesis=plan["hypothesis"],
                origin=plan["origin"],
                created_via=meta["created_via"],
                budget=plan["budget"],
                unique=meta["unique"],
                completed=row[2],
                finalized=bool(row[1]),
            )


def _catalog(directory, paths):
    """Disposable display index. Never consulted for exposure, replay or execution."""
    from quantlab.data.catalog import atomic

    path = directory / ".catalog-v1"
    cached = {}
    if path.is_file():
        try:
            checksum, body = path.read_bytes().split(b"\n", 1)
            if sha256(body).hexdigest().encode() == checksum:
                cached = json.loads(body)
        except (OSError, ValueError):
            pass
    updated = {}
    for study in paths:
        try:
            stamp = _generation(study)
            if not stamp:
                result = _summary(study, True, False)
            else:
                key = list(stamp)
                entry = cached.get(study.name)
                result = entry[1] if entry and entry[0] == key else _catalog_summary(study, stamp)
                if result:
                    updated[study.name] = [key, result]
        except FileNotFoundError:
            continue
        if result:
            yield {**result, "market": dict(result["market"])}
    if updated != cached:
        body = encode(updated).encode()
        try:
            atomic(path, sha256(body).hexdigest().encode() + b"\n" + body)
        except OSError:
            pass  # A read-only workspace can still display the authoritative records.
