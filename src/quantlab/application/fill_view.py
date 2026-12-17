"""Disposable index for the selected fill. Never used to schedule or skip work."""

import sqlite3
from collections import Counter
from threading import Lock

from quantlab.data.bars import now_ms
from quantlab.domain.mapping import ENGINE
from quantlab.domain.search import SearchPlan, digest
from quantlab.infrastructure.fills import FillStore
from quantlab.infrastructure.mapping import MappingStore

from . import coverage


class FillView:
    """Keep one disk-backed scope and apply committed mappings since its watermark."""

    def __init__(self):
        self.lock = Lock()
        self.db = None

    def close(self):
        with self.lock:
            if self.db:
                self.db.close()
                self.db = None

    def _build(self, ledger, key, spec, store, identity):
        if self.db:
            self.db.close()
        self.db = None
        plan = SearchPlan.model_validate(spec["plan"])
        spec["options"]["study"] = None
        normalized = coverage.normalize(spec)
        if normalized[0] != key["scope_id"] or key["engine"] != ENGINE:
            raise ValueError("Scope or engine changed. Save a new preview")
        # Read before enumeration so a racing commit can be replayed idempotently.
        high = 0
        if identity is not None:
            with store.read() as src:
                high = src.execute("SELECT coalesce(max(id),0) FROM evaluations").fetchone()[0]
        db = sqlite3.connect("", check_same_thread=False, uri=True)
        try:
            db.execute("""CREATE TABLE targets(
                id INTEGER PRIMARY KEY,eid BLOB,sid TEXT,stamp INTEGER,
                x TEXT,y TEXT,state TEXT,reason TEXT)""")
            path = FillStore(ledger.root).path.resolve().as_uri()
            db.execute("ATTACH DATABASE ? AS jobs", (path + "?mode=ro",))
            self.counts = {}
            self.total = Counter()

            def write(item):
                x, y = item["x"], item["y"]
                k = str(x), str(y)
                if len(self.counts) < 2500:
                    self.counts.setdefault(k, Counter())
                for counter in (self.total, self.counts.get(k)):
                    if counter is not None:
                        counter[item["state"]] += 1
                        if item["reason"] and item["state"] == "mapped":
                            counter["unreplayable"] += 1
                db.execute(
                    "INSERT INTO targets VALUES(NULL,?,?,?,?,?,?,?)",
                    (
                        bytes.fromhex(item["evaluation_id"]),
                        item["strategy_id"],
                        item["start_ms"],
                        x,
                        y,
                        item["state"],
                        item["reason"],
                    ),
                )

            result = coverage.preview(ledger.root, spec, normalized=normalized, write=write)
            db.execute("CREATE UNIQUE INDEX by_eid ON targets(eid)")
            db.execute("CREATE INDEX by_cell ON targets(x,y,id)")
            db.commit()
        except BaseException:
            db.close()
            raise
        self.db = db
        self.saved = key["saved_id"]
        self.high = high
        self.plan = plan
        self.markets = normalized[1]
        self.strategies = normalized[2]
        self.cell_count = result["cell_count"]
        self.axes = result["axes"]
        self.stamp = result["as_of_ms"]
        self.guards = result["protection_id"]

    def _advance(self, store):
        with store.read() as src:
            high = src.execute("SELECT coalesce(max(id),0) FROM evaluations").fetchone()[0]
            if high < self.high:
                return False
            rows = src.execute(
                """SELECT e.hash FROM evaluations e JOIN reports r ON r.id=e.report_id
                WHERE e.id>? AND e.id<=?""",
                (self.high, high),
            )
            while keys := rows.fetchmany(500):
                marks = ",".join("?" for _ in keys)
                found = self.db.execute(
                    f"""SELECT id,x,y,state FROM targets
                    WHERE eid IN ({marks}) AND state IN ('blocked','gap')""",
                    [r[0] for r in keys],
                ).fetchall()
                with self.db:
                    self.db.executemany(
                        "UPDATE targets SET state='mapped' WHERE id=?", [(r[0],) for r in found]
                    )
                for _, x, y, state in found:
                    for counter in (self.total, self.counts.get((x, y))):
                        if counter is not None:
                            counter[state] -= 1
                            counter["mapped"] += 1
                            if state == "blocked":
                                counter["unreplayable"] += 1
            self.high = high
        return True

    def page(self, ledger, run, *, x=None, y=None, after=0, limit=50, refresh=False):
        with self.lock:
            status = ledger.status(run)
            store = MappingStore(ledger.root)
            identity = store.path.stat().st_ino if store.path.exists() else None
            if (
                refresh
                or not self.db
                or self.saved != status["saved_id"]
                # A newly created store can be replayed from zero. Replacing a store cannot.
                or (self.identity is not None and self.identity != identity)
                or digest(coverage.protections(ledger.root, self.markets)) != self.guards
                or (identity is not None and not self._advance(store))
            ):
                key, spec = ledger.scope(status["saved_id"])
                self._build(ledger, key, spec, store, identity)
            self.identity = identity
            cells = []
            for (a, b), c in self.counts.items():
                cells.append(dict(x=int(a), y=int(b) if self.axes else b, **coverage.totals(c)))
            query = """SELECT t.id,t.eid,t.sid,t.stamp,t.state,t.reason,
                    c.token,f.disposition,f.reason FROM targets t
                    LEFT JOIN jobs.claims c ON c.eid=t.eid AND c.run_id=?
                    LEFT JOIN jobs.fill_results f ON f.run_id=? AND f.eid=t.eid
                    WHERE t.id>?"""
            params = [run, run, after]
            if x is not None and y is not None:
                query += " AND t.x=? AND t.y=?"
                params.extend([x, y])
            rows = self.db.execute(
                query + " ORDER BY t.id LIMIT ?", [*params, limit + 1]
            ).fetchall()
            items = []
            for _, eid, sid, stamp, state, reason, token, outcome, error in rows[:limit]:
                info = self.strategies[sid]
                items.append(
                    dict(
                        evaluation_id=eid.hex(),
                        strategy_id=sid,
                        start_ms=stamp,
                        params=self.plan.expand(info["indices"])[0],
                        family_id=info["family_id"],
                        state=state,
                        reason=reason,
                        disposition="inflight" if token else outcome,
                        error=error,
                    )
                )
            return dict(
                **coverage.totals(self.total),
                items=items,
                cells=cells,
                cell_count=self.cell_count,
                axes=self.axes,
                space={k: self.plan.space[k] for k in self.axes or []},
                market=self.markets[0],
                windows=len(self.markets),
                as_of_ms=now_ms(),
                checked_ms=self.stamp,
                next_after=rows[limit - 1][0] if len(rows) > limit else None,
            )
