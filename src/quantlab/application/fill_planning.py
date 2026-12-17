"""Offline advice from the exact same normalized gap set and ordering as the executor."""

from collections import Counter
from itertools import islice

from quantlab.domain.mapping import ENGINE
from quantlab.domain.search import SearchPlan
from quantlab.infrastructure.fill_resources import free_bytes
from quantlab.infrastructure.fills import FillStore

from . import coverage, fill


def advise(root, scope, view, *, limit=20, offset=0, mode="least-covered", max_new=None):
    if mode not in fill.MODES or view not in {"gaps", "estimate", "suggest"}:
        raise ValueError("Unknown scheduling mode or planning view")
    with FillStore(root).session() as ledger:
        row, spec = ledger.scope(scope)
        normalized = coverage.normalize(spec)
        if normalized[0] != row["scope_id"] or row["engine"] != ENGINE:
            raise ValueError("Scope or engine changed. Save a new preview")
        spec["options"]["study"] = None
        inventory = fill.Inventory(normalized)
        if max_new is not None:
            spec["options"]["max_new"] = max_new
        result = coverage.preview(root, spec, normalized=normalized, write=inventory.observe)
        claims = {r[0].hex() for r in ledger.db.execute("SELECT eid FROM claims")}
        prior = ledger.db.execute(
            """SELECT sum(added),
            sum(json_extract(metrics,'$.charged_bytes')),
            sum(json_extract(metrics,'$.elapsed_ms')),
            sum(json_extract(metrics,'$.attempt_added')) FROM fill_runs JOIN fill_runtime USING(run_id)
            WHERE saved_id=? AND added>0 AND metrics IS NOT NULL
            AND state NOT IN ('running','pausing','cancelling')""",
            (row["saved_id"],),
        ).fetchone()
    outcome = dict(
        scope_id=row["scope_id"],
        saved_id=row["saved_id"],
        as_of_ms=result["as_of_ms"],
        market=result["market"],
        **fill.summary(result),
        mode=mode,
    )
    if view == "estimate":
        count = result["budget_cap"]
        return dict(
            **outcome,
            budget_cap=count,
            remaining=result["remaining"],
            signature_bytes=result["signature_bytes"],
            free_bytes=free_bytes(root),
            measured_writes=prior[0] or 0,
            estimated_bytes=round(count * prior[1] / prior[0]) if prior[0] and prior[1] else None,
            estimated_seconds=round(count * prior[2] / prior[3] / 1000, 3) if prior[3] else None,
        )
    items = inventory.candidates(mode, set())
    cap = result["budget_cap"]
    if view == "suggest":
        limits = spec["options"]["family_limits"]

        def proposals():
            counts = Counter()
            for item in items:
                family = item["family"]
                if item["eid"] not in claims and counts[family] < limits.get(family, cap):
                    counts[family] += 1
                    yield item

        selected = list(islice(proposals(), min(limit, cap)))
    else:
        selected = list(islice(items, offset, offset + limit))
        outcome["next_offset"] = offset + limit if result["gaps"] > offset + limit else None
    plan = SearchPlan.model_validate(spec["plan"])
    outcome["items"] = [
        dict(
            evaluation_id=t["eid"],
            family_id=t["family"],
            start_ms=t["market"]["start"],
            indices=t["indices"],
            params=plan.expand(t["indices"])[0],
            shard=t["shard"],
            claimed=t["eid"] in claims,
        )
        for t in selected
    ]
    return outcome
