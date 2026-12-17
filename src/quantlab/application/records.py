"""One catalog for both clients. A study, an execution attempt and a report have distinct IDs."""

import json
from datetime import UTC, datetime

from quantlab.domain.experiments import Trial
from quantlab.infrastructure.exposure import external_results
from quantlab.infrastructure.records import ReportStore, job_entries, trial_entries
from quantlab.infrastructure.search_store import SearchStore
from quantlab.infrastructure.settings import web_runtime


def market_fields(market):
    return {k: market.get(k) for k in ("symbol", "interval", "synthetic")}


def result_market(result):
    """Persist only provenance fields in the job index, without duplicating the result."""
    trials = result.get("trials")
    source = (
        trials[0]["scenario"] if trials else result.get("market") or result.get("metrics") or result
    )
    fields = market_fields({**source, **(result.get("snapshot") or {})})
    return {key: value for key, value in fields.items() if value is not None}


def job_entry(job):
    config = job.get("config", {})
    market = {
        **config,
        **(config.get("context") or {}),
        **(config.get("market") or {}),
        **(job.get("result_market") or {}),
    }
    if job["kind"] == "live":
        market["synthetic"] = True
    return dict(
        type="job",
        id=job["id"],
        job_kind=job["kind"],
        channel="web",
        title=config.get("study_id")
        or market.get("strategy")
        or config.get("source_job")
        or job["kind"],
        study_id=config.get("study_id"),
        source_id=config.get("source_job"),
        status=job["status"],
        time=job.get("ended_at") or job["created_at"],
        estimated=not job.get("ended_at") and job.get("estimated_start", False),
        message=job.get("message", ""),
        progress=job.get("progress"),
        has_result=bool(job.get("has_result")),
        **market_fields(market),
    )


def search_entry(item):
    budget = min(item["budget"], item["unique"])
    state = "sealed" if item["finalized"] else "ready" if item["completed"] >= budget else "partial"
    return dict(
        type="search",
        id=item["study_id"],
        study_id=item["study_id"],
        title=item["hypothesis"],
        channel=item["created_via"],
        origin=item["origin"],
        method=item["method"],
        time=item["updated_at"],
        estimated=item["estimated"],
        status=state,
        progress=dict(current=item["completed"], total=budget),
        **market_fields(item["market"]),
    )


def verification_entry(item):
    return dict(
        type="verification",
        id=item["id"],
        study_id=item["study_id"],
        title=item["study_id"],
        time=item["verified_at"],
        channel=item.get("created_via", "unknown"),
        status="completed",
        **market_fields(item["market"]),
    )


def entries(root, scope, jobs):
    if scope in ("all", "simulation"):
        from quantlab.infrastructure.simulation import entries as simulations

        yield from simulations(root)
    if scope in ("all", "trial"):
        yield from trial_entries(root)
    if scope in ("all", "search"):
        for s in SearchStore.studies(root, activity=True):
            yield search_entry(s)
    if scope in ("all", "verification"):
        for v in external_results(root):
            yield verification_entry(v)
    if scope in ("all", "report"):
        yield from ReportStore(root).entries()
    if scope in ("all", "job", "report"):
        summaries = jobs if jobs is not None else map(job_entry, job_entries(root))
        for item in summaries:
            if scope != "report" or item["job_kind"] in ("report", "enhanced"):
                yield item


def timestamp(row):
    return datetime.fromisoformat(row["time"]).astimezone(UTC)


def grouped(rows):
    """Resolve typed ownership before filtering and paging. Keep orphaned sources visible."""
    rows = sorted(rows, key=timestamp, reverse=True)
    owners = {}
    parents = {}
    for r in rows:
        kind = r["type"]
        if kind in ("job", "report", "verification"):
            continue
        key = (kind, r.get("study_id") or r["id"]) if kind == "trial" else (kind, r["id"])
        parents.setdefault(key, r)
        owners[kind, r["id"]] = key
        if r.get("job_id"):
            owners["job", r["job_id"]] = key
    for r in rows:
        if r["type"] == "verification":
            key = ("search", r["study_id"])
            parents.setdefault(key, r)
            owners["verification", r["id"]] = key
    for r in rows:
        if r["type"] == "job":
            key = owners.get(("job", r["id"]))
            if (
                not key
                and r["job_kind"] in ("search", "experiment", "preview")
                and r.get("study_id")
            ):
                key = ("trial" if r["job_kind"] == "experiment" else "search", r["study_id"])
            owners["job", r["id"]] = key or ("job", r.get("source_id") or r["id"])
    for r in rows:
        if r["type"] == "job":
            source = ("job", r.get("source_id") or r["id"])
            key = owners.get(source, source)
            owners["job", r["id"]] = key
            if not r.get("source_id"):
                parents.setdefault(key, r)
    groups = {}
    for r in rows:
        source = (
            (r["source_type"], r["source_id"]) if r["type"] == "report" else (r["type"], r["id"])
        )
        key = owners.get(source, source)
        groups.setdefault(key, []).append(r)
    for key, members in groups.items():
        parent = parents.get(key, members[0])
        yield {**parent, "details": [r for r in members if r is not parent]}


def records(
    root, *, scope="all", channel="", status="", q="", limit=25, offset=0, jobs=None, main=False
):
    if scope not in ("all", "trial", "search", "verification", "job", "report", "simulation"):
        raise ValueError("Unknown record type")
    if limit < 1 or limit > 200 or offset < 0:
        raise ValueError("Expected limit 1..200 and nonnegative offset")
    query = q.strip().casefold()
    matches = []
    combine = scope == "all" or (main and scope in ("trial", "search", "simulation"))
    rows = entries(root, "all" if combine else scope, jobs)
    if combine:
        rows = (r for r in grouped(rows) if scope == "all" or r["type"] == scope)

    def match(r):
        if channel and r["channel"] != channel:
            return False
        if status == "active":
            if r["status"] not in ("running", "queued", "starting", "cancelling", "active"):
                return False
        elif status and r["status"] != status:
            return False
        return not query or any(query in v.casefold() for v in r.values() if isinstance(v, str))

    for r in rows:
        if match(r) or any(map(match, r.get("details", ()))):
            matches.append(r)
    matches.sort(
        key=lambda r: (max(map(timestamp, [r, *r.get("details", ())])), r["type"], r["id"]),
        reverse=True,
    )
    return dict(
        total=len(matches), limit=limit, offset=offset, items=matches[offset : offset + limit]
    )


def freeze(root, kind, identifier, *, channel, manager=None):
    """Freeze completed data only. Never call the evaluator or consume the holdout."""
    if kind == "simulation":
        from quantlab.application.simulation import report as simulation_report

        source, data = simulation_report(root, identifier)
    elif kind == "search":
        from quantlab.application.search import report

        data = report(root, identifier, limit=10)
        if not data["completed"]:
            raise ValueError("尚无完成的候选")
        # An excluded first row is immutable. Never promote it to the ranking.
        if not data["ranking"]:
            _, rows, _ = SearchStore(root, identifier).read(limit=1)
            data["unranked"] = rows[0]
        # Keep the metadata and ranking from the same SQLite read transaction.
        plan = data["plan"]
        source = dict(
            type=kind,
            id=identifier,
            study_id=identifier,
            title=plan["hypothesis"],
            channel=data.get("created_via", "unknown"),
            origin=plan["origin"],
            **market_fields(data["market"]),
        )
    elif kind == "trial":
        source = next(trial_entries(root, identifier), None) if identifier else None
        if not source:
            raise LookupError("Unknown trial")
        data = Trial.model_validate_json(source.pop("payload")).model_dump(mode="json")
        if data["status"] != "completed":
            raise ValueError("仅能归档已完成的实验")
    elif kind == "verification":
        data = next((v for v in external_results(root) if v["id"] == identifier), None)
        if data is None:
            raise LookupError("Unknown verification")
        source = verification_entry(data)
    elif kind == "job":
        if manager is None:
            job = next((j for j in job_entries(root) if j["id"] == identifier), None)
            if job is None:
                raise LookupError("Unknown job")
            directory = web_runtime() / "jobs" / identifier
        else:
            job = manager.get(identifier)
            directory = manager.directory(identifier)
        if (
            job["kind"] not in ("backtest", "holdout", "optimization", "enhanced")
            or job["status"] != "completed"
        ):
            raise ValueError("请选择已完成的回测、样本外测试、优化或强化任务")
        source = job_entry(job)
        result = json.loads((directory / "result.json").read_bytes())
        # Never package process state, audit paths, serialized Python objects or raw logs.
        allowed = (
            "metrics",
            "fees",
            "fills",
            "bars",
            "configuration",
            "strategy",
            "strategy_params",
            "snapshot",
            "report_text",
            "best_params",
            "best_score",
            "top_results",
            "optimization_method",
            "selection_context",
            "total_iterations",
            "scenarios",
            "monte_carlo",
            "walk_forward",
        )
        data = {k: result[k] for k in allowed if k in result}
        if job["kind"] == "enhanced":
            data.update({k: v for k, v in result.items() if k.endswith("_error")})
        if not data:
            raise ValueError("没有可归档的结果")
        context = data.get("selection_context") or {}
        (context.get("selection_source") or {}).pop("path", None)
        source.update(result_market(result))
    else:
        raise ValueError("Unsupported source type")
    return ReportStore(root).archive(source, data, channel)


def render_html(document):
    """Static standalone report. Values in old records and user hypotheses are untrusted text."""
    if document["source"]["type"] == "simulation":
        from quantlab.application.simulation_report import render

        return render(document)

    from quantlab.application.report_html import render

    return render(document)
