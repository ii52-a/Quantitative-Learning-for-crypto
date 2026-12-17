"""One catalog for both clients. A study, an execution attempt and a report have distinct IDs."""

import json
from datetime import UTC, datetime
from html import escape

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


def records(root, *, scope="all", channel="", status="", q="", limit=25, offset=0, jobs=None):
    if scope not in ("all", "trial", "search", "verification", "job", "report", "simulation"):
        raise ValueError("Unknown record type")
    if limit < 1 or limit > 200 or offset < 0:
        raise ValueError("Expected limit 1..200 and nonnegative offset")
    query = q.strip().casefold()
    matches = []
    for r in entries(root, scope, jobs):
        if channel and r["channel"] != channel:
            continue
        if status == "active":
            if r["status"] not in ("running", "queued", "starting", "cancelling", "active"):
                continue
        elif status and r["status"] != status:
            continue
        if query and not any(query in str(v).casefold() for v in r.values() if isinstance(v, str)):
            continue
        matches.append(r)
    matches.sort(
        key=lambda r: (datetime.fromisoformat(r["time"]).astimezone(UTC), r["type"], r["id"]),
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

    header = document["record"]
    source = document["source"]
    data = document["data"]

    def safe(v):
        return escape(str(v))

    label = {True: "合成行情", False: "历史行情", None: "来源未标注"}.get(source.get("synthetic"))
    title = safe(header["title"])
    summary = (
        data.get("summary")
        or data.get("test")
        or data.get("metrics")
        or (data.get("final") or {}).get("test")
    )
    fields = [
        ("报告时间", header["time"]),
        ("记录类型", source.get("job_kind") or source["type"]),
        ("来源 ID", source["id"]),
        ("行情", label),
        ("标的", source.get("symbol") or "—"),
        ("周期", source.get("interval") or "—"),
    ]
    market = data.get("market") or data.get("scenario") or data.get("snapshot") or {}
    if market.get("dataset"):
        fields.extend(
            [
                ("数据集", market["dataset"]),
                ("快照版本", market.get("version") or market.get("dataset_version") or "—"),
            ]
        )
    if data.get("fees") is not None:
        fields.append(("费用 USDT", data["fees"]))
    if "ranking" in data:
        fields.extend(
            [
                ("完成候选", data["completed"]),
                ("入榜", data["eligible"]),
                ("测试段", "已封存" if data.get("final") else "未启用"),
            ]
        )
    if summary:
        for key, name in (
            ("return_pct", "收益率 %"),
            ("total_return_pct", "收益率 %"),
            ("max_drawdown_pct", "最大回撤 %"),
            ("trades", "交易次数"),
            ("total_trades", "交易次数"),
            ("fees", "费用 USDT"),
        ):
            if key in summary:
                fields.append((name, summary[key]))
        isolated = summary.get("isolated") or {}
        for key, name in (
            ("direction", "交易方向"),
            ("status", "结算状态"),
            ("long_trades", "多头交易"),
            ("short_trades", "空头交易"),
            ("long_net", "多头净损益 USDT"),
            ("short_net", "空头净损益 USDT"),
            ("funding_paid", "净支付资金费 USDT"),
            ("liquidations", "强平次数"),
            ("liquidation_penalties", "强平罚金 USDT"),
        ):
            if key in isolated:
                fields.append((name, isolated[key]))
    rows = "".join(f"<tr><th>{k}</th><td>{safe(v)}</td></tr>" for k, v in fields)
    ranking = ""
    candidates = data.get("ranking") or data.get("top_results")
    if candidates:
        heading = "验证段排名" if "ranking" in data else "选参排名"
        ranked = "".join(
            f"<tr><td>{i}</td><td>{safe(row.get('score'))}</td>"
            f"<td>{safe(json.dumps(row.get('params'), ensure_ascii=False))}</td></tr>"
            for i, row in enumerate(candidates, 1)
        )
        ranking = f"<h2>{heading}</h2><table><tr><th>名次</th><th>得分</th><th>参数</th></tr>{ranked}</table>"
    details = safe(json.dumps(document, ensure_ascii=False, indent=2))
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QuantLab · {title}</title><style>
body{{background:#fff;max-width:920px;margin:3rem auto;padding:0 1rem;color:#162339;font:15px/1.7 system-ui;overflow-wrap:anywhere}}
b{{color:#435ec6}}table{{width:100%;border-collapse:collapse}}th,td{{padding:8px;text-align:left;border-bottom:1px solid #dee4ef}}
summary{{cursor:pointer;margin-top:2rem}}th{{width:28%}}pre{{white-space:pre-wrap;background:#f3f6fc;padding:1rem}}
@media (prefers-color-scheme:dark) {{
body{{color:#e6edff;background:#131a27}}b{{color:#99afff}}pre{{background:#0b0f18}}th,td{{border-color:#253044}}
}}
</style><body><b>QuantLab / 研究报告</b><h1>{title}</h1><table>{rows}</table>
<p>仅用于研究复盘。合成数据不能用于评价真实交易表现。</p>
{ranking}<details><summary>归档明细</summary><pre>{details}</pre></details></body></html>"""
