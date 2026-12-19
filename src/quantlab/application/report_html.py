"""Short, script-free summaries for both CLI exports and the report viewer."""

import json
from html import escape

STYLE = """
*{box-sizing:border-box}
body{max-width:940px;margin:auto;padding:22px;color:#152030;background:white;
font:14px/1.55 system-ui;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
header,aside,section{display:flex;flex-wrap:wrap;gap:8px 20px}
header,aside,p,summary,th{color:#566476}
h1{font-size:21px;margin:4px 0}h2{font-size:16px;margin:20px 0 6px}
p{margin:5px 0}section{background:#f3f6fa;padding:14px;margin:8px 0}
section div{flex:1 1 130px}strong{display:block;font-size:20px}
.plus{color:#087b61}.minus{color:#bc3647}
table{width:100%;border-collapse:collapse}td,th{padding:7px;text-align:right;
border-bottom:1px solid #b6c3d34a;white-space:nowrap}td:first-child,th:first-child{text-align:left}
th:nth-child(2){text-align:left}td.params{text-align:left;white-space:normal;min-width:120px}
article{overflow-x:auto}summary{cursor:pointer}details{margin:14px 0}
pre{white-space:pre-wrap;font-size:12px}small{font-size:12px}
@media screen{
body{color:#edf1f7;background:#171b21}section{background:#212731}
header,aside,p,summary,th{color:#adb8c8}.plus{color:#29cfa1}.minus{color:#ff7889}}
@media(max-width:540px){body{padding:12px}section div{flex-basis:40%}strong{font-size:16px}}
"""
LABELS = {
    "buy": "买入",
    "sell": "卖出",
    "fast": "快线",
    "slow": "慢线",
    "signal": "信号线",
    "entry": "入场周期",
    "exit": "离场周期",
    "lower": "低位",
    "upper": "高位",
    "period": "周期",
    "direction": "方向",
    "stop": "止损",
    "take": "止盈",
    "hold": "最长持仓",
    "cooldown": "平仓冷却",
    "trail": "移动止损 %",
    "breakeven": "保本触发 %",
    "atr_period": "ATR 周期",
    "up": "上轨倍数",
    "down": "下轨倍数",
    "short_low": "空头平仓",
    "short_high": "空头入场",
    "volatility": "ATR 周期",
    "width": "通道倍数",
}
DIRECTIONS = {"long": "仅做多", "short": "仅做空", "both": "双向", "reverse": "反手"}
KINDS = {
    "trial": "单次回测",
    "verification": "跨市场验证",
    "search": "参数搜索",
}


def safe(value):
    return escape(str(value)) if value is not None else "—"


def number(value, suffix="", digits=2):
    if not isinstance(value, (int, float)):
        return safe(value)
    return f"{value:,.{digits}f}{suffix}"


def params(values):
    if not isinstance(values, dict):
        return safe(values)
    parts = []
    for key in [k for k in LABELS if k in values] + [k for k in values if k not in LABELS]:
        value = values[key]
        if isinstance(value, dict):
            right = value.get("right")
            line = (
                right if isinstance(right, dict) and right.get("indicator") else value.get("left")
            )
            if isinstance(line, dict) and line.get("indicator"):
                value = str(line["indicator"]).upper()
                if line.get("period"):
                    value += f" {line['period']}"
                if line.get("macd"):
                    value += " " + "/".join(
                        str(line["macd"].get(k, "—")) for k in ("fast", "slow", "signal")
                    )
            else:
                value = "组合条件"
        if key in ("stop", "take") and isinstance(value, (int, float)):
            value = str(value) + (" × ATR" if "atr_period" in values else "%")
        if key == "direction":
            value = DIRECTIONS.get(str(value), value)
        parts.append(f"{safe(LABELS.get(key, key))} {safe(value)}")
    return " · ".join(parts) or "固定参数"


def metrics(summary):
    trades = summary["trades"]
    fields = [
        ("净盈亏 USDT", summary["net_pnl"], ""),
        ("净收益率", summary["return_pct"], "%"),
        ("最大回撤", summary["max_drawdown_pct"], "%"),
        ("交易次数", trades, ""),
    ]
    cells = []
    for name, value, unit in fields:
        if value is None:
            continue
        tone = ""
        if name in ("净收益率", "净盈亏 USDT") and isinstance(value, (int, float)) and value:
            tone = "plus" if value > 0 else "minus"
        text = safe(value) if name == "交易次数" else number(value, unit)
        cells.append(f'<div>{name}<strong class="{tone}">{text}</strong></div>')
    side = summary["isolated"]
    info = [
        f"资金 {number(summary['initial'])} → {number(summary['final'])} USDT",
        "手续费 " + number(summary["fees"], " USDT", 4),
        "胜率 " + (number(summary["win_rate"], "%") if trades else "—"),
        f"成交笔数 {safe(side['fills'])}",
    ]
    if summary["forced_exit"]:
        info.append("期末有强制平仓")
    if side.get("status") == "liquidated":
        info.append("已强平")
    elif side.get("status") == "risk_stop":
        info.append("风控终止")
    risk = (
        "<details><summary>多空损益与风控</summary><aside>"
        + "".join(
            f"<span>{v}</span>"
            for v in [
                DIRECTIONS.get(side["direction"], safe(side["direction"])),
                f"多头 {safe(side['long_trades'])} 笔 · 净损益 {number(side['long_net'])} USDT",
                f"空头 {safe(side['short_trades'])} 笔 · 净损益 {number(side['short_net'])} USDT",
                f"资金费净支出 {number(side['funding_paid'], ' USDT', 4)}",
                f"强平 {safe(side['liquidations'])} 次 · 罚金 {number(side['liquidation_penalties'])} USDT",
            ]
        )
        + "</aside></details>"
    )
    return (
        "<section>"
        + "".join(cells)
        + "</section><aside>"
        + "".join(f"<span>{v}</span>" for v in info)
        + "</aside>"
        + risk
    )


def table(columns, rows):
    titles = "".join(f"<th>{c}</th>" for c in columns)
    return f"<article><table><thead><tr>{titles}</tr></thead><tbody>{''.join(rows)}</tbody></table></article>"


def search_summary(data):
    ranking = data["ranking"]
    fixed = data.get("unique") == 1
    leader = data.get("selected") or (ranking[0] if ranking else data.get("unranked"))
    body = ""
    if not ranking:
        body = "<p>没有符合排名条件的组合。请检查每段交易次数、强平和风控状态。</p>"
    if data.get("closest"):
        body = "<h2>没有符合排名条件的组合 · 最接近的候选</h2>" + "".join(
            f"<p>{params(r['params'])} · {safe('，'.join(r['exclusions']))}</p>"
            for r in data["closest"]
        )
    if leader:
        heading = (
            "回测参数"
            if fixed
            else (
                "验证排名第一"
                if ranking
                else "最接近 · 未入榜"
                if data.get("closest")
                else "首组结果 · 未入榜"
            )
        )
        if data.get("selected"):
            heading = f"所选候选 · {safe(leader['trial_id'])}"
        body += f"<h2>{heading}　{params(leader['params'])}</h2>"
        for i, fold in enumerate(leader["folds"], 1):
            title = "验证段" if len(leader["folds"]) == 1 else f"验证段 {i}"
            if "bars" in fold["validation"]:
                title += f" · {safe(fold['validation']['bars'])} 根"
            body += f"<p>{title}</p>" + metrics(fold["validation"])
    if data.get("final"):
        final = data["final"]
        body += (
            "<h2>最终测试 · 已封存</h2>"
            + f"<p>封存胜出者 {safe(final.get('trial_id'))} · {params(final.get('params', {}))}</p>"
            + metrics(final["test"])
        )
    audit = data.get("audit")
    if audit:
        conclusion = "已封存且未发现已知接触" if audit["independent"] else "不能确认独立性"
        reasons = " · ".join(f"{safe(k)} {safe(v)}" for k, v in audit["evidence"].items())
        if not reasons:
            reasons = "未发现已知重叠" if audit["finalized"] else "尚未封存，未发现已知重叠"
        body += f"<h2>归档时样本审计 · {conclusion}</h2><p>{reasons}</p>"
        if audit.get("repeated_test"):
            body += "<p>存在重复测试，不新增独立证据。</p>"
    elif data.get("final"):
        hits = len(data["final"].get("holdout_overlaps", []))
        body += f"<p>旧报告未冻结完整审计，已知重叠 {hits} 项，不能确认独立性。</p>"
    if not fixed and ranking:
        rows = []
        for i, candidate in enumerate(ranking, 1):
            returns = " / ".join(
                number(f["validation"]["return_pct"], "%") for f in candidate["folds"]
            )

            def column(key, candidate=candidate):
                return (
                    " / ".join(
                        number(g["metrics"].get(key), digits=3)
                        for g in candidate.get("validation_scores", [])
                    )
                    or "—"
                )

            finals = " / ".join(number(f["validation"]["final"]) for f in candidate["folds"])
            rows.append(
                f'<tr><td>{i}</td><td class="params">{params(candidate["params"])}</td>'
                f"<td>{returns}</td><td>{finals}</td><td>{column('max_drawdown_pct')}</td>"
                f"<td>{column('payoff')}</td><td>{column('sharpe')}</td><td>{column('trades')}</td><td>{number(candidate['score'], digits=4)}</td></tr>"
            )
        body += "<h2>验证段排名</h2>" + table(
            [
                "名次",
                "参数",
                "各段净收益率",
                "期末权益",
                "回撤 %",
                "盈亏比",
                "夏普",
                "交易数",
                "得分",
            ],
            rows,
        )
        weight = data["plan"].get("drawdown_weight", 1)
        rule = data.get("formula") or f"净收益率减去 {weight} 倍最大回撤"
        body += f"<p>每段得分为 {safe(rule)}，多段取平均。各段独立计算。</p>"
    return body


def render(document):
    source, header, data = document["source"], document["record"], document["data"]
    label = {True: "合成行情", False: "历史行情", None: "来源未标注"}.get(
        source.get("synthetic"), "来源未标注"
    )
    kind = source["type"]
    title = safe(header["title"])
    market = data.get("market") or data.get("scenario") or data.get("snapshot") or {}
    facts = [
        ("报告时间", header["time"]),
        ("来源 ID", source["id"]),
        ("数据集", market.get("dataset")),
        ("快照版本", market.get("version") or market.get("dataset_version")),
    ]
    caption = KINDS[kind]
    if kind == "search":
        from datetime import UTC, datetime

        for i, region in enumerate(data.get("validation_windows", []), 1):
            dates = [
                datetime.fromtimestamp(region[k] / 1000, UTC).strftime("%Y-%m-%d %H:%M")
                for k in ("start", "end")
            ]
            facts.append((f"验证段 {i} UTC（不含结束）", " 至 ".join(dates)))
        method = {
            "grid": "网格",
            "random": "随机",
            "tpe": "TPE 调参",
            "anneal": "模拟退火",
            "hybrid": "全局探索后细化",
            "evolution": "进化搜索",
            "auto": "自动",
        }.get(data.get("sampler", {}).get("method", data["plan"].get("method")), "参数搜索")
        caption = (
            "单组回测"
            if data.get("unique") == 1
            else method + f" · 已算 {safe(data['completed'])} 组 · 入榜 {safe(data['eligible'])} 组"
        )
        caption += " · " + ("测试段已封存" if data.get("final") else "测试段未启用")
        body = search_summary(data)
        if version := data.get("saved_version"):
            start, end = [
                datetime.fromtimestamp(market[k] / 1000, UTC).isoformat()
                for k in ("start", "test_start")
            ]
            body += (
                f"<h2>策略版本 {safe(version['revision'])}</h2><p>{safe(version['id'])} · {safe(version['note'])}</p>"
                f"<p>学习区间 {start} 至 {end}（不含结束）</p>"
                f"<p>方向 {safe(version['rules']['direction'])} · 保护 {safe(version['rules'].get('protection') or '未设置')}</p>"
                "<p>学习区间结果仅供样本内比较，不能作为独立测试证据。</p>"
            )
            body += "<h2>测试期模拟</h2>"
            if not version["tests"]:
                body += "<p>× 未测试</p>"
            for test in version["tests"]:
                dates = [
                    datetime.fromtimestamp(test[k] / 1000, UTC).isoformat()
                    for k in ("start", "end")
                ]
                status = {"completed": "已完成", "failed": "失败", "cancelled": "已取消"}[
                    test["status"]
                ]
                result = number(test["return_pct"], "%") if test["return_pct"] is not None else "—"
                overlap = " · 区间重叠" if test["overlap"] else ""
                body += f"<p>{dates[0]} 至 {dates[1]} · {status} · {result}{overlap}</p>"
    else:
        summary = data["summary"] if kind == "trial" else data["test"]
        body = metrics(summary)
        if market.get("params"):
            body += f"<p>{params(market['params'])}</p>"
    costs = (data.get("plan") or {}).get("costs") or data.get("costs") or market
    if kind == "verification" and "cost_sources" in data:
        origin = "目标合约" if data["cost_sources"]["filters"] == "target" else "原研究统一假设"
        facts.extend(
            [
                ("合约精度来源", origin),
                ("精度与最小金额", costs["risk"].get("filters", "未设置")),
                ("费用来源", "原研究"),
                (
                    "资金费来源",
                    "目标历史序列"
                    if data["cost_sources"]["funding"] == "target"
                    else "原研究固定费率",
                ),
            ]
        )
    if "leverage" in costs:
        facts.extend(
            [
                ("杠杆", costs["leverage"]),
                ("单边费率", costs.get("fee_rate")),
                ("滑点 bps", costs.get("slippage_bps")),
            ]
        )
    metadata = "".join(
        f"<p>{name}　{safe(value)}</p>" for name, value in facts if value is not None
    )
    raw = escape(json.dumps(document, ensure_ascii=False, indent=2))
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QuantLab · {title}</title><style>{STYLE}</style><body>
<header><b>QuantLab</b><span>{safe(source.get("symbol"))} · {safe(source.get("interval"))}</span><span>{label}</span></header>
<h1>{title}</h1><p>{caption}</p>{body}
<details><summary>数据版本与成本</summary>{metadata}</details>
<details><summary>归档明细</summary><pre>{raw}</pre></details>
<small>仅用于研究复盘。合成数据不能用于评价真实交易表现。</small></body></html>"""
