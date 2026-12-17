"""Portable, script-free decision and execution review for an archived session."""

from datetime import UTC, datetime
from html import escape
from json import dumps

LABELS = {
    "entry": "入场 / 加仓",
    "reduce": "减仓",
    "stop": "止损",
    "take": "止盈",
    "liquidation": "强平",
    "fill": "成交",
    "cancelled": "已取消",
    "risk": "风险退出",
    "risk_stop": "风险终止",
    "end": "期末结算",
    "completed": "已完成",
    "active": "进行中",
    "paused": "暂停",
    "liquidated": "已强平",
    "alert": "价格提醒",
    "funding": "资金费",
    "ambiguous": "盘中路径有歧义",
    "rejected": "拒单",
    "timer": "按时观察",
    "resume": "恢复",
    "pause": "暂停",
    "handover": "交接",
    "budget": "预算用尽",
    "cancel": "取消",
}


def at(ms):
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d %H:%M")


def label(value):
    return escape(LABELS.get(value, value))


def outcome(event):
    if event["event"] == "fill":
        qty = event["qty"]
        return (
            f"{label(event['reason'])} · {'买' if qty > 0 else '卖'} {abs(qty):g} @ {event['price']:,.4f}"
            f" · {escape(event['role'])} 费用 {event['fee']:.4f}"
        )
    return (
        label(event["event"])
        + " · "
        + escape(
            str(event.get("reason", event.get("cost", event.get("price", event.get("path", "")))))
        )
    )


def decision(turn, previous):
    s = turn["state"]
    req = turn["request"]
    actions = req.get("actions") or req.get("action") or "观察"
    receipts = "<br>".join(outcome(e) for e in s["events"])
    actor = escape(req.get("model") or req["actor"])
    return f"""<details>
<summary><b>#{s["round"]:02d}</b> {at(previous["clock"])} → {at(s["clock"])} · {label(s["wake"])}
<strong>{s["account"]["equity"]:,.2f} USDT</strong></summary>
<p>{actor} · {escape(req["reason"])}</p>
<p>风险判断 · {escape(req["risk"])}</p>
<p>计划推进 {req.get("minutes", 0)} 分钟 · 轮末净仓 {s["qty"]:g} · 逐仓 {s["leverage"]}×</p>
<p>{receipts or "本轮无成交或提醒"}</p>
<pre>{escape(dumps(actions, ensure_ascii=False, indent=2))}</pre></details>"""


def render(document):
    data = document["data"]
    m = data["summary"]
    config = data["config"]
    market = data["market"]
    turns = data["timeline"]
    states = [t["state"] for t in turns]
    values = [t["account"]["equity"] for t in states]
    lo, hi = min(values), max(values)

    def y(v):
        return 132 - 114 * (v - lo) / max(hi - lo, 1e-8)

    points = " ".join(
        f"{10 + i * 880 / max(len(values) - 1, 1):.2f},{y(v):.2f}" for i, v in enumerate(values)
    )
    stats = [
        ("净盈亏 USDT", m["net_pnl"]),
        ("净收益率 %", m["return_pct"]),
        ("最大回撤 %", m["max_drawdown_pct"]),
        ("交易次数", m.get("trades", "—")),
        ("期末权益 USDT", values[-1]),
        ("最大实际杠杆", m["max_effective_leverage"]),
        ("持仓时间 %", m["exposure_pct"]),
        ("成交笔数", m["fills"]),
        ("手续费 USDT", m["fees"]),
        ("强平罚金 USDT", m.get("penalties", 0)),
        ("多头已实现毛利", m["long"]),
        ("空头已实现毛利", m["short"]),
        ("Maker 费用", m["maker"]),
        ("Taker 费用", m["taker"]),
        ("滑点成本", m["slippage"]),
        ("资金费", m["funding"]),
        ("拒单次数", m["rejections"]),
        ("歧义分钟数", m["ambiguous"]),
    ]
    cells = [
        f"<div>{k}<strong>{v:,.4f}</strong></div>"
        if isinstance(v, float)
        else f"<div>{k}<strong>{v}</strong></div>"
        for k, v in stats
    ]
    timeline = "".join(
        decision(turn, prev) for turn, prev in zip(turns[1:], states[:-1], strict=True)
    )
    symbol = escape(market["symbol"])
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QuantLab · {symbol} 模拟复盘</title><style>
body{{max-width:960px;margin:32px auto;padding:0 16px;color:#e3e7ef;background:#0c0f14;font:14px/1.7 system-ui;overflow-wrap:anywhere}}
b{{color:#f7c451}}h1,h2{{margin-bottom:6px}}p,section{{color:#a9b5c4}}section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:6px}}
section div,article,details{{background:#171d26;padding:12px 16px;border-radius:6px}}strong{{display:block;color:#fafbff;font-size:18px}}
details,article{{margin:6px 0}}summary{{cursor:pointer}}summary strong{{float:right;font-size:14px}}
summary:after{{content:'';display:block;clear:both}}pre{{white-space:pre-wrap;color:#afc8ea}}svg{{width:100%}}
@media print{{body,article,section div,details{{background:white;color:black}}strong,p,pre{{color:black}}}}
</style><body><b>QuantLab / 历史模拟 · {label(m["status"])}</b>
<h1>{symbol} · {m["steps"]} 轮决策</h1>
<p>{at(config["start"])} → {at(states[-1]["clock"])} UTC · {escape(market["source"])} · {"合成行情" if market["synthetic"] else "历史行情"} · 1m</p>
<section>{"".join(cells[:4])}</section>
<details><summary>成交、费用与风险</summary><section>{"".join(cells[4:])}</section></details>
<article><b>决策点权益 · USDT</b>
<svg viewBox="0 0 900 150" role="img" aria-label="每个决策点的权益">
<path d="M10 {y(values[0])} H890" stroke="#798699" stroke-dasharray="5 5"/>
<polyline points="{points}" fill="none" stroke="#36cba2" stroke-width="3"/></svg>
第 0 轮 {values[0]:,.2f} · 最低 {lo:,.2f} · 最高 {hi:,.2f} · 最后 {values[-1]:,.2f}
<p>横轴按轮次排列。最大回撤另按每分钟模拟价格路径计算。交易次数按完整平仓计，未平仓部分按当前价格计入权益。滑点已计入成交价。金额单位为 USDT。</p></article>
<details><summary>实验条件和数据版本</summary><p>{escape(config["disclosure"])}</p>
<p>使用成交价近似标记价格，固定维持保证金率 {config["maintenance"]:.3%}，每 8 小时资金费率 {config["funding_rate"]:.4%}。限价成交为模拟假设。工作区已有 {len(data["overlaps"])} 个重叠记录。仅供研究。</p>
<p>快照 {escape(market["version"])}<br>账本 {escape(turns[-1]["checksum"])}</p></details>
<h2>逐轮复盘</h2><p>展开查看当时的决策依据、风险判断、委托和回执。</p>
{timeline}<details><summary>完整归档 JSON</summary><pre>{escape(dumps(document, ensure_ascii=False, indent=2))}</pre></details>
</body></html>"""
