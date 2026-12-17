import React from "react";
import { numberText as num } from "./api";

export const modes = {
  legacy: "旧版仅多",
  long: "仅做多",
  short: "仅做空",
  both: "双向",
  reverse: "反手",
};
const hints = {
  legacy: "沿用原单多收益口径，未计算资金费和强平。",
  long: "仅开多仓。使用逐仓保证金，按分钟检查风险。",
  short: "仅开空仓。下跌盈利，上涨亏损，买入平空。",
  both: "先按本侧退出条件平仓。同轮反向入场最多等一根，出现新信号即取消等待。",
  reverse: "反向信号触发时，下一开盘先平后开。旧仓未平完不反手。",
  $direction: "按方向分别评估。可在下方参数空间调整参与搜索的方向。",
};
const fields = [
  ["allocation", "资金使用比例", 0.9],
  ["maintenance", "维持保证金率", 0.005],
  ["liquidation_fee", "强平费率", 0.005],
  ["funding_rate", "8 小时资金费率", 0],
  ["participation", "分钟成交量上限比例", 0.1],
  ["max_loss", "本金亏损上限比例", 1],
  ["max_drawdown", "回撤上限比例", 1],
  ["max_notional", "名义上限 USDT", 1e12],
];

export function ExecutionPanel({ plan, change, experiment = false }) {
  const { strategy, costs = {}, space = {} } = plan;
  const risk = experiment ? plan.risk : costs.risk;
  const mode = experiment
    ? typeof strategy === "string" && strategy !== "macd.long" ? strategy.split(".")[1] : risk ? "long" : "legacy"
    : strategy.direction || "legacy";
  const axis = mode.startsWith("$") ? mode : "$direction";
  function select(value) {
    const nextRisk = value === "legacy" ? undefined : risk || {};
    if (experiment) {
      change({strategy: "macd." + (value === "legacy" ? "long" : value), risk: nextRisk});
      return;
    }
    const next = {...strategy};
    const axes = {...space};
    if (mode === axis && value !== axis) delete axes[axis.slice(1)];
    if (value === axis) axes[axis.slice(1)] ??= ["long", "short", "both", "reverse"];
    if (!next.entry) {
      next.entry = next.short_exit;
      next.exit = next.short_entry;
    }
    if (value === "legacy") {
      delete next.direction;
      delete next.short_entry;
      delete next.short_exit;
    } else {
      next.direction = value;
      if (value !== "long" && !next.short_entry) {
        next.short_entry = next.exit;
        next.short_exit = next.entry;
      }
    }
    change({strategy: next, costs: {...costs, risk: nextRisk}, space: axes});
  }
  return (
    <section className="execution-panel">
      <div className="exec-row">
        <label>交易方向
          <select aria-label="交易方向" value={mode} onChange={(e) => select(e.target.value)}>
            {Object.entries(modes).map(([key, label]) => (
              <option key={key} value={key}>{label}</option>
            ))}
            {!experiment && <option value={axis}>搜索多个方向</option>}
          </select>
        </label>
        <span>{mode === "legacy" ? "线性回测" : "逐仓 · 1m 撮合"}</span>
      </div>
      <div className="muted">{hints[mode] || hints.$direction}</div>
      {mode !== "legacy" && (
        <details>
          <summary>逐仓风控与资金费</summary>
          <p className="muted">需要连续的 1m 行情。比例使用小数，0.01 表示 1%。资金费按 UTC 固定结算，正值由多头支付。</p>
          <div className="exec-grid">
            {fields.map(([key,label,fallback]) => (
              <label key={key}>{label}
                <input aria-label={label} type="number" step="any" value={risk?.[key] ?? fallback}
                  onChange={(e) => {
                    const changed = {...risk, [key]: e.target.value === "" ? "" : Number(e.target.value)};
                    change(experiment ? {risk: changed} : {costs: {...costs, risk: changed}});
                  }} />
              </label>
            ))}
          </div>
        </details>
      )}
    </section>
  );
}

export function SideStats({ data }) {
  if (!data) return null;
  return <div className="side-stats">
    <span>{modes[data.direction]}</span>
    <span>多 {data.long_trades} 笔 · {num(data.long_net, 4)}</span>
    <span>空 {data.short_trades} 笔 · {num(data.short_net, 4)}</span>
    <span>资金费净支出 {num(data.funding_paid, 4)} USDT</span>
    <span>强平 {data.liquidations} 次 · 罚金 {num(data.liquidation_penalties, 4)}</span>
    {data.status !== "completed" && <b className="negative">{data.status === "liquidated" ? "已强平" : "风控终止"}</b>}
  </div>;
}
