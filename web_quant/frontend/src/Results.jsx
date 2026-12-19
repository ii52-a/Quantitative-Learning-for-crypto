import React, { useState } from "react";
import { numberText as num } from "./api";
import { modes, SideStats } from "./Direction";

export const methodName = {
  grid: "网格",
  random: "随机",
  tpe: "贝叶斯 TPE",
  auto: "自动",
  hybrid: "全局探索后细化",
  evolution: "进化搜索",
  anneal: "模拟退火",
};
export const labels = {
  volatility: "ATR 周期",
  width: "通道倍数",
  stop: "止损",
  take: "止盈",
  trail: "移动止损 %",
  breakeven: "保本 %",
  hold: "最长持仓",
  cooldown: "冷却",
  atr_period: "ATR 周期",
  up: "上轨倍数",
  down: "下轨倍数",
  short_low: "空头平仓",
  short_high: "空头入场",
  fast: "快线",
  slow: "慢线",
  signal: "信号线",
  entry: "入场周期",
  exit: "离场周期",
  lower: "低位",
  upper: "高位",
  period: "周期",
  threshold: "RSI 分界",
  direction: "方向",
  buy: "买入",
  sell: "卖出",
};
export function describeParams(values) {
  return (
    Object.entries(values || {})
      .map(([k, value]) => {
        if (typeof value === "object" && value !== null) {
          const line = value.right?.indicator ? value.right : value.left;
          value = line?.indicator
            ? [
                line.indicator.toUpperCase(),
                line.period,
                line.macd &&
                  ["fast", "slow", "signal"].map((k) => line.macd[k]).join("/"),
              ]
                .filter(Boolean)
                .join(" ")
            : "组合条件";
        }
        const unit = ["stop", "take"].includes(k)
          ? values.atr_period
            ? " × ATR"
            : "%"
          : "";
        return (
          (labels[k] || k) +
          " " +
          (k === "direction" ? modes[value] || value : value) +
          unit
        );
      })
      .join(" · ") || "固定参数"
  );
}

export function Outcome({ data }) {
  const tone =
    data.net_pnl > 0 ? "positive" : data.net_pnl < 0 ? "negative" : "";
  return (
    <div className="outcome">
      <dl>
        <div>
          <dt>净盈亏 · USDT</dt>
          <dd className={tone}>{num(data.net_pnl)}</dd>
        </div>
        <div>
          <dt>净收益率</dt>
          <dd className={tone}>{num(data.return_pct)}%</dd>
        </div>
        <div>
          <dt>最大回撤</dt>
          <dd>{num(data.max_drawdown_pct)}%</dd>
        </div>
        <div>
          <dt>交易次数</dt>
          <dd>{data.trades}</dd>
        </div>
      </dl>
      <div className="outcome-meta">
        <span>
          资金 {num(data.initial)} → {num(data.final)} USDT
        </span>
        <span>成交笔数 {data.isolated.fills}</span>
        <span>手续费 {num(data.fees, 4)} USDT</span>
        <span>胜率 {data.trades ? num(data.win_rate) + "%" : "—"}</span>
        {data.forced_exit && <span>期末平仓</span>}
      </div>
      <details
        className="side-info"
        open={data.isolated.status !== "completed" || undefined}
      >
        <summary>
          多空损益与风控
          {data.isolated.status !== "completed" && (
            <b className="negative">
              {" "}
              · {data.isolated.status === "liquidated" ? "已强平" : "风控终止"}
            </b>
          )}
        </summary>
        <SideStats data={data.isolated} />
      </details>
    </div>
  );
}

export function Validation({ row, part: selected, onPart }) {
  const [localPart, change] = useState(0);
  const part = selected ?? localPart;
  const fold = row.folds[part] || row.folds[0];
  return (
    <>
      <div className="quick-line">
        <b>{describeParams(row.params)}</b>
        {row.folds.length > 1 ? (
          <select
            aria-label="验证段"
            value={part}
            onChange={(e) => (onPart || change)(+e.target.value)}
          >
            {row.folds.map((f, i) => (
              <option key={i} value={i}>
                验证段 {i + 1} / {row.folds.length}
              </option>
            ))}
          </select>
        ) : (
          <small>验证段 · {fold.validation.bars} 根</small>
        )}
      </div>
      <Outcome data={fold.validation} />
    </>
  );
}
