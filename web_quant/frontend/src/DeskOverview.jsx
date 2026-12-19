import React from "react";
import { numberText, statusNames, timeText } from "./api";

export function DeskMetrics({ row, part = 0 }) {
  const summary = row?.folds?.[part]?.validation;
  const extra = summary?.analytics || row?.validation_scores?.[part]?.metrics;
  const metrics = [
    ["总收益率", summary?.return_pct, "%", summary ? summary.return_pct >= 0 : null],
    ["最大回撤", summary?.max_drawdown_pct, "%", summary ? summary.max_drawdown_pct <= 15 : null],
    ["夏普比率", extra?.sharpe, "", extra?.sharpe != null ? extra.sharpe >= 0 : null],
    ["胜率", summary?.trades ? summary.win_rate : null, "%", summary?.trades ? summary.win_rate >= 50 : null],
    ["盈亏比", extra?.payoff, "", extra?.payoff != null ? extra.payoff >= 1 : null],
    ["交易次数", summary?.trades, "", null],
  ];
  return (
    <section
      className="qt-metrics"
      aria-label={"第 " + (part + 1) + " 折验证指标"}
    >
      {metrics.map(([title, value, unit, pos]) => (
        <div key={title}>
          <span>{title}</span>
          <strong className={pos == null || value == null ? "" : pos ? "positive" : "negative"}>
            {value == null
              ? "-"
              : numberText(value, title === "交易次数" ? 0 : 2) + (unit || "")}
          </strong>
        </div>
      ))}
    </section>
  );
}

export function DeskLog({ job, report, events }) {
  return (
    <div className="qt-log" role="log">
      {job && (
        <p>
          [{timeText(job.created_at)}] 提交任务 {job.config.study_id}
        </p>
      )}
      {job?.started_at && <p>[{timeText(job.started_at)}] 开始执行</p>}
      {events.map((line, i) => (
        <p key={i}>{line}</p>
      ))}
      {job?.ended_at && (
        <p>
          [{timeText(job.ended_at)}] {statusNames[job.status]}
        </p>
      )}
      {report && (
        <p>
          {report.plan.study_id} | 已评估 {report.completed} 组 | 合格 {report.eligible} 组
        </p>
      )}
      {!job && !report && <p>就绪。</p>}
    </div>
  );
}
