import React from "react";
import { numberText, statusNames, timeText } from "./api";

export function DeskMetrics({ row, part }) {
  const summary = row?.folds?.[part]?.validation;
  const extra = summary?.analytics || row?.validation_scores?.[part]?.metrics;
  const metrics = [
    ["总收益率", summary?.return_pct, "%"],
    ["最大回撤", summary?.max_drawdown_pct, "%"],
    ["夏普比率", extra?.sharpe],
    ["胜率", summary?.trades ? summary.win_rate : null, "%"],
    ["盈亏比", extra?.payoff],
    ["交易次数", summary?.trades],
  ];
  return (
    <section
      className="qt-metrics"
      aria-label={"第 " + (part + 1) + " 折验证指标"}
    >
      {metrics.map(([title, value, unit]) => (
        <div key={title}>
          <span>{title}</span>
          <strong>
            {value == null
              ? "—"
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
          {timeText(job.created_at)}　提交 {job.config.study_id}
        </p>
      )}
      {job?.started_at && <p>{timeText(job.started_at)}　开始执行</p>}
      {events.map((line, i) => (
        <p key={i}>{line}</p>
      ))}
      {job?.ended_at && (
        <p>
          {timeText(job.ended_at)}　{statusNames[job.status]}
        </p>
      )}
      {report && (
        <p>
          {report.plan.study_id} · 已评估 {report.completed} 组，合格{" "}
          {report.eligible} 组
        </p>
      )}
      {!job && !report && <p>暂无任务。开始回测后在这里查看进度。</p>}
    </div>
  );
}
