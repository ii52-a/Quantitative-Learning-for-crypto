import React, { useEffect, useState } from "react";
import { ArrowUpRight, FileText, ChevronRight } from "lucide-react";
import { active, api, numberText as num, statusNames, timeText } from "./api";
import { Settings } from "./DeskSettings";
import { Heatmap } from "./ResearchDetail";
import { Equity, Trajectory } from "./DeskCharts";
import { Validation, methodName, describeParams } from "./Results";

function QuickResult({ report, go }) {
  const [index, focus] = useState(0),
    [saving, save] = useState(false),
    [error, fail] = useState("");
  const { market, plan, ranking, completed, eligible, unique } = report;
  const [expanded, expand] = useState(false);
  const row = ranking[index] || ranking[0] || report.unranked;
  async function archive(selected) {
    save(true);
    try {
      const header = await api("/records/reports", {
        method: "POST",
        body: { kind: "search", identifier: plan.study_id, trial_id: selected ? row.trial_id : undefined },
      });
      go("reports", { report: header });
    } catch (e) {
      fail(e.message);
      save(false);
    }
  }
  return (
    <>
      <div className="quick-line">
        <h2>{unique === 1 ? "回测结果" : "调参结果"}</h2>
        <span>
          {market.symbol} · {market.interval} ·{" "}
          {market.synthetic ? "合成行情" : market.source}
        </span>
      </div>
      <p className="result-caption">
        {plan.hypothesis} ·{" "}
        {unique > 1 &&
          methodName[plan.method] +
            " · 已算 " +
            completed +
            " 组，入榜 " +
            eligible +
            " 组 · "}
        {report.final
          ? "已封存，仅展示验证结果"
          : plan.split.test
            ? "未使用最终测试段"
            : "未预留测试段"}
      </p>
      {row && <Validation key={row.trial_id} row={row} />}
      {!eligible && (
        <p className="warning">
          没有组合入榜。每个验证段至少需 {plan.min_trades}{" "}
          笔交易，强平或风控终止的组合不参与排名。
          {row && "上方展示第一组实际结果。"}
        </p>
      )}
      {ranking.length > 1 && (
        <>
          <div className="quick-line">
            <h3>验证排名</h3>
            <small>得分越高越好 · 点击切换组合</small>
          </div>
          <div className="quick-table table-scroll">
            <table>
              <thead>
                <tr>
                  <th>排名</th>
                  <th>参数</th>
                  <th>各段净收益率</th>
                  <th>得分</th>
                </tr>
              </thead>
              <tbody>
                {ranking.slice(0, expanded ? 10 : 5).map((item, i) => (
                  <tr
                    key={item.trial_id}
                    data-selected={i === index}
                    onClick={() => focus(i)}
                  >
                    <td>{i + 1}</td>
                    <td>
                      <button className="bare" aria-pressed={i === index}>
                        {describeParams(item.params)}
                      </button>
                    </td>
                    <td>
                      {item.folds
                        .map((f) => num(f.validation.return_pct) + "%")
                        .join(" / ")}
                    </td>
                    <td>{num(item.score, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="quick-line">
            <small>
              得分 = 净收益率 − {plan.drawdown_weight} × 最大回撤
              {plan.split.folds > 1 ? "，多段取平均" : ""}
            </small>
            {ranking.length > 5 && (
              <button
                className="bare"
                onClick={() => {
                  if (expanded && index >= 5) focus(0);
                  expand(!expanded);
                }}
              >
                {expanded ? "收起排名" : "查看前 " + ranking.length + " 名"}
              </button>
            )}
          </div>
        </>
      )}
      {row && (
        <Equity
          key={"equity-" + row.trial_id}
          row={row}
          study={plan.study_id}
        />
      )}
      <Trajectory study={plan.study_id} completed={completed} />
      {unique > 1 && Object.keys(plan.space).length > 0 && (
        <Heatmap report={report} />
      )}
      <div className="quick-actions">
        <button onClick={() => go("research", { study: plan.study_id })}>
          查看详情与回放
          <ChevronRight size={14} />
        </button>
        {row && unique > 1 && (
          <button onClick={() => archive(true)} disabled={saving}>
            保存当前候选报告
          </button>
        )}
        <button onClick={() => archive(false)} title="保存整项研究，默认展示验证第一名" disabled={saving || !completed}>
          <FileText size={14} />
          {unique > 1 ? "保存整项研究报告" : "保存并查看报告"}
        </button>
      </div>
      {error && <span role="alert">{error}</span>}
    </>
  );
}

export function QuickDesk({ state, jobs, cancel, go, submitted, openConfig }) {
  const [selected, pick] = useState(
    () => sessionStorage.getItem("quick.study") || "",
  );
  const [recent, list] = useState([]),
    [pending, wait] = useState(false),
    [failure, fail] = useState(""),
    [result, show] = useState(null);
  const study = selected || recent[0]?.study_id;
  const job = jobs.find(
    (j) => j.kind === "search" && j.config.study_id === study,
  );
  const busy = active(job) || pending;
  const [error, warn] = useState("");
  const progress = job?.progress;
  useEffect(() => {
    const ctrl = new AbortController();
    api("/records?scope=search&limit=5", { signal: ctrl.signal })
      .then((p) => {
        if (!ctrl.signal.aborted) list(p.items);
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) warn(e.message);
      });
    return () => ctrl.abort();
  }, [job?.status]);
  useEffect(() => {
    if (!study || busy) return;
    const ctrl = new AbortController();
    const get = (suffix) =>
      api("/research/searches/" + encodeURIComponent(study) + suffix, {
        signal: ctrl.signal,
      });
    async function load() {
      try {
        const report = await get("");
        if (!report.ranking.length && report.completed)
          report.unranked = (await get("/trials?limit=1"))[0];
        if (!ctrl.signal.aborted) {
          show(report);
          warn("");
        }
      } catch (e) {
        if (!ctrl.signal.aborted) warn(job?.message || e.message);
      }
    }
    load();
    return () => ctrl.abort();
  }, [study, busy, job?.status]);
  function select(id) {
    sessionStorage.setItem("quick.study", id);
    pick(id);
    warn("");
    fail("");
  }
  async function launch(plan) {
    wait(true);
    fail("");
    try {
      const next = await api("/research/searches", {
        method: "POST",
        body: plan,
        timeoutMs: 120000,
      });
      submitted(next);
      select(plan.study_id);
      if (window.innerWidth < 900)
        requestAnimationFrame(() =>
          document.querySelector(".quick-output")?.scrollIntoView(),
        );
    } catch (e) {
      fail(e.message);
    } finally {
      wait(false);
    }
  }
  const report = result?.plan.study_id === study ? result : null;
  return (
    <div className="quick-desk">
      <Settings {...{ state, busy, launch, openConfig, go }} />
      <div className="quick-main">
        <section className="quick-output">
          {failure && <p role="alert">提交失败 · {failure}</p>}
          {busy ? (
            <>
              <div className="quick-line">
                <h2>
                  {pending
                    ? "正在提交"
                    : job.config.budget > 1
                      ? "正在调参"
                      : "正在回测"}
                </h2>
                {job && (
                  <button
                    className="stop"
                    disabled={job.status === "cancelling"}
                    onClick={() => cancel(job)}
                  >
                    取消任务
                  </button>
                )}
              </div>
              <progress value={progress?.current} max={progress?.total || 1} />
              {job && !pending && (
                <Trajectory
                  study={study}
                  completed={progress?.current}
                  job={job}
                />
              )}
              <p>
                {progress
                  ? "已完成 " +
                    progress.current +
                    " / " +
                    progress.total +
                    " 组"
                  : "准备行情与策略…"}
              </p>
            </>
          ) : (
            <>
              {job && job.status !== "completed" && (
                <p role="alert">
                  {statusNames[job.status]} · {job.message}
                </p>
              )}
              {report ? (
                <QuickResult key={study} report={report} go={go} />
              ) : error ? (
                <p role="alert">{error}</p>
              ) : study ? (
                <p>正在读取结果…</p>
              ) : (
                <>
                  <h2>回测结果</h2>
                  <p>选择交易对、周期和策略，点击「开始回测」。</p>
                  <p>要比较多组参数，切换到「机器学习调参」。</p>
                </>
              )}
            </>
          )}
        </section>
        <button
          className="desk-return"
          onClick={() =>
            document.querySelector(".quick-form")?.scrollIntoView()
          }
        >
          返回修改参数 ↑
        </button>
        <section className="quick-recent">
          <div className="quick-line">
            <h2>最近运行</h2>
            <button className="bare" onClick={() => go("reports")}>
              研究报告 <ArrowUpRight size={14} />
            </button>
          </div>
          {recent.map((item) => (
            <button
              key={item.id}
              disabled={busy}
              title={item.study_id}
              aria-pressed={item.study_id === study}
              onClick={() => select(item.study_id)}
            >
              <span>
                {item.symbol} · {item.interval}
              </span>
              <span>{item.title}</span>
              <small>{item.progress.current} 组</small>
              <time>{timeText(item.time)}</time>
            </button>
          ))}
          {!recent.length && <p>运行记录会保存在本机。</p>}
        </section>
      </div>
    </div>
  );
}
