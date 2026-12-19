import { DeskMetrics, DeskLog } from "./DeskOverview";
import { CandidateReview } from "./CandidateReview";
import { SaveCandidate } from "./SavedStrategies";
import React, { useEffect, useState } from "react";
import { ArrowUpRight, FileText, ChevronRight } from "lucide-react";
import { active, api, numberText as num, statusNames, timeText } from "./api";
import { Settings } from "./DeskSettings";
import { Heatmap, Replay } from "./ResearchDetail";
import { Equity, Trajectory } from "./DeskCharts";
import { Ranking, Compare, Breakdown } from "./Scoring";
import { Validation, methodName } from "./Results";

function QuickResult({ report, go, launch, row, index, focus, part, setPart }) {
  const [replay, toggleReplay] = useState(false);
  const [saving, save] = useState(false),
    [error, fail] = useState("");
  const { market, plan, ranking, completed, eligible, unique } = report;
  async function archive(selected) {
    save(true);
    try {
      const header = await api("/records/reports", {
        method: "POST",
        body: {
          kind: "search",
          identifier: plan.study_id,
          trial_id: selected ? row.trial_id : undefined,
        },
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
        {plan.hypothesis} · {plan.costs.leverage} 倍杠杆 ·{" "}
        {unique > 1 &&
          methodName[report.sampler?.method || plan.method] +
            " · 已算 " +
            completed +
            " 组，淘汰 " +
            (completed - eligible) +
            " 组，入榜 " +
            eligible +
            " 组 · " +
            (report.exhausted
              ? "已穷尽"
              : "剩余预算 " + Math.max(0, plan.budget - completed) + " 组") +
            " · "}
        {report.final
          ? "已封存，仅展示验证结果"
          : plan.split.test
            ? "未使用最终测试段"
            : "未预留测试段"}
      </p>
      {row && (
        <Validation key={row.trial_id} row={row} part={part} onPart={setPart} />
      )}
      <Ranking {...{ report, index, focus }} />
      {row && unique > 1 && (
        <CandidateReview
          key={"review-" + row.trial_id}
          {...{ report, row, launch, go }}
        />
      )}
      <Breakdown row={row} />
      {unique > 1 && <Compare report={report} />}
      {row && (
        <Equity
          key={"equity-" + row.trial_id}
          row={row}
          study={plan.study_id}
        />
      )}
      {row && (
        <details onToggle={(e) => toggleReplay(e.currentTarget.open)}>
          <summary>查看行情、信号与成交明细</summary>
          {replay && (
            <Replay
              key={row.trial_id}
              folds={row.folds.length}
              paths={[
                "searches/" +
                  plan.study_id +
                  "/trials/" +
                  row.trial_id +
                  "/replay",
              ]}
            />
          )}
        </details>
      )}
      <Trajectory study={plan.study_id} completed={completed} />
      {unique > 1 && Object.keys(plan.space).length > 0 && (
        <Heatmap report={report} />
      )}
      {!report.final && completed < Math.min(unique, 50000) && (
        <small>
          想继续计算？打开「查看详情与回放」，设置累计预算后续跑，已完成的组合会保留。
        </small>
      )}
      <div className="quick-actions">
        {row && unique === 1 && (
          <SaveCandidate key={row.trial_id} row={row} go={go} />
        )}
        <button onClick={() => go("saved")}>我的版本</button>
        <button onClick={() => go("research", { study: plan.study_id })}>
          查看详情与回放
          <ChevronRight size={14} />
        </button>
        {row && unique > 1 && (
          <button onClick={() => archive(true)} disabled={saving}>
            保存当前候选报告
          </button>
        )}
        <button
          onClick={() => archive(false)}
          title="保存整项研究，默认展示验证第一名"
          disabled={saving || !completed}
        >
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
  const panel = React.useRef(null);
  const [tab, setTab] = useState("回测报告");
  useEffect(() => {
    panel.current.scrollTop = 0;
  }, [tab, study, busy]);
  const [index, choose] = useState(0);
  const [part, setPart] = useState(0);
  const [events, log] = useState([]);
  const [exporting, exportingNow] = useState(false);
  function focus(i) {
    choose(i);
    setPart(0);
  }
  useEffect(() => {
    if (!job) return;
    const line = [
      statusNames[job.status],
      job.message,
      progress && progress.current + "/" + progress.total,
    ]
      .filter(Boolean)
      .join(" · ");
    log((old) => [...old.slice(-199), timeText(Date.now()) + "　" + line]);
  }, [job?.id, job?.status, job?.message, progress?.current, progress?.total]);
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
        if (
          !report.ranking.length &&
          !report.closest?.length &&
          report.completed
        )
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
    setTab("回测报告");
    focus(0);
    log([]);
    pick(id);
    warn("");
    fail("");
  }
  async function launch(plan) {
    setTab("回测报告");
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
  const row = busy
    ? null
    : report?.ranking[index] ||
      report?.ranking[0] ||
      report?.closest?.[index] ||
      report?.unranked;
  async function download() {
    exportingNow(true);
    fail("");
    try {
      const header = await api("/records/reports", {
        method: "POST",
        body: { kind: "search", identifier: study, trial_id: row.trial_id },
      });
      const link = document.createElement("a");
      link.href = "/api/records/reports/" + header.id + "?download=html";
      link.download = "";
      link.click();
    } catch (e) {
      fail(e.message);
    } finally {
      exportingNow(false);
    }
  }
  return (
    <div className="quick-desk">
      <Settings
        {...{ state, busy, launch, openConfig, go, exporting }}
        stop={
          busy && !pending && job && job.status !== "cancelling"
            ? () => cancel(job)
            : null
        }
        download={row ? download : null}
      />
      <div className="quick-main">
        <DeskMetrics row={row} part={part} />
        <nav className="qt-tabs" aria-label="回测工作区">
          {["回测报告", "交易记录", "日志", "最近运行"].map((t) => (
            <button key={t} aria-pressed={tab === t} onClick={() => setTab(t)}>
              {t}
            </button>
          ))}
        </nav>
        <div className="qt-body" ref={panel}>
          {failure && tab !== "回测报告" && <p role="alert">{failure}</p>}
          {tab === "日志" && (
            <DeskLog job={job} report={report} events={events} />
          )}
          {tab === "交易记录" &&
            (row ? (
              <Replay
                key={row.trial_id}
                initialFold={part}
                folds={row.folds.length}
                paths={[
                  "searches/" + study + "/trials/" + row.trial_id + "/replay",
                ]}
              />
            ) : (
              <p>回测后可在此查看逐笔成交和买卖信号。</p>
            ))}
          <section
            className="quick-output"
            hidden={tab !== "回测报告"}
            key={study}
          >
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
                <progress
                  value={progress?.current}
                  max={progress?.total || 1}
                />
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
                  <QuickResult
                    key={study}
                    report={report}
                    go={go}
                    launch={launch}
                    {...{ row, index, focus, part, setPart }}
                  />
                ) : error ? (
                  <p role="alert">{error}</p>
                ) : study ? (
                  <p>正在读取结果…</p>
                ) : (
                  <>
                    <div className="qt-empty">
                      <h2>开始第一次回测</h2>
                      <p>确认交易对、周期和策略，点击「开始回测」。</p>
                      {!state.market.dataset && (
                        <small>
                          已预设 ETHUSDT 合成示例，离线可用，无需密钥。
                        </small>
                      )}
                    </div>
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
          <section className="quick-recent" hidden={tab !== "最近运行"}>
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
    </div>
  );
}
