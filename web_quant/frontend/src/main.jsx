import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Check,
  CircleStop,
  FileJson,
  FlaskConical,
  History,
  LoaderCircle,
  RefreshCw,
  ShieldCheck,
  X,
} from "lucide-react";
import { api, active, kindNames, statusNames, timeText } from "./api";
import { Badge, Empty, Field, OptimizationResults, ResearchForm, Results } from "./components";
import { EquityView, Library, LiveView, Modal } from "./management";
import { Research } from "./research";
import { MarketCenter, useMarkets } from "./Market";
import {
  Shell,
  Overview,
  StrategyCenter,
  Versions,
  views,
  researchViews,
  planFor,
} from "./Workbench";
import "./styles.css";
import "./studio.css";
import "@fontsource/inter/400.css";
import "@fontsource/inter/500.css";
import "@fontsource/inter/600.css";
import "@fontsource/inter/700.css";

function route() {
  const key = location.hash.slice(1);
  return Object.hasOwn(views, key) ? key : "home";
}
const BASE = {
  strategy: "MACDStrategy",
  symbol: "ETHUSDT",
  interval: "15min",
  strategy_params: {},
  data_num: 5000,
  initial_capital: 10000,
  leverage: 5,
  position_size: 0.1,
  stop_loss_pct: 0,
  take_profit_pct: 0,
  commission_rate: 0.0004,
  slippage: 0.0001,
};
function App() {
  const [meta, setMeta] = useState(null);
  const [connected, setConnected] = useState(false);
  const [view, navigate] = useState(route);
  const [intent, setIntent] = useState(null);
  const [versionsLocal, setVersionsLocal] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem("ql.versions")) || [];
    } catch {
      return [];
    }
  });
  useEffect(() => {
    const change = () => {
      navigate(route());
      setIntent(null);
      window.scrollTo(0, 0);
    };
    window.addEventListener("popstate", change);
    return () => window.removeEventListener("popstate", change);
  }, []);
  function setView(next, action = null) {
    if (location.hash !== "#" + next) window.history.pushState(null, "", "#" + next);
    setIntent(action);
    navigate(next);
    window.scrollTo(0, 0);
  }
  const [pinned, pin] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem("ql.pinned")) || null;
    } catch {
      return null;
    }
  });
  useEffect(() => {
    localStorage.setItem("ql.pinned", JSON.stringify(pinned));
  }, [pinned]);
  const [form, setForm] = useState(BASE);
  const [liveForm, setLiveForm] = useState(BASE);
  const [jobs, setJobs] = useState([]);
  const [selected, setSelected] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem("quant.web.jobs") || "{}");
    } catch {
      return {};
    }
  });
  const [results, setResults] = useState({});
  const [library, setLibrary] = useState({ items: [], errors: [] });
  const [ranges, setRanges] = useState([]);
  const [opt, setOpt] = useState({
    opt_method: "贝叶斯优化",
    iterations: 60,
    optimization_metric: "total_return",
    cutoff: "",
  });
  const [holdout, setHoldout] = useState(null);
  const [audits, setAudits] = useState([]);
  const [versions, setVersions] = useState(null);
  const [equityHistory, setEquityHistory] = useState([]);
  const [toast, setToast] = useState(null);
  const [modal, setModal] = useState(null);
  const [clock, setClock] = useState(new Date());
  const notified = useRef(new Set());
  const notify = (error) => setToast({ text: error?.message || String(error), error: true });
  const success = (text) => setToast({ text, error: false });
  const markets = useMarkets(notify);
  function prepareBacktest(market, tf) {
    if (!market) {
      pin(null);
      setSelected((prev) => ({ ...prev, backtest: "" }));
      return;
    }
    const strategy = meta.strategies.find((x) => x.name === form.strategy);
    const period = strategy.required_interval || tf.replace(/^(\d+)m$/, "$1min");
    const rows = market.intervals[period.replace("min", "m")]?.rows || 0;
    if (rows < 450 || !meta.intervals.includes(period)) {
      notify("此策略的 " + period + " 周期需要至少 450 根快照数据，请换用其他周期或策略");
      return;
    }
    pin(market);
    setForm({
      ...form,
      symbol: market.symbol,
      interval: period,
      data_num: Math.min(form.data_num, rows - 350),
    });
    setSelected((prev) => ({ ...prev, backtest: "" }));
    setView("backtest");
  }
  function openConfig(config) {
    setView("editor", { config });
  }
  function start(i, snapshot) {
    const current = markets.market;
    const period = markets.interval;
    const enough = (current.intervals[period]?.rows || 0) >= (i === "experiments" ? 800 : 2800);
    openConfig(planFor(i, snapshot || { ...current, base: enough ? period : current.base }));
  }
  function openStudy(study) {
    setView("research", { study });
  }
  function saveVersion(config) {
    try {
      if (
        !config?.study_id ||
        !config.market?.dataset ||
        !config.strategy?.entry ||
        !config.strategy?.exit
      )
        throw Error("请先补全策略和行情配置");
      const updated = [{ at: Date.now(), config }, ...versionsLocal];
      localStorage.setItem("ql.versions", JSON.stringify(updated));
      setVersionsLocal(updated);
      success("策略版本已保存到此浏览器");
    } catch (e) {
      notify(e);
    }
  }
  const refreshLibrary = () => api("/parameters").then(setLibrary).catch(notify);
  useEffect(() => {
    let disposed = false;
    let metadataLoaded = false;
    let metadataLoading = false;
    const loadMetadata = () => {
      if (disposed || metadataLoaded || metadataLoading) return;
      metadataLoading = true;
      api("/meta")
        .then((value) => {
          if (disposed) return;
          let previous = null;
          try {
            previous = JSON.parse(localStorage.getItem("quant.web.form"));
          } catch {}
          const defaults =
            previous && value.strategies.some((row) => row.name === previous.strategy)
              ? { ...value.defaults, ...previous }
              : value.defaults;
          const strategy = value.strategies.find((row) => row.name === defaults.strategy);
          const initial = {
            ...defaults,
            interval: strategy.required_interval || defaults.interval,
            strategy_params: {
              ...strategy.defaults,
              ...defaults.strategy_params,
            },
          };
          setForm(initial);
          setLiveForm(initial);
          setRanges(strategy.ranges.map((row) => ({ ...row })));
          setMeta(value);
          setConnected(true);
          setToast(null);
          metadataLoaded = true;
          refreshLibrary();
        })
        .catch((error) => {
          if (!disposed) notify(error);
        })
        .finally(() => {
          metadataLoading = false;
        });
    };
    const refresh = () => {
      loadMetadata();
      return api("/jobs")
        .then((rows) => {
          if (disposed) return;
          setConnected(true);
          setJobs((previous) =>
            rows.map((row) => {
              const old = previous.find((item) => item.id === row.id);
              return old?.version > row.version ? old : { ...old, ...row };
            }),
          );
        })
        .catch(() => {
          if (!disposed) setConnected(false);
        });
    };
    refresh();
    const timer = setInterval(() => {
      setClock(new Date());
      refresh();
    }, 2000);
    return () => {
      disposed = true;
      clearInterval(timer);
    };
  }, []);
  useEffect(() => {
    if (meta) localStorage.setItem("quant.web.form", JSON.stringify(form));
  }, [form, meta]);
  useEffect(() => {
    localStorage.setItem("quant.web.jobs", JSON.stringify(selected));
  }, [selected]);
  useEffect(() => {
    if (["parameters", "holdout"].includes(view)) refreshLibrary();
    if (view === "audits") api("/audits").then(setAudits).catch(notify);
    if (view === "versions") api("/versions").then(setVersions).catch(notify);
    if (view === "equity")
      api("/equity-history")
        .then((value) => setEquityHistory(value.points))
        .catch(notify);
  }, [view]);
  useEffect(() => {
    if (!toast) return;
    const timer = setTimeout(() => setToast(null), 8000);
    return () => clearTimeout(timer);
  }, [toast]);
  const currentId = selected[view];
  const liveJob =
    jobs.find((row) => row.id === selected.live) ||
    jobs.find((row) => row.kind === "live" && active(row));
  const currentJob = view === "live" ? liveJob : jobs.find((row) => row.id === currentId);
  useEffect(() => {
    if (view === "holdout" && !holdout && currentJob?.config?.context) {
      setHoldout({
        context: currentJob.config.context,
        candidate: currentJob.config.candidate,
        name: "已运行的候选参数",
      });
    }
  }, [view, currentJob?.id, holdout]);
  useEffect(() => {
    const identifier = view === "live" ? liveJob?.id : currentId;
    if (!identifier) return;
    let closed = false,
      socket,
      timer;
    function connect() {
      socket = new WebSocket(
        (location.protocol === "https:" ? "wss://" : "ws://") +
          location.host +
          "/api/ws/jobs/" +
          identifier,
      );
      socket.onmessage = (event) => {
        const update = JSON.parse(event.data);
        setJobs((previous) => {
          const old = previous.find((row) => row.id === update.id);
          if (old?.version > update.version) return previous;
          return [update, ...previous.filter((row) => row.id !== update.id)];
        });
      };
      socket.onclose = () => {
        if (!closed) timer = setTimeout(connect, 2000);
      };
    }
    connect();
    return () => {
      closed = true;
      clearTimeout(timer);
      socket?.close();
    };
  }, [currentId, liveJob?.id, view]);
  useEffect(() => {
    const relevant = new Set(Object.values(selected));
    jobs.forEach((job) => {
      if (
        relevant.has(job.id) &&
        job.has_result &&
        !results[job.id] &&
        !notified.current.has(job.id)
      ) {
        notified.current.add(job.id);
        api("/jobs/" + job.id + "/result")
          .then((result) => setResults((previous) => ({ ...previous, [job.id]: result })))
          .catch((error) => {
            notified.current.delete(job.id);
            notify(error);
          });
      }
    });
  }, [jobs, selected]);
  async function submit(kind, config, targetView = kind) {
    try {
      const job = await api("/jobs", {
        method: "POST",
        body: { kind, config },
      });
      setJobs((previous) => [job, ...previous]);
      setSelected((previous) => ({ ...previous, [targetView]: job.id }));
      if (["backtest", "optimization", "holdout"].includes(targetView)) setView(targetView);
      return job;
    } catch (error) {
      notify(error);
    }
  }
  async function cancel(job) {
    if (!job || job.status === "cancelling" || !active(job)) return;
    try {
      const update = await api("/jobs/" + job.id + "/cancel", { method: "POST" });
      setJobs((previous) =>
        previous.map((row) =>
          row.id === update.id && row.version <= update.version ? { ...row, ...update } : row,
        ),
      );
    } catch (error) {
      notify(error);
    }
  }
  function configurationToForm(configuration, strategy, params) {
    return {
      ...BASE,
      ...Object.fromEntries(Object.entries(configuration).filter(([key]) => key in BASE)),
      data_num: configuration.data_limit || configuration.data_num || 5000,
      strategy,
      strategy_params: { ...params },
    };
  }
  function loadBacktest(record) {
    pin(null);
    setSelected((prev) => ({ ...prev, backtest: "" }));
    const next = configurationToForm(record.config, record.strategy, record.params);
    const strategy = meta.strategies.find((row) => row.name === next.strategy);
    setForm({
      ...next,
      strategy_params: { ...strategy.defaults, ...next.strategy_params },
    });
    setRanges(strategy.ranges.map((row) => ({ ...row })));
    setView("backtest");
    success("已载入 " + (record.name || "候选参数"));
  }
  function candidateForBacktest(context, candidate) {
    loadBacktest({
      config: {
        ...context.backtest_config,
        ...candidate.risk_params,
        data_limit: context.selection_bars,
        symbol: context.symbol,
        interval: context.interval,
      },
      strategy: context.strategy,
      params: candidate.strategy_params || candidate.params,
      name: "候选参数",
    });
  }
  function chooseHoldout(context, candidate, name = "候选参数") {
    setHoldout({ context, candidate, name });
    setView("holdout");
  }
  async function save(name, candidates) {
    try {
      await api("/parameters/save", {
        method: "POST",
        body: { name, candidates: candidates || [0], job_id: modal.jobId },
      });
      setModal(null);
      refreshLibrary();
      success("参数已保存到策略中心的内置策略参数");
    } catch (error) {
      notify(error);
    }
  }
  async function liveCommand(action) {
    if (!liveJob) return;
    try {
      await api("/live/" + liveJob.id + "/" + action, { method: "POST" });
    } catch (error) {
      notify(error);
    }
  }
  const running = jobs.filter(active).length;
  const result = results[currentJob?.id];

  const recentJobs = jobs.filter((row) => row.kind === (view === "equity" ? "live" : view));
  function resultActions() {
    return {
      onSave: () => setModal({ type: "save", jobId: currentJob.id }),
      onReport: () =>
        submit("report", { source_job: currentJob.id }, "report").then(
          (job) => job && success("报告正在后台生成，可在研究记录中下载"),
        ),
      onEnhanced: () => setModal({ type: "enhanced", jobId: currentJob.id }),
      onSync: () => {
        setLiveForm(
          configurationToForm(result.configuration, result.strategy, result.strategy_params),
        );
        setView("live");
      },
    };
  }
  if (!meta)
    return (
      <div className="boot">
        <LoaderCircle className="spin" />
        <h2>正在连接量化引擎</h2>
        <p>请保持本地计算服务运行，页面会自动重连。</p>
        {toast && (
          <>
            <p className="negative">{toast.text}</p>
            <button onClick={() => location.reload()}>重新连接</button>
          </>
        )}
      </div>
    );
  return (
    <>
      <Shell
        view={view}
        go={setView}
        connected={connected}
        running={running}
        clock={clock}
        start={start}
        controls={
          <>
            {recentJobs.length > 0 && (
              <select
                aria-label="选择运行记录"
                className="job-picker"
                value={currentJob?.id || ""}
                onChange={(e) => setSelected({ ...selected, [view]: e.target.value })}
              >
                <option value="">选择运行记录</option>
                {recentJobs.map((job) => (
                  <option key={job.id} value={job.id}>
                    {timeText(job.created_at)} · {statusNames[job.status]}
                  </option>
                ))}
              </select>
            )}
          </>
        }
      >
        {view === "home" && (
          <Overview state={markets} go={setView} start={start} openStudy={openStudy} />
        )}
        {view === "markets" && (
          <MarketCenter state={markets} start={start} backtest={prepareBacktest} />
        )}
        {view === "strategies" && (
          <StrategyCenter
            start={start}
            meta={meta}
            apply={(s) => {
              setForm({
                ...form,
                strategy: s.name,
                interval: s.required_interval || form.interval,
                strategy_params: { ...s.defaults },
              });
              setRanges(s.ranges.map((r) => ({ ...r })));
              setSelected((prev) => ({ ...prev, backtest: "" }));
              setView("backtest");
            }}
          />
        )}
        {view === "saved" && <Versions versions={versionsLocal} open={openConfig} go={setView} />}
        {researchViews.includes(view) && (
          <Research
            mode={view}
            go={setView}
            intent={intent}
            marketsState={markets}
            saveVersion={saveVersion}
            jobs={jobs}
            cancel={cancel}
            notify={notify}
            onSubmit={(job) => {
              setJobs((rows) => [job, ...rows.filter((row) => row.id !== job.id)]);
              success("任务已提交，可在研究记录查看进度");
            }}
          />
        )}
        {view === "equity" && <EquityView job={currentJob} legacy={equityHistory} />}
        {view === "backtest" && (
          <div className="workspace lab-grid">
            <ResearchForm
              kind="backtest"
              pinned={pinned}
              markets={markets.catalog || []}
              selectMarket={prepareBacktest}
              meta={meta}
              form={form}
              setForm={setForm}
              job={currentJob}
              ranges={ranges}
              setRanges={setRanges}
              onRun={() => {
                if (
                  pinned &&
                  (form.symbol !== pinned.symbol ||
                    (pinned.intervals[form.interval.replace("min", "m")]?.rows || 0) <
                      form.data_num + 350)
                ) {
                  notify("交易对、周期或数据量与快照不符，请检查来源和预热根数");
                  return;
                }
                return submit("backtest", {
                  ...form,
                  snapshot: pinned ? { dataset: pinned.dataset, version: pinned.version } : null,
                });
              }}
              onCancel={() => cancel(currentJob)}
            />
            <Results
              form={form}
              meta={meta}
              go={setView}
              marketState={markets}
              selectMarket={prepareBacktest}
              pinned={pinned}
              key={currentJob?.id || view}
              job={currentJob}
              result={result}
              notify={notify}
              {...resultActions()}
            />
          </div>
        )}
        {view === "optimization" && (
          <div className="workspace lab-grid">
            <ResearchForm
              kind="optimization"
              meta={meta}
              form={form}
              setForm={setForm}
              job={currentJob}
              opt={opt}
              setOpt={setOpt}
              ranges={ranges}
              setRanges={setRanges}
              onRun={() =>
                submit("optimization", {
                  ...form,
                  opt_method: opt.opt_method,
                  iterations: opt.iterations,
                  optimization_metric: opt.optimization_metric,
                  selection_cutoff: opt.cutoff
                    ? new Date(opt.cutoff).toISOString()
                    : new Date().toISOString(),
                  param_ranges: ranges,
                })
              }
              onCancel={() => cancel(currentJob)}
            />
            <OptimizationResults
              job={currentJob}
              result={result}
              onApply={(row) => candidateForBacktest(result.selection_context, row)}
              onHoldout={(row) => chooseHoldout(result.selection_context, row)}
              onSave={(candidates) => setModal({ type: "save", candidates, jobId: currentJob.id })}
            />
          </div>
        )}
        {view === "holdout" && (
          <div className="workspace lab-grid">
            <section className="panel config-panel">
              <div className="panel-heading">
                <h2>样本外验证</h2>
                <FlaskConical size={16} />
              </div>
              <div className="config-scroll">
                <Field label="已保存的候选参数">
                  <select
                    value={holdout?.libraryId || ""}
                    onChange={(e) => {
                      const row = library.items.find((item) => item.id === e.target.value);
                      if (row)
                        setHoldout({
                          context: row.context,
                          candidate: row.original_candidate,
                          name: row.name,
                          libraryId: row.id,
                        });
                    }}
                  >
                    <option value="">选择一组参数</option>
                    {library.items
                      .filter((row) => row.context)
                      .map((row) => (
                        <option key={row.id} value={row.id}>
                          {row.name} · 第 {row.candidate} 组
                        </option>
                      ))}
                  </select>
                </Field>
                {holdout ? (
                  <>
                    <div className="frozen-config">
                      <span>本次测试配置</span>
                      <strong>{holdout.name}</strong>
                      <b>
                        {holdout.context.symbol} · {holdout.context.interval}
                      </b>
                      <dl>
                        <dt>测试起点</dt>
                        <dd>{timeText(holdout.context.selection_end)}</dd>
                        <dt>测试终点</dt>
                        <dd>运行时最近已收盘K线</dd>
                        <dt>交易策略</dt>
                        <dd>{holdout.context.strategy}</dd>
                      </dl>
                    </div>
                    <details>
                      <summary>冻结参数</summary>
                      <pre className="json-small">{JSON.stringify(holdout.candidate, null, 2)}</pre>
                    </details>
                  </>
                ) : (
                  <Empty icon={FileJson}>从内置策略参数或参数优化中选择候选组合</Empty>
                )}
                <div className="data-note">
                  <ShieldCheck size={17} />
                  <p>优先复用本地已收盘行情，仅补齐缺口。下载数据保存在原项目数据库。</p>
                </div>
              </div>
              <div className="config-actions">
                {active(currentJob) ? (
                  <button
                    className="stop wide"
                    disabled={currentJob.status === "cancelling"}
                    onClick={() => cancel(currentJob)}
                  >
                    <CircleStop size={16} />
                    {currentJob.status === "cancelling" ? "正在取消…" : "取消测试"}
                  </button>
                ) : (
                  <button
                    className="primary wide"
                    disabled={!holdout}
                    onClick={() =>
                      submit("holdout", {
                        context: holdout.context,
                        candidate: holdout.candidate,
                      })
                    }
                  >
                    <FlaskConical size={15} />
                    运行独立测试
                  </button>
                )}
              </div>
            </section>
            <Results job={currentJob} result={result} notify={notify} {...resultActions()} />
          </div>
        )}
        {view === "parameters" && (
          <Library
            library={library}
            onRefresh={refreshLibrary}
            onApply={loadBacktest}
            onHoldout={(row) => chooseHoldout(row.context, row.original_candidate, row.name)}
            notify={notify}
          />
        )}
        {view === "live" && (
          <LiveView
            meta={meta}
            form={liveForm}
            setForm={setLiveForm}
            job={liveJob}
            onConnect={async (config) => {
              try {
                const job = await api("/live/connect", {
                  method: "POST",
                  body: config,
                });
                setJobs((previous) => [job, ...previous]);
                setSelected((previous) => ({ ...previous, live: job.id }));
              } catch (error) {
                notify(error);
              }
            }}
            onCommand={liveCommand}
          />
        )}
        {view === "jobs" && (
          <div className="panel">
            <div className="panel-heading">
              <h2>运行记录</h2>
              <span className="muted">刷新页面后可继续查看</span>
            </div>
            {!jobs.length ? (
              <Empty icon={History}>运行任务后会保留进度和结果</Empty>
            ) : (
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>任务</th>
                      <th>创建时间</th>
                      <th>行情</th>
                      <th>状态</th>
                      <th>进度</th>
                      <th>操作</th>
                    </tr>
                  </thead>
                  <tbody>
                    {jobs.map((job) => (
                      <tr key={job.id}>
                        <td>
                          <strong>{kindNames[job.kind]}</strong>
                          <span className="muted mono block">{job.id.slice(0, 8)}</span>
                        </td>
                        <td>{timeText(job.created_at)}</td>
                        <td>
                          {job.config.study_id ||
                            job.config.symbol ||
                            job.config.context?.symbol ||
                            "—"}{" "}
                          <span className="muted">
                            {job.config.interval || job.config.context?.interval}
                          </span>
                        </td>
                        <td>
                          <Badge status={job.status} />
                        </td>
                        <td className="job-message" title={job.message}>
                          {job.message}
                        </td>
                        <td>
                          <div className="toolbar">
                            {[
                              "backtest",
                              "optimization",
                              "holdout",
                              "live",
                              "search",
                              "experiment",
                            ].includes(job.kind) && (
                              <button
                                onClick={() => {
                                  setSelected((previous) => ({
                                    ...previous,
                                    [job.kind]: job.id,
                                  }));
                                  if (job.kind === "search") openStudy(job.config.study_id);
                                  else if (job.kind === "experiment")
                                    setView("experiments", { filter: job.config.study_id });
                                  else setView(job.kind);
                                }}
                              >
                                查看
                              </button>
                            )}
                            {active(job) && (
                              <button
                                className="danger-text"
                                disabled={job.status === "cancelling"}
                                onClick={() => cancel(job)}
                              >
                                {job.status === "cancelling" ? "取消中…" : "取消"}
                              </button>
                            )}
                            {job.kind === "report" && job.has_result && (
                              <a className="button-link" href={"/api/jobs/" + job.id + "/report"}>
                                下载报告
                              </a>
                            )}
                            {["report", "enhanced"].includes(job.kind) && (
                              <button
                                onClick={() =>
                                  api("/jobs/" + job.id)
                                    .then((value) =>
                                      setModal({
                                        type: "detail",
                                        jobId: job.id,
                                        value,
                                      }),
                                    )
                                    .catch(notify)
                                }
                              >
                                查看过程
                              </button>
                            )}
                            {job.kind === "enhanced" && job.has_result && (
                              <button
                                onClick={() =>
                                  api("/jobs/" + job.id + "/result")
                                    .then((value) =>
                                      setModal({
                                        type: "detail",
                                        jobId: job.id,
                                        value,
                                      }),
                                    )
                                    .catch(notify)
                                }
                              >
                                查看结果
                              </button>
                            )}
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
        {view === "audits" && (
          <div className="panel">
            <div className="panel-heading">
              <h2>压缩审核日志</h2>
              <button onClick={() => api("/audits").then(setAudits).catch(notify)}>
                <RefreshCw size={15} />
                刷新
              </button>
            </div>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>运行标识</th>
                    <th>类型</th>
                    <th>开始时间</th>
                    <th>状态</th>
                    <th>下载</th>
                  </tr>
                </thead>
                <tbody>
                  {audits.map((row) => (
                    <tr key={row.run_id}>
                      <td className="mono">
                        {row.run_id}
                        <small className="muted block">
                          {row.parent_run_id ? "上级 " + row.parent_run_id : ""}
                        </small>
                      </td>
                      <td>{kindNames[row.kind.replace("web_", "")] || row.kind}</td>
                      <td>{timeText(row.started_at)}</td>
                      <td>
                        <Badge status={row.status} />
                      </td>
                      <td>
                        <div className="toolbar">
                          <a
                            className="button-link"
                            href={"/api/audits/" + encodeURIComponent(row.log_file)}
                          >
                            LOG.GZ
                          </a>
                          <a
                            className="button-link"
                            href={"/api/audits/" + encodeURIComponent(row.status_file)}
                          >
                            状态 JSON
                          </a>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {!audits.length && <Empty>回测运行后自动生成压缩日志</Empty>}
          </div>
        )}
        {view === "versions" && (
          <div className="version-list">
            {versions?.history.map((version) => (
              <section className="panel version-card" key={version.version}>
                <div className="panel-heading">
                  <h2>v{version.version}</h2>
                  <span>{version.release_date}</span>
                </div>
                {version.updates.map((update, index) => (
                  <div key={index}>
                    <h3>{update.description}</h3>
                    <ul>
                      {update.details.map((detail) => (
                        <li key={detail}>{detail}</li>
                      ))}
                    </ul>
                  </div>
                ))}
              </section>
            ))}
          </div>
        )}
      </Shell>
      <datalist id="symbols">
        {meta.symbols.map((symbol) => (
          <option key={symbol} value={symbol} />
        ))}
      </datalist>
      {toast && (
        <div role="status" className={"toast " + (toast.error ? "error" : "")}>
          {toast.error ? <X size={17} /> : <Check size={17} />}
          <span>{toast.text}</span>
          <button onClick={() => setToast(null)}>
            <X size={14} />
          </button>
        </div>
      )}
      {modal && (
        <Modal
          modal={modal}
          onClose={() => setModal(null)}
          onSave={save}
          onEnhanced={(config) =>
            submit("enhanced", { source_job: modal.jobId, ...config }, "enhanced").then((job) => {
              if (job) {
                setModal(null);
                setView("jobs");
                success("强化回测已启动");
              }
            })
          }
        />
      )}
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);
