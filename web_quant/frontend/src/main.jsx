import {SavedStrategies} from "./SavedStrategies";
import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { Check, RefreshCw, X } from "lucide-react";
import { api, active, kindNames, timeText } from "./api";
import { Badge, Empty } from "./components";
import { QuickDesk } from "./QuickDesk";
import { OptimizerDesk } from "./OptimizerDesk";
import { Exchange } from "./Exchange";
import { Mapping } from "./Mapping";
import { Runs } from "./Runs";
import { Simulation } from "./Simulation";
import "./simulation.css";
import { Records } from "./Records";
import { Research } from "./research";
import { MarketCenter, useMarkets } from "./Market";
import {
  Shell,
  StrategyCenter,
  Versions,
  views,
  researchViews,
  planFor,
} from "./Workbench";
import "./styles.css";
import "./studio.css";
import "./exchange.css";
import "./runs.css";
import "./mapping.css";
import "./fills.css";
import "./terminal.css";
import "./quick.css";
import "@fontsource/inter/400.css";
import "@fontsource/inter/500.css";
import "@fontsource/inter/600.css";
import "@fontsource/inter/700.css";

function route() {
  const key = location.hash.slice(1).split("?")[0];
  return Object.hasOwn(views, key) ? key : "home";
}
function App() {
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
  const [jobs, setJobs] = useState([]);
  const [audits, setAudits] = useState([]);
  const [toast, setToast] = useState(null);
  const [modal, setModal] = useState(null);
  const [clock, setClock] = useState(new Date());
  const notify = (error) => setToast({ text: error?.message || String(error), error: true });
  const success = (text) => setToast({ text, error: false });
  const markets = useMarkets(notify);
  function prepareBacktest(market, tf) {
    setView("editor", {config: planFor(0, {...market, base: tf}), single:true});
  }
  function openConfig(config, single=false) {
    setView("editor", { config, single });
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
        ((!config.strategy?.entry || !config.strategy?.exit) &&
        !(config.strategy?.direction==="short"&&config.strategy.short_entry&&config.strategy.short_exit))
      )
        throw Error("请先补全策略和行情配置");
      const updated = [{ at: Date.now(), config }, ...versionsLocal];
      localStorage.setItem("ql.versions", JSON.stringify(updated));
      setVersionsLocal(updated);
      success("配置草稿已保存到此浏览器");
    } catch (e) {
      notify(e);
    }
  }
  useEffect(() => {
    const controller = new AbortController();
    let timer;
    async function refresh() {
      try {
        const rows = await api("/jobs", {signal:controller.signal});
        if (!controller.signal.aborted) {
          setConnected(true);
          setJobs(rows);
        }
      } catch {
        if (!controller.signal.aborted) setConnected(false);
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(refresh, 2000);
      }
    }
    refresh();
    const tick = setInterval(() => setClock(new Date()), 1000);
    return () => {
      controller.abort();
      clearTimeout(timer);
      clearInterval(tick);
    };
  }, []);
  useEffect(() => {
    if (view === "audits") api("/audits").then(setAudits).catch(notify);
  }, [view]);
  useEffect(() => {
    if (!toast || toast.error) return;
    const timer = setTimeout(() => setToast(null), 3500);
    return () => clearTimeout(timer);
  }, [toast]);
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
  const running = jobs.filter(active).length;
  return (
    <>
      <Shell view={view} go={setView} connected={connected} running={running}
             clock={clock} start={start}>
        {view === "home" && (
          <QuickDesk state={markets} intent={intent} go={setView} openConfig={openConfig} jobs={jobs} cancel={cancel}
            submitted={(job)=>setJobs((rows)=>[job,...rows.filter(r=>r.id!==job.id)])}/>
        )}
        {view === "optimize" && (
          <OptimizerDesk state={markets} go={setView} jobs={jobs} cancel={cancel}
            submitted={(job)=>setJobs((rows)=>[job,...rows.filter(r=>r.id!==job.id)])}/>
        )}
        {view === "desk" && (
          <Exchange state={markets} go={setView}
            jobs={jobs} openStudy={openStudy} />
        )}
        {view === "simulation" && <Simulation intent={intent} markets={markets} go={setView} notify={notify} />}
        {view === "markets" && (
          <MarketCenter state={markets} start={start} backtest={prepareBacktest} />
        )}
        {view === "strategies" && <StrategyCenter start={start} />}
        {view === "saved" && <><SavedStrategies initial={intent?.version} versions={versionsLocal} open={openConfig} go={setView}/><Versions versions={versionsLocal} open={openConfig} go={setView} /></>}
        {researchViews.includes(view) && (
          <Research
            mode={view}
            go={setView}
            intent={intent}
            marketsState={markets}
            saveVersion={saveVersion}
            jobs={jobs}
            notify={notify}
            onSubmit={(job) => {
              setJobs((rows) => [job, ...rows.filter((row) => row.id !== job.id)]);
              success("任务已提交，可在研究记录查看进度");
            }}
          />
        )}
        {["mapping","coverage","fills"].includes(view) && (
          <Mapping key={view} view={view} go={setView} jobs={jobs} cancel={cancel}
            intent={intent} versions={versionsLocal} notify={notify} success={success}/>
        )}
        {view === "runs" && <Runs key={JSON.stringify(intent)} intent={intent} go={setView} jobs={jobs} cancel={cancel} />}
        {["records", "jobs", "reports"].includes(view) && (
          <Records initialScope={intent?.scope} initialReport={intent?.report}
            key={view}
            view={view}
            go={setView}
            notify={notify}
            cancel={cancel}
            detail={(jobId, value) => setModal({ type: "detail", jobId, value })}
          />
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
      </Shell>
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
        <div className="modal-backdrop" onClick={() => setModal(null)}>
          <section className="modal panel" role="dialog" aria-label="任务详情"
            onClick={e => e.stopPropagation()}>
            <div className="panel-heading">
              <h2>任务详情 · {modal.jobId.slice(0,8)}</h2>
              <button autoFocus onClick={() => setModal(null)}>关闭</button>
            </div>
            <pre className="report-text">{JSON.stringify(modal.value,null,2)}</pre>
          </section>
        </div>
      )}
    </>
  );
}

createRoot(document.getElementById("root")).render(<App />);
