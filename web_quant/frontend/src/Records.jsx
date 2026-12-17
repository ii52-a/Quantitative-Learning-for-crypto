import React, { useEffect, useRef, useState } from "react";
import {
  Archive,
  ArrowUpRight,
  ChartNoAxesCombined,
  ChevronLeft,
  ChevronRight,
  ClipboardList,
  FileText,
  FlaskConical,
  History,
  RefreshCw,
  Search,
  ShieldCheck,
  X,
} from "lucide-react";
import { active, api, kindNames, statusNames, timeText } from "./api";
import { Badge, Empty } from "./components";

const types = {
  all: "全部类型",
  search: "策略搜索",
  trial: "单次实验",
  simulation: "历史模拟",
  verification: "跨市场验证",
  job: "运行任务",
  report: "研究报告",
};
const icons = {
  search: ChartNoAxesCombined,
  trial: FlaskConical,
  simulation: History,
  verification: ShieldCheck,
  job: ClipboardList,
  report: FileText,
};
const states = {
  job: [
    "active",
    "queued",
    "starting",
    "running",
    "cancelling",
    "completed",
    "failed",
    "cancelled",
    "interrupted",
  ],
  search: ["ready", "partial", "sealed"],
  simulation: ["active", "paused", "completed", "cancelled", "liquidated", "risk_stop"],
  trial: ["running", "completed", "failed"],
  verification: ["completed"],
};
const pageSize = 12;
const endpoint = "/api/records/reports/";
function Downloads({ id }) {
  return ["html", "json"].map((ext) => (
    <a className="button-link" key={ext} href={endpoint + id + "?download=" + ext} download>
      {ext.toUpperCase()}
    </a>
  ));
}

function canArchive(row) {
  if (row.type === "simulation") return true;
  if (row.type === "search") return row.progress.current > 0;
  if (row.status !== "completed") return false;
  if (row.type === "job")
    return (
      row.has_result && ["backtest", "optimization", "holdout", "enhanced"].includes(row.job_kind)
    );
  return ["trial", "verification"].includes(row.type);
}

function RecordRow(props) {
  const { row, open, archive, cancel, inspect, saving } = props;
  const children = row.details || [];
  const activeJob = children.find((c) => c.type === "job" && active(c));
  const [expanded, expand] = useState(false);
  const Icon = icons[row.type];
  const job = row.type === "job";
  const attachment = job && row.job_kind === "report";
  const name = job ? kindNames[row.job_kind] : types[row.type];
  const caption = [
    row.type === "report"
      ? (kindNames[row.job_kind] || types[row.source_type] || name) + "报告"
      : name,
    row.study_id && row.symbol,
    row.title !== row.study_id && row.title !== row.job_kind && row.title,
    row.message !== "任务已完成" && row.message,
  ]
    .filter(Boolean)
    .join(" · ");
  const progress = activeJob?.progress || row.progress;
  return (
    <>
      <article className={"record-item record-" + row.type}>
        <div className="record-name">
          <span className="record-glyph">
            <Icon size={18} />
          </span>
          <div>
            <strong title={row.id}>
              {row.type === "report" ? (
                [row.symbol, row.interval, row.title || row.study_id].filter(Boolean).join(" · ")
              ) : (
                <>
                  {row.study_id || row.symbol || name} {row.interval}
                </>
              )}
            </strong>
            <span title={caption}>{row.type === "report" ? row.study_id || name : caption}</span>
          </div>
        </div>
        <div className="record-meta">
          <span>
            {row.channel === "unknown" ? "未标注" : row.channel.toUpperCase()}
            {row.origin && " · " + row.origin}
            {row.synthetic === true && <em>合成</em>}
          </span>
          <time dateTime={row.time}>
            {row.estimated && "约 "}
            {timeText(row.time)}
          </time>
        </div>
        <div className="record-state">
          <Badge status={activeJob?.status || row.status} />
          {progress?.total > 0 && (
            <small>
              {progress.current} / {progress.total}
            </small>
          )}
        </div>
        <div className="record-actions">
          {job && active(row) && (
            <button
              className="danger-text"
              disabled={row.status === "cancelling"}
              onClick={() => cancel(row)}
            >
              取消
            </button>
          )}
          {job && (
            <button className="bare" onClick={() => inspect(row)}>
              过程
            </button>
          )}
          {row.type === "report" && <Downloads id={row.id} />}
          {attachment && row.has_result && (
            <a className="button-link" href={"/api/jobs/" + row.id + "/report"}>
              下载报告
            </a>
          )}
          {canArchive(row) && (
            <button disabled={saving} onClick={() => archive(row)}>
              <Archive size={14} />
              归档
            </button>
          )}
          {!attachment && (!job || row.job_kind !== "enhanced" || row.has_result) && (
            <button className="record-view" onClick={() => open(row)}>
              查看
              <ArrowUpRight size={14} />
            </button>
          )}
        </div>
      </article>
      {children.length > 0 && (
        <details className="record-children" onToggle={(e) => expand(e.currentTarget.open)}>
          <summary>
            研究详情 ·{" "}
            {[...new Set(children.map((c) => c.type))]
              .map((type) => types[type] + " " + children.filter((c) => c.type === type).length)
              .join(" · ")}
          </summary>
          {expanded &&
            children.map((child) => (
              <RecordRow {...props} key={child.type + child.id} row={child} />
            ))}
        </details>
      )}
    </>
  );
}

export function Records({ initialReport, initialScope, view, go, notify, cancel, detail }) {
  const [scope, setScope] = useState(
    initialScope || { jobs: "job", reports: "report" }[view] || "all",
  );
  const [status, setStatus] = useState("");
  const [q, setQuery] = useState("");
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState(null);
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const [saving, setSaving] = useState(false);
  const [report, setReport] = useState(initialReport || null);
  const preview = useRef(null);
  useEffect(() => {
    if (report) preview.current?.scrollIntoView({ block: "nearest" });
  }, [report]);
  const reload = () => setRefresh((x) => x + 1);
  useEffect(() => {
    const controller = new AbortController();
    let timer;
    const query = new URLSearchParams({ scope, q, status, limit: pageSize, offset });
    if (["search", "trial", "simulation"].includes(scope)) query.set("main", "true");
    async function load() {
      try {
        const next = await api("/records?" + query, { signal: controller.signal });
        if (controller.signal.aborted) return;
        if (!next.items.length && offset > 0) {
          setOffset(0);
          return;
        }
        setPage(next);
        setError("");
        if (
          status === "active" ||
          next.items.some((r) =>
            [r, ...(r.details || [])].some((c) => c.type === "job" && active(c)),
          )
        )
          timer = setTimeout(load, 2500);
      } catch (e) {
        if (!controller.signal.aborted) setError(e.message);
      }
    }
    timer = setTimeout(load, q ? 200 : 0);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [scope, status, q, offset, refresh]);

  function change(setter) {
    return (event) => {
      setter(event.target.value);
      if (setter === setScope) setStatus("");
      setOffset(0);
      setPage(null);
    };
  }
  async function archive(row) {
    setSaving(true);
    try {
      const header = await api("/records/reports", {
        method: "POST",
        body: { kind: row.type, identifier: row.id },
      });
      setReport(header);
      reload();
    } catch (e) {
      notify(e);
    } finally {
      setSaving(false);
    }
  }
  async function inspect(row, result = false) {
    try {
      detail(row.id, await api("/jobs/" + row.id + (result ? "/result" : "")));
    } catch (e) {
      notify(e);
    }
  }
  async function open(row) {
    try {
      if (row.type === "report") {
        setReport(row);
        return;
      }
      if (row.type === "simulation") return go("simulation", { id: row.id });
      if (row.type === "verification") return go("robust", { study: row.study_id });
      if (row.type === "search" || row.job_kind === "search")
        return go("research", { study: row.study_id });
      if (row.type === "trial" || row.job_kind === "experiment")
        return go("experiments", {
          filter: row.study_id,
          trial: row.type === "trial" ? row.id : null,
        });
      return inspect(row, row.has_result);
    } catch (e) {
      notify(e);
    }
  }
  const filters =
    states[scope] ||
    (scope === "report"
      ? ["archived", ...states.job]
      : ["active", "completed", "failed", "partial", "ready", "sealed", "cancelled"]);
  return (
    <div className="stack">
      {report && (
        <section ref={preview} className="panel record-preview">
          <div className="panel-heading wrap">
            <div className="line">
              <FileText size={17} />
              <h2>归档报告</h2>
            </div>
            <div className="line">
              <Downloads id={report.id} />
              <button aria-label="关闭报告" className="bare" onClick={() => setReport(null)}>
                <X size={17} />
              </button>
            </div>
          </div>
          <iframe
            key={report.id}
            title="报告内容"
            sandbox=""
            src={endpoint + report.id + "?preview=true"}
          />
        </section>
      )}
      {!report && (
        <section className="panel record-list">
          <div className="panel-heading wrap">
            <div className="line">
              <History size={18} />
              <h2>{{ jobs: "后台任务", reports: "报告库", records: "研究时间线" }[view]}</h2>
              {page && <span className="record-total">{page.total} 条</span>}
            </div>
            <button onClick={reload}>
              <RefreshCw size={14} />
              刷新
            </button>
          </div>
          <div className="record-filters">
            <label>
              <Search size={16} />
              <input
                aria-label="搜索记录"
                value={q}
                placeholder="搜索研究 ID、交易对或关键词"
                onChange={change(setQuery)}
              />
            </label>
            {view === "records" && (
              <select aria-label="记录类型" value={scope} onChange={change(setScope)}>
                {Object.entries(types)
                  .filter(([k]) => !["job", "report"].includes(k))
                  .map(([key, title]) => (
                    <option key={key} value={key}>
                      {title}
                    </option>
                  ))}
              </select>
            )}
            <select aria-label="记录状态" value={status} onChange={change(setStatus)}>
              <option value="">全部状态</option>
              {filters.map((key) => (
                <option key={key} value={key}>
                  {key === "active" ? "进行中" : statusNames[key]}
                </option>
              ))}
            </select>
          </div>
          {error && (
            <div role="alert" className="note negative">
              {error}
            </div>
          )}
          {!page && !error && <div className="note">正在读取记录…</div>}
          {page?.total === 0 && (
            <Empty icon={History}>
              {q || status
                ? "没有匹配的记录，请调整筛选条件"
                : scope === "report"
                  ? "在全部记录中选择已完成的结果，点击「归档」保存报告"
                  : "暂无记录"}
            </Empty>
          )}
          {page?.items.map((row) => (
            <RecordRow
              key={row.type + row.id}
              row={row}
              open={open}
              inspect={inspect}
              archive={archive}
              saving={saving}
              cancel={async (r) => {
                await cancel(r);
                reload();
              }}
            />
          ))}
          {page?.total > 0 && (
            <footer className="record-footer line wrap">
              <span>
                {offset + 1} – {offset + page.items.length} / {page.total}
              </span>
              <button
                className="push"
                disabled={!offset}
                onClick={() => setOffset(offset - pageSize)}
              >
                <ChevronLeft size={14} />
                上一页
              </button>
              <button
                disabled={offset + pageSize >= page.total}
                onClick={() => setOffset(offset + pageSize)}
              >
                下一页
                <ChevronRight size={14} />
              </button>
            </footer>
          )}
        </section>
      )}
    </div>
  );
}
