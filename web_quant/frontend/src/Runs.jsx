import React, { useEffect, useState } from "react";
import { ArrowLeft, ChevronLeft, ChevronRight, GitBranch, Radio, Search, X } from "lucide-react";
import { active, api, numberText, statusNames, timeText } from "./api";
import { Badge, Empty } from "./components";

const actors = { agent: "Agent", user: "用户", unknown: "未声明" };
const channels = { cli: "CLI", web: "Web" };
const kindLabels = {
  search: "参数搜索",
  experiment: "批量实验",
  data_download: "行情下载",
  data_update: "行情更新",
  data_repair: "行情补缺",
};
const states = Object.fromEntries(
  ["running", "completed", "interrupted", "failed", "cancelled"].map((k) => [k, statusNames[k]]),
);
const labels = {
  started: "启动运行",
  pinned: "固定快照",
  proposed: "提出候选",
  checkpoint: "提交检查点",
  trial_failed: "实验失败",
  ...states,
};
const short = (id) => id?.slice(0, 9) || "—";
const clock = (ms) => new Date(ms).toLocaleTimeString("zh-CN", { hour12: false });
const fmt = (value) => (typeof value === "object" ? JSON.stringify(value) : String(value));
function displayParam(v) {
  const series = v?.right?.indicator ? v.right : v?.left;
  if (!series?.indicator) return fmt(v);
  const threshold = typeof v.right === "number" ? " " + v.right : "";
  return (
    [v.op, series.indicator.toUpperCase(), series.period, series.interval]
      .filter(Boolean)
      .join(" ") + threshold
  );
}

const compact = (params) =>
  Object.entries(params || {})
    .map(([k, v]) => {
      const series = v?.right?.indicator ? v.right : v?.left;
      return series?.indicator
        ? k + " " + series.indicator.toUpperCase() + " " + (series.period ?? "")
        : k + " " + fmt(v);
    })
    .join(" · ");
const query = () => new URLSearchParams(location.hash.split("?")[1]);
const size = 15;

// Keep the last good response during reconnect. Never apply a late response to another run.
function usePoll(path, events = false) {
  const [state, setState] = useState({});
  useEffect(() => {
    if (!path) return;
    let timer,
      cursor = 0,
      history = [];
    const ctrl = new AbortController();
    // Restore the visible range with fresh data. Persist only its first sequence number.
    if (events) {
      try {
        cursor = Number(sessionStorage.getItem("ql.cursor." + path)) || 0;
      } catch {}
    }
    async function tick() {
      let delay = events ? 650 : 1200;
      try {
        const suffix = events ? "?limit=240&" + (cursor ? "after=" + cursor : "tail=true") : "";
        const page = await api(path + suffix, { signal: ctrl.signal });
        if (ctrl.signal.aborted) return;
        if (events) {
          if (cursor && page.more) delay = 0;
          history = history.concat(page.items.filter((e) => e.seq > cursor)).slice(-240);
          cursor = page.next_after;
          page.items = history;
          try {
            if (history.length)
              sessionStorage.setItem("ql.cursor." + path, String(history[0].seq - 1));
          } catch {}
          if (page.run.status !== "running" && delay) delay = 6000;
        }
        setState({ path, data: page });
      } catch (err) {
        if (ctrl.signal.aborted) return;
        setState((old) => ({
          path,
          data: old.path === path ? old.data : null,
          error: err.message,
        }));
        delay = 2000;
      }
      timer = setTimeout(tick, delay);
    }
    tick();
    return () => {
      ctrl.abort();
      clearTimeout(timer);
    };
  }, [path, events]);
  return path && state.path === path ? state : {};
}

export function AgentMonitor({ go }) {
  const { data, error } = usePoll("/runs?status=running&limit=20");
  const liveRuns = (data?.items || []).filter(
    (r) => r.actor === "agent" || r.channel === "cli",
  );
  const run = liveRuns[0];
  const progressText =
    liveRuns.length > 1
      ? liveRuns.length + " 项"
      : run && (run.target ?? run.budget)
        ? (run.previous || 0) + run.committed + "/" + (run.target ?? run.budget)
        : run?.study_id || "";
  return (
    <button
      className={"agent-monitor" + (run && !error ? " live" : "")}
      title={error || run?.hypothesis || run?.study_id || "查看 Agent / CLI 运行状态"}
      onClick={() => go("runs", run ? { id: run.run_id } : {})}
    >
      <Radio size={15} /> Agent 可视化{" "}
      {error ? "重连中" : run ? (run.stale ? "心跳超时" : "运行中") : ""}
      {run && !error && progressText && <b>{progressText}</b>}
    </button>
  );
}

function Filter({ label, options, value, onChange }) {
  return (
    <select aria-label={label} value={value || ""} onChange={(e) => onChange(e.target.value)}>
      <option value="">{label}</option>
      {Object.entries(options).map(([k, v]) => (
        <option key={k} value={k}>
          {v}
        </option>
      ))}
    </select>
  );
}

export function Runs({ intent, go, jobs, cancel }) {
  const [params, setParams] = useState(() =>
    intent?.actor
      ? new URLSearchParams({ actor: intent.actor })
      : intent?.id
        ? new URLSearchParams({ id: intent.id })
        : intent?.study
          ? new URLSearchParams({ study: intent.study })
          : query(),
  );
  const [mobile, setMobile] = useState(params.has("id") ? "feed" : "list");
  const offset = Math.max(0, Number.parseInt(params.get("offset"), 10) || 0);
  const filters = new URLSearchParams({ limit: size, offset });
  for (const key of ["actor", "channel", "status", "study"])
    if (params.get(key)) filters.set(key, params.get(key));
  const list = usePoll("/runs?" + filters);
  const rows = list.data?.items || [];
  const selected =
    params.get("id") ||
    rows.find((r) => r.actor === "agent" && r.status === "running")?.run_id ||
    rows[0]?.run_id;
  function change(values) {
    const next = new URLSearchParams(params);
    Object.entries(values).forEach(([k, v]) => (v ? next.set(k, v) : next.delete(k)));
    setParams(next);
  }
  function filter(key, value) {
    change({ [key]: value, offset: null, id: null });
    setMobile("list");
  }
  function select(id) {
    change({ id });
    setMobile("feed");
  }
  useEffect(() => {
    if (location.hash.startsWith("#runs"))
      history.replaceState(null, "", "#runs" + (params.size ? "?" + params : ""));
  }, [params]);
  return (
    <div className={"runs-console mobile-" + mobile}>
      <div className="run-filters">
        <label>
          <Search size={15} />
          <input
            aria-label="按研究 ID 筛选"
            placeholder="研究 ID"
            value={params.get("study") || ""}
            onChange={(e) => filter("study", e.target.value.trim())}
          />
        </label>
        <Filter
          label="全部执行者"
          options={actors}
          value={params.get("actor")}
          onChange={(v) => filter("actor", v)}
        />
        {params.has("channel") && (
          <button onClick={() => filter("channel", "")}>{channels[params.get("channel")]} ×</button>
        )}
        <Filter
          label="全部状态"
          options={states}
          value={params.get("status")}
          onChange={(v) => filter("status", v)}
        />
        <button
          className="bare"
          onClick={() => {
            setParams(new URLSearchParams());
            setMobile("list");
          }}
        >
          重置
        </button>
        <span className="run-sync">
          <Radio size={15} />
          {list.error ? "同步中断，正在重试" : list.data ? "自动同步" : "连接中"}
        </span>
      </div>
      {list.error && <div role="alert">{list.error}</div>}
      <div className="run-grid">
        <section className="run-list">
          <div className="run-heading">
            运行队列 <small>{list.data?.total ?? "—"} 次</small>
            <button
              aria-label="上一页"
              className="bare"
              disabled={!offset}
              onClick={() => change({ offset: offset - size, id: null })}
            >
              <ChevronLeft size={16} />
            </button>
            <button
              aria-label="下一页"
              className="bare"
              disabled={offset + size >= (list.data?.total || 0)}
              onClick={() => change({ offset: offset + size, id: null })}
            >
              <ChevronRight size={16} />
            </button>
          </div>
          {!rows.length && <Empty>{list.data ? "没有匹配的运行" : "正在读取队列"}</Empty>}
          {rows.map((r) => (
            <button
              className="run-entry"
              key={r.run_id}
              aria-pressed={r.run_id === selected}
              onClick={() => select(r.run_id)}
            >
              <span>
                <strong>
                  {r.parent_run_id && <GitBranch size={13} />} {r.study_id}
                </strong>
                <Badge status={r.status} />
              </span>
              <span>
                {channels[r.channel]} · {actors[r.actor]} ·{" "}
                {r.method ? r.method.toUpperCase() : kindLabels[r.kind] || r.kind}
                <time>{clock(r.started_ms)}</time>
              </span>
              <span>
                {short(r.run_id)}
                <span>
                  {r.target != null || r.budget != null
                    ? (r.previous || 0) + r.committed + " / " + (r.target ?? r.budget)
                    : r.symbol || kindLabels[r.kind] || "—"}
                </span>
              </span>
            </button>
          ))}
        </section>
        {selected ? (
          <RunPanel key={selected} id={selected} {...{ go, select, setMobile, jobs, cancel }} />
        ) : (
          <section className="run-placeholder">
            <Empty>
              {params.size
                ? "可调整筛选条件，历史检查点见全部记录"
                : "通过 CLI 或研究台启动搜索或批量实验后，可在这里查看运行过程"}
              <button onClick={() => go("records")}>全部记录</button>
            </Empty>
          </section>
        )}
      </div>
    </div>
  );
}

function RunPanel({ id, go, select, setMobile, jobs, cancel }) {
  const { data, error } = usePoll("/runs/" + encodeURIComponent(id) + "/events", true);
  const [picked, pick] = useState(null);
  const [tab, setTab] = useState("events");
  const [detail, setDetail] = useState(null);
  const [historyPage, setHistoryPage] = useState(null);
  const [historyError, setHistoryError] = useState("");
  const run = data?.run;
  const items = historyPage?.items || data?.items || [];
  const trials = items.filter((e) => e.kind === "checkpoint");
  const focus = picked || trials.at(-1);
  const value = focus?.payload;
  const previous = focus && trials.findLast((e) => e.seq < focus.seq)?.payload;
  const back = (
    <button className="mobile-back bare" onClick={() => setMobile("list")}>
      <ArrowLeft size={15} />
      队列
    </button>
  );
  if (!run)
    return (
      <section className="run-placeholder">
        {back}
        <Empty>{error || "正在获取事件"}</Empty>
      </section>
    );
  const market = run.market;
  const count = (run.previous || 0) + run.committed;
  const target = run.target ?? run.budget;
  const job = jobs.find((j) => j.id === run.job_id);
  const isSearch = run.kind === "search";
  const tpe = ["tpe","anneal","auto"].includes(run.method) && run.status === "running";
  const scoreKey = !isSearch ? "return_pct" : tpe ? "train_score" : "score";
  const metric = !isSearch ? "净收益率 %" : tpe ? "训练评分" : "验证评分";
  const inspect = (event) => {
    pick(event);
    if (window.matchMedia("(max-width:760px)").matches) setMobile("detail");
  };
  async function older() {
    try {
      const page = await api(
        "/runs/" + encodeURIComponent(id) + "/events?limit=240&tail=true&before=" + items[0].seq,
      );
      setHistoryPage(page);
      pick(null);
      setHistoryError("");
    } catch (e) {
      setHistoryError(e.message);
    }
  }
  return (
    <>
      <section className="run-feed">
        {back}
        {error && <div role="alert">事件流连接中断，保留上次进度并重试 · {error}</div>}
        <div className="run-title">
          <strong>{run.study_id}</strong>
          <Badge status={run.status} />
          {run.stale && <span className="negative">心跳超时</span>}
          {run.sealed && <Badge status="sealed" />}
          {isSearch && market && (
            <button className="run-preview" onClick={() => go("coverage", { study: run.study_id })}>
              预览覆盖
            </button>
          )}
          <button className="bare" onClick={() => setMobile("detail")}>
            运行详情 <ChevronRight size={14} />
          </button>
        </div>
        <div className="run-caption">
          {market ? (
            <>
              {market.symbol} · {[market.interval, ...market.higher].join(" + ")} · {market.source}{" "}
              · {market.synthetic ? "合成数据" : "市场数据"} ·{" "}
              <span title={market.version}>{short(market.version)}</span>
            </>
          ) : run.symbol ? (
            <>
              {run.symbol} · {(run.periods || []).join(" / ") || "1m"} ·{" "}
              {kindLabels[run.kind] || run.kind}
            </>
          ) : (
            kindLabels[run.kind] || "尚未固定行情"
          )}
        </div>
        <div className="run-stats">
          {target != null && (
            <div>
              累计 / 目标
              <b>
                {count} / {target}
              </b>
            </div>
          )}
          <div>
            本轮提交<b>{run.committed}</b>
          </div>
          {isSearch && (
            <>
              <div>
                新增评估<b className="positive">{run.created}</b>
              </div>
              <div>
                复用评估<b>{run.reused}</b>
              </div>
            </>
          )}
          {run.workers != null && (
            <div>
              配置进程<b>{run.workers}</b>
            </div>
          )}
          <div>
            {run.ended_ms ? "结束" : "心跳"}
            <b>{clock(run.heartbeat_ms)}</b>
          </div>
        </div>
        {target != null && (
          <progress value={count} max={Math.max(count, target, 1)} aria-label="累计研究进度" />
        )}
        <p className="run-goal">
          <small>研究假设</small>
          {run.hypothesis}
        </p>
        <div className="run-heading run-tabs">
          {Object.entries({ events: "时间线", scatter: "参数散点" }).map(([k, label]) => (
            <button key={k} aria-pressed={tab === k} onClick={() => setTab(k)}>
              {label}
            </button>
          ))}
        </div>
        <div className="run-range">
          <small>
            {historyPage ? "历史片段" : "最新事件"} · {items.length} 条
          </small>
          {items[0]?.kind !== "started" && items.length > 0 && (
            <button className="bare" onClick={older}>
              更早事件
            </button>
          )}
          {historyPage && (
            <button
              className="bare"
              onClick={() => {
                setHistoryPage(null);
                pick(null);
              }}
            >
              回到最新
            </button>
          )}
        </div>
        {historyError && <div role="alert">{historyError}</div>}
        {tab === "events" && trials.length > 0 && (
          <Plot rows={trials} {...{ scoreKey, metric, inspect }} />
        )}
        {tab === "events" ? (
          <div className="run-events">
            {items
              .slice()
              .reverse()
              .map((event) => {
                const p = event.payload;
                const checkpoint = event.kind === "checkpoint";
                const info =
                  p.error ||
                  compact(p.params) ||
                  (p.indices && "参数索引 · " + compact(p.indices)) ||
                  p.hypothesis ||
                  p.market?.dataset;
                return (
                  <button
                    key={event.seq}
                    data-seq={event.seq}
                    data-at={event.occurred_ms}
                    className={"run-event " + event.kind}
                    disabled={!checkpoint}
                    onClick={() => inspect(event)}
                  >
                    <time>{clock(event.occurred_ms)}</time>
                    <b>
                      {checkpoint
                        ? { created: "新增评估", reused: "复用评估", experiment: "实验完成" }[
                            p.disposition
                          ]
                        : labels[event.kind]}
                    </b>
                    <span title={info}>{info}</span>
                    {checkpoint && <strong>{numberText(p[scoreKey])}</strong>}
                  </button>
                );
              })}
          </div>
        ) : (
          <Plot
            key={tab}
            rows={trials}
            {...{ scoreKey, metric, inspect }}
            scatter={tab === "scatter"}
          />
        )}
        <div className="run-heading">
          候选明细 <small>{trials.length} 次提交</small>
          {picked && (
            <button className="bare" onClick={() => pick(null)}>
              跟随最新
            </button>
          )}
        </div>
        <div className="run-table table-scroll">
          <table>
            <thead>
              <tr>
                <th>时间</th>
                <th>参数</th>
                <th>{metric}</th>
                {!tpe && (
                  <>
                    <th>交易</th>
                    <th>回撤 %</th>
                  </>
                )}
                <th>处置</th>
              </tr>
            </thead>
            <tbody>
              {trials
                .slice()
                .reverse()
                .map((event) => {
                  const p = event.payload;
                  return (
                    <tr
                      key={event.seq}
                      className={event.seq === focus?.seq ? "selected" : ""}
                      onClick={() => inspect(event)}
                    >
                      <td>{clock(event.occurred_ms)}</td>
                      <td>
                        <button className="bare" title={compact(p.params)}>
                          {compact(p.params) || "固定参数"}
                        </button>
                      </td>
                      <td className={p[scoreKey] >= 0 ? "positive" : "negative"}>
                        {numberText(p[scoreKey])}
                      </td>
                      {!tpe && (
                        <>
                          <td>{p.trades}</td>
                          <td>{numberText(p.drawdown)}</td>
                        </>
                      )}
                      <td>{p.disposition === "reused" ? "复用" : isSearch ? "新增" : "实验"}</td>
                    </tr>
                  );
                })}
            </tbody>
          </table>
          {!trials.length && <Empty>此片段尚无已提交候选</Empty>}
        </div>
      </section>
      <section className="run-inspector">
        <button className="mobile-back bare" onClick={() => setMobile("feed")}>
          <ArrowLeft size={15} />
          时间线
        </button>
        <div className="run-heading">
          运行详情 <small>{run.method.toUpperCase()}</small>
        </div>
        <dl>
          <dt>研究</dt>
          <dd>{run.study_id}</dd>
          <dt>运行 ID</dt>
          <dd title={id}>{short(id)}</dd>
          {run.parent_run_id && (
            <>
              <dt>上轮运行</dt>
              <dd>
                <button className="bare" onClick={() => select(run.parent_run_id)}>
                  {short(run.parent_run_id)} ↗
                </button>
              </dd>
            </>
          )}
          <dt>执行者 / 入口</dt>
          <dd>
            {actors[run.actor]} · {channels[run.channel]}
          </dd>
          <dt>参数来源</dt>
          <dd>{actors[run.origin]}</dd>
          <dt>开始时间</dt>
          <dd>{timeText(run.started_ms)}</dd>
          <dt>累计预算</dt>
          <dd>{run.budget}</dd>
          {run.unique != null && (
            <>
              <dt>可选候选</dt>
              <dd>{run.unique}</dd>
            </>
          )}
          <dt>费率 / 滑点</dt>
          <dd>
            {numberText(run.costs.fee_rate * 100, 4)}% · {run.costs.slippage_bps} bps
          </dd>
          <dt>杠杆</dt>
          <dd>{run.costs.leverage}×</dd>
          {run.split && (
            <>
              <dt>验证</dt>
              <dd>
                {run.split.folds} 折 × {run.split.validation} 根
              </dd>
              <dt>每折最低交易</dt>
              <dd>{run.min_trades} 笔</dd>
            </>
          )}
        </dl>
        {isSearch && market && (
          <button className="wide" onClick={() => go("research", { study: run.study_id })}>
            查看研究{!run.sealed && run.status !== "running" ? " / 续跑" : ""}
          </button>
        )}
        {run.channel === "web" && active(job) && (
          <button
            className="stop wide"
            disabled={job.status === "cancelling"}
            onClick={() => cancel(job)}
          >
            取消网页任务
          </button>
        )}
        <div className="run-heading">
          候选详情 <small>{picked ? "已选中" : "跟随最新"}</small>
        </div>
        {value ? (
          <>
            <dl>
              <dt>试验 ID</dt>
              <dd title={value.trial_id}>{short(value.trial_id)}</dd>
              {isSearch && (
                <>
                  <dt>策略家族</dt>
                  <dd title={value.family_id}>{short(value.family_id)}</dd>
                  <dt>策略 ID</dt>
                  <dd title={value.strategy_id}>{short(value.strategy_id)}</dd>
                </>
              )}
              {value.annealing && <>
                <dt>温度</dt><dd>{numberText(value.annealing.temperature,5)}</dd>
                <dt>接受概率</dt><dd>{numberText(value.annealing.probability*100)}% · {value.annealing.accepted?"接受":"拒绝"}</dd>
                <dt>当前训练分</dt><dd>{numberText(value.annealing.current_score,4)}</dd>
                <dt>最佳训练分</dt><dd>{numberText(value.annealing.best_score,4)}</dd>
              </>}
              <dt>{metric}</dt>
              <dd>{numberText(value[scoreKey], 4)}</dd>
              {!tpe && (
                <>
                  <dt>{isSearch ? "验证总交易" : "总交易"}</dt>
                  <dd>{value.trades} 笔</dd>
                  <dt>{isSearch ? "最差折回撤" : "最大回撤"}</dt>
                  <dd>{numberText(value.drawdown)}%</dd>
                  {isSearch && (
                    <>
                      <dt>排名资格</dt>
                      <dd>{value.eligible ? "符合要求" : value.exclusions?.join(" · ") || "未达到要求"}</dd>
                    </>
                  )}
                </>
              )}
            </dl>
            <small>参数{previous ? " · 与上一候选对比" : ""}</small>
            <dl className="run-params">
              {Array.from(
                new Set([...Object.keys(value.params), ...Object.keys(previous?.params || {})]),
              ).map((key) => (
                <React.Fragment key={key}>
                  <dt>{key}</dt>
                  <dd>
                    {previous && fmt(previous.params[key]) !== fmt(value.params[key]) && (
                      <del title={fmt(previous.params[key])}>
                        {displayParam(previous.params[key] ?? "—")} →{" "}
                      </del>
                    )}
                    <span title={fmt(value.params[key])}>
                      {displayParam(value.params[key] ?? "—")}
                    </span>
                  </dd>
                </React.Fragment>
              ))}
            </dl>
            {value.evaluation_id && !tpe && (
              <button className="wide" onClick={() => setDetail(value.evaluation_id)}>
                评估详情 · {short(value.evaluation_id)}
              </button>
            )}
          </>
        ) : (
          <Empty>等待候选提交</Empty>
        )}
      </section>
      {detail && <Evaluation id={detail} close={() => setDetail(null)} />}
    </>
  );
}

function Plot({ rows, scoreKey, metric, inspect, scatter }) {
  const axes = Array.from(new Set(rows.flatMap((e) => Object.keys(e.payload.params))));
  const [axis, choose] = useState("");
  const key = axes.includes(axis) ? axis : axes[0];
  const points = rows
    .map((e, i) => ({
      event: e,
      y: e.payload[scoreKey],
      x: scatter ? e.payload.params[key] : i + 1,
    }))
    .filter((p) => p.x !== undefined && Number.isFinite(p.y));
  if (!points.length) return <Empty>当前片段没有可绘制的数据</Empty>;
  // A generated EMA branch has a numeric axis when only its period changes.
  const period =
    points.every((p) => typeof p.x?.right?.period === "number") &&
    new Set(points.map(({ x }) => fmt({ ...x, right: { ...x.right, period: null } }))).size === 1;
  if (period) for (const p of points) p.x = p.x.right.period;
  const numeric = points.every((p) => typeof p.x === "number");
  const options = [...new Set(points.map((p) => fmt(p.x)))];
  const xs = points.map((p) => (numeric ? p.x : options.indexOf(fmt(p.x)) + 1));
  const ys = points.map((p) => p.y);
  const lo = Math.min(...ys),
    hi = Math.max(...ys),
    left = Math.min(...xs),
    right = Math.max(...xs);
  const scale = (v, a, b) => (b === a ? 0.5 : (v - a) / (b - a));
  const xy = points.map((p, i) => [
    65 + 500 * scale(xs[i], left, right),
    168 - 146 * scale(p.y, lo, hi),
  ]);
  return (
    <div className="run-plot">
      <small>
        {metric} / {!scatter ? "片段内提交顺序" : period ? "指标周期" : "参数值"}
        {!numeric && " · 非数值参数按首次出现编号"}
      </small>
      {scatter && (
        <select aria-label="散点横轴" value={key} onChange={(e) => choose(e.target.value)}>
          {axes.map((a) => (
            <option key={a}>{a}</option>
          ))}
        </select>
      )}
      {!scatter && (
        <div className="trend-summary">
          <span>最新 {numberText(ys.at(-1), 4)}</span>
          <span>片段最高 {numberText(hi, 4)}</span>
          <span>最低 {numberText(lo, 4)}</span>
        </div>
      )}
      <svg viewBox="0 0 600 200" aria-label={metric + "图"}>
        {(lo === hi ? [0.5] : [0, 0.25, 0.5, 0.75, 1]).map((f) => (
          <g key={f}>
            <line x1="65" x2="565" y1={22 + 146 * f} y2={22 + 146 * f} stroke="var(--line)" />
            <text x="57" y={26 + 146 * f} textAnchor="end">
              {numberText(hi - (hi - lo) * f)}
            </text>
          </g>
        ))}
        <text x={right === left ? 315 : 65} y="192" textAnchor="middle">
          {left}
        </text>
        {right !== left && (
          <text x="565" y="192" textAnchor="middle">
            {right}
          </text>
        )}
        {!scatter && (
          <polyline
            points={xy.map((pair) => pair.join(",")).join(" ")}
            fill="none"
            stroke="var(--accent)"
            strokeWidth="1.4"
          />
        )}
        {points.map(({ event, y }, i) => (
          <circle
            key={event.seq}
            cx={xy[i][0]}
            cy={xy[i][1]}
            r="4"
            fill={y >= 0 ? "#1acf9c" : "#f47982"}
            onClick={() => inspect(event)}
          >
            <title>{compact(event.payload.params) + " · " + metric + " " + numberText(y, 4)}</title>
          </circle>
        ))}
      </svg>
    </div>
  );
}

function Evaluation({ id, close }) {
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => {
    const ctrl = new AbortController();
    api("/mapping/evaluations/" + id, { signal: ctrl.signal })
      .then(setResult)
      .catch((e) => {
        if (!ctrl.signal.aborted) setError(e.message);
      });
    return () => ctrl.abort();
  }, [id]);
  return (
    <div
      className="modal-backdrop"
      onClick={close}
      onKeyDown={(e) => {
        if (e.key === "Escape") close();
      }}
    >
      <section
        className="modal panel"
        role="dialog"
        aria-label="评估详情"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="panel-heading">
          <h2>开发段评估</h2>
          <button autoFocus aria-label="关闭评估" onClick={close}>
            <X size={16} />
          </button>
        </div>
        <p className="mono">{id}</p>
        {result ? (
          <>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>验证折</th>
                    <th>净收益率 %</th>
                    <th>最大回撤 %</th>
                    <th>交易</th>
                    <th>手续费 USDT</th>
                  </tr>
                </thead>
                <tbody>
                  {result.folds.map(({ validation: v }, i) => (
                    <tr key={i}>
                      <td>{i + 1}</td>
                      <td>{numberText(v.return_pct)}</td>
                      <td>{numberText(v.max_drawdown_pct)}</td>
                      <td>{v.trades}</td>
                      <td>{numberText(v.fees)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <details>
              <summary>策略、指标与分折报告</summary>
              <pre className="report-text">{JSON.stringify(result, null, 2)}</pre>
            </details>
          </>
        ) : (
          <Empty>{error || "读取评估中"}</Empty>
        )}
      </section>
    </div>
  );
}
