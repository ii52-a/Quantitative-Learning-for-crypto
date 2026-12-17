import React, { useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, Pause, Play, RefreshCw } from "lucide-react";
import { api, numberText, timeText } from "./api";
import { Empty } from "./components";

const base = "/mapping/fills";
const names = {
  queued: "待启动",
  running: "运行中",
  pausing: "暂停中",
  paused: "已暂停",
  cancelling: "取消中",
  cancelled: "已取消",
  completed: "覆盖完成",
  budget_exhausted: "预算耗尽",
  byte_exhausted: "存储预算耗尽",
  disk_low: "磁盘空间不足",
  time_exhausted: "时间耗尽",
  quota_exhausted: "家族配额耗尽",
  protected: "受保护",
  blocked: "阻塞",
  interrupted: "中断待恢复",
  incomplete: "未完成",
  retry_exhausted: "重试耗尽",
};
const events = {
  ...names,
  claimed: "领取",
  added: "新增",
  reused: "复用",
  released: "释放",
  failed: "失败",
  recovered: "接管",
  throttled: "降低并发",
  expanded: "恢复并发",
  retry: "重试",
  mapped: "已覆盖",
  gap: "待算",
  inflight: "在途",
};
const modes = { grid: "网格顺序", "least-covered": "低覆盖优先", "round-robin": "家族轮转" };
const short = (id) => id?.slice(0, 10);
const size = (n) =>
  n == null
    ? "—"
    : n < 1024
      ? n + " B"
      : n < 1048576
        ? numberText(n / 1024, 1) + " KiB"
        : n < 1073741824
          ? numberText(n / 1048576, 1) + " MiB"
          : numberText(n / 1073741824, 1) + " GiB";
const status = (state) => <b className={"fill-status " + state}>{events[state] || state}</b>;
const post = (url, body) => api(url, { method: "POST", body, timeoutMs: 60000 });

function Budget({ count, bytes, minimum = count }) {
  return (
    <>
      <label>
        累计新增上限
        <input
          type="number"
          name="count"
          min={minimum}
          max="1000000"
          required
          defaultValue={count}
        />
      </label>
      <label>
        累计字节上限
        <input
          type="number"
          name="bytes"
          min={bytes || 1}
          defaultValue={bytes ?? ""}
          max={Number.MAX_SAFE_INTEGER}
          placeholder="不限"
        />
      </label>
    </>
  );
}
function limits(form) {
  const fields = new FormData(form);
  return {
    max_new: Number(fields.get("count")),
    max_bytes: fields.get("bytes") ? Number(fields.get("bytes")) : null,
  };
}
export function FillLaunch({ job, result, go }) {
  const [show, expand] = useState(false),
    [busy, setBusy] = useState(false),
    [error, fail] = useState("");
  async function submit(e) {
    e.preventDefault();
    const form = e.currentTarget;
    const data = new FormData(form);
    const body = {
      job_id: job.id,
      scope_id: result.scope_id,
      preview_id: result.preview_id,
      workers: Number(data.get("workers")),
      mode: data.get("mode"),
      ...limits(form),
    };
    // Keep the same request key across a lost HTTP response or a page reload.
    const key = "ql.fill." + JSON.stringify(body);
    setBusy(true);
    try {
      const request_key = sessionStorage.getItem(key) || crypto.randomUUID();
      sessionStorage.setItem(key, request_key);
      const run = await post(base, { ...body, request_key });
      go("fills", { id: run.run_id });
    } catch (err) {
      fail(err.message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <section className="map-box">
      <div className="map-bar">
        <h2>开发段补全</h2>
        <span>
          {!result.preview_id
            ? "历史预览需重新计算缺口"
            : result.gaps
              ? "仅执行上方快照中的固定范围"
              : "当前范围没有可计算的缺口"}
        </span>
        <button
          className="primary fill-right"
          disabled={!result.preview_id || !result.gaps || busy}
          onClick={() => expand(!show)}
        >
          {show ? "收起设置" : "设置补全任务"}
        </button>
      </div>
      {show && (
        <form className="fill-order" onSubmit={submit}>
          <Budget
            minimum={1}
            count={Math.min(result.limits.max_new ?? 1000, result.gaps)}
            bytes={result.limits.max_bytes}
          />
          <label>
            调度顺序
            <select name="mode" defaultValue="least-covered">
              {Object.entries(modes).map(([k, v]) => (
                <option key={k} value={k}>
                  {v}
                </option>
              ))}
            </select>
          </label>
          <label>
            并发上限
            <select name="workers" defaultValue={Math.min(4, result.limits.workers)}>
              {[1, 2, 3, 4].map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          </label>
          <button className="primary" disabled={busy}>
            <Play size={13} />
            提交补全
          </button>
          <small>
            待算 {result.gaps} · 跳过保护 {result.protected} · 阻塞 {result.blocked} ·
            仅新增评估扣减预算。补全不读取最终测试收益。
            {result.limits.max_seconds && "单次时限 " + result.limits.max_seconds + " 秒。"}
          </small>
          {error && <p role="alert">{error}</p>}
        </form>
      )}
    </section>
  );
}

// Serialize requests and resume at the last acknowledged event after a disconnect.
function useFeed(path, delay, stream = false, revision = 0) {
  const [snapshot, set] = useState({});
  useEffect(() => {
    const ctrl = new AbortController();
    let cursor,
      items = [],
      timer;
    async function poll() {
      let next = delay;
      try {
        const data = await api(path + (cursor != null ? "?after=" + cursor : ""), {
          signal: ctrl.signal,
          timeoutMs: 180000,
        });
        if (ctrl.signal.aborted) return;
        if (stream) {
          items = items.concat(data.items).slice(-100);
          cursor = data.next_after;
          if (data.more) next = 50;
        }
        set({ path, data: stream ? { run: data.run, items } : data });
      } catch (err) {
        if (!ctrl.signal.aborted)
          set((old) => ({
            ...old,
            path,
            data: old.path === path ? old.data : null,
            error: err.message,
          }));
      }
      if (!ctrl.signal.aborted) timer = setTimeout(poll, next);
    }
    poll();
    return () => {
      ctrl.abort();
      clearTimeout(timer);
    };
  }, [path, delay, stream, revision]);
  return snapshot.path === path ? snapshot : { previous: snapshot.data };
}

function Events({ items }) {
  return (
    <section className="map-box fill-log">
      <div className="map-bar">
        <h2>任务事件</h2>
        <small>最新 {items.length} 条</small>
      </div>
      <div>
        {items
          .slice()
          .reverse()
          .map((e) => (
            <div
              className="fill-event"
              key={e.seq}
              data-seq={e.seq}
              title={JSON.stringify(e.detail)}
            >
              <small>#{e.seq}</small>
              {status(e.event)}
              <code>
                {short(e.detail.evaluation_id) ||
                  e.detail.reason ||
                  (e.detail.max_new != null ? "上限 " + e.detail.max_new : "")}
              </code>
              <small>{timeText(e.occurred_ms).split(" ").at(-1)}</small>
            </div>
          ))}
      </div>
    </section>
  );
}

function Controls({ run, go, refresh }) {
  const [editing, edit] = useState(false),
    [busy, setBusy] = useState(false),
    [error, fail] = useState("");
  const active = ["queued", "running", "pausing", "cancelling"].includes(run.state);
  const terminal = ["completed", "cancelled"].includes(run.state);
  async function command(action, body) {
    setBusy(true);
    fail("");
    try {
      const result = await post(base + "/" + run.run_id + "/" + action, body);
      if (action === "preview") go("coverage", { job: result });
      else {
        edit(false);
        refresh();
      }
    } catch (err) {
      fail(err.message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <section className="map-box">
      <div className="map-bar">
        <h2>{run.study_id}</h2>
        {status(run.state)}
        <code title={run.run_id}>{short(run.run_id)}</code>
        <small>
          {run.channel === "web" ? "网页" : "CLI"} · {modes[run.mode]}
        </small>
        {run.state === "running" && (
          <button disabled={busy} onClick={() => command("pause")}>
            <Pause size={13} />
            暂停
          </button>
        )}
        {!terminal && !["pausing", "cancelling"].includes(run.state) && (
          <button
            className="negative"
            disabled={busy}
            onClick={() => {
              if (window.confirm("取消后无法续跑，已写入的评估会保留。确认取消该任务？"))
                command("cancel");
            }}
          >
            取消任务
          </button>
        )}
        {(!active || run.state === "queued") && !terminal && (
          <button className="primary" disabled={busy} onClick={() => edit(!editing)}>
            {editing ? "收起设置" : run.state === "interrupted" ? "恢复任务" : "续跑设置"}
          </button>
        )}
        <button disabled={busy} onClick={() => command("preview")}>
          复制范围并预览
        </button>
      </div>
      {editing && !terminal && !["running", "pausing", "cancelling"].includes(run.state) && (
        <form
          key={run.max_new}
          className="fill-order"
          onSubmit={(e) => {
            e.preventDefault();
            command("resume", limits(e.currentTarget));
          }}
        >
          <Budget count={run.max_new} bytes={run.max_bytes} />
          <button className="primary" disabled={busy}>
            确认续跑
          </button>
          <small>已新增 {run.added} 条，预算按本任务历史累计。续跑会先核对在途记录。</small>
        </form>
      )}
      {error && (
        <p className="map-note" role="alert">
          {error}
        </p>
      )}
    </section>
  );
}

function Details({ view, cell, select, pages, move, open }) {
  return (
    <section className="map-box">
      <div className="map-bar">
        <h2>评估明细</h2>
        {cell && <button onClick={() => select(null)}>清除格子筛选 ×</button>}
        <div className="pager">
          <button
            aria-label="上一页明细"
            disabled={!pages.length}
            onClick={() => move(pages.slice(0, -1))}
          >
            <ChevronLeft size={15} />
          </button>
          {pages.length + 1}
          <button
            aria-label="下一页明细"
            disabled={!view.next_after}
            onClick={() => move([...pages, view.next_after])}
          >
            <ChevronRight size={15} />
          </button>
        </div>
      </div>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>起点 UTC</th>
              <th>参数</th>
              <th>全库</th>
              <th>本任务</th>
              <th>评估 ID</th>
            </tr>
          </thead>
          <tbody>
            {view.items.map((i) => (
              <tr key={i.evaluation_id}>
                <td>{new Date(i.start_ms).toISOString().slice(0, 16).replace("T", " ")}</td>
                <td className="fill-param">
                  {Object.entries(i.params)
                    .map(([k, v]) => k + " " + JSON.stringify(v))
                    .join(" · ") || "固定参数"}
                </td>
                <td>
                  {status(i.state)} {i.reason}
                </td>
                <td>
                  {i.disposition ? status(i.disposition) : "—"} {i.error}
                </td>
                <td title={i.evaluation_id}>
                  {i.state === "mapped" ? (
                    <button onClick={() => open(i.evaluation_id)}>
                      {short(i.evaluation_id)} ↗
                    </button>
                  ) : (
                    short(i.evaluation_id)
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Monitor({ id, Matrix, Metrics, go, open }) {
  const [rev, update] = useState(0),
    [cell, focus] = useState(null),
    [pages, move] = useState([]),
    [check, recheck] = useState(0);
  const path = base + "/" + id;
  const feed = useFeed(path + "/events", 1200, true, rev);
  const run = feed.data?.run;
  const params = new URLSearchParams({ limit: 15, after: pages.at(-1) ?? 0 });
  if (cell) {
    params.set("x", cell.x);
    params.set("y", cell.y);
  }
  const live = useFeed(
    path + "/coverage?" + params + (check ? "&refresh=true" : ""),
    2500,
    false,
    rev,
  );
  useEffect(() => {
    if (check && live.data) recheck(0);
  }, [live.data, check]);
  const view = live.data || live.previous;
  const m = run?.metrics;
  function select(c) {
    focus(c);
    move([]);
  }
  return (
    <div className="scope-result">
      {(feed.error || live.error) && (
        <div className="map-note" role="alert">
          同步失败，正在重试 · {feed.error || live.error}
        </div>
      )}
      {run && (
        <>
          <Controls run={run} go={go} refresh={() => update(rev + 1)} />
          <Metrics
            entries={[
              ["全库覆盖率", view?.coverage == null ? "—" : numberText(view.coverage * 100) + "%"],
              ["已覆盖 / 有效", view ? view.mapped + " / " + view.target : "—"],
              ["待算", view?.gaps],
              ["阻塞", view?.blocked],
              ["受保护", view?.protected],
              ["本任务新增 / 上限", run.added + " / " + run.max_new],
              ["在途", run.reserved],
              [
                "本轮速度",
                m.elapsed_ms
                  ? numberText((m.attempt_added * 1000) / m.elapsed_ms, 1) + " 条/s"
                  : "—",
              ],
            ]}
          />
          <div className="map-box">
            <div className="map-bar">
              {view && (
                <b>
                  {view.market.symbol} · {view.market.interval} ·{" "}
                  {view.market.synthetic ? "合成数据" : view.market.source}
                </b>
              )}
              <span title={run.saved_id}>范围 {short(run.scope_id)}</span>
              <span>
                并发 {m.workers_active ?? "—"} / {run.workers}
              </span>
              <span>锁等待 {m.wait_ms ?? "—"} ms</span>
              <span>
                已计费 {size(m.charged_bytes)} / {run.max_bytes ? size(run.max_bytes) : "不限"}
              </span>
              <small>{view && timeText(view.as_of_ms)}</small>
              <button disabled={!!check} onClick={() => recheck(1)} title="重新检查行情与映射">
                <RefreshCw size={13} />
                复核
              </button>
            </div>
            <details className="fill-meta">
              <summary>资源与范围详情</summary>
              <p>
                运行 ID　{run.run_id}
                <br />
                精确范围 ID　{run.saved_id}
                <br />
                数据快照　{view?.market.version} · {view?.windows} 个窗口
              </p>
              <p>
                读取 {m.read_ms ?? "—"} ms　数据库 {size(m.database_bytes)}　WAL {size(m.wal_bytes)}
                　磁盘可用 {size(m.free_bytes)}　重试 {m.retries ?? 0}　接管 {run.recoveries}　分片{" "}
                {run.shards}
              </p>
              <p>
                启动 {timeText(run.created_ms)}　账本更新 {timeText(run.updated_ms)}　行情复核{" "}
                {timeText(view?.checked_ms)}
              </p>
            </details>
          </div>
          <div className="fill-live">
            {view ? (
              <div className="scope-result">
                <Matrix
                  cells={view.cells}
                  scope
                  select={select}
                  selected={cell}
                  axes={view.axes}
                  space={view.space}
                />
                {view.cells.length < view.cell_count && (
                  <small>
                    显示前 {view.cells.length} / {view.cell_count} 格。总体覆盖率按完整范围统计。
                  </small>
                )}
              </div>
            ) : (
              <div className="map-note">正在核对固定范围…</div>
            )}
            <Events items={feed.data.items} />
          </div>
          {live.data && <Details {...{ view, cell, select, pages, move, open }} />}
        </>
      )}
    </div>
  );
}

export function Fills(props) {
  const { go, intent } = props;
  const [filter, choose] = useState(""),
    [offset, move] = useState(0);
  const [selected, pick] = useState(
    () => intent?.id || new URLSearchParams(location.hash.split("?")[1]).get("id"),
  );
  const { data, error } = useFeed(
    base + "?limit=12&offset=" + offset + (filter ? "&state=" + filter : ""),
    2500,
  );
  const id = selected || data?.items[0]?.run_id;
  useEffect(() => {
    if (id && !selected) pick(id);
  }, [id, selected]);
  useEffect(() => {
    if (id) history.replaceState(null, "", "#fills?id=" + encodeURIComponent(id));
    else if (data) history.replaceState(null, "", "#fills");
  }, [id]);
  function page(n) {
    move(n);
    pick(null);
  }
  return (
    <div className="fill-layout">
      <aside className="map-box">
        <div className="map-bar">
          <h2>补全任务</h2>
          <button className="fill-right" onClick={() => go("coverage")}>
            新建预览
          </button>
        </div>
        <div className="map-bar">
          <select
            aria-label="任务状态"
            value={filter}
            onChange={(e) => {
              choose(e.target.value);
              page(0);
            }}
          >
            <option value="">全部状态</option>
            {Object.entries(names).map(([v, k]) => (
              <option key={v} value={v}>
                {k}
              </option>
            ))}
          </select>
          <div className="pager">
            <button aria-label="上一页任务" disabled={!offset} onClick={() => page(offset - 12)}>
              <ChevronLeft size={14} />
            </button>
            {1 + offset / 12}
            <button
              aria-label="下一页任务"
              disabled={!data?.more}
              onClick={() => page(offset + 12)}
            >
              <ChevronRight size={14} />
            </button>
          </div>
        </div>
        {error && <p role="alert">{error}</p>}
        <div className="fill-list">
          {data?.items.map((row) => (
            <button
              key={row.run_id}
              aria-pressed={id === row.run_id}
              onClick={() => pick(row.run_id)}
            >
              <strong>{row.study_id}</strong>
              {status(row.state)}
              <small>
                {row.channel === "web" ? "Web" : "CLI"} · {short(row.run_id)}
              </small>
              <span>
                {row.added} / {row.max_new}
              </span>
              <progress max={row.max_new || 1} value={row.added} />
            </button>
          ))}
        </div>
        {data && !data.items.length && <Empty>没有匹配的任务</Empty>}
      </aside>
      {id ? (
        <Monitor key={id} id={encodeURIComponent(id)} {...props} />
      ) : (
        <section className="map-box">
          <Empty>在补全预览中核对缺口并设置预算，或使用 CLI 发起任务。</Empty>
        </section>
      )}
    </div>
  );
}
