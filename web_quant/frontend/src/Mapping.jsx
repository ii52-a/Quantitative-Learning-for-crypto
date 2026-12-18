import { modes, SideStats } from "./Direction";
import React, { useEffect, useState } from "react";
import {
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  RefreshCw,
  X,
  Copy,
  Play,
  Search,
} from "lucide-react";
import { api, numberText, timeText, active, statusNames } from "./api";
import { FillLaunch, Fills } from "./Fills";
import { Empty, Badge } from "./components";

const short = (id) => id?.slice(0, 10);
const utc = (ms) => new Date(ms).toISOString().slice(0, 16).replace("T", " ");
const pct = (n) => (n == null ? "—" : numberText(n) + "%");
const label = { mapped: "已覆盖", gap: "待算", blocked: "阻塞", protected: "受保护" };
const reasons = {
  holdout_overlap: "与留出区间重叠",
  missing_minutes: "缺少完整 1m 撮合行情",
  missing_funding: "历史资金费未覆盖该品种或区间",
  missing_market: "缺行情或快照",
  missing_candles: "K 线或预热不足",
  missing_confirmation: "高周期数据或预热不足",
  damaged_data: "数据校验失败",
};
const query = (data) =>
  new URLSearchParams(Object.entries(data).filter(([, v]) => v != null && v !== "")).toString();
const fmt = (o) => JSON.stringify(o, null, 2);

function useRead(path) {
  const [response, set] = useState({});
  useEffect(() => {
    if (!path) return;
    const ctrl = new AbortController();
    api(path, { signal: ctrl.signal, timeoutMs: 180000 })
      .then((data) => set({ path, data }))
      .catch((e) => {
        if (!ctrl.signal.aborted) set({ path, error: e.message });
      });
    return () => ctrl.abort();
  }, [path]);
  return path === response.path ? response : {};
}

function Metrics({ entries }) {
  return (
    <div className="map-metrics">
      {entries.map(([k, v]) => (
        <div key={k}>
          <small>{k}</small>
          <strong>{typeof v === "number" ? numberText(v, 0) : (v ?? "—")}</strong>
        </div>
      ))}
    </div>
  );
}

function Matrix({ cells, scope, select, axes, space, selected }) {
  const [returns, setLayer] = useState(false);
  const points = cells.map((c) => (scope ? c : { ...c, x: c.start_ms, y: c.family_id }));
  const xs = [...new Set(points.map((c) => c.x))].sort((a, b) => a - b);
  const ys = [...new Set(points.map((c) => c.y))].sort(axes ? (a, b) => a - b : undefined);
  const index = new Map(points.map((c) => [c.x + "|" + c.y, c]));
  const max = Math.max(1, ...points.map((c) => c.evaluations || 0));
  const [xPage, xSet] = useState(0),
    [yPage, ySet] = useState(0);
  function axis(v, k) {
    if (!axes) return k ? short(v) : utc(v).slice(5);
    if (v < 0) return "未激活";
    const a = space?.[axes[k]]?.[v];
    if (typeof a === "object")
      return a?.right?.period ? a.right.indicator + " " + a.right.period : "#" + v;
    return String(a ?? v);
  }
  const cell = (x, y) => {
    const c = index.get(x + "|" + y);
    if (!c)
      return (
        <td key={x} className="no-cell" title="没有记录或未定义目标">
          —
        </td>
      );
    let value, color, info;
    if (scope) {
      value = c.target ? pct(c.coverage * 100) : "受保护";
      color = c.blocked ? "#c78a2a" : c.mapped ? "#00a582" : c.gaps ? "#5476c4" : "#646779";
      info =
        "已覆盖 " +
        c.mapped +
        " / 有效 " +
        c.target +
        " · 待算 " +
        c.gaps +
        " · 阻塞 " +
        c.blocked +
        " · 保护 " +
        c.protected;
    } else {
      value = returns ? pct(c.mean_return) : c.evaluations;
      color = returns
        ? c.mean_return == null
          ? "#555762"
          : c.mean_return >= 0
            ? "#00a582"
            : "#db5569"
        : "#00a582";
      info = utc(x) + " UTC · " + y + " · " + c.evaluations + " 条评估";
    }
    const alpha = scope
      ? (c.coverage ?? 0)
      : returns
        ? Math.min(Math.abs(c.mean_return || 0) / 10, 1)
        : c.evaluations / max;
    return (
      <td key={x}>
        <button
          title={info}
          aria-pressed={selected ? selected.x === c.x && selected.y === c.y : undefined}
          onClick={() => select(c)}
          style={{ background: color + Math.round(45 + alpha * 104).toString(16) }}
        >
          {value}
          {scope && (
            <small>
              {c.mapped}/{c.target} · 缺 {c.gaps} · 阻 {c.blocked} · 护 {c.protected}
            </small>
          )}
        </button>
      </td>
    );
  };
  return (
    <section className="map-box">
      <div className="map-bar">
        <h2>{scope ? "覆盖热力图" : "映射分布"}</h2>
        {!scope && (
          <>
            <button aria-pressed={!returns} onClick={() => setLayer(false)}>
              评估数量
            </button>
            <button aria-pressed={returns} onClick={() => setLayer(true)}>
              验证净收益率
            </button>
          </>
        )}
        {[
          [xs, xPage, xSet, "列"],
          [ys, yPage, ySet, "行"],
        ].map(
          ([all, page, set, name]) =>
            all.length > 14 && (
              <span key={name}>
                <button disabled={!page} onClick={() => set(page - 14)}>
                  上 14 {name}
                </button>
                <button disabled={page + 14 >= all.length} onClick={() => set(page + 14)}>
                  下 14 {name}
                </button>
              </span>
            ),
        )}
        <small>
          {scope
            ? "点击格子查看明细"
            : returns
              ? "同窗口、同执行配置的分折平均净收益率 · 混合条件显示 —"
              : "最近 14 个 UTC 起点 · 最多 12 个家族"}
        </small>
      </div>
      {points.length ? (
        <div className="table-scroll">
          <table className="map-grid">
            <thead>
              <tr>
                <th>{axes ? axes[1] + " ↓ / " + axes[0] + " →" : "家族 / UTC"}</th>
                {xs.slice(xPage, xPage + 14).map((x) => (
                  <th key={x}>{axis(x, 0)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {ys.slice(yPage, yPage + 14).map((y) => (
                <tr key={y}>
                  <th title={String(y)}>{axis(y, 1)}</th>
                  {xs.slice(xPage, xPage + 14).map((x) => cell(x, y))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <Empty>当前范围没有映射记录</Empty>
      )}
    </section>
  );
}

const basic = {
  symbol: "交易对",
  period: "决策周期",
  indicator: "指标 / 因子",
};
const extra = {
  source: "数据源", dataset: "数据集", higher: "确认周期",
  version: "快照版本",
  family_id: "策略家族 ID",
  engine: "引擎",
  warmup: "预热根数",
  train: "训练根数",
  validation: "验证根数",
  folds: "验证折数",
  test: "留出根数",
  fee_rate: "费率（小数）",
  slippage_bps: "滑点 bps",
  leverage: "杠杆",
};
function Catalog({ go, open, notify }) {
  const [draft, setDraft] = useState({});
  const [filter, apply] = useState({});
  const [view, tab] = useState("evaluations");
  const [pages, page] = useState([]);
  const [rev, refresh] = useState(0);
  const [key, setKey] = useState("");
  const fetchPath = (type, args) =>
    "/mapping/" + type + "?" + query({ ...filter, ...args }) + "#" + rev;
  const stats = useRead(fetchPath("stats")),
    heat = useRead(fetchPath("heatmap"));
  const list = useRead(fetchPath(view, { cursor: pages.at(-1) }));
  function update(f, v = view) {
    apply(f);
    setDraft(f);
    page([]);
    tab(v);
    refresh((n) => n + 1);
  }
  function input(name, title, datetime = false) {
    const val = draft[name];
    return (
      <input
        key={name}
        aria-label={title}
        placeholder={title}
        title={title}
        type={datetime ? "datetime-local" : "text"}
        step={datetime ? "any" : undefined}
        value={datetime && val != null ? new Date(val).toISOString().slice(0, -1) : (val ?? "")}
        onChange={(e) =>
          setDraft({
            ...draft,
            [name]: datetime
              ? e.target.value
                ? Date.parse(e.target.value + "Z")
                : undefined
              : e.target.value,
          })
        }
      />
    );
  }
  const s = stats.data;
  const error = stats.error || list.error || heat.error;
  const evals = view === "evaluations",
    wins = view === "windows";
  return (
    <>
      <form
        className="map-filter"
        onSubmit={(e) => {
          e.preventDefault();
          update(draft);
        }}
      >
        <div className="map-line">
          <select aria-label="映射方向" value={draft.direction || ""} onChange={(e)=>setDraft({...draft,direction:e.target.value || undefined})}>
            <option value="">全部方向</option>
            {Object.entries(modes).map(([key,label])=><option key={key} value={key}>{label}</option>)}
          </select>
          {Object.entries(basic).map(([k, v]) => input(k, v))}
          <button className="primary">
            <Search size={14} />
            筛选
          </button>
          <button type="button" onClick={() => update({})}>
            重置
          </button>
          <button
            type="button"
            title="同步映射"
            aria-label="同步映射"
            onClick={() => update(filter)}
          >
            <RefreshCw size={15} />
          </button>
        </div>
        <details>
          <summary>更多条件 · UTC 时间 / 快照 / 成本 / 切分</summary>
          <div className="map-advanced">
            {input("start_ms", "起点不早于 UTC", true)}
            {input("stop_ms", "起点早于 UTC", true)}
            {Object.entries(extra).map(([k, v]) => input(k, v))}
          </div>
        </details>
        {Object.entries(filter)
          .filter(([, v]) => v != null && v !== "")
          .map(([k, v]) => (
            <button
              type="button"
              key={k}
              className="map-tag"
              onClick={() => update({ ...filter, [k]: undefined })}
            >
              {extra[k] ||
                basic[k] ||
                { start_ms: "起点 ≥", stop_ms: "起点 <", wid: "窗口" }[k] ||
                k}{" "}
              · {k.endsWith("_ms") ? new Date(v).toISOString() : String(v).slice(0, 15)}{" "}
              <X size={12} />
            </button>
          ))}
      </form>
      {error && <p role="alert">{error}</p>}
      {!s && !error && <p className="map-note">正在同步本地分析文件，首次构建可能需要一些时间…</p>}
      <Metrics
        entries={[
          ["唯一评估", s?.evaluations],
          ["策略家族", s?.families],
          ["策略", s?.strategies],
          ["窗口", s?.windows],
          ["报告", s?.reports],
          ["主库及 WAL", s ? numberText(s.db_bytes / 1e6) + " MB" : null],
          ["统计更新", s?.published_ms ? timeText(s.published_ms) : "—"],
        ]}
      />
      {s?.evaluations === 0 && (
        <div className="map-note">
          没有匹配的开发段映射。可切换条件或从本地研究计划开始。
          <button onClick={() => go("coverage")}>预览缺口</button>
        </div>
      )}
      {filter.family_id && filter.start_ms != null && (
        <div className="map-note">
          <button
            onClick={() => go("coverage", { family_id: filter.family_id, start: filter.start_ms })}
          >
            按家族与起点预览
          </button>{" "}
          从研究或计划中指定行情、参数与成本。
        </div>
      )}
      {heat.data?.items.length > 0 && (
        <Matrix
          key={rev}
          cells={heat.data.items}
          select={(c) =>
            update(
              {
                ...filter,
                wid: null,
                start_ms: c.start_ms,
                stop_ms: c.start_ms + 1,
                family_id: c.family_id,
              },
              "evaluations",
            )
          }
        />
      )}
      <section className="map-box">
        <div className="map-bar">
          {Object.entries({
            evaluations: "评估明细",
            windows: "时间窗口",
            families: "策略家族",
          }).map(([k, v]) => (
            <button
              key={k}
              aria-pressed={view === k}
              onClick={() => {
                tab(k);
                page([]);
              }}
            >
              {v}
            </button>
          ))}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (/^[a-f0-9]{64}$/.test(key.trim())) open(key.trim());
              else notify("请输入完整的评估 ID");
            }}
          >
            <input
              aria-label="按评估 ID 查找"
              placeholder="评估 ID 或旧 ID"
              value={key}
              onChange={(e) => setKey(e.target.value)}
            />
            <button>定位</button>
          </form>
        </div>
        {list.data && (
          <>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    {(evals
                      ? [
                          "UTC 起点",
                          "交易对 / 周期",
                          "来源 / 版本",
                          "家族",
                          "策略",
                          "指标",
                          "验证净收益率均值",
                          "评估 ID",
                        ]
                      : wins
                        ? [
                            "UTC 起点",
                            "留出起点",
                            "品种",
                            "周期",
                            "版本",
                            "训练 / 验证 / 留出",
                            "策略",
                            "评估",
                          ]
                        : ["策略家族", "最近起点 UTC", "窗口", "策略", "评估"]
                    ).map((k) => (
                      <th key={k}>{k}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {list.data.items.map((r) => (
                    <tr key={r.eid || r.wid || r.family_id}>
                      {evals ? (
                        <>
                          <td>{utc(r.start_ms)}</td>
                          <td>
                            {r.symbol} · {r.period}
                          </td>
                          <td>
                            {r.source} {r.synthetic ? "模拟" : ""} · {short(r.version)}
                          </td>
                          <td>
                            <button onClick={() => update({ ...filter, family_id: r.family_id })}>
                              {short(r.family_id)}
                            </button>
                          </td>
                          <td>{modes[r.direction]} · {short(r.strategy_id)}</td>
                          <td>{r.kinds.slice(1, -1).split("|").join(" + ")}</td>
                          <td className={r.mean_return >= 0 ? "positive" : "negative"}>
                            {pct(r.mean_return)}
                          </td>
                          <td>
                            <button onClick={() => open(r.evaluation_id)}>
                              {short(r.evaluation_id)} <ArrowRight size={13} />
                            </button>
                          </td>
                        </>
                      ) : wins ? (
                        <>
                          <td>{utc(r.start_ms)}</td>
                          <td>{utc(r.test_start_ms)}</td>
                          <td>{r.symbol}</td>
                          <td>{r.period}</td>
                          <td>{short(r.version)}</td>
                          <td>
                            {r.train} / {r.validation} × {r.folds} / {r.test}
                          </td>
                          <td>{r.strategies}</td>
                          <td>
                            <button
                              onClick={() => update({ ...filter, wid: r.wid }, "evaluations")}
                            >
                              {r.evaluations} ↗
                            </button>
                          </td>
                        </>
                      ) : (
                        <>
                          <td>{r.family_id}</td>
                          <td>{utc(r.last_ms)}</td>
                          <td>{r.windows}</td>
                          <td>{r.strategies}</td>
                          <td>
                            <button
                              onClick={() =>
                                update({ ...filter, family_id: r.family_id }, "evaluations")
                              }
                            >
                              {r.evaluations} ↗
                            </button>
                          </td>
                        </>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="map-bar pager">
              <button
                aria-label="上一页"
                disabled={!pages.length}
                onClick={() => page(pages.slice(0, -1))}
              >
                <ChevronLeft size={15} />
              </button>
              {pages.length + 1}
              <button
                aria-label="下一页"
                disabled={!list.data.next_cursor}
                onClick={() => page([...pages, list.data.next_cursor])}
              >
                <ChevronRight size={15} />
              </button>
            </div>
          </>
        )}
      </section>
    </>
  );
}

function Drawer({ id, close, open, go, compare, mark, success, notify }) {
  const { data: r, error } = useRead(
    "/mapping/evaluations/" +
      id +
      "/detail?" +
      query({ other: compare && compare !== id ? compare : null }),
  );
  const near = useRead(
    r ? "/mapping/evaluations/" + (r.canonical_evaluation_id || id) + "/similar" : null,
  );
  async function copy() {
    try {
      await navigator.clipboard.writeText(fmt(r.plan));
      success("已复制可用于 CLI 的搜索计划");
    } catch (e) {
      notify(e);
    }
  }
  return (
    <div
      className="modal-backdrop map-back"
      onClick={close}
      onKeyDown={(e) => {
        if (e.key === "Escape") close();
      }}
    >
      <aside
        role="dialog"
        aria-label="映射详情"
        className="map-drawer"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="map-bar">
          <h2>开发段评估</h2>
          <button autoFocus aria-label="关闭映射详情" onClick={close}>
            <X size={16} />
          </button>
        </div>
        <p className="mono">{id}</p>
        {!r ? (
          <Empty>{error || "正在读取评估"}</Empty>
        ) : (
          <>
            <div className="map-line">
              <button className="primary" onClick={() => go("coverage", { plan: r.plan })}>
                预览此配置
              </button>
              <button onClick={copy}>
                <Copy size={14} />
                复制 CLI 配置
              </button>
              <button
                onClick={() => {
                  mark(compare === id ? null : id);
                  close();
                }}
              >
                {compare === id ? "移除对照" : "设为对照"}
              </button>
            </div>
            <p>
              {r.context.market.symbol} · {r.context.market.interval} · {r.context.market.source} ·{" "}
              {utc(r.context.market.start)} UTC
            </p>
            <p>
              费率 {r.context.costs.fee_rate} · 滑点 {r.context.costs.slippage_bps} bps · 杠杆{" "}
              {r.context.costs.leverage}×
            </p>
            <p>{r.context.engine}</p>
            {r.folds.map((fold,i)=><SideStats key={i} data={fold.validation.isolated} />)}
            {r.canonical_evaluation_id && <p>规范 ID {r.canonical_evaluation_id}</p>}
            {!!r.aliases.length && (
              <details>
                <summary>旧 ID</summary>
                <pre>{fmt(r.aliases)}</pre>
              </details>
            )}
            {r.comparison && (
              <section>
                <h3>与 {short(compare)} 比较</h3>
                {r.comparison.same_strategy
                  ? "相同策略"
                  : r.comparison.same_family
                    ? "同家族，参数不同"
                    : "不同家族"}{" "}
                · 变化 {r.comparison.changed_rules.join(" / ") || "无"}
                <pre>{fmt({ 移除: r.comparison.removed, 新增: r.comparison.added })}</pre>
              </section>
            )}
            <table>
              <thead>
                <tr>
                  <th>验证折</th>
                  <th>净收益率</th>
                  <th>回撤</th>
                  <th>交易</th>
                </tr>
              </thead>
              <tbody>
                {r.folds.map(({ validation: v }, i) => (
                  <tr key={i}>
                    <td>{i + 1}</td>
                    <td>{pct(v.return_pct)}</td>
                    <td>{pct(v.max_drawdown_pct)}</td>
                    <td>{v.trades}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <h3>引用运行</h3>
            {!r.runs.length && <small>没有可关联的运行事件</small>}
            {r.runs.map((run) => (
              <div key={run.trial_id} className="map-line">
                <button onClick={() => go("runs", { id: run.run_id })}>
                  {run.study_id} · {short(run.run_id)} ↗
                </button>
                <button onClick={() => go("coverage", { study: run.study_id })}>
                  预览研究范围
                </button>
              </div>
            ))}
            <h3>相似信号 · 开发段</h3>
            {near.data?.recommendations.map((n) => (
              <button key={n.evaluation_id} onClick={() => open(n.evaluation_id)}>
                {short(n.strategy_id)} · {pct(n.signal_jaccard * 100)}
              </button>
            ))}
            {near.data?.truncated && <small>仅比较前 {near.data.scanned} 项</small>}
            {!near.data?.recommendations.length && (
              <small>{near.error || near.data?.reason || "没有可比较的同窗口信号"}</small>
            )}
            {r.graphs.map((g) => (
              <details key={g.root}>
                <summary>因子依赖 · {short(g.root)}</summary>
                {Object.entries(g.nodes).map(([k, n]) => (
                  <p key={k} title={k}>
                    {short(k)}　{n.op || n.indicator || fmt(n)}{" "}
                    {n.args && " ← " + n.args.map(short).join(", ")}
                  </p>
                ))}
              </details>
            ))}
            <details>
              <summary>完整规则与成本</summary>
              <pre>{fmt(r.plan)}</pre>
            </details>
            <details>
              <summary>原始分折报告</summary>
              <pre>{fmt(r.folds)}</pre>
            </details>
          </>
        )}
      </aside>
    </div>
  );
}

function Targets({ job, result, open, go }) {
  const [cell, focus] = useState(null);
  const [state, choose] = useState("gap");
  const [pages, move] = useState([]);
  const { data, error } = useRead(
    "/mapping/plans/" +
      job.id +
      "/items?" +
      query({ state, x: cell?.x, y: cell?.y, after: pages.at(-1), limit: 20 }),
  );
  const plan = job.config.plan;
  function select(value) {
    focus(value);
    choose(value ? "" : "gap");
    move([]);
  }
  function params(indices) {
    return (
      Object.entries(indices)
        .map(([name, i]) => {
          const v = plan.space[name][i];
          return (
            name +
            " " +
            (typeof v !== "object"
              ? v
              : v?.right?.period
                ? v.right.indicator + " " + v.right.period
                : "#" + i)
          );
        })
        .join(" · ") || "固定参数"
    );
  }
  return (
    <>
      <Metrics
        entries={[
          ["覆盖率", result.target ? pct(result.coverage * 100) : "无有效目标"],
          ["有效目标", result.target],
          ["已覆盖", result.mapped],
          ["待算", result.gaps],
          ["阻塞", result.blocked],
          ["受保护", result.protected],
        ]}
      />
      <div className="map-note">
        <strong>
          {result.market.symbol} · {result.market.interval} · {result.market.source} ·{" "}
          {result.market.synthetic ? "合成数据" : "市场数据"}
        </strong>
        　快照 {short(result.market.version)}　{result.windows} 个窗口　{result.raw} 个组合 →{" "}
        {result.unique} 个唯一评估
        <p>
          按预算最多新增 <b>{result.budget_cap}</b> 条，全部成功后仍待算 {result.remaining}{" "}
          条。仅信号约 {numberText(result.signature_bytes / 1024)} KiB，未计报告与索引。
        </p>
        {!!result.unreplayable && <p>已有 {result.unreplayable} 个评估当前不可回放。</p>}
        {!!result.unverified && <p>待核验历史检查点 {result.unverified} 个，已计入缺口。</p>}
        {Object.entries(result.reasons).map(([k, v]) => (
          <span key={k} className="map-tag">
            {reasons[k]} · {v}
          </span>
        ))}
        <div title={result.scope_id}>
          范围 {short(result.scope_id)} · 截至 {timeText(result.as_of_ms)}
        </div>
      </div>
      <FillLaunch {...{ job, result, go }} />
      <Matrix cells={result.cells} scope select={select} axes={result.axes} space={plan.space} />
      {result.cell_count > result.cells.length && (
        <small>
          网格展示前 {result.cells.length} / {result.cell_count} 格，完整结果见下表。
        </small>
      )}
      <section className="map-box">
        <div className="map-bar">
          <h2>目标清单</h2>
          {cell && (
            <button onClick={() => select(null)}>
              取消选格 <X size={12} />
            </button>
          )}
          <select
            value={state}
            aria-label="目标状态"
            onChange={(e) => {
              choose(e.target.value);
              move([]);
            }}
          >
            <option value="">全部状态</option>
            {Object.entries(label).map(([k, v]) => (
              <option key={k} value={k}>
                {v}
              </option>
            ))}
          </select>
          <div className="pager">
            <button
              aria-label="上一页"
              disabled={!pages.length}
              onClick={() => move(pages.slice(0, -1))}
            >
              <ChevronLeft size={15} />
            </button>
            {pages.length + 1}
            <button
              aria-label="下一页"
              disabled={!data?.next_after}
              onClick={() => move([...pages, data.next_after])}
            >
              <ChevronRight size={15} />
            </button>
          </div>
        </div>
        {error && <p role="alert">{error}</p>}
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>UTC 起点</th>
                <th>参数</th>
                <th>处置</th>
                <th>原因</th>
                <th>评估 ID</th>
              </tr>
            </thead>
            <tbody>
              {data?.items.map((t) => (
                <tr key={t.evaluation_id}>
                  <td>{utc(t.start_ms)}</td>
                  <td title={fmt(t.indices)}>{params(t.indices)}</td>
                  <td>{label[t.state]}</td>
                  <td>{reasons[t.reason] || (t.unverified ? "待核验" : "—")}</td>
                  <td title={t.evaluation_id}>
                    {t.state === "mapped" ? (
                      <button onClick={() => open(t.evaluation_id)}>
                        {short(t.evaluation_id)} ↗
                      </button>
                    ) : (
                      short(t.evaluation_id)
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {!data?.items.length && !error && <Empty>{data ? "此条件下没有目标" : "读取中…"}</Empty>}
      </section>
    </>
  );
}

function Preview({ jobs, cancel, versions, intent, open, notify, go }) {
  const pinned = intent?.job?.config;
  const plan = pinned?.plan || intent?.plan;
  const { start, stop, study: original, axes, ...saved } = pinned?.options || {};
  const studies = useRead("/research/searches?limit=1000");
  const [study, setStudy] = useState(intent?.study || "");
  const [text, setText] = useState(plan ? fmt(plan) : "");
  const [mode, setMode] = useState(plan ? "plan" : "study");
  const [options, setOptions] = useState({
    step_bars: 1,
    max_new: 1000,
    family_id: intent?.family_id,
    ...saved,
    from:
      (start ?? intent?.start) != null
        ? new Date(start ?? intent.start).toISOString().slice(0, 16)
        : undefined,
    to: stop != null ? new Date(stop).toISOString().slice(0, 16) : undefined,
  });
  const [ranges, edit] = useState("");
  const [submitting, busy] = useState(false);
  const [job, setJob] = useState(intent?.job || null);
  const [failure, fail] = useState("");
  const [axis, chart] = useState(axes?.join(",") || "");
  const history = jobs.filter((j) => j.kind === "preview");
  const running = active(job);
  const result = useRead(job?.status === "completed" ? "/jobs/" + job.id + "/result" : null);
  useEffect(() => {
    if (!running) return;
    const ctrl = new AbortController();
    let timer;
    async function poll() {
      try {
        const j = await api("/jobs/" + job.id, { signal: ctrl.signal });
        if (!ctrl.signal.aborted) {
          setJob(j);
          fail("");
        }
        if (!active(j)) return;
      } catch (e) {
        if (!ctrl.signal.aborted) fail(e.message);
      }
      if (!ctrl.signal.aborted) timer = setTimeout(poll, 500);
    }
    poll();
    return () => {
      ctrl.abort();
      clearTimeout(timer);
    };
  }, [job?.id, running]);
  async function submit(e) {
    e.preventDefault();
    busy(true);
    fail("");
    try {
      const body = mode === "plan" ? { plan: JSON.parse(text) } : { study };
      Object.assign(body, options);
      if (axis.trim()) body.axes = axis.split(",").map((k) => k.trim());
      if (ranges.trim()) body.ranges = JSON.parse(ranges);
      const task = await api("/mapping/plans", { method: "POST", body });
      setJob(task);
    } catch (err) {
      notify(err);
    } finally {
      busy(false);
    }
  }
  function field(name, caption, kind = "number") {
    return (
      <label>
        {caption}
        <input
          aria-label={caption}
          type={kind}
          value={options[name] ?? ""}
          min={kind === "number" ? (name === "step_bars" ? 1 : 0) : undefined}
          onChange={(e) =>
            setOptions({
              ...options,
              [name]: e.target.value
                ? kind === "number"
                  ? Number(e.target.value)
                  : e.target.value
                : undefined,
            })
          }
        />
      </label>
    );
  }
  return (
    <div className="scope-layout">
      <form className="scope-form map-box" onSubmit={submit}>
        <div className="map-bar">
          <h2>目标范围</h2>
          <small>仅预览 · 不执行回测</small>
        </div>
        <fieldset disabled={running || submitting}>
          <label>
            配置来源
            <select aria-label="配置来源" value={mode} onChange={(e) => setMode(e.target.value)}>
              <option value="study">已有研究 · 固定版本</option>
              <option value="plan">搜索计划 JSON</option>
            </select>
          </label>
          {mode === "study" ? (
            <label>
              研究 ID
              <input
                list="map-studies"
                required
                placeholder="输入或选择研究"
                aria-label="研究 ID"
                value={study}
                onChange={(e) => setStudy(e.target.value)}
              />
              <datalist id="map-studies">
                {studies.data?.map((s) => (
                  <option key={s.study_id} value={s.study_id} />
                ))}
              </datalist>
            </label>
          ) : (
            <>
              {!!versions.length && (
                <select
                  aria-label="载入保存的版本"
                  value=""
                  onChange={(e) => {
                    if (e.target.value !== "")
                      setText(fmt(versions[Number(e.target.value)].config));
                  }}
                >
                  <option value="">载入保存的版本</option>
                  {versions.map(({ config }, i) => (
                    <option key={i} value={i}>
                      {config.study_id} · V{versions.length - i}
                    </option>
                  ))}
                </select>
              )}
              <textarea
                aria-label="搜索计划 JSON"
                rows={8}
                value={text}
                onChange={(e) => setText(e.target.value)}
                required
                placeholder="粘贴 quant search plan 输出"
              />
            </>
          )}
          {options.family_id && (
            <button
              type="button"
              title={options.family_id}
              onClick={() => setOptions({ ...options, family_id: undefined })}
            >
              仅预览家族 {short(options.family_id)} <X size={12} />
            </button>
          )}
          {field("from", "首个起点 · UTC", "datetime-local")}
          {field("to", "起点上界 · 不含 · UTC", "datetime-local")}
          <small>留空使用原计划窗口。每个窗口保留独立的最终测试段。</small>
          <div className="scope-pair">
            {field("step_bars", "步长 / K 线")}
            {field("max_new", "新增预算")}
          </div>
          <label>
            热力图参数轴
            <input
              value={axis}
              onChange={(e) => chart(e.target.value)}
              placeholder="如 buy,sell · 默认时间 × 家族"
            />
          </label>
          <details>
            <summary>覆盖参数范围</summary>
            <small>填写 JSON，十进制步长，包含可达的上界。</small>
            <textarea
              rows={5}
              aria-label="参数范围"
              value={ranges}
              onChange={(e) => edit(e.target.value)}
              placeholder={'{"entry":{"start":5,"stop":20,"step":1}}'}
            />
          </details>
          <button className="primary wide">
            <Play size={14} />
            计算缺口
          </button>
        </fieldset>
        {running && (
          <button
            type="button"
            className="stop wide"
            disabled={job.status === "cancelling"}
            onClick={() => cancel(job)}
          >
            取消预览
          </button>
        )}
        {!!history.length && (
          <label>
            最近预览
            <select
              aria-label="最近预览"
              value={job?.id || ""}
              onChange={(e) => setJob(history.find((j) => j.id === e.target.value) || null)}
            >
              <option value="">选择历史结果</option>
              {history.map((j) => (
                <option key={j.id} value={j.id}>
                  {j.config.study_id} · {timeText(j.created_at)}
                </option>
              ))}
            </select>
          </label>
        )}
      </form>
      <div className="scope-result">
        {job && (
          <div className="map-bar map-box">
            <Badge status={job.status} />
            <b>{job.config.study_id}</b>
            <span>{job.message || statusNames[job.status]}</span>
            {running && job.progress && (
              <progress max={job.progress.total} value={job.progress.current} />
            )}
          </div>
        )}
        {(failure || result.error) && <p role="alert">{failure || result.error}</p>}
        {result.data ? (
          <Targets go={go} key={job.id} job={job} result={result.data} open={open} />
        ) : (
          <section className="scope-empty map-box">
            <Empty>
              {running
                ? "正在规范化策略并核对本地映射…"
                : !job
                  ? "选择研究或策略计划，检查已有结果、待算组合和保护区。"
                  : "可调整范围后重新预览"}
            </Empty>
          </section>
        )}
      </div>
    </div>
  );
}

export function Mapping(props) {
  const [key, open] = useState(null);
  useEffect(() => open(null), [props.intent]);
  const [compare, mark] = useState(null);
  return (
    <div className="atlas">
      {compare && (
        <div className="map-note">
          对照评估 {short(compare)} · 打开另一条记录查看差异{" "}
          <button onClick={() => mark(null)}>清除</button>
        </div>
      )}
      {props.view === "fills" ? (
        <Fills {...props} {...{ open, Matrix, Metrics }} />
      ) : props.view === "mapping" ? (
        <Catalog {...props} open={open} />
      ) : (
        <Preview key={JSON.stringify(props.intent)} {...props} open={open} />
      )}
      {key && (
        <Drawer
          key={key}
          id={key}
          close={() => open(null)}
          {...{ open, compare, mark }}
          {...props}
        />
      )}
    </div>
  );
}
