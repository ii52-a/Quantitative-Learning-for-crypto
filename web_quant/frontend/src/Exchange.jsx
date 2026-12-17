import React, { useEffect, useState } from "react";
import { ArrowRight, ChevronDown, Maximize2, Minimize2, Settings2 } from "lucide-react";
import { Klines, price, useCandles } from "./Market";
import { api, kindNames, numberText, statusNames, timeText } from "./api";

const timestamp = (ms) => new Date(ms).toISOString().slice(5, 16).replace("T", " ");
const tone = (bar) => (bar.close >= bar.open ? "positive" : "negative");

function Quote({ state, bars, go }) {
  const { market, catalog, select } = state;
  const last = bars.at(-1);
  const move = last && 100 * (last.close / last.open - 1);
  return (
    <div className="quote-strip">
      <div className="contract">
        <strong>
          {market.symbol} <ChevronDown size={15} />
        </strong>
        <small>
          {market.synthetic ? "合成行情" : "历史行情"} · {market.dataset || "离线预览"}
        </small>
        {catalog?.length ? (
          <select
            aria-label="切换合约数据集"
            value={market.dataset}
            onChange={(e) => select(e.target.value)}
          >
            {catalog.map((m) => (
              <option key={m.dataset} value={m.dataset}>
                {m.symbol} · {m.dataset} · {m.synthetic ? "合成" : m.source}
              </option>
            ))}
          </select>
        ) : (
          <button aria-label="管理行情" onClick={() => go("markets")} />
        )}
      </div>
      {last && (
        <>
          <div className={tone(last)}>
            <strong>{price(last.close)}</strong>
            <small>
              末根 {move >= 0 ? "+" : ""}
              {move.toFixed(2)}%
            </small>
          </div>
          <div>
            <small>最高 / {bars.length} 根</small>
            {price(Math.max(...bars.map((b) => b.high)))}
          </div>
          <div>
            <small>最低 / {bars.length} 根</small>
            {price(Math.min(...bars.map((b) => b.low)))}
          </div>
          <div>
            <small>成交量 / {bars.length} 根</small>
            {numberText(bars.reduce((v, b) => v + b.volume, 0))}
          </div>
          <div>
            <small>末根开盘 · UTC</small>
            {timestamp(last.open_time)}
          </div>
        </>
      )}
      <button className="bare push" onClick={() => go("markets")}>
        <Settings2 size={15} /> 数据管理
      </button>
    </div>
  );
}

function Tape({ bars, interval }) {
  const latest = bars.slice(-40).reverse();
  const max = Math.max(...latest.map((b) => b.volume)) || 1;
  const daily = ["1d", "3d", "1w", "1mo"].includes(interval);
  return (
    <div className="tape">
      <div className="desk-heading">
        近期 K 线 <small className="push">{interval} · UTC</small>
      </div>
      <div className="tape-line">
        <small>开盘时间</small>
        <small>收盘价</small>
        <small>成交量</small>
      </div>
      <div className="ticks">
        {latest.map((b) => (
          <div
            key={b.open_time}
            className={"tape-line " + tone(b)}
            title={timestamp(b.open_time) + " UTC"}
          >
            <i style={{ width: (100 * b.volume) / max + "%" }} />
            <time>
              {daily ? timestamp(b.open_time).slice(0, 5) : timestamp(b.open_time).slice(6)}
            </time>
            <span>{price(b.close)}</span>
            <span>{numberText(b.volume)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

function Ticket({ state, templates, planFor, openConfig, go }) {
  const { market, interval, pending } = state;
  const [preset, choose] = useState(0);
  const [method, setMethod] = useState("tpe");
  const [budget, setBudget] = useState(6);
  const count = preset === 2 ? 3 : 9;
  const rows = market.intervals[interval]?.rows;
  const enough = rows >= 2800;
  async function launch(event) {
    event.preventDefault();
    const values = new FormData(event.currentTarget);
    const single = event.nativeEvent.submitter?.value === "single";
    const snapshot = market.dataset ? market : await state.create();
    if (!snapshot) return;
    const plan = planFor(preset, { ...snapshot, base: interval });
    openConfig({
      ...plan,
      method,
      budget: Math.min(budget, count),
      costs: {
        leverage: Number(values.get("leverage")),
        fee_rate: Number(values.get("fee")) / 10000,
        slippage_bps: Number(values.get("slippage")),
      },
    }, single);
  }
  return (
    <form className="ticket" onSubmit={launch}>
      <div className="desk-heading">
        策略探索
        <button className="bare push" type="button" onClick={() => go("strategies")}>
          策略库 <ArrowRight size={14} />
        </button>
      </div>
      <div className="order-fields">
        <label>
          策略模板
          <select value={preset} onChange={(e) => choose(Number(e.target.value))}>
            {templates.map(([name], i) => (
              <option key={i} value={i}>
                {name}
              </option>
            ))}
          </select>
        </label>
        <div className="method-switch">
          {[
            ["grid", "网格"],
            ["random", "随机"],
            ["tpe", "TPE"],
          ].map(([key, label]) => (
            <button
              key={key}
              type="button"
              aria-pressed={method === key}
              onClick={() => setMethod(key)}
            >
              {label}
            </button>
          ))}
        </div>
        <label className="inline-value">
          候选预算
          <input
            type="number"
            min="1"
            max={count}
            required
            value={budget === "" ? "" : Math.min(budget, count)}
            onChange={(e) => setBudget(e.target.value)}
          />{" "}
          / {count}
        </label>
        <label className="inline-value">
          杠杆
          <input type="number" name="leverage" min="1" max="125" required defaultValue="1" />×
        </label>
        <label className="inline-value">
          单边手续费
          <input type="number" name="fee" step="any" min="0" max="9999" required defaultValue="4" />
          bps
        </label>
        <label className="inline-value">
          滑点
          <input
            type="number"
            name="slippage"
            step="any"
            min="0"
            max="9999"
            required
            defaultValue="2"
          />
          bps
        </label>
        <div className="line">
          <small>
            {market.symbol} · {interval}
          </small>
          <small className="push">{rows == null ? "离线预览" : numberText(rows, 0) + " 根"}</small>
        </div>
        {market.dataset && !enough && (
          <small>默认窗口需 2,800 根，请在编辑器缩短样本或切换周期。</small>
        )}
        <button
          disabled={pending || !interval || !state.catalog || !!state.failure}
          className="primary"
        >
          {market.dataset ? "打开规则编辑器" : "创建合成快照并编辑"}
        </button>
        <button
          type="submit"
          value="single"
          disabled={pending || !interval || !state.catalog || !!state.failure}
        >
          载入单组回测
        </button>
      </div>
    </form>
  );
}

function Activity({ jobs, go, openStudy }) {
  const [tab, setTab] = useState("search");
  const [rows, setRows] = useState([]);
  const [error, fail] = useState("");
  useEffect(() => {
    if (tab !== "search") return;
    const ctrl = new AbortController();
    let timer;
    async function load() {
      try {
        const page = await api("/records?scope=search&limit=12", { signal: ctrl.signal });
        setRows(page.items);
        fail("");
      } catch (e) {
        if (!ctrl.signal.aborted) fail(e.message);
      } finally {
        if (!ctrl.signal.aborted) timer = setTimeout(load, 8000);
      }
    }
    load();
    return () => {
      ctrl.abort();
      clearTimeout(timer);
    };
  }, [tab]);
  const search = tab === "search";
  const items = search ? rows : jobs.slice(0, 12);
  return (
    <section className="order-log">
      <div className="desk-heading">
        <button aria-pressed={search} onClick={() => setTab("search")}>
          近期研究
        </button>
        <button aria-pressed={!search} onClick={() => setTab("jobs")}>
          后台任务
        </button>
        <button className="bare push" onClick={() => go("runs")}>Agent 运行</button>
        <button className="bare" onClick={() => go(search ? "records" : "jobs")}>
          全部记录 <ArrowRight size={14} />
        </button>
      </div>
      {search && error && <p className="note negative">{error}</p>}
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              {["时间", "标识", "标的 / 周期", "来源", "方法", "完成 / 预算", "状态", "操作"].map(
                (k) => (
                  <th key={k}>{k}</th>
                ),
              )}
            </tr>
          </thead>
          <tbody>
            {items.map((s) => (
              <tr key={s.id}>
                <td>{timeText(s.time || s.created_at)}</td>
                <td>{s.study_id || s.config?.study_id || s.id.slice(0, 10)}</td>
                <td>
                  {s.symbol || s.config?.symbol || s.config?.market?.dataset || "—"}{" "}
                  {s.interval || s.config?.interval || s.config?.market?.interval}
                </td>
                <td>{search ? s.channel.toUpperCase() + " · " + s.origin : "WEB"}</td>
                <td>{search ? s.method.toUpperCase() : kindNames[s.kind]}</td>
                <td>{s.progress ? s.progress.current + " / " + s.progress.total : "—"}</td>
                <td>{statusNames[s.status] || s.status}</td>
                <td>
                  <button
                    className="bare"
                    onClick={() => (search ? openStudy(s.study_id) : go("jobs"))}
                  >
                    {search ? "查看研究" : "任务列表"}
                  </button>
                  {search && <button className="bare" onClick={() => go("runs", { study: s.study_id })}>运行轨迹</button>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!items.length && !(search && error) && (
        <div className="note">{search ? "暂无研究记录" : "暂无后台任务"}</div>
      )}
    </section>
  );
}

export function Exchange(props) {
  const { state, go } = props;
  const data = useCandles(state);
  const bars = state.failure ? [] : data?.bars || [];
  const [wide, setWide] = useState(false);
  useEffect(() => {
    const close = (e) => {
      if (e.key === "Escape") setWide(false);
    };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, []);
  return (
    <div className="exchange">
      <Quote state={state} bars={bars} go={go} />
      <div className="trading-grid">
        <div className={"price-chart" + (wide ? " fullscreen-chart" : "")}>
          <div className="desk-heading">
            <strong>K 线</strong>
            <div className="periods">
              {state.intervals.map((k) => (
                <button key={k} aria-pressed={state.interval === k} onClick={() => state.change(k)}>
                  {k}
                </button>
              ))}
            </div>
            <button
              className="bare push"
              aria-label={wide ? "退出全屏" : "展开图表"}
              onClick={() => setWide(!wide)}
            >
              {wide ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
            </button>
          </div>
          {bars.length ? (
            <Klines key={data.params} bars={bars} height="100%" />
          ) : (
            <div className="chart-wait">
              {state.failure ||
                data?.error ||
                (data || !state.interval ? "无可用 K 线" : "加载行情…")}
            </div>
          )}
        </div>
        <Tape bars={bars} interval={state.interval} />
        <Ticket {...props} />
      </div>
      <Activity {...props} />
    </div>
  );
}
