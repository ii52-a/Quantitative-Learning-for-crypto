import { ContractSettings, contract } from "./ContractSettings";
import React, { useState, useEffect } from "react";
import { Clock3, ArrowRight, Archive, ShieldCheck, RefreshCw, Plus } from "lucide-react";
import { api, numberText as num, statusNames } from "./api";
import { Klines } from "./Market";
function Field({ label, children }) {
  return (
    <label className="field">
      <span>{label}</span>
      {React.cloneElement(children, { "aria-label": label })}
    </label>
  );
}

const labels = {
  timer: "到时观察",
  start: "会话开始",
  entry: "建仓 / 加仓",
  reduce: "减仓",
  stop: "止损",
  take: "止盈",
  fill: "成交",
  end: "期末结算",
  alert: "价格提醒",
  ambiguous: "路径存在歧义",
  funding: "资金费",
  liquidation: "强平",
  rejected: "拒单",
  pause: "暂停",
  resume: "继续",
  handover: "交接",
  budget: "预算用尽",
  ...statusNames,
};
const utc = (t) => new Date(t).toISOString().slice(0, 16);
const stamp = (t) => utc(t).replace("T", " ");
const role = { model: "Agent", human: "手动", script: "脚本" };
const key = () => crypto.randomUUID();
const local = "ql.simulation";
const base = "/simulations/";
function Setup({ markets, submit, busy, go }) {
  const sources = (markets.catalog || []).filter(
    (m) => m.base === "1m" && m.intervals["1m"].rows > 300,
  );
  const [error, setError] = useState("");
  const [choice, select] = useState("");
  const m = sources.find((x) => x.dataset === choice) || sources[0];
  if (!m)
    return (
      <div className="panel sim-box">
        <h2>准备 1 分钟行情</h2>
        <p>请在行情中心导入含 300 根预热的完整分钟线，或创建合成示例。</p>
        <button onClick={() => go("markets")}>
          行情中心 <ArrowRight size={14} />
        </button>
      </div>
    );
  const span = m.intervals["1m"];
  async function create(e) {
    e.preventDefault();
    const form = Object.fromEntries(new FormData(e.currentTarget));
    for (const key of ["settlements", "tick", "step", "min_notional"]) delete form[key];
    try {
      setError("");
      Object.assign(form, await contract(e.currentTarget));
    } catch (err) {
      setError(err.message);
      return;
    }
    submit("/simulations", {
      dataset: m.dataset,
      version: m.version,
      ...form,
      start: form.start + "Z",
      end: form.end + "Z",
      window: 100,
    });
  }
  return (
    <form key={m.version} onSubmit={create} className="panel sim-box stack">
      <div className="line wrap">
        <Clock3 size={18} />
        <h2>新建历史模拟</h2>
        <span className="muted">固定快照 · 逐仓双向 · 1m 撮合</span>
      </div>
      <div className="sim-fields">
        <Field label="模拟数据集">
          <select value={m.dataset} onChange={(e) => select(e.target.value)}>
            {sources.map((x) => (
              <option key={x.dataset} value={x.dataset}>
                {x.dataset} · {x.symbol} · {x.synthetic ? "合成" : x.source}
              </option>
            ))}
          </select>
        </Field>
        <Field label="开始 UTC">
          <input
            type="datetime-local"
            name="start"
            required
            defaultValue={utc(span.first + 300 * 60000)}
          />
        </Field>
        <Field label="结束 UTC（不含）">
          <input type="datetime-local" name="end" required defaultValue={utc(span.last + 60000)} />
        </Field>
        {Object.entries({
          initial: ["初始资金 USDT", 1000],
          max_leverage: ["杠杆上限", 10],
          max_notional: ["最大名义金额 USDT", 10000],
          max_drawdown: ["回撤上限（比例）", 0.5],
          max_loss: ["亏损上限（比例）", 0.5],
          max_margin: ["保证金上限（比例）", 1],
          maker: ["挂单费率", 0.0002],
          taker: ["吃单费率", 0.0004],
          slippage_bps: ["滑点 bps", 2],
          funding_rate: ["每 8 小时固定资金费率", 0],
        }).map(([name, [label, value]]) => (
          <Field key={name} label={label}>
            <input name={name} type="number" required step="any" defaultValue={value} />
          </Field>
        ))}
      </div>
      <ContractSettings />
      {error && <p role="alert">{error}</p>}
      <div className="muted">
        预热 300 根 · 版本 {m.version.slice(0, 16)} ·
        模拟交易使用成交价近似标记价格，不连接交易账户。
      </div>
      <button className="primary" disabled={busy}>
        创建模拟会话
      </button>
    </form>
  );
}

function Ticket({ s, submit, busy }) {
  const [op, set] = useState("observe");
  const trade = ["buy", "sell", "replace"].includes(op);
  function step(e) {
    e.preventDefault();
    const f = Object.fromEntries(new FormData(e.currentTarget));
    const protection = { stop: +f.stop || null, take: +f.take || null };
    const order = {
      op: "order",
      side: f.side || op,
      limit: +f.limit || null,
      qty: +f.qty,
      post_only: !!f.post,
      reduce_only: !!f.reduce,
      ...protection,
    };
    const actions = [];
    if (+f.leverage !== s.leverage) actions.push({ op: "leverage", value: +f.leverage });
    if (op === "replace") actions.push({ op, id: +f.id, order });
    else if (op === "reverse") actions.push({op, qty:+f.qty});
    else if (trade) actions.push(order);
    else if (op === "protect") actions.push({ op, ...protection });
    else if (op === "cancel") actions.push({ op, id: +f.id });
    else if (op === "alert") actions.push({ op, price: +f.price });
    submit(base + s.id + "/step", {
      round: s.round,
      key: key(),
      actor: "human",
      minutes: +f.minutes,
      interval: +f.interval,
      window: +f.window,
      reason: f.reason,
      risk: f.risk,
      actions,
    });
  }
  return (
    <form onSubmit={step} className="panel sim-box sim-ticket">
      <div className="line">
        <h2>下一轮决策</h2>
        <span className="muted push">第 {s.round + 1} 轮</span>
      </div>
      <div className="line">
        {[
          ["observe", "观察"],
          ["buy", "买入"],
          ["sell", "卖出"],
        ].map(([id, title]) => (
          <button
            type="button"
            key={id}
            aria-pressed={op === id}
            className={"sim-" + id}
            onClick={() => set(id)}
          >
            {title}
          </button>
        ))}
      </div>
      <div className="sim-fields">
        <Field label="操作">
          <select value={op} onChange={(e) => set(e.target.value)}>
            <option value="observe">观察 / 调杠杆</option>
            <option value="buy">买入</option>
            <option value="sell">卖出</option>
            <option disabled={!s.qty} value="protect">
              修改保护单
            </option>
            <option disabled={!s.qty || s.orders.some(o=>o.op==="order")} value="reverse">市价反手</option>
            <option value="alert">价格提醒</option>
            <option disabled={!s.orders.length} value="cancel">
              撤单
            </option>
            <option value="replace" disabled={!s.orders.length}>
              改单
            </option>
          </select>
        </Field>
        <Field label="逐仓杠杆">
          <input
            name="leverage"
            type="number"
            min="1"
            max={s.config.max_leverage}
            defaultValue={s.leverage}
            required
          />
        </Field>
        {["cancel", "replace"].includes(op) && (
          <Field label="在途订单">
            <select name="id">
              {s.orders.map((o) => (
                <option key={o.id} value={o.id}>
                  #{o.id} · {o.limit || o.price}
                </option>
              ))}
            </select>
          </Field>
        )}
        {op === "replace" && (
          <Field label="方向">
            <select name="side">
              <option value="buy">买入</option>
              <option value="sell">卖出</option>
            </select>
          </Field>
        )}
        {op === "alert" && (
          <Field label="提醒价">
            <input name="price" required type="number" step="any" />
          </Field>
        )}
        {op==="reverse" && <Field label="平仓后反向开仓数量">
          <input name="qty" required type="number" min="0.00000001" step="any" />
        </Field>}
        {trade && (
          <>
            <Field label="数量（基础币）">
              <input name="qty" required type="number" min="0.00000001" step="any" />
            </Field>
            <Field label="限价">
              <input name="limit" type="number" placeholder="留空用市价" step="any" />
            </Field>
            <label>
              <input type="checkbox" name="post" /> 只挂单
            </label>
            <label>
              <input type="checkbox" name="reduce" /> 只减仓
            </label>
          </>
        )}
        {(trade || op === "protect") && (
          <>
            {["stop", "take"].map((id, i) => (
              <Field key={id} label={i ? "止盈价" : "止损价"}>
                <input
                  name={id}
                  type="number"
                  step="any"
                  placeholder="不设置"
                  defaultValue={op === "protect" ? s[id] || "" : ""}
                />
              </Field>
            ))}
          </>
        )}
        <Field label="推进分钟">
          <input type="number" name="minutes" min="1" max="525600" required defaultValue="60" />
        </Field>
        <Field label="观察周期">
          <select name="interval" defaultValue={s.interval}>
            {[1, 3, 5, 15, 30, 60, 240].map((n) => (
              <option key={n} value={n}>
                {n} 分钟
              </option>
            ))}
          </select>
        </Field>
        <Field label="可见根数">
          <input type="number" name="window" min="2" max="500" defaultValue={s.window} required />
        </Field>
      </div>
      <Field label="决策依据">
        <input name="reason" required maxLength={600} placeholder="记录当下可见信号" />
      </Field>
      <Field label="风险判断">
        <input name="risk" required maxLength={600} placeholder="记录持仓和退出条件" />
      </Field>
      <button disabled={busy} className="primary">
        提交并推进 <ArrowRight size={15} />
      </button>
      <small>成交、提醒或风险事件会提前停止推进。</small>
    </form>
  );
}
function receipt(e) {
  return [
    labels[e.event] || e.event,
    e.id ? "#" + e.id : "",
    labels[e.reason] || e.reason,
    e.qty && (e.qty > 0 ? "买 " : "卖 ") + Math.abs(e.qty),
    e.price && "@ " + num(e.price),
    e.role,
    e.fee != null && "费用 " + num(e.fee, 4),
    e.cost != null && num(e.cost, 4),
    e.path,
  ]
    .filter(Boolean)
    .join(" · ");
}
export function Simulation({ intent, markets, go, notify }) {
  const [id, select] = useState(intent?.id || localStorage.getItem(local) || "");
  const [s, load] = useState(null),
    [busy, lock] = useState(false),
    [turns, list] = useState([]),
    [old, review] = useState(null),
    [before, page] = useState(null),
    [note, show] = useState("");
  const [audit, setAudit] = useState(null);
  const [refresh, ping] = useState(0);
  useEffect(() => {
    if (!id) return;
    const ctrl = new AbortController();
    let timer;
    async function sync() {
      try {
        const current = await api(base + id, { signal: ctrl.signal });
        const log = await api(
          base + id + "/history?limit=10" + (before ? "&before=" + before : ""),
          { signal: ctrl.signal },
        );
        if (ctrl.signal.aborted) return;
        load((prev) => (prev?.id === id && prev.round >= current.round ? prev : current));
        list(log);
        if (["active", "paused"].includes(current.status)) timer = setTimeout(sync, 3000);
      } catch (e) {
        if (!ctrl.signal.aborted) notify(e);
      }
    }
    sync();
    return () => {
      ctrl.abort();
      clearTimeout(timer);
    };
  }, [id, before, refresh]);
  function choose(next) {
    select(next);
    localStorage.setItem(local, next);
    load(null);
    list([]);
    review(null);
    page(null);
    show("");
  }
  async function submit(path, body) {
    if (busy) return;
    setAudit(null);
    lock(true);
    show("");
    try {
      const result = await api(path, { method: "POST", body, timeoutMs: 120000 });
      if (path.endsWith("/audit")) setAudit(result);
      else if (path.endsWith("/replay")) show("账本校验一致 · " + result.checksum.slice(0, 16));
      else if (path === "/records/reports") go("reports");
      else {
        if (id !== result.id) choose(result.id);
        load(result);
        page(null);
        review(null);
      }
    } catch (e) {
      notify(e);
    } finally {
      lock(false);
      ping((v) => v + 1);
    }
  }
  function control(action) {
    if (action === "cancel" && !confirm("按当前已处理价格结束并结算模拟仓位？")) return;
    submit(base + id + "/control", {
      action,
      round: s.round,
      key: key(),
      actor: "human",
      reason: "手动控制 · " + action,
      risk: "核对当前风险",
      ...(action === "handover" ? { owner: s.owner === "human" ? "model" : "human" } : {}),
    });
  }
  const state = old || s;
  const running = s && ["active", "paused"].includes(s.status);
  const canAct = !old && s?.status === "active" && s.owner === "human";
  return (
    <div className="sim stack">
      <div className="line wrap">
        <button disabled={busy} onClick={() => go("records", { scope: "simulation" })}>
          历史会话
        </button>
        {id && (
          <button disabled={busy} onClick={() => choose("")}>
            <Plus size={15} />
            新建模拟
          </button>
        )}
        {s && (
          <>
            <code title={id}>{id.slice(0, 10)}</code>
            <button className="push" disabled={busy} onClick={() => submit(base + id + "/replay")}>
              <ShieldCheck size={15} />
              校验回放
            </button>
            <button disabled={busy} onClick={() => submit(base + id + "/audit")}>经验审计</button>
            <button
              disabled={busy}
              onClick={() => submit("/records/reports", { kind: "simulation", identifier: id })}
            >
              <Archive size={15} />
              归档报告
            </button>
          </>
        )}
      </div>
      {audit?.session === id && audit.as_of === s?.clock && (
        <details open className="panel sim-box">
          <summary>回放一致 · 可用经验 {audit.eligible} / {audit.studies.length}</summary>
          <p>区间重叠 {audit.overlaps.length} · 未知来源 {audit.unknown_sources.length} ·
            {audit.blockers.map(k => ({synthetic:"合成行情",overlap:"样本复用",incomplete:"尚未结束",unknown_source:"来源待核对"})[k]).join("、") || "无阻断项"}
          </p>
          <details><summary>核对样本与引用明细</summary>
            <pre style={{whiteSpace:"pre-wrap", overflowWrap:"anywhere"}}>{JSON.stringify(audit,null,2)}</pre>
          </details>
        </details>
      )}
      {note && (
        <div role="status" className="positive">
          {note}
        </div>
      )}
      {!id && <Setup markets={markets} submit={submit} busy={busy} go={go} />}
      {state && (
        <>
          <section className="panel sim-box">
            <div className="line wrap">
              <strong>{s.symbol}</strong>
              <span className={s.synthetic ? "negative" : "muted"}>
                {s.synthetic ? "合成行情" : s.source} · 1m 撮合
              </span>
              <span className="sim-chip">
                {old ? "复盘" : labels[state.status]} · {role[state.owner]}
              </span>
              <span className="push">{stamp(state.clock)} UTC</span>
              {old ? (
                <button onClick={() => review(null)}>返回当前轮</button>
              ) : (
                running && (
                  <>
                    <button disabled={busy} onClick={() => control("handover")}>
                      {s.owner === "human" ? "交给 Agent" : "手动接管"}
                    </button>
                    <button
                      disabled={busy}
                      onClick={() => control(s.status === "active" ? "pause" : "resume")}
                    >
                      {s.status === "active" ? "暂停" : "恢复"}
                    </button>
                    <button disabled={busy} onClick={() => control("cancel")}>
                      结束模拟
                    </button>
                  </>
                )
              )}
            </div>
            <div className="sim-stats">
              {[
                ["最新价格", num(state.price)],
                ["权益 USDT", num(state.account.equity)],
                ["可用保证金", num(state.account.available)],
                ["剩余风险额度", num(state.account.risk_remaining)],
                ["净持仓", num(state.qty, 4)],
                ["最大回撤", num(state.metrics.max_drawdown_pct) + "%"],
              ].map(([title, value]) => (
                <div key={title}>
                  <small>{title}</small>
                  <strong>{value}</strong>
                </div>
              ))}
            </div>
          </section>
          <div className="sim-layout">
            <div className="stack">
              <section className="panel sim-box">
                <div className="line wrap">
                  <h2>已收盘行情</h2>
                  <small>
                    {state.interval}m · {state.bars.length} 根
                  </small>
                  <span className="push sim-chip">
                    第 {state.round} 轮 · {labels[state.wake] || state.wake}
                  </span>
                </div>
                {state.bars.length ? (
                  <Klines bars={state.bars} height={300} />
                ) : (
                  <p>当前可见区间内尚无完整 K 线</p>
                )}
                <div className="line wrap">
                  <span>逐仓 {state.leverage}×</span>
                  <span>均价 {state.entry || "—"}</span>
                  <span>止损 {state.stop || "—"}</span>
                  <span>止盈 {state.take || "—"}</span>
                  <span>冻结 {num(state.account.reserved)}</span>
                </div>
                {state.orders.map((o) => (
                  <div key={o.id} className="sim-receipt">
                    #{o.id} · {o.op === "alert" ? "价格提醒" : o.side === "buy" ? "买入" : "卖出"}{" "}
                    {o.qty} @ {o.limit || o.price}
                  </div>
                ))}
                {state.events.map((e, i) => (
                  <div key={i} className="sim-receipt">
                    {receipt(e)}
                  </div>
                ))}
              </section>
            </div>
            {canAct ? (
              <Ticket key={s.round} s={s} submit={submit} busy={busy} />
            ) : (
              <section className="panel sim-box sim-summary">
                <h2>{old ? "历史轮次 · 只读" : labels[s.status]}</h2>
                <p>
                  {running && !old && s.owner === "model"
                    ? "等待外部 Agent 通过 CLI 提交决策。交接不会自动调用模型。"
                    : s.config.engine}
                </p>
                <code>{id}</code>
                {Object.entries({
                  "净盈亏 USDT": state.summary.net_pnl,
                  "净收益率 %": state.summary.return_pct,
                  "最大回撤 %": state.summary.max_drawdown_pct,
                  "手续费 USDT": state.summary.fees,
                  挂单费用: state.metrics.maker,
                  吃单费用: state.metrics.taker,
                  资金费: state.metrics.funding,
                  滑点成本: state.metrics.slippage,
                  成交笔数: state.metrics.fills,
                }).map(([k, v]) => (
                  <div key={k} className="line">
                    {k}
                    <strong className="push">{num(v)}</strong>
                  </div>
                ))}
              </section>
            )}
          </div>
          <section className="panel sim-box">
            <div className="line wrap">
              <h2>决策时间线</h2>
              <small>按轮次回看当时可见的行情和回执</small>
              <button
                className="push"
                onClick={() => {
                  page(null);
                  review(null);
                  ping((x) => x + 1);
                }}
              >
                <RefreshCw size={14} />
                最新
              </button>
            </div>
            {turns.map(({ state: t, request: r }) => (
              <button
                className="sim-turn"
                key={t.round}
                aria-pressed={old?.round === t.round}
                onClick={() => review(t)}
              >
                <span>
                  #{t.round} · {stamp(t.clock)}
                </span>
                <span>
                  {r?.reason || "初始化"}
                  <small>{r?.risk}</small>
                </span>
                <span>
                  {labels[t.wake] || t.wake} · {num(t.account.equity)}
                </span>
              </button>
            ))}
            {turns.at(-1)?.state.round > 0 && (
              <button onClick={() => page(turns.at(-1).state.round)}>更早轮次</button>
            )}
          </section>
        </>
      )}
    </div>
  );
}
