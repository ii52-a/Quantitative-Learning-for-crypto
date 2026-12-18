import React, { useEffect, useState } from "react";
import { api, numberText as num, timeText } from "./api";
import { modes } from "./Direction";

const base = "/research/versions";
const post = (url, body) =>
  api(url, { method: "POST", body, timeoutMs: 120000 });
const labels = {
  fast: "快线",
  slow: "慢线",
  signal: "信号线",
  stop: "止损",
  take: "止盈",
  trail: "移动止损",
  breakeven: "保本触发",
  hold: "最长持仓",
  cooldown: "平仓冷却",
  entry: "入场周期",
  exit: "离场周期",
  period: "周期",
  lower: "低位",
  upper: "高位",
  atr_period: "ATR 周期",
  buy: "上穿阈值",
  sell: "下穿阈值",
};
const day = (ms) => new Date(ms).toISOString().slice(0, 16).replace("T", " ");
function period(m) {
  return day(m.start) + " – " + day(m.test_start) + " UTC（不含结束）";
}
function TestHistory({ tests, full = false }) {
  if (!tests.length) return <span>× 未测试</span>;
  const label = (t) => (
    <span key={t.session}>
      {day(t.start)} – {day(t.end)} UTC ·{" "}
      {t.status === "completed"
        ? num(t.return_pct) + "%"
        : t.status === "failed"
          ? "失败"
          : "已取消"}
      {t.overlap ? " · 区间重叠" : ""}
    </span>
  );
  const recent = tests.find((t) => t.status === "completed");
  if (full)
    return (
      <details>
        <summary>测试期模拟历史 · {tests.length}</summary>
        {tests.map((t) => (
          <p key={t.session}>{label(t)}</p>
        ))}
      </details>
    );
  return (
    <>
      {recent && label(recent)}
      {tests[0] !== recent && label(tests[0])}
    </>
  );
}
export function SaveCandidate({ row, go }) {
  const [open, toggle] = useState(false),
    [busy, wait] = useState(false),
    [error, fail] = useState("");
  const [name, rename] = useState(row.study_id),
    [note, edit] = useState("");
  const [key] = useState(
    () => crypto.randomUUID?.() || Date.now() + "-" + Math.random(),
  );
  async function save(e) {
    e.preventDefault();
    wait(true);
    try {
      const v = await post(base, {
        request_key: key,
        study_id: row.study_id,
        trial_id: row.trial_id,
        name,
        note,
      });
      go("saved", { version: v.id });
    } catch (e) {
      fail(e.message);
    } finally {
      wait(false);
    }
  }
  return open ? (
    <form className="save-candidate" onSubmit={save}>
      <strong>保存当前候选 · {row.trial_id.slice(0, 8)}</strong>
      <label>
        策略名称
        <input
          required
          maxLength={100}
          value={name}
          onChange={(e) => rename(e.target.value)}
        />
      </label>
      <label>
        备注
        <input
          maxLength={1000}
          value={note}
          onChange={(e) => edit(e.target.value)}
        />
      </label>
      <button disabled={busy} className="push">
        确认保存
      </button>
      <button type="button" onClick={() => toggle(false)}>
        取消
      </button>
      {error && <span role="alert">{error}</span>}
    </form>
  ) : (
    <button className="push" onClick={() => toggle(true)}>
      保存策略
    </button>
  );
}

function Detail({ item, go, refresh }) {
  const [ranges, change] = useState({}),
    [preview, show] = useState(null),
    [busy, wait] = useState(false),
    [error, fail] = useState(""),
    [result, set] = useState(null);
  const url = base + "/" + item.id;
  async function run(fn) {
    fail("");
    wait(true);
    try {
      await fn();
    } catch (e) {
      fail(e.message);
    } finally {
      wait(false);
    }
  }
  const edit = (next) => {
    change(next);
    show(null);
  };
  const replay = (force) =>
    run(async () => {
      set(null);
      try {
        set(await post(url + "/backtest?force=" + force));
      } finally {
        await refresh(item.id);
      }
    });
  const risk = item.plan.costs.risk;
  return (
    <section className="saved-detail">
      <div className="quick-line">
        <h2>
          {item.name} · v{item.revision}
        </h2>
        <span className="chip">
          {modes[item.rules.direction]} ·{" "}
          {item.market.synthetic ? "合成行情" : item.market.source}
        </span>
      </div>
      <p>
        {item.note} · {item.origin} / {item.channel} ·{" "}
        {timeText(item.created_at)}
      </p>
      <p>
        研究 {item.study_id} · 候选 {item.trial_id} · 版本 {item.id}
      </p>
      {item.parent && (
        <p>
          父版本 {item.parent} ·{" "}
          {Object.entries(item.changes)
            .map(([k, [a, b]]) => (labels[k] || k) + " " + a + " → " + b)
            .join(" · ") || "参数未变"}
        </p>
      )}
      <p>
        分配 {num(risk.allocation * 100)}% · 杠杆 {item.plan.costs.leverage}× ·
        单边费率 {num(item.plan.costs.fee_rate * 100, 4)}% · 滑点{" "}
        {item.plan.costs.slippage_bps} bps
      </p>
      {item.validation.map((f, i) => (
        <p key={i}>
          验证 {i + 1} · 收益 {num(f.return_pct)}% · 最大回撤{" "}
          {num(f.max_drawdown_pct)}% · {f.trades} 笔 · 费用 {num(f.fees, 4)}{" "}
          USDT
        </p>
      ))}
      <TestHistory tests={item.tests} full />
      <p>学习区间结果不代表独立测试表现。</p>
      <details>
        <summary>独立模拟默认值对照 · 当前策略 → 模拟默认</summary>
        {Object.entries(item.simulation_defaults).map(([k, [a, b]]) => (
          <p key={k}>
            {
              {
                max_loss: "亏损上限",
                max_drawdown: "回撤上限",
                max_notional: "名义金额上限",
              }[k]
            }
            　
            {[a, b]
              .map((v) =>
                k === "max_notional" ? num(v) + " USDT" : num(v * 100) + "%",
              )
              .join(" → ")}
          </p>
        ))}
        <small>仅供核对，未修改策略或启动模拟。</small>
      </details>
      <details>
        <summary>固定参数、规则与计算指纹</summary>
        <pre>
          {JSON.stringify(
            {
              params: item.params,
              rules: item.rules,
              costs: item.plan.costs,
              market: item.market,
              engine: item.engine,
              fingerprint: item.fingerprint,
            },
            null,
            2,
          )}
        </pre>
      </details>
      <div className="quick-actions">
        <button disabled={busy} onClick={() => replay(false)}>
          单独回测 · 复用
        </button>
        <button disabled={busy} onClick={() => replay(true)}>
          强制复算
        </button>
        <button
          disabled={busy}
          onClick={() =>
            run(async () =>
              go("reports", { report: await post(url + "/archive") }),
            )
          }
        >
          导出版本报告
        </button>
      </div>
      {result && (
        <p role="status">
          {result.reused ? "已复用保存结果" : "复算一致"} ·{" "}
          {result.folds.length} 折
        </p>
      )}
      <details>
        <summary>回测记录 · {item.executions.length}</summary>
        {item.executions.map((e) => (
          <p key={e.id}>
            {timeText(e.time)} · {e.reused ? "复用" : "复算"} ·{" "}
            {e.error || "完成"}
          </p>
        ))}
      </details>
      <details>
        <summary>继续调参</summary>
        <p>
          勾选需要解锁的参数。行情、方向、费用、学习窗口和其余参数固定。按网格遍历有效组合。
        </p>
        {Object.entries(item.adjustable).map(([k, v]) => {
          const unit =
            ["take", "stop"].includes(k) && item.rules.protection?.atr_period
              ? "× ATR"
              : ["stop", "take", "trail", "breakeven"].includes(k)
                ? "%"
                : "";
          const title = labels[k] || k;
          return (
            <div className="unlock" key={k}>
              <label>
                <input
                  type="checkbox"
                  aria-label={"解锁" + title}
                  checked={!!ranges[k]}
                  onChange={(e) => {
                    const next = { ...ranges };
                    if (e.target.checked)
                      next[k] = { start: v, stop: v, step: unit ? 0.1 : 1 };
                    else delete next[k];
                    edit(next);
                  }}
                />{" "}
                {title} · {v} {unit}
              </label>
              {ranges[k] &&
                ["start", "stop", "step"].map((field, i) => (
                  <label key={field}>
                    {["最小", "最大", "步长"][i]}
                    <input
                      type="number"
                      aria-label={"微调" + title + ["最小", "最大", "步长"][i]}
                      step="any"
                      value={ranges[k][field]}
                      onChange={(e) =>
                        edit({
                          ...ranges,
                          [k]: { ...ranges[k], [field]: e.target.value },
                        })
                      }
                    />
                  </label>
                ))}
            </div>
          );
        })}
        <div className="quick-actions">
          <button
            disabled={busy || !Object.keys(ranges).length}
            onClick={() =>
              run(async () =>
                show(
                  await post(url + "/tune", {
                    study_id: "tune-" + Date.now(),
                    ranges,
                  }),
                ),
              )
            }
          >
            预览微调
          </button>
          {preview && (
            <button
              className="push"
              disabled={busy}
              onClick={() =>
                run(async () => {
                  const job = await post("/research/searches", preview.plan);
                  sessionStorage.setItem("quick.study", preview.plan.study_id);
                  go("home", { job });
                })
              }
            >
              开始微调 · {preview.valid} 组
            </button>
          )}
        </div>
      </details>
      {busy && <p>正在处理…</p>}
      {error && <p role="alert">{error}</p>}
    </section>
  );
}

export function SavedStrategies({ go, initial, open, versions }) {
  const [page, list] = useState({ items: [], total: 0 }),
    [offset, move] = useState(0),
    [item, select] = useState(null),
    [error, fail] = useState(""),
    [drafts, update] = useState([]),
    [message, say] = useState("");
  const load = async (id) => {
    fail("");
    try {
      select(await api(base + "/" + id));
    } catch (e) {
      fail(e.message);
    }
  };
  useEffect(() => {
    if (initial) load(initial);
  }, [initial]);
  useEffect(() => {
    api(base + "?limit=10&offset=" + offset)
      .then(list)
      .catch((e) => fail(e.message));
  }, [offset]);
  const refresh = () =>
    api("/research/drafts")
      .then(update)
      .catch((e) => fail(e.message));
  useEffect(() => {
    refresh();
  }, []);
  async function transfer(config, source) {
    fail("");
    say("");
    try {
      const result = await post(
        "/research/drafts?source=" + encodeURIComponent(source),
        config,
      );
      say(result.created ? "草稿已转存到工作区" : "工作区已有相同配置");
      await refresh();
    } catch (e) {
      fail(e.message);
    }
  }
  let local = [];
  try {
    local = Object.entries(
      JSON.parse(localStorage.getItem("quantlab.market.v3.drafts") || "{}"),
    ).flatMap(([id, s]) => {
      try {
        const config = JSON.parse(s);
        return config.strategy && config.market && config.split
          ? [{ config, source: "浏览器草稿 " + id }]
          : [];
      } catch {
        return [];
      }
    });
  } catch {}
  return (
    <div className="saved-library">
      <section className="panel">
        <div className="panel-heading">
          <h2>我的策略 · {page.total} 个版本</h2>
          <button onClick={() => go("home")}>去工作台</button>
        </div>
        {!page.total && (
          <p>
            在工作台选择一组回测结果，点击「保存策略」。版本保存在当前工作区。
          </p>
        )}
        <div className="saved-list">
          {page.items.map((v) => (
            <button
              key={v.id}
              aria-pressed={item?.id === v.id}
              onClick={() => load(v.id)}
            >
              <strong>
                {v.name} · v{v.revision}
              </strong>
              <span>
                {v.market.symbol} · {v.market.interval} ·{" "}
                {v.market.synthetic ? "合成" : v.market.source}
              </span>
              <span>学习 {period(v.market)}</span>
              <span>
                验证收益{" "}
                {v.validation.map((f) => num(f.return_pct) + "%").join(" / ")} ·
                最大回撤{" "}
                {num(Math.max(...v.validation.map((f) => f.max_drawdown_pct)))}%
              </span>
              <TestHistory tests={v.tests} />
            </button>
          ))}
        </div>
        {page.total > 10 && (
          <div className="quick-actions">
            <button disabled={!offset} onClick={() => move(offset - 10)}>
              上一页
            </button>
            <button
              disabled={offset + 10 >= page.total}
              onClick={() => move(offset + 10)}
            >
              下一页
            </button>
          </div>
        )}
        {item && <Detail key={item.id} item={item} refresh={load} go={go} />}
      </section>
      <section className="panel">
        <h2>工作区草稿 · {drafts.length}</h2>
        <p>草稿只保存配置。运行并选择候选后，才能固定版本和结果。</p>
        {drafts.map((d) => (
          <div key={d.id} className="quick-line">
            <span>
              {d.config.study_id} · {d.source} · {timeText(d.at)}
            </span>
            <button
              onClick={() =>
                open({
                  ...d.config,
                  study_id: "web-" + Date.now(),
                  origin: "user",
                })
              }
            >
              载入草稿
            </button>
          </div>
        ))}
        <details>
          <summary>从浏览器转存草稿</summary>
          {[
            ...versions.map((v) => ({ ...v, source: "浏览器版本 " + v.at })),
            ...local,
          ].map(({ config, source }) => (
            <div className="quick-line" key={source}>
              <span>
                {config.study_id} · {source}
              </span>
              <button onClick={() => transfer(config, source)}>
                转存到工作区
              </button>
            </div>
          ))}
        </details>
        {message && <p role="status">{message}</p>}
        {error && <p role="alert">{error}</p>}
      </section>
    </div>
  );
}
