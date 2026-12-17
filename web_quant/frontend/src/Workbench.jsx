import React, { useState, useEffect } from "react";
import {
  LayoutDashboard,
  CandlestickChart,
  Layers3,
  FlaskConical,
  Radio,
  History,
  Settings2,
  PanelLeft,
  ArrowRight,
  Plus,
  SquareActivity,
  ChartNoAxesCombined,
  BookOpen,
  Clock3,
  ArrowUpRight,
} from "lucide-react";
import { Exchange } from "./Exchange";
import { timeText } from "./api";

const sections = [
  ["研究总览", LayoutDashboard, { home: "研究总览" }],
  ["行情中心", CandlestickChart, { markets: "行情中心" }],
  [
    "策略中心",
    Layers3,
    { strategies: "策略模板", editor: "规则编辑器", saved: "我的版本", parameters: "内置策略参数" },
  ],
  [
    "研究实验室",
    FlaskConical,
    {
      backtest: "策略回测",
      optimization: "参数优化",
      holdout: "样本外测试",
      research: "自动探索",
      robust: "稳健性验证",
    },
  ],
  ["交易模拟", Radio, { live: "模拟回放", equity: "资产曲线" }],
  [
    "研究记录",
    History,
    { records: "全部记录", jobs: "运行任务", reports: "研究报告", experiments: "批量实验" },
  ],
  ["系统管理", Settings2, { audits: "审核日志", versions: "版本记录" }],
];
export const views = Object.assign({}, ...sections.map((s) => s[2]));
export const researchViews = ["research", "robust", "editor", "experiments"];
export function Shell({ view, go, running, connected, clock, children, controls, start }) {
  const [mobile, show] = useState(false);
  const [section, , tabs] = sections.find((s) => view in s[2]);
  useEffect(() => {
    if (!mobile) return;
    const escape = (e) => {
      if (e.key === "Escape") show(false);
    };
    const resize = () => {
      if (window.innerWidth > 760) show(false);
    };
    window.addEventListener("keydown", escape);
    window.addEventListener("resize", resize);
    return () => {
      window.removeEventListener("keydown", escape);
      window.removeEventListener("resize", resize);
    };
  }, [mobile]);
  const nav = (dest) => {
    show(false);
    go(dest);
  };
  const primary =
    view === "strategies" || view === "saved" || view === "research" || view === "robust";
  const group = (i) => {
    const [title, Icon, links] = sections[i];
    return (
      <button
        key={title}
        aria-label={title}
        title={title}
        aria-current={section === title ? "page" : undefined}
        onClick={() => nav(Object.keys(links)[0])}
      >
        <Icon size={19} strokeWidth={1.8} />
        <span>{title}</span>
        {i === 5 && running > 0 && <small>{running}</small>}
      </button>
    );
  };
  return (
    <div className={"app studio" + (mobile ? " mobile-open" : "")}>
      {mobile && <button className="scrim" aria-label="关闭导航" onClick={() => show(false)} />}
      <aside className="rail">
        <button className="wordmark" aria-label="QuantLab 首页" onClick={() => nav("home")}>
          <svg viewBox="0 0 30 28" width="29" height="28" aria-hidden="true">
            <path fill="currentColor" d="M1 13h6v12H1zM11 4h6v21h-6zM21 9h6v16h-6z" />
          </svg>
          <span>QuantLab</span>
        </button>
        <nav aria-label="主导航">{sections.map((_, i) => group(i))}</nav>
      </aside>
      <main inert={mobile ? true : undefined}>
        <header className="topbar">
          <button className="bare mobile-menu" aria-label="切换导航" onClick={() => show(true)}>
            <PanelLeft size={18} /> QuantLab
          </button>
          <div className="line">
            <span className="service">
              <i className={"online-dot" + (connected ? "" : " offline")} />
              {connected ? "引擎在线" : "正在重连"}
            </span>
            <span className="clock">
              <Clock3 size={14} />
              {clock.toLocaleTimeString("zh-CN", { hour12: false })}
            </span>
            <button className="task-count" onClick={() => nav("jobs")} title="查看运行任务">
              <SquareActivity size={16} />
              任务 <b>{running}</b>
            </button>
          </div>
        </header>
        <div className={view === "home" ? "page trading-page" : "page"}>
          {view !== "home" && (
            <div className="page-heading">
              <h1>{views[view]}</h1>
              <div className="toolbar">
                {controls}
                {primary && (
                  <button className="primary" onClick={() => start(0)}>
                    <Plus size={17} />
                    新建研究
                  </button>
                )}

                {view === "experiments" && (
                  <button className="primary" onClick={() => start("experiments")}>
                    <Plus size={16} />
                    新建批量实验
                  </button>
                )}
              </div>
            </div>
          )}
          {Object.keys(tabs).length > 1 && (
            <div className="section-tabs">
              {Object.entries(tabs).map(([key, title]) => (
                <React.Fragment key={key}>
                  {key === "backtest" && <span>内置策略</span>}
                  {key === "research" && <span>自定义规则</span>}
                  <button aria-pressed={key === view} onClick={() => go(key)}>
                    {title}
                  </button>
                </React.Fragment>
              ))}
            </div>
          )}
          {children}
        </div>
      </main>
    </div>
  );
}

const templates = [
  ["EMA 趋势跟踪", "价格上穿均线时入场，下穿时退出。", "EMA", "#7897ff"],
  ["RSI 超卖反弹", "RSI 回升突破低位阈值，进入高位后退出。", "RSI", "#35d7b7"],
  ["布林带均值回归", "收盘价收回下轨时入场，回到中轨时退出。", "BOLL", "#bf8dff"],
];
export function planFor(i, snapshot) {
  const market = snapshot?.dataset
    ? { dataset: snapshot.dataset, version: snapshot.version, interval: snapshot.base }
    : { dataset: "web-demo", interval: "15m" };
  const base = { study_id: "web-" + Date.now(), origin: "user", market };
  if (i === "experiments")
    return {
      ...base,
      hypothesis: "比较 MACD 快线周期",
      bars: 500,
      leverage: 1,
      slippage_bps: 2,
      candidates: [{ fast: 9 }, { fast: 12 }],
    };
  const close = { indicator: "close" },
    rsi = { indicator: "rsi", period: 14 };
  const rule = (op, left, right) => ({ op, left, right });
  const [entry, exit, space] = [
    [
      rule("cross_up", close, { indicator: "ema", period: "$entry" }),
      rule("cross_down", close, { indicator: "ema", period: "$exit" }),
      { entry: [6, 9, 12], exit: [9, 12, 15] },
    ],
    [
      rule("cross_up", rsi, "$lower"),
      rule("gt", rsi, "$upper"),
      { lower: [25, 30, 35], upper: [60, 65, 70] },
    ],
    [
      rule("cross_up", close, { indicator: "bb_lower", period: "$period", deviations: 2 }),
      rule("gt", close, { indicator: "bb_middle", period: "$period" }),
      { period: [14, 20, 26] },
    ],
  ][i];
  return {
    ...base,
    hypothesis: templates[i][1],
    method: "grid",
    budget: 3,
    seed: 42,
    strategy: { entry, exit },
    space,
  };
}

function Templates({ start }) {
  return (
    <div className="cards">
      {templates.map(([title, desc, tag, color], i) => (
        <button className="preset" style={{ "--tint": color }} key={title} onClick={() => start(i)}>
          <div className="line">
            <span className="chip">{tag}</span>
            <ArrowUpRight size={17} className="push" />
          </div>
          <strong>{title}</strong>
          <small>{desc}</small>
        </button>
      ))}
    </div>
  );
}
export function StrategyCenter({ start, meta, apply }) {
  return (
    <div className="stack">
      <div className="subheading">
        <h2>自定义规则</h2>
        <span>QuantLab · 单仓做多</span>
      </div>
      <Templates start={start} />
      <div className="subheading">
        <h2>内置策略</h2>
        <span>支持行情快照回测与独立参数优化</span>
      </div>
      <div className="cards">
        {meta.strategies.map((s) => (
          <button key={s.name} className="preset built-in" onClick={() => apply(s)}>
            <div className="line">
              <ChartNoAxesCombined size={20} />
              {s.required_interval || "多周期"}
              <ArrowRight size={16} className="push" />
            </div>
            <strong>{s.display_name}</strong>
            <small>{s.description}</small>
          </button>
        ))}
      </div>
    </div>
  );
}
export function Versions({ versions, open, go }) {
  return (
    <section className="panel">
      <div className="panel-heading">
        <h2>策略版本 · {versions.length}</h2>
        <span>保存在此浏览器，打开时创建新草稿</span>
      </div>
      {!versions.length && (
        <div className="blank">
          <BookOpen size={28} />
          在规则编辑器中保存第一份策略版本。<button onClick={() => go("editor")}>打开编辑器</button>
        </div>
      )}
      {versions.map(({ config, at }, i) => (
        <div className="version-row" key={at}>
          <span className="chip">V{versions.length - i}</span>
          <div>
            <strong>
              {config.study_id} · {config.market.interval}
            </strong>
            <p>
              {config.hypothesis} · {timeText(at)}
            </p>
          </div>
          <button
            className="push"
            onClick={() => open({ ...config, study_id: "web-" + Date.now(), origin: "user" })}
          >
            打开副本
          </button>
        </div>
      ))}
    </section>
  );
}

export function Overview(props) {
  return <Exchange {...props} templates={templates} planFor={planFor} />;
}
