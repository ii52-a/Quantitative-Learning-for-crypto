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
  ChevronRight,
  ArrowRight,
  Plus,
  SquareActivity,
  ScanLine,
  SlidersHorizontal,
  ShieldCheck,
  ChartNoAxesCombined,
  Database,
  BookOpen,
  Clock3,
  ArrowUpRight,
  Orbit,
} from "lucide-react";
import { MarketPanel } from "./Market";
import { api, statusNames, timeText } from "./api";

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
  const [collapse, toggle] = useState(false);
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
    view === "home" ||
    view === "strategies" ||
    view === "saved" ||
    view === "research" ||
    view === "robust";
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
    <div className={"app studio" + (collapse ? " compact" : "") + (mobile ? " mobile-open" : "")}>
      {mobile && <button className="scrim" aria-label="关闭导航" onClick={() => show(false)} />}
      <aside className="rail">
        <button className="wordmark" aria-label="QuantLab 首页" onClick={() => nav("home")}>
          <svg viewBox="0 0 36 36" width="34" height="34" aria-hidden="true">
            <path
              fill="#6885ff"
              d="M17 1 32 9.5v13l-7-4V14l-8-4.5L9 14v9l8 4.5 4-2 7 4-11 6L2 27V9.5z"
            />
            <path fill="#65e5dd" d="M14 14.5 34 26v8L14 22.5z" />
          </svg>
          <span>QuantLab</span>
        </button>
        <nav aria-label="主导航">
          <div className="rail-label">工作空间</div>
          {[0, 1, 2, 3, 4, 5].map(group)}
        </nav>
        <nav className="rail-end">{group(6)}</nav>
        <div className="rail-foot">
          <div className="identity">QL</div>
          <div>
            本地工作区<small>QuantLab · Web 2.0</small>
          </div>
        </div>
      </aside>
      <main inert={mobile ? true : undefined}>
        <header className="topbar">
          <div className="line">
            <button
              className="bare"
              aria-label="切换导航"
              onClick={() => (window.innerWidth <= 760 ? show(!mobile) : toggle(!collapse))}
            >
              <PanelLeft size={18} />
            </button>
            <span className="crumb">工作空间</span>
            <ChevronRight className="crumb" size={14} />
            <strong>{section}</strong>
          </div>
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
        <div className="page">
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

function MiniPlot({ index }) {
  const paths = [
    [
      "M0 55L10 44 21 48 32 32 43 38 53 27 64 30 75 14 86 19 98 6 110 12 120 2",
      "M0 48 C26 54 29 32 49 33 S89 12 120 14",
    ],
    [
      "M0 35 12 15 23 31 34 21 45 50 56 40 67 52 78 28 89 35 100 14 110 23 120 10",
      "M0 18h120 M0 44h120",
    ],
    [
      "M0 42Q25 35 46 20T86 26T120 10",
      "M0 57Q25 53 46 44T86 48T120 34 M0 29Q25 18 46 7T86 11T120 1",
    ],
  ][index];
  return (
    <svg
      viewBox="0 0 120 62"
      className="mini-art"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      aria-hidden="true"
    >
      <path d={paths[1]} opacity=".48" strokeDasharray={index === 1 ? "4 3" : undefined} />
      <path d={paths[0]} strokeLinejoin="round" />
      <path d={paths[0] + " V62H0Z"} fill="currentColor" stroke="none" opacity=".07" />
    </svg>
  );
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
          <MiniPlot index={i} />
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

export function Overview({ state, start, go, openStudy }) {
  const [studies, setStudies] = useState([]);
  const [error, setError] = useState("");
  useEffect(() => {
    const ctrl = new AbortController();
    api("/records?scope=search&limit=5", { signal: ctrl.signal })
      .then((page) => setStudies(page.items))
      .catch((e) => {
        if (!ctrl.signal.aborted) setError(e.message);
      });
    return () => ctrl.abort();
  }, []);
  const shortcuts = [
    [ScanLine, "策略回测", "配置内置策略与交易成本", "backtest", "blue"],
    [Orbit, "自动探索", "搜索参数与比较候选", "research", "violet"],
    [ShieldCheck, "稳健性验证", "费用冲击与跨市场验证", "robust", "mint"],
    [Database, "行情中心", "管理快照与检查数据质量", "markets", "amber"],
  ];
  return (
    <div className="stack overview">
      <div className="overview-top">
        <MarketPanel state={state} />
        <section className="panel shortcuts">
          <div className="subheading">
            <h2>快速开始</h2>
          </div>
          {shortcuts.map(([Icon, title, desc, key, color]) => (
            <button key={key} onClick={() => go(key)}>
              <span className={"tile " + color}>
                <Icon size={20} />
              </span>
              <div>
                <strong>{title}</strong>
                <small>{desc}</small>
              </div>
              <ChevronRight size={16} />
            </button>
          ))}
        </section>
      </div>
      <div>
        <div className="subheading">
          <h2>策略模板</h2>
          <button className="bare" onClick={() => go("strategies")}>
            全部策略 <ArrowRight size={15} />
          </button>
        </div>
        <Templates start={start} />
      </div>
      <section className="panel recents">
        <div className="panel-heading">
          <h2>最近研究</h2>
          <button className="bare" onClick={() => go("research")}>
            查看全部 <ArrowRight size={15} />
          </button>
        </div>
        {error && <p className="note negative">{error}</p>}
        {studies.map((s) => (
          <button className="recent" key={s.study_id} onClick={() => openStudy(s.study_id)}>
            <SlidersHorizontal size={16} />
            <strong>{s.study_id}</strong>
            <span>
              {s.channel.toUpperCase()} · {s.method}
            </span>
            <span>
              {s.progress.current} / {s.progress.total}
            </span>
            <span>{statusNames[s.status]}</span>
            <ChevronRight size={15} />
          </button>
        ))}
        {!studies.length && !error && (
          <div className="note">暂时没有研究记录，选择上方模板创建第一项研究。</div>
        )}
      </section>
    </div>
  );
}
