import React, { useState, useEffect } from "react";
import {
  LayoutDashboard,
  CandlestickChart,
  Layers3,
  History,
  Settings2,
  SlidersHorizontal,
  Timer,
  PanelLeft,
  ArrowRight,
  Plus,
  SquareActivity,
  BookOpen,
  Clock3,
  ArrowUpRight,
} from "lucide-react";
import { AgentMonitor } from "./Runs";
import { api, timeText } from "./api";

const sections = [
  ["回测工作台", LayoutDashboard, { home: "回测工作台" }],
  ["参数探索", SlidersHorizontal, { optimize: "参数探索" }],
  ["行情中心", CandlestickChart, { markets: "行情数据", desk: "行情看板" }],
  ["我的策略", Layers3, { strategies: "策略模板", editor: "规则编辑器", saved: "我的版本" }],
  ["研究记录", History, { records: "全部记录", reports: "研究报告", research: "调参结果", jobs: "运行任务", experiments: "批量实验", robust: "稳健性验证" }],
  ["交易模拟", Timer, {simulation: "历史行情模拟"}],
  ["更多工具", Settings2, {mapping:"映射库", coverage:"补全预览", fills:"补全任务", runs: "Agent 运行", audits: "审核日志"}],
];
export const views = Object.assign({}, ...sections.map((s) => s[2]));
export const researchViews = ["research", "robust", "editor", "experiments"];
export function Shell({ view, go, running, connected, clock, children, controls, start }) {
  const [path,setPath] = useState("");
  useEffect(() => {
    const check = () => api("/workspace").then(r =>
      setPath((r.mismatch ? "路径与选择不一致，请核对环境变量并重启 · " : "") +
        r.workspace_id + " · " + r.workspace)
    ).catch(() => setPath("工作区读取失败"));
    check();
    window.addEventListener("focus", check);
    return () => window.removeEventListener("focus", check);
  }, [view]);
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
        aria-current={section === title || (tabs.records && links.mapping) ? "page" : undefined}
        onClick={() => nav(Object.keys(links)[0])}
      >
        <Icon size={19} strokeWidth={1.8} />
        <span>{title}</span>
        {links.jobs && running > 0 && <small>{running}</small>}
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
        <nav aria-label="主导航">{[0,1,3,2,5,6].map(group)}</nav>
      </aside>
      <main inert={mobile ? true : undefined}>
        <header className="topbar">
          <button className="bare mobile-menu" aria-label="切换导航" onClick={() => show(true)}>
            <PanelLeft size={18} /> QuantLab
          </button>
          <div className="line">
            <AgentMonitor go={go}/>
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
        <div className={view === "desk" ? "page trading-page" : "page"}>
          {["records","runs","jobs","reports","audits"].includes(view) &&
            <div className="workspace-path">工作区 · {path}</div>}
          {(primary || view === "experiments") && (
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
          {(tabs.records||tabs.mapping)&&<div className="section-tabs">
          <button aria-pressed={!!tabs.mapping} onClick={()=>go("mapping")}>研究工具</button>
          <button aria-pressed={!!tabs.records} onClick={()=>go("records")}><History size={15}/>研究记录</button>
          </div>}
          {Object.keys(tabs).length > 1 && (
            <div className="section-tabs">
              {Object.entries(tabs).map(([key, title]) => (
                <React.Fragment key={key}>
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
export function StrategyCenter({ start }) {
  return (
    <div className="stack">
      <div className="subheading">
        <h2>自定义规则</h2>
        <span>QuantLab · 单仓做多</span>
      </div>
      <Templates start={start} />
    </div>
  );
}
export function Versions({ versions, open, go }) {
  return (
    <section className="panel">
      <div className="panel-heading">
        <h2>本机配置草稿 · {versions.length}</h2>
        <span>保存在此浏览器，打开时创建新草稿</span>
      </div>
      {!versions.length && (
        <div className="blank">
          <BookOpen size={28} />
          在规则编辑器中保存第一份草稿。<button onClick={() => go("editor")}>打开编辑器</button>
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
          <button onClick={() => go("coverage", {plan:config})}>预览覆盖</button>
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
