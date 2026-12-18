import { ContractSettings, contract } from "./ContractSettings";
import React, { useEffect, useState } from "react";
import { ArrowUpRight, Play, FileText, ChevronRight } from "lucide-react";
import { active, api, numberText as num, statusNames, timeText } from "./api";
import { planFor } from "./Workbench";
import { modes } from "./Direction";
import { Validation, methodName, labels, describeParams } from "./Results";

const presets = [
  {
    name: "MACD 金叉死叉",
    single: { fast: 12, slow: 26, signal: 9 },
    ranges: { fast: "6, 9, 12, 15", slow: "20, 26, 32", signal: "6, 9" },
  },
  {
    name: "EMA 趋势跟踪",
    single: { entry: 9, exit: 12 },
    ranges: { entry: "6, 9, 12, 15, 18", exit: "9, 12, 15, 18" },
  },
  {
    name: "RSI 超卖反弹",
    single: { lower: 30, upper: 70 },
    ranges: { lower: "20, 25, 30, 35", upper: "60, 65, 70, 75" },
  },
  {
    name: "布林带均值回归",
    single: { period: 20 },
    ranges: { period: "10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32" },
  },
];

function combinations(values) {
  const space = {};
  let count = 1;
  for (const [k, v] of Object.entries(values)) {
    const numbers = String(v)
      .split(/[,，]/)
      .map((s) => Number(s.trim()));
    const range = ["lower", "upper"].includes(k) ? [1, 99] : [2, 299];
    if (numbers.some((n) => !Number.isInteger(n) || n < range[0] || n > range[1]))
      return { error: labels[k] + " 需填写 " + range.join(" 至 ") + " 的整数" };
    space[k] = [...new Set(numbers)];
    count *= space[k].length;
    if (count > 50000) return { error: "参数组合超过 50,000 组，请缩小范围" };
  }
  if (
    space.fast &&
    (Math.max(...space.fast) >= Math.min(...space.slow) ||
      Math.max(...space.slow) + Math.max(...space.signal) > 301)
  )
    return { error: "快线须小于慢线，慢线与信号线之和不能超过 301" };
  if (space.lower && Math.max(...space.lower) >= Math.min(...space.upper))
    return { error: "低位必须小于高位" };
  return { space, count };
}

function buildPlan(preset, market, interval, space, mode, budget, settings) {
  const plan = planFor(Math.max(0, preset - 1), { ...market, base: interval });
  if (preset === 0) {
    const line = {
      indicator: "macd_hist",
      macd: { fast: "$fast", slow: "$slow", signal: "$signal" },
    };
    plan.strategy = {
      entry: { op: "cross_up", left: line, right: 0 },
      exit: { op: "cross_down", left: line, right: 0 },
    };
  }
  const { direction, fee, leverage, slippage, train, validation, test } = settings;
  const costs = {
    fee_rate: Number(fee) / 100,
    leverage: Number(leverage),
    slippage_bps: Number(slippage),
  };
  if (direction !== "legacy") {
    const { entry, exit } = plan.strategy;
    plan.strategy.direction = direction;
    if (direction !== "long")
      Object.assign(plan.strategy, { short_entry: exit, short_exit: entry });
    costs.risk = settings.contract;
  }
  return {
    ...plan,
    space,
    costs,
    method: mode ? "tpe" : "grid",
    budget: mode ? Number(budget) : 1,
    study_id: (mode ? "tune-" : "single-") + Date.now(),
    split: { train: Number(train), validation: Number(validation), folds: 1, test: Number(test) },
    hypothesis: presets[preset].name + " · " + modes[direction],
  };
}

function useDraft(key, initial) {
  const [value, set] = useState(() => {
    try {
      return JSON.parse(sessionStorage.getItem("quick." + key)) ?? initial;
    } catch {
      return initial;
    }
  });
  useEffect(() => {
    sessionStorage.setItem("quick." + key, JSON.stringify(value));
  }, [key, value]);
  return [value, set];
}

function Settings({ state, busy, launch, openConfig, go }) {
  const [tuning, tune] = useDraft("tuning", false),
    [preset, pick] = useDraft("preset", 0),
    [budget, limit] = useDraft("budget", 10);
  const [params, edit] = useDraft("values", {});
  const [settings, update] = useDraft("settings", {
    validation: 1000,
    train: 1000,
    test: 500,
    leverage: 1,
    fee: 0.04,
    slippage: 2,
    direction: "long",
  });
  const [contractError, setContractError] = useState("");
  const { market, interval, intervals, catalog } = state;
  const key = preset + "-" + tuning;
  const values = params[key] || presets[preset][tuning ? "ranges" : "single"];
  const { space, count, error } = combinations(values);
  const direction = market.intervals["1m"] ? settings.direction : "legacy";
  const available = market.intervals[interval]?.rows;
  const required =
    300 + Number(settings.train) + Number(settings.validation) + Number(settings.test);
  const shortage = available != null && available < required;
  const tooLarge = required > 1000300;
  const requested = budget === "" ? "" : Math.min(Number(budget), count || 1);
  function field(k, label, min, max, step = 1) {
    return (
      <label>
        {label}
        <input
          aria-label={label}
          type="number"
          name={k}
          min={min}
          max={max}
          required
          step={step}
          value={settings[k]}
          onChange={(e) => update({ ...settings, [k]: e.target.value })}
        />
      </label>
    );
  }
  async function submit(e) {
    e.preventDefault();
    if (error || busy) return;
    const editOnly = e.nativeEvent.submitter?.value === "edit";
    let terms;
    try {
      setContractError("");
      terms = await contract(e.currentTarget);
    } catch (err) {
      setContractError(err.message);
      return;
    }
    const snapshot = market.dataset ? market : await state.create();
    if (!snapshot) return;
    const plan = buildPlan(preset, snapshot, interval, space, tuning, requested, {
      ...settings,
      contract: terms,
      direction,
    });
    if (editOnly) openConfig(plan, !tuning);
    else await launch(plan);
  }
  return (
    <form className="quick-form" onSubmit={submit}>
      <fieldset disabled={busy || state.pending}>
        <div className="quick-switch">
          {["单组回测", "机器学习调参"].map((name, i) => (
            <button
              key={name}
              type="button"
              aria-pressed={tuning === !!i}
              onClick={() => tune(!!i)}
            >
              {name}
            </button>
          ))}
        </div>
        <div className="quick-pair">
          <label>
            交易对{market.synthetic ? " · 合成行情" : ""}
            <select
              aria-label="交易对"
              value={market.dataset || ""}
              onChange={(e) => state.select(e.target.value)}
            >
              {catalog?.length ? (
                catalog.map((s) => (
                  <option key={s.dataset} value={s.dataset}>
                    {s.symbol} · {s.dataset}
                  </option>
                ))
              ) : (
                <option value="">ETHUSDT · 示例</option>
              )}
            </select>
          </label>
          <label>
            K 线周期
            <select
              aria-label="K 线周期"
              value={interval || ""}
              onChange={(e) => state.change(e.target.value)}
            >
              {intervals.map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
        </div>
        <div className="quick-pair">
          <label>
            策略
            <select aria-label="策略" value={preset} onChange={(e) => pick(Number(e.target.value))}>
              {presets.map((p, i) => (
                <option key={p.name} value={i}>
                  {p.name}
                </option>
              ))}
            </select>
          </label>
          <label>
            方向
            <select
              aria-label="方向"
              value={direction}
              onChange={(e) => update({ ...settings, direction: e.target.value })}
            >
              {Object.entries(modes).map(([k, v]) => (
                <option key={k} value={k} disabled={k !== "legacy" && !market.intervals["1m"]}>
                  {v}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className={tuning ? "quick-ranges" : "quick-values"}>
          {tuning && <small>参数范围 · 用逗号分开，共 {count ?? "—"} 组</small>}
          {Object.entries(values).map(([k, v]) => (
            <label key={k}>
              {labels[k]}
              <input
                aria-label={labels[k]}
                required
                type={tuning ? "text" : "number"}
                value={v}
                onChange={(e) => edit({ ...params, [key]: { ...values, [k]: e.target.value } })}
              />
            </label>
          ))}
        </div>
        {tuning && (
          <small className={requested <= 5 ? "warning" : ""}>
            {requested <= 5
              ? "前 5 组仅采样，增加组数后才会自适应调参。"
              : "TPE 先采样 5 组，再依据训练结果选参。"}
          </small>
        )}
        <div className="quick-pair">
          {field("validation", "验证 K 线数", 30, 1000000)}
          {tuning ? (
            <label>
              尝试组数
              <input
                aria-label="尝试组数"
                type="number"
                min={1}
                max={count}
                required
                value={requested}
                onChange={(e) => limit(e.target.value)}
              />
            </label>
          ) : (
            field("leverage", "杠杆倍数", 1, 125)
          )}
        </div>
        <details open={shortage || undefined}>
          <summary>{tuning ? "杠杆、费用与样本" : "费用与样本设置"}</summary>
          <div className="quick-pair">
            {tuning && field("leverage", "杠杆倍数", 1, 125)}
            {field("fee", "单边手续费 %", 0, 99.99, "any")}
            {field("slippage", "滑点 bps", 0, 9999, "any")}
            {field("train", "训练 K 线数", 30, 1000000)}
            {field("test", "留出 K 线数", 30, 1000000)}
          </div>
          {direction !== "legacy" && <ContractSettings key={market.dataset} />}
          {contractError && <p role="alert">{contractError}</p>}
          <small>
            另需预热 300 根。留出段不参与选参或验证。
            {direction === "legacy"
              ? "旧版仅多不计资金费或强平。"
              : "逐仓按 1m 撮合，资金费率默认 0。"}
          </small>
        </details>
        {(error || state.failure || tooLarge || shortage) && (
          <span role="alert">
            {error ||
              state.failure ||
              (tooLarge ? "训练、验证和留出合计不能超过 100 万根。" : "") ||
              "共需 " + required + " 根，当前 " + available + " 根。请缩短样本或更换周期。"}
          </span>
        )}
        <button
          className="primary"
          disabled={!catalog || !!error || !!state.failure || !interval || shortage || tooLarge}
        >
          <Play size={15} />
          {market.dataset ? "" : "创建示例并"}
          {tuning ? "开始调参" : "开始回测"}
        </button>
        <div className="quick-line">
          <button type="button" className="bare" onClick={() => go("markets")}>
            管理行情
          </button>
          <button className="bare" value="edit" disabled={!!error || !interval || !catalog}>
            打开规则编辑器 <ArrowUpRight size={14} />
          </button>
        </div>
      </fieldset>
    </form>
  );
}

function QuickResult({ report, go }) {
  const [index, focus] = useState(0),
    [saving, save] = useState(false),
    [error, fail] = useState("");
  const { market, plan, ranking, completed, eligible, unique } = report;
  const [expanded, expand] = useState(false);
  const row = ranking[index] || ranking[0] || report.unranked;
  async function archive() {
    save(true);
    try {
      const header = await api("/records/reports", {
        method: "POST",
        body: { kind: "search", identifier: plan.study_id },
      });
      go("reports", { report: header });
    } catch (e) {
      fail(e.message);
      save(false);
    }
  }
  return (
    <>
      <div className="quick-line">
        <h2>{unique === 1 ? "回测结果" : "调参结果"}</h2>
        <span>
          {market.symbol} · {market.interval} · {market.synthetic ? "合成行情" : market.source}
        </span>
      </div>
      <p className="result-caption">
        {plan.hypothesis} ·{" "}
        {unique > 1 &&
          methodName[plan.method] + " · 已算 " + completed + " 组，入榜 " + eligible + " 组 · "}
        {report.final ? "已封存，仅展示验证结果" : "未使用最终测试段"}
      </p>
      {row && <Validation key={row.trial_id} row={row} />}
      {!eligible && (
        <p className="warning">
          没有组合入榜。每个验证段至少需 {plan.min_trades} 笔交易，强平或风控终止的组合不参与排名。
          {row && "上方展示第一组实际结果。"}
        </p>
      )}
      {ranking.length > 1 && (
        <>
          <div className="quick-line">
            <h3>验证排名</h3>
            <small>得分越高越好 · 点击切换组合</small>
          </div>
          <div className="quick-table table-scroll">
            <table>
              <thead>
                <tr>
                  <th>排名</th>
                  <th>参数</th>
                  <th>各段净收益率</th>
                  <th>得分</th>
                </tr>
              </thead>
              <tbody>
                {ranking.slice(0, expanded ? 10 : 5).map((item, i) => (
                  <tr key={item.trial_id} data-selected={i === index} onClick={() => focus(i)}>
                    <td>{i + 1}</td>
                    <td>
                      <button className="bare" aria-pressed={i === index}>
                        {describeParams(item.params)}
                      </button>
                    </td>
                    <td>{item.folds.map((f) => num(f.validation.return_pct) + "%").join(" / ")}</td>
                    <td>{num(item.score, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="quick-line">
            <small>
              得分 = 净收益率 − {plan.drawdown_weight} × 最大回撤
              {plan.split.folds > 1 ? "，多段取平均" : ""}
            </small>
            {ranking.length > 5 && (
              <button
                className="bare"
                onClick={() => {
                  if (expanded && index >= 5) focus(0);
                  expand(!expanded);
                }}
              >
                {expanded ? "收起排名" : "查看前 " + ranking.length + " 名"}
              </button>
            )}
          </div>
        </>
      )}
      <div className="quick-actions">
        <button onClick={() => go("research", { study: plan.study_id })}>
          查看详情与回放
          <ChevronRight size={14} />
        </button>
        <button onClick={archive} disabled={saving || !completed}>
          <FileText size={14} />
          保存并查看报告
        </button>
      </div>
      {error && <span role="alert">{error}</span>}
    </>
  );
}

export function QuickDesk({ state, jobs, cancel, go, submitted, openConfig }) {
  const [selected, pick] = useState(() => sessionStorage.getItem("quick.study") || "");
  const [recent, list] = useState([]),
    [pending, wait] = useState(false),
    [failure, fail] = useState(""),
    [result, show] = useState(null);
  const study = selected || recent[0]?.study_id;
  const job = jobs.find((j) => j.kind === "search" && j.config.study_id === study);
  const busy = active(job) || pending;
  const [error, warn] = useState("");
  const progress = job?.progress;
  useEffect(() => {
    const ctrl = new AbortController();
    api("/records?scope=search&limit=5", { signal: ctrl.signal })
      .then((p) => {
        if (!ctrl.signal.aborted) list(p.items);
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) warn(e.message);
      });
    return () => ctrl.abort();
  }, [job?.status]);
  useEffect(() => {
    if (!study || busy) return;
    const ctrl = new AbortController();
    const get = (suffix) =>
      api("/research/searches/" + encodeURIComponent(study) + suffix, { signal: ctrl.signal });
    async function load() {
      try {
        const report = await get("");
        if (!report.ranking.length && report.completed)
          report.unranked = (await get("/trials?limit=1"))[0];
        if (!ctrl.signal.aborted) {
          show(report);
          warn("");
        }
      } catch (e) {
        if (!ctrl.signal.aborted) warn(job?.message || e.message);
      }
    }
    load();
    return () => ctrl.abort();
  }, [study, busy, job?.status]);
  function select(id) {
    sessionStorage.setItem("quick.study", id);
    pick(id);
    warn("");
    fail("");
  }
  async function launch(plan) {
    wait(true);
    fail("");
    try {
      const next = await api("/research/searches", {
        method: "POST",
        body: plan,
        timeoutMs: 120000,
      });
      submitted(next);
      select(plan.study_id);
      if (window.innerWidth < 900)
        requestAnimationFrame(() => document.querySelector(".quick-output")?.scrollIntoView());
    } catch (e) {
      fail(e.message);
    } finally {
      wait(false);
    }
  }
  const report = result?.plan.study_id === study ? result : null;
  return (
    <div className="quick-desk">
      <Settings {...{ state, busy, launch, openConfig, go }} />
      <div className="quick-main">
        <section className="quick-output">
          {failure && <p role="alert">提交失败 · {failure}</p>}
          {busy ? (
            <>
              <div className="quick-line">
                <h2>{pending ? "正在提交" : job.config.budget > 1 ? "正在调参" : "正在回测"}</h2>
                {job && (
                  <button
                    className="stop"
                    disabled={job.status === "cancelling"}
                    onClick={() => cancel(job)}
                  >
                    取消任务
                  </button>
                )}
              </div>
              <progress value={progress?.current} max={progress?.total || 1} />
              <p>
                {progress
                  ? "已完成 " + progress.current + " / " + progress.total + " 组"
                  : "准备行情与策略…"}
              </p>
            </>
          ) : (
            <>
              {job && job.status !== "completed" && (
                <p role="alert">
                  {statusNames[job.status]} · {job.message}
                </p>
              )}
              {report ? (
                <QuickResult key={study} report={report} go={go} />
              ) : error ? (
                <p role="alert">{error}</p>
              ) : study ? (
                <p>正在读取结果…</p>
              ) : (
                <>
                  <h2>回测结果</h2>
                  <p>选择交易对、周期和策略，点击「开始回测」。</p>
                  <p>要比较多组参数，切换到「机器学习调参」。</p>
                </>
              )}
            </>
          )}
        </section>
        <section className="quick-recent">
          <div className="quick-line">
            <h2>最近运行</h2>
            <button className="bare" onClick={() => go("reports")}>
              研究报告 <ArrowUpRight size={14} />
            </button>
          </div>
          {recent.map((item) => (
            <button
              key={item.id}
              disabled={busy}
              title={item.study_id}
              aria-pressed={item.study_id === study}
              onClick={() => select(item.study_id)}
            >
              <span>
                {item.symbol} · {item.interval}
              </span>
              <span>{item.title}</span>
              <small>{item.progress.current} 组</small>
              <time>{timeText(item.time)}</time>
            </button>
          ))}
          {!recent.length && <p>运行记录会保存在本机。</p>}
        </section>
      </div>
    </div>
  );
}
