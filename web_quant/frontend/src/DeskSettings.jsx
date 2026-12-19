import React, { useState, useEffect } from "react";
import {
  ArrowUpRight,
  Play,
  ShieldCheck,
  Settings2,
  SlidersHorizontal,
  Download,
  Square,
} from "lucide-react";
import { ContractSettings, contract } from "./ContractSettings";
import { modes } from "./Direction";
import { ScoreSettings, scoreRequest } from "./Scoring";
import { api } from "./api";

const utc = (ms) => new Date(ms).toISOString().slice(0, 16).replace("T", " ");
function Axis({ spec, name, tuning, value, edit, atr }) {
  const label = spec.label;
  const unit = atr && ["stop", "take"].includes(name) ? "× ATR" : spec.unit;
  const change = (key, v) => edit({ ...value, [key]: v });
  const number = (key, title) => (
    <input
      aria-label={title}
      type="number"
      required
      min={key === "step" ? undefined : spec.min}
      max={key === "step" ? undefined : spec.max}
      step={spec.type === "integer" ? 1 : "any"}
      value={value[key]}
      onChange={(e) => change(key, e.target.value)}
    />
  );
  return (
    <div className="desk-axis">
      <div className="quick-line">
        <span>
          {label} <small>{unit}</small>
        </span>
        {tuning && (
          <input
            type="checkbox"
            aria-label={"优化" + label}
            checked={value.mode !== "fixed"}
            onChange={(e) =>
              change(
                "mode",
                e.target.checked
                  ? spec.values.length > 1
                    ? "list"
                    : "range"
                  : "fixed",
              )
            }
          />
        )}
        {tuning && (
          <select
            aria-label={label + "输入方式"}
            value={value.mode}
            onChange={(e) => change("mode", e.target.value)}
          >
            <option value="fixed">固定</option>
            <option value="range">范围</option>
            <option value="list">列表</option>
          </select>
        )}
      </div>
      {value.mode === "range" ? (
        <div className="quick-values">
          {[
            ["start", "最小"],
            ["stop", "最大"],
            ["step", "步长"],
          ].map(([k, t]) => (
            <label key={k}>
              {t}
              {number(k, label + t)}
            </label>
          ))}
        </div>
      ) : value.mode === "list" ? (
        <input
          required
          aria-label={label}
          value={value.list}
          onChange={(e) => change("list", e.target.value)}
        />
      ) : (
        number("fixed", label)
      )}
    </div>
  );
}
function axisDefault(spec, tuning) {
  const values = spec.values;
  return {
    mode: tuning && values.length > 1 ? "list" : "fixed",
    fixed: spec.default,
    list: values.join(", "),
    start: values[0],
    stop: values.at(-1),
    step: spec.step,
  };
}
function values(v) {
  if (v.mode === "range") return { start: v.start, stop: v.stop, step: v.step };
  return v.mode === "list"
    ? v.list.split(/[,，]/).map((x) => x.trim())
    : [v.fixed];
}
const initial = {
  tuning: false,
  preset: 0,
  params: {},
  direction: "long",
  test: 0,
  train: 1000,
  validation: 1000,
  train_pct: 70,
  start_day: "",
  end_day: "",
  offset_minutes: 0,
  fee_pct: 0.04,
  leverage: 1,
  slippage_bps: 2,
  allocation: 90,
  max_loss: 100,
  max_drawdown: 100,
  funding_rate: 0,
  method: "auto",
  objective: "composite",
  minimum: 5,
  leverage_cap: 3,
  risk_dd: 20,
  folds: 1,
  penalty: 1,
  seed: 42,
  weights: { return_pct: 1, max_drawdown_pct: -1 },
  bounds: {},
  budget: 10,
  crossing: true,
};
export function Settings({
  state,
  busy,
  launch,
  openConfig,
  go,
  stop,
  download,
  exporting,
}) {
  const [s, set] = useState(() => {
    try {
      return { ...initial, ...JSON.parse(sessionStorage.getItem("desk.v1")) };
    } catch {
      return initial;
    }
  });
  const [schema, load] = useState(),
    [preview, show] = useState(null),
    [failure, fail] = useState(""),
    [sending, send] = useState(false);
  const { market, interval, intervals, catalog } = state;
  const { tuning, preset, params, direction, atr } = s;
  const update = (patch) => {
    set({ ...s, ...patch });
    fail("");
  };
  useEffect(() => {
    sessionStorage.setItem("desk.v1", JSON.stringify(s));
  }, [s]);
  useEffect(() => {
    api("/research/desk")
      .then(load)
      .catch((e) => fail(e.message));
  }, []);
  const keys = Object.keys(schema?.presets || {}),
    id = keys[preset],
    info = schema?.presets[id];
  const slot = preset + "." + tuning;
  const fields = {
    ...info?.axes,
    ...schema?.common,
    ...(atr && schema ? { atr_period: schema.atr } : {}),
  };
  if (id === "rsi") {
    if (direction === "short") {
      delete fields.lower;
      delete fields.upper;
    }
    if (direction === "long") {
      delete fields.short_low;
      delete fields.short_high;
    }
  }
  if (
    id === "boll" &&
    !s.outer_exit &&
    !["both", "reverse"].includes(direction)
  )
    delete fields[(direction === "short") !== !!s.breakout ? "down" : "up"];
  const inputs = Object.fromEntries(
    Object.entries(fields).map(([k, spec]) => [
      k,
      params[slot]?.[k] || axisDefault(spec, tuning),
    ]),
  );
  const request = {
    study_id: "preview",
    market: { dataset: market.dataset, version: market.version, interval },
    preset: id,
    direction,
    axes: Object.fromEntries(
      Object.entries(inputs).map(([k, v]) => [k, values(v)]),
    ),
    method: tuning ? s.method : "grid",
    ...(tuning
      ? {
          scoring: scoreRequest(s),
          min_trades: s.minimum,
          folds: s.folds,
          safety: {
            leverage_cap: Number(s.leverage_cap),
            drawdown_pct: s.risk_dd,
          },
          drawdown_weight: s.penalty,
          seed: s.seed,
        }
      : {}),
    budget: tuning ? s.budget : 1,
    start_day: s.start_day || null,
    end_day: s.end_day || null,
    offset_minutes: s.offset_minutes,
    train: s.train,
    validation: s.validation,
    train_pct: s.train_pct,
    test: s.test,
    leverage: s.leverage,
    fee_pct: s.fee_pct,
    slippage_bps: s.slippage_bps,
    risk: {
      allocation: s.allocation / 100,
      max_loss: s.max_loss / 100,
      max_drawdown: s.max_drawdown / 100,
      funding_rate: s.funding_rate,
    },
    zero_filter: id === "macd" && !!s.zero_filter,
    crossing: id !== "rsi" || s.crossing,
    breakout: id === "boll" && !!s.breakout,
    outer_exit: id === "boll" && !!s.outer_exit,
    atr: !!atr,
  };
  const invalid = Object.entries(inputs).find(
    ([, v]) => v.mode === "range" && !(Number(v.step) > 0),
  );
  const localError = invalid ? fields[invalid[0]].label + "步长必须大于 0" : "";
  const signature = JSON.stringify(request);
  useEffect(() => {
    if (!id || !market.dataset || !interval || localError) return;
    const ctrl = new AbortController();
    const timer = setTimeout(
      () =>
        api("/research/desk", {
          method: "POST",
          body: request,
          signal: ctrl.signal,
          timeoutMs: 60000,
        })
          .then((data) => {
            if (!ctrl.signal.aborted) show({ ...data, signature });
          })
          .catch((e) => {
            if (!ctrl.signal.aborted) show({ signature, error: e.message });
          }),
      220,
    );
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [signature]);
  const data = preview?.signature === signature ? preview : null;
  const w = data?.window,
    plan = data?.plan;
  const error = localError || failure || state.failure || data?.error;
  function field(k, title, min, max, step = 1) {
    return (
      <label>
        {title}
        <input
          required
          aria-label={title}
          type="number"
          min={min}
          max={max}
          step={step}
          value={s[k]}
          onChange={(e) => update({ [k]: e.target.value })}
        />
      </label>
    );
  }
  function flag(k, title) {
    return (
      <label className="desk-toggle">
        <input
          type="checkbox"
          checked={!!s[k]}
          onChange={(e) => update({ [k]: e.target.checked })}
        />
        {title}
      </label>
    );
  }
  function axes(names) {
    return (
      <div className={tuning ? "desk-axes" : "quick-values"}>
        {names
          .filter((k) => fields[k])
          .map((k) => (
            <Axis
              key={k}
              name={k}
              spec={fields[k]}
              {...{ atr, tuning }}
              value={inputs[k]}
              edit={(v) =>
                update({
                  params: { ...params, [slot]: { ...params[slot], [k]: v } },
                })
              }
            />
          ))}
      </div>
    );
  }
  async function submit(e, edit = false) {
    e.preventDefault();
    if (sending || busy) return;

    try {
      const form = edit ? e.currentTarget.form : e.currentTarget;
      if (!form.reportValidity()) return;
      const extra = contract(form);
      send(true);
      fail("");
      const risk = { ...request.risk, ...(await extra) };
      const snap = market.dataset ? market : await state.create();
      if (!snap) return;
      const { plan } = await api("/research/desk", {
        method: "POST",
        body: {
          ...request,
          study_id: (tuning ? "tune-" : "single-") + crypto.randomUUID(),
          market: { dataset: snap.dataset, version: snap.version, interval },
          risk,
        },
        timeoutMs: 60000,
      });
      if (edit) openConfig(plan, !tuning);
      else {
        if (tuning) {
          const baseline = Object.fromEntries(
            Object.entries(inputs).map(([key, v]) => [key, v.fixed]),
          );
          sessionStorage.setItem(
            "baseline." + plan.study_id,
            JSON.stringify(baseline),
          );
        }
        await launch(plan);
      }
    } catch (e) {
      fail(e.message);
    } finally {
      send(false);
    }
  }
  function switchMode(i) {
    if (!!i === tuning) return;
    const next = Object.fromEntries(
      Object.entries(inputs).map(([key, v]) => {
        const previous =
          params[preset + "." + !!i]?.[key] || axisDefault(fields[key], !!i);
        const changed = !!i && String(v.fixed) !== String(fields[key].default);
        return [
          key,
          {
            ...previous,
            fixed: v.fixed,
            ...(changed && !params[preset + ".true"]?.[key]
              ? { mode: "fixed" }
              : {}),
          },
        ];
      }),
    );
    update({ tuning: !!i, params: { ...params, [preset + "." + !!i]: next } });
  }
  const stats = market.intervals[interval];
  const count = plan?.budget || 1;
  const eta = w
    ? Math.ceil(2 + (count * (w.end - w.start)) / 60000 / 20000)
    : null;
  if (!info) return <p role="status">{failure || "读取策略参数…"}</p>;
  return (
    <form className="quick-form" onSubmit={submit}>
      <fieldset
        className={tuning ? "qt-tune" : "qt-single"}
        disabled={busy || state.pending || sending}
      >
        <div className="quick-pair">
          <label>
            交易对
            <select
              aria-label="交易对"
              value={market.dataset || ""}
              onChange={(e) => {
                state.select(e.target.value);
                fail("");
              }}
            >
              {catalog?.length ? (
                catalog.map((m) => (
                  <option value={m.dataset} key={m.dataset}>
                    {m.symbol} · {m.dataset}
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
              onChange={(e) => {
                state.change(e.target.value);
                fail("");
              }}
            >
              {intervals.map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
        </div>
        <small className="qt-source">
          {market.source} · {market.synthetic ? "合成行情" : "真实行情"}
          {stats?.rows
            ? " · " +
              stats.rows.toLocaleString() +
              " 根 · " +
              utc(stats.first).slice(0, 10) +
              " 至 " +
              utc(stats.last).slice(0, 10) +
              " UTC"
            : " · 可创建 35 天离线示例"}
        </small>
        <div className="quick-pair qt-count">
          <label>
            最近 K 线根数
            <input
              type="number"
              aria-label="最近 K 线根数"
              min="60"
              max="1000000"
              required
              disabled={!!(s.start_day || s.end_day)}
              value={Number(s.train) + Number(s.validation) || ""}
              onChange={(e) => {
                const n = Number(e.target.value);
                update({
                  train: Math.floor(n / 2),
                  validation: Math.ceil(n / 2),
                });
              }}
            />
          </label>
          <button
            type="button"
            className="bare"
            onClick={() => {
              const n = Math.min(
                2000,
                Math.max(60, (stats?.rows || 2350) - schema.warmup),
              );
              update({
                start_day: "",
                end_day: "",
                test: 0,
                train: Math.floor(n / 2),
                validation: Math.ceil(n / 2),
              });
            }}
          >
            恢复最近区间
          </button>
        </div>
        <details>
          <summary>
            {s.start_day || s.end_day ? "已指定日期 · 修改" : "自选日期与时区"}
          </summary>
          <div className="quick-pair">
            {[
              ["start_day", "学习起日"],
              ["end_day", "学习止日（含）"],
            ].map(([k, t]) => (
              <label key={k}>
                {t}
                <input
                  type="date"
                  value={s[k]}
                  onChange={(e) => update({ [k]: e.target.value })}
                />
              </label>
            ))}
          </div>
          <div className="quick-line">
            <select
              aria-label="学习时区"
              value={s.offset_minutes}
              onChange={(e) => update({ offset_minutes: +e.target.value })}
            >
              {Array.from({ length: 27 }, (_, i) => i - 12).map((h) => (
                <option value={h * 60} key={h}>
                  UTC{h > 0 ? "+" : ""}
                  {h || ""}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="bare"
              onClick={() => update({ start_day: "", end_day: "" })}
            >
              使用最近 K 线
            </button>
          </div>
          {!market.dataset && catalog && (
            <button type="button" onClick={() => state.create()}>
              先载入示例，预览可用范围
            </button>
          )}
        </details>
        {w && (
          <small>
            学习 {w.bars} 根 · 无缺口 · 预热 {schema.warmup} 根<br />
            {utc(w.start)} 至 {utc(w.end)} UTC（不含）
            <br />
            训练 {plan.split.train} 根 · 验证 {plan.split.folds} ×{" "}
            {plan.split.validation} 根
            {plan.split.test
              ? " · 另留 " + plan.split.test + " 根"
              : " · 未留出测试段"}
          </small>
        )}
        <h3>
          <ShieldCheck size={17} />
          风险控制
        </h3>
        <div className="quick-pair">
          {field("leverage", "杠杆倍数", 1, 125)}
          {field("allocation", "仓位 %", 0.01, 100, "any")}
        </div>
        {axes(["stop", "take"])}
        <h3>
          <Settings2 size={17} />
          策略选择
        </h3>
        <div className="quick-pair">
          <label>
            策略
            <select
              aria-label="策略"
              value={preset}
              onChange={(e) => update({ preset: +e.target.value })}
            >
              {keys.map((k, i) => (
                <option key={k} value={i}>
                  {schema.presets[k].name}
                </option>
              ))}
            </select>
          </label>
          <label>
            方向
            <select
              aria-label="方向"
              value={direction}
              onChange={(e) => update({ direction: e.target.value })}
            >
              {Object.entries(modes).map(([k, v]) => (
                <option key={k} value={k}>
                  {v}
                </option>
              ))}
            </select>
          </label>
        </div>
        {id === "macd_rsi" && (
          <small>
            金叉且 RSI 高于分界时开多，死叉且低于分界时开空。反向交叉退出。
          </small>
        )}
        {tuning && <small>列表用逗号分隔 · 范围含可达上界</small>}
        {id === "boll" && (
          <>
            {flag("breakout", "突破入场（关闭为回归）")}
            {flag("outer_exit", "到对侧外轨退出（关闭为中轨）")}
          </>
        )}
        {id === "rsi" && flag("crossing", "穿越触发（关闭为持续超买或超卖）")}
        {axes(
          Object.keys(info.axes).filter((k) => !["buy", "sell"].includes(k)),
        )}

        <details>
          <summary>进出场与保护规则</summary>
          <small>保护值为 0 时关闭，止损止盈按成交价计算。</small>
          {id === "macd" && (
            <>
              {flag("zero_filter", "多头仅零轴上方，空头仅零轴下方")}
              {axes(["buy", "sell"])}
            </>
          )}
          {flag("atr", "止损、止盈改用 ATR 倍数")}
          {axes(["atr_period", "trail", "breakeven", "hold", "cooldown"])}
        </details>
        <h3>
          <SlidersHorizontal size={17} />
          参数优化
        </h3>
        <div className="quick-switch">
          {["单组回测", "机器学习调参"].map((title, i) => (
            <button
              type="button"
              key={title}
              aria-pressed={tuning === !!i}
              onClick={() => {
                switchMode(i);
              }}
            >
              {title}
            </button>
          ))}
        </div>
        {tuning && <small>勾选一起优化的参数，未勾选的保持固定。</small>}
        <div className="quick-pair">
          <label>
            搜索方式
            <select
              aria-label="搜索方式"
              value={s.method}
              onChange={(e) => update({ method: e.target.value })}
            >
              <option value="auto">自动推荐</option>
              <option value="hybrid">全局探索后细化</option>
              <option value="evolution">进化搜索</option>
              <option value="anneal">模拟退火</option>
              <option value="tpe">贝叶斯 TPE</option>
              <option value="grid">网格</option>
              <option value="random">随机</option>
            </select>
          </label>
          {field("budget", "尝试组数", 1, 50000)}
        </div>

        {tuning && <ScoreSettings {...{ s, update, data, field }} />}
        {tuning && s.method === "tpe" && (
          <small className="warning">
            {Math.min(s.budget, data?.valid ?? Infinity) <= 5
              ? "前 5 组仅采样，增加组数后才会自适应调参。"
              : "TPE 先采样 5 组，再依据训练结果选参。"}
          </small>
        )}
        <details>
          <summary>{tuning ? "杠杆、费用与样本" : "费用与样本设置"}</summary>
          <div className="quick-pair">
            {field("fee_pct", "单边手续费 %", 0, 5, "any")}
            {field("slippage_bps", "滑点 bps", 0, 500, "any")}
            {field("max_loss", "亏损上限 %", 0.01, 100, "any")}
            {field("max_drawdown", "回撤上限 %", 0.01, 100, "any")}
            {field("funding_rate", "8 小时资金费率", -0.1, 0.1, "any")}
            {s.start_day || s.end_day ? (
              field("train_pct", "训练占比 %", 1, 99)
            ) : (
              <>
                {field("train", "训练 K 线数", 30, 1000000)}
                {field("validation", "验证 K 线数", 30, 1000000)}
              </>
            )}
            {field("test", "额外留出 K 线数", 0, 1000000)}
          </div>
          {w && (
            <small>
              预热自 {utc(w.warmup)} UTC 开始，验证自 {utc(w.validation)} UTC
              开始。
              {plan.split.test > 0 && "留出结束于 " + utc(w.finish) + " UTC。"}
            </small>
          )}
          <small>留出段仅用于封存，0 表示不留出。逐仓按 1m 撮合。</small>
          <ContractSettings key={market.dataset} />
        </details>
        {w && tuning && (
          <div className="desk-estimate">
            <b>
              {data.valid} 组有效 · 重复 {data.duplicates} 组
            </b>
            {Object.entries(data.rejected).map(([r, n]) => (
              <small key={r}>
                剔除 {n} 组 · {r}
              </small>
            ))}
            <small title="冷启动按 2 秒，每秒约 2 万分钟行情粗估，复用和设备性能会影响实际速度">
              本次 {count} 组 · 粗估 {eta} 秒
            </small>
          </div>
        )}
        <div className="quick-line">
          <button className="bare" type="button" onClick={() => go("markets")}>
            {error?.includes("缺口") ? "检查与补齐行情" : "管理行情"}
          </button>
          <button
            type="button"
            onClick={(e) => submit(e, true)}
            className="bare"
            disabled={!catalog || !interval}
          >
            打开规则编辑器 <ArrowUpRight size={14} />
          </button>
        </div>
      </fieldset>
      {error && <span role="alert">{error}</span>}
      <div className="qt-actions">
        <button
          type="submit"
          aria-label={
            (market.dataset ? "" : "创建示例并") +
            (tuning ? "开始调参" : "开始回测")
          }
          className="primary"
          disabled={
            busy ||
            sending ||
            state.pending ||
            !interval ||
            !catalog ||
            !!localError ||
            !!data?.error ||
            !!state.failure ||
            (!!market.dataset && !plan)
          }
        >
          <Play size={15} />

          {sending ? "准备中…" : tuning ? "开始调参" : "开始回测"}
        </button>
        <button
          type="button"
          disabled={busy || sending}
          onClick={() => switchMode(!tuning)}
        >
          {tuning ? "返回单组" : "参数优化"}
        </button>
        <button type="button" disabled={!stop} onClick={stop}>
          <Square size={12} />
          取消
        </button>
        <button
          type="button"
          disabled={!download || exporting}
          onClick={download}
        >
          <Download size={14} />
          {exporting ? "导出中" : "导出报告"}
        </button>
      </div>
    </form>
  );
}
