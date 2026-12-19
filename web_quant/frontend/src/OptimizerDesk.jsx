import React, { useEffect, useState } from "react";
import { Play, RotateCcw, Save, Square, CheckCircle2 } from "lucide-react";
import { active, api, numberText as num, statusNames, timeText } from "./api";
import { modes } from "./Direction";
import { Equity, Trajectory } from "./DeskCharts";
import { describeParams } from "./Results";

const METHODS = [
  ["auto", "自动推荐"],
  ["tpe", "贝叶斯优化"],
  ["hybrid", "全局探索后细化"],
  ["evolution", "进化搜索"],
  ["anneal", "模拟退火"],
  ["grid", "网格搜索"],
  ["random", "随机搜索"],
];

const OBJECTIVES = [
  ["composite", "综合评分"],
  ["return_pct", "总收益率"],
  ["sharpe", "夏普比率"],
  ["risk_return", "风险收益比"],
  ["payoff", "盈亏比"],
];

const INITIAL = {
  preset: 0,
  direction: "long",
  bars: 2000,
  leverage: 5,
  allocation: 90,
  fee_pct: 0.04,
  slippage_bps: 2,
  method: "auto",
  budget: 30,
  objective: "sharpe",
  minimum: 5,
  risk_dd: 30,
  leverage_cap: 10,
  folds: 1,
  seed: 42,
  start_day: "",
  end_day: "",
  ranges: {},
};

function defaultRange(spec) {
  const vals = spec.values || [spec.default];
  return {
    start: vals[0],
    stop: vals[vals.length - 1],
    step: spec.step,
  };
}

function toAxisValue(r) {
  const a = String(r.start).trim();
  const b = String(r.stop).trim();
  if (a === b || Number(a) === Number(b)) return [a];
  return { start: a, stop: b, step: String(r.step).trim() };
}

export function OptimizerDesk({ state, go, jobs, cancel, submitted }) {
  const [s, set] = useState(() => {
    try {
      return { ...INITIAL, ...JSON.parse(sessionStorage.getItem("opt.desk.v1")) };
    } catch {
      return INITIAL;
    }
  });
  const [schema, setSchema] = useState(null);
  const [preview, setPreview] = useState(null);
  const [error, setError] = useState("");
  const [sending, setSending] = useState(false);
  const [study, setStudy] = useState(() => sessionStorage.getItem("opt.study") || "");
  const [report, setReport] = useState(null);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [rightTab, setRightTab] = useState("results");
  const [logs, setLogs] = useState([]);
  const [saving, setSaving] = useState(false);
  const [saveMsg, setSaveMsg] = useState("");

  const { market, interval, intervals, catalog } = state;
  const update = (patch) => {
    set((prev) => ({ ...prev, ...patch }));
    setError("");
  };

  useEffect(() => {
    sessionStorage.setItem("opt.desk.v1", JSON.stringify(s));
  }, [s]);

  useEffect(() => {
    api("/research/desk")
      .then(setSchema)
      .catch((e) => setError(e.message));
  }, []);

  const keys = Object.keys(schema?.presets || {});
  const presetId = keys[s.preset] || keys[0];
  const presetInfo = schema?.presets?.[presetId];

  const fields = {};
  if (presetInfo) {
    for (const [k, spec] of Object.entries(presetInfo.axes)) {
      if (["buy", "sell"].includes(k)) continue;
      if (presetId === "rsi") {
        if (s.direction === "short" && ["lower", "upper"].includes(k)) continue;
        if (s.direction === "long" && ["short_low", "short_high"].includes(k)) continue;
      }
      fields[k] = spec;
    }
    if (schema?.common) {
      fields.stop = schema.common.stop;
      fields.take = schema.common.take;
    }
  }

  const slotKey = presetId || "default";
  const ranges = Object.fromEntries(
    Object.entries(fields).map(([k, spec]) => [
      k,
      s.ranges[slotKey]?.[k] || defaultRange(spec),
    ]),
  );

  const editRange = (k, field, val) => {
    update({
      ranges: {
        ...s.ranges,
        [slotKey]: {
          ...ranges,
          [k]: { ...ranges[k], [field]: val },
        },
      },
    });
  };

  const resetRanges = () => {
    update({
      ranges: { ...s.ranges, [slotKey]: {} },
    });
  };

  const half = Math.max(30, Math.floor(Number(s.bars || 2000) / 2));
  const localInvalid = Object.entries(ranges).find(([, r]) => {
    const a = Number(r.start);
    const b = Number(r.stop);
    const st = Number(r.step);
    return Number.isNaN(a) || Number.isNaN(b) || a > b || (a < b && !(st > 0));
  });
  const localError = localInvalid
    ? `${fields[localInvalid[0]]?.label || localInvalid[0]} 范围或步长无效`
    : "";

  const request = presetId
    ? {
        study_id: "preview",
        market: { dataset: market.dataset, version: market.version, interval },
        preset: presetId,
        direction: s.direction,
        axes: Object.fromEntries(
          Object.entries(ranges).map(([k, r]) => [k, toAxisValue(r)]),
        ),
        method: s.method,
        scoring: { objective: s.objective, weights: {}, limits: {} },
        min_trades: Number(s.minimum),
        folds: Number(s.folds),
        safety: {
          leverage_cap: Math.max(Number(s.leverage_cap), Number(s.leverage)),
          drawdown_pct: Number(s.risk_dd),
        },
        drawdown_weight: 1,
        budget: Number(s.budget),
        seed: Number(s.seed),
        start_day: s.start_day || null,
        end_day: s.end_day || null,
        offset_minutes: 0,
        train: half,
        validation: Math.max(30, Number(s.bars || 2000) - half),
        train_pct: 50,
        test: 0,
        leverage: Number(s.leverage),
        fee_pct: Number(s.fee_pct),
        slippage_bps: Number(s.slippage_bps),
        risk: {
          allocation: Number(s.allocation) / 100,
          max_loss: 1,
          max_drawdown: 1,
          funding_rate: 0,
        },
      }
    : null;

  const signature = JSON.stringify(request);
  useEffect(() => {
    if (!presetId || !market.dataset || !interval || localError) return;
    const ctrl = new AbortController();
    const timer = setTimeout(() => {
      api("/research/desk", {
        method: "POST",
        body: request,
        signal: ctrl.signal,
      })
        .then((data) => {
          if (!ctrl.signal.aborted) setPreview({ signature, data });
        })
        .catch((e) => {
          if (!ctrl.signal.aborted)
            setPreview({ signature, data: { error: e.message } });
        });
    }, 220);
    return () => {
      ctrl.abort();
      clearTimeout(timer);
    };
  }, [signature]);

  const data = preview?.signature === signature ? preview.data : null;
  const plan = data?.plan;

  const job = jobs.find((j) => j.kind === "search" && j.config.study_id === study);
  const busy = active(job) || sending;
  const progress = job?.progress;

  useEffect(() => {
    if (!job) return;
    const line = [
      statusNames[job.status],
      job.message,
      progress ? `${progress.current}/${progress.total}` : "",
    ]
      .filter(Boolean)
      .join(" | ");
    setLogs((old) => [...old.slice(-199), `[${timeText(Date.now())}] ${line}`]);
  }, [job?.id, job?.status, job?.message, progress?.current, progress?.total]);

  useEffect(() => {
    if (!study || busy) return;
    const ctrl = new AbortController();
    api("/research/searches/" + encodeURIComponent(study), { signal: ctrl.signal })
      .then((rep) => {
        if (!ctrl.signal.aborted) {
          setReport(rep);
          setSelectedIdx(0);
        }
      })
      .catch(() => {});
    return () => ctrl.abort();
  }, [study, busy, job?.status]);

  async function startExplore(e) {
    e.preventDefault();
    if (localError || !presetId) return;
    setSending(true);
    setError("");
    setSaveMsg("");
    try {
      let target = request;
      if (!market.dataset) {
        const created = await state.create();
        target = {
          ...request,
          market: {
            dataset: created.dataset,
            version: created.version,
            interval: created.intervals["15m"] ? "15m" : created.base,
          },
        };
      }
      const nextId = "opt-" + crypto.randomUUID().slice(0, 8);
      const res = await api("/research/desk", {
        method: "POST",
        body: { ...target, study_id: nextId },
      });
      const built = res.plan;
      const rangeSummary = Object.entries(ranges)
        .map(([k, r]) => `${fields[k]?.label || k}: [${r.start}, ${r.stop}] 步长 ${r.step}`)
        .join(" ; ");
      setLogs((old) => [
        ...old.slice(-190),
        `[${timeText(Date.now())}] 开始探索 ${nextId} (${presetInfo.name} · ${s.method} · ${s.budget}组)`,
        `[${timeText(Date.now())}] 参数范围: ${rangeSummary}`,
      ]);
      const createdJob = await api("/research/searches", {
        method: "POST",
        body: built,
        timeoutMs: 120000,
      });
      submitted(createdJob);
      sessionStorage.setItem("opt.study", nextId);
      setStudy(nextId);
      setReport(null);
      setSelectedIdx(0);
    } catch (err) {
      setError(err.message);
    } finally {
      setSending(false);
    }
  }

  const candidates = report?.ranking?.length
    ? report.ranking
    : report?.closest || [];
  const isFallback = !report?.ranking?.length && (report?.closest?.length || 0) > 0;
  const currentRow = candidates[selectedIdx] || candidates[0] || null;

  function applyToBacktest() {
    if (!currentRow) return;
    const flatParams = {};
    for (const [k, v] of Object.entries(currentRow.params || {})) {
      if (typeof v === "number" || typeof v === "string") flatParams[k] = v;
    }
    go("home", {
      apply: {
        preset: s.preset,
        direction: s.direction,
        leverage: s.leverage,
        allocation: s.allocation,
        fee_pct: s.fee_pct,
        slippage_bps: s.slippage_bps,
        bars: s.bars,
        params: flatParams,
      },
    });
  }

  async function saveSelected() {
    if (!currentRow || !report) return;
    setSaving(true);
    setSaveMsg("");
    try {
      const title = `${presetInfo?.name || presetId} ${market.symbol || ""} #${selectedIdx + 1}`;
      await api("/strategies/versions", {
        method: "POST",
        body: {
          study_id: report.plan.study_id,
          trial_id: currentRow.trial_id,
          name: title,
          request_key: `opt-${report.plan.study_id}-${currentRow.trial_id}`,
        },
      });
      setSaveMsg("已保存到我的策略");
    } catch (err) {
      setError(err.message);
    } finally {
      setSaving(false);
    }
  }

  const showError = localError || data?.error || state.failure || error;

  return (
    <div className="opt-desk">
      <form className="opt-left qt-card" onSubmit={startExplore}>
        <div className="qt-section-head">
          <h3>参数探索</h3>
          {data?.valid != null && (
            <span className="opt-badge">有效组合 {data.valid}</span>
          )}
        </div>

        <div className="opt-grid-3">
          <label>
            交易对
            <select
              aria-label="探索交易对"
              value={market.dataset}
              onChange={(e) => state.selectDataset(e.target.value)}
            >
              {!market.dataset && <option value="">ETHUSDT · 示例</option>}
              {(catalog || []).map((m) => (
                <option key={m.dataset} value={m.dataset}>
                  {m.symbol} · {m.dataset}
                </option>
              ))}
            </select>
          </label>
          <label>
            周期
            <select
              aria-label="探索周期"
              value={interval}
              onChange={(e) => state.selectInterval(e.target.value)}
            >
              {intervals.map((tf) => (
                <option key={tf} value={tf}>
                  {tf}
                </option>
              ))}
            </select>
          </label>
          <label>
            数据量
            <input
              type="number"
              min={60}
              max={1000000}
              step={100}
              value={s.bars}
              onChange={(e) => update({ bars: e.target.value })}
            />
          </label>
          <label>
            策略
            <select
              aria-label="探索策略"
              value={s.preset}
              onChange={(e) => update({ preset: Number(e.target.value) })}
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
              aria-label="探索方向"
              value={s.direction}
              onChange={(e) => update({ direction: e.target.value })}
            >
              {Object.entries(modes).map(([k, v]) => (
                <option key={k} value={k}>
                  {v}
                </option>
              ))}
            </select>
          </label>
          <label>
            杠杆倍数
            <input
              type="number"
              min={1}
              max={125}
              value={s.leverage}
              onChange={(e) => update({ leverage: e.target.value })}
            />
          </label>
        </div>

        <hr className="qt-divider" />

        <div className="opt-grid-3">
          <label>
            方法
            <select
              aria-label="优化方法"
              value={s.method}
              onChange={(e) => update({ method: e.target.value })}
            >
              {METHODS.map(([k, label]) => (
                <option key={k} value={k}>
                  {label}
                </option>
              ))}
            </select>
          </label>
          <label>
            迭代
            <input
              type="number"
              min={1}
              max={50000}
              value={s.budget}
              onChange={(e) => update({ budget: e.target.value })}
            />
          </label>
          <label>
            目标
            <select
              aria-label="优化目标"
              value={s.objective}
              onChange={(e) => update({ objective: e.target.value })}
            >
              {OBJECTIVES.map(([k, label]) => (
                <option key={k} value={k}>
                  {label}
                </option>
              ))}
            </select>
          </label>
        </div>

        <hr className="qt-divider" />

        <div className="qt-section-head">
          <h4>参数范围设置</h4>
        </div>

        <div className="opt-table-wrap">
          <table className="opt-param-table">
            <thead>
              <tr>
                <th>参数名</th>
                <th>最小值</th>
                <th>最大值</th>
                <th>步长</th>
                <th>说明</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(fields).map(([k, spec]) => {
                const r = ranges[k];
                const stepAttr = spec.type === "integer" ? 1 : "any";
                return (
                  <tr key={k}>
                    <td className="opt-param-name">{spec.label}</td>
                    <td>
                      <input
                        type="number"
                        aria-label={spec.label + "最小值"}
                        min={spec.min}
                        max={spec.max}
                        step={stepAttr}
                        value={r.start}
                        onChange={(e) => editRange(k, "start", e.target.value)}
                      />
                    </td>
                    <td>
                      <input
                        type="number"
                        aria-label={spec.label + "最大值"}
                        min={spec.min}
                        max={spec.max}
                        step={stepAttr}
                        value={r.stop}
                        onChange={(e) => editRange(k, "stop", e.target.value)}
                      />
                    </td>
                    <td>
                      <input
                        type="number"
                        aria-label={spec.label + "步长"}
                        min={spec.type === "integer" ? 1 : 0.0001}
                        step={stepAttr}
                        value={r.step}
                        onChange={(e) => editRange(k, "step", e.target.value)}
                      />
                    </td>
                    <td className="opt-param-desc">
                      {spec.min}~{spec.max} {spec.unit}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <details className="qt-fold">
          <summary>风控底线与费用</summary>
          <div className="opt-grid-3">
            <label>
              最少交易数
              <input
                type="number"
                min={0}
                max={100000}
                value={s.minimum}
                onChange={(e) => update({ minimum: e.target.value })}
              />
            </label>
            <label>
              最大回撤上限 (%)
              <input
                type="number"
                min={1}
                max={100}
                step="any"
                value={s.risk_dd}
                onChange={(e) => update({ risk_dd: e.target.value })}
              />
            </label>
            <label>
              仓位比例 (%)
              <input
                type="number"
                min={1}
                max={100}
                value={s.allocation}
                onChange={(e) => update({ allocation: e.target.value })}
              />
            </label>
            <label>
              手续费率 (%)
              <input
                type="number"
                min={0}
                max={5}
                step="any"
                value={s.fee_pct}
                onChange={(e) => update({ fee_pct: e.target.value })}
              />
            </label>
            <label>
              滑点 (bps)
              <input
                type="number"
                min={0}
                max={500}
                step="any"
                value={s.slippage_bps}
                onChange={(e) => update({ slippage_bps: e.target.value })}
              />
            </label>
            <label>
              滚动折数
              <input
                type="number"
                min={1}
                max={100}
                value={s.folds}
                onChange={(e) => update({ folds: e.target.value })}
              />
            </label>
            <label>
              起日
              <input
                type="date"
                value={s.start_day}
                onChange={(e) => update({ start_day: e.target.value })}
              />
            </label>
            <label>
              止日
              <input
                type="date"
                value={s.end_day}
                onChange={(e) => update({ end_day: e.target.value })}
              />
            </label>
            <label>
              随机种子
              <input
                type="number"
                min={0}
                value={s.seed}
                onChange={(e) => update({ seed: e.target.value })}
              />
            </label>
          </div>
        </details>

        {showError && <div className="qt-error" role="alert">{showError}</div>}
        {saveMsg && <div className="qt-ok">{saveMsg}</div>}

        <div className="opt-actions">
          <button type="button" onClick={resetRanges} disabled={busy}>
            <RotateCcw size={14} /> 重置参数
          </button>
          <button
            type="submit"
            className="primary"
            disabled={busy || !presetId || !!localError || !!data?.error || (!!market.dataset && !plan)}
          >
            <Play size={14} /> {sending ? "准备中" : "开始探索"}
          </button>
          <button
            type="button"
            disabled={!busy || !job || job.status === "cancelling"}
            onClick={() => cancel(job)}
          >
            <Square size={12} /> 停止
          </button>
          <button type="button" disabled={!currentRow} onClick={applyToBacktest}>
            <CheckCircle2 size={14} /> 应用到回测
          </button>
          <button type="button" disabled={!currentRow || saving} onClick={saveSelected}>
            <Save size={14} /> 保存参数
          </button>
        </div>

        {busy && (
          <progress
            className="qt-progress"
            value={progress?.current || 0}
            max={progress?.total || 1}
          />
        )}
      </form>

      <div className="opt-right qt-card">
        <div className="qt-tabs opt-right-tabs">
          <button
            type="button"
            aria-pressed={rightTab === "results"}
            onClick={() => setRightTab("results")}
          >
            探索结果 {candidates.length ? `(${candidates.length})` : ""}
          </button>
          <button
            type="button"
            aria-pressed={rightTab === "log"}
            onClick={() => setRightTab("log")}
          >
            运行日志
          </button>
        </div>

        {rightTab === "log" ? (
          <div className="qt-log opt-log" role="log">
            {logs.length ? logs.map((line, i) => <p key={i}>{line}</p>) : <p>等待开始探索…</p>}
          </div>
        ) : (
          <div className="opt-results-body">
            {busy && (
              <div className="opt-status-line">
                进度：{progress ? `${progress.current} / ${progress.total}` : "启动中…"}
              </div>
            )}
            {isFallback && (
              <div className="opt-fallback-tag">未达风控底线 · 按最接近排序</div>
            )}
            {candidates.length > 0 ? (
              <>
                <div className="opt-rank-wrap">
                  <table className="opt-rank-table">
                    <thead>
                      <tr>
                        <th>#</th>
                        <th>参数</th>
                        <th>收益率</th>
                        <th>回撤</th>
                        <th>夏普</th>
                        <th>交易</th>
                      </tr>
                    </thead>
                    <tbody>
                      {candidates.map((row, idx) => {
                        const v = row.folds?.[0]?.validation;
                        const sh = v?.analytics?.sharpe ?? row.validation_scores?.[0]?.metrics?.sharpe;
                        return (
                          <tr
                            key={row.trial_id}
                            data-selected={idx === selectedIdx}
                            onClick={() => setSelectedIdx(idx)}
                          >
                            <td>{idx + 1}</td>
                            <td className="opt-rank-params">{describeParams(row.params)}</td>
                            <td className={v?.return_pct >= 0 ? "positive" : "negative"}>
                              {v ? num(v.return_pct, 2) + "%" : "-"}
                            </td>
                            <td>{v ? num(v.max_drawdown_pct, 2) + "%" : "-"}</td>
                            <td>{sh != null ? num(sh, 2) : "-"}</td>
                            <td>{v?.trades ?? "-"}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                {currentRow && report && (
                  <Equity
                    key={currentRow.trial_id}
                    row={currentRow}
                    study={report.plan.study_id}
                  />
                )}
                {report && (
                  <Trajectory study={report.plan.study_id} completed={report.completed} />
                )}
              </>
            ) : (
              <div className="opt-empty">
                {busy ? "正在评估参数组合…" : "设置参数范围后点击「开始探索」"}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
