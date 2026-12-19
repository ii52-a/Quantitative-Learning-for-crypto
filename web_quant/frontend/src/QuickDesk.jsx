import React, { useEffect, useState } from "react";
import { ArrowUpRight, Download, Play, RotateCcw, Save, Square } from "lucide-react";
import { active, api, numberText as num, statusNames, timeText } from "./api";
import { DeskLog, DeskMetrics } from "./DeskOverview";
import { Equity } from "./DeskCharts";
import { Replay } from "./ResearchDetail";
import { modes } from "./Direction";

const INITIAL = {
  preset: 0,
  direction: "long",
  bars: 2000,
  leverage: 5,
  stop: 0,
  take: 0,
  allocation: 90,
  fee_pct: 0.04,
  slippage_bps: 2,
  funding_rate: 0,
  start_day: "",
  end_day: "",
  zero_filter: false,
  crossing: true,
  breakout: false,
  outer_exit: false,
  atr: false,
  params: {},
};

function SingleReport({ report, row }) {
  const { market, plan } = report;
  const fold = row?.folds?.[0]?.validation;
  const sides = fold?.sides;
  return (
    <div className="qt-report-clean">
      <div className="qt-report-bar">
        <span>
          {market.symbol} · {market.interval} · {market.synthetic ? "合成" : market.source}
        </span>
        <span>
          杠杆 {plan.costs.leverage}x · 净盈亏{" "}
          <b className={fold?.net_pnl >= 0 ? "positive" : "negative"}>
            {fold ? num(fold.net_pnl, 2) : "-"} USDT
          </b>
        </span>
        <span>
          资金 {fold ? `${num(fold.initial_equity, 2)} → ${num(fold.final_equity, 2)}` : "-"} USDT
        </span>
        <span>手续费 {fold ? num(fold.fees, 4) : "-"} USDT</span>
      </div>
      {sides && (
        <details className="qt-fold">
          <summary>多空明细</summary>
          <div className="qt-sides-grid">
            {["long", "short"].map((k) =>
              sides[k] ? (
                <div key={k} className="qt-side-item">
                  <span>{k === "long" ? "多头" : "空头"}</span>
                  <b>{sides[k].trades} 笔</b>
                  <b className={sides[k].net_pnl >= 0 ? "positive" : "negative"}>
                    {num(sides[k].net_pnl, 2)} USDT
                  </b>
                </div>
              ) : null,
            )}
          </div>
        </details>
      )}
      {row && <Equity key={row.trial_id} row={row} study={plan.study_id} />}
    </div>
  );
}

export function QuickDesk({ state, intent, jobs, cancel, go, submitted }) {
  const [s, set] = useState(() => {
    try {
      return { ...INITIAL, ...JSON.parse(sessionStorage.getItem("bt.desk.v1")) };
    } catch {
      return INITIAL;
    }
  });
  const [schema, setSchema] = useState(null);
  const [preview, setPreview] = useState(null);
  const [sending, setSending] = useState(false);
  const [failure, setFailure] = useState("");
  const [saveMsg, setSaveMsg] = useState("");
  const [saving, setSaving] = useState(false);
  const [exporting, setExporting] = useState(false);

  const [selected, pick] = useState(() => sessionStorage.getItem("quick.study") || "");
  const [recent, setRecent] = useState([]);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [tab, setTab] = useState("回测报告");
  const [events, setEvents] = useState([]);

  const { market, interval, intervals, catalog } = state;
  const update = (patch) => {
    set((prev) => ({ ...prev, ...patch }));
    setFailure("");
    setSaveMsg("");
  };

  useEffect(() => {
    sessionStorage.setItem("bt.desk.v1", JSON.stringify(s));
  }, [s]);

  useEffect(() => {
    api("/research/desk")
      .then(setSchema)
      .catch((e) => setFailure(e.message));
  }, []);

  // Apply candidate parameters from OptimizerDesk
  useEffect(() => {
    if (!intent?.apply || !schema) return;
    const a = intent.apply;
    const keys = Object.keys(schema.presets || {});
    const pid = keys[a.preset] || keys[0];
    const nextParams = { ...(a.params || {}) };
    const stopVal = nextParams.stop ?? s.stop;
    const takeVal = nextParams.take ?? s.take;
    delete nextParams.stop;
    delete nextParams.take;
    set((prev) => ({
      ...prev,
      preset: a.preset ?? prev.preset,
      direction: a.direction ?? prev.direction,
      leverage: a.leverage ?? prev.leverage,
      allocation: a.allocation ?? prev.allocation,
      fee_pct: a.fee_pct ?? prev.fee_pct,
      slippage_bps: a.slippage_bps ?? prev.slippage_bps,
      bars: a.bars ?? prev.bars,
      stop: stopVal,
      take: takeVal,
      params: {
        ...prev.params,
        [pid]: { ...(prev.params[pid] || {}), ...nextParams },
      },
    }));
  }, [intent?.apply, schema]);

  const keys = Object.keys(schema?.presets || {});
  const presetId = keys[s.preset] || keys[0];
  const presetInfo = schema?.presets?.[presetId];

  const paramFields = {};
  if (presetInfo) {
    for (const [k, spec] of Object.entries(presetInfo.axes)) {
      if (["buy", "sell"].includes(k)) continue;
      if (presetId === "rsi") {
        if (s.direction === "short" && ["lower", "upper"].includes(k)) continue;
        if (s.direction === "long" && ["short_low", "short_high"].includes(k)) continue;
      }
      if (
        presetId === "boll" &&
        !s.outer_exit &&
        !["both", "reverse"].includes(s.direction) &&
        k === ((s.direction === "short") !== !!s.breakout ? "down" : "up")
      ) {
        continue;
      }
      paramFields[k] = spec;
    }
  }

  const slotParams = Object.fromEntries(
    Object.entries(paramFields).map(([k, spec]) => [
      k,
      s.params[presetId]?.[k] ?? spec.default,
    ]),
  );

  const setParam = (k, val) => {
    update({
      params: {
        ...s.params,
        [presetId]: { ...slotParams, [k]: val },
      },
    });
  };

  const resetParams = () => {
    update({
      leverage: INITIAL.leverage,
      stop: INITIAL.stop,
      take: INITIAL.take,
      allocation: INITIAL.allocation,
      fee_pct: INITIAL.fee_pct,
      slippage_bps: INITIAL.slippage_bps,
      bars: INITIAL.bars,
      params: { ...s.params, [presetId]: {} },
    });
  };

  const half = Math.max(30, Math.floor(Number(s.bars || 2000) / 2));
  const request = presetId
    ? {
        study_id: "preview",
        market: { dataset: market.dataset, version: market.version, interval },
        preset: presetId,
        direction: s.direction,
        axes: {
          ...Object.fromEntries(
            Object.entries(slotParams).map(([k, v]) => [k, [String(v)]]),
          ),
          stop: [String(s.stop ?? 0)],
          take: [String(s.take ?? 0)],
        },
        method: "grid",
        budget: 1,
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
          funding_rate: Number(s.funding_rate || 0),
        },
        zero_filter: presetId === "macd" && !!s.zero_filter,
        crossing: presetId !== "rsi" || !!s.crossing,
        breakout: presetId === "boll" && !!s.breakout,
        outer_exit: presetId === "boll" && !!s.outer_exit,
        atr: !!s.atr,
      }
    : null;

  const signature = JSON.stringify(request);
  useEffect(() => {
    if (!presetId || !market.dataset || !interval) return;
    const ctrl = new AbortController();
    const timer = setTimeout(() => {
      api("/research/desk", { method: "POST", body: request, signal: ctrl.signal })
        .then((data) => {
          if (!ctrl.signal.aborted) setPreview({ signature, data });
        })
        .catch((e) => {
          if (!ctrl.signal.aborted) setPreview({ signature, data: { error: e.message } });
        });
    }, 200);
    return () => {
      ctrl.abort();
      clearTimeout(timer);
    };
  }, [signature]);

  const previewData = preview?.signature === signature ? preview.data : null;
  const plan = previewData?.plan;

  const study = selected || recent[0]?.study_id;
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
    setEvents((old) => [...old.slice(-199), `[${timeText(Date.now())}] ${line}`]);
  }, [job?.id, job?.status, job?.message, progress?.current, progress?.total]);

  useEffect(() => {
    const ctrl = new AbortController();
    api("/records?scope=search&limit=10", { signal: ctrl.signal })
      .then((p) => {
        if (!ctrl.signal.aborted) setRecent(p.items);
      })
      .catch(() => {});
    return () => ctrl.abort();
  }, [job?.status]);

  useEffect(() => {
    if (!study || busy) return;
    const ctrl = new AbortController();
    api("/research/searches/" + encodeURIComponent(study), { signal: ctrl.signal })
      .then(async (rep) => {
        if (!rep.ranking.length && !rep.closest?.length && rep.completed) {
          const list = await api(
            "/research/searches/" + encodeURIComponent(study) + "/trials?limit=1",
            { signal: ctrl.signal },
          );
          rep.unranked = list[0];
        }
        if (!ctrl.signal.aborted) {
          setResult(rep);
          setError("");
        }
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) setError(job?.message || e.message);
      });
    return () => ctrl.abort();
  }, [study, busy, job?.status]);

  function selectStudy(id) {
    sessionStorage.setItem("quick.study", id);
    setTab("回测报告");
    setEvents([]);
    pick(id);
    setError("");
    setFailure("");
    setSaveMsg("");
  }

  async function runBacktest(e) {
    e.preventDefault();
    if (!presetId) return;
    setSending(true);
    setFailure("");
    setSaveMsg("");
    setTab("回测报告");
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
      const nextId = "single-" + crypto.randomUUID().slice(0, 8);
      const built = (
        await api("/research/desk", {
          method: "POST",
          body: { ...target, study_id: nextId },
        })
      ).plan;
      const nextJob = await api("/research/searches", {
        method: "POST",
        body: built,
        timeoutMs: 120000,
      });
      submitted(nextJob);
      selectStudy(nextId);
    } catch (err) {
      setFailure(err.message);
    } finally {
      setSending(false);
    }
  }

  const report = result?.plan.study_id === study ? result : null;
  const row = busy
    ? null
    : report?.ranking?.[0] || report?.closest?.[0] || report?.unranked || null;

  async function exportReport() {
    if (!row) return;
    setExporting(true);
    setFailure("");
    try {
      const header = await api("/records/reports", {
        method: "POST",
        body: { kind: "search", identifier: study, trial_id: row.trial_id },
      });
      const link = document.createElement("a");
      link.href = "/api/records/reports/" + header.id + "?download=html";
      link.download = "";
      link.click();
    } catch (err) {
      setFailure(err.message);
    } finally {
      setExporting(false);
    }
  }

  async function saveStrategy() {
    if (!row || !report) return;
    setSaving(true);
    setFailure("");
    setSaveMsg("");
    try {
      const title = `${presetInfo?.name || presetId} ${report.market.symbol} ${report.market.interval}`;
      await api("/strategies/versions", {
        method: "POST",
        body: {
          study_id: report.plan.study_id,
          trial_id: row.trial_id,
          name: title,
          request_key: `bt-${report.plan.study_id}-${row.trial_id}`,
        },
      });
      setSaveMsg("已保存到我的策略");
    } catch (err) {
      setFailure(err.message);
    } finally {
      setSaving(false);
    }
  }

  const stopJob = busy && !sending && job && job.status !== "cancelling" ? () => cancel(job) : null;
  const formError = previewData?.error || state.failure || failure;

  return (
    <div className="qt-backtest-desk">
      <form className="qt-left-panel qt-card" onSubmit={runBacktest}>
        <div className="qt-scroll-body">
          <div className="qt-grid-2">
            <label>
              交易对
              <select
                aria-label="交易对"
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
                aria-label="K 线周期"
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
              方向
              <select
                aria-label="方向"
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
          </div>

          <hr className="qt-divider" />
          <h4 className="qt-gold-title">风险控制</h4>

          <div className="qt-grid-2">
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
            <label>
              止损率 (%)
              <input
                type="number"
                min={0}
                max={99.99}
                step={0.1}
                value={s.stop}
                onChange={(e) => update({ stop: e.target.value })}
              />
            </label>
            <label>
              止盈率 (%)
              <input
                type="number"
                min={0}
                max={99.99}
                step={0.1}
                value={s.take}
                onChange={(e) => update({ take: e.target.value })}
              />
            </label>
            <label>
              仓位比例 (%)
              <input
                type="number"
                min={1}
                max={100}
                step={1}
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
                step={0.01}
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
                step={0.5}
                value={s.slippage_bps}
                onChange={(e) => update({ slippage_bps: e.target.value })}
              />
            </label>
          </div>

          <hr className="qt-divider" />
          <h4 className="qt-gold-title">策略选择</h4>

          <select
            aria-label="策略"
            className="qt-strategy-select"
            value={s.preset}
            onChange={(e) => update({ preset: Number(e.target.value) })}
          >
            {keys.map((k, i) => (
              <option key={k} value={i}>
                {schema.presets[k].name}
              </option>
            ))}
          </select>

          <div className="qt-grid-2 qt-params-grid">
            {Object.entries(paramFields).map(([k, spec]) => (
              <label key={k} title={`${spec.min} ~ ${spec.max} ${spec.unit}`}>
                {spec.label}
                <input
                  type="number"
                  aria-label={spec.label}
                  min={spec.min}
                  max={spec.max}
                  step={spec.type === "integer" ? 1 : spec.step}
                  value={slotParams[k]}
                  onChange={(e) => setParam(k, e.target.value)}
                />
              </label>
            ))}
          </div>

          <details className="qt-fold">
            <summary>日期与附加条件</summary>
            <div className="qt-grid-2">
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
            </div>
            {presetId === "macd" && (
              <label className="qt-check">
                <input
                  type="checkbox"
                  checked={!!s.zero_filter}
                  onChange={(e) => update({ zero_filter: e.target.checked })}
                />
                零轴过滤
              </label>
            )}
            {presetId === "rsi" && (
              <label className="qt-check">
                <input
                  type="checkbox"
                  checked={!!s.crossing}
                  onChange={(e) => update({ crossing: e.target.checked })}
                />
                穿越触发
              </label>
            )}
            {presetId === "boll" && (
              <>
                <label className="qt-check">
                  <input
                    type="checkbox"
                    checked={!!s.breakout}
                    onChange={(e) => update({ breakout: e.target.checked })}
                  />
                  突破入场
                </label>
                <label className="qt-check">
                  <input
                    type="checkbox"
                    checked={!!s.outer_exit}
                    onChange={(e) => update({ outer_exit: e.target.checked })}
                  />
                  对侧外轨退出
                </label>
              </>
            )}
          </details>
        </div>

        {formError && (
          <div className="qt-error" role="alert">
            {formError}
          </div>
        )}
        {saveMsg && <div className="qt-ok">{saveMsg}</div>}

        <div className="qt-bt-actions">
          <button type="button" onClick={resetParams} disabled={busy}>
            <RotateCcw size={14} /> 重置
          </button>
          <button
            type="submit"
            className="primary"
            disabled={busy || !presetId || !!previewData?.error || (!!market.dataset && !plan)}
          >
            <Play size={14} /> {sending ? "提交中" : "开始回测"}
          </button>
          <button type="button" disabled={!stopJob} onClick={stopJob}>
            <Square size={12} /> 取消
          </button>
          <button type="button" disabled={!row || exporting} onClick={exportReport}>
            <Download size={14} /> 导出
          </button>
          <button type="button" disabled={!row || saving} onClick={saveStrategy}>
            <Save size={14} /> 保存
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

      <div className="qt-right-panel">
        <DeskMetrics row={row} part={0} />
        <nav className="qt-tabs" aria-label="回测结果视图">
          {["回测报告", "交易记录", "日志", "最近运行"].map((t) => (
            <button key={t} aria-pressed={tab === t} onClick={() => setTab(t)}>
              {t}
            </button>
          ))}
        </nav>
        <div className="qt-body qt-card">
          {tab === "日志" && <DeskLog job={job} report={report} events={events} />}
          {tab === "交易记录" &&
            (row ? (
              <Replay
                key={row.trial_id}
                initialFold={0}
                folds={row.folds.length}
                paths={["searches/" + study + "/trials/" + row.trial_id + "/replay"]}
              />
            ) : (
              <div className="opt-empty">回测完成后显示逐笔成交记录</div>
            ))}
          {tab === "回测报告" && (
            <section className="qt-report-pane">
              {busy ? (
                <div className="opt-empty">正在执行回测…</div>
              ) : report && row ? (
                <SingleReport report={report} row={row} />
              ) : error ? (
                <div className="qt-error" role="alert">
                  {error}
                </div>
              ) : (
                <div className="opt-empty">点击「开始回测」查看报告</div>
              )}
            </section>
          )}
          {tab === "最近运行" && (
            <section className="quick-recent">
              <div className="quick-line">
                <h2>最近运行</h2>
                <button className="bare" onClick={() => go("reports")}>
                  全部报告 <ArrowUpRight size={14} />
                </button>
              </div>
              {recent.map((item) => (
                <button
                  key={item.id}
                  disabled={busy}
                  aria-pressed={item.study_id === study}
                  onClick={() => selectStudy(item.study_id)}
                >
                  <span>
                    {item.symbol} · {item.interval}
                  </span>
                  <span>{item.title}</span>
                  <small>{item.progress.current} 组</small>
                  <time>{timeText(item.time)}</time>
                </button>
              ))}
              {!recent.length && <div className="opt-empty">暂无运行记录</div>}
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
