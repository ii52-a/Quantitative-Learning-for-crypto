import React, { useEffect, useId, useRef, useState } from "react";
import {
  Activity,
  ArrowDownToLine,
  ArrowRight,
  CircleStop,
  FileJson,
  FlaskConical,
  Layers,
  Play,
} from "lucide-react";
import { api, active, numberText, statusNames, timeText } from "./api";
import { Klines, MarketPanel } from "./Market";
import Chart from "./Chart";

export function Field({ label, children, hint }) {
  const id = useId();
  return (
    <label className="field" htmlFor={id}>
      <span id={id + "-label"}>{label}</span>
      {React.cloneElement(children, { id, "aria-labelledby": id + "-label" })}
      {hint && <small>{hint}</small>}
    </label>
  );
}
export function NumberField({ label, value, onChange, min, max, step = "any" }) {
  return (
    <Field label={label}>
      <input
        type="number"
        value={value ?? ""}
        min={min}
        max={max}
        step={step}
        onChange={(event) => onChange(event.target.value === "" ? "" : Number(event.target.value))}
      />
    </Field>
  );
}
export function Badge({ status }) {
  return (
    <span className={"badge " + status}>
      <span />
      {statusNames[status] || status}
    </span>
  );
}
export function Empty({ children, icon: Icon = Layers }) {
  return (
    <div className="empty">
      <Icon size={27} />
      <p>{children}</p>
    </div>
  );
}
export function ParametersEditor({ strategy, values, onChange }) {
  if (!strategy) return null;
  return (
    <div className="form-grid">
      {strategy.parameters.map((parameter) => {
        const value = values[parameter.name] ?? parameter.default;
        const change = (next) => onChange({ ...values, [parameter.name]: next });
        if (parameter.options?.length)
          return (
            <Field key={parameter.name} label={parameter.display_name}>
              <select
                title={parameter.description}
                value={typeof value === "boolean" ? String(value) : value}
                onChange={(event) => change(event.target.value)}
              >
                {parameter.options.map((option) => (
                  <option key={String(option)} value={String(option)}>
                    {String(option)}
                  </option>
                ))}
              </select>
            </Field>
          );
        return (
          <NumberField
            key={parameter.name}
            label={parameter.display_name}
            value={value}
            min={parameter.min}
            max={parameter.max}
            step={parameter.type === "int" ? 1 : "any"}
            onChange={change}
          />
        );
      })}
    </div>
  );
}
export function RangeEditor({ ranges, onChange }) {
  return (
    <div className="range-list">
      {ranges.map((row, index) => {
        const change = (updates) =>
          onChange(
            ranges.map((item, position) => (position === index ? { ...item, ...updates } : item)),
          );
        return (
          <div className="range-item" key={row.name}>
            <div className="range-name">
              <span>
                {row.display_name || row.name}
                <small>{row.category === "risk" ? "资金与风控" : "策略参数"}</small>
              </span>
              <label className="inline-check">
                <input
                  type="checkbox"
                  checked={row.fixed || false}
                  onChange={(e) =>
                    change({
                      fixed: e.target.checked,
                      fixed_value: row.values?.[0] ?? row.min_value,
                    })
                  }
                />
                固定
              </label>
            </div>
            {row.values ? (
              <Field label={row.fixed ? "固定值" : "候选值"}>
                {row.fixed ? (
                  <select
                    value={String(row.fixed_value ?? row.values[0])}
                    onChange={(e) =>
                      change({
                        fixed_value: row.values.find((value) => String(value) === e.target.value),
                      })
                    }
                  >
                    {row.values.map((value) => (
                      <option key={String(value)} value={String(value)}>
                        {String(value)}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    value={row.values.join(", ")}
                    onChange={(e) =>
                      change({
                        values: e.target.value
                          .split(",")
                          .map((value) => value.trim())
                          .filter(Boolean),
                      })
                    }
                  />
                )}
              </Field>
            ) : row.fixed ? (
              <NumberField
                label="固定值"
                value={row.fixed_value ?? row.min_value}
                onChange={(value) => change({ fixed_value: value })}
              />
            ) : (
              <div className="range-values">
                {[
                  ["min_value", "最小"],
                  ["max_value", "最大"],
                  ["step", "步长"],
                ].map(([key, label]) => (
                  <NumberField
                    key={key}
                    label={label}
                    value={row[key]}
                    onChange={(value) => change({ [key]: value })}
                  />
                ))}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
export function ResearchForm({
  pinned,
  markets,
  selectMarket,
  kind,
  meta,
  form,
  setForm,
  job,
  onRun,
  onCancel,
  opt,
  setOpt,
  ranges,
  setRanges,
}) {
  const strategy = meta.strategies.find((row) => row.name === form.strategy);
  const update = (key, value) => setForm((current) => ({ ...current, [key]: value }));
  return (
    <section className="config-panel panel">
      <div className="panel-heading">
        <h2>运行配置</h2>
        <span>{kind === "optimization" ? "参数优化" : "历史回测"}</span>
      </div>
      <div className="config-scroll">
        {kind === "backtest" && (
          <Field label="行情来源">
            <select
              value={pinned?.dataset || ""}
              onChange={(e) =>
                selectMarket(
                  markets.find((m) => m.dataset === e.target.value),
                  form.interval,
                )
              }
            >
              <option value="">自动 · 本地库及交易所补缺</option>
              {pinned && !markets.some((m) => m.version === pinned.version) && (
                <option value={pinned.dataset}>
                  已固定 · {pinned.dataset} · {pinned.version.slice(0, 10)}
                </option>
              )}
              {markets
                .filter(
                  (m) => !pinned || m.dataset !== pinned.dataset || m.version === pinned.version,
                )
                .map((m) => (
                  <option key={m.dataset} value={m.dataset}>
                    {m.symbol} · {m.dataset}
                    {m.synthetic ? " · 合成" : " · 历史"}
                  </option>
                ))}
            </select>
          </Field>
        )}
        {pinned && (
          <p className="strategy-description">
            版本 {pinned.version.slice(0, 10)} · {pinned.synthetic ? "合成" : "历史"} · 预留 350
            根预热
          </p>
        )}
        <Field label="交易策略">
          <select
            value={form.strategy}
            onChange={(event) => {
              const selected = meta.strategies.find((row) => row.name === event.target.value);
              setForm((current) => ({
                ...current,
                strategy: selected.name,
                interval: selected.required_interval || current.interval,
                strategy_params: { ...selected.defaults },
              }));
              setRanges(selected.ranges.map((row) => ({ ...row })));
            }}
          >
            {meta.strategies.map((row) => (
              <option value={row.name} key={row.name}>
                {row.display_name}
              </option>
            ))}
          </select>
        </Field>
        <p className="strategy-description">{strategy?.description}</p>
        <div className="form-grid">
          <Field label="交易对">
            <input
              disabled={!!pinned}
              list="symbols"
              value={form.symbol}
              onChange={(e) => update("symbol", e.target.value.toUpperCase())}
            />
          </Field>
          <Field label="K线周期">
            <select
              disabled={!!strategy?.required_interval}
              value={form.interval}
              onChange={(e) => update("interval", e.target.value)}
            >
              {meta.intervals.map((value) => (
                <option key={value}>{value}</option>
              ))}
            </select>
          </Field>
          <NumberField
            label="K线数量"
            value={form.data_num}
            min={100}
            max={100000}
            step={1}
            onChange={(value) => update("data_num", value)}
          />
          <NumberField
            label="初始资金 · USDT"
            value={form.initial_capital}
            min={0.01}
            onChange={(value) => update("initial_capital", value)}
          />
        </div>
        {kind === "optimization" && (
          <details open>
            <summary>探索方式</summary>
            <Field label="优化算法">
              <select
                value={opt.opt_method}
                onChange={(e) => setOpt({ ...opt, opt_method: e.target.value })}
              >
                {[
                  "贝叶斯优化",
                  "随机搜索",
                  "网格搜索",
                  "遗传算法",
                  "模拟退火",
                  "粒子群优化",
                  "强化学习",
                  "复合优化",
                ].map((value) => (
                  <option key={value}>{value}</option>
                ))}
              </select>
            </Field>
            <div className="form-grid">
              <NumberField
                label="迭代次数"
                min={1}
                max={1000}
                step={1}
                value={opt.iterations}
                onChange={(value) => setOpt({ ...opt, iterations: value })}
              />
              <Field label="评价目标">
                <select
                  value={opt.optimization_metric}
                  onChange={(e) => setOpt({ ...opt, optimization_metric: e.target.value })}
                >
                  <option value="total_return">总收益率</option>
                  <option value="sharpe_ratio">夏普比率</option>
                  <option value="composite">综合得分</option>
                </select>
              </Field>
            </div>
            <Field label="选参截止时间">
              <input
                type="datetime-local"
                value={opt.cutoff}
                onChange={(e) => setOpt({ ...opt, cutoff: e.target.value })}
              />
            </Field>
            <small className="muted">留空使用当前时间，只使用截止前已收盘K线。</small>
          </details>
        )}
        <details>
          <summary>仓位与交易成本</summary>
          <div className="form-grid">
            <NumberField
              label="杠杆倍数"
              value={form.leverage}
              min={1}
              max={125}
              step={1}
              onChange={(value) => update("leverage", value)}
            />
            <NumberField
              label="仓位比例 · %"
              value={Number(form.position_size) * 100}
              min={0.01}
              max={100}
              onChange={(value) => update("position_size", value / 100)}
            />
            <NumberField
              label="止损 · %"
              value={form.stop_loss_pct}
              min={0}
              onChange={(value) => update("stop_loss_pct", value)}
            />
            <NumberField
              label="止盈 · %"
              value={form.take_profit_pct}
              min={0}
              onChange={(value) => update("take_profit_pct", value)}
            />
            <NumberField
              label="手续费率"
              value={form.commission_rate}
              min={0}
              step={0.0001}
              onChange={(value) => update("commission_rate", value)}
            />
            <NumberField
              label="滑点率"
              value={form.slippage}
              min={0}
              step={0.0001}
              onChange={(value) => update("slippage", value)}
            />
          </div>
        </details>
        {kind === "optimization" ? (
          <details>
            <summary>
              参数搜索范围 <small>{ranges.length} 项</small>
            </summary>
            <RangeEditor ranges={ranges} onChange={setRanges} />
          </details>
        ) : (
          <details open>
            <summary>策略参数</summary>
            <ParametersEditor
              strategy={strategy}
              values={form.strategy_params}
              onChange={(value) => update("strategy_params", value)}
            />
          </details>
        )}
      </div>
      <div className="config-actions">
        {active(job) ? (
          <button className="stop wide" onClick={onCancel} disabled={job.status === "cancelling"}>
            <CircleStop size={16} />
            {job.status === "cancelling" ? "正在取消…" : "取消任务"}
          </button>
        ) : (
          <button className="primary wide" onClick={onRun}>
            <Play size={15} />
            {kind === "optimization" ? "开始探索" : "开始回测"}
          </button>
        )}
        <button
          className="text-button"
          onClick={() => {
            setForm({ ...form, strategy_params: { ...strategy.defaults } });
            setRanges(strategy.ranges.map((row) => ({ ...row })));
          }}
        >
          重置策略参数
        </button>
      </div>
    </section>
  );
}
export function Logs({ job }) {
  const end = useRef();
  const [follow, setFollow] = useState(true);
  useEffect(() => {
    if (follow) end.current?.scrollIntoView({ block: "nearest" });
  }, [job?.version, follow]);
  return (
    <div>
      <div className="sub-toolbar">
        <span>最近 250 条进度消息，完整记录见审核日志</span>
        <label className="inline-check">
          <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} />
          跟随
        </label>
      </div>
      <div className="log-console">
        {job?.logs?.map((line, index) => (
          <div key={index}>
            <time>
              {new Date(line.time).toLocaleTimeString("zh-CN", {
                hour12: false,
              })}
            </time>
            {line.text}
          </div>
        ))}
        {job?.error && <pre className="error-text">{job.error.traceback}</pre>}
        {!job?.logs?.length && <span className="muted">任务启动后显示运行消息</span>}
        <div ref={end} />
      </div>
    </div>
  );
}
export function Progress({ job }) {
  if (!job) return null;
  const progress = job.progress;
  const percent = progress?.total ? Math.min(100, (progress.current / progress.total) * 100) : 0;
  const elapsed = Math.max(
    0,
    (Date.parse(job.ended_at || new Date().toISOString()) -
      Date.parse(job.started_at || job.created_at)) /
      1000,
  );
  return (
    <div className="progress-block">
      <div className="progress-line">
        <Badge status={job.status} />
        <span className="progress-message">{job.message}</span>
        <span className="mono">
          {progress?.total
            ? numberText(progress.current, 0) + " / " + numberText(progress.total, 0)
            : ""}
        </span>
        <span className="muted">
          {Math.floor(elapsed / 60)}分{Math.floor(elapsed % 60)}秒
        </span>
      </div>
      <div className={"progress-track " + (active(job) && !progress?.total ? "indeterminate" : "")}>
        <span style={{ width: percent + "%" }} />
      </div>
    </div>
  );
}
function Metrics({ job, result }) {
  const final = result?.metrics;
  const values = final
    ? {
        equity: final.final_capital,
        return: final.total_return_pct,
        drawdown: final.max_drawdown_pct,
        trades: final.total_trades,
        winrate: final.win_rate,
        fees: result.fees,
      }
    : job?.snapshot || {};
  return (
    <div className="metrics-grid">
      {[
        ["equity", "账户权益", "USDT"],
        ["return", "收益率", "%"],
        ["drawdown", "最大回撤", "%"],
        ["trades", "已平仓回合", ""],
        ["winrate", "胜率", "%"],
        ["fees", "累计手续费", "USDT"],
      ].map(([key, label, unit]) => (
        <div className="metric" key={key}>
          <span>
            {label}
            {unit === "USDT" ? " · USDT" : ""}
          </span>
          <strong
            className={
              key === "return" && values[key] !== undefined
                ? values[key] >= 0
                  ? "positive"
                  : "negative"
                : ""
            }
          >
            {numberText(values[key], key === "trades" ? 0 : key === "fees" ? 4 : 2)}
            {unit !== "USDT" && <small>{unit}</small>}
          </strong>
        </div>
      ))}
    </div>
  );
}
function Trades({ jobId, notify }) {
  const [page, setPage] = useState(1);
  const [rows, setRows] = useState({ items: [], total: 0 });
  useEffect(() => setPage(1), [jobId]);
  useEffect(() => {
    let cancelled = false;
    if (jobId)
      api("/jobs/" + jobId + "/trades?page=" + page)
        .then((value) => {
          if (!cancelled) setRows(value);
        })
        .catch(notify);
    return () => {
      cancelled = true;
    };
  }, [jobId, page]);
  if (!rows.items.length) return <Empty>完成回测后显示平仓记录</Empty>;
  return (
    <>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>开仓时间</th>
              <th>平仓时间</th>
              <th>方向</th>
              <th>均价 / 平仓价</th>
              <th>手续费</th>
              <th>净盈亏</th>
            </tr>
          </thead>
          <tbody>
            {rows.items.map((row, index) => (
              <tr key={index}>
                <td>{timeText(row.entry_time)}</td>
                <td>{timeText(row.exit_time)}</td>
                <td>{row.side === "short" ? "做空" : "做多"}</td>
                <td>
                  {numberText(row.entry_price)} / {numberText(row.exit_price)}
                </td>
                <td>{numberText(row.commission, 4)}</td>
                <td className={row.pnl >= 0 ? "positive" : "negative"}>{numberText(row.pnl, 4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="pagination">
        <span>共 {rows.total} 个平仓回合</span>
        <button disabled={page === 1} onClick={() => setPage(page - 1)}>
          上一页
        </button>
        <span>
          {page} / {Math.ceil(rows.total / 50)}
        </span>
        <button disabled={page * 50 >= rows.total} onClick={() => setPage(page + 1)}>
          下一页
        </button>
      </div>
    </>
  );
}
export function Results({
  form,
  meta,
  go,
  pinned,
  marketState,
  selectMarket,
  job,
  result,
  notify,
  onSave,
  onReport,
  onEnhanced,
  onSync,
}) {
  const [chosen, setTab] = useState(null);
  const tab = chosen || (result?.chart?.bars?.length ? "candles" : "equity");
  const chart = result?.chart;
  const snapshot = result?.snapshot;
  if (!job && form) {
    const interval = form.interval.replace("min", "m");
    const available = pinned?.intervals[interval]?.rows || 0;
    return (
      <div className="stack">
        <section className="panel plan-summary">
          <div className="panel-heading">
            <h2>
              {form.symbol} · {form.interval}
            </h2>
            <span>{meta.strategies.find((s) => s.name === form.strategy)?.display_name}</span>
          </div>
          <div className="facts">
            {[
              ["初始资金 USDT", numberText(form.initial_capital)],
              ["杠杆倍数", form.leverage + "×"],
              ["仓位比例", numberText(form.position_size * 100) + "%"],
              ["样本量", form.data_num + " 根"],
            ].map(([k, v]) => (
              <div key={k}>
                {k}
                <strong>{v}</strong>
              </div>
            ))}
          </div>
          <div className="note">
            {pinned
              ? (pinned.synthetic ? "合成 · " : "历史 · ") +
                pinned.dataset +
                " · " +
                pinned.version.slice(0, 10) +
                " · 可用 " +
                available +
                " 根（含 350 根预热）"
              : "内置策略自动读取本地库，数据不足时可能联网。选择固定快照可离线回测。"}
          </div>
        </section>
        {pinned && available > 0 ? (
          <MarketPanel
            state={{
              ...marketState,
              market: pinned,
              interval,
              intervals: [interval],
              change: () => {},
            }}
          />
        ) : (
          <section className="panel blank">
            <Layers size={29} />
            <h2>{pinned ? "此快照不含该周期" : "选择回测数据"}</h2>
            <span>
              {pinned
                ? "请切换周期或选择其他快照"
                : "按当前配置直接开始回测，或从行情中心载入固定快照。"}
            </span>
            <div className="line wrap">
              {!pinned && marketState.catalog?.length === 0 && (
                <button
                  className="primary"
                  disabled={marketState.pending}
                  onClick={async () => {
                    const m = await marketState.create();
                    if (m) selectMarket(m, "15m");
                  }}
                >
                  载入合成示例
                </button>
              )}
              <button onClick={() => go("markets")}>
                前往行情中心 <ArrowRight size={14} />
              </button>
            </div>
          </section>
        )}
      </div>
    );
  }
  const points = result?.equity || job?.snapshot?.curve || [];
  const ready = Boolean(result?.metrics && !active(job));
  return (
    <div className="results-column">
      <Metrics job={job} result={result} />
      <div className="panel result-panel">
        <div className="result-top">
          <div>
            <h2>
              回测结果{" "}
              {result && (
                <small>
                  {result.configuration?.symbol} · {result.configuration?.interval} ·{" "}
                  {result.strategy}
                </small>
              )}
            </h2>
            {snapshot && (
              <div className="note">
                {snapshot.synthetic ? "合成行情" : "历史行情"} · {snapshot.dataset} ·{" "}
                {snapshot.version.slice(0, 10)}
              </div>
            )}
            <span className="muted">
              {result
                ? numberText(result.bars, 0) +
                  " 根K线 · " +
                  timeText(result.metrics.start_time) +
                  " — " +
                  timeText(result.metrics.end_time)
                : job?.snapshot?.timestamp
                  ? "处理至 " + timeText(job.snapshot.timestamp) + " · 阶段结果"
                  : "选择策略与行情，开始验证"}
            </span>
          </div>
          <div className="result-actions">
            {[
              [FileJson, "保存参数", onSave],
              [ArrowDownToLine, "导出报告", onReport],
              [FlaskConical, "强化回测", onEnhanced],
              [ArrowRight, "载入模拟", onSync],
            ].map(([Icon, label, action]) => (
              <button
                title={label}
                aria-label={label}
                key={label}
                disabled={!ready}
                onClick={action}
              >
                <Icon size={15} />
                <span>{label}</span>
              </button>
            ))}
          </div>
        </div>
        {!ready && <Progress job={job} />}
        <div className="tabs">
          {[
            ...(chart?.bars?.length ? [["candles", "交易图表"]] : []),
            ["equity", "权益曲线"],
            ["drawdown", "回撤"],
            ["trades", "完成交易"],
            ["report", "绩效报告"],
            ["logs", "过程日志"],
          ].map(([key, name]) => (
            <button key={key} className={tab === key ? "selected" : ""} onClick={() => setTab(key)}>
              {name}
            </button>
          ))}
        </div>
        <div className="tab-body">
          {tab === "candles" && chart && (
            <>
              <Klines bars={chart.bars} markers={chart.markers} height={365} />
              <div className="note">末尾 {chart.bars.length} 根 · 箭头标记实际成交 · UTC</div>
            </>
          )}
          {tab === "equity" && (
            <>
              <Chart
                points={points}
                identity={(job?.id || "") + "equity" + (result ? "final" : "live")}
              />
              <div className="chart-caption">
                <span>账户权益 · USDT · 北京时间</span>
                <a href="https://www.tradingview.com/" target="_blank" rel="noreferrer">
                  Charts by TradingView
                </a>
              </div>
            </>
          )}
          {tab === "drawdown" && (
            <Chart
              points={result?.drawdown || []}
              identity={(job?.id || "") + "drawdown"}
              negative
            />
          )}
          {tab === "trades" && <Trades jobId={job?.id} notify={notify} />}
          {tab === "report" &&
            (result?.report_text ? (
              <pre className="report-text">{result.report_text}</pre>
            ) : (
              <Empty>完成回测后生成绩效报告</Empty>
            ))}
          {tab === "logs" && <Logs job={job} />}
        </div>
      </div>
    </div>
  );
}
export function OptimizationResults({ job, result, onApply, onHoldout, onSave }) {
  const rows =
    result?.top_results ||
    [...(job?.trials || [])]
      .filter((row) => Number.isFinite(Number(row.score)))
      .sort((a, b) => b.score - a.score)
      .slice(0, 10);
  const [checked, setChecked] = useState([0, 1, 2]);
  return (
    <div className="panel result-panel">
      <div className="panel-heading">
        <h2>候选参数</h2>
        <button
          onClick={() => onSave(checked.filter((index) => index < rows.length))}
          disabled={!result?.top_results?.length}
        >
          <ArrowDownToLine size={15} />
          保存选中参数
        </button>
      </div>
      <Progress job={job} />
      {rows.length ? (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th></th>
                <th>排名</th>
                <th>得分</th>
                <th>收益率</th>
                <th>最大回撤</th>
                <th>回合</th>
                <th>操作</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row, index) => (
                <React.Fragment key={index}>
                  <tr>
                    <td>
                      <input
                        type="checkbox"
                        checked={checked.includes(index)}
                        onChange={(e) =>
                          setChecked(
                            e.target.checked
                              ? [...checked, index]
                              : checked.filter((value) => value !== index),
                          )
                        }
                      />
                    </td>
                    <td>
                      <span className="rank">{index + 1}</span>
                    </td>
                    <td>{numberText(row.score, 3)}</td>
                    <td className={row.total_return_pct >= 0 ? "positive" : "negative"}>
                      {numberText(row.total_return_pct)}%
                    </td>
                    <td>{numberText(row.max_drawdown_pct)}%</td>
                    <td>{row.total_trades}</td>
                    <td className="action-cell">
                      <button disabled={!result} onClick={() => onApply(row)}>
                        应用回测
                      </button>
                      <button disabled={!result} onClick={() => onHoldout(row)}>
                        独立测试
                      </button>
                    </td>
                  </tr>
                  <tr className="parameter-detail">
                    <td></td>
                    <td colSpan={6}>
                      <details>
                        <summary>查看参数</summary>
                        <div className="parameter-pills">
                          {Object.entries(row.params).map(([key, value]) => (
                            <span key={key}>
                              {key} <b>{String(value)}</b>
                            </span>
                          ))}
                        </div>
                      </details>
                    </td>
                  </tr>
                </React.Fragment>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <Empty>
          {active(job)
            ? "正在搜索，首组有效结果产生后显示排名"
            : job?.status === "completed"
              ? "本次探索没有有效候选，请检查参数范围或成交样本"
              : "运行参数优化后显示候选组合"}
        </Empty>
      )}
      <details className="inline-logs" open={active(job)}>
        <summary>运行日志</summary>
        <Logs job={job} />
      </details>
    </div>
  );
}
export function GenericTable({ rows }) {
  if (!rows?.length) return <Empty>当前没有记录</Empty>;
  const keys = Object.keys(rows[0]).filter((key) => typeof rows[0][key] !== "object");
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            {keys.map((key) => (
              <th key={key}>{key}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>
              {keys.map((key) => (
                <td key={key}>
                  {typeof row[key] === "number" ? numberText(row[key], 4) : String(row[key] ?? "—")}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
