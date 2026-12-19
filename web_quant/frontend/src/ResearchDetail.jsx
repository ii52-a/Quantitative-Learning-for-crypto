import { SaveCandidate } from "./SavedStrategies";
import { SideStats, modes } from "./Direction";
import { Breakdown } from "./Scoring";
import { Outcome, Validation, describeParams, methodName } from "./Results";
import { Robustness } from "./Robustness";
import React, { useEffect, useState } from "react";
import { api, numberText as num } from "./api";

const utc = (ms) => new Date(ms).toISOString().slice(0, 19).replace("T", " ");
const colors = ["#47dcbc", "#94a9ff"];
const orderNames = {1:"开多", "-1":"开空", 2:"平空", "-2":"平多", 3:"反手做多", "-3":"反手做空"};
const letters = ["A", "B"];
const format = (value) => JSON.stringify(value, null, 2);

export function Pager({ page, setPage, more }) {
  return (
    <div className="research-job">
      <button disabled={!page} onClick={() => setPage(page - 1)}>
        上一页
      </button>
      <span className="muted">第 {page + 1} 页</span>
      <button disabled={!more} onClick={() => setPage(page + 1)}>
        下一页
      </button>
    </div>
  );
}

function Plot({ title, data, field, cursor }) {
  const values = data.flatMap((d) => d[field]);
  const low = Math.min(...values),
    high = Math.max(...values);
  const x = (i) => (i * 600) / Math.max(1, data[0].times.length - 1);
  const y = (v) => 92 - (84 * (v - low)) / (high - low || 1);
  return (
    <div>
      <div className="rule-line">
        <strong>{title}</strong>
        {data.map((d, i) => (
          <span key={i} style={{ color: colors[i] }}>
            {letters[i]} {num(d[field][cursor], 3)}
          </span>
        ))}
        <small className="muted">
          范围 {num(low)} – {num(high)}
        </small>
      </div>
      <svg
        className="trace"
        viewBox="0 0 600 100"
        preserveAspectRatio="none"
        role="img"
        aria-label={title}
      >
        {[8, 50, 92].map((v) => (
          <path key={v} stroke="#2c333a" d={"M0 " + v + "h600"} />
        ))}
        {data.map((d, i) => (
          <polyline
            key={i}
            fill="none"
            stroke={colors[i]}
            strokeWidth="1.5"
            points={d[field].map((v, k) => x(k) + "," + y(v)).join(" ")}
          />
        ))}
        <path stroke="#e7edf4" strokeDasharray="3" d={"M" + x(cursor) + " 0v100"} />
      </svg>
    </div>
  );
}

export function Replay({ paths, folds = 0, initialFold = 0 }) {
  const [data, setData] = useState([]);
  const [error, setError] = useState("");
  const [cursor, setCursor] = useState(0);
  const [segment, setSegment] = useState("validation");
  const [fold, setFold] = useState(initialFold);
  const [page, setPage] = useState(0);
  const base = paths.join(",");
  useEffect(() => {
    const ctrl = new AbortController();
    setError("");
    setData([]);
    setCursor(0);
    const query = "?offset=" + page * 1000 + (folds ? "&fold=" + fold + "&segment=" + segment : "");
    Promise.all(
      paths.map((p) => api("/research/" + p + query, { signal: ctrl.signal, timeoutMs: 120000 })),
    )
      .then((result) => {
        if (!ctrl.signal.aborted) setData(result);
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) setError(e.message);
      });
    return () => ctrl.abort();
  }, [base, fold, segment, page]);
  const first = data[0];
  return (
    <div className="study-section">
      <div className="rule-line">
        <strong>固定版本回放</strong>
        {folds > 0 && (
          <>
            <select
              aria-label="回放分段"
              value={segment}
              onChange={(e) => {
                setSegment(e.target.value);
                setPage(0);
              }}
            >
              <option value="validation">验证段</option>
              <option value="train">训练段</option>
            </select>
            <select
              aria-label="回放折"
              value={fold}
              onChange={(e) => {
                setFold(+e.target.value);
                setPage(0);
              }}
            >
              {Array.from({ length: folds }, (_, i) => (
                <option value={i} key={i}>
                  第 {i + 1} 折
                </option>
              ))}
            </select>
          </>
        )}
      </div>
      {error ? (
        <span className="negative">{error}</span>
      ) : !first ? (
        "读取行情并核对汇总…"
      ) : (
        <>
          <div className="muted">
            各周期预热 {first.warmup} 根 · 收盘信号，下一根开盘执行 · 时间均为 UTC 开盘时间
          </div>
          {data.map((d,i)=><div key={i} style={{overflow:"auto",maxHeight:220}}>
            <strong>{letters[i]} · 当前页成交 {d.fills?.length || 0} 笔</strong>
            {d.fills?.length>0 && <table><thead><tr><th>成交时间 UTC</th><th>操作</th><th>成交价</th><th>数量</th><th>手续费</th></tr></thead>
            <tbody>{d.fills.map((f,j)=><tr key={j}><td>{new Date(f.minute).toISOString().slice(0,16).replace("T"," ")}</td><td>{f.reason==="entry"?"开仓":"平仓"}</td><td>{f.price}</td><td>{f.qty}</td><td>{f.fee}</td></tr>)}</tbody></table>}
          </div>)}
          <Plot title="收盘价" data={[first]} field="close" cursor={cursor} />
          <div className="study-section">
            {data.map((d, i) => (
              <div key={i}>
                <small className="muted">{letters[i]} · 买入 ↑ / 卖出 ↓</small>
                <svg
                  className="event-strip"
                  viewBox="0 0 1000 28"
                  preserveAspectRatio="none"
                  role="img"
                  aria-label={letters[i] + " 信号时间线"}
                >
                  <path d="M0 14H1000" stroke="#455565" />
                  {d.events.map(
                    (signal, j) =>
                      signal !== 0 && (
                        <line
                          key={j}
                          x1={((j + 0.5) * 1000) / d.events.length}
                          x2={((j + 0.5) * 1000) / d.events.length}
                          y1={14}
                          y2={signal > 0 ? 0 : 28}
                          stroke={signal > 0 ? colors[0] : "#ed9687"}
                          strokeWidth={2}
                        />
                      ),
                  )}
                </svg>
              </div>
            ))}
          </div>
          <Plot title="权益 USDT" data={data} field="equity" cursor={cursor} />
          <Plot title="回撤 %" data={data} field="drawdown" cursor={cursor} />
          <input
            className="scrub"
            aria-label="逐根回放"
            type="range"
            min="0"
            max={first.times.length - 1}
            value={cursor}
            onChange={(e) => setCursor(+e.target.value)}
          />
          <div className="research-job">
            <button disabled={!cursor} onClick={() => setCursor(cursor - 1)}>
              前一根
            </button>
            <code>{utc(first.times[cursor])}</code>
            <button
              disabled={cursor === first.times.length - 1}
              onClick={() => setCursor(cursor + 1)}
            >
              后一根
            </button>
          </div>
          {data.map((d, i) => (
            <div className="study-section" key={i}>
              <strong style={{ color: colors[i] }}>
                {letters[i]} ·{" "}
                {orderNames[d.events[cursor]] || "无委托"}
                {" · "}净收益率 {num(d.summary.return_pct)}% · {d.summary.trades} 笔 · 手续费{" "}
                {num(d.summary.fees)} USDT
              </strong>
              <div className="rule-line">
                {Object.entries(d.conditions).map(([name, flags]) => (
                  <code key={name} className={flags[cursor] ? "positive" : "muted"}>
                    {flags[cursor] ? "✓ " : "× "}
                    {name}
                  </code>
                ))}
              </div>
              <SideStats data={d.summary.isolated} />
              {d.strategy && (
                <details>
                  <summary>已展开条件</summary>
                  <pre>{format(d.strategy)}</pre>
                </details>
              )}
              <details>
                <summary>本页涉及的成交 · {d.trades.length} 笔</summary>
                <div className="research-scroll">
                  <table>
                    <thead>
                      <tr>
                        {["方向","开仓 UTC", "开仓价", "平仓 UTC", "平仓价", "手续费", "盈亏"].map((n) => (
                          <th key={n}>{n}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {d.trades.map((t, j) => (
                        <tr key={j}>
                          <td>{t.side === "short" ? "空" : "多"}</td>
                          <td>{utc(t.open_time)}</td>
                          <td>{num(t.open)}</td>
                          <td>{utc(t.close_time)}</td>
                          <td>{num(t.close)}</td>
                          <td>{num(t.fee, 4)}</td>
                          <td>{num(t.pnl, 4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </details>
            </div>
          ))}
          {first.summary.bars > 1000 && (
            <Pager page={page} setPage={setPage} more={(page + 1) * 1000 < first.summary.bars} />
          )}
        </>
      )}
    </div>
  );
}

export function Heatmap({ report }) {
  const space = report.plan.space;
  const keys = Object.keys(space);
  const [x, setX] = useState(keys[0]);
  const [y, setY] = useState(keys[1] || keys[0]);
  const [rows, setRows] = useState([]);
  const [error, setError] = useState("");
  useEffect(() => {
    const ctrl = new AbortController();
    setRows([]);
    setError("");
    api(
      "/research/searches/" + report.plan.study_id + "/heatmap?" + new URLSearchParams({ x, y }),
      {
        signal: ctrl.signal,
      },
    )
      .then((r) => {
        if (!ctrl.signal.aborted) setRows(r);
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) setError(e.message);
      });
    return () => ctrl.abort();
  }, [x, y, report.completed]);
  const scores = rows.map((r) => r.score),
    low = Math.min(...scores),
    high = Math.max(...scores);
  const lookup = new Map(rows.map((r) => [r.x + "," + r.y, r]));
  const single = x === y;
  const [page, setPage] = useState(0);
  const large = space[x].length > 40 || (!single && space[y].length > 40);
  function cell(r) {
    if (!r) return <td>—</td>;
    const f = (r.score - low) / (high - low || 1);
    return (
      <td
        style={{ background: "rgba(146,222,140," + (0.08 + 0.45 * f) + ")" }}
        title={r.count + " 个候选"}
      >
        {num(r.score, 3)}
      </td>
    );
  }
  return (
    <details>
      <summary>参数热力图 · 每格最高验证分</summary>
      <div className="rule-line">
        {[x, y].map((v, i) => (
          <label key={i}>
            {i ? "纵轴" : "横轴"}
            <select
              value={v}
              onChange={(e) => {
                (i ? setY : setX)(e.target.value);
                setPage(0);
              }}
            >
              {keys.map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
        ))}
        <span className="muted">亮色分数较高 · — 未入榜或未评估</span>
      </div>
      {error ||
        (!rows.length ? (
          "暂无有效组合"
        ) : (
          <div className="research-scroll">
            {large ? (
              <>
                <table>
                  <tbody>
                    {rows.slice(page * 40, page * 40 + 40).map((r, i) => (
                      <tr key={i}>
                        <td>{JSON.stringify(space[x][r.x])}</td>
                        <td>{JSON.stringify(space[y][r.y])}</td>
                        {cell(r)}
                      </tr>
                    ))}
                  </tbody>
                </table>
                <Pager page={page} setPage={setPage} more={(page + 1) * 40 < rows.length} />
              </>
            ) : (
              <table>
                <thead>
                  <tr>
                    <th>{single ? x : y + " / " + x}</th>
                    {space[x].map((v, i) => (
                      <th key={i}>{JSON.stringify(v)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {(single ? ["分数"] : space[y]).map((v, i) => (
                    <tr key={i}>
                      <th>{JSON.stringify(v)}</th>
                      {space[x].map((_, j) => (
                        <React.Fragment key={j}>
                          {cell(lookup.get(j + "," + (single ? j : i)))}
                        </React.Fragment>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        ))}
    </details>
  );
}

export function SearchDetail({
  validating,
  go,
  report,
  copy,
  submit,
  busy,
  refresh,
  notify,
  page,
  setPage,
  history,
  setHistory,
  rows,
}) {
  const { plan, market, completed, unique, eligible, final } = report;
  const [budget, setBudget] = useState(Math.min(unique, Math.max(completed + 1, plan.budget)));
  const [selected, setSelected] = useState([]);
  const [confirm, setConfirm] = useState("");
  const [saving, setSaving] = useState(false);
  const base = "searches/" + plan.study_id;
  const { train, validation, folds, test } = plan.split;
  const { fee_rate, slippage_bps, leverage } = plan.costs;
  async function seal() {
    setSaving(true);
    try {
      await api("/research/" + base + "/finalize", {
        method: "POST",
        body: { confirm_study: confirm },
        timeoutMs: 120000,
      });
      refresh();
    } catch (e) {
      notify(e);
    } finally {
      setSaving(false);
    }
  }
  return (
    <>
      <div className="research-job">
        <h2>{plan.study_id}</h2>
        <button onClick={copy}>复制为新研究</button>
      </div>
      <strong>{plan.hypothesis}</strong>
      {!validating && page===0 && !history && rows.length>0 && (
        <div><small>{unique===1?"回测结果":"验证排名第一"}</small>
        <Validation key={rows[0].trial_id} row={rows[0]}/></div>
      )}
      {!eligible && completed>0 && !history && !validating && <p>没有符合条件的组合。切换到「全部候选」查看交易次数和风险状态。</p>}
      <div className="study-facts">
        <span>
          {market.source} · {market.synthetic ? "合成" : "历史"} · {market.symbol} ·{" "}
          {[market.interval, ...market.higher].join(" / ")}
        </span>
        <span>
          {methodName[report.sampler?.method || plan.method]} · {completed} / {Math.min(plan.budget, unique)} 个候选 ·{" "}
          {final ? "已封存" : "未封存"}
        </span>
        <progress value={completed} max={Math.min(plan.budget, unique)} />
        <details>
          <summary>样本、版本与交易成本</summary>
          <div className="study-section">
            <span>{report.formula} · {report.sampler?.reason}</span>
            <span>来源 {report.created_via} · {plan.origin}</span>
            <code>
              {market.dataset} · {market.version}
            </code>
            <span>
              UTC {utc(market.start)} 至 {utc(market.end_exclusive)}（不含）
            </span>
            <span>
              预热 300 · 训练 {train} · 验证 {validation} × {folds} · 测试 {test}（自{" "}
              {utc(market.test_start)}）
            </span>
            <span>
              杠杆 {leverage}× · 费率 {num(fee_rate * 100, 4)}% · 滑点 {slippage_bps} bps
            </span>
            <span>
              {plan.method} · 种子 {plan.seed} · 已完成 {completed} /{" "}
              {Math.min(plan.budget, unique)} · 请求 {plan.budget} · 去重后 {unique}
            </span>
          </div>
        </details>
      </div>
      <div className="rule-line">
        <button onClick={() => go(validating ? "research" : "robust")}>
          {validating ? "返回候选对比" : "检验稳健性"}
        </button>
      </div>
      {!validating && (
        <>
          {!final && completed < unique && (
            <div className="rule-line">
              <label>
                累计预算
                <input
                  type="number"
                  min={completed + 1}
                  max={Math.min(unique,50000)}
                  value={budget}
                  onChange={(e) => setBudget(e.target.value)}
                />
              </label>
              <button
                disabled={busy || budget <= completed || budget > Math.min(unique,50000)}
                onClick={() => submit(base + "/resume", { budget: Number(budget) })}
              >
                续跑
              </button>
            </div>
          )}
          <div className="rule-line">
            <button
              aria-pressed={!history}
              onClick={() => {
                setPage(0);
                setHistory(false);
              }}
            >
              验证排名 · {eligible}
            </button>
            <button
              aria-pressed={history}
              onClick={() => {
                setPage(0);
                setHistory(true);
              }}
            >
              全部候选 · {completed}
            </button>
          </div>
          <span className="muted">
            选择一到两个候选回放。每折验证至少 {plan.min_trades} 笔。
            {report.formula || ("净收益率 − " + plan.drawdown_weight + " × 最大回撤")}，多折取平均。
          </span>
          {rows.map((r, i) => {
            const index = selected.findIndex((s) => s.trial_id === r.trial_id);
            return (
              <div className="candidate" key={r.trial_id}>
                <button
                  aria-pressed={index >= 0}
                  disabled={index < 0 && selected.length === 2}
                  onClick={() =>
                    setSelected(
                      index >= 0
                        ? selected.filter((s) => s.trial_id !== r.trial_id)
                        : [...selected, r],
                    )
                  }
                >
                  {index < 0 ? "回放" : letters[index]}
                </button>
                <details>
                  <summary>
                    <strong>
                      {history ? "候选 " : "#"}
                      {page * 10 + i + 1}
                    </strong>
                    <span className="param-value">{modes[r.folds[0].validation.isolated.direction]}</span>
                    <span className="score">得分 {num(r.score, 4)}</span>
                    {r.evaluation_id && <span className="muted">{r.reused ? "已复用" : "新计算"}</span>}
                    <span className="param-value">{describeParams(r.params)}</span>
                    <span>验证净收益率 {r.folds.map(f=>num(f.validation.return_pct)+"%").join(" / ")}</span>
                  </summary>
                  {r.metrics_replayed && <p>沿用历史映射，已复算补齐指标。</p>}
                  <Breakdown row={r}/>
                  <div className="research-scroll">
                    <table>
                      <thead>
                        <tr>
                          {["折", "训练净收益率 %", "验证净收益率 %", "回撤 %", "交易数", "手续费 USDT"].map(
                            (k) => (
                              <th key={k}>{k}</th>
                            ),
                          )}
                        </tr>
                      </thead>
                      <tbody>
                        {r.folds.map(({ train: t, validation: v }, index) => (
                          <tr key={index}>
                            <td>{index + 1}</td>
                            <td>{num(t.return_pct)}</td>
                            <td className={v.return_pct >= 0 ? "positive" : "negative"}>
                              {num(v.return_pct)}
                            </td>
                            <td>{num(v.max_drawdown_pct)}</td>
                            <td>{v.trades}</td>
                            <td>{num(v.fees)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  {r.folds.map((f,j) => (
                    <div className="rule-line" key={j}>验证 {j+1}<SideStats data={f.validation.isolated} /></div>
                  ))}
                  <SaveCandidate row={r} go={go}/>
                  <details>
                    <summary>原始记录</summary>
                    <code>{r.trial_id}</code>
                    {r.evaluation_id && <pre>quant search lookup {r.evaluation_id} --json</pre>}
                    <pre>{format({params:r.params,folds:r.folds})}</pre>
                  </details>
                </details>
                {!r.eligible && (
                  <span className="negative">
                    未入榜 · {r.exclusions?.length ? r.exclusions.join(" · ") : r.folds.some(f=>[f.train, f.validation].some(m=>m.isolated.status!=="completed"))
                      ? "训练或验证出现强平 / 风控终止" : <>第{" "}
                    {r.folds
                      .flatMap((f, j) => (f.validation.trades < plan.min_trades ? [j + 1] : []))
                      .join("、")}{" "}
                    折交易数不足</>}
                  </span>
                )}
              </div>
            );
          })}
          <Pager
            page={page}
            setPage={setPage}
            more={(page + 1) * 10 < (history ? completed : eligible)}
          />
          {selected.length > 0 && (
            <>
              <div className="rule-line">
                {selected.map((r, i) => (
                  <button
                    key={r.trial_id}
                    style={{ color: colors[i] }}
                    onClick={() => setSelected(selected.filter((s) => s.trial_id !== r.trial_id))}
                  >
                    {letters[i]} · {r.trial_id.slice(0, 8)} ×
                  </button>
                ))}
              </div>
              <div className="research-scroll">
                <table>
                  <thead>
                    <tr>
                      {["候选", "折", "训练净收益率 %", "验证净收益率 %", "回撤 %", "笔数", "手续费 USDT"].map(
                        (k) => (
                          <th key={k}>{k}</th>
                        ),
                      )}
                    </tr>
                  </thead>
                  <tbody>
                    {selected.map((r, i) =>
                      r.folds.map(({ train: t, validation: v }, j) => (
                        <tr key={i + "-" + j}>
                          <td>{letters[i]}</td>
                          <td>{j + 1}</td>
                          <td>{num(t.return_pct)}</td>
                          <td>{num(v.return_pct)}</td>
                          <td>{num(v.max_drawdown_pct)}</td>
                          <td>{v.trades}</td>
                          <td>{num(v.fees)}</td>
                        </tr>
                      )),
                    )}
                  </tbody>
                </table>
              </div>
              <Replay
                folds={folds}
                paths={selected.map((s) => base + "/trials/" + s.trial_id + "/replay")}
              />
            </>
          )}
          {Object.keys(plan.space).length > 0 && <Heatmap report={report} />}
        </>
      )}
      {validating && (
        <>
          <Robustness report={report} notify={notify} />
          {final ? (
            <details>
              <summary>已封存 · 测试结果只读</summary>
              <Outcome data={final.test}/>
              <details><summary>原始记录</summary><pre>{format(final)}</pre></details>
            </details>
          ) : !test ? <p>本次学习未预留测试段，无法封存。</p> : (
            <details>
              <summary>结束探索并封存</summary>
              <p>
                仅对验证第一名执行最终测试。封存后 CLI 和 Web
                均无法追加候选。请勿根据测试结果调整同一留出区间的参数。
              </p>
              <div className="rule-line">
                <input
                  className="grow"
                  placeholder="输入完整研究 ID 确认"
                  value={confirm}
                  onChange={(e) => setConfirm(e.target.value)}
                />
                <button
                  className="stop"
                  disabled={busy || saving || !eligible || confirm !== plan.study_id}
                  onClick={seal}
                >
                  确认封存
                </button>
              </div>
            </details>
          )}
        </>
      )}
    </>
  );
}
