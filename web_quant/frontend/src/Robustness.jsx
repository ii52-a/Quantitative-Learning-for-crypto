import React, { useState, useEffect } from "react";
import { api, numberText as num } from "./api";

function Results({ data }) {
  return (
    <>
      <strong>
        有效 {data.eligible} / {data.completed} · Pareto 前沿 {data.pareto_count}
      </strong>
      <span className="muted">前沿优先，其次按验证分扣除跨折波动排名。封存仍按原验证排名。</span>
      <span>
        排除原因可重复 · 单折笔数 {data.excluded.per_fold_trades || 0} · 排名限制 {data.excluded.ranking_constraints || 0} · 总笔数{" "}
        {data.excluded.total_trades || 0} · 最差折 {data.excluded.worst_fold || 0}
      </span>
      <div className="research-scroll">
        <table>
          <thead>
            <tr>
              {[
                "候选",
                "稳健分",
                "平均净收益率 %",
                "最差折 %",
                "标准差",
                "最大回撤 %",
                "验证笔数",
                "邻域数",
                "邻域最差分",
              ].map((k) => (
                <th key={k}>{k}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.ranking.map((r) => {
              const v = r.validation;
              return (
                <tr key={r.trial_id}>
                  <td>
                    {r.pareto ? "★ " : ""}
                    {r.trial_id.slice(0, 8)}
                  </td>
                  <td>{num(v.robust_score, 4)}</td>
                  <td>{num(v.mean_return_pct, 4)}</td>
                  <td>{num(v.worst_return_pct, 4)}</td>
                  <td>{num(v.return_std_pct, 4)}</td>
                  <td>{num(v.max_drawdown_pct, 4)}</td>
                  <td>{v.total_trades}</td>
                  <td>{r.neighborhood.observed}</td>
                  <td>{num(r.neighborhood.worst_score, 4)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {data.ranking.map((r) => (
        <details key={r.trial_id}>
          <summary>{r.trial_id.slice(0, 8)} · 费率冲击后的平均验证净收益率</summary>
          {r.fee_shocks.map((f, i) => (
            <div key={i}>
              {f.multiplier}× · {num(f.mean_return_pct, 4)}% · 变化 {num(f.delta_pct_points, 4)} 个百分点
            </div>
          ))}
          {r.stress?.map((s, i) => (
            <div key={i}>
              压力情景第 {i + 1} 折 · 净收益率 {num(s.return_pct)}% · 强平 {s.liquidations} 次 · 限量{" "}
              {s.capped_entries} 次 · 资金费 {num(s.funding_paid, 4)} USDT
            </div>
          ))}
          <p>
            合约规格取自{r.cost_sources?.filters === "target" ? "目标合约" : "原研究"}，
            费用和滑点沿用原研究。资金费按{r.costs?.risk?.funding ? "目标历史序列" : "原研究固定费率"}计算。
          </p>
          <pre>{JSON.stringify(r, null, 2)}</pre>
        </details>
      ))}
      <details>
        <summary>本次假设及版本</summary>
        <pre>{JSON.stringify(data.config, null, 2)}</pre>
      </details>
    </>
  );
}

export function Robustness({ report, notify }) {
  const [audit, setAudit] = useState(null);
  const [poll, setPoll] = useState(0);
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [total, setTotal] = useState("1");
  const [floor, setFloor] = useState("");
  const [shock, setShock] = useState("1.5,2");
  const [stress, setStress] = useState(false);
  const [markets, setMarkets] = useState([]);
  const [dataset, setDataset] = useState("");
  const [start, setStart] = useState("");
  const [filters, setFilters] = useState(null);
  const [funding, setFunding] = useState(null);
  const [confirmation, setConfirmation] = useState("");
  const path = "/research/searches/" + report.plan.study_id;
  const target = markets.find((m) => m.dataset === dataset);
  const sealed = Boolean(report.final);
  useEffect(() => {
    const controller = new AbortController();
    const options = { signal: controller.signal };
    api(path + "/audit", options)
      .then(setAudit)
      .catch((e) => {
        if (!controller.signal.aborted) notify(e);
      });
    if (sealed)
      api("/research/markets", options)
        .then((rows) => setMarkets(rows.filter((m) => m.symbol !== report.market.symbol)))
        .catch((e) => {
          if (!controller.signal.aborted) notify(e);
        });
    return () => controller.abort();
  }, [path, poll, sealed, report.completed]);

  async function run(verify) {
    setBusy(true);
    try {
      if (!verify && (!total || shock.split(",").some((n) => !n.trim() || !Number.isFinite(Number(n)))))
        throw Error("请填写交易笔数和用逗号分隔的费率倍数");
      const terms = verify && filters ? JSON.parse(await filters.text()) : undefined;
      if (terms === null) throw Error("请提供包含 tick、step、min_notional 的目标合约规格");
      const body = verify
        ? {
            confirm_study: confirmation,
            market: {
              filters: terms,
              dataset, version: target.version, start: Date.parse(start + "Z"),
              ...(report.plan.costs?.risk?.funding && funding ? { funding: JSON.parse(await funding.text()) } : {}),
            },
          }
        : {
            min_total_trades: Number(total),
            worst_fold_floor_pct: floor === "" ? null : Number(floor),
            fee_multipliers: shock.split(",").map(Number),
            stress: stress ? {} : null,
          };
      const response = await api(path + (verify ? "/verify" : "/robustness"), {
        method: "POST",
        body,
        timeoutMs: 120000,
      });
      if (verify) {
        setPoll((n) => n + 1);
        setConfirmation("");
      } else setData(response);
    } catch (e) {
      notify(e);
    } finally {
      setBusy(false);
    }
  }
  const overlaps = audit && [...audit.holdout_overlaps, ...audit.development_on_holdout];
  return (
    <>
      <details>
        <summary>稳健性分析与费用冲击</summary>
        <div className="study-section">
          <div className="rule-line">
            <label>
              验证总笔数下限
              <input type="number" min="0" value={total} onChange={(e) => setTotal(e.target.value)} />
            </label>
            <label>
              最差折下限 %
              <input
                type="number"
                placeholder="不限"
                value={floor}
                onChange={(e) => setFloor(e.target.value)}
              />
            </label>
            <label>
              费率倍数
              <input value={shock} onChange={(e) => setShock(e.target.value)} />
            </label>
          </div>
          <label>
            <input type="checkbox" checked={stress} onChange={(e) => setStress(e.target.checked)} />
            附加逐仓压力情景
          </label>
          {stress && (
            <span className="muted">
              维持保证金率 0.5% · 强平罚金 50 bps · 每 8 小时 1 bps 资金费 · 入场最多使用成交当分钟总量的
              1%
            </span>
          )}
          <button disabled={busy || !report.completed} onClick={() => run(false)}>
            计算验证段稳健性
          </button>
          {data &&
            (data.completed === report.completed ? (
              <Results data={data} />
            ) : (
              <span>候选数量已变动，请重新计算。</span>
            ))}
        </div>
      </details>
      <div className="research-job">
        <span className={overlaps?.length ? "negative" : "muted"}>
          {overlaps ? "留出区间重叠记录 · " + overlaps.length : "正在核对留出区间"}
        </span>
        <button onClick={() => setPoll((n) => n + 1)}>重新核对</button>
      </div>
      {audit && (
        <p className={audit.independent ? "muted" : "negative"}>
          {audit.independent ? "已封存且未发现已知接触" : "不能确认独立性"}
          {Object.entries(audit.evidence || {}).map(([key, count]) => " · " + key + " " + count)}
          {audit.repeated_test && " · 重复测试不新增独立证据"}
        </p>
      )}
      {audit?.unknown_sources?.length > 0 && <p className="negative">
        有 {audit.unknown_sources.length} 份历史文件来源待核对，无法确认独立性。
      </p>}
      {overlaps?.length > 0 && (
        <details>
          <summary>存在样本复用风险，请核对后再解释测试结果</summary>
          <pre>
            {JSON.stringify(
              { holdout: audit.holdout_overlaps, development: audit.development_on_holdout },
              null,
              2,
            )}
          </pre>
        </details>
      )}
      {audit?.external?.map((r) => (
        <details key={r.id}>
          <summary>
            独立测试 · {r.market.symbol} · {r.market.source}
            {r.market.synthetic ? " · 合成" : ""} · {num(r.test.return_pct, 4)}%
          </summary>
          <p>
            合约规格取自{r.cost_sources?.filters === "target" ? "目标合约" : "原研究"}，
            费用和滑点沿用原研究。资金费按{r.costs?.risk?.funding ? "目标历史序列" : "原研究固定费率"}计算。
          </p>
          <pre>{JSON.stringify(r, null, 2)}</pre>
        </details>
      ))}
      {sealed && (
        <details>
          <summary>跨市场独立验证</summary>
          <div className="study-section">
            <span>
              仅使用封存胜出者。结果将永久记录，不能复用同一标的的重叠区间。使用原周期、费用与测试长度。
            </span>
            <select value={dataset} aria-label="独立市场" onChange={(e) => {
              setDataset(e.target.value);
              setFilters(null);
              setFunding(null);
            }}>
              <option value="">选择其他标的的快照</option>
              {markets.map((m) => (
                <option key={m.dataset} value={m.dataset}>
                  {m.dataset} · {m.symbol} · {m.source}
                  {m.synthetic ? " · 合成" : ""}
                </option>
              ))}
            </select>
            <code>{target?.version}</code>
            <label>目标合约规格 JSON（tick、step、min_notional）
              <input key={"filters" + dataset} type="file" accept=".json" onChange={e => setFilters(e.target.files[0])} />
            </label>
            <small>未上传时沿用原研究的合约精度与最小开仓金额，费用和滑点保持原假设。</small>
            {report.plan.costs?.risk?.funding && (
              <label>目标合约历史资金费 JSON
                <input key={"funding" + dataset} type="file" accept=".json" onChange={e => setFunding(e.target.files[0])} />
              </label>
            )}
            <label>
              测试起点 UTC
              <input type="datetime-local" value={start} onChange={(e) => setStart(e.target.value)} />
            </label>
            <label>
              输入研究 ID 确认
              <input value={confirmation} onChange={(e) => setConfirmation(e.target.value)} />
            </label>
            <button
              disabled={busy || !target || !start || confirmation !== report.plan.study_id}
              onClick={() => run(true)}
            >
              验证封存策略
            </button>
          </div>
        </details>
      )}
    </>
  );
}
