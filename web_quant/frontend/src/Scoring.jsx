import React, { useState } from "react";
import { api, numberText as num } from "./api";
import { describeParams, methodName } from "./Results";

const metrics = {
  return_pct: "净收益率 %",
  max_drawdown_pct: "最大回撤 %",
  trades: "交易数",
  payoff: "盈亏比",
  win_rate: "胜率 %",
  sharpe: "夏普比率",
  risk_return: "风险收益比",
  profit_factor: "利润因子",
};
const objectives = {
  composite: "综合评分",
  return_pct: "纯收益率",
  risk_return: "风险收益比",
  sharpe: "夏普比率",
  payoff: "盈亏比",
  custom: "自定义加权",
};

export function scoreRequest(s) {
  const limits = {};
  for (const [metric, range] of Object.entries(s.bounds)) {
    const entries = Object.entries(range).filter(([, v]) => v !== "");
    if (entries.length)
      limits[metric] = Object.fromEntries(
        entries.map(([k, v]) => [k, Number(v)]),
      );
  }
  const weights =
    s.objective === "custom"
      ? Object.fromEntries(
          Object.entries(s.weights)
            .filter(([, v]) => Number(v) !== 0)
            .map(([k, v]) => [k, Number(v)]),
        )
      : {};
  return { objective: s.objective, weights, limits };
}

function Objective({ value, change, custom = true }) {
  return (
    <label>
      评分标准
      <select
        aria-label={custom ? "评分标准" : "重排标准"}
        value={value}
        onChange={(e) => change(e.target.value)}
      >
        {Object.entries(objectives)
          .filter(([k]) => custom || k !== "custom")
          .map(([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ))}
      </select>
    </label>
  );
}

export function ScoreSettings({ s, update, data, field }) {
  const range = (k, side, title) => (
    <input
      type="number"
      aria-label={metrics[k] + title}
      step={k === "trades" ? 1 : "any"}
      placeholder={title}
      value={s.bounds[k]?.[side] ?? ""}
      onChange={(e) =>
        update({
          bounds: {
            ...s.bounds,
            [k]: { ...s.bounds[k], [side]: e.target.value },
          },
        })
      }
    />
  );
  return (
    <>
      {s.method === "auto" && data?.sampler && (
        <small className="auto-choice">
          自动选用{methodName[data.sampler.method]} · {data.sampler.reason}
          （每组约 {data.sampler.minutes_per_trial.toLocaleString()} 分钟行情）
        </small>
      )}
      {["hybrid","evolution"].includes(s.method) && <small>
        前 5 组随机探索，随后{s.method==="hybrid"?"优先细化训练高分区域":"交叉与变异训练优胜组合"}。建议预算至少 10 组。
      </small>}
      {s.method === "anneal" && (
        <small>
          按参数列表相邻值探索。初温 1，每步降温 3%，只读取第一折训练分。
        </small>
      )}
      <div className="quick-pair">
        <Objective
          value={s.objective}
          change={(objective) => update({ objective })}
        />
        {field("folds", "滚动验证窗口", 1, 100)}
      </div>
      <strong>风险底线 · 强平直接淘汰</strong>
      <small>每段训练和验证都要达标。杠杆始终固定，未达标时不自动放宽。</small>
      <div className="quick-pair">
        {field("minimum", "每折最少交易", 0, 1000000)}
        {field("risk_dd", "每段最大回撤 %", 0.01, 100, "any")}
        {field("leverage", "杠杆倍数", 1, 125)}
        {field("leverage_cap", "杠杆上限", 1, 125)}
      </div>
      {s.objective === "custom" && (
        <div className="score-fields">
          <small>
            正权重奖励，负权重扣分。按原单位加权求和，留空或填 0 可忽略。
          </small>
          <div className="quick-pair">
            {Object.entries(metrics).map(([k, label]) => (
              <label key={k}>
                {label}
                <input
                  type="number"
                  step="any"
                  min="-10000"
                  max="10000"
                  placeholder="权重"
                  aria-label={label + "权重"}
                  value={s.weights[k] ?? ""}
                  onChange={(e) =>
                    update({ weights: { ...s.weights, [k]: e.target.value } })
                  }
                />
              </label>
            ))}
          </div>
        </div>
      )}
      {data?.formula && <small>{data.formula}</small>}
      <details className="score-fields">
        <summary>
          收益与风险限制 ·{" "}
          {Object.keys(scoreRequest(s).limits).length || "不限"}
        </summary>
        <small>每个验证段都须满足。下限、上限均包含端点，留空不限。</small>
        {Object.keys(metrics).map((k) => (
          <div key={k} className="score-range">
            <span>{metrics[k]}</span>
            {range(k, "low", "下限")}
            {range(k, "high", "上限")}
          </div>
        ))}
        <div className="quick-pair">
          {field("seed", "随机种子", 0, 4294967295)}
          {s.objective === "composite" &&
            field("penalty", "回撤权重", 0, 10000, "any")}
        </div>
        <button
          type="button"
          className="bare"
          onClick={() => update({ bounds: {}, minimum: 5, leverage_cap: 3, risk_dd: 20 })}
        >
          恢复默认限制
        </button>
      </details>
    </>
  );
}

const utc = (stamp) =>
  new Date(stamp).toISOString().slice(0, 16).replace("T", " ");
export function Ranking({ report, index, focus }) {
  const {
    ranking,
    eligible,
    closest = [],
    validation_windows: windows = [],
    formula,
  } = report;
  if (!eligible)
    return (
      <section className="near-results">
        <strong>无合格组合</strong>
        <p>以下为最接近要求的候选，仅供分析。点击查看差距与曲线。</p>
        {closest.map((r, i) => (
          <button
            key={r.trial_id}
            aria-pressed={i === index}
            onClick={() => focus(i)}
          >
            {describeParams(r.params)}
            <small>{r.exclusions.join(" · ")}</small>
          </button>
        ))}
      </section>
    );
  if (report.unique === 1) return null;
  return (
    <>
      <div className="quick-line">
        <h3>验证排名 · 前 {ranking.length} 名</h3>
        <small>共 {eligible} 组合格 · 点击查看曲线</small>
      </div>
      {windows.map((w, i) => (
        <small key={w.start} className="validation-date">
          验证 {i + 1}　{utc(w.start)} 至 {utc(w.end)} UTC（不含结束）
        </small>
      ))}
      <div className="quick-table table-scroll">
        <table>
          <thead>
            <tr>
              {[
                "排名",
                "参数",
                "得分",
                "净收益率",
                "最大回撤",
                "期末 USDT",
                "盈亏比",
                "夏普",
                "交易数",
              ].map((k) => (
                <th key={k}>{k}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {ranking.slice(0, 10).map((r, i) => {
              const cells = (key, digits = 2, suffix = "") =>
                r.folds.map((f, j) => {
                  const grade = r.validation_scores?.[j];
                  const value = grade?.metrics?.[key] ?? f.validation[key];
                  return (
                    <div key={j} title={grade?.missing?.[key]}>
                      {value == null ? "—" : num(value, digits) + suffix}
                    </div>
                  );
                });
              return (
                <tr
                  key={r.trial_id}
                  data-selected={i === index}
                  onClick={() => focus(i)}
                >
                  <td>{i + 1}</td>
                  <td>
                    <button className="bare" aria-pressed={i === index}>
                      {describeParams(r.params)}
                    </button>
                  </td>
                  <td>
                    <b>{num(r.score, 4)}</b>
                  </td>
                  <td>{cells("return_pct", 2, "%")}</td>
                  <td>{cells("max_drawdown_pct", 2, "%")}</td>
                  <td>{cells("final")}</td>
                  <td>{cells("payoff")}</td>
                  <td>{cells("sharpe")}</td>
                  <td>{cells("trades", 0)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <small>
        {formula || "净收益率 − 回撤权重 × 最大回撤"}
        {report.plan.split.folds > 1 ? " · 各折分行展示，得分取算术平均" : ""}
      </small>
    </>
  );
}

export function Breakdown({ row }) {
  if (!row?.validation_scores) return null;
  return (
    <details className="score-details">
      <summary>评分明细与未定义指标</summary>
      {row.validation_scores.map((g, i) => (
        <div key={i}>
          <p>
            验证 {i + 1} · 得分 {num(g.score, 4)} · 利润因子{" "}
            {num(g.metrics.profit_factor)} · 盈亏比 {num(g.metrics.payoff)} ·
            夏普 {num(g.metrics.sharpe)}
          </p>
          <small>
            分项贡献　
            {Object.entries(g.contributions)
              .map(([k, v]) => metrics[k] + " " + num(v, 4))
              .join(" · ")}
          </small>
          {Object.entries(g.missing).map(([k, reason]) => (
            <div key={k}>
              {metrics[k]}未定义（{reason}）
            </div>
          ))}
        </div>
      ))}
    </details>
  );
}

export function Compare({ report }) {
  const [objective, change] = useState("return_pct"),
    [answer, show] = useState(null),
    [busy, wait] = useState(false);
  async function submit() {
    wait(true);
    try {
      show(
        await api("/research/searches/" + report.plan.study_id + "/rerank", {
          method: "POST",
          body: { objective, limits: report.plan.scoring?.limits || {} },
        }),
      );
    } catch (e) {
      show({ error: e.message });
    } finally {
      wait(false);
    }
  }
  return (
    <details className="score-details">
      <summary>用其他标准重排 · 不重新回测</summary>
      <small>
        保留本次筛选条件。只比较已完成的验证结果，不改变原榜单、封存或后续提案。
      </small>
      <div className="quick-line">
        <Objective
          value={objective}
          change={(v) => {
            change(v);
            show(null);
          }}
          custom={false}
        />
        <button disabled={busy} onClick={submit}>
          {busy ? "正在计算" : "比较前十名"}
        </button>
      </div>
      {answer?.error && <p role="alert">{answer.error}</p>}
      {answer?.ranking && (
        <>
          <p>
            {answer.formula} · {answer.eligible} 组合格
          </p>
          {answer.ranking.map((r, i) => (
            <div className="quick-line" key={r.trial_id}>
              <span>
                {i + 1}　{describeParams(r.params)}
              </span>
              <b>{num(r.score, 4)}</b>
            </div>
          ))}
          {answer.closest.map((r) => (
            <p key={r.trial_id}>
              {describeParams(r.params)} · {r.exclusions.join(" · ")}
            </p>
          ))}
        </>
      )}
    </details>
  );
}
