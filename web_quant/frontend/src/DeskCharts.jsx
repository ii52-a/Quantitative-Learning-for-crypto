import React, { useEffect, useState } from "react";
import { api, numberText as num } from "./api";
import { labels } from "./Results";
const utc = (ms) => new Date(ms).toISOString().slice(0, 16).replace("T", " ");
const colors = ["#38d7b0", "#92a9ff"];

function Chart({ series, title, times, marks = [], unit = "" }) {
  const values = series.flatMap((s) => s.values).filter(Number.isFinite);
  const lo = Math.min(...values),
    hi = Math.max(...values);
  const x = (i) => 10 + (680 * i) / Math.max(1, times.length - 1);
  const y = (v) => (hi === lo ? 68 : 126 - (114 * (v - lo)) / (hi - lo));
  const [pos, set] = useState(null);
  const i = Math.min(pos ?? times.length - 1, times.length - 1);
  if (!values.length) return null;
  return (
    <div className="desk-chart">
      <div className="quick-line">
        <strong>
          {title} {unit}
        </strong>
        <small>{times[i]}</small>
      </div>
      <div>
        {series.map(({ name, values }, j) => (
          <span key={name} style={{ color: colors[j] }}>
            {name} {num(values[i], 3)}　
          </span>
        ))}
      </div>
      <svg
        role="img"
        aria-label={title}
        viewBox="0 0 700 138"
        preserveAspectRatio="none"
        onPointerMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          set(
            Math.max(
              0,
              Math.round(
                ((((e.clientX - box.left) * 700) / box.width - 10) *
                  (times.length - 1)) /
                  680,
              ),
            ),
          );
        }}
        onPointerLeave={() => set(null)}
      >
        {[12, 69, 126].map((v) => (
          <path
            key={v}
            d={"M10 " + v + "h680"}
            stroke="#303946"
            strokeDasharray="4 5"
          />
        ))}
        {series.map((s, j) => (
          <path
            key={s.name}
            d={s.values
              .map((v, k) =>
                Number.isFinite(v)
                  ? (k && Number.isFinite(s.values[k - 1]) ? "L" : "M") +
                    x(k) +
                    " " +
                    y(v)
                  : "",
              )
              .join(" ")}
            fill="none"
            stroke={colors[j]}
            strokeWidth="1.6"
            vectorEffect="non-scaling-stroke"
          />
        ))}
        {marks.map((m) => (
          <circle
            key={m.index + "-" + m.entry}
            cx={x(m.index)}
            cy={y(series[0].values[m.index]) + (m.entry ? 4 : -4)}
            r="3.6"
            fill={m.entry ? "#ffd24c" : "#ff8393"}
          >
            <title>
              {m.entry ? "开仓" : "平仓"} × {m.count}
            </title>
          </circle>
        ))}
        <path
          d={"M" + x(i) + " 0v138"}
          stroke="#8f9bad"
          strokeDasharray="3 3"
        />
      </svg>
      <div className="quick-line">
        <small>{times[0]}</small>
        <small>
          {num(lo)} – {num(hi)}
        </small>
      </div>
    </div>
  );
}

export function Equity({ study, row }) {
  const [segment, choose] = useState("validation"),
    [fold, select] = useState(0);
  const [data, show] = useState(null);
  const url =
    "/research/searches/" +
    study +
    "/trials/" +
    row.trial_id +
    "/replay?overview=true&fold=" +
    fold +
    "&segment=" +
    segment;
  useEffect(() => {
    const ctrl = new AbortController();
    api(url, { signal: ctrl.signal, timeoutMs: 120000 })
      .then((d) => {
        if (!ctrl.signal.aborted) show({ ...d, url });
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) show({ error: e.message, url });
      });
    return () => ctrl.abort();
  }, [url]);
  const d = data?.url === url ? data : null;
  const times = d?.times?.map(utc);
  return (
    <div className="desk-analysis" data-trial={row.trial_id}>
      <div className="quick-line">
        <h3>权益与风险</h3>
        <select
          value={segment}
          aria-label="曲线样本"
          onChange={(e) => choose(e.target.value)}
        >
          <option value="validation">验证段</option>
          <option value="train">训练段</option>
        </select>
        {row.folds.length > 1 && (
          <select
            aria-label="曲线折数"
            value={fold}
            onChange={(e) => select(+e.target.value)}
          >
            {row.folds.map((_, i) => (
              <option key={i} value={i}>
                第 {i + 1} 折
              </option>
            ))}
          </select>
        )}
      </div>
      {!d ? (
        <p>正在核对成交与权益…</p>
      ) : d.error ? (
        <p role="alert">{d.error}</p>
      ) : (
        <>
          <small>
            {times[0]} 至 {utc(d.end)} UTC · {d.bars} 根 ·{" "}
            {d.bars > times.length ? "抽样 " + times.length + " 点 · " : ""}
            黄点开仓，红点平仓
          </small>
          <Chart
            title="净权益"
            times={times}
            unit="USDT"
            series={[
              { name: "策略", values: d.equity },
              { name: "买入持有（未计费）", values: d.benchmark },
            ]}
            marks={d.fills}
          />
          <Chart
            title="收盘回撤"
            times={times}
            unit="%"
            series={[{ name: "回撤", values: d.drawdown }]}
          />
        </>
      )}
    </div>
  );
}

export function Trajectory({ study, completed, job }) {
  const [state, show] = useState(null),
    [now, tick] = useState(Date.now),
    [key, choose] = useState("");
  useEffect(() => {
    if (!job) return;
    const id = setInterval(() => tick(Date.now()), 1000);
    return () => clearInterval(id);
  }, [!!job]);
  useEffect(() => {
    if (!completed) return;
    const ctrl = new AbortController();
    api(
      "/research/searches/" +
        study +
        "/trajectory" +
        (job ? "?training=true" : ""),
      { signal: ctrl.signal },
    )
      .then((d) => {
        if (!ctrl.signal.aborted) show(d);
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) show({ error: e.message });
      });
    return () => ctrl.abort();
  }, [study, completed, !!job]);
  const elapsed = job
    ? Math.max(
        0,
        Math.round((now - Date.parse(job.started_at || job.created_at)) / 1000),
      )
    : 0;
  const remaining = completed
    ? Math.max(
        0,
        Math.round((elapsed * (job?.progress?.total - completed)) / completed),
      )
    : null;
  const points = state?.points || [],
    times = points.map((p) => "第 " + p.i + " 组");
  const axes = [...new Set(points.flatMap((p) => Object.keys(p.params)))];
  const axis = axes.includes(key)
    ? key
    : axes.find((k) =>
        points.some((p) => p.params[k] !== points[0].params[k]),
      ) || axes[0];
  return (
    <div className="desk-analysis">
      {job && (
        <p>
          已用 {elapsed} 秒 ·{" "}
          {remaining == null
            ? "正在估算剩余时间"
            : "预计还需 " + remaining + " 秒"}
        </p>
      )}
      {state?.error ? (
        <p role="alert">{state.error}</p>
      ) : (
        state && (
          <small>
            {state.training ? "最佳训练分" : "最佳验证分"} {num(state.best, 4)}{" "}
            · {state.training ? "有效训练分" : "合格"} {state.eligible} · 新算{" "}
            {state.created} · 复用 {state.reused}
            {state.metrics_replayed > 0 && "（其中补算指标 " + state.metrics_replayed + " 组）"}
          </small>
        )
      )}
      {state?.annealing && (
        <small>
          模拟退火 · 温度 {num(state.annealing.temperature, 5)} · 接受概率{" "}
          {num(state.annealing.probability * 100)}%
          {state.annealing.accepted ? " · 接受" : " · 拒绝"} · 当前训练分{" "}
          {num(state.annealing.current_score, 4)} · 历史最佳训练分{" "}
          {num(state.annealing.best_score, 4)} · 邻域{" "}
          {state.proposals.neighbor || 0} · 重启 {state.proposals.restart || 0}
        </small>
      )}
      {state?.proposals &&
        Object.keys(state.proposals).some((k) =>
          [
            "startup",
            "adaptive",
            "invalid_fallback",
            "duplicate_fallback",
          ].includes(k),
        ) && (
          <small>
            启动采样 {state.proposals.startup || 0} · 实际自适应{" "}
            {state.proposals.adaptive || 0} · 重复回退{" "}
            {state.proposals.duplicate_fallback || 0} · 无效回退{" "}
            {state.proposals.invalid_fallback || 0}
            {state.proposals.unknown
              ? " · 来源未记录 " + state.proposals.unknown
              : ""}
          </small>
        )}
      {points.length > 1 && (
        <>
          <Chart
            title={state.training ? "训练分收敛" : "验证分收敛"}
            times={times}
            series={[
              { name: "历史最佳", values: points.map((p) => p.best) },
              { name: "本组", values: points.map((p) => p.score) },
            ]}
          />
          {axis && (
            <>
              <select
                aria-label="迭代参数"
                value={axis}
                onChange={(e) => choose(e.target.value)}
              >
                {axes.map((k) => (
                  <option key={k} value={k}>
                    {labels[k] || k}
                  </option>
                ))}
              </select>
              <Chart
                title="参数迭代"
                times={times}
                series={[
                  {
                    name: labels[axis] || axis,
                    values: points.map((p) => p.params[axis]),
                  },
                ]}
              />
            </>
          )}
          {state.total > points.length && (
            <small>
              共 {state.total} 组，图中抽样 {points.length} 组
            </small>
          )}
        </>
      )}
    </div>
  );
}
