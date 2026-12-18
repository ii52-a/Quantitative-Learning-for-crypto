import { ExecutionPanel } from "./Direction";
import React, { useState } from "react";

const groups = { all: "全部", any: "任一", vote: "投票", not: "取反" };
const operators = { gt: ">", ge: "≥", lt: "<", le: "≤", cross_up: "上穿", cross_down: "下穿" };
const indicators = [
  "close",
  "open",
  "high",
  "low",
  "volume",
  "ema",
  "rsi",
  "atr",
  "bb_lower",
  "bb_middle",
  "bb_upper",
  "macd",
  "macd_signal",
  "macd_hist",
];
const intervals = [
  "1m",
  "3m",
  "5m",
  "15m",
  "30m",
  "1h",
  "2h",
  "4h",
  "6h",
  "8h",
  "12h",
  "1d",
  "3d",
  "1w",
  "1mo",
];
const scalar = (s) => (s.trim() && Number.isFinite(Number(s)) ? Number(s) : s);
const leaf = () => ({
  op: "gt",
  left: { indicator: "close" },
  right: { indicator: "ema", period: 20 },
});
const numericPeriod = (name) =>
  ["ema", "rsi", "atr", "bb_lower", "bb_middle", "bb_upper"].includes(name);

function Field({ name, value, change, choices }) {
  return (
    <label>
      {name}
      {choices ? (
        <select aria-label={name} value={value} onChange={(e) => change(e.target.value)}>
          {Object.entries(choices).map(([key, label]) => (
            <option key={key} value={key}>
              {label}
            </option>
          ))}
        </select>
      ) : (
        <input
          aria-label={name}
          value={value ?? ""}
          onChange={(e) => change(scalar(e.target.value))}
        />
      )}
    </label>
  );
}

function Operand({ side, value, change }) {
  const obj = typeof value === "object" && value;
  const name = obj ? String(value.indicator || "") : "constant";
  const choices = Object.fromEntries(
    indicators.map((i) => [i, names[i] + " · " + i.toUpperCase()]),
  );
  if (side === "右值" || !obj) choices.constant = "数值 / $变量";
  if (!choices[name]) choices[name] = name;
  return (
    <div className="rule-line">
      <Field
        name={side}
        choices={choices}
        value={name}
        change={(indicator) =>
          change(
            indicator === "constant"
              ? 0
              : {
                  indicator,
                  interval: value?.interval,
                  period: numericPeriod(indicator) ? 20 : undefined,
                },
          )
        }
      />
      {obj ? (
        <>
          <Field
            name="周期"
            choices={{
              "": "主周期",
              ...Object.fromEntries(intervals.map((i) => [i, i])),
              ...(value.interval ? { [value.interval]: value.interval } : {}),
            }}
            value={value.interval || ""}
            change={(interval) => change({ ...value, interval: interval || undefined })}
          />
          {numericPeriod(name) && (
            <Field
              name="长度"
              value={value.period}
              change={(period) => change({ ...value, period })}
            />
          )}
          {["bb_upper", "bb_lower"].includes(name) && (
            <Field
              name="倍数"
              value={value.deviations ?? 2}
              change={(deviations) => change({ ...value, deviations })}
            />
          )}
          {name.startsWith("macd") &&
            (typeof value.macd === "string" ? (
              <code>{value.macd}</code>
            ) : (
              Object.entries({ fast: 12, slow: 26, signal: 9 }).map(([key, def]) => (
                <Field
                  key={key}
                  name={{ fast: "快线", slow: "慢线", signal: "信号线" }[key]}
                  value={value.macd?.[key] ?? def}
                  change={(v) => change({ ...value, macd: { ...value.macd, [key]: v } })}
                />
              ))
            ))}
        </>
      ) : (
        <Field name="值" value={value} change={change} />
      )}
    </div>
  );
}

const names = {
  close: "收盘价",
  open: "开盘价",
  high: "最高价",
  low: "最低价",
  volume: "成交量",
  ema: "指数均线",
  rsi: "相对强弱指标",
  atr: "平均真实波幅",
  bb_lower: "布林下轨",
  bb_middle: "布林中轨",
  bb_upper: "布林上轨",
  macd: "快慢线差",
  macd_signal: "信号线",
  macd_hist: "柱状图",
};
function describe(node, space, seen = []) {
  if (typeof node === "string" && node.startsWith("$")) {
    const key = node.slice(1),
      values = space[key];
    if (!Array.isArray(values) || seen.includes(key)) return "待配置（" + key + "）";
    return (
      "候选〔" +
      values
        .slice(0, 4)
        .map((v) => describe(v, space, [...seen, key]))
        .join("、") +
      (values.length > 4 ? " 等 " + values.length + " 项" : "") +
      "〕"
    );
  }
  if (Array.isArray(node?.rules)) {
    const parts = node.rules.map((r) => describe(r, space, seen));
    if (node.op === "not") return "不满足（" + parts[0] + "）";
    if (node.op === "vote") return "至少满足 " + node.minimum + " 项（" + parts.join("；") + "）";
    return "（" + parts.join(node.op === "all" ? " 并且 " : " 或者 ") + "）";
  }
  if (node?.op)
    return (
      describe(node.left, space, seen) +
      " " +
      ({ gt: "高于", lt: "低于", ge: "不低于", le: "不高于" }[node.op] || operators[node.op]) +
      " " +
      describe(node.right, space, seen)
    );
  if (node?.fast != null)
    return [node.fast, node.slow, node.signal].map((v) => describe(v, space, seen)).join("/");
  if (!node?.indicator) return String(node ?? "待设置");
  if (String(node.indicator).startsWith("macd"))
    return [
      node.interval,
      names[node.indicator],
      "(" + describe(node.macd ?? { fast: 12, slow: 26, signal: 9 }, space, seen) + ")",
    ]
      .filter(Boolean)
      .join(" ");
  const args = ["period", "deviations", "fast", "slow", "signal"]
    .filter((k) => node[k] != null)
    .map((k) => describe(node[k], space, seen));
  return [
    node.interval,
    names[node.indicator] || node.indicator,
    args.length ? "(" + args.join("、") + ")" : "",
  ]
    .filter(Boolean)
    .join(" ");
}

function Rule({ node, change, remove }) {
  const grouped = Array.isArray(node?.rules);
  const reference = typeof node === "string";
  function switchOp(op) {
    if (op === "ref") return change("$rule");
    if (groups[op]) {
      const rules = grouped && op !== "not" && node.op !== "not" ? node.rules : [node];
      change({ op, rules, minimum: op === "vote" ? 1 : undefined });
    } else change({ ...(!reference && !grouped ? node : leaf()), op });
  }
  return (
    <div className="rule">
      <div className="rule-line">
        <Field
          name="条件"
          choices={{ ...operators, ...groups, ref: "参数分支" }}
          value={reference ? "ref" : node?.op}
          change={switchOp}
        />
        {node?.op === "vote" && (
          <Field
            name="至少"
            value={node.minimum}
            change={(minimum) => change({ ...node, minimum })}
          />
        )}
        {!grouped &&
          ["all", "any"].map((op) => (
            <button key={op} onClick={() => change({ op, rules: [node, leaf()] })}>
              {op === "all" ? "+ 并且" : "+ 或者"}
            </button>
          ))}
        {grouped && node.op !== "not" && (
          <button onClick={() => change({ ...node, rules: [...node.rules, leaf()] })}>
            + 条件
          </button>
        )}
        {grouped && node.rules.length === 1 && (
          <button onClick={() => change(node.rules[0])}>取消分组</button>
        )}
        {remove && <button onClick={remove}>移除</button>}
      </div>
      {reference ? (
        <Field name="分支" value={node} change={change} />
      ) : grouped ? (
        node.rules.map((r, i) => (
          <Rule
            key={i}
            node={r}
            change={(v) => change({ ...node, rules: node.rules.map((x, j) => (i === j ? v : x)) })}
            remove={
              node.rules.length > 1
                ? () =>
                    change({
                      ...node,
                      rules: node.rules.filter((_, j) => i !== j),
                      minimum:
                        node.op === "vote"
                          ? Math.min(node.minimum, node.rules.length - 1)
                          : undefined,
                    })
                : null
            }
          />
        ))
      ) : (
        ["left", "right"].map((key, i) => (
          <Operand
            key={key}
            side={i ? "右值" : "左值"}
            value={node?.[key]}
            change={(v) => change({ ...node, [key]: v })}
          />
        ))
      )}
    </div>
  );
}

function Axis({ name, values, change, remove, axisValidity }) {
  const [error, setError] = useState("");
  const numeric = Array.isArray(values) && values.every(Number.isFinite);
  return (
    <div>
      <div className="rule-line">
        <code>${name}</code>
        <input
          className="grow"
          aria-label={name + " 取值"}
          defaultValue={numeric ? values.join(", ") : JSON.stringify(values)}
          onChange={(e) => {
            try {
              const raw = e.target.value.trim();
              const list =
                numeric && !raw.startsWith("[")
                  ? raw.split(/[,，]/).map((v) => (v.trim() ? Number(v) : NaN))
                  : JSON.parse(raw);
              if (numeric && !list.every(Number.isFinite)) throw Error();
              if (!Array.isArray(list) || !list.length) throw Error();
              change(list);
              setError("");
              axisValidity(name, false);
            } catch {
              axisValidity(name, true);
              setError(numeric ? "请用逗号分隔数字" : "请输入非空 JSON 数组，修正前无法提交");
            }
          }}
        />
        <button onClick={remove}>删除轴</button>
      </div>
      {error && <span className="negative">{error}</span>}
    </div>
  );
}

export function RuleEditor({ plan, change, axisValidity }) {
  const [axis, setAxis] = useState("");
  const { strategy, space = {}, costs = {}, split = {} } = plan;
  if (
    ((!strategy?.entry || !strategy?.exit) && (!strategy?.short_entry || !strategy?.short_exit)) ||
    !plan.market ||
    !space ||
    !costs ||
    !split
  )
    return <span>请在 JSON 中补齐策略、行情和搜索设置。</span>;
  return (
    <>
      <ExecutionPanel plan={plan} change={change} />
      <div className="run-plan">
        <div className="rule-line">
          <label className="grow">
            研究 ID
            <input
              aria-label="研究 ID"
              value={plan.study_id ?? ""}
              onChange={(e) => change({ study_id: e.target.value })}
            />
          </label>
          <Field
            name="主周期"
            value={plan.market.interval || "1m"}
            choices={Object.fromEntries(intervals.map((t) => [t, t]))}
            change={(interval) => change({ market: { ...plan.market, interval } })}
          />
        </div>
        <label>
          假设
          <input
            value={plan.hypothesis ?? ""}
            onChange={(e) => change({ hypothesis: e.target.value })}
          />
        </label>
        <div className="rule-line">
          <Field
            name="方法"
            choices={{ grid: "网格", random: "随机", tpe: "Optuna TPE", anneal:"模拟退火",auto:"自动" }}
            value={plan.method ?? "grid"}
            change={(method) => change({ method })}
          />
          <Field name="预算" value={plan.budget ?? 20} change={(budget) => change({ budget })} />
          <Field name="种子" value={plan.seed ?? 42} change={(seed) => change({ seed })} />
          <Field
            name="最低笔数 / 折"
            value={plan.min_trades ?? 1}
            change={(min_trades) => change({ min_trades })}
          />
        </div>
      </div>
      <details>
        <summary>样本划分与交易成本</summary>
        <div className="rule-line">
          {Object.entries({ train: 1000, validation: 500, folds: 2, test: 500 }).map(
            ([key, def]) => (
              <Field
                key={key}
                name={
                  {
                    train: "训练根数",
                    validation: "验证根数",
                    folds: "滚动折数",
                    test: "测试根数",
                  }[key]
                }
                value={split[key] ?? def}
                change={(v) => change({ split: { ...split, [key]: v } })}
              />
            ),
          )}
          {Object.entries({ leverage: 1, fee_rate: 0.0004, slippage_bps: 2 }).map(([key, def]) => (
            <Field
              key={key}
              name={{ leverage: "杠杆倍数", fee_rate: "单边费率", slippage_bps: "滑点 bps" }[key]}
              value={costs[key] ?? def}
              change={(v) => change({ costs: { ...costs, [key]: v } })}
            />
          ))}
        </div>
      </details>
      <div className="rule-pair">
        {Object.entries({
          ...(strategy.direction !== "short" && { entry: "多头入场", exit: "多头退出" }),
          ...(strategy.direction &&
            strategy.direction !== "long" && { short_entry: "空头入场", short_exit: "空头退出" }),
        }).map(([key, label]) => (
          <div key={key} className={key.startsWith("short") ? "side-rule" : ""}>
            <h3>{label}</h3>
            <p className="rule-summary">
              {describe(
                strategy[key] ?? (key === "short_entry" ? strategy.exit : strategy.entry),
                space,
              )}
            </p>
            <Rule
              node={strategy[key] ?? (key === "short_entry" ? strategy.exit : strategy.entry)}
              change={(v) =>
                change({
                  strategy: {
                    ...(key.startsWith("short") && {
                      short_entry: strategy.exit,
                      short_exit: strategy.entry,
                    }),
                    ...strategy,
                    [key]: v,
                  },
                })
              }
            />
          </div>
        ))}
      </div>
      <details>
        <summary>高级参数空间 · {Object.keys(space).length} 个变量</summary>
        <span className="muted">
          数值用逗号分隔。条件中用 $变量名 引用，复杂分支可填写 JSON 数组。
        </span>
        {Object.entries(space).map(([name, values]) => (
          <Axis
            key={name}
            axisValidity={axisValidity}
            name={name}
            values={values}
            change={(v) => change({ space: { ...space, [name]: v } })}
            remove={() => {
              axisValidity(name, false);
              const next = { ...space };
              delete next[name];
              change({ space: next });
            }}
          />
        ))}
        <div className="rule-line">
          <input placeholder="变量名" value={axis} onChange={(e) => setAxis(e.target.value)} />
          <button
            disabled={!/^[a-zA-Z0-9][\w.-]{0,79}$/.test(axis) || axis in space}
            onClick={() => {
              change({ space: { ...space, [axis]: [10, 20] } });
              setAxis("");
            }}
          >
            添加轴
          </button>
        </div>
      </details>
    </>
  );
}
