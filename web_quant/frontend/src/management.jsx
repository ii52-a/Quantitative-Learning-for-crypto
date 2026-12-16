import React, { useRef, useState } from "react";
import {
  CircleStop,
  FileJson,
  FolderOpen,
  Play,
  Plus,
  RefreshCw,
  Search,
  X,
} from "lucide-react";
import { api, active, numberText, timeText } from "./api";
import {
  Badge,
  Empty,
  Field,
  GenericTable,
  Logs,
  NumberField,
  ParametersEditor,
} from "./components";
import Chart from "./Chart";

export function Library({ library, onRefresh, onApply, onHoldout, notify }) {
  const [search, setSearch] = useState("");
  const file = useRef();
  const rows = library.items.filter((row) =>
    (row.name + row.strategy + row.config.symbol)
      .toLowerCase()
      .includes(search.toLowerCase()),
  );
  async function upload(event) {
    const selected = event.target.files[0];
    if (!selected) return;
    try {
      await api("/parameters/import", {
        method: "POST",
        body: {
          name: selected.name,
          document: JSON.parse(await selected.text()),
        },
      });
      await onRefresh();
    } catch (error) {
      notify(error);
    }
    event.target.value = "";
  }
  return (
    <div className="panel library-panel">
      <div className="panel-heading">
        <h2>
          已保存配置 <small>{library.items.length} 组</small>
        </h2>
        <div className="toolbar">
          <div className="search">
            <Search size={15} />
            <input
              placeholder="搜索名称、策略或交易对"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>
          <button onClick={() => file.current.click()}>
            <Plus size={15} />
            导入 JSON
          </button>
          <button onClick={onRefresh}>
            <RefreshCw size={15} />
            刷新
          </button>
        </div>
      </div>
      <input ref={file} type="file" hidden accept=".json" onChange={upload} />
      {library.errors.length > 0 && (
        <div className="notice">
          {library.errors
            .map((error) => error.file + "：" + error.message)
            .join("；")}
        </div>
      )}
      {rows.length ? (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>配置名称</th>
                <th>策略</th>
                <th>行情</th>
                <th>保存时间</th>
                <th>操作</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.id}>
                  <td>
                    <strong>{row.name}</strong>
                    {row.candidate && (
                      <span className="muted block">
                        第 {row.candidate} 组候选
                      </span>
                    )}
                  </td>
                  <td>{row.strategy}</td>
                  <td>
                    <strong>{row.config.symbol}</strong>
                    <span className="muted block">
                      {row.config.interval} · {row.config.leverage}x
                    </span>
                  </td>
                  <td>{timeText(row.time)}</td>
                  <td>
                    <div className="toolbar">
                      <button onClick={() => onApply(row)}>加载回测</button>
                      <a
                        className="button-link"
                        href={
                          "/api/parameters/download/" +
                          encodeURIComponent(row.id.split("#")[0])
                        }
                      >
                        下载 JSON
                      </a>
                      <button
                        disabled={!row.context}
                        onClick={() => onHoldout(row)}
                      >
                        独立测试
                      </button>
                    </div>
                    <details className="small-details">
                      <summary>参数明细</summary>
                      <pre>
                        {JSON.stringify(
                          { ...row.config, strategy_params: row.params },
                          null,
                          2,
                        )}
                      </pre>
                    </details>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <Empty icon={FolderOpen}>
          保存配置后会自动出现在这里，也可以导入已有 JSON 文件
        </Empty>
      )}
    </div>
  );
}

export function LiveView({ meta, form, setForm, job, onConnect, onCommand }) {
  const [mode, setMode] = useState("TEST");
  const [key, setKey] = useState("");
  const [secret, setSecret] = useState("");
  const [limits, setLimits] = useState({
    max_positions: 1,
    max_daily_loss: 20,
    max_daily_trades: 10,
  });
  const [tab, setTab] = useState("positions");
  const live = job?.live;
  const connected = active(job);
  const strategy = meta.strategies.find((row) => row.name === form.strategy);
  return (
    <div className="workspace">
      <section className="config-panel panel">
        <div className="panel-heading">
          <h2>交易配置</h2>
          <span>{live?.mode || mode}</span>
        </div>
        <fieldset disabled={connected} className="config-scroll">
          <div className="segmented">
            {[
              ["TEST", "模拟盘"],
              ["LIVE", "实盘"],
            ].map(([value, label]) => (
              <button
                key={value}
                className={mode === value ? "selected" : ""}
                onClick={() => setMode(value)}
              >
                {label}
              </button>
            ))}
          </div>
          <Field label="交易策略">
            <select
              value={form.strategy}
              onChange={(e) => {
                const row = meta.strategies.find(
                  (item) => item.name === e.target.value,
                );
                setForm({
                  ...form,
                  strategy: row.name,
                  strategy_params: { ...row.defaults },
                });
              }}
            >
              {meta.strategies.map((row) => (
                <option key={row.name} value={row.name}>
                  {row.display_name}
                </option>
              ))}
            </select>
          </Field>
          <div className="form-grid">
            <Field label="交易对">
              <input
                list="symbols"
                value={form.symbol}
                onChange={(e) =>
                  setForm({ ...form, symbol: e.target.value.toUpperCase() })
                }
              />
            </Field>
            <Field label="周期">
              <select
                value={form.interval}
                onChange={(e) => setForm({ ...form, interval: e.target.value })}
              >
                {meta.intervals.map((value) => (
                  <option key={value}>{value}</option>
                ))}
              </select>
            </Field>
            <NumberField
              label="杠杆"
              value={form.leverage}
              onChange={(value) => setForm({ ...form, leverage: value })}
            />
            <NumberField
              label="仓位 · %"
              value={form.position_size * 100}
              onChange={(value) =>
                setForm({ ...form, position_size: value / 100 })
              }
            />
            <NumberField
              label="止损 · %"
              value={form.stop_loss_pct}
              onChange={(value) => setForm({ ...form, stop_loss_pct: value })}
            />
            <NumberField
              label="止盈 · %"
              value={form.take_profit_pct}
              onChange={(value) => setForm({ ...form, take_profit_pct: value })}
            />
          </div>
          <details>
            <summary>策略参数</summary>
            <ParametersEditor
              strategy={strategy}
              values={form.strategy_params}
              onChange={(value) => setForm({ ...form, strategy_params: value })}
            />
          </details>
          <details open={mode === "LIVE"}>
            <summary>账户与交易限制</summary>
            <Field label="API Key">
              <input
                type="password"
                autoComplete="off"
                value={key}
                onChange={(e) => setKey(e.target.value)}
                placeholder="留空使用原项目 .env"
              />
            </Field>
            <Field label="API Secret">
              <input
                type="password"
                autoComplete="off"
                value={secret}
                onChange={(e) => setSecret(e.target.value)}
              />
            </Field>
            <div className="form-grid">
              {[
                ["max_positions", "最大持仓数"],
                ["max_daily_loss", "日亏损限制"],
                ["max_daily_trades", "日成交限制"],
              ].map(([name, label]) => (
                <NumberField
                  key={name}
                  label={label}
                  value={limits[name]}
                  onChange={(value) => setLimits({ ...limits, [name]: value })}
                />
              ))}
            </div>
          </details>
        </fieldset>
        <div className="config-actions">
          {!connected ? (
            <button
              className={
                "primary wide " + (mode === "LIVE" ? "real-action" : "")
              }
              onClick={() =>
                onConnect({
                  ...form,
                  ...limits,
                  mode,
                  api_key: key,
                  api_secret: secret,
                })
              }
            >
              连接{mode === "TEST" ? "模拟环境" : "实盘账户"}
            </button>
          ) : (
            <>
              <button
                className={live?.running ? "stop wide" : "primary wide"}
                disabled={!live}
                onClick={() => onCommand(live?.running ? "stop" : "start")}
              >
                {live?.running ? <CircleStop size={16} /> : <Play size={16} />}
                {live?.running
                  ? "停止策略"
                  : "启动" + (live?.mode === "LIVE" ? "实盘交易" : "模拟交易")}
              </button>
              <button
                className="text-button"
                onClick={() => onCommand("disconnect")}
              >
                断开交易会话
              </button>
            </>
          )}
        </div>
      </section>
      <div className="results-column">
        <div className="metrics-grid">
          {[
            ["balance", "账户余额"],
            ["unrealized_pnl", "未实现盈亏"],
            ["available", "可用资金"],
            ["margin_used", "已用保证金"],
            ["daily_pnl", "今日盈亏"],
            ["daily_trades", "今日成交"],
          ].map(([name, label]) => (
            <div className="metric" key={name}>
              <span>{label}</span>
              <strong>
                {numberText(live?.stats[name], name === "daily_trades" ? 0 : 2)}
              </strong>
            </div>
          ))}
        </div>
        <div className="panel">
          <div className="panel-heading">
            <h2>运行状态</h2>
            {job && <Badge status={job.status} />}
          </div>
          <div className="live-context">
            <span>{live?.symbol || form.symbol}</span>
            <span>
              {live?.running
                ? "策略运行中"
                : connected
                  ? "等待启动"
                  : "尚未连接"}
            </span>
            <span className="muted">
              {live?.reason || "连接后显示指标与信号依据"}
            </span>
            <button disabled={!live} onClick={() => onCommand("refresh")}>
              <RefreshCw size={14} />
            </button>
          </div>
          <Chart
            points={live?.equity || []}
            identity={(job?.id || "") + "live"}
            height={260}
          />
          <div className="tabs">
            {[
              ["positions", "当前持仓"],
              ["orders", "挂单计划"],
              ["history", "交易记录"],
              ["indicators", "指标与信号"],
              ["logs", "运行日志"],
            ].map(([value, label]) => (
              <button
                key={value}
                className={tab === value ? "selected" : ""}
                onClick={() => setTab(value)}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="tab-body">
            {tab === "logs" ? (
              <Logs job={job} />
            ) : tab === "indicators" ? (
              <pre className="report-text">
                {JSON.stringify(live?.indicators || {}, null, 2)}
              </pre>
            ) : (
              <GenericTable
                rows={
                  tab === "positions"
                    ? live?.positions
                    : tab === "orders"
                      ? live?.orders
                      : live?.trades
                }
              />
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export function EquityView({ job, legacy }) {
  const points = job?.live?.equity || legacy || [];
  const values = points.map((point) => point.value);
  const first = values[0];
  const last = values[values.length - 1];
  const change = first ? (last / first - 1) * 100 : undefined;
  return (
    <div className="results-column">
      <div className="metrics-grid">
        {[
          ["当前权益", last],
          ["最高权益", values.length ? Math.max(...values) : undefined],
          ["最低权益", values.length ? Math.min(...values) : undefined],
          [
            "平均权益",
            values.length
              ? values.reduce((sum, value) => sum + value, 0) / values.length
              : undefined,
          ],
          ["区间变化 · %", change],
          ["记录数量", points.length],
        ].map(([label, value]) => (
          <div className="metric" key={label}>
            <span>{label}</span>
            <strong>{numberText(value)}</strong>
          </div>
        ))}
      </div>
      <section className="panel">
        <div className="panel-heading">
          <h2>权益历史</h2>
          <span>{job ? "交易会话记录" : "原项目资产历史"}</span>
        </div>
        <div className="tab-body">
          <Chart
            points={points}
            identity={job?.id || "legacy-equity"}
            height={360}
          />
        </div>
        <GenericTable
          rows={points
            .slice(-20)
            .reverse()
            .map((point) => ({
              时间: timeText(point.time * 1000),
              "权益 · USDT": point.value,
            }))}
        />
      </section>
    </div>
  );
}

export function Modal({ modal, onClose, onSave, onEnhanced }) {
  const [name, setName] = useState(
    "strategy_" + new Date().toISOString().replace(/[-:]/g, "").slice(0, 15),
  );
  const [enhanced, setEnhanced] = useState({
    run_scenarios: true,
    run_monte_carlo: true,
    run_walk_forward: false,
    n_simulations: 30,
  });
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <section
        role="dialog"
        aria-modal="true"
        className="modal panel"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="panel-heading">
          <h2>
            {modal.type === "save"
              ? "保存策略参数"
              : modal.type === "enhanced"
                ? "强化回测"
                : "强化回测结果"}
          </h2>
          <button aria-label="关闭" onClick={onClose}>
            <X size={17} />
          </button>
        </div>
        <div className="modal-body">
          {modal.type === "save" ? (
            <>
              <Field label="配置名称">
                <input
                  autoFocus
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                />
              </Field>
              {modal.candidates && (
                <p className="muted">
                  保存第 {modal.candidates.map((value) => value + 1).join("、")}{" "}
                  组候选
                </p>
              )}
              <button
                className="primary wide"
                onClick={() => onSave(name, modal.candidates)}
              >
                保存参数
              </button>
            </>
          ) : modal.type === "enhanced" ? (
            <>
              <div className="enhanced-checks">
                {[
                  ["run_scenarios", "市场情景测试"],
                  ["run_monte_carlo", "蒙特卡洛模拟"],
                  ["run_walk_forward", "滚动窗口测试"],
                ].map(([key, label]) => (
                  <label className="inline-check" key={key}>
                    <input
                      type="checkbox"
                      checked={enhanced[key]}
                      onChange={(e) =>
                        setEnhanced({ ...enhanced, [key]: e.target.checked })
                      }
                    />
                    {label}
                  </label>
                ))}
              </div>
              <NumberField
                label="蒙特卡洛模拟次数"
                min={1}
                max={1000}
                step={1}
                value={enhanced.n_simulations}
                onChange={(value) =>
                  setEnhanced({ ...enhanced, n_simulations: value })
                }
              />
              <button
                className="primary wide"
                onClick={() => onEnhanced(enhanced)}
              >
                开始强化回测
              </button>
            </>
          ) : (
            <pre className="report-text">
              {JSON.stringify(modal.value || {}, null, 2)}
            </pre>
          )}
        </div>
      </section>
    </div>
  );
}
