import React, { useEffect, useState } from "react";
import { planFor } from "./Workbench";
import { RuleEditor } from "./RuleEditor";
import { Pager, Replay, SearchDetail } from "./ResearchDetail";
import { active, api, numberText, statusNames } from "./api";

const format = (value) => JSON.stringify(value, null, 2);
function Source({ market }) {
  const version = market.version || market.dataset_version;
  if (!version) return <span>旧版合成基准</span>;
  return (
    <span title={version}>
      {market.dataset} · {market.source} · {market.interval}
      {market.synthetic && " · 合成"} · {version.slice(0, 10)}
    </span>
  );
}

function draftLabel(k, text) {
  try {
    return JSON.parse(text).study_id || k;
  } catch {
    return "未完成 · " + k.split("-").pop();
  }
}
function saved(key, fallback) {
  try {
    return JSON.parse(localStorage.getItem("p5." + key)) ?? fallback;
  } catch {
    return fallback;
  }
}
function useSaved(key, fallback) {
  const [value, set] = useState(() => saved(key, fallback));
  useEffect(() => {
    localStorage.setItem("p5." + key, JSON.stringify(value));
  }, [key, value]);
  return [value, set];
}

function ExperimentRow({ trial, follow, copy }) {
  const [show, setShow] = useState(false);
  const t = trial;
  return (
    <details>
      <summary>
        {t.study_id} · {t.created_via?.toUpperCase()} · {t.origin} ·{" "}
        {t.summary
          ? "收益 " + numberText(t.summary.return_pct) + "% · " + t.summary.trades + " 笔"
          : t.status}
      </summary>
      <div className="study-section">
        <strong>{t.hypothesis}</strong>
        <code>{t.trial_id}</code>
        <Source market={t.scenario} />
        <code>{JSON.stringify(t.scenario.params)}</code>
        {Object.entries(t.changes || {}).map(([k, [a, b]]) => (
          <code key={k}>
            {k} · {JSON.stringify(a)} → {JSON.stringify(b)}
          </code>
        ))}
        {t.error && <span className="negative">{t.error}</span>}
        {t.parent_trial_id && (
          <button onClick={() => follow(t.parent_trial_id)}>父实验 · {t.parent_trial_id}</button>
        )}
        {t.summary && t.scenario.schema_version === "quantlab.market.v2" && (
          <>
            <div className="rule-line">
              <button onClick={() => setShow(!show)}>{show ? "关闭回放" : "实验回放"}</button>
              <button onClick={() => copy(t)}>接续实验</button>
            </div>
            {show && <Replay paths={["experiments/" + t.trial_id + "/replay"]} />}
          </>
        )}
        <details>
          <summary>完整记录</summary>
          <pre>{format(t)}</pre>
        </details>
      </div>
    </details>
  );
}

export function Research({
  jobs,
  cancel,
  notify,
  onSubmit,
  mode,
  go,
  intent,
  marketsState,
  saveVersion,
}) {
  const editing = mode === "editor";
  const experiments = mode === "experiments";
  const validating = mode === "robust";
  const markets = marketsState.catalog || [];
  const [studies, setStudies] = useState([]);
  const [trials, setTrials] = useState([]);
  const [selected, setSelected] = useSaved("selected", "");
  const [type, setType] = useSaved("type", "searches");
  const [dataset, setDataset] = useSaved("dataset", "");
  const [drafts, setDrafts] = useSaved("drafts", {});
  const [branch, setBranch] = useSaved("branch", "");
  const [query, setQuery] = useSaved("query", "");
  const [sealed, setSealed] = useSaved("sealed", "");
  const [filter, setFilter] = useSaved("filter", "");
  const [page, setPage] = useState(0);
  const [ep, setEp] = useState(0);
  const [rp, setRp] = useState(0);
  const [history, setHistory] = useState(false);
  const [report, setReport] = useState(null);
  const [rows, setRows] = useState([]);
  const [refresh, setRefresh] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [ancestor, setAncestor] = useState(null);
  const [json, setJson] = useState(false);
  const [draftError, setDraftError] = useState("");
  const [badAxes, setBadAxes] = useState({});
  useEffect(() => {
    if (intent?.config) fork(intent.config.strategy ? "searches" : "experiments", intent.config);
    if (intent?.study) {
      choose(intent.study);
      setQuery("");
      setSealed("");
      setPage(0);
    }
    if (intent?.filter) {
      setFilter(intent.filter);
      setEp(0);
    }
  }, [intent]);
  const update = () => setRefresh((v) => v + 1);
  const tasks = jobs.filter((j) => ["search", "experiment"].includes(j.kind));
  const status = tasks
    .slice(0, 5)
    .map((j) => j.id + j.status)
    .join();
  useEffect(() => {
    if (editing) return;
    const controller = new AbortController();
    const get = (path) => api("/research/" + path, { signal: controller.signal });
    let timer;
    async function poll() {
      const search = "searches/" + selected;
      const options = "?limit=10&offset=" + rp * 10;
      const results = await Promise.allSettled([
        !experiments &&
          get(
            "searches?" +
              new URLSearchParams({
                q: query,
                limit: 9,
                offset: page * 8,
                ...(sealed ? { sealed } : {}),
              }),
          ),
        experiments &&
          get(
            "experiments?" +
              new URLSearchParams({
                lineage: true,
                limit: 9,
                offset: ep * 8,
                ...(filter ? { study: filter } : {}),
              }),
          ),
        !experiments && selected ? get(search + options) : null,
        !experiments && selected && history ? get(search + "/trials" + options) : null,
      ]);
      if (controller.signal.aborted) return;
      const [searches, trialRows, details, candidates] = results.map((r) => r.value);
      setStudies(searches || []);
      setTrials(trialRows || []);
      setReport(details);
      setRows((history ? candidates : details?.ranking) || []);
      setError(
        results
          .filter((r) => r.status === "rejected")
          .map((r) => r.reason.message)
          .join(" · "),
      );
      timer = setTimeout(poll, 5000);
    }
    poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [mode, selected, page, ep, rp, query, sealed, filter, history, refresh, status]);

  function choose(study) {
    setSelected(study);
    setRp(0);
    setHistory(false);
    setReport(null);
    update();
  }
  const source = markets.find((m) => m.dataset === dataset) || markets[0];
  const slot = branch || type + "-" + (source?.dataset || "default");
  const draft = drafts[slot];
  useEffect(() => setBadAxes({}), [slot, json]);
  const text = draft ?? "";
  useEffect(() => {
    if (editing && draft === undefined && marketsState.catalog)
      setDrafts((old) => ({
        ...old,
        [slot]: format(planFor(type === "experiments" ? "experiments" : 0, source)),
      }));
  }, [slot, draft, editing, marketsState.catalog]);
  function write(value) {
    setDrafts((old) => ({ ...old, [slot]: value }));
    setDraftError("");
  }
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch {}
  const current = markets.find((m) => m.dataset === parsed?.market?.dataset);
  const period = parsed?.market?.interval || "1m";
  const available = current?.intervals[period]?.rows;
  const split = parsed?.split;
  const required =
    300 +
    (type === "experiments"
      ? Number(parsed?.bars || 500)
      : Number(split?.train ?? 1000) +
        Number(split?.validation ?? 500) * Number(split?.folds ?? 2) +
        Number(split?.test ?? 500));
  const fixed = current && current.version === parsed?.market?.version;
  const shortage = fixed && (available || 0) < required;
  function fork(next, config) {
    const key = next + ".copy-" + Date.now();
    setDrafts((old) => ({ ...old, [key]: format(config) }));
    setBranch(key);
    setType(next);
    setDataset(config.market.dataset);
    setJson(false);
    setDraftError("");
    if (!editing) go("editor");
  }
  function copySearch() {
    const { market, plan } = report;
    fork("searches", {
      ...plan,
      study_id: "web-" + Date.now(),
      origin: "user",
      market: {
        ...plan.market,
        dataset: market.dataset,
        version: market.version,
        start: market.start,
      },
    });
  }
  function copyTrial(t) {
    const s = t.scenario;
    fork("experiments", {
      study_id: t.study_id,
      origin: "user",
      hypothesis: t.hypothesis,
      parent_trial_id: t.trial_id,
      market: {
        dataset: s.dataset,
        version: s.dataset_version,
        start: s.start,
        interval: s.interval,
      },
      bars: s.bars,
      confirm: s.confirm,
      mode: s.mode,
      leverage: s.leverage,
      slippage_bps: s.slippage_bps,
      fee_rate: s.fee_rate,
      candidates: [s.params],
    });
  }
  async function submit(path, body) {
    setBusy(true);
    setDraftError("");
    try {
      if (body?.market?.dataset === "web-demo" && !markets.some((m) => m.dataset === "web-demo"))
        throw Error("请先创建合成数据集");
      if (!body) throw Error("JSON 无效，请检查研究配置");
      const job = await api("/research/" + path, { method: "POST", body, timeoutMs: 120000 });
      onSubmit(job);
      update();
      if (path === "experiments") {
        setFilter(body.study_id);
        setEp(0);
        go("experiments");
      } else if (path === "searches") {
        choose(body.study_id);
        setSealed("");
        setQuery("");
        go("research");
      }
    } catch (e) {
      setDraftError(e.message);
      notify(e);
    } finally {
      setBusy(false);
    }
  }
  async function follow(id) {
    try {
      setAncestor(await api("/research/experiments/" + id));
    } catch (e) {
      notify(e);
    }
  }
  return (
    <div className="research">
      {!editing && (
        <div className="line wrap">
          <span className="muted">
            {experiments
              ? "MACD 批量实验 · 按研究 ID 查看交易与父实验"
              : validating
                ? "选择研究，检查费用敏感性、样本复用和跨市场表现"
                : "QuantLab · 自定义规则与 CLI 研究共享排名和行情快照"}
          </span>
          <button className="push" onClick={update}>
            刷新记录
          </button>
        </div>
      )}
      {error && !editing && (
        <span role="alert" className="negative">
          {error}
        </span>
      )}
      {!editing && tasks.some((j) => active(j) || j.status === "failed") && (
        <details className="panel task-strip">
          <summary>后台任务 · {tasks.filter(active).length} 运行中</summary>
          <div className="research-body">
            {tasks
              .filter((j, i) => active(j) || i < 3)
              .map((j) => (
                <div className="research-job" key={j.id}>
                  <strong>Web · {j.config.study_id}</strong>
                  <span
                    className={["failed", "interrupted"].includes(j.status) ? "negative" : "muted"}
                  >
                    {statusNames[j.status]} · {j.message}
                  </span>
                  {active(j) ? (
                    <button onClick={() => cancel(j)}>取消</button>
                  ) : (
                    j.kind === "search" &&
                    j.status === "completed" && (
                      <button
                        onClick={() => {
                          choose(j.config.study_id);
                          if (experiments) go("research");
                        }}
                      >
                        查看研究
                      </button>
                    )
                  )}
                </div>
              ))}
          </div>
        </details>
      )}
      <div className={editing || experiments ? "research" : "research-grid"}>
        {!editing && (
          <div className="research">
            {!experiments && (
              <section className="panel">
                <div className="panel-heading">
                  <h2>策略搜索</h2>
                  <span>完成 / 有效预算</span>
                </div>
                <div className="research-body">
                  <div className="rule-line">
                    <input
                      className="grow"
                      aria-label="过滤研究"
                      placeholder="ID、假设、CLI 或 Web"
                      value={query}
                      onChange={(e) => {
                        setQuery(e.target.value);
                        setPage(0);
                      }}
                    />
                    <select
                      aria-label="封存状态"
                      value={sealed}
                      onChange={(e) => {
                        setSealed(e.target.value);
                        setPage(0);
                      }}
                    >
                      <option value="">全部</option>
                      <option value="false">可继续</option>
                      <option value="true">已封存</option>
                    </select>
                  </div>
                  {!studies.length && <span className="muted">暂无匹配的研究</span>}
                  {studies.slice(0, 8).map((s) => (
                    <button
                      className="research-job"
                      key={s.study_id}
                      aria-pressed={s.study_id === selected}
                      onClick={() => {
                        choose(s.study_id);
                        if (window.innerWidth < 1040)
                          requestAnimationFrame(() =>
                            document.querySelector(".selected-study")?.scrollIntoView(),
                          );
                      }}
                    >
                      <strong>{s.study_id}</strong>
                      <span>
                        {s.created_via.toUpperCase()} · {s.method} · {s.completed} /{" "}
                        {Math.min(s.budget, s.unique)} {s.finalized ? "已封存" : ""}
                      </span>
                    </button>
                  ))}
                  <Pager page={page} setPage={setPage} more={studies.length > 8} />
                </div>
              </section>
            )}
            {experiments && (
              <section className="panel">
                <div className="panel-heading">
                  <h2>实验路径</h2>
                </div>
                <div className="research-body">
                  <input
                    aria-label="实验研究 ID"
                    placeholder="按完整研究 ID 查询"
                    value={filter}
                    onChange={(e) => {
                      setFilter(e.target.value);
                      setEp(0);
                    }}
                  />
                  {ancestor && (
                    <>
                      <button onClick={() => setAncestor(null)}>关闭父实验</button>
                      <ExperimentRow
                        key={ancestor.trial_id}
                        trial={ancestor}
                        follow={follow}
                        copy={copyTrial}
                      />
                    </>
                  )}
                  {!trials.length && <span className="muted">暂无实验</span>}
                  {trials.slice(0, 8).map((t) => (
                    <ExperimentRow key={t.trial_id} trial={t} follow={follow} copy={copyTrial} />
                  ))}
                  <Pager page={ep} setPage={setEp} more={trials.length > 8} />
                </div>
              </section>
            )}
          </div>
        )}
        {!experiments && (
          <div className="research">
            {!editing && !selected && (
              <section className="panel blank">
                <h2>{validating ? "选择需要检验的策略" : "选择一项研究查看排名"}</h2>
                <span>从研究列表打开记录，或在策略中心创建新研究。</span>
                <button onClick={() => go("strategies")}>选择策略模板</button>
              </section>
            )}
            {!editing && selected && (
              <section className="panel selected-study">
                <div className="panel-heading">
                  <h2>研究详情</h2>
                  <button onClick={() => choose("")}>收起</button>
                </div>
                <div className="research-body">
                  {report ? (
                    <SearchDetail
                      key={selected}
                      validating={validating}
                      go={go}
                      report={report}
                      submit={submit}
                      copy={copySearch}
                      refresh={update}
                      notify={notify}
                      busy={busy}
                      page={rp}
                      setPage={setRp}
                      history={history}
                      setHistory={setHistory}
                      rows={rows}
                    />
                  ) : (
                    "等待读取 " + selected
                  )}
                </div>
              </section>
            )}
            {editing && (
              <section className="panel" id="research-editor">
                <div className="panel-heading">
                  <h2>
                    研究草稿 <small>自动保存在本机</small>
                  </h2>
                  {type === "searches" && (
                    <button
                      disabled={!parsed || Object.values(badAxes).some(Boolean)}
                      onClick={() => saveVersion(parsed)}
                    >
                      保存策略版本
                    </button>
                  )}
                </div>
                <div className="research-body">
                  <div className="editor-selects">
                    <select
                      aria-label="研究类型"
                      value={type}
                      onChange={(e) => {
                        setType(e.target.value);
                        setBranch("");
                        setJson(false);
                        setDraftError("");
                      }}
                    >
                      <option value="searches">自定义策略搜索</option>
                      <option value="experiments">MACD 批量实验</option>
                    </select>
                    {source ? (
                      <select
                        aria-label="模板行情快照"
                        value={parsed?.market?.dataset || source.dataset}
                        onChange={(e) => {
                          const snap = markets.find((m) => m.dataset === e.target.value);
                          if (parsed?.market)
                            fork(type, {
                              ...parsed,
                              study_id: "web-" + Date.now(),
                              market: {
                                dataset: snap.dataset,
                                version: snap.version,
                                interval: snap.intervals[parsed.market.interval]
                                  ? parsed.market.interval
                                  : snap.base,
                              },
                            });
                          else {
                            setDataset(e.target.value);
                            setBranch("");
                            setDraftError("");
                          }
                        }}
                      >
                        {parsed?.market?.dataset && !current && (
                          <option value={parsed.market.dataset}>
                            草稿 · {parsed.market.dataset}
                          </option>
                        )}
                        {markets.map((m) => (
                          <option key={m.dataset} value={m.dataset}>
                            {m.dataset} · {m.source}
                            {m.synthetic ? " · 合成" : ""} · {m.version.slice(0, 10)}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <button
                        disabled={marketsState.pending}
                        onClick={async () => {
                          const item = await marketsState.create();
                          if (item && parsed?.market)
                            fork(type, {
                              ...parsed,
                              market: {
                                ...parsed.market,
                                dataset: item.dataset,
                                version: item.version,
                              },
                            });
                        }}
                      >
                        创建合成数据集
                      </button>
                    )}
                    <select
                      aria-label="草稿"
                      value={branch}
                      onChange={(e) => {
                        const id = e.target.value;
                        setBranch(id);
                        setDraftError("");
                        if (id) {
                          try {
                            setDataset(JSON.parse(drafts[id]).market.dataset);
                          } catch {}
                          setType(id.split(".")[0] === "experiments" ? "experiments" : "searches");
                        }
                      }}
                    >
                      <option value="">当前模板草稿</option>
                      {Object.keys(drafts)
                        .filter((k) => k.startsWith(type + ".copy-"))
                        .map((k) => (
                          <option key={k} value={k}>
                            {draftLabel(k, drafts[k])}
                          </option>
                        ))}
                    </select>
                  </div>
                  {parsed?.market && (
                    <div className="note pinned" title={parsed.market.version}>
                      行情 · {String(parsed.market.dataset)} ·{" "}
                      {String(
                        parsed.market.version ||
                          (parsed.market.dataset === "web-demo" ? "合成示例" : "自动获取"),
                      ).slice(0, 12)}{" "}
                      {current?.synthetic ? " · 合成" : ""} · 单仓做多 · 下一根开盘成交
                      {fixed && (
                        <div className={shortage ? "negative" : "muted"}>
                          {period} 可用 {(available || 0).toLocaleString()} 根，主周期至少需要{" "}
                          {required.toLocaleString()} 根（含预热）。
                          {shortage ? "请更换周期或减少样本量。" : ""}
                        </div>
                      )}
                    </div>
                  )}
                  {!source && (
                    <span className="muted">
                      本地暂无快照。可创建合成数据集用于离线验证，或到行情中心导入 CSV。
                    </span>
                  )}
                  {type === "searches" && (
                    <div className="rule-line">
                      <button aria-pressed={!json} onClick={() => setJson(false)}>
                        条件树
                      </button>
                      <button aria-pressed={json} onClick={() => setJson(true)}>
                        CLI JSON
                      </button>
                    </div>
                  )}
                  {json || type === "experiments" || !parsed ? (
                    <textarea
                      aria-label="研究配置 JSON"
                      value={text}
                      spellCheck={false}
                      onChange={(e) => write(e.target.value)}
                    />
                  ) : (
                    <RuleEditor
                      key={slot}
                      axisValidity={(name, bad) => setBadAxes((old) => ({ ...old, [name]: bad }))}
                      plan={parsed}
                      change={(delta) => write(format({ ...parsed, ...delta }))}
                    />
                  )}
                  <span className="muted">
                    切换模板保留草稿。修改已有搜索请使用新的研究 ID，续跑只允许增加预算。
                  </span>
                  {draftError && (
                    <span role="alert" className="negative">
                      {draftError}
                    </span>
                  )}
                  {type === "searches" && parsed?.strategy && (
                    <SingleRun
                      plan={parsed}
                      disabled={busy || shortage || Object.values(badAxes).some(Boolean)}
                      run={(body) => submit("searches", body)}
                      key={slot + JSON.stringify(parsed.space)}
                    />
                  )}
                  <button
                    className="primary run-submit"
                    disabled={
                      busy || shortage || !text.trim() || Object.values(badAxes).some(Boolean)
                    }
                    onClick={() => submit(type, parsed)}
                  >
                    提交后台任务
                  </button>
                </div>
              </section>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

// A single candidate uses the same folds, scorer and untouched holdout as a search.
function SingleRun({ plan, disabled, run }) {
  const [picks, select] = useState({});
  const axes = Object.entries(plan.space || {});
  if (axes.some(([, values]) => !Array.isArray(values) || !values.length)) return null;
  function submit() {
    const space = Object.fromEntries(axes.map(([key, values]) => [key, [values[picks[key] || 0]]]));
    run({
      ...plan,
      space,
      study_id: "single-" + Date.now(),
      method: "grid",
      budget: 1,
      origin: "user",
    });
  }
  return (
    <details>
      <summary>单组回测</summary>
      <p className="muted">
        固定每个参数，使用相同的训练与验证区间。在自动探索中单独记为一项研究，不查看测试段。
      </p>
      <div className="rule-line">
        {axes.map(([key, values]) => (
          <label key={key}>
            {key}
            <select
              value={picks[key] || 0}
              onChange={(e) => select({ ...picks, [key]: Number(e.target.value) })}
            >
              {values.map((v, i) => (
                <option key={i} value={i}>
                  {JSON.stringify(v)}
                </option>
              ))}
            </select>
          </label>
        ))}
        <button disabled={disabled} onClick={submit}>
          回测所选组合
        </button>
      </div>
    </details>
  );
}
