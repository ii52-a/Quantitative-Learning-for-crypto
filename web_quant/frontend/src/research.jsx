import React, { useEffect, useState } from "react";
import { RuleEditor } from "./RuleEditor";
import { Pager, Replay, SearchDetail } from "./ResearchDetail";
import { active, api, numberText, statusNames } from "./api";

const format = (value) => JSON.stringify(value, null, 2);
function template(type, snapshot) {
  const market = snapshot
    ? { dataset: snapshot.dataset, interval: snapshot.base, version: snapshot.version }
    : { dataset: "demo", interval: "1m" };
  const study = { study_id: "web-" + Date.now(), origin: "user", market };
  if (type === "experiments")
    return {
      ...study,
      hypothesis: "比较 MACD 快线周期",
      bars: 500,
      leverage: 1,
      slippage_bps: 2,
      candidates: [{ fast: 9 }, { fast: 12 }],
    };
  const cross = (op, period) => ({
    op,
    left: { indicator: "close" },
    right: { indicator: "ema", period },
  });
  return {
    ...study,
    hypothesis: "比较独立的 EMA 入场和离场周期",
    method: "random",
    budget: 3,
    seed: 42,
    strategy: { entry: cross("cross_up", "$entry"), exit: cross("cross_down", "$exit") },
    space: { entry: [6, 9, 12], exit: [9, 12, 15] },
  };
}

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

export function Research({ jobs, cancel, notify, onSubmit }) {
  const [markets, setMarkets] = useState([]);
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
  const update = () => setRefresh((v) => v + 1);
  const tasks = jobs.filter((j) => ["search", "experiment"].includes(j.kind));
  const status = tasks
    .slice(0, 5)
    .map((j) => j.id + j.status)
    .join();
  useEffect(() => {
    const controller = new AbortController();
    const get = (path) => api("/research/" + path, { signal: controller.signal });
    let timer;
    async function poll() {
      const search = "searches/" + selected;
      const options = "?limit=10&offset=" + rp * 10;
      const results = await Promise.allSettled([
        get("markets"),
        get(
          "searches?" +
            new URLSearchParams({ q: query, limit: 9, offset: page * 8, ...(sealed ? { sealed } : {}) }),
        ),
        get(
          "experiments?" +
            new URLSearchParams({
              lineage: true,
              limit: 9,
              offset: ep * 8,
              ...(filter ? { study: filter } : {}),
            }),
        ),
        selected ? get(search + options) : null,
        selected && history ? get(search + "/trials" + options) : null,
      ]);
      if (controller.signal.aborted) return;
      const [sources, searches, experiments, details, candidates] = results.map((r) => r.value);
      setMarkets(sources || []);
      setStudies(searches || []);
      setTrials(experiments || []);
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
  }, [selected, page, ep, rp, query, sealed, filter, history, refresh, status]);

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
    if (draft === undefined) setDrafts((old) => ({ ...old, [slot]: format(template(type, source)) }));
  }, [slot, draft]);
  function write(value) {
    setDrafts((old) => ({ ...old, [slot]: value }));
    setDraftError("");
  }
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch {}
  function fork(next, config) {
    const key = next + ".copy-" + Date.now();
    setDrafts((old) => ({ ...old, [key]: format(config) }));
    setBranch(key);
    setType(next);
    setDataset(config.market.dataset);
    setJson(false);
    setDraftError("");
    document.getElementById("research-editor")?.scrollIntoView({ block: "start" });
  }
  function copySearch() {
    const { market, plan } = report;
    fork("searches", {
      ...plan,
      study_id: "web-" + Date.now(),
      origin: "user",
      market: { ...plan.market, dataset: market.dataset, version: market.version, start: market.start },
    });
  }
  function copyTrial(t) {
    const s = t.scenario;
    fork("experiments", {
      study_id: t.study_id,
      origin: "user",
      hypothesis: t.hypothesis,
      parent_trial_id: t.trial_id,
      market: { dataset: s.dataset, version: s.dataset_version, start: s.start, interval: s.interval },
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
      if (!body) throw Error("JSON 无效，请检查研究配置");
      const job = await api("/research/" + path, { method: "POST", body, timeoutMs: 120000 });
      onSubmit(job);
      update();
      if (path === "experiments") {
        setFilter(body.study_id);
        setEp(0);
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
      <section className="panel">
        <div className="panel-heading">
          <h2>QuantLab 共享工作区</h2>
          <button onClick={update}>刷新记录</button>
        </div>
        <div className="research-body">
          <div className="muted">CLI 与 Web 共享行情和研究记录。以下为 Web 后台任务。</div>
          {error && (
            <span role="alert" className="negative">
              {error}
            </span>
          )}
          {tasks
            .filter((j, i) => active(j) || i < 3)
            .map((j) => (
              <div className="research-job" key={j.id}>
                <strong>Web · {j.config.study_id}</strong>
                <span className={["failed", "interrupted"].includes(j.status) ? "negative" : "muted"}>
                  {statusNames[j.status]} · {j.message}
                </span>
                {active(j) ? (
                  <button onClick={() => cancel(j)}>取消</button>
                ) : (
                  j.kind === "search" &&
                  j.status === "completed" && (
                    <button onClick={() => choose(j.config.study_id)}>查看研究</button>
                  )
                )}
              </div>
            ))}
        </div>
      </section>
      <div className="research-grid">
        <div className="research">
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
                  onClick={() => choose(s.study_id)}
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
        </div>
        <div className="research">
          {selected && (
            <section className="panel">
              <div className="panel-heading">
                <h2>研究详情</h2>
                <button onClick={() => choose("")}>收起</button>
              </div>
              <div className="research-body">
                {report ? (
                  <SearchDetail
                    key={selected}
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
          <section className="panel" id="research-editor">
            <div className="panel-heading">
              <h2>提交研究</h2>
              <span>本机草稿</span>
            </div>
            <div className="research-body">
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
                  value={source.dataset}
                  onChange={(e) => {
                    setDataset(e.target.value);
                    setBranch("");
                    setDraftError("");
                  }}
                >
                  {markets.map((m) => (
                    <option key={m.dataset} value={m.dataset}>
                      {m.dataset} · {m.source}
                      {m.synthetic ? " · 合成" : ""} · {m.version.slice(0, 10)}
                    </option>
                  ))}
                </select>
              ) : (
                <span>
                  尚无行情。运行 <code>uv run --locked quant data sample</code> 创建合成样例。
                </span>
              )}
              <select
                aria-label="草稿"
                value={branch}
                onChange={(e) => {
                  const id = e.target.value;
                  setBranch(id);
                  setDraftError("");
                  if (id) {
                    setType(id.split(".")[0] === "experiments" ? "experiments" : "searches");
                  }
                }}
              >
                <option value="">当前模板草稿</option>
                {Object.keys(drafts)
                  .filter((k) => k.startsWith(type + ".copy-"))
                  .map((k) => (
                    <option key={k} value={k}>
                      副本 · {k.split("-").pop()}
                    </option>
                  ))}
              </select>
              {parsed?.market && (
                <code>
                  实际提交 · {String(parsed.market.dataset)} ·{" "}
                  {String(parsed.market.version || "自动获取")}
                </code>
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
              <button
                className="primary"
                disabled={busy || !text.trim() || Object.values(badAxes).some(Boolean)}
                onClick={() => submit(type, parsed)}
              >
                提交后台任务
              </button>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
