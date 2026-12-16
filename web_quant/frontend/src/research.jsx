import React, { useEffect, useState } from "react";
import { active, api, numberText, statusNames } from "./api";

const format = (value) => JSON.stringify(value, null, 2);
function template(type, snapshot) {
  const market = snapshot
    ? { dataset: snapshot.dataset, interval: snapshot.base, version: snapshot.version }
    : { dataset: "demo", interval: "1m" };
  const study = { study_id: "web-" + Date.now(), origin: "user", market };
  if (type === "experiments") return {
    ...study, hypothesis: "比较 MACD 快线周期", bars: 500, leverage: 1,
    slippage_bps: 2, candidates: [{ fast: 9 }, { fast: 12 }],
  };
  const cross = (op, period) => ({
    op, left: { indicator: "close" }, right: { indicator: "ema", period },
  });
  return {
    ...study, hypothesis: "比较独立的 EMA 入场和离场周期",
    method: "random", budget: 3, seed: 42,
    strategy: { entry: cross("cross_up", "$entry"), exit: cross("cross_down", "$exit") },
    space: { entry: [6, 9, 12], exit: [9, 12, 15] },
  };
}

function Source({ market }) {
  const version = market.version || market.dataset_version;
  if (!version) return <span>旧版合成基准</span>;
  return <span title={version}>{market.dataset} · {market.source} · {market.interval}
    {market.synthetic && " · 合成"} · {version.slice(0, 10)}</span>;
}

export function Research({ jobs, cancel, notify, onSubmit }) {
  const [type, setType] = useState("searches");
  const [markets, setMarkets] = useState([]);
  const [dataset, setDataset] = useState("");
  const [draft, setDraft] = useState("");
  const [studies, setStudies] = useState([]);
  const [trials, setTrials] = useState([]);
  const [selected, setSelected] = useState("");
  const [report, setReport] = useState(null);
  const [budget, setBudget] = useState(1);
  const [busy, setBusy] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const tasks = jobs.filter((job) => ["search", "experiment"].includes(job.kind));

  useEffect(() => {
    const controller = new AbortController();
    const get = (path) => api("/research/" + path, { signal: controller.signal });
    let timer;
    async function update() {
      try {
        const [sources, searches, experiments, details] = await Promise.all([
          get("markets"), get("searches"), get("experiments?limit=20"),
          selected ? get("searches/" + selected) : null,
        ]);
        if (controller.signal.aborted) return;
        setMarkets(sources);
        setStudies(searches);
        setTrials(experiments);
        setReport(details);
      } catch (error) {
        if (!controller.signal.aborted) notify(error);
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(update, 5000);
      }
    }
    update();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [selected, refresh]);

  async function submit(path, body) {
    setBusy(true);
    try {
      onSubmit(await api("/research/" + path, { method: "POST", body: JSON.parse(body) }));
      setRefresh((n) => n + 1);
    } catch (error) { notify(error); }
    finally { setBusy(false); }
  }
  const source = markets.find((m) => m.dataset === dataset) || markets[0];
  const text = draft || format(template(type, source));
  return <div className="research">
    <section className="panel">
      <div className="panel-heading">
        <h2>QuantLab 共享工作区</h2>
        <button onClick={() => setRefresh((n) => n + 1)}>刷新记录</button>
      </div>
      <div className="research-body">
        <div className="muted">这里与 CLI 共用行情版本、实验和搜索排名。旧版回测与参数探索单独记录。</div>
        {tasks.filter((job, i) => active(job) || i < 3).map((job) =>
          <div className="research-job" key={job.id}>
            <strong>{job.config.study_id}</strong>
            <span className={job.status === "failed" ? "negative" : "muted"}>
              {statusNames[job.status]} · {job.message}
            </span>
            {active(job) && <button onClick={() => cancel(job)}>取消</button>}
          </div>)}
      </div>
    </section>
    <div className="research-grid">
      <section className="panel">
        <div className="panel-heading"><h2>提交研究</h2><span>JSON</span></div>
        <div className="research-body">
          <select aria-label="研究类型" value={type}
            onChange={(e) => { setType(e.target.value); setDraft(""); }}>
            <option value="searches">自定义策略搜索</option>
            <option value="experiments">MACD 批量实验</option>
          </select>
          {source ? <select aria-label="模板行情快照" value={source.dataset}
            onChange={(e) => { setDataset(e.target.value); setDraft(""); }}>
            {markets.map((m) => <option key={m.dataset} value={m.dataset}>
              {m.dataset} · {m.source}{m.synthetic ? " · 合成" : ""} · {m.version.slice(0, 10)}
            </option>)}
          </select> : <div>尚无本地行情。可运行 <code>uv run --locked quant data sample</code> 创建合成样例。</div>}
          <span className="muted">可粘贴 CLI 配置。切换类型或快照会重置模板，提交以 JSON 为准。</span>
          <textarea aria-label="研究配置 JSON" value={text} spellCheck={false}
            onChange={(e) => setDraft(e.target.value)} />
          <button className="primary" disabled={busy || !text.trim()}
            onClick={() => { setDraft(text); submit(type, text); }}>提交后台任务</button>
        </div>
      </section>
      <div className="research">
        <section className="panel">
          <div className="panel-heading"><h2>策略搜索</h2><span>已完成 / 累计预算</span></div>
          <div className="research-body">
            {studies.length === 0 && <span className="muted">尚无搜索记录</span>}
            {studies.map((s) => <button key={s.study_id} className="research-job"
              aria-pressed={selected === s.study_id} onClick={() => {
                setReport(null); setSelected(s.study_id);
                setBudget(Math.min(s.unique, Math.max(s.budget, s.completed + 1)));
                setRefresh((n) => n + 1);
              }}>
              <strong>{s.study_id}</strong>
              <span>{s.method} · {s.completed} / {s.budget}{s.finalized && " · 已封存"}</span>
            </button>)}
            {report && <>
              <strong>{report.plan.origin} · {report.plan.hypothesis}</strong>
              <Source market={report.market} />
              <div className="toolbar">
                <button onClick={() => {
                  setType("searches");
                  setDataset(report.market.dataset);
                  setDraft(format({ ...report.plan, origin: "user", study_id: "web-" + Date.now(),
                    market: { ...report.plan.market, dataset: report.market.dataset,
                      version: report.market.version, start: report.market.start } }));
                }}>复制为新研究</button>
                {report.final ? <strong>已封存</strong> : report.completed < report.unique &&
                  <><label>累计预算 <input type="number" min="1" max={report.unique} value={budget}
                    onChange={(e) => setBudget(e.target.value)} /></label>
                  <button disabled={busy || budget <= report.completed || budget > report.unique}
                    onClick={() => submit("searches/" + selected + "/resume", format({budget: Number(budget)}))}>
                    续跑</button></>}
              </div>
              <span className="muted">有效候选 {report.eligible} · 最多展示验证排名前 10 项</span>
              {report.ranking.map((row, i) => <details key={row.trial_id}>
                <summary>#{i + 1}　验证分 {numberText(row.score, 4)}　{row.trial_id.slice(0, 8)}</summary>
                <pre>{format(row)}</pre>
              </details>)}
              {report.final && <details><summary>封存测试结果</summary><pre>{format(report.final)}</pre></details>}
            </>}
          </div>
        </section>
        <section className="panel">
          <div className="panel-heading"><h2>最近实验</h2><span>最多 20 条</span></div>
          <div className="research-body">
            {!trials.length && <span className="muted">尚无实验记录</span>}
            {trials.map((t) => <details key={t.trial_id}>
              <summary>{t.study_id} · {t.origin} · {t.summary
                ? "收益 " + numberText(t.summary.return_pct) + "% · " + t.summary.trades + " 笔"
                : t.status}</summary>
              <Source market={t.scenario} />
              <pre>{format(t)}</pre>
            </details>)}
          </div>
        </section>
      </div>
    </div>
  </div>;
}
