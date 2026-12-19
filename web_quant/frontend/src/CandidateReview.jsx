import React, { useState } from "react";
import { api, numberText } from "./api";
import { labels, describeParams } from "./Results";
import { SaveCandidate } from "./SavedStrategies";

export function CandidateReview({ report, row, launch, go }) {
  const [result, setResult] = useState(null);
  const [edited, edit] = useState({});
  const [busy, wait] = useState(false);
  const [error, fail] = useState("");
  const { plan, market } = report;
  const reference = JSON.parse(sessionStorage.getItem("baseline."+plan.study_id) || "null");
  const baseline = reference || (report.ranking[0] || report.closest?.[0])?.params || {};
  const changes = Object.entries(row.params).filter(([key, value]) =>
    typeof value === "number" && baseline[key] != null && Number(baseline[key]) !== value
  );

  async function verify() {
    wait(true);
    fail("");
    try {
      const data = await api("/research/searches/"+plan.study_id+"/trials/"+row.trial_id+"/refill", {
        method:"POST", timeoutMs:180000,
      });
      setResult(data);
    } catch(e) {
      fail(e.message);
    } finally {
      wait(false);
    }
  }

  function rerun(event) {
    event.preventDefault();
    const space = {...result.plan.space};
    for (const [key,value] of Object.entries(edited)) space[key]=[Number(value)];
    launch({...result.plan,space,study_id:"single-"+crypto.randomUUID()});
  }

  return (
    <section className="candidate-review">
      <div className="quick-line">
        <strong>{row.eligible ? "当前候选" : "未达标 · 仅供分析"}</strong>
        <small>编号 {row.trial_id.slice(0,8)}</small>
      </div>
      <small>与{reference ? "开始调参前的单组值" : "当前列表首项"}相比</small>
      <div className="candidate-changes">
        {changes.length ? changes.map(([key,value])=>
          <span key={key}>{labels[key] || key} {baseline[key]} → {value}</span>
        ) : <small>没有可比较的数值变化</small>}
      </div>
      {!result && <button className="primary" disabled={busy} onClick={verify}>
        {busy ? "正在核对成交与汇总…" : "回填并复算"}
      </button>}
      {error && <p role="alert">{error}</p>}
      {result && <>
        <strong role="status">复算一致 · {result.segments.length} 段，共 {result.fills} 笔成交</strong>
        <small>原记录汇总已核对。原规则与回填规则逐笔回放一致，滚动训练段可能重叠。未读取留出段。</small>
        <small>{market.symbol} · {market.interval} · {market.synthetic?"合成行情":market.source} · {plan.costs.leverage} 倍 · 单边费率 {numberText(plan.costs.fee_rate*100,4)}% · 滑点 {plan.costs.slippage_bps} bps</small>
        <div className="candidate-check">
          <small>验证净收益均值 {numberText(result.stability.mean)}% · 最差 {numberText(result.stability.worst)}%
            {result.plan.split.folds>1 && " · 标准差 "+numberText(result.stability.deviation)+" 个百分点"}
          </small>
          <small>{result.stability.double_fee == null ? "费率为零或加倍超限，未做费用压力测试" :
            "手续费加倍后平均净收益 "+numberText(result.stability.double_fee)+"%"}</small>
          <small>{result.stability.neighbors ?
            "相邻合格组合 "+result.stability.neighbors+" 组 · 平均分 "+numberText(result.stability.neighbor_mean)
            : "未观察到合格邻居，暂不能判断参数稳定性"}</small>
        </div>
        <form onSubmit={rerun}>
          <div className="candidate-values">
            {Object.entries(result.plan.space).map(([key,[value]])=>
              typeof value==="number" ?
                <label key={key}>{labels[key] || key}
                  <input aria-label={"回填"+(labels[key]||key)} type="number" step="any" required
                    value={edited[key] ?? value} onChange={e=>edit({...edited,[key]:e.target.value})}/>
                </label> : <small key={key}>{describeParams({[key]:value})}</small>
            )}
          </div>
          <button type="submit">按原行情和费用另跑单组</button>
        </form>
        <small>修改后请先另跑，结果会另存为新研究。下方保存的是原候选。</small>
      </>}
      <SaveCandidate row={row} go={go}/>
    </section>
  );
}
