import React, { useState } from "react";

export function ContractSettings() {
  const [grid, setGrid] = useState(false);
  return (
    <details>
      <summary>历史资金费与合约精度</summary>
      <label>
        资金费记录（JSON，UTC 毫秒）
        <input name="settlements" type="file" accept=".json" />
      </label>
      <small>导入后请将固定费率设为 0。记录需覆盖所有结算时点。</small>
      <label>
        <input type="checkbox" checked={grid} onChange={e => setGrid(e.target.checked)} />
        按合约步长撮合
      </label>
      {grid && [
        ["tick", "价格步长", 0.01],
        ["step", "数量步长", 0.001],
        ["min_notional", "最小开仓金额 USDT", 5],
      ].map(([name, title, value]) => (
        <label key={name}>{title}
          <input type="number" required min={0} step="any" name={name} defaultValue={value} />
        </label>
      ))}
    </details>
  );
}

export async function contract(form) {
  const data = new FormData(form);
  const file = data.get("settlements");
  const risk = {};
  if (file?.name) {
    try {
      risk.funding = JSON.parse(await file.text());
      if (!Array.isArray(risk.funding?.points)) throw new Error();
    } catch {
      throw new Error("资金费文件需为包含 points 结算记录的 JSON 对象");
    }
  }
  if (data.has("tick")) {
    risk.filters = Object.fromEntries(["tick", "step", "min_notional"].map(k => [k, Number(data.get(k))]));
  }
  return risk;
}
