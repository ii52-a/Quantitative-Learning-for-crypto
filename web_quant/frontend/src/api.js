export async function api(path, options = {}) {
  const { timeoutMs = 15000, ...requestOptions } = options;
  let response;
  try {
    response = await fetch("/api" + path, {
    ...requestOptions,
    signal: options.signal
      ? AbortSignal.any([options.signal, AbortSignal.timeout(timeoutMs)])
      : AbortSignal.timeout(timeoutMs),
    headers: { "Content-Type": "application/json", ...options.headers },
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
    });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error(error.name === "TimeoutError"
      ? "本地计算服务响应超时，请检查服务状态。"
      : "无法连接本地计算服务，请启动 web_quant/open_web.cmd 后重试。");
  }
  if (!response.ok) {
    let message = response.statusText;
    try {
      const payload = await response.json();
      message = Array.isArray(payload.detail)
        ? payload.detail
            .map(
              (item) => (item.loc?.slice(1).join(".") || "") + " " + item.msg,
            )
            .join("；")
        : payload.detail || JSON.stringify(payload);
    } catch {}
    throw new Error(message);
  }
  return response.json();
}
export const timeText = (value) =>
  value ? new Date(value).toLocaleString("zh-CN", { hour12: false }) : "—";
export const numberText = (value, digits = 2) => {
  if (value === undefined || value === null) return "—";
  if (String(value).includes("inf"))
    return String(value).startsWith("-") ? "−∞" : "∞";
  return Number(value).toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
};
export const active = (job) =>
  job &&
  !["completed", "failed", "cancelled", "interrupted"].includes(job.status);
export const statusNames = {
  active: "进行中",
  paused: "已暂停",
  liquidated: "已强平",
  risk_stop: "风险终止",
  ready: "预算完成",
  partial: "可续跑",
  archived: "已归档",
  sealed: "已封存",
  queued: "等待执行",
  starting: "启动中",
  running: "运行中",
  cancelling: "取消中",
  completed: "已完成",
  failed: "失败",
  cancelled: "已取消",
  interrupted: "异常中断",
};
export const kindNames = {
  backtest: "策略回测",
  optimization: "参数优化",
  holdout: "样本外测试",
  enhanced: "强化回测",
  report: "导出报告",
  live: "模拟回放",
  preview: "映射缺口预览",
  experiment: "QuantLab 实验",
  search: "QuantLab 搜索",
  engine: "逐根回测",
};
