// Run after npm ci and npm run build. Uses a private workspace and loopback server.
import { chromium, expect } from "@playwright/test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { resolve, join } from "node:path";
import { fileURLToPath } from "node:url";
import { spawn, execFileSync } from "node:child_process";
import { createServer } from "node:net";
import { once } from "node:events";
import { setTimeout as delay } from "node:timers/promises";

const cwd = fileURLToPath(new URL("../../", import.meta.url));
const tmp = mkdtempSync(join(tmpdir(), "quant-p5-"));
const env = {
  ...process.env,
  QUANTLAB_WORKSPACE: join(tmp, "workspace"),
  QUANTLAB_WEB_RUNTIME: join(tmp, "runtime"),
  QUANTLAB_AUDIT_DIR: join(tmp, "audit"),
};
const python =
  process.env.QUANTLAB_PYTHON ||
  resolve(cwd, ".venv", process.platform === "win32" ? "Scripts/python.exe" : "bin/python");
const cli = (...args) =>
  JSON.parse(
    execFileSync(python, ["-m", "quantlab", ...args, "--json"], { cwd, env, encoding: "utf8" }),
  );
const socket = createServer().listen(0, "127.0.0.1");
await once(socket, "listening");
const port = socket.address().port;
await new Promise((done) => socket.close(done));
const url = "http://127.0.0.1:" + port;
let server, browser, page, live;
try {
  cli("data", "sample");
  cli("data", "sample", "--dataset", "zbtc", "--symbol", "BTCUSDT");
  const plan = cli(
    "search",
    "plan",
    "--study",
    "agent-demo",
    "--indicator",
    "ema",
    "--budget",
    "2",
    "--confirm",
    "5m",
  );
  plan.min_trades = 0;
  const config = join(tmp, "plan.json");
  writeFileSync(config, JSON.stringify(plan));
  cli("search", "run", "--config", config, "--actor", "agent");
  server = spawn(python, ["-m", "web_quant.start", "--port", String(port)], {
    cwd,
    env,
    stdio: ["ignore", "ignore", "inherit"],
  });
  await expect
    .poll(
      async () =>
        fetch(url + "/api/health")
          .then((r) => r.ok)
          .catch(() => false),
      { timeout: 25000 },
    )
    .toBe(true);
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
  page = await browser.newPage({ viewport: { width: 1440, height: 980 } });
  const failures = [];
  page.on("pageerror", (e) => {
    console.error(e);
    failures.push(e.message);
  });
  const button = (name) => page.getByRole("button", { name, exact: true });
  const label = (name) => page.getByLabel(name, { exact: true });
  const report = async (name) =>
    (await page.request.get(url + "/api/research/searches/" + name)).json();
  const waitCount = async (name, n) =>
    expect.poll(async () => (await report(name)).completed, { timeout: 30000 }).toBe(n);
  page.setDefaultTimeout(9000);
  await page.goto(url);
  await button("行情中心").click();
  await button("行情看板").click();
  await expect(page.locator(".candle-area canvas").first()).toBeVisible();
  await expect(page.locator(".ticks time")).toHaveCount(40);
  await label("切换合约数据集").selectOption("zbtc");
  await expect(page.locator(".contract strong")).toContainText("BTCUSDT");
  await label("切换合约数据集").selectOption("demo");
  await button("1m").click();
  await expect(page.locator(".candle-area canvas").first()).toBeVisible();
  await expect(button("查看研究").first()).toBeVisible();
  if (process.env.QUANTLAB_SCREENSHOTS)
    await page.screenshot({ path: join(process.env.QUANTLAB_SCREENSHOTS, "terminal.png") });
  await button("运行轨迹").first().click();
  await expect(page.locator(".run-title")).toContainText("agent-demo");
  await expect(page.locator(".run-table tbody tr")).toHaveCount(2);
  await label("全部执行者").selectOption("agent");
  await page.locator(".run-entry").first().click();
  await expect(page).toHaveURL(/#runs.*id=/);
  await page.reload();
  await expect(label("全部执行者")).toHaveValue("agent");
  await expect(page.locator(".run-inspector")).toContainText("Agent · CLI");
  await button("参数散点").click();
  await expect(page.locator(".run-plot circle")).toHaveCount(2);
  await page.locator(".run-plot circle").first().click();
  if (process.env.QUANTLAB_SCREENSHOTS)
    await page.screenshot({ path: join(process.env.QUANTLAB_SCREENSHOTS, "runs.png") });
  await page.getByRole("button", { name: /^评估详情/ }).click();
  await expect(page.getByRole("dialog")).toContainText("验证折");
  await button("关闭评估").click();
  await button("时间线").click();
  await expect(page.locator(".run-event.checkpoint")).toHaveCount(2);
  await page.setViewportSize({ width: 390, height: 844 });
  await button("队列").click();
  await page.locator(".run-entry").first().click();
  await expect(page.locator(".run-event.started")).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  if (process.env.QUANTLAB_SCREENSHOTS)
    await page.screenshot({ path: join(process.env.QUANTLAB_SCREENSHOTS, "runs-mobile.png") });
  await button("运行详情").click();
  await expect(page.locator(".run-inspector")).toBeVisible();
  await page.setViewportSize({ width: 1440, height: 980 });
  await button("行情中心").click();
  await button("行情看板").click();
  await button("展开图表").click();
  await page.keyboard.press("Escape");
  await expect(button("展开图表")).toBeVisible();
  await page.mouse.move(4, 8);
  await page.locator("button:focus").evaluateAll(nodes => nodes.forEach(n => n.blur()));
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  if (process.env.QUANTLAB_SCREENSHOTS)
    await page.screenshot({ path: join(process.env.QUANTLAB_SCREENSHOTS, "terminal-mobile.png") });
  await page.setViewportSize({ width: 1440, height: 980 });
  await button("用此行情回测").click();
  await button("机器学习调参").click();
  await label("策略").selectOption("1");
  await page.getByText("杠杆、费用与样本").click();
  await label("杠杆倍数").fill("3");
  await button("打开规则编辑器").click();
  await button("CLI JSON").click();
  const draftPlan = JSON.parse(await label("研究配置 JSON").inputValue());
  expect(draftPlan.method).toBe("auto");
  expect(draftPlan.costs.leverage).toBe(3);
  expect(draftPlan.market.interval).toBe("1m");
  await button("CLI JSON").click();
  await page.locator(".rail").getByRole("button", { name: "行情中心" }).click();
  await button("导入 CSV").click();
  await page.getByLabel("数据集名称").fill("browser-import");
  await page.getByLabel("交易对", { exact: true }).fill("ETHUSDT");
  await page.getByLabel("行情类型").selectOption("synthetic");
  await page.locator('input[type="file"]').setInputFiles({
    name: "candles.csv",
    mimeType: "text/csv",
    buffer: Buffer.from("open_time,open,high,low,close,volume\n1735689600000,100,125,90,120,17\n"),
  });
  await button("确认导入").click();
  await expect(label("选择行情数据集")).toHaveValue("browser-import");
  await button("创建示例数据集").click();
  await expect(label("选择行情数据集")).toHaveValue("web-demo");
  await button("15m").click();
  await button("检查完整性").click();
  await expect(page.getByText("校验通过 · 无缺口")).toBeVisible();
  await button("载入回测").click();
  await label("交易方向").selectOption("$direction");
  await expect(label("direction 取值")).toHaveValue(/reverse/);
  await label("交易方向").selectOption("reverse");
  await expect(page.getByRole("heading", {name:"空头入场"})).toBeVisible();
  await page.getByText("逐仓风控与资金费").click();
  await label("8 小时资金费率").fill("0.0001");
  await button("回测所选组合").click();
  await expect(button("全部候选 · 1")).toBeVisible({ timeout: 25000 });
  await button("回放").first().click();
  await expect(label("逐根回放")).toBeVisible({ timeout: 25000 });
  await button("更多工具").click();
  await button("研究记录").click();
  await label("记录类型").selectOption("search");
  await button("归档").first().click();
  const preview = page.frameLocator('iframe[title="报告内容"]');
  await expect(preview.getByText("合成行情", { exact: true })).toBeVisible();
  await button("关闭报告").click();
  await button("研究报告").click();
  const download = page.waitForEvent("download");
  await page.getByRole("link", { name: "HTML" }).click();
  expect((await download).suggestedFilename()).toMatch(/^QuantLab-.*html$/);
  await button("运行任务").click();
  await button("查看").first().click();
  await expect(button("全部候选 · 1")).toBeVisible();
  await button("我的策略").click();
  await page.getByText("RSI 超卖反弹", { exact: true }).click();
  await expect(label("研究 ID")).toHaveValue(/^web-/);
  await expect(page.locator(".rule-summary").first()).toContainText("相对强弱");
  await button("+ 并且").first().click();
  await expect(page.locator(".rule-summary").first()).toContainText("并且");
  await button("移除").last().click();
  await button("取消分组").first().click();
  await button("保存本机草稿").click();
  await page.locator(".section-tabs").getByText("我的版本").click();
  await button("打开副本").click();
  await expect(page.getByLabel("假设")).toHaveValue(/RSI/);
  await page.getByText("单组回测", { exact: true }).click();
  await button("回测所选组合").click();
  await expect(page.getByRole("heading", { name: /^single-/ })).toBeVisible({ timeout: 25000 });
  await expect(button("全部候选 · 1")).toBeVisible({ timeout: 25000 });
  await page.getByRole("button", { name: /agent-demo.*CLI/ }).click();
  await label("累计预算").fill("3");
  await button("续跑").click();
  await waitCount("agent-demo", 3);
  await page.reload();
  await expect(page.getByRole("heading", { name: "agent-demo" })).toBeVisible();
  await button("回放").first().click();
  await button("回放").first().click();
  await expect(label("逐根回放")).toBeVisible({ timeout: 25000 });
  await button("后一根").click();
  await label("回放折").selectOption("1");
  await page.getByText(/参数热力图/).click();
  await button("复制为新研究").click();
  await label("研究 ID").fill("browser-copy");
  await label("条件").first().selectOption("any");
  await button("CLI JSON").click();
  const area = label("研究配置 JSON");
  const copy = JSON.parse(await area.inputValue());
  expect(copy.strategy.entry.op).toBe("any");
  await area.fill("{bad");
  await button("提交后台任务").click();
  await expect(page.locator("#research-editor [role=alert]")).toBeVisible();
  await area.fill(JSON.stringify(copy));
  await label("研究类型").selectOption("experiments");
  await label("研究类型").selectOption("searches");
  const draftID = await label("草稿").locator("option").last().getAttribute("value");
  await label("草稿").selectOption(draftID);
  await expect(label("研究 ID")).toHaveValue("browser-copy");
  await button("提交后台任务").click();
  await waitCount("browser-copy", 3);
  const ranked = cli("search", "run", "--study", "browser-copy", "--budget", "4");
  expect(await report("browser-copy")).toEqual(ranked);
  await page.setViewportSize({ width: 390, height: 844 });
  await button("刷新记录").click();
  await page.getByRole("button", { name: /browser-copy.*WEB/ }).click();
  await expect(button("验证排名 · 4")).toBeVisible();
  await button("检验稳健性").click();
  await page.getByText("稳健性分析与费用冲击").click();
  await button("计算验证段稳健性").click();
  await expect(page.getByText(/Pareto 前沿/)).toBeVisible({ timeout: 15000 });
  await expect(page.getByText(/存在样本复用风险/)).toBeVisible();
  await button("返回候选对比").click();
  await button("回放").first().click();
  await expect(label("逐根回放")).toBeVisible({ timeout: 25000 });
  await page.getByText(/参数热力图/).click();
  await expect
    .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
    .toBeLessThanOrEqual(390);
  await button("检验稳健性").click();
  await page.getByText("结束探索并封存").click();
  await page.getByPlaceholder("输入完整研究 ID 确认").fill("browser-copy");
  await button("确认封存").click();
  await expect(page.getByText(/测试结果只读/)).toBeVisible({ timeout: 20000 });
  await page.getByText("跨市场独立验证").click();
  await label("独立市场").selectOption("zbtc");
  await label("测试起点 UTC").fill("2025-01-06T00:00");
  await label("输入研究 ID 确认").fill("browser-copy");
  await button("验证封存策略").click();
  await expect(page.getByText(/独立测试 · BTCUSDT/)).toBeVisible({ timeout: 20000 });
  expect(cli("search", "audit", "--study", "browser-copy").external).toHaveLength(1);
  await button("切换导航").click();
  await button("更多工具").click();
  await button("研究记录").click();
  await button("批量实验").click();
  await button("新建批量实验").click();
  await label("模板行情快照").selectOption("demo");
  await label("交易方向").selectOption("short");
  const batch = JSON.parse(await area.inputValue());
  expect(batch.strategy).toBe("macd.short");
  batch.market.interval = "1m";
  await area.fill(JSON.stringify(batch));
  await button("提交后台任务").click();
  await page
    .locator("summary")
    .filter({ hasText: /净收益率 .* 笔/ })
    .first()
    .click({ timeout: 25000 });
  await button("实验回放").click();
  await expect(label("逐根回放")).toHaveCount(1, { timeout: 15000 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await button("全部记录").click();
  await label("记录类型").selectOption("verification");
  await expect(page.locator(".record-item")).toContainText("跨市场验证");
  await button("归档").first().click();
  await expect(preview.locator("header").getByText(/BTCUSDT/)).toBeVisible();
  await button("关闭报告").click();
  await label("记录类型").selectOption("search");
  await label("搜索记录").fill("browser-copy");
  await label("记录状态").selectOption("sealed");
  await expect(page.locator(".record-item")).toHaveCount(1);
  await button("归档").first().click();
  await expect(preview.getByRole("heading",{name:"最终测试 · 已封存"})).toBeVisible();
  await button("关闭报告").click();
  await button("研究报告").click();
  await expect(page.locator(".record-item")).toHaveCount(3);
  expect(cli("records", "list", "--scope", "report").total).toBe(3);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await button("全部记录").click();
  await expect(page.locator(".record-trial").first()).toBeVisible();
  await expect(page.locator(".toast")).toHaveCount(0);
  await expect(button("下一页")).toBeDisabled();
  await expect(page.locator(".record-list > .record-item")).toHaveCount(5);
  const related = page.locator(".record-children").filter({hasText:"研究报告 2"});
  await related.locator("summary").click();
  await expect(related.locator(".record-report")).toHaveCount(2);
  await expect(related.locator(".record-job")).toHaveCount(1);
  await related.locator("summary").click();
  await expect(page.locator(".record-trial").first()).toBeVisible();
  await page.mouse.move(0, 0);
  await page.evaluate(() => scrollTo(0, 0));
  if (process.env.QUANTLAB_SCREENSHOTS)
    await page.screenshot({ path: join(process.env.QUANTLAB_SCREENSHOTS, "records-mobile.png") });
  await page.setViewportSize({ width: 1440, height: 980 });
  await page.evaluate(() => scrollTo(0, 0));
  if (process.env.QUANTLAB_SCREENSHOTS)
    await page.screenshot({ path: join(process.env.QUANTLAB_SCREENSHOTS, "records.png") });
  await page.locator(".record-trial").first().getByRole("button", { name: "查看" }).click();
  await expect(button("关闭选中实验")).toBeVisible();
  // Pace real checkpoints so the browser is offline across several commits on any CPU.
  await page.goto(url + "/#runs?study=live-check");
  await page.reload();
  const paced = `
import time
from quantlab.application.plans import generate
from quantlab.application.search import run
from quantlab.infrastructure.settings import workspace
plan=generate("live-check","demo",None,"1m",["5m"],["ema"],range(30,38),"grid",48,42)
run(workspace(),plan,actor="agent",on_result=lambda row:time.sleep(0.2))
`;
  live = spawn(python, ["-c", paced], {cwd,env,stdio:["ignore","ignore","inherit"]});
  const finished = once(live,"exit");
  await expect(page.locator(".run-title")).toContainText("运行中");
  await expect(page.locator(".agent-monitor")).toContainText("运行中");
  await expect(page.locator(".run-plot circle").first()).toBeVisible();
  const checkpoints = page.locator(".run-event.checkpoint");
  await expect(checkpoints.first()).toBeVisible();
  await page.evaluate(()=>{
    window.delays = new Map();
    const watch = new MutationObserver(()=>{
      for (const node of document.querySelectorAll(".run-event.checkpoint")) {
        if (!window.delays.has(node.dataset.seq)) window.delays.set(node.dataset.seq, Date.now()-Number(node.dataset.at));
      }
    });
    watch.observe(document.querySelector(".run-events"), {subtree:true,childList:true});
  });
  await expect.poll(()=>checkpoints.count(),{timeout:8000,intervals:[100]}).toBeGreaterThanOrEqual(24);
  const samples=await page.evaluate(()=>Array.from(window.delays.values()).sort((a,b)=>a-b));
  console.log("Online checkpoint DOM latency (ms)",samples.length,"samples, P95",samples[Math.ceil(samples.length*0.95)-1]);
  await page.context().setOffline(true);
  await expect(page.locator(".run-feed [role=alert]")).toContainText("连接中断");
  const before = await checkpoints.count();
  await delay(1000);
  expect(await checkpoints.count()).toBe(before);
  await page.context().setOffline(false);
  expect((await finished)[0]).toBe(0);
  await expect(page.locator(".run-title")).toContainText("已完成");
  await expect(checkpoints).toHaveCount(48);
  const seq=await checkpoints.evaluateAll(nodes=>nodes.map(node=>node.dataset.seq));
  expect(new Set(seq).size).toBe(48);
  expect((await report("live-check")).completed).toBe(48);
  if (process.env.QUANTLAB_SCREENSHOTS)
    await page.screenshot({ path: join(process.env.QUANTLAB_SCREENSHOTS, "timeline.png") });
  await button("更多工具").click();
  await button("映射库").click();
  await expect(page.locator(".map-metrics")).toContainText("唯一评估");
  await expect(page.locator(".map-grid tbody button").first()).toBeVisible();
  await label("映射方向").selectOption("reverse");
  await button("筛选").click();
  await expect(page.locator(".atlas table:not(.map-grid) tbody tr").first()).toContainText("反手");
  await button("重置").first().click();
  await label("指标 / 因子").fill("ema");
  await button("筛选").click();
  const mappings=page.locator(".atlas table:not(.map-grid) tbody tr");
  await expect(mappings.first()).toContainText("ema");
  await button("验证净收益率").click();
  await button("评估数量").click();
  if (process.env.QUANTLAB_SCREENSHOTS)
    await page.screenshot({path:join(process.env.QUANTLAB_SCREENSHOTS,"mapping.png")});
  await mappings.first().locator("td:last-child button").click();
  await expect(page.getByRole("dialog")).toContainText("完整规则与成本");
  await button("设为对照").click();
  await mappings.nth(1).locator("td:last-child button").click();
  await expect(page.getByRole("dialog")).toContainText("比较");
  await button("关闭映射详情").click();
  await button("时间窗口").click();
  await expect(mappings.first()).toContainText("ETHUSDT");
  await page.locator(".map-grid tbody button").first().click();
  await button("按家族与起点预览").click();
  await expect(label("首个起点 · UTC")).not.toHaveValue("");
  await page.getByRole("button", {name:/仅预览家族/}).click();
  await label("首个起点 · UTC").fill("");
  await label("研究 ID").fill("live-check");
  await label("新增预算").fill("6");
  await page.getByPlaceholder("如 buy,sell · 默认时间 × 家族").fill("buy,sell");
  await button("计算缺口").click();
  await expect(page.locator(".scope-result .map-metrics")).toContainText("75.00%", {timeout:20000});
  await expect(page.locator(".scope-result .map-note")).toContainText("仍待算 10 条");
  await expect(page.locator(".map-grid td button")).toHaveCount(64);
  await expect(page.locator(".scope-result table:not(.map-grid) tbody tr")).toHaveCount(16);
  if (process.env.QUANTLAB_SCREENSHOTS)
    await page.screenshot({path:join(process.env.QUANTLAB_SCREENSHOTS,"coverage.png")});
  await page.locator(".map-grid td button").first().click();
  await expect(page.locator(".scope-result table:not(.map-grid) tbody tr")).toHaveCount(1);
  await page.setViewportSize({width:390,height:844});
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await page.setViewportSize({width:1440,height:980});
  await button("设置补全任务").click();
  await button("提交补全").click();
  await expect(page.locator(".fill-layout .map-metrics")).toContainText("84.38%",{timeout:30000});
  await expect(button("续跑设置")).toBeVisible();
  const fillId = new URLSearchParams(new URL(page.url()).hash.split("?")[1]).get("id");
  const fill = cli("mapping","status",fillId);
  expect(fill.added).toBe(6);
  expect(fill.state).toBe("budget_exhausted");
  await page.reload();
  await expect(page.locator(".fill-event").first()).toContainText("预算耗尽");
  await expect(page.locator(".map-grid td button")).toHaveCount(64);
  if(process.env.QUANTLAB_SCREENSHOTS)
    await page.screenshot({path:join(process.env.QUANTLAB_SCREENSHOTS,"fills.png")});
  await page.locator(".map-grid td button").first().click();
  await expect(page.locator(".fill-layout table:not(.map-grid) tbody tr")).toHaveCount(1);
  await expect(page.locator(".map-grid td button[aria-pressed=true]")).toHaveCount(1);
  await button("续跑设置").click();
  await label("累计新增上限").fill("16");
  await button("确认续跑").click();
  await expect(button("确认续跑")).toHaveCount(0);
  await page.context().setOffline(true);
  await expect(page.locator(".fill-layout [role=alert]").first()).toBeVisible();
  await delay(2500);
  await page.context().setOffline(false);
  await expect(page.locator(".fill-layout .map-metrics")).toContainText("100.00%",{timeout:30000});
  await expect(page.locator(".fill-event").first()).toContainText("覆盖完成");
  expect(cli("mapping","status",fillId).added).toBe(16);
  const ids=await page.locator(".fill-event").evaluateAll(nodes=>nodes.map(n=>n.dataset.seq));
  expect(new Set(ids).size).toBe(ids.length);
  await expect(page.locator(".fill-event .added")).toHaveCount(16);
  await expect(page.locator(".fill-layout [role=alert]")).toHaveCount(0);
  await page.evaluate(()=>scrollTo(0,0));
  await page.setViewportSize({width:390,height:844});
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  if(process.env.QUANTLAB_SCREENSHOTS)
    await page.screenshot({path:join(process.env.QUANTLAB_SCREENSHOTS,"fills-mobile.png")});
  await button("复制范围并预览").click();
  await expect(label("配置来源")).toHaveValue("plan", { timeout: 20000 });
  await expect(page.locator(".scope-result .map-metrics")).toContainText("100.00%",{timeout:20000});
  await expect(button("设置补全任务")).toBeDisabled({timeout:20000});
  await button("映射库").click();
  await expect(page.locator(".map-grid tbody button").first()).toBeVisible();
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  expect((await report("live-check")).completed).toBe(48);
  await page.setViewportSize({width:1440,height:940})
  await page.goto(url + "/#home");
  await button("单组回测").click()
  await label("策略").selectOption("0")
  await label("交易对").selectOption("demo")
  await label("杠杆倍数").fill("1")
  await label("K 线周期").selectOption("1m")
  await label("快线").fill("26")
  await expect(page.locator(".quick-form [role=alert]")).toContainText("快线须小于慢线")
  await label("快线").fill("12")
  const runQuick=async(name)=>{
    const response=page.waitForResponse(res=>res.url()===url+"/api/research/searches"&&res.request().method()==="POST")
    await button(name).click()
    const result=await response
    expect(result.status()).toBe(202)
    const {config}=await result.json()
    await expect(page.locator(".quick-output .outcome")).toBeVisible({timeout:45000})
    await expect(page.locator(".quick-recent button[aria-pressed=true]")).toHaveAttribute("title",config.study_id)
    const data=await report(config.study_id)
    expect(data.plan.method).toBe(config.method)
    expect(data.completed).toBe(config.budget)
    const best=data.ranking[0]
    const pnl=best.folds[0].validation.net_pnl.toLocaleString("en-US",{minimumFractionDigits:2,maximumFractionDigits:2})
    await expect(page.locator(".quick-output dd").first()).toHaveText(pnl)
    const ranked=cli("search","rank","--study",config.study_id)
    expect(ranked.ranking[0].trial_id).toBe(best.trial_id)
    return data
  }
  const fixed=await runQuick("开始回测")
  expect(fixed.unique).toBe(1)
  expect(fixed.ranking[0].params).toEqual({fast:12,slow:26,signal:9})
  if(process.env.QUANTLAB_SCREENSHOTS)await page.screenshot({path:join(process.env.QUANTLAB_SCREENSHOTS,"p8f01-single.png")})
  await button("机器学习调参").click()
  await label("搜索方式").selectOption("tpe")
  await label("尝试组数").fill("5")
  await expect(page.locator(".quick-form .warning")).toContainText("仅采样")
  await label("尝试组数").fill("8")
  const tuned=await runQuick("开始调参")
  expect(tuned.plan.method).toBe("tpe")
  expect(tuned.unique).toBe(24)
  await page.locator(".quick-table tbody tr").nth(1).click()
  await expect(page.locator(".quick-output dd").first()).toHaveText(tuned.ranking[1].folds[0].validation.net_pnl.toLocaleString("en-US",{minimumFractionDigits:2,maximumFractionDigits:2}))
  await expect(page.locator(".quick-output .outcome")).toHaveCount(1)
  await expect(page.locator(".quick-output [data-trial]")).toHaveAttribute("data-trial",tuned.ranking[1].trial_id)
  await expect(page.getByRole("img",{name:"净权益"})).toBeVisible({timeout:20000})
  await expect(page.getByRole("img",{name:"参数迭代"})).toBeVisible()
  await page.locator(".quick-table tbody tr").first().click()
  if(process.env.QUANTLAB_SCREENSHOTS)await page.screenshot({path:join(process.env.QUANTLAB_SCREENSHOTS,"p8f01-tune.png")})
  await page.setViewportSize({width:390,height:844})
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
  if(process.env.QUANTLAB_SCREENSHOTS)await page.screenshot({path:join(process.env.QUANTLAB_SCREENSHOTS,"p8f01-mobile.png")})
  await page.setViewportSize({width:1440,height:940})
  await expect(button("保存整项研究报告")).toBeVisible()
  await page.locator(".quick-table tbody tr").nth(2).click()
  await button("保存当前候选报告").click()
  const quickFrame=page.frameLocator('iframe[title="报告内容"]')
  await expect(quickFrame.getByText("净盈亏 USDT")).toBeVisible()
  await expect(quickFrame.getByText("验证段排名")).toBeVisible()
  await expect(quickFrame.getByText("所选候选 · " + tuned.ranking[2].trial_id)).toBeVisible()
  await expect(quickFrame.getByText("不能确认独立性", {exact:false})).toBeVisible()
  if(process.env.QUANTLAB_SCREENSHOTS)await page.screenshot({path:join(process.env.QUANTLAB_SCREENSHOTS,"p8f01-report.png")})
  expect(failures).toEqual([]);
  console.log("Research smoke passed, CLI and Web rankings match.");
} catch (e) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1600));
  throw e;
} finally {
  if (live && live.exitCode === null) live.kill();
  await browser?.close();
  if (server && server.exitCode === null) {
    server.kill();
    await Promise.race([once(server, "exit"), delay(5000, undefined, { ref: false })]);
  }
  rmSync(tmp, { recursive: true, force: true });
}
