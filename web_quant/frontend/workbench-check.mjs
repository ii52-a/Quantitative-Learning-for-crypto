// Run after npm ci and npm run build. Uses a private workspace and loopback server.
import { chromium, expect } from "@playwright/test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { resolve, join } from "node:path";
import { fileURLToPath } from "node:url";
import { spawn } from "node:child_process";
import { createServer } from "node:net";
import { once } from "node:events";
import { setTimeout as delay } from "node:timers/promises";

const cwd = fileURLToPath(new URL("../../", import.meta.url));
const tmp = mkdtempSync(join(tmpdir(), "quant-workbench-"));
const env = {
  ...process.env,
  QUANTLAB_WORKSPACE: join(tmp, "workspace"),
  QUANTLAB_WEB_RUNTIME: join(tmp, "runtime"),
  QUANTLAB_AUDIT_DIR: join(tmp, "audit"),
};
const python =
  process.env.QUANTLAB_PYTHON ||
  resolve(
    cwd,
    ".venv",
    process.platform === "win32" ? "Scripts/python.exe" : "bin/python",
  );
const socket = createServer().listen(0, "127.0.0.1");
await once(socket, "listening");
const port = socket.address().port;
await new Promise((done) => socket.close(done));
const url = "http://127.0.0.1:" + port;
let server, browser, page;
try {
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
  browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
  });
  page = await browser.newPage({ viewport: { width: 1440, height: 980 } });
  const failures = [];
  page.on("pageerror", (e) => {
    console.error(e);
    failures.push(e.message);
  });
  const button = (name) => page.getByRole("button", { name, exact: true });
  const label = (name) => page.getByLabel(name, { exact: true });
  page.setDefaultTimeout(9000);
  await page.goto(url);
  await page.setViewportSize({width:1280,height:720});
  await expect(button("创建示例并开始回测")).toBeInViewport();
  if (process.env.CHECK_AGENT) {
    const agent = spawn(python, ["-c", `
import time
from quantlab.data.preview import create_preview
from quantlab.application.plans import generate
from quantlab.application.search import run
from quantlab.infrastructure.settings import workspace
root=workspace()
create_preview(root)
plan=generate("agent-f07","web-demo",None,"1m",[],["ema"],range(6,12),"grid",24,42)
run(root,plan,actor="agent",on_result=lambda row: time.sleep(0.35))
`],{cwd,env,stdio:["ignore","ignore","inherit"]});
    const finished=once(agent,"exit");
    try {
      const monitor=page.locator(".agent-monitor");
      await expect(monitor).toContainText("运行中",{timeout:60000});
      await monitor.click();
      await expect(page.locator(".run-title")).toContainText("agent-f07");
      await expect(page.locator(".run-event.checkpoint").first()).toBeVisible({timeout:60000});
      await button("参数散点").click();
      await expect(page.locator(".run-plot circle").first()).toBeVisible();
      if(process.env.QUANTLAB_SCREENSHOTS) {
        await expect(page.locator(".run-plot circle").nth(10)).toBeVisible({timeout:60000});
        await page.setViewportSize({width:1500,height:900});
        await page.screenshot({path:join(process.env.QUANTLAB_SCREENSHOTS,"f07-agent.png")});
      }
      expect((await finished)[0]).toBe(0);
      expect(failures).toEqual([]);
      console.log("Agent visualization passed.");
    } finally {
      if(agent.exitCode===null) agent.kill();
    }
  } else if (process.env.CHECK_FIRST_RUN) {
    await expect(page.locator(".qt-metrics strong")).toHaveCount(6);
    await expect(button("导出报告")).toBeDisabled();
    await expect(button("取消")).toBeDisabled();
    if(process.env.QUANTLAB_SCREENSHOTS) {
      await page.evaluate(() => document.fonts.ready);
      await page.screenshot({path:join(process.env.QUANTLAB_SCREENSHOTS,"f07-home.png")});
    }
    await button("Agent 可视化").click();
    await expect(label("全部执行者")).toHaveValue("agent");
    await page.goto(url+"/#home");
    const equity = page.getByRole("img",{name:"净权益"});
    await button("创建示例并开始回测").click();
    await expect(equity).toBeVisible({timeout:90000});
    await expect(page.locator(".qt-metrics strong").first()).toContainText("%");
    if(process.env.QUANTLAB_SCREENSHOTS) await page.screenshot({path:join(process.env.QUANTLAB_SCREENSHOTS,"f07-report.png")});
    const exported = page.waitForEvent("download",{timeout:30000});
    await button("导出报告").click();
    expect((await exported).suggestedFilename()).toMatch(/html$/);
    await button("交易记录").click();
    await expect(page.getByText(/当前页成交/)).toBeVisible({timeout:30000});
    await button("日志").click();
    await expect(page.locator(".qt-log")).toContainText("已评估");
    await button("回测报告").click();
    await label("快线").fill("11");
    const trial = await page.locator(".desk-analysis[data-trial]").getAttribute("data-trial");
    await button("开始回测").click();
    await expect(page.locator(".desk-analysis[data-trial]")).toHaveAttribute("data-trial",new RegExp("^(?!"+trial+"$).+"),{timeout:90000});
    await button("机器学习调参").click();
    await expect(label("快线")).toHaveValue("11");
    await label("策略").selectOption({label:"MACD + RSI 趋势确认"});
    await label("优化止损").check();
    await label("止损最小").fill("1");
    await label("止损最大").fill("5");
    await label("优化止盈").check();
    await label("止盈最小").fill("1");
    await label("止盈最大").fill("5");
    await label("尝试组数").fill("2");
    await expect(page.locator(".desk-estimate")).toContainText("363096 组有效");
    await button("开始调参").click();
    await expect(page.locator(".result-caption")).toContainText("已算 2 组",{timeout:90000});
    expect(failures).toEqual([]);
    await button("回填并复算").click();
    await expect(page.locator(".candidate-review")).toContainText("复算一致",{timeout:60000});
    await expect(label("回填快线")).not.toHaveValue("");
    await label("回填止损").fill("1.25");
    await button("按原行情和费用另跑单组").click();
    await expect(page.locator(".quick-output h2")).toHaveText("回测结果",{timeout:60000});
    await expect(page.locator(".quick-output")).toContainText("1.25");
    expect(failures).toEqual([]);
    console.log("First run, joint search and refill passed.");
  } else {
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(button("创建示例并开始回测")).toBeEnabled();
  await page.getByText("自选日期与时区").click();
  await label("学习起日").fill("2025-01-10");
  await label("学习止日（含）").fill("2025-01-19");
  await label("学习时区").selectOption("480");
  await button("创建示例并开始回测").click();
  await expect(page.getByRole("img", { name: "净权益" })).toBeVisible({
    timeout: 60000,
  });
  await expect(page.locator(".quick-form")).toContainText("学习 960 根");
  await expect(page.locator(".quick-form")).toContainText("2025-01-09 16:00");
  await button("返回修改参数 ↑").click();
  await button("机器学习调参").click();
  await label("信号线输入方式").selectOption("fixed");
  await label("快线").fill("9,12,12,25");
  await label("慢线").fill("20,26");
  await label("止损输入方式").selectOption("range");
  await label("止损最小").fill("0.5");
  await label("止损最大").fill("1");
  await label("止损步长").fill("0.5");
  await label("尝试组数").fill("3");
  await expect(page.locator(".auto-choice")).toContainText("随机");
  await label("搜索方式").selectOption("anneal");
  await label("评分标准").selectOption("return_pct");
  await expect(page.locator(".desk-estimate")).toContainText(
    "10 组有效 · 重复 4 组",
  );
  await expect(page.locator(".desk-estimate")).toContainText("剔除 2 组");
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await button("开始调参").click();
  await expect(page.getByRole("img", { name: "参数迭代" })).toBeVisible({
    timeout: 60000,
  });
  await expect(page.getByRole("img", { name: "净权益" })).toBeVisible({
    timeout: 60000,
  });
  await expect(page.locator(".quick-table tbody tr")).toHaveCount(3);
  await expect(page.locator(".quick-output")).toContainText("接受概率");
  await page.getByText("用其他标准重排 · 不重新回测").click();
  await label("重排标准").selectOption("sharpe");
  await button("比较前十名").click();
  await expect(page.locator(".score-details").last()).toContainText(
    "样本标准差",
  );
  await page.locator(".quick-table tbody tr").nth(1).click();
  await expect(page.locator(".quick-output .outcome")).toHaveCount(1);
  await label("曲线样本").selectOption("train");
  await expect(page.locator(".desk-analysis[data-trial]").first()).toContainText("672 根", {
    timeout: 30000,
  });
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  if (process.env.QUANTLAB_SCREENSHOTS)
    await page.screenshot({
      path: join(process.env.QUANTLAB_SCREENSHOTS, "p91-mobile.png"),
      fullPage: true,
    });
  await page.setViewportSize({ width: 1440, height: 980 });
  if (process.env.QUANTLAB_SCREENSHOTS)
    await page.screenshot({
      path: join(process.env.QUANTLAB_SCREENSHOTS, "p91-desktop.png"),
      fullPage: true,
    });
  await label("评分标准").selectOption("custom");
  await label("最大回撤 %权重").fill("-2");
  await page.getByText(/收益与风险限制/).click();
  await label("净收益率 %下限").fill("9999");
  await expect(page.locator(".quick-form")).toContainText("2 × 最大回撤");
  await button("开始调参").click();
  await expect(page.locator(".near-results")).toContainText("无合格组合", {
    timeout: 30000,
  });
  await expect(page.locator(".near-results")).toContainText("9999");
  await expect(page.locator(".quick-table")).toHaveCount(0);
  await expect(page.locator(".near-results button")).toHaveCount(3);
  await page.locator(".near-results button").nth(2).click();
  await button("保存策略").click();
  await label("策略名称").fill("第三组 · 风控");
  await button("确认保存").click();
  await expect(page.locator(".saved-detail")).toContainText("第三组 · 风控");
  const fresh = await browser.newPage({
    viewport: { width: 390, height: 844 },
  });
  await fresh.goto(url + "/#saved");
  await expect(fresh.locator(".saved-list button").first()).toContainText(
    "第三组 · 风控",
  );
  await fresh.locator(".saved-list button").first().click();
  await expect(fresh.locator(".saved-detail")).toContainText("未测试");
  expect(
    await fresh.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await fresh.close();
  await page.reload();
  await page.locator(".saved-list button").first().click();
  await button("强制复算").click();
  await expect(page.locator(".saved-detail")).toContainText("复算一致", {
    timeout: 30000,
  });
  await page.getByText("继续调参", { exact: true }).click();
  await label("解锁止损").check();
  await label("微调止损最小").fill("1");
  await label("微调止损最大").fill("5");
  await label("微调止损步长").fill("0.2");
  await button("预览微调").click();
  await expect(button("开始微调 · 21 组")).toBeVisible();
  await button("开始微调 · 21 组").click();
  await expect(page.locator(".quick-output")).toContainText("已算 21 组", {
    timeout: 90000,
  });
  await button("保存策略").click();
  await label("策略名称").fill("止损微调");
  await button("确认保存").click();
  await expect(page.locator(".saved-detail")).toContainText("止损微调 · v2");
  await expect(page.locator(".saved-detail")).toContainText("父版本");
  await button("导出版本报告").click();
  await expect(
    page.frameLocator("iframe").getByText("策略版本 2"),
  ).toBeVisible();
  expect(failures).toEqual([]);
  console.log("Workbench smoke passed.");
  }
} catch (e) {
  if (page)
    console.error((await page.locator("body").innerText()).slice(-1600));
  throw e;
} finally {
  await browser?.close();
  if (server && server.exitCode === null) {
    server.kill();
    await Promise.race([
      once(server, "exit"),
      delay(5000, undefined, { ref: false }),
    ]);
  }
  rmSync(tmp, { recursive: true, force: true });
}
