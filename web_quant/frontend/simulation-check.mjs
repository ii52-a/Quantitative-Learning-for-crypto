// Run after npm ci and npm run build. Uses a private workspace and loopback server.
import { chromium, expect } from "@playwright/test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { resolve, join } from "node:path";
import { fileURLToPath } from "node:url";
import { spawn, execFileSync } from "node:child_process";
import { createServer } from "node:net";
import { once } from "node:events";
import { setTimeout as delay } from "node:timers/promises";

const cwd = fileURLToPath(new URL("../../", import.meta.url));
const tmp = mkdtempSync(join(tmpdir(), "quant-p7-"));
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
let server, browser, page;
try {
  cli("data", "sample");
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

  page.setDefaultTimeout(8000);
  await page.goto(url + "/#simulation");
  await page.getByText("历史资金费与合约精度").click();
  await label("按合约步长撮合").check();
  await label("最小开仓金额 USDT").fill("0");
  await button("创建模拟会话").click();
  await button("买入").click();
  await label("数量（基础币）").fill("0.01");
  await label("逐仓杠杆").fill("3");
  await label("决策依据").fill("检查下一开盘的模拟成交");
  await label("风险判断").fill("小额仓位，核对账户");
  await button("提交并推进").click();
  await expect(page.locator(".sim-receipt")).toContainText("建仓");
  await expect(page.locator(".sim-turn")).toHaveCount(2);
  const id = cli("records", "list", "--scope", "simulation").items[0].id;
  expect(cli("simulation", "inspect", id).qty).toBe(0.01);
  await button("暂停").click();
  await button("恢复").click();
  await button("交给 Agent").click();
  await expect(button("手动接管")).toBeVisible();
  await button("手动接管").click();
  await expect(button("提交并推进")).toBeVisible();
  await page.reload();
  await expect(page.locator(".sim-turn")).toHaveCount(6);
  await page.locator(".sim-turn").last().click();
  await expect(button("提交并推进")).toHaveCount(0);
  await button("返回当前轮").click();
  await label("操作").selectOption("reverse");
  await label("平仓后反向开仓数量").fill("0.02");
  await label("决策依据").fill("反手开空并核对两笔成交");
  await label("风险判断").fill("核对剩余保证金");
  await button("提交并推进").click();
  await expect(page.locator(".sim-turn")).toHaveCount(7);
  expect(cli("simulation", "inspect", id).qty).toBe(-0.02);
  await button("校验回放").click();
  await expect(page.getByText(/账本校验一致/)).toBeVisible();
  await button("经验审计").click();
  await expect(page.getByText(/回放一致 · 可用经验/)).toBeVisible();
  expect(cli("simulation", "audit", id).blockers).toContain("synthetic");
  await page.mouse.move(0, 0);
  if (process.env.QUANTLAB_SCREENSHOTS)
    await page.screenshot({
      path: join(process.env.QUANTLAB_SCREENSHOTS, "simulation.png"),
      fullPage: true,
    });
  for (const width of [820, 390]) {
    await page.setViewportSize({ width, height: 844 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
  }
  if (process.env.QUANTLAB_SCREENSHOTS)
    await page.screenshot({
      path: join(process.env.QUANTLAB_SCREENSHOTS, "simulation-mobile.png"),
      fullPage: true,
    });
  await button("历史会话").click();
  await expect(label("记录类型")).toHaveValue("simulation");
  await button("查看").click();
  page.once("dialog", (dialog) => dialog.accept());
  await button("结束模拟").click();
  await expect(page.locator(".sim-summary h2")).toContainText("已取消");
  await button("归档报告").click();
  await expect(page.locator(".record-report")).toHaveCount(1);
  expect(cli("simulation", "replay", id).matched).toBe(true);
  expect(failures).toEqual([]);
  console.log("Simulation smoke passed.");
} catch (e) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1600));
  throw e;
} finally {
  await browser?.close();
  if (server && server.exitCode === null) {
    server.kill();
    await Promise.race([once(server, "exit"), delay(5000, undefined, { ref: false })]);
  }
  rmSync(tmp, { recursive: true, force: true });
}
