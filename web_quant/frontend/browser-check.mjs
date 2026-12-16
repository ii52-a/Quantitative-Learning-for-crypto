import { chromium } from "@playwright/test";
import fs from "node:fs";

const browser = await chromium.launch({
  executablePath:
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  headless: true,
  args: ["--no-proxy-server"],
});
const page = await browser.newPage({ viewport: { width: 1512, height: 982 } });
const errors = [];
page.on("pageerror", (error) => errors.push(error.message));
await page.goto("http://127.0.0.1:8765", { waitUntil: "networkidle" });
await page.getByRole("heading", { name: "策略回测", exact: true }).waitFor();
await page.getByLabel("交易策略", { exact: true }).selectOption("MACDStrategy");
await page.getByLabel("K线数量", { exact: true }).fill("1000");
await page.getByRole("button", { name: "开始回测", exact: true }).click();
await page.locator(".badge.completed").waitFor({ timeout: 45000 });
await page.getByRole("button", { name: "保存参数", exact: true }).waitFor();
await page.waitForFunction(
  () => !document.querySelector(".result-actions button")?.disabled,
);
fs.mkdirSync("../runtime/qa", { recursive: true });
await page.screenshot({
  path: "../runtime/qa/backtest-desktop.png",
  fullPage: true,
});
for (const name of ["完成交易", "绩效报告", "过程日志", "权益曲线"]) {
  await page.getByRole("button", { name, exact: true }).click();
}
for (const name of [
  "参数探索",
  "独立测试",
  "加载参数",
  "交易运行",
  "资产曲线",
  "任务记录",
  "审核日志",
  "版本记录",
]) {
  await page.locator("nav").getByRole("button", { name, exact: true }).click();
  await page.getByRole("heading", { name, exact: true, level: 1 }).waitFor();
  await page.waitForTimeout(150);
}
await page
  .locator("nav")
  .getByRole("button", { name: "加载参数", exact: true })
  .click();
await page
  .getByText("optimization_20261112_215432", { exact: true })
  .first()
  .waitFor();
await page.screenshot({
  path: "../runtime/qa/parameters-desktop.png",
  fullPage: true,
});
await page.setViewportSize({ width: 390, height: 844 });
await page
  .locator("nav")
  .getByRole("button", { name: "策略回测", exact: true })
  .click();
await page.screenshot({
  path: "../runtime/qa/backtest-mobile.png",
  fullPage: true,
});
await browser.close();
if (errors.length) throw new Error(errors.join("\n"));
console.log(
  "Browser navigation, real backtest, results and responsive layout passed.",
);
