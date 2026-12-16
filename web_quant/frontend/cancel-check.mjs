import { chromium } from "@playwright/test";
import fs from "node:fs";

const browser = await chromium.launch({
  executablePath: "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  headless: true,
  args: ["--no-proxy-server"],
});
const page = await browser.newPage({ viewport: { width: 1512, height: 982 } });
page.setDefaultTimeout(15000);
const errors = [];
page.on("pageerror", (error) => errors.push(error.message));
try {
  await page.goto("http://127.0.0.1:8765", { waitUntil: "networkidle" });
  await page.getByLabel("交易策略", { exact: true }).selectOption("MACDStrategy");
  await page.getByLabel("K线数量", { exact: true }).fill("50000");
  const responsePromise = page.waitForResponse(
    (response) => response.url().endsWith("/api/jobs") && response.request().method() === "POST",
  );
  await page.getByRole("button", { name: "开始回测", exact: true }).click();
  const job = await (await responsePromise).json();
  await page.waitForFunction(async (identifier) => {
    const state = await (await fetch("/api/jobs/" + identifier)).json();
    if (["failed", "interrupted", "completed"].includes(state.status)) {
      throw new Error("Task ended before cancellation: " + state.message);
    }
    return state.progress?.phase === "backtest" && state.progress.current > 0;
  }, job.id, { timeout: 45000, polling: 250 });
  const started = Date.now();
  await page.getByRole("button", { name: "取消任务", exact: true }).click();
  await page.locator(".badge.cancelled").first().waitFor({ timeout: 10000 });
  const final = await (await page.request.get("http://127.0.0.1:8765/api/jobs/" + job.id)).json();
  if (final.status !== "cancelled") throw new Error(JSON.stringify(final));
  fs.mkdirSync("../runtime/qa", { recursive: true });
  await page.screenshot({ path: "../runtime/qa/cancellation-fixed.png", fullPage: true });
  if (errors.length) throw new Error(errors.join("\n"));
  console.log(JSON.stringify({
    browser: "PASS", job: job.id, status: final.status,
    cancel_ms: Date.now() - started, forced: final.forced_termination || false,
  }));
} finally {
  await browser.close();
}
