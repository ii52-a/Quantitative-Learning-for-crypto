import assert from "node:assert/strict";
import { chromium } from "@playwright/test";

const browser = await chromium.launch({
  executablePath: "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  headless: true,
  args: ["--no-proxy-server"],
});
try {
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  let attempts = 0;
  await page.route("**/api/meta", async (route) => {
    attempts += 1;
    if (attempts <= 2) await route.abort("connectionrefused");
    else await route.continue();
  });
  await page.goto("http://127.0.0.1:8765", { waitUntil: "domcontentloaded" });
  await page.locator(".boot").waitFor();
  await page.evaluate(() => { window.connectionCheckMarker = "same-page"; });
  await page.locator(".app nav").first().waitFor({ timeout: 15000 });
  assert(attempts >= 3);
  assert.equal(await page.evaluate(() => window.connectionCheckMarker), "same-page");
  const health = await page.request.get("http://127.0.0.1:8765/api/health");
  assert.equal(health.status(), 200);
  assert.deepEqual(errors, []);
  console.log("PASS: automatic connection recovery after two failed metadata requests; no page reload.");
} finally {
  await browser.close();
}
