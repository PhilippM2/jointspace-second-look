// Open one page of the website headless and print what a person sees: JSON {text, buttons}.
// usage: node web/scripts/page_text.mjs <url> [wait_ms]
import { chromium } from "playwright-core";
import { existsSync } from "node:fs";
const exe = ["/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"].find(existsSync);
const browser = await chromium.launch({ executablePath: exe, headless: true, args: ["--no-sandbox"] });
const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
await page.goto(process.argv[2], { waitUntil: "domcontentloaded" });
await page.waitForTimeout(Number(process.argv[3] || 2500));
const out = await page.evaluate(() => ({
  text: document.body.innerText,
  buttons: [...document.querySelectorAll("button")].map((b) => ({ text: b.innerText.trim(), disabled: b.disabled })),
}));
console.log(JSON.stringify(out));
await browser.close();
