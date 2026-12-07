// Headless Chrome QA over the DevTools protocol (no dependencies; Node >= 22 global WebSocket).
// usage: node cdp.mjs <url> <outdir> [width] [height] [scheme] [script.js]
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync, readFileSync, rmSync } from "node:fs";
import { join } from "node:path";

const [url, outdir, width = "1440", height = "1000", scheme = "light", scriptPath] = process.argv.slice(2);
mkdirSync(outdir, { recursive: true });
const profile = join(outdir, "profile");
rmSync(profile, { recursive: true, force: true });
const port = 9300 + Math.floor(Math.random() * 500);
const chrome = spawn("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", [
  "--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, `--window-size=${width},${height}`,
  "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--hide-scrollbars", "--no-first-run", "--no-default-browser-check",
  "about:blank",
], { stdio: "ignore" });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let targets = null;
for (let i = 0; i < 60 && !targets; i++) {
  try { targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json(); } catch { await sleep(250); }
}
const page = targets.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let id = 0;
const pending = new Map();
const logs = [];
ws.addEventListener("message", (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); return; }
  if (msg.method === "Runtime.consoleAPICalled") logs.push({ type: msg.params.type, text: msg.params.args.map((a) => a.value ?? a.description ?? "").join(" ") });
  if (msg.method === "Runtime.exceptionThrown") logs.push({ type: "exception", text: msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text });
  if (msg.method === "Log.entryAdded") logs.push({ type: `log-${msg.params.entry.level}`, text: `${msg.params.entry.text} ${msg.params.entry.url || ""}` });
});
const send = (method, params = {}) => new Promise((resolve) => { const i = ++id; pending.set(i, resolve); ws.send(JSON.stringify({ id: i, method, params })); });
const evaluate = async (expr) => {
  const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.result?.exceptionDetails) return { error: r.result.exceptionDetails.exception?.description || r.result.exceptionDetails.text };
  return r.result?.result?.value;
};
const shot = async (name, clip) => {
  const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: !!clip, ...(clip ? { clip: { ...clip, scale: 1 } } : {}) });
  writeFileSync(join(outdir, `${name}.png`), Buffer.from(r.result.data, "base64"));
};

await send("Runtime.enable");
await send("Log.enable");
await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: +width, height: +height, deviceScaleFactor: 1, mobile: +width < 600 });
await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: scheme }] });
await send("Page.navigate", { url });
await sleep(9000);
const ctx = { evaluate, shot, sleep, send, logs, outdir };
if (scriptPath) {
  const fn = (await import(scriptPath)).default;
  await fn(ctx);
} else {
  await shot("viewport");
}
writeFileSync(join(outdir, "console.json"), JSON.stringify(logs, null, 1));
console.log(JSON.stringify(logs.filter((l) => /error|exception|warn/i.test(l.type)).slice(0, 40), null, 1));
ws.close();
chrome.kill("SIGKILL");
process.exit(0);
