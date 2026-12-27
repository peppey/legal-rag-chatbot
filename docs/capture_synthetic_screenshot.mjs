import { spawn } from "node:child_process";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const frontend = resolve(root, "frontend");
const url = "http://127.0.0.1:5174/offline-screenshot.html";
const screenshot = fileURLToPath(
  new URL("./assets/synthetic-offline-demo.png", import.meta.url)
);
const profile = mkdtempSync(resolve(tmpdir(), "legal-rag-screenshot-"));
const server = spawn(
  process.execPath,
  [
    resolve(frontend, "node_modules/vite/bin/vite.js"),
    "--config",
    "vite.screenshot.config.ts",
    "--host",
    "127.0.0.1",
    "--port",
    "5174",
    "--strictPort"
  ],
  { cwd: frontend, stdio: "inherit" }
);
let browser;
let socket;
let nextId = 0;
const pending = new Map();
let blockedRequests = 0;

function send(method, params = {}) {
  const id = ++nextId;
  socket.send(JSON.stringify({ id, method, params }));
  return new Promise((resolvePromise, reject) => {
    pending.set(id, { method, resolve: resolvePromise, reject });
  });
}

function waitForSocket(webSocket) {
  return new Promise((resolvePromise, reject) => {
    webSocket.onopen = resolvePromise;
    webSocket.onerror = reject;
    webSocket.onmessage = async (event) => {
      const text =
        typeof event.data === "string" ? event.data : await event.data.text();
      const message = JSON.parse(text);
      if (message.id) {
        const request = pending.get(message.id);
        if (!request) return;
        pending.delete(message.id);
        if (message.error) {
          request.reject(new Error(`${request.method}: ${message.error.message}`));
        }
        else request.resolve(message.result);
      } else if (message.method === "Fetch.requestPaused") {
        await handleRequest(message.params);
      } else if (message.method === "Runtime.exceptionThrown") {
        console.error(
          "Browser exception:",
          message.params.exceptionDetails.text
        );
      } else if (message.method === "Runtime.consoleAPICalled") {
        console.error(
          "Browser console:",
          message.params.args.map((arg) => arg.value ?? arg.description).join(" ")
        );
      }
    };
  });
}

async function handleRequest({ requestId, request }) {
  if (request.url.startsWith("http://127.0.0.1:5174/")) {
    await send("Fetch.continueRequest", { requestId });
    return;
  }

  blockedRequests += 1;
  await send("Fetch.failRequest", {
    requestId,
    errorReason: "BlockedByClient"
  });
}

async function evaluate(expression) {
  const result = await send("Runtime.evaluate", {
    expression,
    awaitPromise: true,
    returnByValue: true
  });
  if (result.exceptionDetails) {
    throw new Error(result.exceptionDetails.text);
  }
  return result.result.value;
}

async function waitUntil(expression, description) {
  const deadline = Date.now() + 20_000;
  while (Date.now() < deadline) {
    if (await evaluate(expression)) return;
    await new Promise((resolvePromise) => setTimeout(resolvePromise, 250));
  }
  const state = await evaluate(
    "JSON.stringify({ url: location.href, title: document.title, body: document.body.innerText.slice(0, 500) })"
  );
  throw new Error(`Timed out waiting for ${description}: ${state}`);
}

async function stopProcess(child) {
  if (!child || child.exitCode !== null) return;
  const exited = new Promise((resolvePromise) => {
    child.once("exit", resolvePromise);
  });
  child.kill("SIGTERM");
  await Promise.race([
    exited,
    new Promise((resolvePromise) => setTimeout(resolvePromise, 3_000))
  ]);
}

async function main() {
  const deadline = Date.now() + 30_000;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(url);
      if (response.ok) break;
    } catch {}
    if (server.exitCode !== null) throw new Error("Vite failed to start");
    await new Promise((resolvePromise) => setTimeout(resolvePromise, 250));
  }

  browser = spawn(
    process.env.CHROMIUM_PATH || "chromium",
    [
      "--headless=new",
      "--no-sandbox",
      "--disable-gpu",
      "--disable-dev-shm-usage",
      "--disable-background-networking",
      "--disable-sync",
      "--no-first-run",
      "--no-default-browser-check",
      "--remote-debugging-port=0",
      `--user-data-dir=${profile}`,
      "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1",
      "about:blank"
    ],
    { stdio: "ignore" }
  );

  const portFile = resolve(profile, "DevToolsActivePort");
  const debugDeadline = Date.now() + 20_000;
  while (!existsSync(portFile) && Date.now() < debugDeadline) {
    await new Promise((resolvePromise) => setTimeout(resolvePromise, 100));
  }
  if (!existsSync(portFile)) throw new Error("Chromium did not start");

  const port = readFileSync(portFile, "utf8").split("\n")[0];
  const targetResponse = await fetch(
    `http://127.0.0.1:${port}/json/new?about:blank`,
    { method: "PUT" }
  );
  const target = await targetResponse.json();
  socket = new WebSocket(target.webSocketDebuggerUrl);
  await waitForSocket(socket);
  await send("Page.enable");
  await send("Runtime.enable");
  await send("Fetch.enable", {
    patterns: [{ urlPattern: "http://*/*" }, { urlPattern: "https://*/*" }]
  });
  await send("Emulation.setDeviceMetricsOverride", {
    width: 1600,
    height: 1000,
    deviceScaleFactor: 1,
    mobile: false
  });
  await send("Page.navigate", { url });
  await waitUntil(
    "Boolean(document.querySelector('input[type=file]'))",
    "the React interface"
  );

  await evaluate(`(() => {
    const file = new File(
      ["Synthetic screenshot fixture only."],
      "Juniper Harbor — Sample Delivery Schedule.txt",
      { type: "text/plain" }
    );
    const transfer = new DataTransfer();
    transfer.items.add(file);
    const input = document.querySelector('input[type=file]');
    input.files = transfer.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  })()`);
  await waitUntil(
    "document.body.innerText.includes('Juniper Harbor — Sample Delivery Schedule.txt')",
    "the synthetic document"
  );
  await evaluate(
    "document.querySelector('textarea').focus()"
  );
  await send("Input.insertText", {
    text: "When does the sample delivery window begin?"
  });
  await send("Input.dispatchKeyEvent", {
    type: "keyDown",
    key: "Enter",
    code: "Enter",
    windowsVirtualKeyCode: 13
  });
  await send("Input.dispatchKeyEvent", {
    type: "keyUp",
    key: "Enter",
    code: "Enter",
    windowsVirtualKeyCode: 13
  });
  await waitUntil(
    "document.body.innerText.includes('The synthetic schedule sets the delivery window') && Boolean(document.querySelector('.source-card'))",
    "the mocked answer and citation"
  );

  const result = await send("Page.captureScreenshot", {
    format: "png",
    fromSurface: true,
    captureBeyondViewport: false
  });
  mkdirSync(dirname(screenshot), { recursive: true });
  writeFileSync(screenshot, Buffer.from(result.data, "base64"));
  console.log(`Saved synthetic offline UI screenshot: ${screenshot}`);
  console.log(`Blocked ${blockedRequests} external browser request(s).`);
}

try {
  await main();
} finally {
  socket?.close();
  await Promise.all([stopProcess(browser), stopProcess(server)]);
  rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
}
