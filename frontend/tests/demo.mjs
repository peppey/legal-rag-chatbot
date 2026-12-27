import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const frontend = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const origin = "http://127.0.0.1:5175";
const profile = mkdtempSync(resolve(tmpdir(), "legal-rag-demo-test-"));
const server = spawn("npm", ["run", "demo"], {
  cwd: frontend,
  detached: process.platform !== "win32",
  stdio: ["ignore", "pipe", "inherit"]
});
let serverReady = false;
let serverOutput = "";
server.stdout.on("data", (chunk) => {
  process.stdout.write(chunk);
  serverOutput += chunk.toString().replace(/\x1b\[[0-9;]*m/g, "");
  if (serverOutput.includes("http://127.0.0.1:5175/")) serverReady = true;
});
let browser;
let socket;
let nextId = 0;
const pending = new Map();
const forbidden = [];
const exceptions = [];

function send(method, params = {}) {
  const id = ++nextId;
  socket.send(JSON.stringify({ id, method, params }));
  return new Promise((resolvePromise, reject) => {
    pending.set(id, { resolve: resolvePromise, reject });
  });
}

async function evaluate(expression) {
  const result = await send("Runtime.evaluate", {
    expression, awaitPromise: true, returnByValue: true
  });
  if (result.exceptionDetails) throw new Error(result.exceptionDetails.text);
  return result.result.value;
}

async function waitFor(expression, description) {
  const deadline = Date.now() + 20000;
  while (Date.now() < deadline) {
    if (await evaluate(expression)) return;
    await new Promise((done) => setTimeout(done, 100));
  }
  throw new Error(`Timed out: ${description}`);
}

async function stop(child, processGroup = false) {
  if (!child || child.exitCode !== null) return;
  const exited = new Promise((done) => child.once("exit", done));
  if (processGroup && process.platform !== "win32") process.kill(-child.pid, "SIGTERM");
  else child.kill("SIGTERM");
  await Promise.race([exited, new Promise((done) => setTimeout(done, 3000))]);
}

try {
  const deadline = Date.now() + 30000;
  let ready = false;
  while (Date.now() < deadline) {
    if (server.exitCode !== null) throw new Error("Demo server failed to start");
    try {
      ready = serverReady && (await fetch(origin)).ok;
      if (ready) break;
    } catch {}
    await new Promise((done) => setTimeout(done, 100));
  }
  assert.ok(ready, "Demo server did not start");
  assert.equal((await fetch(`${origin}/api/chat`)).status, 404);

  browser = spawn(process.env.CHROMIUM_PATH || "chromium", [
    "--headless=new", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
    "--disable-background-networking", "--disable-sync", "--no-first-run",
    "--no-default-browser-check", "--remote-debugging-port=0",
    `--user-data-dir=${profile}`,
    "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1",
    "about:blank"
  ], { stdio: "ignore" });
  const portFile = resolve(profile, "DevToolsActivePort");
  const browserDeadline = Date.now() + 20000;
  while (!existsSync(portFile) && Date.now() < browserDeadline) {
    await new Promise((done) => setTimeout(done, 100));
  }
  assert.ok(existsSync(portFile), "Chromium did not start");
  const port = readFileSync(portFile, "utf8").split("\n")[0];
  const target = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
  socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((done, reject) => {
    socket.onopen = done;
    socket.onerror = reject;
    socket.onmessage = async (event) => {
      const message = JSON.parse(typeof event.data === "string" ? event.data : await event.data.text());
      if (message.id) {
        const request = pending.get(message.id);
        if (!request) return;
        pending.delete(message.id);
        if (message.error) request.reject(new Error(message.error.message));
        else request.resolve(message.result);
      } else if (message.method === "Fetch.requestPaused") {
        const { requestId, request } = message.params;
        const url = new URL(request.url);
        if (url.origin !== origin || url.pathname === "/api" || url.pathname.startsWith("/api/")) {
          forbidden.push(request.url);
          await send("Fetch.failRequest", { requestId, errorReason: "BlockedByClient" });
        } else {
          await send("Fetch.continueRequest", { requestId });
        }
      } else if (message.method === "Runtime.exceptionThrown") {
        exceptions.push(message.params.exceptionDetails.text);
      } else if (message.method === "Network.webSocketCreated") {
        if (!message.params.url.startsWith("ws://127.0.0.1:5175/")) forbidden.push(message.params.url);
      }
    };
  });
  await send("Page.enable");
  await send("Runtime.enable");
  await send("Network.enable");
  await send("Fetch.enable", { patterns: [{ urlPattern: "http://*/*" }, { urlPattern: "https://*/*" }] });
  await send("Page.addScriptToEvaluateOnNewDocument", {
    source: "window.demoCspViolations = []; document.addEventListener('securitypolicyviolation', e => window.demoCspViolations.push(e.blockedURI));"
  });
  await send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 1000, deviceScaleFactor: 1, mobile: false });
  await send("Page.navigate", { url: origin });
  await waitFor("document.querySelectorAll('.demo-examples button').length === 3", "demo interface");

  const fixtureCheck = await evaluate(`(async () => {
    const { fixtures, examples } = await import('/src/demoFixtures.ts');
    const api = await import('/src/demoApi.ts');
    const docs = fixtures.map(f => ({ id: f.id }));
    const results = [];
    for (const example of examples) {
      const fixture = fixtures.find(f => f.id === example.documentId);
      const events = [];
      await api.askQuestionStream(example.question, docs, [], {
        onSources: s => events.push(['sources', s]),
        onDelta: s => events.push(['delta', s]),
        onDone: s => events.push(['done', s])
      });
      results.push({ fixture, example, events });
    }
    return results;
  })()`);
  assert.equal(fixtureCheck.length, 3);
  for (const { fixture, example, events } of fixtureCheck) {
    assert.ok(fixture.text.includes(example.excerpt));
    assert.deepEqual(events.map((event) => event[0]), ["sources", "delta", "done"]);
    assert.equal(events[0][1][0].documentId, fixture.id);
    assert.equal(events[0][1][0].documentName, fixture.name);
    assert.equal(events[0][1][0].excerpt, example.excerpt);
    assert.equal(events[0][1][0].number, 1);
    assert.equal(events[1][1], example.answer);
    assert.match(example.answer, /\[1\]/);
    assert.deepEqual(events[2][1], [1]);
  }

  for (let i = 0; i < fixtureCheck.length; i++) {
    const { fixture, example } = fixtureCheck[i];
    await evaluate(`document.querySelectorAll('.demo-examples button')[${i}].click()`);
    await waitFor(`document.querySelector('textarea').value === ${JSON.stringify(example.question)}`, "example question");
    await evaluate("document.querySelector('.composer').requestSubmit()");
    await waitFor(`document.querySelectorAll('.message.assistant').length === ${i + 1} && document.querySelectorAll('.source-card').length === ${i + 1}`, "mock answer");
    await evaluate(`document.querySelectorAll('.message.assistant')[${i}].querySelector('.citation').click()`);
    await waitFor(`document.querySelector('.demo-document pre')?.textContent === ${JSON.stringify(fixture.text)}`, "citation preview");
    const blobText = await evaluate("fetch(document.querySelector('.demo-document a').href).then(r => r.text())");
    assert.equal(blobText, fixture.text);
    await evaluate(`document.querySelectorAll('.source-card')[${i}].click()`);
    assert.equal(await evaluate("document.querySelector('.demo-document pre').textContent"), fixture.text);
  }

  await evaluate("document.querySelectorAll('.remove-button')[0].click()");
  await evaluate("document.querySelectorAll('.demo-examples button')[0].click()");
  await waitFor("document.querySelector('textarea').value.length > 0", "removed document question");
  await evaluate("document.querySelector('.composer').requestSubmit()");
  await waitFor("document.querySelectorAll('.message.assistant').length === 4", "missing document fallback");
  assert.match(await evaluate("document.querySelectorAll('.message.assistant')[3].innerText"), /keine vorbereitete Antwort/);
  assert.equal(await evaluate("document.querySelectorAll('.message.assistant')[3].querySelectorAll('.source-card').length"), 0);
  await evaluate("document.querySelector('.citation').click()");
  await waitFor(`document.querySelector('.demo-document pre')?.textContent === ${JSON.stringify(fixtureCheck[0].fixture.text)}`, "restored local citation");
  assert.equal(await evaluate("fetch(document.querySelector('.demo-document a').href).then(r => r.text())"), fixtureCheck[0].fixture.text);

  await evaluate(`(() => {
    const area = document.querySelector('textarea');
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(area, 'Eine unbekannte Frage?');
    area.dispatchEvent(new Event('input', { bubbles: true }));
  })()`);
  await waitFor("document.querySelector('textarea').value === 'Eine unbekannte Frage?'", "unsupported question");
  await evaluate("document.querySelector('.composer').requestSubmit()");
  await waitFor("document.querySelectorAll('.message.assistant').length === 5", "unsupported fallback");
  assert.match(await evaluate("document.querySelectorAll('.message.assistant')[4].innerText"), /keine vorbereitete Antwort/);
  assert.equal(await evaluate("document.querySelectorAll('.message.assistant')[4].querySelectorAll('.source-card').length"), 0);
  assert.deepEqual(await evaluate("window.demoCspViolations"), []);
  assert.deepEqual(forbidden, []);
  assert.deepEqual(exceptions, []);
  console.log("Demo checks passed: fixtures, mock answers, citations, fallback, restoration and network isolation.");
} finally {
  socket?.close();
  await Promise.all([stop(browser), stop(server, true)]);
  rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
}
