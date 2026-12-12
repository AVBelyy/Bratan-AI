const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const vm = require("node:vm");

function createWindow(address) {
  const location = new URL(address);
  const listeners = new Map();
  const previous = [];
  const state = { homeAssistant: true };
  return {
    location, listeners, previous,
    history: {
      state,
      replaceState(currentState, _title, url) {
        assert.equal(currentState, state);
        location.href = url.href;
      },
      pushState(currentState, _title, url) {
        assert.equal(currentState, state);
        previous.push(location.href);
        location.href = url.href;
      },
    },
    addEventListener(name, callback) { listeners.set(name, callback); },
    removeEventListener(name) { listeners.delete(name); },
  };
}

test("dashboard restores the thread from the URL and tracks thread changes", async () => {
  function element() {
    return {
      children: [], checked: false, listeners: new Map(), textContent: "",
      append(...children) { this.children.push(...children); },
      replaceChildren(...children) { this.children = children; },
      setAttribute() {},
      classList: { toggle() {} },
      focus() {},
      addEventListener(event, listener) { this.listeners.set(event, listener); },
      pause() {},
    };
  }
  const nodes = new Map();
  const get = (id) => {
    if (!nodes.has(id)) nodes.set(id, element());
    return nodes.get(id);
  };
  const thread = { id: "a".repeat(32), title: "Saved conversation", updated: "2026-12-11T12:00:00Z", last_channel: "voice" };
  const latest = { ...thread, id: "b".repeat(32), title: "Latest conversation", updated: "2026-12-11T12:05:00Z" };
  const newThread = { ...thread, id: "c".repeat(32), title: "New conversation" };
  const missing = "d".repeat(32);
  const created = "2026-12-11T11:59:50Z";
  const responseSentAt = thread.updated;
  const deleted = { ...thread, id: "e".repeat(32), title: "Deleted conversation", archived: 1, owner: "household" };
  const requests = [];
  const responses = {
    "api/status": { demo: false, has_key: true, settings: { model: "fixture" } },
    "api/satellites": { enabled: false, paired: [] },
    "api/threads": [latest, thread],
    ["api/threads/" + latest.id]: { thread: latest, turns: [] },
    ["api/threads/" + newThread.id]: { thread: newThread, turns: [] },
    ["api/threads/" + thread.id]: { thread, turns: [
      { user_text: "My saved question", response: "My saved answer", created, response_sent_at: responseSentAt },
      { user_text: "My older question", response: "My older answer", created, response_sent_at: null },
    ] },
    "api/threads?archived=1": [deleted],
    ["api/threads/" + deleted.id]: { thread: deleted, turns: [] },
  };
  const window = createWindow("https://example.test/#chat/" + thread.id);
  const context = vm.createContext({
    document: { getElementById: get, createElement: element, querySelectorAll: () => [] },
    URL, window, queueMicrotask,
    renderMarkdown(node, text) { node.textContent = text; },
    setInterval() {},
    async fetch(path, options) {
      requests.push(path);
      if (path === "api/threads/" + missing) {
        return { ok: false, status: 404, async json() { return { error: "This conversation is unavailable." }; } };
      }
      if (path === "api/threads" && options.method === "POST") {
        responses[path].unshift(newThread);
        return { ok: true, async json() { return newThread; } };
      }
      assert.equal(options.method, undefined);
      assert.ok(path in responses, `Unexpected request ${path}`);
      return { ok: true, async json() { return responses[path]; } };
    },
  });
  for (const file of ["app.js", "voice.js", "workspace.js"]) {
    const source = readFileSync(resolve(__dirname, "../bratan/bratan_ai/static", file), "utf8");
    await vm.runInContext(source, context, { filename: file });
  }
  await new Promise(setImmediate);

  assert.equal(get("thread-list").children[0].children[0].textContent, latest.title);
  assert.equal(get("thread-list").children[1].children[2].textContent, "Browser voice");
  assert.equal(get("thread-title").textContent, thread.title);
  const messages = get("messages").children.filter((node) => node.className?.startsWith("message "));
  assert.equal(messages[0].children[0].textContent, "My saved question");
  const format = (value) => new Date(value).toLocaleString(undefined, { dateStyle: "full", timeStyle: "long" });
  assert.deepEqual(messages.map((node) => node.title), [
    format(created), format(responseSentAt), format(created), "Turn started · " + format(created),
  ]);
  assert.equal(get("mic").disabled, false);

  await get("thread-list").children[0].listeners.get("click")();
  assert.equal(window.location.hash, "#chat/" + latest.id);
  assert.equal(get("thread-title").textContent, latest.title);
  const forward = window.location.href;
  window.location.href = window.previous.pop();
  await window.listeners.get("popstate")();
  assert.equal(get("thread-title").textContent, thread.title);

  vm.runInContext("voiceActive = true", context);
  window.location.href = forward;
  await window.listeners.get("popstate")();
  assert.equal(get("thread-title").textContent, thread.title);
  vm.runInContext("voiceActive = false; syncComposer()", context);
  await new Promise(setImmediate);
  assert.equal(get("thread-title").textContent, latest.title);

  const toggle = get("thread-archived");
  await toggle.listeners.get("click")();
  assert.equal(window.location.hash, "#chat/" + deleted.id);
  assert.equal(get("thread-list").children[0].children[0].textContent, deleted.title);
  assert.equal(get("thread-title").textContent, deleted.title);
  assert.equal(get("thread-source").textContent, "Home speaker");
  assert.equal(get("composer").hidden, true);
  assert.equal(get("thread-restore-bar").hidden, false);
  await toggle.listeners.get("click")();
  assert.equal(window.location.hash, "#chat/" + latest.id);
  assert.equal(get("composer").hidden, false);

  await get("thread-new").listeners.get("click")();
  assert.equal(window.location.hash, "#chat/" + newThread.id);
  assert.equal(get("thread-title").textContent, newThread.title);
  window.location.hash = "#chat/" + missing;
  await window.listeners.get("hashchange")();
  assert.equal(window.location.hash, "#chat/" + newThread.id);
  assert.equal(get("thread-status").textContent, "This conversation is unavailable.");

  vm.runInContext("voiceActive = true", context);
  const count = requests.length;
  await toggle.listeners.get("click")();
  assert.equal(requests.length, count);
});

test("dashboard routes use the Home Assistant address bar and restore subtabs on navigation", async () => {
  const source = readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/app.js"), "utf8");
  const host = createWindow("https://example.test/my-dashboard?mode=full#devices/speakers");
  const child = createWindow("https://example.test/ingress/");
  child.parent = host;
  child.frameElement = { ownerDocument: { querySelector: () => ({}) } };

  async function openDashboard(window) {
    const nodes = new Map();
    const context = vm.createContext({
      URL, window,
      document: {
        getElementById(id) {
          if (!nodes.has(id)) nodes.set(id, { addEventListener() {} });
          return nodes.get(id);
        },
        querySelectorAll: () => [],
      },
      async fetch() {
        return { ok: true, async json() { return { has_key: true }; } };
      },
    });
    const views = [];
    vm.runInContext(source, context, { filename: "app.js" });
    context.showView = (...view) => views.push(view);
    vm.runInContext("startDashboardNavigation()", context);
    await new Promise(setImmediate);
    return { context, views };
  }

  const { context, views } = await openDashboard(child);
  assert.deepEqual(views, [["home", "speakers"]]);
  vm.runInContext('navigateDashboard("settings", "secrets")', context);
  assert.equal(host.location.href, "https://example.test/my-dashboard?mode=full#settings/openai");
  assert.equal(child.location.href, "https://example.test/ingress/");
  assert.deepEqual(views.at(-1), ["settings", "secrets"]);

  vm.runInContext('navigateDashboard("settings", "secrets")', context);
  assert.equal(host.previous.length, 1);
  host.location.href = host.previous.pop();
  host.listeners.get("popstate")();
  host.listeners.get("hashchange")();
  assert.deepEqual(views, [["home", "speakers"], ["settings", "secrets"], ["home", "speakers"]]);
  const dashboardUrl = host.location.href;
  host.location.href = "https://example.test/another-panel#usage";
  host.listeners.get("popstate")();
  assert.equal(views.length, 3);
  host.location.href = dashboardUrl;
  child.listeners.get("pagehide")();
  assert.equal(host.listeners.size, 0);

  const reloaded = await openDashboard(child);
  assert.deepEqual(reloaded.views, [["home", "speakers"]]);

  const standalone = createWindow("https://example.test/#settings");
  const standaloneDashboard = await openDashboard(standalone);
  assert.deepEqual(standaloneDashboard.views, [["settings", "voice-settings"]]);
  vm.runInContext('navigateDashboard("spending")', standaloneDashboard.context);
  assert.equal(standalone.location.hash, "#usage");
});
