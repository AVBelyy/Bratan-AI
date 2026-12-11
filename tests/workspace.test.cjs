const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const vm = require("node:vm");

test("dashboard startup opens saved history and Deleted can switch lists", async () => {
  function element() {
    return {
      children: [], checked: false, listeners: new Map(), textContent: "",
      append(...children) { this.children.push(...children); },
      replaceChildren(...children) { this.children = children; },
      setAttribute() {},
      addEventListener(event, listener) { this.listeners.set(event, listener); },
      pause() {},
    };
  }
  const nodes = new Map();
  const get = (id) => {
    if (!nodes.has(id)) nodes.set(id, element());
    return nodes.get(id);
  };
  const thread = { id: "saved", title: "Saved conversation", updated: "2026-12-11T12:00:00Z" };
  const created = "2026-12-11T11:59:50Z";
  const responseSentAt = thread.updated;
  const deleted = { ...thread, id: "deleted", title: "Deleted conversation" };
  const requests = [];
  const responses = {
    "api/status": { demo: false, has_key: true, settings: { model: "fixture" } },
    "api/satellites": { enabled: false, paired: [] },
    "api/threads": [thread],
    "api/threads/saved": { thread, turns: [
      { user_text: "My saved question", response: "My saved answer", created, response_sent_at: responseSentAt },
      { user_text: "My older question", response: "My older answer", created, response_sent_at: null },
    ] },
    "api/threads?archived=1": [deleted],
  };
  const context = vm.createContext({
    document: { getElementById: get, createElement: element, querySelectorAll: () => [] },
    window: { addEventListener() {} },
    renderMarkdown(node, text) { node.textContent = text; },
    setInterval() {},
    async fetch(path, options) {
      requests.push(path);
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

  assert.equal(get("thread-list").children[0].textContent, thread.title);
  assert.equal(get("thread-title").textContent, thread.title);
  const messages = get("messages").children.filter((node) => node.className?.startsWith("message "));
  assert.equal(messages[0].children[0].textContent, "My saved question");
  const format = (value) => new Date(value).toLocaleString(undefined, { dateStyle: "full", timeStyle: "long" });
  assert.deepEqual(messages.map((node) => node.title), [
    format(created), format(responseSentAt), format(created), "Turn started · " + format(created),
  ]);
  assert.equal(get("mic").disabled, false);

  const toggle = get("thread-archived");
  toggle.checked = true;
  await toggle.listeners.get("change")();
  assert.equal(get("thread-list").children[0].textContent, deleted.title);
  toggle.checked = false;
  await toggle.listeners.get("change")();
  assert.equal(get("thread-list").children[0].textContent, thread.title);

  vm.runInContext("voiceActive = true", context);
  const count = requests.length;
  await toggle.listeners.get("change")();
  assert.equal(requests.length, count);
});
