const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const vm = require("node:vm");
const { Element } = require("./dom.cjs");

const staticDir = resolve(__dirname, "../bratan/bratan_ai/static");

function runDashboardScripts(context) {
  const html = readFileSync(resolve(staticDir, "index.html"), "utf8");
  for (const [, filename] of html.matchAll(/<script defer src="static\/([^"]+)"/g)) {
    vm.runInContext(readFileSync(resolve(staticDir, filename), "utf8"), context, { filename });
  }
}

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
    setInterval() {},
    matchMedia: () => ({ matches: false }),
  };
}

test("opening the Home Assistant Reminders URL loads data on first render", async () => {
  const host = createWindow("https://example.test/local_bratan#reminders");
  const window = createWindow("https://example.test/ingress/");
  window.parent = host;
  window.frameElement = { ownerDocument: { querySelector: () => ({}) } };
  const listeners = new Map();
  const requests = [];
  const nodes = new Map();
  function element() {
    return {
      children: [], addEventListener() {}, setAttribute() {}, removeAttribute() {},
      append(...children) { this.children.push(...children); },
      replaceChildren(...children) { this.children = children; },
    };
  }
  const get = (id) => {
    if (!nodes.has(id)) nodes.set(id, element());
    return nodes.get(id);
  };
  const save = { disabled: true };
  get("reminder-settings-form").querySelector = () => save;
  const due = "2026-12-21T14:00:00Z";
  const responses = {
    "api/status": {
      has_key: true, settings: { reminder_morning: "09:00" },
      limits: Object.fromEntries(["live_pause_ms", "live_idle_seconds", "live_max_seconds",
        "max_output_tokens", "web_search_max_output_tokens", "daily"].map((name) => [name, { min: 1, max: 2 }])),
    },
    "api/satellites": { enabled: false, paired: [] },
    "api/reminders": {
      available: true, timezone: "America/New_York",
      upcoming: [{ id: 1, text: "Buy milk", due, urgency: "normal" }],
      recent: [{ id: 2, text: "Water the plants", due, status: "delivered" }],
    },
  };
  const context = vm.createContext({
    URL, window, setInterval() {},
    document: {
      getElementById: get, createElement: element,
      querySelectorAll: (selector) => selector === "[data-view]" ? ["chat", "reminders"].map((id) => ({
        getAttribute: () => id, setAttribute() {}, removeAttribute() {}, addEventListener() {},
      })) : [],
      addEventListener(name, callback) { listeners.set(name, callback); },
    },
    async fetch(path) {
      requests.push(path);
      assert.ok(path in responses, `Unexpected request ${path}`);
      return { ok: true, async json() { return responses[path]; } };
    },
  });

  runDashboardScripts(context);
  await listeners.get("DOMContentLoaded")();

  assert.equal(get("reminders").hidden, false);
  assert.equal(get("chat").hidden, true);
  assert.equal(get("reminder-list").children[0].children[0].textContent, "Buy milk");
  assert.equal(get("reminder-history").children[0].children[0].textContent, "Water the plants");
  assert.equal(get("reminder-morning").value, "09:00");
  assert.equal(save.disabled, false);
  await window.listeners.get("pageshow")();
  assert.equal(requests.filter((path) => path === "api/reminders").length, 1);
});

test("a promise shows its moment, what came of it and its program", async () => {
  const nodes = new Map();
  const get = (id) => nodes.get(id) ?? nodes.set(id, new Element("div")).get(id);
  get("reminder-settings-form").querySelector = () => ({});
  const window = createWindow("https://example.test/ingress/");
  window.parent = window;
  const data = { available: true, timezone: "America/New_York", upcoming: [], recent: [] }, posts = [];
  const context = vm.createContext({
    URL, window, setInterval() {},
    document: { getElementById: get, createElement: (tag) => new Element(tag), querySelectorAll: () => [], addEventListener() {} },
    async fetch(_path, options) {
      if (options.method === "POST") posts.push(JSON.parse(options.body));
      return { ok: true, async json() { return data; } };
    },
  });
  runDashboardScripts(context);
  vm.runInContext("refreshStatus = async () => { configuration = { settings: {} }; }", context);

  const due = "2026-12-21T14:00:00Z", program = { do: [{ tool: "tell" }] };
  const moment = vm.runInContext("reminderTime", context)(due, data.timezone);
  const item = (summary, status, more) => ({ id: summary, summary, status, repeats: false, program, ...more });
  const week = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];
  const cases = [
    [item("Once", "waiting", { due }), moment],
    [item("Weekdays", "waiting", { due, repeats: true, days: week.slice(0, 2) }), `${moment} · Mon, Tue`],
    [item("Daily", "waiting", { due, repeats: true, days: week }), `${moment} · Every day`],
    [item("Leaving", "waiting", { repeats: true, until: due }), `When it happens at home · Every time · Until ${moment}`],
    [item("Going to bed", "waiting", { said: "good night", repeats: true, last: due }),
      `When you say “good night” · Every time · Last came due ${moment}`],
    [item("Steps", "running", { last: due }), `In progress · Last came due ${moment}`],
    [item("Skipped", "done", { outcome: { skipped: true } }), "Done · Its condition did not hold"],
    [item("Dead", "failed", { outcome: { problems: [{ reason: "not_done", devices: ["Lamp", "Fan"] }, { reason: "new_kind" }] } }),
      "Not done · no answer from Lamp, Fan; new kind"],
    [item("Changed", "failed", { outcome: { problems: ["gone", "cannot_do_it", "nothing_fits"].map((reason) => ({ reason, devices: ["Lamp"] })) } }),
      "Not done · not in Home Assistant any more: Lamp; not possible for Lamp; no device fits: Lamp"],
    [item("Dropped", "cancelled"), "Cancelled"],
    [item("Said once", "done", { said: "good morning" }), "Done · When you say “good morning”"],
  ];
  const ongoing = ({ status }) => status === "waiting" || status === "running";
  const items = cases.map(([one]) => one);

  await vm.runInContext("loadReminders()", context);
  assert.equal(get("promise-panel").hidden, true);  // They are turned off.
  assert.equal(get("reminder-history-panel").hidden, true);

  data.promises = { waiting: items.filter(ongoing), recent: items.filter((one) => !ongoing(one)) };
  await vm.runInContext("loadReminders()", context);
  assert.equal(get("promise-panel").hidden, false);
  assert.equal(get("promises-empty").hidden, true);
  assert.equal(get("reminder-history-panel").hidden, false);
  const shown = [...get("promise-list").children, ...get("promise-history").children];
  assert.equal(shown.length, cases.length);
  assert.deepEqual(shown[0].querySelectorAll(".debug-token-key").map((key) => key.textContent), ['"do":', '"tool":']);
  for (const [index, [one, details]] of cases.entries()) {
    const [row, folded] = shown[index].children, [text, actions] = row.children;
    assert.equal(text.textContent, one.summary + details);
    assert.equal(actions.children.length, ongoing(one) ? 1 : 0);
    assert.deepEqual(JSON.parse(folded.children[1].textContent), program);
  }
  await shown[0].children[0].children[1].children[0].dispatch("click");
  assert.deepEqual(posts, [{ id: "Once", operation: "cancel" }]);
  assert.equal(get("reminders-status").textContent, "Cancelled.");
});

test("the app is told once a minute that a message is being written, in vain if it is away", async () => {
  const nodes = new Map();
  let told = 0;
  const get = (id) => nodes.get(id) ?? nodes.set(id, new Element("div")).get(id);
  get("reminder-settings-form").querySelector = () => ({});
  const window = createWindow("https://example.test/ingress/");
  window.parent = window;
  let clock = 0;
  const context = vm.createContext({
    URL, window, setInterval() {}, performance: { now: () => clock },
    document: { getElementById: get, createElement: (tag) => new Element(tag), querySelectorAll: () => [], addEventListener() {} },
    async fetch(path) {
      if (path === "api/typing") told += 1;
      throw new TypeError("Failed to fetch");
    },
  });
  runDashboardScripts(context);
  for (const [at, kind, times] of [[0, "focus", 1], [5_000, "input", 1], [59_999, "input", 1], [60_000, "input", 2]]) {
    clock = at;
    await get("message").dispatch(kind);
    assert.equal(told, times);
  }
});

test("a message that the app did not take goes back to where it was written", async () => {
  const nodes = new Map();
  const get = (id) => nodes.get(id) ?? nodes.set(id, new Element("div")).get(id);
  get("reminder-settings-form").querySelector = () => ({});
  get("messages").append(get("empty"));
  let answer;
  const window = createWindow("https://example.test/ingress/");
  window.parent = window;
  const context = vm.createContext({
    AbortController, TextDecoderStream, URL, crypto, performance, setInterval() {}, window,
    document: { getElementById: get, createElement: (tag) => new Element(tag), querySelectorAll: () => [], addEventListener() {} },
    async fetch(path) {
      if (path !== "api/chat") throw new TypeError("Failed to fetch");
      return answer();
    },
  });
  runDashboardScripts(context);
  const said = (...events) => new Response(events.map((event) => JSON.stringify(event) + "\n").join(""));
  const away = /does not answer/, full = "The home spending cap is reached.";
  const broken = () => new Response(new ReadableStream({ start: (body) => body.error(new TypeError("network error")) }));
  for (const [reply, status, back, kept, typed = ""] of [
    [() => { throw new TypeError("Failed to fetch"); }, away, true, false],
    [() => new Response("502: Bad Gateway", { status: 502 }), away, true, false],
    [() => new Response("{}", { status: 400 }), /could not complete/, true, false],
    [() => said({ type: "error", value: "A reply is already running.", unsaved: true }), /already running/, true, false],
    [() => said({ type: "error", value: full, code: "spending_cap" }), /cap is reached/, true, true],
    [() => said({ type: "error", value: "OpenAI did not answer." }), /did not answer/, false, true],
    [broken, /ended before it was complete/, false, true],
    [() => { throw new TypeError("Failed to fetch"); }, away, false, true, "Something else"],
  ]) {
    vm.runInContext('activeThreadId = "thread"; clearConversation()', context);
    get("message").value = "";
    answer = () => {
      get("message").value = typed;
      return reply();
    };
    await vm.runInContext('sendMessage("Turn on the lamp")', context);
    assert.match(get("chat-status").textContent, status);
    assert.equal(get("message").value, back ? "Turn on the lamp" : typed);
    const written = get("messages").querySelectorAll(".message").filter((message) => !message.hidden);
    assert.deepEqual(written.map((message) => message.children[0].textContent), kept ? ["Turn on the lamp"] : []);
    assert.equal(get("empty").hidden, kept);
  }
});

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
  const thread = {
    id: "a".repeat(32), title: "Saved conversation", updated: "2026-12-11T12:00:00Z", last_channel: "voice",
    spending: { text_reported: 4_100, speech_reported: 9_200, transcription_estimated: 700, speech_reserved: 30_000 },
    spending_since: null,
  };
  const latest = { ...thread, id: "b".repeat(32), title: "Latest conversation", updated: "2026-12-11T12:05:00Z", spending: {} };
  const newThread = { ...thread, id: "c".repeat(32), title: "New conversation", spending: {} };
  const missing = "d".repeat(32);
  const created = "2026-12-11T11:59:50Z";
  const responseSentAt = thread.updated;
  const deleted = {
    ...thread, id: "e".repeat(32), title: "Deleted conversation", archived: 1, owner: "household",
    spending: { text_reported: 25_000 }, spending_since: "2026-12-14T15:00:00Z",
  };
  const requests = [];
  const responses = {
    "api/status": { demo: false, has_key: true, settings: { model: "fixture" }, limits: {
      live_pause_ms: { min: 500, max: 15_000, step: 1 }, live_idle_seconds: { min: 3, max: 300, step: 1 },
      live_max_seconds: { min: 60, max: 1800, step: 60 }, max_output_tokens: { min: 100, max: 16_000, step: 1 },
      web_search_max_output_tokens: { min: 100, max: 16_000, step: 1 },
      daily: { min: 0, max: 10_000_000_000, step: 1 }, monthly: { min: 0, max: 10_000_000_000, step: 1 },
    }, costs: {
      admin_key: true, synced: "2026-12-14T19:00:00+00:00", error: null, unpriced: 1, models: [
        { setting: "model", model: "gpt-6-luna", billed_as: "gpt-6-luna", prices: [
          { kind: "output", micro_usd: 0.5, line_item: "gpt-6-luna, output" },
          { kind: "input_cached", micro_usd: 0.01, line_item: "gpt-6-luna, cached input" },
          { kind: "input", micro_usd: 0.1, line_item: "gpt-6-luna, input" },
        ] },
        { setting: "live_stt_model", model: "gpt-live-transcribe", billed_as: "gpt-live-transcribe",
          prices: [{ kind: "seconds", micro_usd: 17_000 / 60, line_item: "gpt-live-transcribe" }] },
        { setting: "upload_stt_model", model: "gpt-x-transcribe", billed_as: null, prices: [] },
        { setting: "tts_model", model: "gpt-voice", billed_as: "gpt-voice-2026-11-01", prices: [
          { kind: "audio_output", micro_usd: 20, line_item: "gpt-voice-2026-11-01 audio, output" },
          { kind: "text_input", micro_usd: 0.6, line_item: "gpt-voice-2026-11-01 text, input" },
        ] },
      ],
    } },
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
  const listeners = new Map();
  const context = vm.createContext({
    document: {
      getElementById: get, createElement: element, querySelectorAll: () => [],
      addEventListener(name, callback) { listeners.set(name, callback); },
    },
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
  for (const file of ["models.js", "app.js", "usage.js", "voice.js", "hold.js", "workspace.js"]) {
    const source = readFileSync(resolve(staticDir, file), "utf8");
    vm.runInContext(source, context, { filename: file });
  }
  await listeners.get("DOMContentLoaded")();
  await new Promise(setImmediate);

  // Price formatting is independent from the component card layout.
  const summaries = vm.runInContext('configuration.costs.models.map(({model, prices, billed_as}) => rateText("openai", model, prices.map((row) => ({...row, model: billed_as, source: "openai_costs"}))))', context);
  assert.deepEqual(Array.from(summaries), [
    "input $0.10 · cached input $0.01 · output $0.50 per 1M tokens · Costs API",
    "$0.017 per minute · Costs API",
    "Awaiting reported prices · holds count toward limits",
    "text input $0.60 · audio output $20.00 per 1M tokens · Costs API (gpt-voice-2026-11-01)",
  ]);
  // A call that speech left without an answer shows on its route's card in Settings.
  assert.match(vm.runInContext('callFailureText({at: 1766426400, side: "speaker", ' +
    'reason: "stt_deadline", summary: "STT: ElevenLabs live, no transcript"})', context),
    /^Failed speaker call at .+: STT: ElevenLabs live, no transcript$/);
  assert.match(vm.runInContext('callFailureText({at: 1766426400, side: "dashboard", ' +
    'reason: "no_audio", summary: ""})', context), /^Failed dashboard call at .+: no_audio$/);
  assert.equal(get("admin-key-status").textContent,
    "Prices read from OpenAI 14 Dec, 19:00 UTC. 1 call waits for its price.");
  assert.deepEqual([get("admin-key-clear").hidden, get("admin-key-panel").hidden], [false, false]);
  // Input ranges follow the app's settings table: caps up to $10,000, the pause in seconds.
  assert.deepEqual([get("limit-amount").min, get("limit-amount").max], [0, 10_000]);
  assert.deepEqual([get("live-pause").min, get("live-pause").max, get("live-max").max], [0.5, 15, 30]);

  assert.equal(get("thread-list").children[0].children[0].textContent, latest.title);
  // The source and the cost share the line under the title, as in the header.
  const meta = (index) => get("thread-list").children[index].children[2];
  assert.equal(meta(0).className, "thread-meta");
  assert.equal(meta(0).children[1].hidden, true, "nothing spent yet");
  const [source, cost] = meta(1).children;
  assert.deepEqual([source.className, source.textContent], ["thread-source", "Browser voice"]);
  // Spent so far, in cents; the amount still reserved for a running call is listed, not added.
  assert.deepEqual([cost.textContent, cost.hidden], ["1.4¢", false]);
  assert.equal(cost.title, "TTS 0.9¢\nText LLM 0.4¢\nSTT 0.1¢\nReserved 3.0¢");
  const headerCost = get("thread-cost");
  assert.deepEqual([headerCost.textContent, headerCost.title], [cost.textContent, cost.title]);
  // A press on the header's cost shows the same breakdown; a press elsewhere or Escape hides it.
  const details = get("thread-cost-details");
  assert.deepEqual(details.children.map((row) => row.children.map((cell) => cell.textContent)),
    [["TTS", "0.9¢"], ["Text LLM", "0.4¢"], ["STT", "0.1¢"], ["Reserved", "3.0¢"]]);
  const pressAt = (inside) => listeners.get("pointerdown")({ target: { closest: () => inside } });
  details.hidden = true;
  for (const hide of [() => headerCost.listeners.get("click")(), () => pressAt(false),
    () => listeners.get("keydown")({ key: "Escape" })]) {
    headerCost.listeners.get("click")();
    pressAt(true);
    assert.equal(details.hidden, false);
    hide();
    assert.equal(details.hidden, true);
  }
  assert.equal(get("thread-title").textContent, thread.title);
  const messages = get("messages").children.filter((node) => node.className?.startsWith("message "));
  assert.equal(messages[0].children[0].textContent, "My saved question");
  const format = (value) => new Date(value).toLocaleString(undefined, { dateStyle: "full", timeStyle: "long" });
  assert.deepEqual(messages.map((node) => node.title), [
    format(created), format(responseSentAt), format(created), "Turn started · " + format(created),
  ]);
  assert.equal(get("mic").disabled, false);

  // When the conversation gains a turn, the list and header show its new cost.
  responses["api/threads"] = [latest, {
    ...thread, spending: { ...thread.spending, speech_reported: 19_200, speech_reserved: 0 },
  }];
  await vm.runInContext("refreshThreads()", context);
  assert.equal(meta(1).children[1].textContent, "2.4¢");
  assert.deepEqual([get("thread-cost").textContent, get("thread-cost").title],
    ["2.4¢", "TTS 1.9¢\nText LLM 0.4¢\nSTT 0.1¢"]);

  // While OpenAI has not priced some calls, a conversation shows what it has spent at least.
  responses["api/threads"] = [{ ...latest, spending: { unpriced: 10_000 } }, {
    ...thread, spending: { ...thread.spending, speech_reported: 19_200, speech_reserved: 0, unpriced: 10_000 },
  }];
  await vm.runInContext("refreshThreads()", context);
  assert.deepEqual([meta(0).children[1].textContent, meta(0).children[1].title], ["…", "Awaiting prices"]);
  assert.deepEqual([get("thread-cost").textContent, get("thread-cost").title],
    ["≥2.4¢", "TTS 1.9¢\nText LLM 0.4¢\nSTT 0.1¢\nAwaiting prices"]);

  responses["api/threads"] = [latest, {
    ...thread, spending: { ...thread.spending, speech_reserved: 0, web_search_unpriced: 10_000 },
  }];
  await vm.runInContext("refreshThreads()", context);
  assert.equal(get("thread-cost").textContent, "≥1.4¢");
  assert.match(get("thread-cost").title, /web_search · awaiting OpenAI price/);
  responses["api/threads"][1].spending = {
    ...thread.spending, speech_reserved: 0, web_search_reported: 10_000,
  };
  await vm.runInContext("refreshThreads()", context);
  assert.equal(get("thread-cost").textContent, "2.4¢");
  assert.match(get("thread-cost").title, /^web_search 1.0¢/);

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
  const since = new Date(deleted.spending_since).toLocaleDateString(undefined, { dateStyle: "medium" });
  assert.deepEqual([get("thread-cost").textContent, get("thread-cost").title],
    ["2.5¢", "Text LLM 2.5¢\nTurns before " + since + " are not counted."]);
  assert.equal(get("composer").hidden, true);
  assert.equal(get("thread-restore-bar").hidden, false);
  await toggle.listeners.get("click")();
  assert.equal(window.location.hash, "#chat/" + latest.id);
  assert.equal(get("composer").hidden, false);

  details.hidden = false;
  await get("thread-new").listeners.get("click")();
  assert.equal(window.location.hash, "#chat/" + newThread.id);
  assert.equal(get("thread-title").textContent, newThread.title);
  assert.equal(get("thread-cost").hidden, true);
  assert.equal(details.hidden, true, "nothing to break down");
  window.location.hash = "#chat/" + missing;
  await window.listeners.get("hashchange")();
  assert.equal(window.location.hash, "#chat/" + newThread.id);
  assert.equal(get("thread-status").textContent, "This conversation is unavailable.");

  vm.runInContext("voiceActive = true", context);
  const count = requests.length;
  await toggle.listeners.get("click")();
  assert.equal(requests.length, count);
});

test("saved traces stay through a redraw, and only a turn that goes on is read again", async () => {
  const nodes = new Map(), requests = [];
  const get = (id) => {
    if (!nodes.has(id)) {
      const node = Object.assign(new Element("div"), { page: true, focus() {}, getBoundingClientRect: () => ({ top: 0 }) });
      nodes.set(id, node);
    }
    return nodes.get(id);
  };
  const thread = { id: "a", title: "Lamp", updated: "2026-12-24T03:00:00Z", last_channel: "voice", owner: "household" };
  const turn = { user_text: "Turn on the lamp", response: "Done.", created: thread.updated, status: "complete", channel: "voice" };
  const events = [{ created: thread.updated, label: "OpenAI Responses request", data: { model: "gpt-6-luna", input: [] } }];
  const responses = {
    "api/threads": [thread],
    "api/threads/a": { thread, reviews: [], turns: [
      { ...turn, id: 1, debug_events: 1 }, { ...turn, id: 2, debug_events: 0, channel: "promise" },
      { ...turn, id: 3, debug_events: 1, response: "", status: "running" },
    ] },
    "api/threads/a/trace/1": events, "api/threads/a/trace/3": events,
  };
  const context = vm.createContext({
    document: {
      getElementById: get, createElement: (tag) => new Element(tag), addEventListener() {},
      querySelectorAll: (selector) => selector.startsWith(".trace-slot") ? get("messages").querySelectorAll(selector) : [],
    },
    URL, window: createWindow("https://example.test/#chat/a"), queueMicrotask, setInterval() {}, TextEncoder,
    renderMarkdown(node, text) { node.textContent = text; },
    async fetch(path) {
      requests.push(path);
      return { ok: true, async json() { return structuredClone(responses[path]); } };
    },
  });
  for (const file of ["models.js", "debug.js", "trace.js", "app.js", "usage.js", "voice.js", "hold.js", "workspace.js"]) {
    vm.runInContext(readFileSync(resolve(staticDir, file), "utf8"), context, { filename: file });
  }
  const run = async (source) => {
    requests.length = 0;
    await vm.runInContext(source, context);
    await new Promise(setImmediate);
    return requests.filter((path) => path.includes("/trace/")).map((path) => path.at(-1));
  };
  const slots = () => get("messages").children.filter((node) => node.className === "trace-slot");
  const shown = () => slots().map((slot) => slot.querySelectorAll(".trace").filter((item) => !item.hidden)
    .map((item) => item.querySelector(".trace-line").textContent.split("←")[0]).join(", ") || slot.textContent);

  assert.deepEqual(await run('openThread("a")'), [], "traces are read only when they are shown");
  assert.deepEqual(get("messages").querySelectorAll(".user").map((asked) =>
    [asked.attributes["aria-label"], asked.querySelector(".message-time").textContent.split(" · ").length]),
  [["You", 1], ["Promise", 2], ["You", 1]], "the user did not write what a promise asks");
  await run("refreshVisibleHistory()");
  assert.deepEqual(requests, ["api/threads", "api/threads/a"], "the reply of a running turn is still to come");
  assert.deepEqual(await run('el("debug").dispatch("click")'), ["1", "3"]);
  assert.equal(get("debug").attributes["aria-pressed"], "true");
  assert.deepEqual(shown(), ["Text LLM input gpt-6-luna, Text LLM output 1 round", "No trace saved",
    "STT, Text LLM input gpt-6-luna, Text LLM output …, TTS …"]);

  const [first] = slots(), [trace] = first.children;
  assert.deepEqual(await run("refreshVisibleHistory()"), []);
  assert.equal(slots()[0], first, "nothing changed, so nothing is drawn again");
  Object.assign(responses["api/threads/a"].turns[2], { response: "It is on.", status: "complete", debug_events: 2 });
  assert.deepEqual(await run("refreshVisibleHistory()"), ["3"]);
  assert.notEqual(slots()[0], first);
  assert.equal(slots()[0].children[0], trace);
  assert.equal(shown()[2], "Text LLM input gpt-6-luna, Text LLM output 1 round");

  await run('el("debug").dispatch("click"); refreshVisibleHistory()');
  assert.deepEqual(requests, ["api/threads"], "nothing more is read for a finished turn without traces");
  await run('el("debug").dispatch("click")');

  // A trace that could not be read is read again at the next look.
  Object.assign(responses["api/threads/a"].turns[2], { debug_events: 3 });
  responses["api/threads/a/trace/3"] = [{ label: "OpenAI Responses request" }];
  assert.deepEqual(await run("refreshVisibleHistory()"), ["3"]);
  assert.equal(slots()[2].querySelectorAll(".retry").length, 1);
  responses["api/threads/a/trace/3"] = events;
  assert.deepEqual(await run("refreshVisibleHistory()"), ["3"]);
  assert.equal(slots()[2].querySelectorAll(".retry").length, 0);
});

test("traces come and go without moving what the reader looks at", () => {
  // A list 100 high, 50 below the top of the page: messages of 60 with traces of 200 between them.
  const list = {
    rows: [], scrollTop: 0, clientHeight: 100,
    get scrollHeight() { return this.rows.reduce((sum, row) => sum + row.offsetHeight, 0); },
    getBoundingClientRect: () => ({ top: 50 }),
    querySelectorAll: (selector) => list.rows.filter((row) => row.message || selector.includes(".trace-group")),
  };
  const row = (message) => ({
    message, isConnected: true, offsetHeight: message ? 60 : 0, matches: () => message,
    getBoundingClientRect() {
      const above = list.rows.slice(0, list.rows.indexOf(this)).reduce((sum, { offsetHeight }) => sum + offsetHeight, 0);
      return { top: 50 + above - list.scrollTop, bottom: 50 + above - list.scrollTop + this.offsetHeight };
    },
  });
  const draw = () => {
    for (const old of list.rows) old.isConnected = false;
    list.rows = [true, false, true, true, false, true].map(row);
  };
  const traces = (height) => () => { for (const item of list.rows) if (!item.message) item.offsetHeight = height; };
  const context = vm.createContext({ document: { getElementById: (id) => id === "messages" ? list : new Element(id),
    addEventListener() {}, querySelectorAll: () => [] }, window: createWindow("https://example.test/"), setInterval() {} });
  vm.runInContext(readFileSync(resolve(staticDir, "app.js"), "utf8"), context);
  const keepPlace = vm.runInContext("keepPlace", context), top = (index) => list.rows[index].getBoundingClientRect().top;
  draw();
  list.scrollTop = 70;  // The second message begins 10 above the list.
  keepPlace(traces(200));
  assert.deepEqual([top(2), list.scrollTop], [40, 270]);
  keepPlace(() => { draw(); traces(200)(); });
  assert.equal(top(2), 40, "the same message of a redrawn conversation");
  list.scrollTop = 160;  // In the middle of the first trace.
  keepPlace(traces(0));
  assert.equal(top(2), 50, "what followed the trace that went away");
  list.scrollTop = 140;
  keepPlace(traces(200));
  assert.equal(list.scrollTop, list.scrollHeight, "a reader at the end stays there");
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
        addEventListener() {},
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
  assert.equal(host.location.href, "https://example.test/my-dashboard?mode=full#settings/providers");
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

test("web search location shows the fields of the chosen source and saves them", async () => {
  function element() {
    return {
      value: "", hidden: false, disabled: false, textContent: "", listeners: new Map(),
      addEventListener(event, listener) { this.listeners.set(event, listener); },
      append() {}, replaceChildren() {}, setAttribute() {}, classList: { toggle() {} },
    };
  }
  const nodes = new Map();
  const get = (id) => {
    if (!nodes.has(id)) nodes.set(id, element());
    return nodes.get(id);
  };
  const limits = Object.fromEntries(["live_pause_ms", "live_idle_seconds", "live_max_seconds",
    "max_output_tokens", "web_search_max_output_tokens", "daily"]
    .map((name) => [name, { min: 1, max: 2, step: 1 }]));
  let settings = {
    effort: "low", languages: [], stop_words: [], text_prompt: "Prompt",
    web_search_location: "home", web_search_city: "", web_search_region: "", web_search_country: "",
    web_search_landmark: "", web_search_home_landmark: "", web_search_home_city: "Fallback City",
    web_search_home_region: "", temperature_unit: "°C", unit_system: "home",
  };
  let area = {
    city: "Minneapolis", region: "Minnesota", country: "US", neighborhood: "Downtown West",
    landmark: "Nicollet Mall", has_coordinates: true,
  };
  const saved = [];
  const context = vm.createContext({
    document: { getElementById: get, createElement: element, querySelectorAll: () => [], addEventListener() {} },
    URL, window: createWindow("https://example.test/#settings/advanced"), queueMicrotask, setInterval() {},
    async fetch(path, options) {
      if (path === "api/settings") {
        const body = JSON.parse(options.body);
        saved.push(body);
        // The app stores the country code in capitals and resolves the area again.
        settings = { ...settings, ...body };
        settings.web_search_country = settings.web_search_country.toUpperCase();
        area = { city: settings.web_search_city, country: settings.web_search_country,
          neighborhood: "", landmark: settings.web_search_landmark, has_coordinates: false };
      }
      return { ok: true, async json() {
        return { demo: false, has_key: true, efforts: ["low"], settings, limits, costs: {}, wake_clips: 0,
          web_search_location: area };
      } };
    },
  });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/app.js"), "utf8"), context,
    { filename: "app.js" });
  Object.assign(context, { renderModelSettings() {}, renderProviderPrices() {}, updateModelCards() {} });
  await vm.runInContext("loadSettings()", context);
  // Memories are a page of their own, also at their old address in Settings.
  assert.equal(vm.runInContext('JSON.stringify([dashboardRoutes.get("memories"), dashboardRoutes.get("settings/memories")])',
    context), '[["knowledge"],["knowledge"]]');
  // The location has its own Settings tab.
  assert.equal(vm.runInContext('JSON.stringify(dashboardRoutes.get("settings/location"))', context),
    '["settings","location-settings"]');
  const shown = () => ["location", "home", "manual"].map((part) => !get(`web-search-${part}-fields`).hidden);
  const preview = get("web-search-location-preview");

  assert.equal(get("web-search-location").value, "home");
  assert.equal(get("web-search-home-city").value, "Fallback City");
  assert.deepEqual(shown(), [true, true, false]);
  assert.equal(preview.textContent, "Current search area: Nicollet Mall, Downtown West, Minneapolis, Minnesota, US");

  // Another source shows its own fields. The saved source's area stays hidden until a save.
  get("web-search-location").value = "manual";
  get("web-search-location").listeners.get("change")();
  assert.deepEqual(shown(), [true, false, true]);
  assert.equal(preview.hidden, true);

  get("web-search-city").value = " Lyon ";
  get("web-search-country").value = "fr";
  get("web-search-landmark").value = "Place Bellecour";
  const submitter = element();
  await get("search-location-form").listeners.get("submit")({ preventDefault() {}, submitter });
  assert.deepEqual(saved, [{
    web_search_location: "manual", web_search_city: "Lyon", web_search_region: "", web_search_country: "fr",
    web_search_landmark: "Place Bellecour", web_search_home_landmark: "", web_search_home_city: "Fallback City",
    web_search_home_region: "",
  }]);
  assert.equal(get("search-location-status").textContent, "Saved.");
  assert.equal(submitter.disabled, false);
  // The form shows the values as stored, and the new area.
  assert.equal(get("web-search-country").value, "FR");
  assert.equal(preview.hidden, false);
  assert.equal(preview.textContent, "Current search area: Place Bellecour, Lyon, FR");

  get("web-search-location").value = "off";
  get("web-search-location").listeners.get("change")();
  assert.deepEqual(shown(), [false, false, false]);

  // Units have their own form there.
  assert.deepEqual([get("temperature-unit").value, get("unit-system").value], ["°C", "home"]);
  get("unit-system").value = "metric";
  await get("units-form").listeners.get("submit")({ preventDefault() {}, submitter });
  assert.deepEqual(saved.at(-1), { temperature_unit: "°C", unit_system: "metric" });
  assert.equal(get("units-status").textContent, "Saved.");

  // A Home zone that has coordinates but no area yet says so.
  settings = { ...settings, web_search_location: "home" };
  area = { neighborhood: "", landmark: "", has_coordinates: true };
  await vm.runInContext("refreshStatus().then(showSearchLocation)", context);
  assert.equal(preview.textContent, "Home coordinates are available.");
});


test("model capability flags are unchecked by default and serialize booleans", () => {
  function element() {
    return {
      children: [], listeners: new Map(), checked: false,
      append(...children) { this.children.push(...children); },
      addEventListener(name, callback) { this.listeners.set(name, callback); },
    };
  }
  const context = vm.createContext({ document: { createElement: element } });
  vm.runInContext(readFileSync(resolve(staticDir, "models.js"), "utf8"), context);
  const flag = {key: "inworld_native_streaming", label: "Native sentence streaming", kind: "flag"};
  context.flag = flag;
  const row = vm.runInContext("modelDraft[flag.key] = false; buildModelField(flag);", context);
  const input = row.children[1];
  assert.equal(input.type, "checkbox");
  assert.equal(input.checked, false);
  assert.notEqual(input.required, true);
  input.checked = true;
  input.listeners.get("input")();
  assert.equal(vm.runInContext("modelSettingsBody().inworld_native_streaming", context), true);
  input.checked = false;
  input.listeners.get("input")();
  assert.equal(vm.runInContext("modelSettingsBody().inworld_native_streaming", context), false);
});


test("each time to keep the prompt cache tells what it saves a month", () => {
  const element = (tag) => ({
    tag, children: [], listeners: new Map(),
    append(...children) { this.children.push(...children); },
    addEventListener(name, callback) { this.listeners.set(name, callback); },
  });
  const context = vm.createContext({
    document: { createElement: element },
    option: (value, label) => ({ value, label }),
  });
  vm.runInContext(readFileSync(resolve(staticDir, "models.js"), "utf8") + "; var configuration;", context);
  context.field = { key: "prompt_cache_minutes", label: "Keep prompt cache", help: "", kind: "number",
    choices: [0, 30, 60, 180, 360, 720, 1440] };
  const shown = (savings) => {
    context.configuration = { cache_savings: { days: 14, needs: 0, monthly: null, auto: 30, ...savings } };
    const [caption, select] = vm.runInContext(
      "modelDraft = { prompt_cache_minutes: 0 }; buildModelField(field)", context).children;
    return [select, select.children.map(({ label }) => label), caption.children[0].textContent];
  };
  const [select, options, note] = shown({ auto: 180, monthly: {
    30: 0, 60: 42_735, 180: 284_900, 360: 1_203_000, 720: -180, 1440: -16_400 } });
  assert.deepEqual(options, ["Auto ($0.28)", "30 min ($0)", "1 h ($0.04)", "3 h ($0.28)", "6 h ($1.20)",
    "12 h ($0)", "24 h (-$0.02)"]);
  assert.equal(note, "In brackets: estimated savings a month, from the last 14 days. " +
    "Auto takes the shortest time that saves nearly the most, now 3 h.");
  assert.deepEqual([select.tag, select.value], ["select", 0]);
  select.value = "360";
  select.listeners.get("input")();
  assert.equal(vm.runInContext("modelSettingsBody().prompt_cache_minutes", context), 360);

  // Without an estimate the times have no amounts, and the note tells what is missing.
  const names = ["Auto", "30 min", "1 h", "3 h", "6 h", "12 h", "24 h"];
  for (const [needs, missing] of [[12, "12 more pauses of 30+ minutes between requests"],
    [1, "1 more pause of 30+ minutes between requests"], [0, "this model's prices"]]) {
    assert.deepEqual(shown({ needs }).slice(1), [names,
      "Needs " + missing + " to estimate savings. Until then Auto keeps it 30 min."]);
  }
});


test("a provider's voice is chosen by its name", async () => {
  const cards = new Element("div"), asked = [];
  const voice = { key: "acme_voice", label: "Voice", kind: "model", list: "speech-voices/acme" };
  const adapters = { acme: { model: "acme_model", fields: [voice] }, zed: { model: "zed_model", fields: [] } };
  const settings = { provider: "acme", fallback: "none", acme_voice: "voice_2" };
  let told = [];  // No key is saved yet.
  const context = vm.createContext({
    Event, document: { createElement: (tag) => new Element(tag) }, el: () => cards,
    option: (value, textContent) => Object.assign(new Element("option"), { value, textContent }),
    api: async (path) => {
      asked.push(path);
      if (!told) throw new Error("The voices could not be loaded.");
      return { json: async () => ({ values: told }) };
    },
    configuration: { settings, model_registry: { providers: { acme: { label: "Acme" }, zed: { label: "Zed" } },
      meters: {}, routes: { tts: { label: "TTS", selector: "provider", adapters,
        fallback: { selector: "fallback", adapters } } } } },
  });
  vm.runInContext(readFileSync(resolve(staticDir, "models.js"), "utf8"), context);
  const run = async (code) => {
    vm.runInContext(code, context);
    await new Promise((done) => setTimeout(done, 0));
  };
  const select = () => cards.querySelectorAll(".setting-row").map((row) => row.children[1])
    .find(({ id }) => id === "model-acme_voice");
  const shown = () => [select().value, select().children.map(({ value, textContent }) => [value, textContent])];

  // By its id for as long as nobody told its name. It is asked for again each time.
  await run("renderModelSettings(configuration.settings)");
  assert.deepEqual(shown(), ["voice_2", [["voice_2", "voice_2"]]]);
  told = null;
  await run("updateModelCards()");
  assert.deepEqual(shown(), ["voice_2", [["voice_2", "voice_2"]]]);
  told = [{ id: "voice_1", label: "Ann · en" }, { id: "voice_2", label: "Dmitri · ru" }];
  await run("updateModelCards()");
  const named = told.map(({ id, label }) => [id, label]);
  assert.deepEqual(shown(), ["voice_2", named]);

  // Then never again, and a choice stays.
  select().value = "voice_1";
  await select().dispatch("input");
  await run("updateModelCards()");
  assert.deepEqual(shown(), ["voice_1", named]);
  assert.equal(vm.runInContext("modelSettingsBody()", context).acme_voice, "voice_1");
  assert.deepEqual(asked, Array(3).fill("speech-voices/acme"));

  // Behind another provider the line of its folded settings has the name too.
  await run("Object.assign(modelDraft, { provider: 'zed', fallback: 'acme' }); renderModelCards()");
  const line = () => cards.querySelector(".model-fallback").children[0].textContent;
  assert.equal(line(), "Acme settings · Ann · en");
  select().value = "voice_2";
  select().dispatchEvent(new Event("input", { bubbles: true }));
  assert.equal(line(), "Acme settings · Dmitri · ru");

  // One that is not among them, such as a deleted voice, is not exchanged for another.
  await run("renderModelSettings({ ...configuration.settings, acme_voice: 'gone' })");
  assert.deepEqual(shown(), ["gone", [["gone", "gone"], ...named]]);
  assert.deepEqual([asked.length, vm.runInContext("modelChoices.length", context)], [3, 1]);
});


test("a speech provider's tariff is shown in the unit of its meter, for the plan in use", () => {
  const context = vm.createContext({ document: { createElement: () => ({}) } });
  vm.runInContext(readFileSync(resolve(staticDir, "models.js"), "utf8") +
    "; var configuration; var priceMoney = { format: (amount) => '$' + amount.toFixed(2) };", context);
  const row = (component, kind, micro_usd, source, scope = "") =>
    ({ component, kind, micro_usd, source, scope, model: "m", observed: "2026-12-20" });
  context.configuration = {
    settings: { acme_plan: "team" },
    model_registry: {
      meters: { seconds: { amount: 3600, unit: "audio hour" }, characters: { amount: 1e6, unit: "1M characters" } },
      providers: { acme: { label: "Acme", key: "an Acme API key", plan: { key: "acme_plan" } } },
    },
    costs: { providers: { acme: { prices: [
      row("stt", "seconds", 50, "legacy_configured"), row("stt", "seconds", 100, "acme_usage"),
      row("tts", "characters", 9, "manual", "team"), row("tts", "characters", 12, "manual", "solo"),
    ] } } },
  };
  const text = (component) => vm.runInContext(
    `rateText("acme", "m", modelRates("acme", "${component}", "m"))`, context);
  assert.equal(text("stt"), "$0.36 / audio hour · Observed analytics");
  assert.equal(text("tts"), "$9.00 / 1M characters · Manual tariff");
});


test("a provider without a price says whether calls wait for it or do without the provider", () => {
  const context = vm.createContext({ document: { createElement: () => ({}) } });
  vm.runInContext(readFileSync(resolve(staticDir, "models.js"), "utf8"), context);
  const text = (awaited) => {
    context.configuration = { model_registry: { routes: { tts: { fallback: {} } } },
      costs: { providers: { acme: { awaited } } } };
    return vm.runInContext('rateText("acme", "m", [], "tts")', context);
  };
  assert.equal(text(true), "No price yet · holds count toward limits");
  assert.equal(text(false), "No tariff · not used until it has one");
});


test("a provider's card tells when its prices were read and why one is missing", () => {
  const nodes = {}, text = (costs) => {
    context.configuration.costs = { providers: { acme: costs } };
    vm.runInContext("renderProviderPrices()", context);
    return nodes["acme-price-status"].textContent;
  };
  const context = vm.createContext({
    document: { createElement: (tag) => new Element(tag), querySelector: () => null },
    el: (id) => nodes[id] ??= new Element("p"), priceTime: { format: () => "Dec 29, 15:09" },
    priceMoney: { format: String },
    configuration: { speech_keys: { acme: true }, settings: {}, model_registry: {
      providers: { acme: { key: "an Acme API key", synced: true } },
      meters: { characters: { amount: 1, unit: "character" } },
      routes: { tts: { adapters: { acme: {} } } } } },
  });
  vm.runInContext(readFileSync(resolve(staticDir, "models.js"), "utf8"), context);
  const synced = "2026-12-29T15:09:00+00:00", read = "Last sync: Dec 29, 15:09 UTC";
  assert.equal(text({ synced, metadata: { observed_models: 1, price_status: "" } }), read);
  assert.equal(text({ synced, metadata: { observed_models: 1, price_status: "Soon." } }), read + " · Soon.");
  assert.equal(text({ synced, metadata: { observed_models: 1, check_status: "Unchecked." } }), read + " · Unchecked.");
  assert.equal(text({ synced, metadata: {} }), read + " · No billed TTS data in the last month.");
  assert.equal(text({ error: "No limit." }), "No limit.");
  const prices = [{ component: "tts", model: "m", kind: "characters", micro_usd: 9, source: "manual", scope: "",
                    observed: synced }];
  assert.equal(text({ error: "No limit.", prices }), "No limit. · Last rates retained.");
});


test("a price sync says that it is completed only if the prices were read", async () => {
  const told = [];
  let error = null;
  const context = vm.createContext({
    configuration: {}, showPrices() {}, showStatus: (_, message) => told.push(message),
    post: async () => ({ json: async () => ({ providers: { acme: { error } } }) }),
  });
  vm.runInContext(readFileSync(resolve(staticDir, "models.js"), "utf8"), context);
  for (error of [null, "Acme returned HTTP 401."]) {
    await context.syncModelPrices({ dataset: { priceRefresh: "acme" } });
  }
  assert.deepEqual(told, ["Price sync completed.", "Acme returned HTTP 401."]);
});


test("a model billed by tokens has a price for each kind, entered or automatic", async () => {
  const sent = [], prices = { input: [0.75, "price_list"], output: [3.75, "price_list"] };
  const costs = () => ({ providers: { acme: { prices: Object.entries(prices).reverse().map(([kind, [micro_usd, source]]) =>
    ({ component: "answers", model: "acme-1", kind, micro_usd, source, scope: "", observed: "2026-12-24" })) } } });
  const context = vm.createContext({
    document: { createElement: (tag) => new Element(tag) },
    showStatus() {}, showPrices: () => vm.runInContext("updateModelCards()", context),
    post: async (path, body) => {
      sent.push([path, { ...body }]);
      prices[body.kind] = body.clear ? [3.75, "price_list"] : [Number(body.amount), "manual"];
      return { json: async () => costs() };
    },
    configuration: {
      settings: {}, costs: costs(), speech_health: { acme: {}, other: {} },
      model_registry: {
        meters: { input: { amount: 1e6, unit: "1M input tokens" }, output: { amount: 1e6, unit: "1M output tokens" } },
        providers: { acme: { label: "Acme", key: "an Acme API key", synced: true } },
        routes: { answers: {} },
      },
    },
    priceMoney: { format: (amount) => "$" + amount.toFixed(2) },
  });
  vm.runInContext(readFileSync(resolve(staticDir, "models.js"), "utf8") + "; modelDraft = { acme_model: 'acme-1' };", context);
  const box = vm.runInContext(
    'rateControls("answers", "acme", { model: "acme_model", meters: ["input", "output"] })', context);
  vm.runInContext("updateModelCards()", context);
  const [status, ...rows] = box.children;
  const shown = () => rows.map(({ children: [label, save, clear] }) =>
    [label.textContent, label.children[0].value, save.textContent, clear.hidden]);
  assert.equal(status.textContent, "$0.75 / 1M input tokens · $3.75 / 1M output tokens · List price");
  assert.deepEqual(shown(), [["USD / 1M input tokens", "0.75", "Override", true],
    ["USD / 1M output tokens", "3.75", "Override", true]]);

  const [label, save, clear] = rows[1].children, [input] = label.children;
  input.checkValidity = () => true;
  input.value = "7.5";
  await save.dispatch("click");
  assert.equal(status.textContent,
    "$0.75 / 1M input tokens · $7.50 / 1M output tokens · List price and Manual tariff");
  assert.deepEqual(shown().map(([, value, , automatic]) => [value, automatic]), [["0.75", true], ["7.5", false]]);
  assert.deepEqual(Object.keys(context.configuration.speech_health), ["other"]);  // Calls try it again.
  await clear.dispatch("click");
  assert.deepEqual(shown().map(([, value, , automatic]) => [value, automatic]), [["0.75", true], ["3.75", true]]);
  const target = { component: "answers", kind: "output", model: "acme-1" };
  assert.deepEqual(sent, [["provider-prices/acme", { ...target, amount: "7.5" }],
    ["provider-prices/acme", { ...target, clear: true }]]);

  // No fallback answers in its place, so without a price the hold counts.
  assert.equal(vm.runInContext('rateText("acme", "acme-2", [], "answers")', context),
    "No price yet · holds count toward limits");
});


test("the tools page tells which tools are off and turns them on", async () => {
  const nodes = new Map(), sent = [];
  const get = (id) => nodes.get(id) ?? nodes.set(id, new Element("div")).get(id);
  const schemas = { input: { type: "object", required: ["targets"] }, output: { type: "object" } };
  const tools = [{ name: "read_home", description: "Reads.", enabled: true, ...schemas },
    { name: "google_answer", description: "Answers.", enabled: false, ...schemas }];
  const context = vm.createContext({
    document: { getElementById: get, createElement: (tag) => new Element(tag), querySelectorAll: () => [],
      addEventListener() {} },
    window: createWindow("https://example.test/"), URL, setInterval() {},
    async fetch(path, options) {
      if (options.method === "POST") sent.push([path, JSON.parse(options.body)]);
      return { ok: true, async json() { return { memories: [], tools }; } };
    },
  });
  for (const file of ["debug.js", "models.js", "app.js", "hold.js", "workspace.js"]) {
    vm.runInContext(readFileSync(resolve(staticDir, file), "utf8"), context, { filename: file });
  }
  await vm.runInContext("loadKnowledge()", context);
  const blocks = get("tool-list").children[0].querySelectorAll(".json");
  assert.deepEqual(blocks.map((block) => JSON.parse(block.textContent)), [schemas.input, schemas.output]);
  assert.deepEqual(blocks.map((block) => block.querySelectorAll(".debug-token-key").length), [2, 1]);
  const shown = get("tool-list").children.map(({ children: [name, , button] }) => [name.textContent, button]);
  assert.deepEqual(shown.map(([name, button]) => [name, button.textContent]),
    [["read_home", "Disable"], ["google_answer · off", "Enable"]]);
  await shown[1][1].dispatch("click");
  assert.deepEqual(sent, [["api/tools", { name: "google_answer", enabled: true }]]);
});

test("the speakers page tells why no speaker can call, as long as none can", async () => {
  const nodes = new Map();
  const get = (id) => nodes.get(id) ?? nodes.set(id, new Element("div")).get(id);
  let problem = "No such file: '/ssl/fullchain.pem'";
  const context = vm.createContext({
    document: { getElementById: get, createElement: (tag) => new Element(tag), querySelectorAll: () => [],
      addEventListener() {} },
    window: createWindow("https://example.test/"), URL, setInterval() {},
    async fetch() { return { ok: true, async json() { return { enabled: true, problem, paired: [] }; } }; },
  });
  for (const file of ["models.js", "app.js", "hold.js", "workspace.js"]) {
    vm.runInContext(readFileSync(resolve(staticDir, file), "utf8"), context, { filename: file });
  }
  await vm.runInContext("loadSatellites()", context);
  assert.equal(get("satellite-problem").hidden, false);
  assert.match(get("satellite-problem").textContent, /cannot call Bratan now: No such file/);
  problem = null;
  await vm.runInContext("loadSatellites()", context);
  assert.equal(get("satellite-problem").hidden, true);
});

test("a paused speech provider says why and until when", () => {
  const context = vm.createContext({ document: { createElement: () => ({}) } });
  vm.runInContext(readFileSync(resolve(staticDir, "models.js"), "utf8"), context);
  context.health = { code: "not_found", message: "Unknown voice: Lev2 not found!",
    at: 1797926400, until: 1797927000 };
  context.route = { selector: "tts_provider", fallback: { selector: "tts_fallback" } };
  const text = (tts_provider, tts_fallback, paused = ["acme"]) => {
    context.configuration = { settings: { tts_provider, tts_fallback },
      speech_health: Object.fromEntries(paused.map((id) => [id, context.health])),
      model_registry: { providers: { other: { label: "Other" } } } };
    return vm.runInContext('modelHealthText(health, route, "acme")', context);
  };
  assert.match(text("acme", "other"),
    /^Error at .+: Unknown voice: Lev2 not found! Calls use Other until .+ or until these settings change\.$/);
  // Nobody else says it: no fallback, the same provider once more, or one that is paused as well.
  // Nor does a paused fallback, or a provider that is not in use, send calls anywhere.
  for (const args of [["acme", "none"], ["acme", "acme"], ["acme", "other", ["acme", "other"]],
    ["other", "acme"], ["other", "none"]]) {
    assert.match(text(...args), /^Error at .+: Unknown voice: Lev2 not found!$/, args);
  }
});


test("a fallback is chosen like the provider, and the settings of each belong to it", async () => {
  const cards = new Element("div");
  const field = (key, kind = "model") => ({ key, label: key, help: "", kind });
  const speech = {
    acme: { model: "acme_model", fields: [field("acme_model"), field("acme_voice")], meters: [] },
    openai: { model: "tts_model", fields: [field("tts_model"), field("reply_voice", "text")] },
    zed: { model: "zed_model", meters: [], fields: [
      field("zed_model"), field("zed_voice"), field("zed_native", "flag"), field("zed_level", "number")] },
  };
  const settings = { tts_provider: "acme", tts_fallback: "zed", acme_model: "acme-1", acme_voice: "Ann",
    tts_model: "gpt-voice", reply_voice: "cedar", zed_model: "zed-1", zed_voice: "Zoe", zed_native: true, zed_level: 3,
    stt_provider: "openai", stt_fallback: "none", live_model: "live-1", upload_model: "upload-1" };
  const context = vm.createContext({
    document: { createElement: (tag) => new Element(tag) }, el: () => cards,
    option: (value, textContent) => Object.assign(new Element("option"), { value, textContent }),
    configuration: { settings, speech_keys: { acme: true, zed: false }, speech_health: {}, model_registry: {
      providers: { openai: { label: "OpenAI" }, acme: { label: "Acme", key: "an Acme API key" },
        zed: { label: "Zed", key: "a Zed API key" } },
      meters: {},
      routes: {
        tts: { label: "TTS", selector: "tts_provider", adapters: speech,
          fallback: { selector: "tts_fallback", note: "Says the reply instead.", adapters: speech } },
        stt: { label: "STT", selector: "stt_provider", adapters: {
          openai: { model: "live_model", fields: [field("live_model")] } },
          fallback: { selector: "stt_fallback", note: "", always_for: ["openai"], adapters: {
            openai: { model: "upload_model", fields: [field("upload_model")] } } } },
      } } },
  });
  vm.runInContext(readFileSync(resolve(staticDir, "models.js"), "utf8"), context);
  vm.runInContext("renderModelSettings(configuration.settings)", context);
  const row = (card, name) => cards.children[card].querySelectorAll(".setting-row")
    .map(({ children: [caption, input] }) => ({ caption, input })).find(({ input }) => input.id === name);
  const choose = async (card, name, value) => {
    const { input } = row(card, name);
    input.value = value;
    await input.dispatch("change");
  };
  const fallback = (card = 0) => cards.children[card].querySelector(".model-fallback");
  const told = () => cards.querySelectorAll(".model-health:not([hidden])").map(({ textContent }) => textContent);
  const body = () => vm.runInContext("modelSettingsBody()", context);

  // Under the choice, a line tells how the fallback is set. It unfolds to the same fields that
  // the provider has when it is the first one.
  const { caption, input: select } = row(0, "fallback-tts");
  assert.equal(caption.textContent, "FallbackSays the reply instead.");
  assert.deepEqual(select.children.map(({ value, textContent }) => [value, textContent]), [
    ["none", "None"], ["acme", "Acme, once more"], ["openai", "OpenAI"], ["zed", "Zed"]]);
  assert.deepEqual([select.value, select.disabled, fallback().open], ["zed", false, false]);
  assert.equal(fallback().children[0].textContent, "Zed settings · zed-1 · Zoe");
  assert.deepEqual(told(), ["Add a Zed API key in Settings → Providers."]);

  // Its key is saved on another tab, and it is refused in a call later: the card follows both.
  context.configuration.speech_keys.zed = true;
  vm.runInContext("updateModelCards()", context);
  assert.deepEqual(told(), []);
  context.configuration.speech_health.zed = { at: 0, until: 600, code: "quota", message: "No credits." };
  vm.runInContext("updateModelCards()", context);
  assert.match(told().join(), /^Error at .+: No credits\.$/);
  context.configuration.speech_health = {};
  context.configuration.speech_keys.zed = false;

  const { input: voice } = row(0, "model-zed_voice");
  voice.value = "Zara";
  await voice.dispatch("input");
  await fallback().dispatch("input");  // The event bubbles in a browser.
  assert.equal(fallback().children[0].textContent, "Zed settings · zed-1 · Zara");

  // One chosen by hand is open. The settings of the one before stay with it.
  await choose(0, "fallback-tts", "openai");
  assert.equal(fallback().children[0].textContent, "OpenAI settings · gpt-voice · cedar");
  assert.deepEqual([fallback().open, told()], [true, []]);
  await choose(0, "provider-tts", "zed");
  assert.deepEqual([row(0, "model-zed_voice").input.value, fallback().open], ["Zara", true]);
  assert.deepEqual(told(), ["Add a Zed API key in Settings → Providers."]);

  // The same provider has nothing else to set, and nobody has nothing.
  for (const choice of ["zed", "none"]) {
    await choose(0, "fallback-tts", choice);
    assert.deepEqual([row(0, "fallback-tts").input.value, fallback()], [choice, null]);
  }
  assert.deepEqual({ ...body() }, { ...settings, tts_provider: "zed", tts_fallback: "none", zed_voice: "Zara" });

  // OpenAI's upload always stands behind its live model: there is nothing to choose, but its model.
  const upload = row(1, "fallback-stt").input;
  assert.deepEqual([upload.value, upload.disabled], ["openai", true]);
  assert.equal(upload.children[1].textContent, "OpenAI");
  assert.equal(fallback(1).children[0].textContent, "OpenAI settings · upload-1");
});
test("a part that can do without a provider has None to choose, and nothing to set for it", async () => {
  const cards = new Element("div"), fields = [
    { key: "acme_model", label: "Model", help: "", kind: "model" }, { key: "acme_ms", label: "Limit", help: "", kind: "number" },
    { key: "acme_server", label: "Server", help: "", kind: "choice", choices: ["general", "us"] }];
  const context = vm.createContext({
    document: { createElement: (tag) => new Element(tag) }, el: () => cards,
    option: (value, textContent) => Object.assign(new Element("option"), { value, textContent }),
    priceMoney: { format: (amount) => "$" + amount.toFixed(3) },
    configuration: {
      settings: { choice: "none", acme_model: "acme-1", acme_ms: 700, acme_server: "us" }, speech_keys: { acme: false }, speech_health: {},
      costs: { providers: { acme: { prices: [
        { component: "choosing", model: "acme-1", kind: "input", micro_usd: 0.0231, source: "openrouter", scope: "", observed: "2026-12-30" }] } } },
      model_registry: {
        providers: { acme: { label: "Acme", key: "an Acme API key", synced: true } },
        meters: { input: { amount: 1e6, unit: "1M input tokens" } },
        routes: { choosing: { label: "Choosing", note: "Chooses.", selector: "choice", optional: true,
          adapters: { acme: { model: "acme_model", fields, meters: ["input"] } } } },
      } },
  });
  vm.runInContext(readFileSync(resolve(staticDir, "models.js"), "utf8"), context);
  vm.runInContext("renderModelSettings(configuration.settings)", context);
  const inputs = () => cards.children[0].querySelectorAll(".setting-row").map(({ children: [, input] }) => input);
  const problems = () => cards.querySelectorAll(".model-health:not([hidden])").map(({ textContent }) => textContent);
  const [select, ...others] = inputs();
  assert.deepEqual(select.children.map(({ value, textContent }) => [value, textContent]), [["none", "None"], ["acme", "Acme"]]);
  assert.deepEqual([select.value, others, problems()], ["none", [], []]);

  select.value = "acme";
  await select.dispatch("change");
  assert.deepEqual(inputs().map(({ id, value }) => [id, value]),
    [["provider-choosing", "acme"], ["model-acme_model", "acme-1"], ["model-acme_ms", 700], ["model-acme_server", "us"]]);
  assert.deepEqual(inputs().at(-1).children.map(({ textContent }) => textContent), ["General", "US"]);
  assert.deepEqual(problems(), ["Add an Acme API key in Settings → Providers."]);
  const [, price] = cards.children[0].children.at(-1).children;
  assert.equal(price.children[0].children[0].value, "0.0231");  // A part of a cent shows.
  assert.equal(vm.runInContext("modelSettingsBody()", context).choice, "acme");
});
