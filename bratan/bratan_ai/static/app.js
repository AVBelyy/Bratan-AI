"use strict";

const el = (id) => document.getElementById(id);
let configuration;
let activeThreadId = null;
let threadArchived = false;
let viewingTrash = false;
let workspaceBusy = false;
let chatNavigationPending = false;
let homeData = { entities: [] };
let requestController;
let voiceBusy = false;
let voiceActive = false;
let voiceReplyPlaying = false;
let debugTraces = false;

const priceMoney = new Intl.NumberFormat("en-US", {
  style: "currency", currency: "USD", maximumFractionDigits: 6,
});
const priceTime = new Intl.DateTimeFormat("en-GB", {
  month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hourCycle: "h23", timeZone: "UTC",
});

// code is the error's kind from the server: a spending cap offers the Usage view.
function showStatus(section, message = "", code = "") {
  el(section + "-status").textContent = message;
  if (section === "chat") el("chat-usage").hidden = code !== "spending_cap";
}

async function api(path, options = {}) {
  const away = "Bratan AI does not answer. Try again in a moment.";
  const headers = { "X-Bratan-Request": "1", ...options.headers };
  const response = await fetch("api/" + path, { ...options, headers }).catch((error) => {
    throw error.name === "AbortError" ? error : new Error(away);
  });
  if (!response.ok) {
    let body = {};
    try { body = await response.json(); } catch { /* Show generic errors. */ }
    // For an app that is being started or updated, Home Assistant answers with 502 or 503.
    throw Object.assign(new Error(body.error || (response.status < 502 ? "The app could not complete the request." : away)),
      { status: response.status, code: body.code });
  }
  return response;
}

function post(path, body, signal) {
  return api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

function composerBusy() {
  return Boolean(requestController || voiceBusy || voiceActive || workspaceBusy);
}

function syncComposer() {
  const busy = composerBusy();
  for (const button of document.querySelectorAll("#thread-new, #thread-archived, #thread-list button, #thread-archive, #thread-restore, #thread-older")) {
    button.disabled = busy;
  }
  el("composer").hidden = threadArchived || viewingTrash;
  el("thread-restore-bar").hidden = !threadArchived;
  el("send").disabled = busy || !activeThreadId;
  el("stop").hidden = !requestController && !voiceReplyPlaying;
  el("mic").disabled = !voiceActive && (busy || !activeThreadId);
  el("mic").textContent = voiceActive ? "End voice" : "Start voice";
  if (!busy && chatNavigationPending) {
    chatNavigationPending = false;
    queueMicrotask(restoreDashboardRoute);
  }
}

// Inputs whose range comes from the app's settings table, and how many of a setting's units
// make one of the unit the input shows.
const settingInputs = {
  "live-pause": ["live_pause_ms", 1000],
  "live-idle": ["live_idle_seconds", 1],
  "live-max": ["live_max_seconds", 60],
  "limit-amount": ["daily", 1e6],
};

function applySettingLimits(limits) {
  for (const [id, [name, scale]] of Object.entries(settingInputs)) {
    const range = limits[name];
    if (!range) continue;  // Older backend/status fixtures may not advertise new controls.
    el(id).min = range.min / scale;
    el(id).max = range.max / scale;
  }
}

async function refreshStatus() {
  configuration = await (await api("status")).json();
  applySettingLimits(configuration.limits);
  const { demo, has_key: hasKey } = configuration;
  el("connection").textContent = demo ? "Demo mode" : "Add a key in Settings → Providers";
  el("connection").hidden = !demo && hasKey;
  el("key-panel").hidden = demo;
  el("demo-key-note").hidden = !demo;
  el("key-status").textContent = hasKey ? "API key configured." : "Add your project service-account key.";
  el("key-change").textContent = hasKey ? "Change key" : "Add key";
  el("key-clear").hidden = !hasKey;
  el("admin-key-panel").hidden = demo;
  for (const [provider, facts] of Object.entries(configuration.model_registry?.providers || {})) {
    if (!facts.key) continue;
    const name = provider + "-key";
    if (!el(name)) addProviderCard(provider, facts);
    const saved = configuration.speech_keys?.[provider];
    el(name + "-panel").hidden = demo;
    el(name + "-status").textContent = saved ? "API key configured." : "No API key configured.";
    el(name + "-change").textContent = saved ? "Change key" : "Add key";
    el(name + "-clear").hidden = !saved;
  }
  const mapsSaved = configuration.has_maps_key;
  el("google-maps-key-panel").hidden = demo;
  el("google-maps-key-status").textContent = mapsSaved ? "API key configured." : "No API key configured.";
  el("google-maps-key-change").textContent = mapsSaved ? "Change key" : "Add key";
  el("google-maps-key-clear").hidden = !mapsSaved;
  el("maps-llm-verified").checked = configuration.settings.maps_llm_verified;
  el("google-maps-usage").textContent = Object.entries(configuration.maps_usage || {})
    .map(([sku, calls]) => `${sku} ${calls.toLocaleString()}`).join(", ") || "none";
  showPrices(configuration.costs);
  syncComposer();
}

// The order OpenAI's pricing page lists a model's prices in: input before output, text before audio.
const priceKinds = ["input", "input_cached", "input_cache_write_30m", "input_cache_write_12h", "output"];
const priceModalities = ["text_", "audio_", "image_"];

function priceRank({ kind }) {
  const modality = priceModalities.findIndex((prefix) => kind.startsWith(prefix));
  const base = modality < 0 ? kind : kind.slice(priceModalities[modality].length);
  return [priceKinds.indexOf(base), modality];
}

// One price, in the unit OpenAI's pricing page uses. A price is in micro-USD per token, per second
// of audio or per character.
function priceParts({ kind, micro_usd: price }) {
  if (kind === "seconds") return [priceMoney.format(price * 60 / 1e6), "per minute"];
  return [priceMoney.format(price), kind === "characters" ? "per 1M characters" : "per 1M tokens"];
}

// A model's prices on one line, labelled as OpenAI bills them: "input $0.10 · output $0.50 per 1M
// tokens".
function priceSummary(model, prices) {
  const units = new Map();
  const ordered = [...prices].sort((left, right) => {
    const [a, b] = [priceRank(left), priceRank(right)];
    return a[0] - b[0] || a[1] - b[1];
  });
  for (const price of ordered) {
    const [amount, unit] = priceParts(price);
    const label = price.line_item.startsWith(model) ?
      price.line_item.slice(model.length).replace(/^[\s,]+/, "").replace(", ", " ") : price.line_item;
    units.set(unit, [...(units.get(unit) ?? []), label ? label + " " + amount : amount]);
  }
  return [...units].map(([unit, items]) => items.join(" · ") + " " + unit).join("; ");
}

// The Admin key that reads OpenAI's prices, and next to each model setting the prices OpenAI
// charges for that model.
function showPrices({ admin_key: hasKey, synced, error, unpriced = 0 } = {}) {
  const waiting = !unpriced ? "" : unpriced === 1 ? " 1 call waits for its price." :
    " " + unpriced + " calls wait for their prices.";
  el("admin-key-status").textContent = (!hasKey ? "No Admin key: new calls wait for their prices." :
    error ? "Prices could not be refreshed. " + error :
    synced ? "Prices read from OpenAI " + priceTime.format(new Date(synced)) + " UTC." :
    "Reading prices from OpenAI…") + waiting;
  el("admin-key-change").textContent = hasKey ? "Change key" : "Add key";
  el("admin-key-clear").hidden = !hasKey;
  renderProviderPrices();
  updateModelCards();

}

function option(value, label) {
  const entry = document.createElement("option");
  entry.value = value;
  entry.textContent = label;
  return entry;
}

async function loadSettings() {
  showStatus("settings", "Loading settings…");
  await refreshStatus();
  const settings = configuration.settings;
  renderModelSettings(settings);
  el("save-household").checked = settings.save_household_voice;
  el("save-wake-clips").checked = settings.save_wake_clips;
  el("wake-clips-link").textContent = configuration.wake_clips
    ? `Download ${configuration.wake_clips} clip${configuration.wake_clips === 1 ? "" : "s"}`
    : "No clips yet";
  el("wake-clips-link").hidden = !configuration.wake_clips;
  el("live-idle").value = settings.live_idle_seconds;
  el("live-pause").value = settings.live_pause_ms / 1000;
  el("live-max").value = settings.live_max_seconds / 60;
  el("languages").value = settings.languages.join(", ");
  el("stop-words").value = settings.stop_words.join(", ");
  el("text-prompt").value = settings.text_prompt;
  el("parallel-tools").checked = settings.parallel_tools;
  el("temperature-unit").value = settings.temperature_unit;
  el("unit-system").value = settings.unit_system;
  showSearchLocation();
  for (const button of document.querySelectorAll([
    "#voice-form [type=submit]", "#model-form [type=submit]", "#advanced-form [type=submit]",
    "#search-location-form [type=submit]", "#units-form [type=submit]",
  ].join(", "))) {
    button.disabled = false;
  }
  showStatus("settings");
}

function makeButton(label, callback, primary = false) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  if (primary) button.className = "primary";
  button.addEventListener("click", callback);
  return button;
}

function makeEntry(title, detail) {
  const row = document.createElement("div");
  row.className = "entry";
  const text = document.createElement("p");
  const description = document.createElement("small");
  text.textContent = title;
  description.textContent = detail;
  text.append(description);
  const actions = document.createElement("div");
  actions.className = "entry-controls";
  row.append(text, actions);
  return { row, actions };
}

async function homeMutation(path, body, button, success, reload = loadHome) {
  button.disabled = true;
  try {
    await post(path, body);
    await reload();
    showStatus("inventory", success);
  } catch (error) {
    showStatus("inventory", error.message);
  } finally {
    button.disabled = false;
  }
}

async function loadHome() {
  homeData = await (await api("home")).json();
}

function scrollConversation() {
  el("messages").scrollTop = el("messages").scrollHeight;
}

function conversationAtEnd() {
  const list = el("messages");
  return list.scrollHeight - list.clientHeight - list.scrollTop < 4;
}

// Change what the conversation shows without moving what the reader looks at: the first message or
// trace in view stays where it is, and a reader at the end stays at the end.
function keepPlace(change) {
  const list = el("messages"), top = list.getBoundingClientRect().top, atEnd = conversationAtEnd();
  const messages = () => [...list.querySelectorAll(".message:not([hidden])")];
  const items = [...list.querySelectorAll(".message:not([hidden]), .trace-group")]
    .filter((item) => item.offsetHeight && item.getBoundingClientRect().bottom > top);
  const anchor = items[0], before = anchor?.getBoundingClientRect().top;
  const index = messages().indexOf(items.find((item) => item.matches(".message")));
  change();
  if (atEnd) return scrollConversation();
  // A redrawn conversation has new messages in the same order. Where a trace went away, the message
  // after it takes its place.
  const stays = anchor?.isConnected && anchor.offsetHeight, now = stays ? anchor : messages()[index];
  if (!now) return;
  const place = stays || anchor.matches(".message") ? before : Math.max(before, top);
  const moved = now.getBoundingClientRect().top - place;
  if (moved) list.scrollTop += moved;  // Any write ends the scrolling that a finger started.
}

function addMessage(role, text, timestamp, timestampLabel) {
  el("empty").hidden = true;
  const container = document.createElement("article");
  container.className = "message " + role;
  container.setAttribute("aria-label", role === "user" ? "You" : "Братан AI");
  const body = document.createElement("div");
  body.className = "message-body";
  const time = document.createElement("time");
  time.className = "message-time";
  time.hidden = true;
  let source = "";
  function setTimestamp(value, label = "") {
    if (!value) return;
    const date = new Date(value);
    if (Number.isFinite(date.getTime())) {
      container.title = label + date.toLocaleString(undefined, { dateStyle: "full", timeStyle: "long" });
      time.dateTime = date.toISOString();
      time.textContent = date.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
      time.title = container.title;
      time.hidden = false;
    }
  }
  function setText(value) {
    source = value;
    if (role === "assistant") renderMarkdown(body, source);
    else body.textContent = source;
    container.hidden = !source.trim();
  }
  setText(text);
  setTimestamp(timestamp, timestampLabel);
  container.append(body, time);
  el("messages").append(container);
  scrollConversation();
  return { container, setText, setTimestamp, appendText: (delta) => setText(source + delta) };
}

// A trace that grows above its reply while the events come. Without events there is none.
function createDebugTrace(anchor, options) {
  let trace;
  function draw(change) {
    const atEnd = conversationAtEnd();
    try { change(); } catch (error) { console.error(error); }  // It must not stop the reply itself.
    if (atEnd) scrollConversation();
  }
  return {
    append: (frame) => draw(() => {
      if (!trace) {
        trace = BratanTrace.create(options);
        anchor.before(trace.element);
      }
      trace.append(frame);
    }),
    end: () => draw(() => trace?.end()),
  };
}

function describeReceipt(review) {
  const result = review.result;
  const label = [review.name, review.target, result?.outcome ?? review.status].filter(Boolean).join(" · ");
  return label + (result?.reason ? ": " + result.reason : "");
}

function describeChange(change) {
  const label = [change.area, change.name].filter(Boolean).join(" · ");
  return label + " → " + change.target;
}

function batchResult(changes) {
  const counts = changes.filter((item) => ["verified", "already_set", "moving"].includes(item.outcome)).length;
  return counts + " of " + changes.length + " changes acknowledged. " +
    changes.filter((item) => !["verified", "already_set", "moving"].includes(item.outcome))
      .map((item) => describeChange(item) + " (" + (item.reason ??
        (item.outcome === "sent" ? "not confirmed yet" : "unverified")) + ")").join("; ");
}

function addReview(review, target = el("messages")) {
  const card = document.createElement("div");
  card.className = "review";
  card.dataset.reviewId = review.id;
  const summary = document.createElement("div");
  summary.textContent = review.camera
    ? (review.will_enable_camera ? "Turn on " + review.name + " and send one frame to OpenAI?" :
      "Send one frame from " + review.name + " to OpenAI?")
    : review.changes ? "Confirm " + review.changes.length + " " +
      (review.changes.length === 1 ? "change?" : "changes?")
      : "Turn " + review.target + " " + review.name + "?";
  card.append(summary);
  if (review.changes) {
    const list = document.createElement("ul");
    for (const change of review.changes) {
      const item = document.createElement("li");
      item.textContent = describeChange(change);
      list.append(item);
    }
    card.append(list);
  }
  const respond = async (confirm) => {
    confirmButton.disabled = true;
    cancelButton.disabled = true;
    try {
      const response = await (await post("review", { id: review.id, confirm, debug: debugTraces })).json();
      if (response.outcome === "batch") summary.textContent = batchResult(response.changes);
      else if (response.outcome === "camera") {
        renderMarkdown(summary, response.text);
        const trace = createDebugTrace(card);
        for (const frame of response.debug ?? []) trace.append(frame);
        if (activeThreadId) refreshThreads().catch(() => {});  // The description added to its cost.
      } else summary.textContent = {
        declined: "Change declined.",
        verified: review.name + " is " + review.target + ".",
        already_set: review.name + " was already " + review.target + ".",
        unknown: "Home Assistant could not verify the command.",
      }[response.outcome] ?? response.outcome;
    } catch (error) {
      summary.textContent = error.message;
    }
    confirmButton.remove();
    cancelButton.remove();
    if (!card.isConnected) refreshOpenThread().catch(() => {});  // Redrawn meanwhile, so show the result there.
  };
  const confirmButton = makeButton(review.camera ? "Confirm and analyze" : "Confirm change", () => respond(true), true);
  const cancelButton = makeButton("Decline", () => respond(false));
  card.append(confirmButton, cancelButton);
  target.append(card);
  if (target === el("messages")) scrollConversation();
}

async function sendMessage(text) {
  if (!text || !activeThreadId || requestController || workspaceBusy || threadArchived) return;
  const controller = new AbortController();
  requestController = controller;
  syncComposer();
  showStatus("chat", "Waiting for reply…");
  const input = addMessage("user", text, new Date());
  const output = addMessage("assistant", "");
  const debug = debugTraces, trace = createDebugTrace(output.container, { live: true });
  let finalText = "";
  let unsaved = true;
  let completed = false;

  function handleLine(line) {
    if (!line) return;
    const event = JSON.parse(line);
    if (event.type === "delta") {
      finalText += event.value;
      input.setTimestamp(event.created);
      output.setTimestamp(event.response_sent_at);
      output.setText(finalText);
      showStatus("chat");
      scrollConversation();
    } else if (event.type === "debug") {
      trace.append(event.value);
    } else if (event.type === "review") {
      addReview(event.value);
    } else if (event.type === "done") {
      completed = true;
    } else if (event.type === "error") {
      unsaved = Boolean(event.unsaved);
      throw Object.assign(new Error(event.value), { code: event.code });
    }
  }

  try {
    const response = await post("chat", {
      thread_id: activeThreadId, text,
      request_id: Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) =>
        byte.toString(16).padStart(2, "0")).join(""),
      channel: "text", debug,
    }, controller.signal);
    unsaved = false;
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += value;
        const lines = buffer.split("\n");
        buffer = lines.pop();
        lines.forEach(handleLine);
      }
      handleLine(buffer);
    } finally {
      await reader.cancel().catch(() => {});
    }
    if (!completed) throw new Error("The reply ended before it was complete.");
    if (!finalText.trim()) showStatus("chat", "The assistant returned no text.");
  } catch (error) {
    if ((unsaved || error.code === "spending_cap") && !el("message").value) {
      el("message").value = text;
      if (unsaved) {  // The conversation does not have it.
        for (const { container } of [input, output]) container.remove();
        el("empty").hidden = Boolean(el("messages").querySelector(".message"));
      }
    }
    const broken = { AbortError: "Reply stopped.", TypeError: "The reply ended before it was complete." };
    showStatus("chat", broken[error.name] ?? error.message, error.code);
  } finally {
    requestController = undefined;
    trace.end();
    syncComposer();
    refreshStatus().catch(() => {});
    if (activeThreadId) refreshThreads().catch(() => {});
    // The app may have it after all. And the traces may have been switched on during the reply.
    if (unsaved || completed && debugTraces && !debug) refreshOpenThread().catch(() => {});
  }
}

let settingsRequest;
let deviceView = "inventory";
let settingsView = "voice-settings";

const dashboardRoutes = new Map([
  ["chat", ["chat"]],
  ["reminders", ["reminders"]],
  ["memories", ["knowledge"]],
  ["usage", ["spending"]],
  ["devices/inventory", ["home", "inventory"]],
  ["devices/speakers", ["home", "speakers"]],
  ["devices/permissions", ["home", "permissions"]],
  ["settings/voice", ["settings", "voice-settings"]],
  ["settings/models", ["settings", "models"]],
  ["settings/providers", ["settings", "secrets"]],
  ["settings/openai", ["settings", "secrets"]],
  ["settings/secrets", ["settings", "secrets"]],
  ["settings/memories", ["knowledge"]],  // Its address before it became a page.
  ["settings/location", ["settings", "location-settings"]],
  ["settings/prompt-and-tools", ["settings", "advanced-settings"]],
]);

function dashboardUrlWindow() {
  // Home Assistant reloads the ingress iframe with a fresh URL. Keep the route in its
  // address bar when the dashboard is embedded in Home Assistant on the same origin.
  try {
    if (window.frameElement?.ownerDocument.querySelector("home-assistant")) return window.parent;
  } catch {
    // A cross-origin embed can only update its own URL.
  }
  return window;
}

const urlWindow = dashboardUrlWindow();
const dashboardPathname = urlWindow.location.pathname;
let activeRoute;

function restoreDashboardRoute() {
  if (urlWindow.location.pathname !== dashboardPathname) return;
  const path = urlWindow.location.hash.slice(1);
  const chatTarget = /^chat\/([a-f0-9]{32}|trash)$/.exec(path)?.[1];
  const section = path.split("/", 1)[0];
  const defaultPath = section === "devices" ? "devices/inventory" :
    section === "settings" ? "settings/voice" : "chat";
  const routePath = chatTarget || dashboardRoutes.has(path) ? path : defaultPath;
  const route = chatTarget ? ["chat", chatTarget] : dashboardRoutes.get(routePath);
  if (activeRoute === routePath) {
    chatNavigationPending = false;
    return;
  }
  if (route[0] === "chat" && composerBusy() && (workspaceBusy || chatTarget !== activeThreadId)) {
    chatNavigationPending = true;
    return;
  }
  chatNavigationPending = false;
  activeRoute = routePath;
  return showView(...route);
}

function updateDashboardPath(path, historyMethod) {
  if (urlWindow.location.hash === "#" + path) return;
  const url = new URL(urlWindow.location.href);
  url.hash = path;
  urlWindow.history[historyMethod](urlWindow.history.state, "", url);
}

function chatPath() {
  if (activeThreadId) return "chat/" + activeThreadId;
  return viewingTrash ? "chat/trash" : "chat";
}

function recordChatSelection(historyMethod) {
  const path = chatPath();
  updateDashboardPath(path, historyMethod);
  activeRoute = path;
}

function navigateDashboard(view, panel) {
  if (view === "chat") updateDashboardPath(chatPath(), "pushState");
  else {
    const destination = panel ?? ({ home: deviceView, settings: settingsView })[view];
    const [path] = [...dashboardRoutes].find(([, [id, child]]) => id === view && child === destination);
    updateDashboardPath(path, "pushState");
  }
  return restoreDashboardRoute();
}

function startDashboardNavigation() {
  urlWindow.addEventListener("popstate", restoreDashboardRoute);
  urlWindow.addEventListener("hashchange", restoreDashboardRoute);
  return restoreDashboardRoute();
}

// Restore the initial route after every deferred view script has run.
document.addEventListener("DOMContentLoaded", startDashboardNavigation, { once: true });
window.addEventListener("pageshow", startDashboardNavigation);
window.addEventListener("pagehide", () => {
  urlWindow.removeEventListener("popstate", restoreDashboardRoute);
  urlWindow.removeEventListener("hashchange", restoreDashboardRoute);
});

function showPanel(attribute, id) {
  for (const button of document.querySelectorAll("[" + attribute + "]")) {
    const panel = button.getAttribute(attribute);
    el(panel).hidden = panel !== id;
    if (panel === id) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
}

function showDevices(id) {
  deviceView = id;
  showPanel("data-device-view", id);
  if (id !== "speakers") dismissPairing();
  const load = { inventory: loadInventory, permissions: loadPermissions, speakers: loadSatellites }[id];
  return load().catch((error) => showStatus(id, error.message));
}

function showSettings(id) {
  settingsView = id;
  showPanel("data-settings-view", id);
  if (id !== "secrets") closeKeyForm();
  if (id === "advanced-settings" && el("tool-schemas").open) {
    loadKnowledge().catch((error) => showStatus("tools", error.message));
  }
  settingsRequest ??= loadSettings().catch((error) => {
    settingsRequest = undefined;
    showStatus("settings", error.message);
  });
  return settingsRequest;
}

function showView(id, panel) {
  showPanel("data-view", id);
  if (id !== "home") dismissPairing();
  if (id !== "settings") closeKeyForm();
  if (id === "home") return showDevices(panel);
  if (id === "settings") return showSettings(panel);
  if (id === "spending") return loadUsage().catch((error) => showStatus("spending", error.message));
  if (id === "reminders") return loadReminders().catch((error) => showStatus("reminders", error.message));
  if (id === "knowledge") return loadKnowledge().catch((error) => showStatus("knowledge", error.message));
  return openChatRoute(panel);
}

for (const button of document.querySelectorAll("[data-view]")) {
  button.addEventListener("click", () => navigateDashboard(button.dataset.view));
}
for (const [attribute, view] of [["data-device-view", "home"], ["data-settings-view", "settings"]]) {
  for (const button of document.querySelectorAll("[" + attribute + "]")) {
    button.addEventListener("click", () => navigateDashboard(view, button.getAttribute(attribute)));
  }
}

el("chat-usage").addEventListener("click", () => navigateDashboard("spending"));
for (const button of document.querySelectorAll("[data-limit]")) {
  button.addEventListener("click", () => editLimit(button.dataset.limit));
}
el("limit-form").addEventListener("submit", (event) => saveLimit(event));
el("limit-cancel").addEventListener("click", () => el("limit-dialog").close());
el("limit-dialog").addEventListener("cancel", (event) => {
  if (el("limit-cancel").disabled) event.preventDefault();
});

window.addEventListener("click", (event) => {
  for (const menu of document.querySelectorAll(".action-menu[open]")) {
    if (!menu.contains(event.target)) menu.open = false;
  }
});
window.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  for (const menu of document.querySelectorAll(".action-menu[open]")) {
    menu.open = false;
    if (menu.contains(document.activeElement)) menu.querySelector("summary").focus();
  }
});

el("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = el("message").value.trim();
  if (text && !composerBusy()) {
    el("message").value = "";
    sendMessage(text);
  }
});
el("message").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    el("composer").requestSubmit();
  }
});
// After a quiet time, a request would wait a second for new connections: they open as it is written.
let typingTold = -Infinity;
for (const kind of ["focus", "input"]) {
  el("message").addEventListener(kind, () => {
    if (performance.now() - typingTold < 60000) return;
    typingTold = performance.now();
    post("typing", {}).catch(() => {});  // Without it the answer only takes longer.
  });
}
el("debug").addEventListener("click", () => {
  debugTraces = !debugTraces;
  el("debug").setAttribute("aria-pressed", debugTraces);
  keepPlace(() => el("messages").classList.toggle("debug-visible", debugTraces));
  if (debugTraces) refreshOpenThread().catch((error) => showStatus("thread", error.message));
});
el("mic").addEventListener("click", () => {
  if (voiceActive) return endVoice();
  if (configuration?.has_key) return startVoice();
  showStatus("chat", "Add an OpenAI API key in Settings → Providers.");
});
el("stop").addEventListener("click", () => {
  if (voiceReplyPlaying) stopVoiceReply();
  else requestController?.abort();
});
function clearConversation() {
  el("messages").replaceChildren(el("thread-older"), el("empty"));
  el("empty").hidden = false;
  showStatus("chat");
}
function saveSettingsForm(section, settingsBody, afterSave) {
  el(section + "-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = event.submitter;
    button.disabled = true;
    try {
      await post("settings", settingsBody());
      await refreshStatus();
      afterSave?.();
      showStatus(section, "Saved.");
    } catch (error) {
      showStatus(section, error.message);
    } finally {
      button.disabled = false;
    }
  });
}

saveSettingsForm("voice", () => ({
  live_idle_seconds: Number(el("live-idle").value),
  live_pause_ms: Math.round(Number(el("live-pause").value) * 1000),
  live_max_seconds: Number(el("live-max").value) * 60,
  languages: el("languages").value,
  stop_words: el("stop-words").value,
  save_household_voice: el("save-household").checked,
  save_wake_clips: el("save-wake-clips").checked,
}));
saveSettingsForm("model", () => modelSettingsBody(), () => renderModelSettings(configuration.settings));
saveSettingsForm("advanced", () => ({
  text_prompt: el("text-prompt").value,
  parallel_tools: el("parallel-tools").checked,
}));
const searchLocationFields = Object.fromEntries(
  ["location", "city", "region", "country", "landmark", "home_landmark", "home_city", "home_region"].map((field) =>
    [`web_search_${field}`, `web-search-${field.replaceAll("_", "-")}`]),
);
// The saved location settings, as the app stored them (such as an uppercase country code).
function showSearchLocation() {
  for (const [name, id] of Object.entries(searchLocationFields)) el(id).value = configuration.settings[name];
  renderSearchLocation();
}
function renderSearchLocation() {
  const mode = el("web-search-location").value;
  const location = configuration.web_search_location;
  el("web-search-location-fields").hidden = mode === "off";
  el("web-search-home-fields").hidden = mode !== "home";
  el("web-search-manual-fields").hidden = mode !== "manual";
  const preview = el("web-search-location-preview");
  preview.hidden = mode !== configuration.settings.web_search_location;
  const parts = location ? [...new Set([
    location.landmark, location.neighborhood, location.city, location.region, location.country,
  ].filter(Boolean))] : [];
  preview.textContent = parts.length ? `Current search area: ${parts.join(", ")}` :
    location?.has_coordinates ? "Home coordinates are available." : "No location available yet.";
}
el("web-search-location").addEventListener("change", renderSearchLocation);
saveSettingsForm("search-location", () => Object.fromEntries(
  Object.entries(searchLocationFields).map(([name, id]) => [name, el(id).value.trim()]),
), showSearchLocation);
saveSettingsForm("units", () => ({
  temperature_unit: el("temperature-unit").value,
  unit_system: el("unit-system").value,
}));
const keyForms = [];
// Closing a key form forgets what was typed in it. Leaving Settings → Providers closes them all.
function closeKeyForm(names = keyForms) {
  for (const name of names) {
    el(name).value = "";
    el(name + "-form").hidden = true;
  }
}

// Every key uses one form shape: NAME-change opens NAME-form, which saves, cancels or clears.
function keyForm(name, section, label, checking = "", endpoint = name) {
  keyForms.push(name);
  el(name + "-change").addEventListener("click", () => {
    el(name + "-form").hidden = false;
    el(name).focus();
  });
  el(name + "-cancel").addEventListener("click", () => {
    closeKeyForm([name]);
    el(name + "-change").focus();
  });
  el(name + "-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = event.submitter;
    const input = el(name);
    const key = input.value;
    input.value = "";
    if (button) button.disabled = true;
    if (checking) showStatus(section, checking);
    try {
      await post(endpoint, { key });
      closeKeyForm([name]);
      await refreshStatus();
      showStatus(section, label + " saved on this Home Assistant installation.");
    } catch (error) {
      showStatus(section, error.message);
    } finally {
      if (button) button.disabled = false;
    }
  });
  el(name + "-clear").addEventListener("click", async () => {
    try {
      await post(endpoint, { clear: true });
      closeKeyForm([name]);
      await refreshStatus();
      showStatus(section, label + " removed.");
    } catch (error) { showStatus(section, error.message); }
  });
}
keyForm("key", "secrets", "Key");
keyForm("google-maps-key", "secrets", "Google Maps key", "", "maps-key");
saveSettingsForm("maps-settings", () => ({
  maps_llm_verified: el("maps-llm-verified").checked,
}));
// OpenAI checks the Admin key before it is saved: it must read the organization's charges.
keyForm("admin-key", "costs", "Admin key", "Checking the key with OpenAI…");

const priceSync = (button) => button.addEventListener("click", () => syncModelPrices(button));
document.querySelectorAll("[data-price-refresh]").forEach(priceSync);

// The card of an external provider: its key, billing plan and prices.
function addProviderCard(id, { label, use, synced, plan, pricing_url: pricing }) {
  const template = el("provider-card");
  const card = template.content.firstElementChild.cloneNode(true);
  for (const node of card.querySelectorAll("[id], [for]")) {
    if (node.id) node.id = id + node.id;
    if (node.htmlFor) node.htmlFor = id + node.htmlFor;
  }
  template.before(card);
  card.querySelector("h3").textContent = label;
  card.querySelector("p").textContent = use;
  card.querySelector("form label").textContent = "New " + label + " key";
  keyForm(id + "-key", "secrets", label + " key", "Saving the key and reading prices…", "speech-key/" + id);
  const status = el(id + "-price-status").parentNode, link = card.querySelector("a");
  if (synced) {
    const button = status.querySelector("button");
    button.dataset.priceRefresh = id;
    priceSync(button);
    link.parentNode.remove();
  } else {
    status.remove();
    if (pricing) link.href = pricing;
    else link.remove();
  }
  const select = el(id + "-plan");
  if (!plan) return select.parentNode.remove();
  const title = (word) => word[0].toUpperCase() + word.slice(1);
  select.append(...plan.choices.map((name) => option(name, name.split("_").map(title).join("-"))));
  select.addEventListener("change", async () => {
    try {
      await post("settings", { [plan.key]: select.value });
      await refreshStatus();
      showStatus("secrets", "Billing plan saved.");
    } catch (error) {
      select.value = configuration.settings[plan.key];
      showStatus("secrets", error.message);
    }
  });
}
const firstStatus = refreshStatus().catch((error) => showStatus("chat", error.message));
