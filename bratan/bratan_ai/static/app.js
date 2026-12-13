"use strict";

const el = (id) => document.getElementById(id);
const modelFields = {
  model: "text-model",
  live_stt_model: "live-stt-model",
  upload_stt_model: "upload-stt-model",
  tts_model: "tts-model",
  live_tts_model: "live-tts-model",
};
let configuration;
let activeThreadId = null;
let threadArchived = false;
let viewingTrash = false;
let workspaceBusy = false;
let chatNavigationPending = false;
let homeData = { entities: [] };
let requestController;
let recording;
let voiceBusy = false;
let voiceActive = false;
let voiceReplyPlaying = false;
let playbackUrl;

function showStatus(section, message = "") {
  el(section + "-status").textContent = message;
  if (section === "chat") el("chat-usage").hidden = !isSpendingCap(message);
}

function isSpendingCap(message) {
  return /^The (daily|monthly) OpenAI spending cap was reached\.$/.test(message ?? "");
}

async function api(path, options = {}) {
  const headers = { "X-Bratan-Request": "1", ...options.headers };
  const response = await fetch("api/" + path, { ...options, headers });
  if (!response.ok) {
    let message;
    try { message = (await response.json()).error; } catch { /* Show generic errors. */ }
    throw Object.assign(new Error(message || "The app could not complete the request."), { status: response.status });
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
  return Boolean(requestController || voiceBusy || recording || voiceActive || workspaceBusy);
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
  el("mic").disabled = !(recording || voiceActive) && (busy || !activeThreadId);
  const idleLabel = configuration?.demo ? "Record" : "Start voice";
  el("mic").textContent = voiceActive ? "End voice" : recording ? "Stop recording" : idleLabel;
  if (!busy && chatNavigationPending) {
    chatNavigationPending = false;
    queueMicrotask(restoreDashboardRoute);
  }
}

async function refreshStatus() {
  configuration = await (await api("status")).json();
  const { demo, has_key: hasKey } = configuration;
  el("connection").textContent = demo ? "Demo mode" : "Add a key in Settings → OpenAI";
  el("connection").hidden = !demo && hasKey;
  el("key-panel").hidden = demo;
  el("demo-key-note").hidden = !demo;
  el("key-status").textContent = hasKey ? "API key configured." : "Add your project service-account key.";
  el("key-change").textContent = hasKey ? "Change key" : "Add key";
  el("key-clear").hidden = !hasKey;
  syncComposer();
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
  for (const [name, id] of Object.entries(modelFields)) el(id).value = settings[name];
  el("effort").replaceChildren(...configuration.efforts.map((effort) =>
    option(effort, effort === "default" ? "Provider default" : effort)));
  el("effort").value = settings.effort;
  el("save-household").checked = settings.save_household_voice;
  el("live-idle").value = settings.live_idle_seconds;
  el("live-pause").value = settings.live_pause_ms / 1000;
  el("reply-voice").value = settings.reply_voice;
  el("live-max").value = settings.live_max_seconds / 60;
  el("languages").value = settings.languages.join(", ");
  el("stop-words").value = settings.stop_words.join(", ");
  el("text-prompt").value = settings.text_prompt;
  el("parallel-tools").checked = settings.parallel_tools;
  for (const button of document.querySelectorAll("#voice-form [type=submit], #model-form [type=submit], #advanced-form [type=submit]")) {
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

function createDebugTrace(anchor, target = el("messages")) {
  let trace;
  return { append(frame) {
    if (!trace) {
      trace = BratanDebug.create();
      if (anchor) anchor.before(trace.element);
      else target.append(trace.element);
    }
    trace.append(frame);
  } };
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
  return counts + " of " + changes.length + " devices acknowledged. " +
    changes.filter((item) => !["verified", "already_set", "moving"].includes(item.outcome))
      .map((item) => describeChange(item) + " (" + (item.reason ?? "unverified") + ")").join("; ");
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
      const response = await (await post("review", { id: review.id, confirm, debug: el("debug").checked })).json();
      if (response.outcome === "batch") summary.textContent = batchResult(response.changes);
      else if (response.outcome === "camera") {
        renderMarkdown(summary, response.text);
        const trace = createDebugTrace(card);
        for (const frame of response.debug ?? []) trace.append(frame);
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
  };
  const confirmButton = makeButton(review.camera ? "Confirm and analyze" : "Confirm change", () => respond(true), true);
  const cancelButton = makeButton("Decline", () => respond(false));
  card.append(confirmButton, cancelButton);
  target.append(card);
  if (target === el("messages")) scrollConversation();
}

async function playSpeech(text) {
  if (!configuration?.settings.pipeline) {
    showStatus("chat", "Local reply playback is unavailable.");
    return;
  }
  try {
    showStatus("chat", "Preparing spoken reply…");
    const response = await post("speak", { text });
    const player = el("playback");
    if (playbackUrl) URL.revokeObjectURL(playbackUrl);
    playbackUrl = URL.createObjectURL(await response.blob());
    player.src = playbackUrl;
    player.hidden = false;
    try { await player.play(); }
    catch { showStatus("chat", "Press Play to hear the reply."); return; }
    showStatus("chat");
  } catch (error) {
    showStatus("chat", error.message);
  }
}

async function sendMessage(text, spoken = false) {
  if (!text || !activeThreadId || requestController || workspaceBusy || threadArchived) return;
  const controller = new AbortController();
  requestController = controller;
  syncComposer();
  showStatus("chat", "Waiting for reply…");
  const input = addMessage("user", text, new Date());
  const output = addMessage("assistant", "");
  const trace = createDebugTrace(output.container);
  let finalText = "";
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
      throw new Error(event.value);
    }
  }

  try {
    const response = await post("chat", {
      thread_id: activeThreadId, text,
      request_id: Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) =>
        byte.toString(16).padStart(2, "0")).join(""),
      channel: spoken ? "local_voice" : "text", debug: el("debug").checked,
    }, controller.signal);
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
    if (finalText.trim()) {
      if (configuration?.settings.pipeline) {
        output.container.append(makeButton("Play reply", () => playSpeech(finalText)));
        if (spoken) await playSpeech(finalText);
      }
    } else {
      showStatus("chat", "The assistant returned no text.");
    }
  } catch (error) {
    if (!spoken && isSpendingCap(error.message) && !el("message").value) el("message").value = text;
    showStatus("chat", error.name === "AbortError" ? "Reply stopped." : error.message);
  } finally {
    requestController = undefined;
    syncComposer();
    refreshStatus().catch(() => {});
    if (activeThreadId) refreshThreads().catch(() => {});
  }
}

async function endRecording() {
  if (!recording) return;
  const session = recording;
  recording = undefined;
  voiceBusy = true;
  clearTimeout(session.timer);
  session.stream.getTracks().forEach((track) => track.stop());
  session.node.disconnect();
  el("mic").textContent = "Record";
  syncComposer();
  try {
    await session.context.close();
    showStatus("chat", "Transcribing locally…");
    const response = await api("transcribe", {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Bratan-Sample-Rate": String(session.rate),
      },
      body: new Blob(session.chunks, { type: "application/octet-stream" }),
    });
    const result = await response.json();
    await sendMessage(result.text, true);
  } catch (error) {
    showStatus("chat", error.message);
  } finally {
    voiceBusy = false;
    syncComposer();
  }
}

async function beginRecording() {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    showStatus("chat", "Open Home Assistant over HTTPS to use your microphone.");
    return;
  }
  voiceBusy = true;
  syncComposer();
  let stream;
  let context;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    const Audio = window.AudioContext || window.webkitAudioContext;
    try { context = new Audio({ sampleRate: 16000 }); }
    catch { context = new Audio(); }
    await context.resume();
    await context.audioWorklet.addModule("static/recorder.js");
    const node = new AudioWorkletNode(context, "bratan-recorder", {
      channelCount: 1, channelCountMode: "explicit", numberOfOutputs: 0,
    });
    const session = { stream, context, node, rate: context.sampleRate, chunks: [] };
    node.port.onmessage = (event) => {
      if (recording === session) session.chunks.push(event.data);
    };
    context.createMediaStreamSource(stream).connect(node);
    recording = session;
    session.timer = setTimeout(endRecording, 12000);
    el("mic").textContent = "Stop recording";
    showStatus("chat", "Recording…");
  } catch (error) {
    stream?.getTracks().forEach((track) => track.stop());
    await context?.close().catch(() => {});
    showStatus("chat", error.name === "NotAllowedError"
      ? "Microphone access was denied. Check this site's browser permissions."
      : "The microphone could not start.");
  } finally {
    voiceBusy = false;
    syncComposer();
  }
}

let settingsRequest;
let deviceView = "inventory";
let settingsView = "voice-settings";

const dashboardRoutes = new Map([
  ["chat", ["chat"]],
  ["reminders", ["reminders"]],
  ["usage", ["spending"]],
  ["devices/inventory", ["home", "inventory"]],
  ["devices/speakers", ["home", "speakers"]],
  ["devices/permissions", ["home", "permissions"]],
  ["settings/voice", ["settings", "voice-settings"]],
  ["settings/openai", ["settings", "secrets"]],
  ["settings/memories", ["settings", "knowledge"]],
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
  if (id === "knowledge") return loadKnowledge().catch((error) => showStatus("knowledge", error.message));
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
el("debug").addEventListener("change", () => {
  const enabled = el("debug").checked;
  el("messages").classList.toggle("debug-visible", enabled);
  if (enabled) refreshOpenThread().catch((error) => showStatus("thread", error.message));
});
el("mic").addEventListener("click", () => {
  if (voiceActive) return endVoice();
  if (recording) return endRecording();
  if (configuration?.demo) return beginRecording();
  if (configuration?.has_key) return startVoice();
  showStatus("chat", "Add an OpenAI API key in Settings → OpenAI.");
});
el("stop").addEventListener("click", () => {
  if (voiceReplyPlaying) stopVoiceReply();
  else requestController?.abort();
});
function clearConversation() {
  el("playback").pause();
  el("playback").hidden = true;
  el("messages").replaceChildren(el("thread-older"), el("empty"));
  el("empty").hidden = false;
  showStatus("chat");
}
function saveSettingsForm(section, settingsBody) {
  el(section + "-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = event.submitter;
    button.disabled = true;
    try {
      await post("settings", settingsBody());
      await refreshStatus();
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
}));
saveSettingsForm("model", () => ({
  ...Object.fromEntries(Object.entries(modelFields).map(([name, id]) => [name, el(id).value.trim()])),
  effort: el("effort").value,
  reply_voice: el("reply-voice").value.trim(),
}));
saveSettingsForm("advanced", () => ({
  text_prompt: el("text-prompt").value,
  parallel_tools: el("parallel-tools").checked,
}));
function closeKeyForm() {
  el("key").value = "";
  el("key-form").hidden = true;
}

el("key-change").addEventListener("click", () => {
  el("key-form").hidden = false;
  el("key").focus();
});
el("key-cancel").addEventListener("click", () => {
  closeKeyForm();
  el("key-change").focus();
});
el("key-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = el("key");
  const key = input.value;
  input.value = "";
  try {
    await post("key", { key });
    closeKeyForm();
    await refreshStatus();
    showStatus("secrets", "Key saved on this Home Assistant installation.");
  } catch (error) { showStatus("secrets", error.message); }
});
el("key-clear").addEventListener("click", async () => {
  try {
    await post("key", { clear: true });
    closeKeyForm();
    await refreshStatus();
    showStatus("secrets", "Key removed.");
  } catch (error) { showStatus("secrets", error.message); }
});

refreshStatus().catch((error) => showStatus("chat", error.message));
