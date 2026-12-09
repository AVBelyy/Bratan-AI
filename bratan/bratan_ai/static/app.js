"use strict";

const el = (id) => document.getElementById(id);
let configuration;
let activeThreadId = null;
let threadArchived = false;
let workspaceBusy = false;
let homeData = { entities: [], aliases: [] };
let requestController;
let recording;
let voiceBusy = false;
let liveActive = false;
let playbackUrl;
let editedAlias;

function showStatus(section, message = "") {
  el(section + "-status").textContent = message;
}

async function api(path, options = {}) {
  const headers = { "X-Bratan-Request": "1", ...options.headers };
  const response = await fetch("api/" + path, { ...options, headers });
  if (!response.ok) {
    let message;
    try { message = (await response.json()).error; } catch { /* Show generic errors. */ }
    throw new Error(message || "The app could not complete the request.");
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

function money(micros, digits = 2) {
  return "$" + (micros / 1e6).toFixed(digits);
}

function syncComposer() {
  const busy = Boolean(requestController) || voiceBusy || Boolean(recording) || liveActive || workspaceBusy;
  for (const button of document.querySelectorAll(".thread-sidebar button, .thread-sidebar input, #thread-actions button, #thread-older")) {
    button.disabled = busy;
  }
  el("composer").hidden = threadArchived;
  el("send").disabled = busy || !activeThreadId;
  el("stop").hidden = !requestController;
  const voiceMode = el("voice-mode");
  const hasLive = Boolean(configuration?.settings.live_model && !configuration?.demo);
  const hasLocal = Boolean(configuration?.settings.pipeline);
  voiceMode.hidden = !(hasLive && hasLocal);
  voiceMode.disabled = busy;
  el("mic").disabled = !(recording || liveActive) && (busy || !activeThreadId);
  el("mic").textContent = liveActive ? "End Live" : recording ? "Stop recording" : "Record";
  el("mic").title = hasLive && (!hasLocal || voiceMode.value === "live")
    ? "Start an OpenAI Live call" : "Record with the local Assist pipeline";
}

async function refreshStatus() {
  configuration = await (await api("status")).json();
  const { demo, has_key: hasKey, settings, usage } = configuration;
  el("connection").textContent = demo ? "Demo · synthetic devices and voice" :
    "Home Assistant · " + (hasKey ? "OpenAI key configured" : "Add an OpenAI key in Secrets");
  el("model").textContent = demo ? "Demo response engine" : settings.model;
  el("key-panel").hidden = demo;
  el("demo-key-note").hidden = !demo;
  el("live-settings").hidden = demo;
  el("live-prompt-field").hidden = demo;
  el("key-status").textContent = hasKey ? "A key is configured." : "Add your project service-account key.";
  el("key-clear").disabled = !hasKey;
  el("budget").textContent = "Today " + money(usage.daily, 4) + " of " + money(settings.daily) +
    " · This month " + money(usage.monthly, 4) + " of " + money(settings.monthly) + " · UTC";
  el("unsettled").textContent = usage.unsettled
    ? usage.unsettled + " incomplete request(s) still count at their reserved estimate."
    : "Costs are estimated from model usage.";
  const rows = [];
  for (const [days, stats] of Object.entries(usage.trends)) {
    const tr = document.createElement("tr");
    const period = days === "1" ? "24 hours" : days + " days";
    for (const value of [period, stats.input.toLocaleString(), stats.output.toLocaleString(), stats.cache_read.toLocaleString(),
      stats.cache_write.toLocaleString(), stats.voice,
      money(stats.cost, 4)]) {
      const td = document.createElement("td");
      td.textContent = value;
      tr.append(td);
    }
    rows.push(tr);
  }
  el("usage").replaceChildren(...rows);
  const max = Math.max(1, ...Object.values(usage.trends).map((stats) => stats.cost));
  el("usage-chart").replaceChildren(...Object.entries(usage.trends).map(([days, stats]) => {
    const label = document.createElement("label");
    label.className = "usage-bar";
    const meter = document.createElement("meter");
    meter.max = max;
    meter.value = stats.cost;
    label.append(days === "1" ? "24 h" : days + " d", meter, money(stats.cost, 4));
    return label;
  }));
  syncComposer();
}

function option(value, label) {
  const entry = document.createElement("option");
  entry.value = value;
  entry.textContent = label;
  return entry;
}

async function loadSettings() {
  await refreshStatus();
  const settings = configuration.settings;
  el("text-model").replaceChildren(...configuration.models.map((name) => option(name, name)));
  el("text-model").value = settings.model;
  for (const id of ["effort", "deep-effort"]) {
    el(id).replaceChildren(...configuration.efforts.map((effort) => option(effort, effort)));
  }
  el("effort").value = settings.effort;
  el("deep-effort").value = settings.deep_effort;
  el("follow-up").value = settings.follow_up_minutes;
  el("save-household").checked = settings.save_household_voice;
  el("daily").value = (settings.daily / 1e6).toFixed(2);
  el("monthly").value = (settings.monthly / 1e6).toFixed(2);
  el("live-model").value = settings.live_model;
  el("live-idle").value = settings.live_idle_seconds;
  el("live-max").value = settings.live_max_seconds / 60;
  el("text-prompt").value = settings.text_prompt;
  el("live-prompt").value = settings.live_prompt;
  el("parallel-tools").checked = settings.parallel_tools;
  const choices = await (await api("pipelines")).json();
  el("pipeline").replaceChildren(
    option("", "Voice disabled"),
    ...choices.map((pipe) => option(pipe.id, pipe.name + " · " + pipe.language)),
  );
  el("pipeline").value = choices.some((pipe) => pipe.id === settings.pipeline)
    ? settings.pipeline : "";
  el("pipeline-note").textContent = choices.length
    ? "Audio is processed by the selected Home Assistant speech engines."
    : "Set up an Assist pipeline with local Whisper and Piper, then reopen Settings.";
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
    showStatus("home", success);
  } catch (error) {
    showStatus("home", error.message);
  } finally {
    button.disabled = false;
  }
}

function renderAliases() {
  const rows = homeData.aliases.map((alias) => {
    const entity = homeData.entities.find((entry) => entry.identity === alias.identity);
    const entry = makeEntry(alias.label, entity?.name || "Entity unavailable");
    entry.actions.append(makeButton("Edit", () => {
      editedAlias = alias.label;
      el("alias-name").value = alias.label;
      el("alias-target").value = alias.identity;
      el("alias-new").hidden = false;
      el("alias-name").focus();
    }));
    const remove = makeButton("Remove", () => homeMutation(
      "alias", { label: alias.label, delete: true }, remove, "Alias removed.",
    ));
    remove.setAttribute("aria-label", "Remove " + alias.label);
    entry.actions.append(remove);
    return entry.row;
  });
  el("aliases").replaceChildren(...rows);
}

async function loadHome() {
  homeData = await (await api("home")).json();
  renderAliases();
  el("alias-target").replaceChildren(
    option("", "Choose an entity"),
    ...homeData.entities.map((entity) => option(entity.identity, entity.name + " · " + entity.id)),
  );
}

function scrollConversation() {
  el("messages").scrollTop = el("messages").scrollHeight;
}

function addMessage(role, text) {
  el("empty").hidden = true;
  const container = document.createElement("article");
  container.className = "message " + role;
  container.setAttribute("aria-label", role === "user" ? "You" : "Братан AI");
  const body = document.createElement("div");
  let source = "";
  function setText(value) {
    source = value;
    if (role === "assistant") renderMarkdown(body, source);
    else body.textContent = source;
    container.hidden = !source.trim();
  }
  setText(text);
  container.append(body);
  el("messages").append(container);
  scrollConversation();
  return { container, setText, appendText: (delta) => setText(source + delta) };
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
    showStatus("chat", "Set a local voice pipeline in Settings first.");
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
  const deeper = el("deep").checked;
  el("deep").checked = false;
  syncComposer();
  showStatus("chat", "Waiting for reply…");
  addMessage("user", text);
  const output = addMessage("assistant", "");
  const trace = createDebugTrace(output.container);
  let finalText = "";
  let completed = false;

  function handleLine(line) {
    if (!line) return;
    const event = JSON.parse(line);
    if (event.type === "delta") {
      finalText += event.value;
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
      channel: spoken ? "local_voice" : "text", deep: deeper, debug: el("debug").checked,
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

document.querySelectorAll("[data-view]").forEach((button) => {
  button.addEventListener("click", async () => {
    const view = button.dataset.view;
    for (const item of document.querySelectorAll("[data-view]")) {
      if (item === button) item.setAttribute("aria-current", "page");
      else item.removeAttribute("aria-current");
      el(item.dataset.view).hidden = item !== button;
    }
    try {
      if (view === "home") await loadInventory();
      if (view === "settings") await loadSettings();
      if (view === "secrets") await Promise.all([refreshStatus(), loadSatellites()]);
      if (view === "spending") await refreshStatus();
      if (view !== "secrets") dismissPairing();
      if (view === "knowledge") await loadKnowledge();
      if (view === "chat" && !activeThreadId) await initializeThreads();
    } catch (error) { showStatus(view, error.message); }
  });
});

el("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = el("message").value.trim();
  if (text && !requestController && !voiceBusy && !liveActive && !recording) {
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
el("voice-mode").addEventListener("change", syncComposer);
el("debug").addEventListener("change", () => {
  el("messages").classList.toggle("debug-visible", el("debug").checked);
});
el("mic").addEventListener("click", () => {
  if (liveActive) return stopLive();
  if (recording) return endRecording();
  const { settings, demo } = configuration ?? {};
  if (settings?.live_model && !demo && (!settings.pipeline || el("voice-mode").value === "live")) {
    return startLive();
  }
  if (settings?.pipeline) return beginRecording();
  showStatus("chat", "Choose OpenAI Live or a local Assist pipeline in Models.");
});
el("stop").addEventListener("click", () => requestController?.abort());
function clearConversation() {
  el("playback").pause();
  el("playback").hidden = true;
  el("messages").replaceChildren(el("empty"));
  el("empty").hidden = false;
  showStatus("chat");
}
el("alias-new").addEventListener("click", () => {
  editedAlias = undefined;
  el("alias-form").reset();
  el("alias-new").hidden = true;
});
el("alias-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const submit = event.submitter;
  submit.disabled = true;
  try {
    await post("alias", {
      label: el("alias-name").value, identity: el("alias-target").value,
      previous: editedAlias,
    });
    el("alias-new").click();
    await loadHome();
    showStatus("home", "Alias saved.");
  } catch (error) { showStatus("home", error.message); }
  finally { submit.disabled = false; }
});
el("settings-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    await post("settings", {
      pipeline: el("pipeline").value, daily: el("daily").value, monthly: el("monthly").value,
      live_model: el("live-model").value, model: el("text-model").value,
      live_idle_seconds: Number(el("live-idle").value),
      live_max_seconds: Number(el("live-max").value) * 60,
      effort: el("effort").value, deep_effort: el("deep-effort").value,
      follow_up_minutes: Number(el("follow-up").value),
      save_household_voice: el("save-household").checked,
      text_prompt: el("text-prompt").value, live_prompt: el("live-prompt").value,
      parallel_tools: el("parallel-tools").checked,
    });
    await refreshStatus();
    showStatus("settings", "Settings saved.");
  } catch (error) { showStatus("settings", error.message); }
});
el("key-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = el("key");
  const key = input.value;
  input.value = "";
  try {
    await post("key", { key });
    await refreshStatus();
    showStatus("secrets", "Key saved on this Home Assistant installation.");
  } catch (error) { showStatus("secrets", error.message); }
});
el("key-clear").addEventListener("click", async () => {
  try {
    await post("key", { clear: true });
    await refreshStatus();
    showStatus("secrets", "Key removed.");
  } catch (error) { showStatus("secrets", error.message); }
});

syncComposer();
refreshStatus().catch((error) => showStatus("chat", error.message));
