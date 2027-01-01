"use strict";

let threadData;
let inventoryData = { discovered: [], overrides: [] };
let editedMemory;
let inventoryLimit = 24;
let controlRules = [];
let defaultTargets = {};
let controlCandidates = [];
let controlTypes = [];
const CONTROL_MODES = [["allow", "Run immediately"], ["consent", "Accept explicit consent in chat or voice"],
  ["confirm", "Require a button in Chat"], ["block", "Block"]];

function relativeTime(value, now = new Date()) {
  const date = new Date(value);
  if (!Number.isFinite(date.getTime())) return "";
  const seconds = Math.max(0, Math.floor((now - date) / 1000));
  if (seconds < 10) return "now";
  if (seconds < 60) return "<1m";
  if (seconds < 3600) return Math.floor(seconds / 60) + "m";
  if (seconds < 86400) return Math.floor(seconds / 3600) + "h";
  const days = Math.floor(seconds / 86400);
  if (days === 1) return "yesterday";
  if (days < 7) return days + "d";
  if (days < 30) return Math.floor(days / 7) + "w";
  if (days < 365) return Math.floor(days / 30) + "mo";
  return Math.floor(days / 365) + "y";
}

function updateThreadTimes() {
  for (const time of document.querySelectorAll("#thread-list time")) {
    time.textContent = relativeTime(time.dateTime);
  }
}
setInterval(updateThreadTimes, 30_000);

function paragraph(text) {
  const node = document.createElement("p");
  node.textContent = text;
  return node;
}

async function threadAction(action, historyMethod) {
  if (composerBusy()) return;
  const address = urlWindow.location.href;
  workspaceBusy = true;
  syncComposer();
  try {
    const status = await action();
    if (historyMethod && !chatNavigationPending && address === urlWindow.location.href && !el("chat").hidden) {
      recordChatSelection(historyMethod);
    }
    showStatus("thread", status);
  } catch (error) {
    showStatus("thread", error.message);
  } finally {
    workspaceBusy = false;
    syncComposer();
  }
}

function threadSource(thread) {
  if (thread.owner === "household") return "Home speaker";
  if (["voice", "local_voice"].includes(thread.last_channel)) return "Browser voice";
  return { text: "Text chat", promise: "Promise" }[thread.last_channel] ?? "";
}

// What a conversation has spent so far, in cents, with its breakdown on hover. The total leaves
// out amounts still reserved for calls that have not reported their usage; the breakdown shows them.
// While OpenAI has not priced some of its calls, the total is what it has spent at least.
// Returns the breakdown as [label, amount] rows.
function showThreadCost(node, thread) {
  const lines = spendingLines(thread?.spending);
  const spent = lines.reduce((total, { amount, reserved }) => reserved ? total : total + amount, 0);
  const waiting = lines.some(({ pending }) => pending);
  node.hidden = !lines.length;
  node.textContent = !lines.length ? "" : !waiting ? formatCents(spent) :
    spent ? "≥" + formatCents(spent) : "…";
  const details = lines.map(({ label, amount, pending }) => pending ? [label] : [label, formatCents(amount)]);
  const models = Object.entries(thread?.spending_models ?? {}).filter(([, amount]) => amount)
    .sort((a, b) => b[1] - a[1]);
  if (models.length) {
    details.push([""], ["By model"], ...models.map(([model, amount]) => [model, formatCents(amount)]));
  }
  if (lines.length && thread.spending_since) {
    details.push(["Turns before " + new Date(thread.spending_since)
      .toLocaleDateString(undefined, { dateStyle: "medium" }) + " are not counted."]);
  }
  node.title = details.map((row) => row.join(" ")).join("\n");
  return details;
}

// The open conversation's cost: a press shows the same breakdown, for screens without hover.
function showOpenThreadCost(thread) {
  const rows = showThreadCost(el("thread-cost"), thread).map((cells) => {
    const row = document.createElement("div");
    row.replaceChildren(...cells.map((text) => {
      const cell = document.createElement("span");
      cell.textContent = text;
      return cell;
    }));
    return row;
  });
  el("thread-cost-details").replaceChildren(...rows);
  if (!rows.length) setCostDetailsOpen(false);
}

function setCostDetailsOpen(open) {
  el("thread-cost-details").hidden = !open;
  el("thread-cost").setAttribute("aria-expanded", String(open));
}

let threadListSignature;
let historyRequest = 0;
async function refreshThreads() {
  const archived = viewingTrash;
  const request = ++historyRequest;
  const rows = await (await api(archived ? "threads?archived=1" : "threads")).json();
  if (request !== historyRequest || archived !== viewingTrash) return;
  const signature = JSON.stringify([archived, activeThreadId, rows]);
  if (signature === threadListSignature) return rows;
  threadListSignature = signature;

  const buttons = rows.map((thread) => {
    const button = makeButton(thread.title, () => threadAction(async () => {
      await openThread(thread.id);
      setHistoryOpen(false);
    }, "pushState"));
    const title = document.createElement("span");
    title.className = "thread-label";
    title.textContent = thread.title;
    const time = document.createElement("time");
    time.dateTime = thread.updated;
    time.textContent = relativeTime(thread.updated);
    time.title = new Date(thread.updated).toLocaleString(undefined, { dateStyle: "full", timeStyle: "long" });
    // One line under the title, as under the open conversation's title: "Home speaker · 0.5¢".
    const source = document.createElement("span");
    source.className = "thread-source";
    source.textContent = threadSource(thread);
    const cost = document.createElement("span");
    cost.className = "thread-cost";
    showThreadCost(cost, thread);
    const meta = document.createElement("small");
    meta.className = "thread-meta";
    meta.replaceChildren(source, cost);
    button.replaceChildren(title, time, meta);
    if (thread.id === activeThreadId) button.setAttribute("aria-current", "true");
    return button;
  });
  el("thread-heading").textContent = archived ? "Trash" : "Recent chats";
  el("thread-archived").textContent = archived ? "Back to recent chats" : "Trash";
  el("thread-list").replaceChildren(...(buttons.length ? buttons : [paragraph(archived ? "Trash is empty." : "No chats yet.")]));
  const current = rows.find((thread) => thread.id === activeThreadId);
  if (current) {
    el("thread-title").textContent = current.title;
    el("thread-source").textContent = threadSource(current);
    showOpenThreadCost(current);
  }
  syncComposer();
  return rows;
}

function setHistoryOpen(open) {
  el("chat-layout").classList.toggle("history-open", open);
}

function renderThread() {
  clearConversation();
  const thread = threadData?.thread;
  el("thread-title").textContent = thread?.title ?? (viewingTrash ? "Trash" : "New conversation");
  el("thread-source").textContent = thread ? threadSource(thread) : "";
  showOpenThreadCost(thread);
  el("thread-older").hidden = !threadData?.before;
  el("thread-archive").hidden = !thread || threadArchived;
  el("empty").textContent = !thread && viewingTrash ? "Trash is empty." : "Ask about your home.";
  for (const turn of threadData?.turns ?? []) {
    const asked = addMessage("user", turn.user_text, turn.created).container;
    if (turn.channel === "promise") {  // Братан wrote it, for this moment.
      asked.setAttribute("aria-label", "Promise");
      asked.querySelector(".message-time").prepend("Promise · ");
    }
    el("messages").append(traceSlot(turn));
    if (turn.response) {
      if (turn.response_sent_at) addMessage("assistant", turn.response, turn.response_sent_at);
      else addMessage("assistant", turn.response, turn.created, "Turn started · ");
    }
    if (turn.status === "interrupted") addMessage("assistant", "Reply interrupted.");
  }
  for (const review of [...(threadData?.reviews ?? [])].reverse()) {
    if (review.status === "pending") addReview(review);
    else {
      const result = review.result;
      const line = document.createElement("div");
      if (result?.outcome === "camera") renderMarkdown(line, result.text);
      else line.textContent = result?.outcome === "batch" ? batchResult(result.changes) :
        describeReceipt(review);
      line.className = "receipt";
      el("messages").append(line);
    }
  }
  syncComposer();
  showSavedTraces();
}

// The open conversation's traces. A redrawn conversation gets the same bubbles back, so what the
// reader opened stays open. A turn that still goes on gets new ones as it grows.
const savedTraces = new Map();
const traceKey = (turn) => [turn.id, turn.status, turn.debug_events].join();

// The place of a turn's trace, between its two messages.
function traceSlot(turn) {
  const slot = document.createElement("div"), known = savedTraces.get(traceKey(turn));
  slot.className = "trace-slot";
  slot.turn = turn;
  if (known) slot.append(known);
  return slot;
}

async function savedTrace(threadId, turn) {
  let missing = "No trace saved";
  if (turn.debug_events) {
    try {
      const events = await (await api("threads/" + threadId + "/trace/" + turn.id)).json();
      const live = turn.status === "running";
      const trace = BratanTrace.create({ live, spoken: live && turn.channel === "voice" });
      for (const event of events) trace.append(event);
      savedTraces.set(traceKey(turn), trace.element);
      return trace.element;
    } catch (error) { missing = error.message; }
  }
  const note = paragraph(missing);
  note.className = turn.debug_events ? "trace-none retry" : "trace-none";
  return note;
}

// Fill the empty places all at once, so the conversation moves once.
async function showSavedTraces() {
  if (!debugTraces) return;
  const slots = [...document.querySelectorAll(".trace-slot:empty, .trace-slot:has(> .retry)")];
  const traces = await Promise.all(slots.map(({ turn }) => savedTrace(activeThreadId, turn)));
  if (slots[0]?.isConnected) keepPlace(() => slots.forEach((slot, index) => slot.replaceChildren(traces[index])));
}

async function openThread(id) {
  threadData = await (await api("threads/" + id)).json();
  if (id !== activeThreadId) savedTraces.clear();
  activeThreadId = id;
  threadArchived = Boolean(threadData.thread.archived);
  viewingTrash = threadArchived;
  renderThread();
  await refreshThreads();
}

async function refreshOpenThread() {
  const id = activeThreadId;
  if (!id) return;
  if (composerBusy()) return showSavedTraces();
  const latest = await (await api("threads/" + id)).json();
  if (id !== activeThreadId || composerBusy()) return;
  const turns = new Map([...(threadData?.turns ?? []), ...latest.turns].map((turn) => [turn.id, turn]));
  const next = { ...latest, before: threadData?.before ?? latest.before, turns: [...turns.values()] };
  if (JSON.stringify(next) === JSON.stringify(threadData)) return showSavedTraces();
  threadData = next;
  keepPlace(renderThread);
}

async function refreshVisibleHistory() {
  const rows = await refreshThreads();
  const active = rows?.find((row) => row.id === activeThreadId);
  if (!active) return;
  // A turn that was read while it ran gets its reply later, and a speaker's turn then its timing.
  const running = threadData?.turns.at(-1)?.status === "running";
  const fromSpeaker = active.owner === "household" && active.last_channel === "voice";
  const changed = active.updated !== threadData?.thread.updated;
  if (running || fromSpeaker && debugTraces || changed && (fromSpeaker || active.last_channel === "promise")) {
    await refreshOpenThread();
  }
}

async function createThread(focusComposer = false) {
  const thread = await (await post("threads", {})).json();
  viewingTrash = false;
  await openThread(thread.id);
  setHistoryOpen(false);
  if (focusComposer) el("message").focus({ preventScroll: true });
}

function openChatRoute(target) {
  const trash = target === "trash";
  const id = trash ? undefined : target;
  if (activeThreadId && (id ? id === activeThreadId : viewingTrash === trash)) {
    if (!id) recordChatSelection("replaceState");
    if (!composerBusy()) return refreshVisibleHistory().catch((error) => showStatus("thread", error.message));
    return;
  }
  return threadAction(async () => {
    let message;
    if (id) {
      try {
        await openThread(id);
        return;
      } catch (error) {
        if (error.status !== 404) throw error;
        message = error.message;
      }
    }
    viewingTrash = trash;
    await openHistoryList();
    return message;
  }, "replaceState");
}

async function openHistoryList() {
  const rows = await refreshThreads();
  if (rows?.length) await openThread(rows[0].id);
  else {
    activeThreadId = null;
    threadData = null;
    threadArchived = false;
    if (viewingTrash) renderThread();
    else await createThread();
  }
}

el("history-open").addEventListener("click", () => {
  setHistoryOpen(true);
  el("history-close").focus();
});
el("history-close").addEventListener("click", () => {
  setHistoryOpen(false);
  el("history-open").focus();
});
el("thread-new").addEventListener("click", () => threadAction(() => createThread(true), "pushState"));
el("thread-archived").addEventListener("click", () => threadAction(async () => {
  viewingTrash = !viewingTrash;
  await openHistoryList();
}, "pushState"));
el("thread-cost").addEventListener("click", () => setCostDetailsOpen(el("thread-cost-details").hidden));
document.addEventListener("pointerdown", ({ target }) => {
  if (!el("thread-cost-details").hidden && !target.closest?.("#thread-cost, #thread-cost-details")) setCostDetailsOpen(false);
});
document.addEventListener("keydown", (event) => { if (event.key === "Escape") setCostDetailsOpen(false); });
holdToRun(el("thread-archive"), el("thread-archive-hint"), () => threadAction(async () => {
  await post("threads/" + activeThreadId, { operation: "delete" });
  threadData = null;
  activeThreadId = null;
  await openHistoryList();
}, "replaceState"));
el("thread-restore").addEventListener("click", () => threadAction(async () => {
  await post("threads/" + activeThreadId, { operation: "restore" });
  viewingTrash = false;
  await openThread(activeThreadId);
}));
el("thread-older").addEventListener("click", () => threadAction(async () => {
  const [earlier, latest] = await Promise.all([
    api("threads/" + activeThreadId + "?before=" + threadData.before).then((response) => response.json()),
    api("threads/" + activeThreadId).then((response) => response.json()),
  ]);
  const turns = new Map([...earlier.turns, ...threadData.turns, ...latest.turns]
    .map((turn) => [turn.id, turn]));
  threadData = { ...latest, before: earlier.before, turns: [...turns.values()] };
  renderThread();
  el("messages").scrollTop = 0;
}));

function editField(parent, id, title, value, limit) {
  const label = document.createElement("label");
  const field = document.createElement(limit > 150 ? "textarea" : "input");
  label.htmlFor = field.id = id;
  label.textContent = title;
  field.value = value ?? "";
  field.maxLength = limit;
  parent.append(label, field);
  return field;
}

function renderInventory() {
  const filter = el("inventory-filter").value.trim().toLocaleLowerCase();
  const overrides = new Map(inventoryData.overrides.map((entry) => [entry.identity, entry]));
  const present = new Set(inventoryData.discovered.map((entry) => entry.identity));
  const scope = el("inventory-scope").value;
  const room = el("inventory-room").value;
  const live = new Map(homeData.entities.map((entry) => [entry.identity, entry]));
  const profiled = new Set(inventoryData.profile.flatMap((entry) => [...entry.entities, entry.power]));
  const relevant = (entry) => (profiled.has(entry.identity) || entry.dashboard?.length ||
    (live.get(entry.identity)?.writable && entry.area)) && entry.enabled && !entry.hidden;
  const rows = [...inventoryData.discovered, ...inventoryData.overrides
    .filter((entry) => !present.has(entry.identity))
    .map((entry) => ({ identity: entry.identity, label: "Removed from Home Assistant" }))];
  const matches = rows.filter((item) => {
    const override = overrides.get(item.identity);
    if (scope === "edited" && !override) return false;
    if (room && room !== (override?.area || item.area || "__unassigned__")) return false;
    if (scope === "main" && !filter && !room && !relevant(item) && !override) return false;
    return [item.label, item.entity_id, item.area, item.device, item.integration,
      item.device_class, override?.label, override?.area, override?.note, ...(item.aliases ?? [])]
      .join(" ").toLocaleLowerCase().includes(filter);
  }).sort((left, right) => {
    if (scope === "main" && Boolean(relevant(left)) !== Boolean(relevant(right))) return relevant(left) ? -1 : 1;
    return (left.area ?? "").localeCompare(right.area ?? "") || left.label.localeCompare(right.label);
  });
  const count = matches.length;
  el("inventory-summary").textContent = count + (count === 1 ? " result" : " results");
  const items = matches.slice(0, inventoryLimit).map((item, index) => {
    const current = overrides.get(item.identity);
    const row = document.createElement("details");
    const summary = document.createElement("summary");
    const metadata = document.createElement("small");
    const name = document.createElement("strong");
    const main = document.createElement("span");
    name.textContent = current?.label || item.label;
    metadata.textContent = [current?.area || item.area || "No room",
      item.device_class?.replaceAll("_", " ") || item.entity_id?.split(".")[0].replaceAll("_", " ")]
      .filter(Boolean).join(" · ");
    main.append(name, metadata);
    summary.append(main);
    const currentState = live.get(item.identity);
    if (currentState) {
      const value = document.createElement("span");
      value.className = "inventory-value";
      value.textContent = [currentState.state, currentState.unit].filter(Boolean).join(" ");
      summary.append(value);
    }
    row.append(summary);
    const technical = [item.entity_id, item.device, item.integration].filter(Boolean).join(" · ");
    if (technical) {
      const note = paragraph(technical);
      note.className = "muted";
      row.append(note);
    }
    if (item.entity_id) {
      const form = document.createElement("form");
      const label = editField(form, "inventory-label-" + index, "Name override for Братан", current?.label, 120);
      const area = editField(form, "inventory-area-" + index, "Room override for Братан", current?.area, 80);
      const note = editField(form, "inventory-note-" + index, "Notes for entity matching", current?.note, 1000);
      let power;
      if (item.entity_id.startsWith("camera.")) {
        const powerLabel = document.createElement("label");
        power = document.createElement("select");
        power.id = "inventory-power-" + index;
        powerLabel.htmlFor = power.id;
        powerLabel.textContent = "Camera power control";
        const candidates = homeData.entities.filter((entry) => entry.id.startsWith("switch.") &&
          entry.writable && entry.actions.some(([state]) => state === "on") && !entry.members.length);
        power.replaceChildren(option("", "Same-device discovery only"),
          ...candidates.map((entry) => option(entry.identity, entry.name + " · " + entry.id)));
        if (current?.camera_power && !candidates.some((entry) => entry.identity === current.camera_power)) {
          power.append(option(current.camera_power, "Saved switch unavailable · choose a replacement"));
        }
        power.value = current?.camera_power ?? "";
        form.append(powerLabel, power);
      }
      const save = document.createElement("button");
      save.className = "primary";
      save.textContent = "Save override";
      form.append(paragraph("Home Assistant name and room · " + item.label + " · " + (item.area || "No room")));
      form.append(save);
      form.addEventListener("submit", (event) => {
        event.preventDefault();
        homeMutation("inventory", { identity: item.identity, label: label.value, area: area.value,
          note: note.value, ...(power ? { camera_power: power.value } : {}) }, save, "Inventory override saved.", loadInventory);
      });
      row.append(form);
    }
    if (current) {
      const reset = makeButton("Clear override", () => homeMutation(
        "inventory", { identity: item.identity, reset: true }, reset, "Override cleared.", loadInventory,
      ));
      row.append(reset);
    }
    return row;
  });
  el("inventory-list").replaceChildren(...(items.length ? items : [paragraph("No matching inventory entries.")]));
  el("inventory-more").hidden = matches.length <= inventoryLimit;
}

async function loadInventory() {
  showStatus("inventory", "Loading devices…");
  await loadHome();
  inventoryData = await (await api("inventory")).json();
  const overrides = new Map(inventoryData.overrides.map((entry) => [entry.identity, entry]));
  const roomFilter = el("inventory-room");
  const selected = roomFilter.value;
  const rooms = [...new Set(inventoryData.discovered.map((item) => overrides.get(item.identity)?.area || item.area)
    .filter(Boolean))].sort((a, b) => a.localeCompare(b));
  roomFilter.replaceChildren(option("", "All rooms"), ...rooms.map((room) => option(room, room)),
    option("__unassigned__", "No room"));
  roomFilter.value = rooms.includes(selected) || selected === "__unassigned__" ? selected : "";
  renderInventory();
  showStatus("inventory");
}

async function loadPermissions() {
  showStatus("permissions", "Loading permissions…");
  const [controls] = await Promise.all([
    api("control-permissions").then((response) => response.json()),
    loadHome(),
  ]);
  controlRules = controls.rules;
  defaultTargets = controls.defaults;
  controlCandidates = controls.targets;
  controlTypes = controls.types;
  renderControlPermissions();
  showStatus("permissions");
}

function selectedControlValue(domain, area) {
  return controlRules.find((rule) => rule.domain === domain && rule.area === area)?.mode ??
    (area ? "inherit" : domain === "camera" ? "consent" : "allow");
}

function controlOptions(withInherit = false, domain = "") {
  const modes = CONTROL_MODES.filter(([value]) => domain !== "camera" || value !== "allow");
  const choices = withInherit ? [["inherit", "Use home default"], ...modes] : modes;
  return choices.map(([value, label]) => option(value, label));
}

function syncControlException() {
  el("control-mode").replaceChildren(...controlOptions(true, el("control-domain").value));
  el("control-mode").value = selectedControlValue(el("control-domain").value, el("control-area").value);
}

function controlLabel(domain) {
  return domain[0].toUpperCase() + domain.slice(1).replaceAll("_", " ");
}

function controlRow(labelText, select, id, feedbackId) {
  const row = document.createElement("div");
  row.className = "setting-row";
  const label = document.createElement("label");
  label.htmlFor = select.id = id;
  label.textContent = labelText;
  if (feedbackId) {
    const feedback = document.createElement("small");
    feedback.id = feedbackId;
    feedback.setAttribute("role", "status");
    label.append(feedback);
  }
  row.append(label, select);
  return row;
}

async function saveControlPermission(domain, area, mode, control, section) {
  control.disabled = true;
  try {
    await post("control-permissions", { domain, area, mode });
    controlRules = controlRules.filter((rule) => rule.domain !== domain || rule.area !== area);
    if (mode !== "inherit") controlRules.push({ domain, area, mode });
    if (area) renderControlExceptions();
    showStatus(section, "Saved.");
  } catch (error) {
    if (area) syncControlException();
    else control.value = selectedControlValue(domain, area);
    showStatus(section, error.message);
  } finally {
    control.disabled = false;
  }
}

function renderControlPermissions() {
  const defaults = controlTypes.map((domain) => {
    const select = document.createElement("select");
    const status = "permission-" + domain;
    select.replaceChildren(...controlOptions(false, domain));
    select.value = selectedControlValue(domain, "");
    select.addEventListener("change", () => saveControlPermission(domain, "", select.value, select, status));
    return controlRow(controlLabel(domain), select, "control-default-" + domain, status + "-status");
  });
  el("control-defaults").replaceChildren(...defaults);
  const targets = controlTypes.filter((domain) => domain !== "camera").map((domain) => {
    const select = document.createElement("select");
    const candidates = controlCandidates.filter((item) => item.domain === domain);
    const status = "target-" + domain;
    select.replaceChildren(option("", "Use automatic discovery"),
      ...candidates.map((item) => option(item.identity, [item.name, item.area].filter(Boolean).join(" · "))));
    select.value = candidates.some((item) => item.identity === defaultTargets[domain]) ? defaultTargets[domain] : "";
    select.addEventListener("change", async () => {
      select.disabled = true;
      try {
        await post("control-permissions", { domain, default_target: select.value });
        defaultTargets[domain] = select.value;
        showStatus(status, "Saved.");
      } catch (error) {
        select.value = defaultTargets[domain] ?? "";
        showStatus(status, error.message);
      } finally {
        select.disabled = false;
      }
    });
    return controlRow(controlLabel(domain), select, "control-target-" + domain, status + "-status");
  });
  el("control-targets").replaceChildren(...targets);
  const rooms = discoveredRooms();
  const area = el("control-area").value;
  const domain = el("control-domain").value;
  el("control-area").replaceChildren(...[...rooms].sort((a, b) => a[1].localeCompare(b[1]))
    .map(([id, name]) => option(id, name)));
  if (rooms.has(area)) el("control-area").value = area;
  el("control-domain").replaceChildren(...controlTypes.map((value) => option(value, controlLabel(value))));
  if (controlTypes.includes(domain)) el("control-domain").value = domain;
  el("control-mode").replaceChildren(...controlOptions(true));
  syncControlException();
  renderControlExceptions();
}

function discoveredRooms() {
  return new Map(homeData.entities.filter((item) => item.area)
    .map((item) => [item.area_id || item.area, item.area]));
}

function renderControlExceptions() {
  const rooms = discoveredRooms();
  const rows = controlRules.filter((rule) => rule.area).map((rule) => {
    const title = (rooms.get(rule.area) || rule.area) + " · " + controlLabel(rule.domain);
    const mode = CONTROL_MODES.find(([value]) => value === rule.mode)?.[1] ?? rule.mode;
    const entry = makeEntry(title, mode);
    if (rooms.has(rule.area) && controlTypes.includes(rule.domain)) {
      entry.actions.append(makeButton("Edit", () => {
        el("control-area").value = rule.area;
        el("control-domain").value = rule.domain;
        syncControlException();
        el("control-mode").focus();
      }));
    }
    return entry.row;
  });
  el("control-exceptions").replaceChildren(...(rows.length ? rows : [paragraph("No room exceptions.")]));
}

for (const id of ["control-area", "control-domain"]) {
  el(id).addEventListener("change", syncControlException);
}
el("control-form").addEventListener("submit", (event) => {
  event.preventDefault();
  saveControlPermission(el("control-domain").value, el("control-area").value,
    el("control-mode").value, event.submitter, "room-permission");
});
for (const id of ["inventory-filter", "inventory-scope", "inventory-room"]) {
  el(id).addEventListener("input", () => {
    inventoryLimit = 24;
    renderInventory();
  });
}
el("inventory-more").addEventListener("click", () => {
  inventoryLimit += 24;
  renderInventory();
});
el("inventory-refresh").addEventListener("click", () => loadInventory().catch((error) => showStatus("inventory", error.message)));

function endMemoryEdit() {
  editedMemory = undefined;
  el("memory-form").reset();
  el("memory-form").hidden = true;
}

async function knowledgeMutation(path, data, success, after = () => {}) {
  const section = path === "tools" ? "tools" : "knowledge";
  try {
    await post(path, data);
    after();
    await loadKnowledge();
    showStatus(section, success);
  } catch (error) {
    showStatus(section, error.message);
  }
}

async function loadKnowledge() {
  const data = await (await api("knowledge")).json();
  const memories = data.memories.map((memory) => {
    const entry = makeEntry(memory.body, [memory.source, memory.approved ? "Active" : "Pending",
      memory.entity_name ? "Device: " + memory.entity_name : ""].filter(Boolean).join(" · "));
    entry.actions.append(makeButton("Edit", () => {
      editedMemory = memory.id;
      el("memory-text").value = memory.body;
      el("memory-form").hidden = false;
      el("memory-text").focus();
    }));
    if (!memory.approved) entry.actions.append(makeButton("Approve", () => knowledgeMutation(
      "memory", { id: memory.id, operation: "approve" }, "Memory approved.",
    )));
    entry.actions.append(makeButton("Forget", () => knowledgeMutation(
      "memory", { id: memory.id, operation: "forget" }, "Memory removed.", endMemoryEdit,
    )));
    return entry.row;
  });
  el("memory-list").replaceChildren(...(memories.length ? memories : [paragraph("No memories yet.")]));
  el("tool-list").replaceChildren(...data.tools.map((tool) => {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = tool.name + (tool.enabled ? "" : " · off");
    details.append(summary, paragraph(tool.description), makeButton(tool.enabled ? "Disable" : "Enable",
      () => knowledgeMutation("tools", { name: tool.name, enabled: !tool.enabled }, "Tool updated.")));
    for (const key of ["input", "output"]) {
      const title = document.createElement("h3");
      title.textContent = key === "input" ? "Input schema" : "Output schema";
      details.append(title, BratanDebug.jsonBlock(tool[key]));
    }
    return details;
  }));
}

el("memory-add").addEventListener("click", () => {
  endMemoryEdit();
  el("memory-form").hidden = false;
  el("memory-text").focus();
});
el("memory-cancel").addEventListener("click", endMemoryEdit);
el("tool-schemas").addEventListener("toggle", () => {
  if (el("tool-schemas").open) loadKnowledge().catch((error) => showStatus("tools", error.message));
});
el("memory-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = el("memory-text").value;
  const request = editedMemory ? { id: editedMemory, operation: "edit", text }
    : { text };
  knowledgeMutation("memory", request, "Memory saved.", endMemoryEdit);
});
let pairingGeneration = 0;
let speakerMutation = false;
let speakerRequest = 0;

function dismissPairing() {
  pairingGeneration += 1;
  el("pairing-secret").value = "";
  el("satellite-token").hidden = true;
  document.querySelectorAll("[data-pair-speaker]").forEach((button) => { button.disabled = speakerMutation; });
}

async function revokePairing(id, label, button) {
  if (speakerMutation || !window.confirm("Revoke the pairing token for " + label + "?")) return;
  speakerMutation = true;
  button.disabled = true;
  try {
    await post("satellites", { revoke: id });
    dismissPairing();
    await loadSatellites();
    showStatus("speakers", "Pairing token revoked.");
  } catch (error) {
    showStatus("speakers", error.message);
  } finally {
    speakerMutation = false;
    button.disabled = false;
    document.querySelectorAll("[data-pair-speaker]").forEach((entry) => { entry.disabled = false; });
  }
}

async function loadSatellites() {
  const request = ++speakerRequest;
  const { enabled, problem, paired, speakers = [] } = await (await api("satellites")).json();
  if (request !== speakerRequest) return enabled;
  const available = new Set(speakers.map((speaker) => speaker.entity_id));
  const pairings = new Map(paired.map((speaker) => [speaker.speaker_entity, speaker.id]));
  el("satellite-disabled").hidden = enabled;
  el("satellite-problem").hidden = !problem;
  el("satellite-problem").textContent = "Speakers cannot call Bratan now: " + problem;
  el("satellite-empty").hidden = !enabled || speakers.length > 0;
  el("standalone-satellite").hidden = !enabled;

  const entries = speakers.map((speaker) => {
    const pairedId = pairings.get(speaker.entity_id);
    const room = speaker.room || "No room";
    const title = speaker.name + " · " + room;
    const entry = makeEntry(speaker.name, room + (pairedId ? " · Token issued" : " · No token"));
    if (pairedId) {
      const revoke = makeButton("Revoke token", () => revokePairing(pairedId, title, revoke));
      revoke.setAttribute("aria-label", "Revoke token for " + title);
      entry.actions.append(revoke);
    } else {
      const pair = makeButton("Create pairing token", () => createPairing({ speaker_entity: speaker.entity_id }, pair,
        "In Home Assistant, set this token for " + speaker.entity_id + " in bratan_voice."), true);
      pair.dataset.pairSpeaker = "";
      pair.disabled = speakerMutation || !el("satellite-token").hidden;
      pair.setAttribute("aria-label", "Create pairing token for " + title);
      entry.actions.append(pair);
    }
    return entry.row;
  });
  el("satellite-list").replaceChildren(...entries);

  const otherPairings = paired.filter((speaker) => !available.has(speaker.speaker_entity));
  const otherEntry = (speaker) => {
    const entry = makeEntry(speaker.label, speaker.speaker_entity ?? "Token issued");
    const revoke = makeButton("Revoke token", () => revokePairing(speaker.id, speaker.label, revoke));
    entry.actions.append(revoke);
    return entry.row;
  };
  const standalone = otherPairings.filter((speaker) => !speaker.speaker_entity);
  const orphaned = otherPairings.filter((speaker) => speaker.speaker_entity);
  el("standalone-list").replaceChildren(...standalone.map(otherEntry));
  el("orphaned-satellite").hidden = !orphaned.length;
  el("orphaned-list").replaceChildren(...orphaned.map(otherEntry));
  return enabled;
}

async function createPairing(request, button, note) {
  if (speakerMutation || !el("satellite-token").hidden) return;
  const generation = pairingGeneration;
  speakerMutation = true;
  button.disabled = true;
  try {
    const { token } = await (await post("satellites", request)).json();
    if (generation === pairingGeneration) {
      el("pairing-secret").value = token;
      el("satellite-token-note").textContent = note + " Copy it now. It is shown once.";
      el("satellite-token").hidden = false;
      el("pairing-copy").focus();
      showStatus("speakers");
    } else showStatus("speakers", "Token issued while you were away. Revoke it to create a new one.");
    await loadSatellites();
  } catch (error) {
    showStatus("speakers", error.message);
  } finally {
    speakerMutation = false;
    button.disabled = false;
    document.querySelectorAll("[data-pair-speaker]").forEach((entry) => {
      entry.disabled = !el("satellite-token").hidden;
    });
  }
}

el("standalone-satellite-form").addEventListener("submit", (event) => {
  event.preventDefault();
  return createPairing({ label: el("satellite-name").value }, event.submitter,
    "Copy this token to the standalone client.");
});
el("pairing-dismiss").addEventListener("click", dismissPairing);
el("pairing-copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(el("pairing-secret").value);
    showStatus("speakers", "Pairing token copied.");
  } catch (error) { showStatus("speakers", error.message); }
});

async function refreshHouseholdReviews() {
  if (document.hidden || el("chat").hidden) return;
  const reviews = await (await api("review")).json();
  const target = el("household-reviews");
  const pending = new Set(reviews.map((entry) => entry.id));
  for (const card of [...target.children]) {
    if (!pending.has(card.dataset.reviewId)) card.remove();
  }
  for (const review of reviews) {
    if (!(document.querySelector('[data-review-id="' + review.id + '"]'))) addReview(review, target);
  }
  target.hidden = target.children.length === 0;
}

setInterval(() => {
  if (!document.hidden && !el("chat").hidden && !composerBusy()) refreshVisibleHistory().catch(() => {});
}, 15000);
loadSatellites().then((enabled) => {
  if (enabled) window.setInterval(() => refreshHouseholdReviews().catch(() => {}), 5000);
}).catch(() => {});
