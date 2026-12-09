"use strict";

let threadData;
let inventoryData = { discovered: [], overrides: [] };
let editedMemory;
let inventoryLimit = 24;
let controlRules = [];
let defaultTargets = {};
let controlCandidates = [];
let controlTypes = [];
const CONTROL_MODES = [["allow", "Run immediately"], ["consent", "Accept explicit consent"],
  ["confirm", "Always ask with a button"], ["block", "Disabled"]];

function relativeTime(value, now = new Date()) {
  const date = new Date(value);
  if (!Number.isFinite(date.getTime())) return "";
  const seconds = Math.max(0, Math.floor((now - date) / 1000));
  if (seconds < 10) return "now";
  if (seconds < 60) return "less than a minute ago";
  if (seconds < 3600) return new Intl.RelativeTimeFormat("en").format(-Math.floor(seconds / 60), "minute");
  if (seconds < 86400) return new Intl.RelativeTimeFormat("en").format(-Math.floor(seconds / 3600), "hour");
  const days = Math.floor(seconds / 86400);
  if (days === 1) return "yesterday";
  const [amount, unit] = days < 7 ? [days, "day"] : days < 30 ? [Math.floor(days / 7), "week"] :
    days < 365 ? [Math.floor(days / 30), "month"] : [Math.floor(days / 365), "year"];
  return new Intl.RelativeTimeFormat("en").format(-amount, unit);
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

async function threadAction(action) {
  if (workspaceBusy || requestController || liveActive || voiceBusy || recording) return;
  workspaceBusy = true;
  syncComposer();
  try {
    await action();
    showStatus("thread");
  } catch (error) {
    showStatus("thread", error.message);
  } finally {
    workspaceBusy = false;
    syncComposer();
  }
}

async function refreshThreads() {
  const archived = el("thread-archived").checked;
  const rows = await (await api(archived ? "threads?archived=1" : "threads")).json();
  if (archived !== el("thread-archived").checked) return;
  const buttons = rows.map((thread) => {
    const button = makeButton(thread.title, () => threadAction(() => openThread(thread.id)));
    const metadata = document.createElement("small");
    const time = document.createElement("time");
    time.dateTime = thread.updated;
    time.textContent = relativeTime(thread.updated);
    time.title = new Date(thread.updated).toLocaleString(undefined, { dateStyle: "full", timeStyle: "long" });
    metadata.append(time);
    button.append(metadata);
    if (thread.id === activeThreadId) button.setAttribute("aria-current", "true");
    return button;
  });
  el("thread-list").replaceChildren(...(buttons.length ? buttons : [paragraph("No threads.")]));
  if (threadData?.thread.id === activeThreadId) {
    const current = rows.find((thread) => thread.id === activeThreadId);
    if (current) el("thread-title").textContent = current.title;
  }
  syncComposer();
  return rows;
}

function renderThread() {
  clearConversation();
  const thread = threadData?.thread;
  el("thread-title").textContent = thread?.title ?? "New conversation";
  el("thread-actions").hidden = !thread;
  el("thread-older").hidden = !threadData?.before;
  el("thread-archive").textContent = threadArchived ? "Restore" : "Delete";
  for (const turn of threadData?.turns ?? []) {
    addMessage("user", turn.user_text);
    renderSavedTrace(thread.id, turn);
    if (turn.response) {
      const output = addMessage("assistant", turn.response);
      if (configuration?.settings.pipeline) {
        output.container.append(makeButton("Play reply", () => playSpeech(turn.response)));
      }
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
}

function renderSavedTrace(threadId, turn) {
  if (!turn.debug_events) {
    const note = paragraph("No saved debug trace for this turn.");
    note.className = "debug-frame";
    el("messages").append(note);
    return;
  }
  const section = document.createElement("details");
  const heading = document.createElement("summary");
  section.className = "debug-frame";
  heading.textContent = "Saved debug trace · " + turn.debug_events;
  section.append(heading);
  section.addEventListener("toggle", async () => {
    if (!section.open || section.dataset.loading) return;
    section.dataset.loading = "true";
    try {
      const events = await (await api("threads/" + threadId + "/trace/" + turn.id)).json();
      const trace = createDebugTrace(null, section);
      for (const event of events) trace.append(event);
    } catch (error) {
      section.append(paragraph(error.message));
      delete section.dataset.loading;
    }
  });
  el("messages").append(section);
}

async function openThread(id) {
  threadData = await (await api("threads/" + id)).json();
  activeThreadId = id;
  threadArchived = Boolean(threadData.thread.archived);
  renderThread();
  await refreshThreads();
}

async function createThread() {
  const thread = await (await post("threads", {})).json();
  el("thread-archived").checked = false;
  await openThread(thread.id);
}

function initializeThreads() {
  return threadAction(async () => {
    const rows = await refreshThreads();
    if (rows?.length) await openThread(rows[0].id);
    else await createThread();
  });
}

el("thread-new").addEventListener("click", () => threadAction(createThread));
el("thread-archived").addEventListener("change", () => threadAction(refreshThreads));
el("thread-archive").addEventListener("click", () => threadAction(async () => {
  await post("threads/" + activeThreadId, { operation: threadArchived ? "restore" : "delete" });
  el("thread-archived").checked = !threadArchived;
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
  const live = new Map(homeData.entities.map((entry) => [entry.identity, entry]));
  const profiled = new Set(inventoryData.profile.flatMap((entry) => [...entry.entities, entry.power]));
  const relevant = (entry) => (profiled.has(entry.identity) || entry.dashboard?.length ||
    (live.get(entry.identity)?.writable && entry.area)) && entry.enabled && !entry.hidden;
  const rows = [...inventoryData.discovered,  ...inventoryData.overrides
    .filter((entry) => !present.has(entry.identity))
    .map((entry) => ({ identity: entry.identity, label: "Removed from Home Assistant" }))];
  const matches = rows.filter((item) => {
    const override = overrides.get(item.identity);
    if (scope === "edited" && !override) return false;
    if (scope === "main" && !filter && !relevant(item) && !override) return false;
    return [item.label, item.entity_id, item.area, item.device, item.integration,
      item.device_class, override?.label, override?.area, override?.note, ...(item.aliases ?? [])]
      .join(" ").toLocaleLowerCase().includes(filter);
  }).sort((left, right) => {
    if (scope === "main" && relevant(left) !== relevant(right)) return relevant(left) ? -1 : 1;
    return (left.area ?? "").localeCompare(right.area ?? "") || left.label.localeCompare(right.label);
  });
  el("inventory-summary").textContent = matches.length + " shown in filter · " + present.size + " discovered";
  const items = matches.slice(0, inventoryLimit).map((item, index) => {
    const current = overrides.get(item.identity);
    const row = document.createElement("details");
    const summary = document.createElement("summary");
    const metadata = document.createElement("small");
    const description = current?.label || item.label;
    summary.textContent = description;
    metadata.textContent = [item.entity_id, current?.area || item.area, item.device, item.integration]
      .filter(Boolean).join(" · ");
    summary.append(metadata);
    row.append(summary);
    const currentState = live.get(item.identity);
    if (currentState) {
      row.append(paragraph([currentState.state, currentState.unit].filter(Boolean).join(" ")));
    }
    if (item.entity_id) {
      const form = document.createElement("form");
      const label = editField(form, "inventory-label-" + index, "Label override", current?.label, 120);
      const area = editField(form, "inventory-area-" + index, "Area override", current?.area, 80);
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
      if (current) form.append(paragraph("Discovered: " + [item.label, item.area].filter(Boolean).join(" · ")));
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
  await loadHome();
  const [inventory, controls] = await Promise.all([
    api("inventory").then((response) => response.json()),
    api("control-permissions").then((response) => response.json()),
  ]);
  inventoryData = inventory;
  controlRules = controls.rules;
  defaultTargets = controls.defaults;
  controlCandidates = controls.targets;
  controlTypes = controls.types;
  renderInventory();
  renderControlPermissions();
  const cameras = inventoryData.discovered.filter((entry) => entry.entity_id.startsWith("camera.")
    && entry.enabled && !entry.hidden && !entry.identity.startsWith("unregistered:"));
  const current = el("camera-target").value;
  el("camera-panel").hidden = !cameras.length;
  el("camera-target").replaceChildren(option("", "Choose a camera"),
    ...cameras.map((item) => option(item.identity, item.label)));
  if (cameras.some((item) => item.identity === current)) el("camera-target").value = current;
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

async function saveControlPermission(domain, area, mode, control) {
  control.disabled = true;
  try {
    await post("control-permissions", { domain, area, mode });
    controlRules = controlRules.filter((rule) => rule.domain !== domain || rule.area !== area);
    if (mode !== "inherit") controlRules.push({ domain, area, mode });
    showStatus("home", "Control permission saved.");
  } catch (error) {
    renderControlPermissions();
    showStatus("home", error.message);
  } finally {
    control.disabled = false;
  }
}

function renderControlPermissions() {
  const labelFor = (domain) => domain[0].toUpperCase() + domain.slice(1).replaceAll("_", " ");
  const defaults = controlTypes.map((domain) => {
    const label = document.createElement("label");
    const select = document.createElement("select");
    label.textContent = labelFor(domain);
    select.replaceChildren(...controlOptions(false, domain));
    select.value = selectedControlValue(domain, "");
    select.addEventListener("change", () => saveControlPermission(domain, "", select.value, select));
    label.append(select);
    return label;
  });
  el("control-defaults").replaceChildren(...defaults);
  const targets = controlTypes.filter((domain) => domain !== "camera").map((domain) => {
    const label = document.createElement("label");
    const select = document.createElement("select");
    const candidates = controlCandidates.filter((item) => item.domain === domain);
    label.textContent = labelFor(domain);
    select.replaceChildren(option("", "Use automatic discovery"),
      ...candidates.map((item) => option(item.identity, [item.name, item.area].filter(Boolean).join(" · "))));
    select.value = candidates.some((item) => item.identity === defaultTargets[domain]) ? defaultTargets[domain] : "";
    select.addEventListener("change", async () => {
      select.disabled = true;
      try {
        await post("control-permissions", { domain, default_target: select.value });
        defaultTargets[domain] = select.value;
        showStatus("home", "Default target saved.");
      } catch (error) {
        select.value = defaultTargets[domain] ?? "";
        showStatus("home", error.message);
      } finally {
        select.disabled = false;
      }
    });
    label.append(select);
    return label;
  });
  el("control-targets").replaceChildren(...targets);
  const rooms = new Map(homeData.entities.filter((item) => item.area)
    .map((item) => [item.area_id || item.area, item.area]));
  const area = el("control-area").value;
  const domain = el("control-domain").value;
  el("control-area").replaceChildren(...[...rooms].sort((a, b) => a[1].localeCompare(b[1]))
    .map(([id, name]) => option(id, name)));
  if (rooms.has(area)) el("control-area").value = area;
  el("control-domain").replaceChildren(...controlTypes.map((value) => option(value, labelFor(value))));
  if (controlTypes.includes(domain)) el("control-domain").value = domain;
  el("control-mode").replaceChildren(...controlOptions(true));
  syncControlException();
}

for (const id of ["control-area", "control-domain"]) {
  el(id).addEventListener("change", syncControlException);
}
el("control-form").addEventListener("submit", (event) => {
  event.preventDefault();
  saveControlPermission(el("control-domain").value, el("control-area").value,
    el("control-mode").value, event.submitter);
});
for (const id of ["inventory-filter", "inventory-scope"]) {
  el(id).addEventListener("input", () => {
    inventoryLimit = 24;
    renderInventory();
  });
}
el("inventory-more").addEventListener("click", () => {
  inventoryLimit += 24;
  renderInventory();
});
el("inventory-refresh").addEventListener("click", () => loadInventory().catch((error) => showStatus("home", error.message)));

function endMemoryEdit() {
  editedMemory = undefined;
  el("memory-form").reset();
  el("memory-shared").disabled = false;
  el("memory-cancel").hidden = true;
}

async function knowledgeMutation(path, data, success, after = () => {}) {
  try {
    await post(path, data);
    after();
    await loadKnowledge();
    showStatus("knowledge", success);
  } catch (error) {
    showStatus("knowledge", error.message);
  }
}

async function loadKnowledge() {
  const data = await (await api("knowledge")).json();
  const memories = data.memories.map((memory) => {
    const scope = memory.owner === "household" ? "Household" : "Personal";
    const entry = makeEntry(memory.body, [scope, memory.source, memory.approved ? "Active" : "Pending"].join(" · "));
    entry.actions.append(makeButton("Edit", () => {
      editedMemory = memory.id;
      el("memory-text").value = memory.body;
      el("memory-shared").checked = memory.owner === "household";
      el("memory-shared").disabled = true;
      el("memory-cancel").hidden = false;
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
  const skills = data.skills.map((skill) => {
    const entry = makeEntry(skill.name, skill.description);
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    const body = document.createElement("pre");
    summary.textContent = "View SKILL.md";
    body.textContent = skill.markdown;
    details.append(summary, body);
    entry.row.firstElementChild.append(details);
    entry.actions.append(makeButton(skill.enabled ? "Disable" : "Enable", () => knowledgeMutation(
      "skills", { kind: "skill", name: skill.name, enabled: !skill.enabled }, "Skill updated.",
    )));
    return entry.row;
  });
  el("skill-list").replaceChildren(...(skills.length ? skills : [paragraph("No skills imported.")]));
  el("tool-list").replaceChildren(...data.tools.map((tool) => {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = tool.name;
    const enabled = data.permissions[tool.name] !== 0;
    details.append(summary, paragraph(tool.description), makeButton(enabled ? "Disable" : "Enable",
      () => knowledgeMutation("skills", { kind: "tool", name: tool.name, enabled: !enabled }, "Tool updated.")));
    for (const key of ["input", "output"]) {
      const title = document.createElement("h3");
      const schema = document.createElement("pre");
      title.textContent = key === "input" ? "Input schema" : "Output schema";
      schema.textContent = JSON.stringify(tool[key], null, 2);
      details.append(title, schema);
    }
    return details;
  }));
}

el("memory-cancel").addEventListener("click", endMemoryEdit);
el("memory-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = el("memory-text").value;
  const request = editedMemory ? { id: editedMemory, operation: "edit", text }
    : { text, household: el("memory-shared").checked };
  knowledgeMutation("memory", request, "Memory saved.", endMemoryEdit);
});
el("skill-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = el("skill-file").files[0];
  if (file.size > 48_000) {
    showStatus("knowledge", "Select a SKILL.md under 48 KB.");
    return;
  }
  try {
    await knowledgeMutation("skills", { markdown: await file.text() }, "Skill imported.",
      () => el("skill-form").reset());
  } catch (error) {
    showStatus("knowledge", error.message);
  }
});

el("camera-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  el("camera-result").textContent = "";
  showStatus("camera", "Requesting one frame…");
  try {
    const response = await (await post("camera", {
      identity: el("camera-target").value, question: el("camera-question").value, confirm: true,
    })).json();
    showStatus("camera");
    renderMarkdown(el("camera-result"), response.text || "The model returned no description.");
  } catch (error) {
    showStatus("camera", error.message);
  } finally {
    button.disabled = false;
  }
});

function dismissPairing() {
  el("pairing-secret").value = "";
  el("satellite-token").hidden = true;
}

async function loadSatellites() {
  const { enabled, paired } = await (await api("satellites")).json();
  el("satellite-form").hidden = !enabled;
  el("satellite-disabled").hidden = enabled;
  el("satellite-list").replaceChildren(...paired.map((speaker) => {
    const entry = makeEntry(speaker.label, "Paired speaker");
    entry.actions.append(makeButton("Revoke", async () => {
      try {
        await post("satellites", { revoke: speaker.id });
        await loadSatellites();
        showStatus("secrets", "Speaker access revoked.");
      } catch (error) { showStatus("secrets", error.message); }
    }));
    return entry.row;
  }));
  return enabled;
}

el("satellite-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  try {
    const { token } = await (await post("satellites", { label: el("satellite-name").value })).json();
    el("satellite-form").reset();
    el("pairing-secret").value = token;
    el("satellite-token").hidden = false;
    await loadSatellites();
    showStatus("secrets");
  } catch (error) {
    showStatus("secrets", error.message);
  } finally {
    button.disabled = false;
  }
});
el("pairing-dismiss").addEventListener("click", dismissPairing);
el("pairing-copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(el("pairing-secret").value);
    showStatus("secrets", "Pairing token copied.");
  } catch (error) { showStatus("secrets", error.message); }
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

initializeThreads();
loadSatellites().then((enabled) => {
  if (enabled) window.setInterval(() => refreshHouseholdReviews().catch(() => {}), 5000);
}).catch(() => {});
