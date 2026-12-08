"use strict";

let privateChat = false;
let threadData;
let inventoryData = { discovered: [], overrides: [] };
let editedMemory;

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
    const scope = document.createElement("small");
    scope.textContent = thread.owner === "household" ? "Household" : "Personal";
    button.append(scope);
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
  el("thread-title").textContent = thread?.title ?? (privateChat ? "Private chat" : "New conversation");
  el("thread-actions").hidden = !thread;
  el("thread-older").hidden = !threadData?.before;
  el("thread-archive").textContent = threadArchived ? "Restore" : "Archive";
  for (const turn of threadData?.turns ?? []) {
    addMessage("user", turn.user_text);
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
      const line = paragraph(review.name + " · " + review.target + " · " + (review.result?.outcome ?? review.status));
      line.className = "receipt";
      el("messages").append(line);
    }
  }
  syncComposer();
}

async function openThread(id) {
  threadData = await (await api("threads/" + id)).json();
  activeThreadId = id;
  threadArchived = Boolean(threadData.thread.archived);
  privateChat = false;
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
el("reset").addEventListener("click", () => threadAction(async () => {
  threadData = undefined;
  activeThreadId = null;
  threadArchived = false;
  privateChat = true;
  renderThread();
  await refreshThreads();
  el("message").focus();
}));
el("thread-rename").addEventListener("click", () => threadAction(async () => {
  const title = window.prompt("Thread title", el("thread-title").textContent)?.trim();
  if (!title) return;
  await post("threads/" + activeThreadId, { operation: "rename", title });
  await openThread(activeThreadId);
}));
el("thread-archive").addEventListener("click", () => threadAction(async () => {
  await post("threads/" + activeThreadId, { operation: threadArchived ? "restore" : "archive" });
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
  const rows = [...inventoryData.discovered, ...inventoryData.overrides
    .filter((entry) => !present.has(entry.identity))
    .map((entry) => ({ identity: entry.identity, label: "Removed from Home Assistant" }))];
  el("inventory-summary").textContent = present.size + " discovered · " + overrides.size + " edited";
  const items = rows.filter((item) => {
    const override = overrides.get(item.identity);
    return [item.label, item.entity_id, item.area, item.device, item.integration,
      override?.label, override?.area, override?.note, ...(item.aliases ?? [])].join(" ").toLocaleLowerCase().includes(filter);
  }).map((item, index) => {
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
    if (item.entity_id) {
      const form = document.createElement("form");
      const label = editField(form, "inventory-label-" + index, "Label override", current?.label, 120);
      const area = editField(form, "inventory-area-" + index, "Area override", current?.area, 80);
      const note = editField(form, "inventory-note-" + index, "Notes for entity matching", current?.note, 1000);
      const save = document.createElement("button");
      save.className = "primary";
      save.textContent = "Save override";
      if (current) form.append(paragraph("Discovered: " + [item.label, item.area].filter(Boolean).join(" · ")));
      form.append(save);
      form.addEventListener("submit", (event) => {
        event.preventDefault();
        homeMutation("inventory", { identity: item.identity, label: label.value, area: area.value,
          note: note.value }, save, "Inventory override saved.", loadInventory);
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
}

async function loadInventory() {
  inventoryData = await (await api("inventory")).json();
  renderInventory();
  const cameras = inventoryData.discovered.filter((entry) => entry.entity_id.startsWith("camera.")
    && entry.enabled && !entry.hidden && !entry.identity.startsWith("unregistered:"));
  const current = el("camera-target").value;
  el("camera-panel").hidden = !cameras.length;
  el("camera-target").replaceChildren(option("", "Choose a camera"),
    ...cameras.map((item) => option(item.identity, item.label)));
  if (cameras.some((item) => item.identity === current)) el("camera-target").value = current;
}
el("inventory-filter").addEventListener("input", renderInventory);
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
    el("camera-result").textContent = response.text || "The model returned no description.";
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
