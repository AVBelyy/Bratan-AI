"use strict";

const reminderStatuses = {
  delivered: "Delivered", done: "Done", cancelled: "Cancelled", failed: "Not delivered",
};
const speakerOutcomes = {
  too_late: "too late to say aloud",
  not_paired: "speaker not paired",
  integration_missing: "update the bratan_voice integration",
  speaker_offline: "speaker offline",
  person_away: "recipient away",
  speech_failed: "speech failed",
  speaker_busy: "speaker busy",
  speaker_unavailable: "speaker unavailable",
  no_callback: "speaker did not answer",
  not_played: "not played",
  playback_failed: "playback failed",
  playback_unconfirmed: "playback not confirmed",
  call_ended: "call ended",
};
const promiseStatuses = {
  running: "In progress", done: "Done", cancelled: "Cancelled", failed: "Not done", expired: "Stopped waiting",
};
const promiseProblems = {
  not_done: "no answer from",
  not_allowed: "not allowed for",
  gone: "not in Home Assistant any more:",
  cannot_do_it: "not possible for",
  nothing_fits: "no device fits:",
  turned_off: "home control is off",
  too_late: "too late for a home change",
  unknown: "unclear whether to do it",
  refused: "Home Assistant does not take its condition",
  unavailable: "unavailable for a day:",
  too_often: "paused: it came due too often",
  no_answer: "no reply from the assistant",
};
const reminderSettings = {
  reminder_morning: "reminder-morning",
  reminder_afternoon: "reminder-afternoon",
  reminder_evening: "reminder-evening",
  reminder_night: "reminder-night",
  reminder_urgency_limit: "reminder-urgency-limit",
  reminder_after_speaker: "reminder-after-speaker",
};

function reminderTime(value, timeZone) {
  const options = { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" };
  try {
    return new Date(value).toLocaleString(undefined, { ...options, timeZone });
  } catch {
    return new Date(value).toLocaleString(undefined, options);
  }
}

function reminderOutcome(outcome) {
  if (!outcome) return "";
  const parts = [];
  if (outcome.speaker === "played") parts.push("Said on the speaker");
  else if (outcome.speaker) parts.push("Speaker skipped: " + (speakerOutcomes[outcome.speaker] ?? outcome.speaker));
  if (outcome.push?.length) parts.push("Push to " + outcome.push.join(", "));
  else if (outcome.push_failure) parts.push("Push failed: " + outcome.push_failure.replaceAll("_", " "));
  return parts.join(" · ");
}

function promiseOutcome(outcome) {
  if (outcome?.skipped) return "Its condition did not hold";
  return (outcome?.problems ?? []).map(({ reason, devices }) =>
    [promiseProblems[reason] ?? reason.replaceAll("_", " "), devices?.join(", ")].filter(Boolean).join(" "),
  ).join("; ");
}

// A promise with its moment, and folded, the program that Home Assistant and Bratan run.
function showPromise(item, timeZone) {
  const days = item.days?.map((day) => day[0].toUpperCase() + day.slice(1)).join(", ");
  const moment = item.said ? "When you say “" + item.said + "”"
    : item.status === "waiting" && "When it happens at home";
  const details = [promiseStatuses[item.status],
    item.due ? reminderTime(item.due, timeZone) : moment,
    item.days?.length === 7 ? "Every day" : days ?? (item.repeats && "Every time"),
    item.until && "Until " + reminderTime(item.until, timeZone),
    item.last && "Last came due " + reminderTime(item.last, timeZone),
    promiseOutcome(item.outcome)].filter(Boolean).join(" · ");
  const entry = makeEntry(item.summary, details);
  if (item.status === "waiting" || item.status === "running") {
    const cancel = makeButton("Cancel", () => changeReminder(item, "cancel", cancel));
    cancel.setAttribute("aria-label", "Cancel promise: " + item.summary);
    entry.actions.append(cancel);
  }
  const block = document.createElement("div"), program = document.createElement("details");
  const title = document.createElement("summary");
  title.textContent = "Program";
  program.append(title, BratanDebug.jsonBlock(item.program));
  block.append(entry.row, program);
  return block;
}

async function changeReminder(item, operation, button) {
  button.disabled = true;
  try {
    await post("reminders", { id: item.id, operation });
    await loadReminders();
    showStatus("reminders", operation === "cancel" ? "Cancelled." : "Marked done.");
  } catch (error) {
    showStatus("reminders", error.message);
    button.disabled = false;
  }
}

async function loadReminders() {
  const data = await (await api("reminders")).json();
  const zone = data.timezone;
  el("reminders-unavailable").hidden = data.available;
  el("reminders-empty").hidden = !data.available || data.upcoming.length > 0;
  el("reminder-list").replaceChildren(...data.upcoming.map((item) => {
    const where = item.room ? "Speaker · " + item.room : "Phone";
    const urgency = item.urgency === "normal" ? "" : item.urgency === "urgent" ? "Urgent" : "Quiet";
    // What the speaker will say, as the agent wrote it in the conversation's language.
    const says = item.room && item.spoken ? "“" + item.spoken + "”" : "";
    const details = [reminderTime(item.due, zone), item.person_name, where, urgency, says]
      .filter(Boolean).join(" · ");
    const entry = makeEntry(item.text, details);
    const cancel = makeButton("Cancel", () => changeReminder(item, "cancel", cancel));
    cancel.setAttribute("aria-label", "Cancel reminder: " + item.text);
    entry.actions.append(cancel);
    return entry.row;
  }));
  const promises = data.promises ?? { waiting: [], recent: [] };
  el("promise-panel").hidden = !data.promises;
  el("promises-empty").hidden = promises.waiting.length > 0;
  el("promise-list").replaceChildren(...promises.waiting.map((item) => showPromise(item, zone)));
  el("promise-history").replaceChildren(...promises.recent.map((item) => showPromise(item, zone)));
  el("reminder-history-panel").hidden = !data.recent.length && !promises.recent.length;
  el("reminder-history").replaceChildren(...data.recent.map((item) => {
    const details = [reminderStatuses[item.status] ?? item.status, reminderTime(item.due, zone),
      item.person_name, reminderOutcome(item.outcome)].filter(Boolean).join(" · ");
    return makeEntry(item.text, details).row;
  }));
  await refreshStatus();
  for (const [name, id] of Object.entries(reminderSettings)) el(id).value = configuration.settings[name];
  el("reminder-settings-form").querySelector("[type=submit]").disabled = !data.available;
  showStatus("reminders");
}

saveSettingsForm("reminder-settings", () => Object.fromEntries(
  Object.entries(reminderSettings).map(([name, id]) => [name, el(id).value]),
));
