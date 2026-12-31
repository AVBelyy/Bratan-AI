const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const vm = require("node:vm");
const { Element } = require("./dom.cjs");

const context = vm.createContext({
  document: { createElement: (tag) => new Element(tag), body: new Element("body") },
  window: { matchMedia: () => ({ matches: false }) }, navigator: {}, TextEncoder,
});
for (const file of ["debug.js", "trace.js"]) {
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static", file), "utf8"), context);
}
const trace = vm.runInContext("BratanTrace", context), debug = vm.runInContext("BratanDebug", context);

// Frames of a turn whose user stopped speaking at 0 s.
const frame = (label) => (seconds, data) =>
  ({ created: new Date(Date.UTC(2026, 11, 24) + seconds * 1000).toISOString(), label, data });
const requestFrame = frame("OpenAI Responses request"), resultFrame = frame("Home Assistant tool results");
const output = frame("OpenAI Responses output"), spoken = frame("Voice turn timing");
const request = (seconds) => requestFrame(seconds, {
  model: "gpt-6-luna", reasoning: { effort: "low" }, tools: [{ name: "read_home" }],
  input: [{ role: "system", content: 'Home: [["light_0123456789ab","Lamp","on"]]' }, { role: "user", content: "Light?" }],
});
const timing = (seconds, round) => frame("OpenAI round timing")(seconds, {
  round, done_ms: 900, input_tokens: 20_000, cached_tokens: 19_000, output_tokens: 40, reasoning_tokens: 10,
});
const call = (id, name, args) => ({ type: "function_call", call_id: id, name, arguments: JSON.stringify(args) });
const results = (seconds, values) => resultFrame(seconds, Object.entries(values).map(([id, value]) =>
  ({ type: "function_call_output", call_id: id, output: JSON.stringify(value) })));
const reply = { type: "message", role: "assistant", content: [{ type: "output_text", text: "Done." }] };
const lamp = call("lamp", "control_home", { changes: [{ targets: ["light_0123456789ab"], action: "turn_on", value: null }] });

function show(frames, options) {
  const view = trace.create(options);
  for (const item of frames) view.append(item);
  return view;
}
const bubbles = ({ element }) => element.querySelectorAll(".trace").filter((item) => !item.hidden);
// What a closed bubble says, after "!" when it wants attention, with the time that it took.
function line(bubble) {
  const [summary] = bubble.children, time = summary.querySelector(".trace-time").textContent;
  const parts = summary.querySelector(".trace-line").children.map((part) => part.textContent);
  return (bubble.classes.includes("attention") ? "! " : "") + parts.join(" ") + (time && " [" + time + "]");
}
const lines = (view) => bubbles(view).map(line);

test("a spoken turn goes from speech to speech, with the model around the steps it took", async () => {
  const view = show([
    request(.5), timing(1.4, 1), output(1.4, [call("read", "read_home", { targets: ["sensor_0123456789ab"] }), lamp]),
    results(1.6, { read: { readings: [{ name: "Bedroom", state: 21, unit: "°C" }] }, lamp: { applied: [{ name: "Lamp", outcome: "verified" }] } }),
    request(1.6), timing(2.5, 2), output(2.5, [reply]),
    spoken(6, {
      summary: ["STT: ElevenLabs live", "TTS: OpenAI"], stt_model: "scribe", speech_ms: 1200, outcome: "answered",
      tentative_endpoint_ms: 200, stt_final_ms: 300, confirmed_ms: 1000, agent_first_text_ms: 2300, agent_finished_ms: 2500,
      tts_model: "gpt-voice", tts_first_audio_ms: 2700, ttfu_ms: 2800, playing_ms: 3100, reply_audio_ms: 2000,
    }),
  ]);
  assert.deepEqual(lines(view), [
    "STT scribe · 1.2 s of speech [0.1 s]",
    "Text LLM input gpt-6-luna · low ← 20k tokens, 95% cached [0.2 s]",
    "Read home → Bedroom 21 °C [0.2 s]",
    "Control home Lamp · turn on → verified [0.2 s]",
    "Text LLM output 2 rounds [2.0 s]",
    "TTS gpt-voice · 2.0 s of speech → first sound at 3.1 s [0.4 s]",
  ]);
  // Both steps share the dot of the round that asked for them.
  assert.equal(view.element.querySelectorAll(".trace-round").length, 1);
  const [, , step, , model, said] = bubbles(view);
  await model.unfold();
  assert.deepEqual(model.querySelectorAll(".trace-row").map((row) => row.textContent),
    ["1Read home, Control home1.1 s", "2Reply0.9 s"]);
  await said.unfold();
  assert.deepEqual(said.querySelectorAll(".trace-row").map((row) => row.textContent),
    ["Pause1.0 s", "STT0.1 s", "Input0.2 s", "Text LLM2.0 s", "TTS0.4 s", "Speaker0.3 s"]);
  await step.unfold();
  const [args, result] = step.querySelectorAll(".debug-token-key").map((token) => token.parent);
  assert.deepEqual(JSON.parse(args.textContent), { targets: ["sensor_0123456789ab"] });
  assert.equal(result.textContent.includes('"Bedroom"'), true);
});

test("a turn that Google answers counts from the end of its answer", async () => {
  const view = show([
    request(.5), timing(1.4, 1), output(1.4, [call("ask", "google_answer", { question: "Who won?", spoken: null })]),
    results(4.4, { ask: { status: "answered" } }),
    frame("Google answer timing")(5, { outcome: "complete", model: "gemini-3.8-flash", first_text_ms: 3000, done_ms: 3600 }),
    spoken(9, {
      stt_model: "scribe", outcome: "answered", tentative_endpoint_ms: 200, stt_final_ms: 300, confirmed_ms: 1000,
      agent_first_text_ms: 4400, agent_finished_ms: 5000, tts_model: "gpt-voice", tts_first_audio_ms: 4800, ttfu_ms: 4900,
    }),
  ]);
  assert.deepEqual(lines(view), [
    "STT scribe [0.1 s]",
    "Text LLM input gpt-6-luna · low ← 20k tokens, 95% cached [0.2 s]",
    "Google answer Who won? → answered [3.0 s]",
    "Google answer timing → complete · gemini-3.8-flash · first text 3.0 s",
    "Text LLM output 1 round [3.9 s]",
    "TTS gpt-voice → first sound at 4.9 s [0.4 s]",
  ]);
  const said = bubbles(view).at(-1);
  await said.unfold();
  assert.deepEqual(said.querySelectorAll(".trace-row").map((row) => row.textContent),
    ["Pause1.0 s", "STT0.1 s", "Input0.2 s", "Text LLM3.9 s", "TTS0.4 s"]);
});

test("a home change is under way while the answer is written, and ends in its own step", async () => {
  const begun = { applied: [{ name: "Lamp", outcome: "in_progress" }] }, did = frame("What the devices did");
  const frames = [request(.5), timing(1.4, 1), output(1.4, [lamp]), results(1.4, { lamp: begun })];
  assert.equal(lines(show(frames))[1], "Control home Lamp · turn on → in progress");
  const answered = [...frames, request(1.4), timing(2.3, 2), output(2.3, [reply])];
  assert.equal(lines(show([...answered, did(2.4, { error: "Not allowed.", ms: 20 })]))[1], "! Control home Lamp · turn on → Not allowed.");
  const view = show([...answered, did(2.7, { applied: [{ name: "Lamp", outcome: "verified" }], ms: 1100 }), spoken(6, {
    stt_model: "scribe", outcome: "answered", tentative_endpoint_ms: 200, stt_final_ms: 300, confirmed_ms: 1000,
    agent_first_text_ms: 2100, agent_finished_ms: 2700, tts_model: "gpt-voice", tts_first_audio_ms: 2400, ttfu_ms: 2500,
  })]);
  assert.deepEqual(lines(view), [
    "STT scribe [0.1 s]",
    "Text LLM input gpt-6-luna · low ← 20k tokens, 95% cached [0.2 s]",
    "Control home Lamp · turn on → verified [1.1 s]",
    "Text LLM output 2 rounds [1.8 s]",
    "TTS gpt-voice → first sound at 2.5 s [0.3 s]",
  ]);
  const step = bubbles(view)[2];
  await step.unfold();
  assert.deepEqual(step.querySelectorAll(".trace-part").map((head) => head.children[0].textContent),
    ["Arguments", "Result", "What the devices did"]);
});

test("a live turn waits for what comes next, and an ended one for nothing", () => {
  const view = show([request(0), output(1, [lamp])], { live: true, spoken: true });
  const input = "Text LLM input gpt-6-luna · low ← 140 B";
  assert.deepEqual(lines(view), ["STT", input, "Control home Lamp · turn on → …", "Text LLM output …", "TTS …"]);
  view.end();
  assert.deepEqual(lines(view), [input, "! Control home Lamp · turn on → no result", "Text LLM output 1 round [1.0 s]"]);
});

test("a written turn has no speech, and what went wrong stands out", () => {
  const steps = [call("a", "read_home", {}), call("b", "control_home", {}), call("c", "web_search", { query: "News" })];
  assert.deepEqual(lines(show([
    request(0), output(1, steps),
    results(2, { a: { error: "Unavailable." }, b: { applied: [{ outcome: "verified" }, { outcome: "blocked" }] }, c: { answer: "**Nothing** new." } }),
    frame("Request error")(3, { error: "OpenAI could not complete the response." }),
  ])).slice(1), [
    "! Read home → Unavailable. [1.0 s]",
    "! Control home → 1 verified, 1 blocked [1.0 s]",
    "Web search News → Nothing new. [1.0 s]",
    "! Request error → OpenAI could not complete the response.",
    "Text LLM output 1 round [2.0 s]",
  ]);
});

const asked = { state: { message: "How warm is it?", before: ["Hello", "Is it on?"] }, questions: {
  need0: { type: "noul", instructions: "Is this necessary?" }, everything0: { type: "noul", instructions: "Is it all?" },
  room0: { type: "choice", instructions: "Which room?", criteria: { Bedroom: null, "none of these": null } } } };
const choice = { model: "jev-1.16.0", questions: 3, tokens: 5400, ms: 140, tools: 1, devices: 2, google: false, input: asked,
  offered: ["read_home"], others: ["control_home"], listed: ["Climate · Bedroom", "Floor"], likely: { read_home: .9 } };
const selection = frame("Prompt selection");

test("what is chosen and read before the model starts has steps of its own", async () => {
  const view = show([
    selection(.3, choice),
    frame("Calls made ahead")(.31, [call("call_ahead", "read_home", { targets: ["sensor_0123456789ab"] })]),
    results(.32, { call_ahead: { readings: [{ name: "Bedroom", state: 21, unit: "°C" }] } }),
    request(.32), timing(.8, 1), output(.8, [reply]),
  ]);
  view.end();
  assert.deepEqual(lines(view), [
    "Text LLM input gpt-6-luna · low ← 20k tokens, 95% cached",
    "Prompt selection jev-1.16.0 → read home · 2 devices [0.1 s]",
    "Read home → Bedroom 21 °C",
    "Text LLM output 1 round [0.5 s]",
  ]);
  assert.equal(view.element.querySelector(".trace-round").children[0].title, "Before the model");

  // Inside is what the model that chooses was asked, what it said, and what came of it.
  const step = bubbles(view)[1];
  await step.unfold();
  const items = step.querySelectorAll(".trace-item");
  assert.deepEqual(items.map(({ children: [summary] }) => summary.children.slice(0, 2).map((part) => part.textContent)), [
    ["Message", "How warm is it?"], ["Before", "Hello Is it on?"], ["Room", "Bedroom, none of these"],
    ["Questions", "Is this necessary? Is it all?"]]);
  await items[2].unfold();
  assert.deepEqual(JSON.parse(items[2].children.at(-1).textContent), asked.questions.room0);
  assert.deepEqual(step.querySelectorAll(".trace-part").map((head) => head.children[0].textContent), ["Answers", "Chosen"]);
  for (const words of ["Climate · Bedroom", "control_home", "3 questions, 5400 tokens"]) assert.ok(step.textContent.includes(words), words);
});

test("a selection that failed says why, and one from an earlier version is still shown", async () => {
  const chosen = async (data) => {
    const [, step] = bubbles(show([selection(.3, data), request(.3), output(.8, [reply])]));
    await step.unfold();
    return [line(step), step.querySelectorAll(".trace-item").length, step.querySelectorAll(".trace-part").length];
  };
  const { input, google, others, listed, ...before } = choice, { model } = choice;
  assert.deepEqual(await chosen({ model, error: "TypeSafe did not answer in time.", ms: 700, input }),
    ["! Prompt selection jev-1.16.0 → TypeSafe did not answer in time. [0.7 s]", 4, 0]);
  assert.deepEqual(await chosen({ model, error: "Paused: TypeSafe has no credits left." }),
    ["! Prompt selection jev-1.16.0 → Paused: TypeSafe has no credits left.", 0, 0]);
  assert.deepEqual(await chosen({ error: "Late." }), ["! Prompt selection → Late.", 0, 0]);
  assert.deepEqual(await chosen(before), ["Prompt selection jev-1.16.0 → read home · 2 devices [0.1 s]", 0, 2]);
  assert.deepEqual(await chosen({ ...choice, input: { ...asked, state: { message: "Hi" } }, offered: [], devices: 0 }),
    ["Prompt selection jev-1.16.0 → no tools [0.1 s]", 3, 2]);
});

test("the time of a selection is a part of the input's, also when the question goes straight to Google", async () => {
  const said = spoken(9, { stt_model: "scribe", outcome: "answered", tentative_endpoint_ms: 200, stt_final_ms: 300, confirmed_ms: 1000,
    agent_first_text_ms: 1100, agent_finished_ms: 1500, tts_model: "gpt-voice", tts_first_audio_ms: 1400, ttfu_ms: 1500 });
  const rows = async (...frames) => {
    const view = show([...frames, said]), last = bubbles(view).at(-1);
    await last.unfold();
    return [lines(view), last.querySelectorAll(".trace-row").map((row) => row.textContent),
      last.querySelectorAll(".trace-row")[2].querySelectorAll(".other").length];
  };
  const [, thought, grey] = await rows(selection(.5, choice), request(.6), timing(1.5, 1), output(1.5, [reply]));
  assert.deepEqual([thought, grey], [["Pause1.0 s", "STT0.1 s", "Input0.3 s", "Text LLM0.9 s", "TTS0.3 s"], 1]);
  const [told, timed] = await rows(selection(.5, { ...choice, google: true }),
    frame("Calls made ahead")(.5, [call("ask", "google_answer", { question: "Who won?" })]), results(1.1, { ask: { status: "answered" } }),
    frame("Google answer timing")(1.5, { outcome: "complete", model: "gemini-3.8-flash", first_text_ms: 600, done_ms: 1000 }));
  assert.deepEqual(told, [
    "STT scribe [0.1 s]",
    "Prompt selection jev-1.16.0 → a question for Google [0.1 s]",
    "Google answer Who won? → answered [0.6 s]",
    "Google answer timing → complete · gemini-3.8-flash · first text 0.6 s",
    "5 events",
    "TTS gpt-voice → first sound at 1.5 s [0.3 s]",
  ]);
  assert.deepEqual(timed, ["Pause1.0 s", "STT0.1 s", "Input0.2 s", "Google1.0 s", "TTS0.3 s"]);
});

test("a round that only left its timing counts too", () => {
  // After a Google Maps result, neither the request nor the output is kept.
  assert.equal(lines(show([request(0), output(1, [call("map", "search_places", { query: "Coffee" })]),
    results(1.5, { map: { status: "ok" } }), timing(2.5, 2)])).at(-1), "Text LLM output 2 rounds [2.5 s]");
  assert.deepEqual(lines(show([timing(1, 1)])), ["Text LLM output 1 round [0.9 s]"]);
  assert.deepEqual(lines(show([frame("Agent context")(0, {})])), ["1 event"]);
});

test("a bubble that is open stays as it is while the turn goes on", async () => {
  const view = show([request(0)], { live: true });
  const [input] = bubbles(view);
  await input.unfold();
  const [detail] = input.querySelectorAll(".trace-detail"), [catalog] = detail.children;
  await catalog.unfold();
  assert.deepEqual(catalog.querySelectorAll(".debug-token-string").map((token) => token.textContent),
    ['"light_0123456789ab"', '"Lamp"', '"on"']);
  view.append(output(1, [reply]));
  assert.equal(input.querySelector(".trace-detail"), detail);
  assert.equal(catalog.open, true);
});

test("JSON has its colors wherever it stands: after words, before words and inside a string", async () => {
  const text = 'Promises: {"waiting":[{"id":"p_1"}]} More are listed.', arg = { becomes_true: '{"state":"on"}', summary: "Lamp" };
  const input = [{ role: "developer", content: text }, { role: "user", content: "See [1]." }];
  const keys = (node) => node.querySelectorAll(".debug-token-key").map((token) => token.textContent);
  const [given] = bubbles(show([requestFrame(0, { model: "gpt-6-luna", input })]));
  await given.unfold();
  const [promises, words] = given.querySelector(".trace-detail").children;
  await promises.unfold();
  await words.unfold();
  assert.deepEqual(promises.children.slice(1).map((node) => [node.tag, node.textContent]),
    [["p", "Promises:"], ["pre", '{"waiting": [{"id": "p_1"}]}'], ["p", "More are listed."]]);
  assert.deepEqual([keys(promises), keys(words)], [['"waiting":', '"id":'], []]);

  const sheet = debug.create();
  sheet.append({ label: "Event", data: [{ role: "developer", content: text }, call("a", "create_promise", arg)] });
  const [told, asked] = sheet.element.querySelectorAll(".debug-message");
  assert.deepEqual(told.querySelectorAll(".debug-caption").map((node) => node.textContent), ["Promises:", "More are listed."]);
  assert.deepEqual(asked.querySelectorAll(".debug-field").map((field) => [field.textContent, keys(field)]),
    [['becomes_true{\n  "state": "on"\n}', ['"state":']], ["summaryLamp", []]]);
});

test("words from the home and the web are never HTML", async () => {
  const text = '<img src=x onerror="alert(1)">';
  const view = show([request(0), output(1, [call("a", "web_search", { query: text })]), results(2, { a: { answer: "Found " + text } }),
    frame(text)(3, { text })]);
  for (const bubble of bubbles(view)) await bubble.unfold();
  assert.equal(lines(view)[1], "Web search " + text + " → Found " + text + " [1.0 s]");
  assert.equal(lines(view)[2], text + " → " + text);
  const written = (node) => [...(node.html === undefined ? [] : [node.html]), ...node.children.flatMap(written)];
  for (const html of written(view.element)) {
    assert.match(html, /^<svg viewBox="0 0 24 24" aria-hidden="true"><path d="[^"<>]+"\/><\/svg>$/);
  }
});
