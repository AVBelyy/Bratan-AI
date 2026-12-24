const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const vm = require("node:vm");

function loadVoice(overrides = {}) {
  const context = vm.createContext({
    window: { addEventListener() {} },
    voiceReplyPlaying: false,
    syncComposer() {},
    showStatus() {},
    scrollConversation() {},
    debugTraces: false,
    refreshThreads: async () => {},
    ...overrides,
  });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/voice.js"), "utf8"), context);
  return context;
}

test("a turn's trace grows between its words and its reply, and a stale result changes nothing", () => {
  const messages = [], traces = [];
  const context = loadVoice({
    addMessage(role, text) {
      const message = { role, text, container: {}, setText(value) { this.text = value; }, setTimestamp() {} };
      messages.push(message);
      return message;
    },
    createDebugTrace(anchor, options) {
      const trace = { anchor, live: options.live, frames: [], append(frame) { this.frames.push(frame); }, end() { this.live = false; } };
      traces.push(trace);
      return trace;
    },
    call: {},
  });
  const receive = (type, value) => {
    context.event = { type, value };
    vm.runInContext("voiceCall = call; handleVoiceEvent(call, event);", context);
  };
  receive("input", { id: "first", text: "Remember it" });
  receive("debug", "request");
  assert.deepEqual(messages.map(({ role, text }) => [role, text]), [["user", "Remember it"], ["assistant", ""]]);
  assert.equal(traces[0].anchor, messages[1].container);
  assert.deepEqual(traces[0].frames, ["request"], "shown before the reply");
  receive("turn_result", { id: "first", text: "Saved." });
  receive("turn_result", { id: "older", text: "Stale." });
  assert.equal(messages[1].text, "Saved.");
  receive("turn_result", { id: "first", text: "Saved the preference." });
  receive("debug", "timing");
  receive("input", { id: "second", text: "Thanks" });
  assert.deepEqual(messages.map(({ text }) => text), ["Remember it", "Saved the preference.", "Thanks", ""]);
  assert.deepEqual(traces.map(({ frames, live }) => [frames, live]), [[["request", "timing"], false], [[], true]]);
});

test("stopping playback gates the microphone until the same session resumes", () => {
  const timers = [];
  const track = { enabled: true };
  const commands = [];
  let stopped = 0;
  const call = {
    phase: "listening", stream: { getAudioTracks: () => [track] },
    socket: { send: (command) => commands.push(command) },
    sources: new Set([{ stop: () => { stopped++; } }]),
  };
  const context = loadVoice({
    call, setTimeout: (callback) => timers.push(callback),
    el: () => ({ checked: false }),
  });
  vm.runInContext(`voiceCall = call;
    handleVoiceEvent(call, { type: "processing" });
    handleVoiceEvent(call, { type: "reply" });`, context);
  assert.equal(track.enabled, false);
  vm.runInContext('stopVoiceReply(); handleVoiceEvent(call, { type: "audio_end" });', context);
  assert.equal(stopped, 1);
  assert.deepEqual(commands, ["playback_finished"]);
  assert.equal(track.enabled, false);
  assert.equal(timers.length, 1);
  timers.shift()();
  assert.deepEqual(commands, ["playback_finished", "listen"]);
  assert.equal(track.enabled, true);
});

function audioContext(events, created) {
  return {
    currentTime: 10,
    destination: {},
    createBuffer(channels, length, rate) {
      assert.equal(channels, 1);
      assert.equal(rate, 24000);
      const samples = new Float32Array(length);
      created.push(samples);
      return { duration: length / rate, getChannelData: () => samples };
    },
    createBufferSource() {
      const source = {
        connect() {},
        start(when) { events.push(["start", when]); },
        stop() { events.push(["stop"]); },
      };
      return source;
    },
  };
}

test("a short reply waits for its last packet, then plays its chunks back to back", () => {
  const events = [];
  const created = [];
  const commands = [];
  const call = {
    sources: new Set(), context: audioContext(events, created),
    socket: { readyState: 1, send: (command) => commands.push(command) },
  };
  let refreshed = 0;
  const context = loadVoice({ call, refreshThreads: async () => { refreshed++; } });
  vm.runInContext(`voiceCall = call;
    handleVoiceEvent(call, { type: "reply" });
    queueVoiceAudio(call, new Uint8Array([0, 64]).buffer);
    queueVoiceAudio(call, new Uint8Array([0, 128, 0, 0]).buffer);`, context);
  assert.deepEqual(events, []);
  assert.equal(refreshed, 0);
  vm.runInContext('handleVoiceEvent(call, { type: "audio_end" });', context);
  assert.equal(refreshed, 1, "the reply's speech is settled: show the thread's new cost");
  assert.deepEqual(created.map((samples) => [...samples]), [[0.5], [-1, 0]]);
  assert.equal(events.length, 2);
  assert.equal(events[0][1], 10.05);
  assert.ok(Math.abs(events[1][1] - (10.05 + 1 / 24000)) < 1e-9);
  assert.deepEqual(commands, ["playback_started"]);
});

test("a longer reply starts before its last packet and resumes listening after the end", () => {
  const events = [];
  const created = [];
  const commands = [];
  const timers = [];
  const track = { enabled: false };
  const call = {
    sources: new Set(), context: audioContext(events, created),
    stream: { getAudioTracks: () => [track] },
    socket: { readyState: 1, send: (command) => commands.push(command) },
  };
  const context = loadVoice({ call, setTimeout: (callback) => timers.push(callback) });
  vm.runInContext(`voiceCall = call;
    handleVoiceEvent(call, { type: "reply" });
    queueVoiceAudio(call, new Uint8Array(24000 * 2 * 0.2).buffer);`, context);
  assert.deepEqual(events, []);
  vm.runInContext("queueVoiceAudio(call, new Uint8Array(24000 * 2 * 0.2).buffer);", context);
  assert.equal(events.length, 2, "playback starts once 0.3 s is buffered");
  assert.deepEqual(commands, ["playback_started"]);
  vm.runInContext("queueVoiceAudio(call, new Uint8Array(4800).buffer);", context);
  assert.equal(events.length, 3, "later chunks are scheduled immediately");
  assert.ok(Math.abs(events[2][1] - (10.05 + 0.4)) < 1e-9);
  vm.runInContext('handleVoiceEvent(call, { type: "audio_end" });', context);
  for (const source of [...call.sources]) source.onended();
  assert.deepEqual(commands, ["playback_started", "playback_finished"]);
  timers.shift()();
  assert.deepEqual(commands, ["playback_started", "playback_finished", "listen"]);
  assert.equal(track.enabled, true);
});
