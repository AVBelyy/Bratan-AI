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
    createDebugTrace() { return { append() {} }; },
    ...overrides,
  });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/voice.js"), "utf8"), context);
  return context;
}

test("the same turn result updates its reply without a duplicate bubble", () => {
  const messages = [];
  const context = loadVoice({
    addMessage(role, text) {
      const message = { container: {}, text, setText(value) { this.text = value; } };
      messages.push(message);
      return message;
    },
  });
  const placements = [];
  const call = { turn: {
    id: "first", frames: [], input: { container: { after: (node) => placements.push(node) } },
  } };
  const show = vm.runInContext("showVoiceResult", context);
  show(call, { id: "first", text: "Saved." });
  show(call, { id: "older", text: "Stale." });
  show(call, { id: "first", text: "Saved the preference." });
  assert.equal(messages.length, 1);
  assert.equal(messages[0].text, "Saved the preference.");
  assert.deepEqual(placements, [messages[0].container]);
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

test("the browser plays one continuous clip after the final PCM packet", () => {
  const events = [];
  const samples = new Float32Array(3);
  const source = { connect() {}, start() { events.push("start"); } };
  const call = { sources: new Set(), context: {
    createBuffer(channels, length, rate) {
      assert.deepEqual([channels, length, rate], [1, 3, 24000]);
      return { getChannelData: () => samples };
    },
    createBufferSource: () => source,
  } };
  const context = loadVoice({ call });
  vm.runInContext(`voiceCall = call;
    handleVoiceEvent(call, { type: "reply" });
    queueVoiceAudio(call, new Uint8Array([0, 64]).buffer);
    queueVoiceAudio(call, new Uint8Array([0, 128, 0, 0]).buffer);`, context);
  assert.deepEqual(events, []);
  vm.runInContext('handleVoiceEvent(call, { type: "audio_end" });', context);
  assert.deepEqual(events, ["start"]);
  assert.deepEqual([...samples], [0.5, -1, 0]);
});
