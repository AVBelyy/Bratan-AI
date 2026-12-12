"use strict";

const VOICE_INPUT_RATE = 16000;
const VOICE_OUTPUT_RATE = 24000;
const MAX_VOICE_AUDIO_BYTES = VOICE_OUTPUT_RATE * 2 * 100;
// Reply audio streams in while it is synthesized. Start once a little is buffered so later
// chunks arrive before the scheduled audio runs out.
const VOICE_START_BYTES = VOICE_OUTPUT_RATE * 2 * 0.3;
const VOICE_SCHEDULE_LEAD = 0.05;
let voiceCall;

function setVoicePhase(call, phase) {
  call.phase = phase;
  call.chunks = [];
  call.captured = 0;
  call.stream?.getAudioTracks().forEach((track) => { track.enabled = phase === "listening"; });
  voiceReplyPlaying = phase === "playing";
  syncComposer();
}

function resumeVoice(call, afterPlayback = false, status = "Listening…") {
  if (voiceCall !== call || call.phase === "ending" || call.phase === "resuming") return;
  setVoicePhase(call, "resuming");
  if (afterPlayback) call.socket.send("playback_finished");
  // Give the speaker's tail a moment to decay before enabling the microphone.
  call.resumeTimer = setTimeout(() => {
    if (voiceCall !== call || call.phase !== "resuming") return;
    call.socket.send("listen");
    setVoicePhase(call, "listening");
    showStatus("chat", status);
  }, afterPlayback ? 180 : 0);
}

function stopVoiceReply() {
  const call = voiceCall;
  if (call?.phase !== "playing") return;
  resumeVoice(call, true);
  for (const source of call.sources) source.stop();
  call.sources.clear();
  call.audioChunks = [];
}

function queueVoiceAudio(call, bytes) {
  if (call.phase !== "playing") return;
  if (!bytes.byteLength || bytes.byteLength % 2
      || call.audioBytes + bytes.byteLength > MAX_VOICE_AUDIO_BYTES) {
    clearVoice(call, "The voice connection sent invalid audio.");
    return;
  }
  call.audioBytes += bytes.byteLength;
  if (call.playhead === undefined) {
    call.audioChunks.push(bytes);
    call.pendingBytes += bytes.byteLength;
    if (call.pendingBytes >= VOICE_START_BYTES) playVoiceAudio(call);
  } else {
    scheduleVoiceAudio(call, bytes);
  }
}

function scheduleVoiceAudio(call, bytes) {
  const context = call.context;
  const pcm = new DataView(bytes);
  const buffer = context.createBuffer(1, pcm.byteLength / 2, VOICE_OUTPUT_RATE);
  const samples = buffer.getChannelData(0);
  for (let offset = 0, position = 0; offset < pcm.byteLength; offset += 2) {
    samples[position++] = pcm.getInt16(offset, true) / 32768;
  }
  const now = context.currentTime ?? 0;
  let start = call.playhead;
  if (start < now + VOICE_SCHEDULE_LEAD) {
    if (call.sources.size) call.underruns = (call.underruns ?? 0) + 1;
    start = now + VOICE_SCHEDULE_LEAD;
  }
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  call.sources.add(source);
  source.onended = () => {
    call.sources.delete(source);
    if (call.phase === "playing" && call.audioEnded && !call.sources.size) resumeVoice(call, true);
  };
  source.start(start);
  call.playhead = start + buffer.duration;
}

function playVoiceAudio(call) {
  if (call.phase !== "playing" || call.playhead !== undefined) return;
  if (!call.audioBytes) {
    clearVoice(call, "No reply audio was received.");
    return;
  }
  call.playhead = 0;
  const pending = call.audioChunks;
  call.audioChunks = [];
  call.pendingBytes = 0;
  for (const bytes of pending) scheduleVoiceAudio(call, bytes);
  if (call.socket?.readyState === 1) call.socket.send("playback_started"); // OPEN
  showStatus("chat", "Speaking…");
}

function showVoiceResult(call, { id, text, response_sent_at: responseSentAt }) {
  const turn = call.turn;
  if (turn?.id !== id) return;
  if (!turn.output) {
    turn.output = addMessage("assistant", text, responseSentAt);
    turn.input.container.after(turn.output.container);
    const trace = createDebugTrace(turn.output.container);
    for (const frame of turn.frames) trace.append(frame);
  } else {
    turn.output.setText(text);
  }
  scrollConversation();
}

function clearVoice(call, message) {
  if (voiceCall !== call) return;
  voiceCall = undefined;
  voiceActive = false;
  voiceReplyPlaying = false;
  call.phase = "ending";
  clearTimeout(call.closeTimer);
  clearTimeout(call.resumeTimer);
  call.stream?.getTracks().forEach((track) => track.stop());
  call.node?.disconnect();
  if (call.socket && call.socket.readyState < WebSocket.CLOSING) call.socket.close();
  call.context?.close().catch(() => {});
  syncComposer();
  showStatus("chat", message);
  refreshStatus().catch(() => {});
  refreshThreads().catch(() => {});
}

function endVoice() {
  const call = voiceCall;
  if (!call || call.phase === "ending") return;
  setVoicePhase(call, "ending");
  call.stream?.getTracks().forEach((track) => track.stop());
  for (const source of call.sources) source.stop();
  call.sources.clear();
  if (call.socket?.readyState !== WebSocket.OPEN) {
    clearVoice(call, "Voice session ended.");
    return;
  }
  call.socket.send("stop");
  showStatus("chat", "Ending voice session…");
  call.closeTimer = setTimeout(() => clearVoice(call, "Voice session ended."), 30000);
}

function handleVoiceEvent(call, { type, value }) {
  if (call.phase === "ending" && !["turn_result", "debug", "review", "error", "closed"].includes(type)) return;
  switch (type) {
    case "ready":
      setVoicePhase(call, "listening");
      showStatus("chat", "Listening…");
      break;
    case "speech_started":
      showStatus("chat", "Listening…");
      break;
    case "processing":
      setVoicePhase(call, "processing");
      showStatus("chat", "Processing your request…");
      break;
    case "input":
      call.turn = { id: value.id, input: addMessage("user", value.text, value.created), frames: [] };
      el("deep").checked = false;
      scrollConversation();
      break;
    case "turn_result":
      showVoiceResult(call, value);
      break;
    case "reply":
      call.audioChunks = [];
      call.audioBytes = 0;
      call.pendingBytes = 0;
      call.playhead = undefined;
      call.audioEnded = false;
      setVoicePhase(call, "playing");
      break;
    case "audio_end":
      call.audioEnded = true;
      if (call.playhead === undefined) playVoiceAudio(call);
      else if (call.phase === "playing" && !call.sources.size) resumeVoice(call, true);
      break;
    case "no_speech":
      resumeVoice(call, false, value);
      break;
    case "debug":
      call.turn?.frames.push(value);
      break;
    case "review":
      addReview(value);
      break;
    case "warning":
      showStatus("chat", value);
      break;
    case "error":
      clearVoice(call, value);
      break;
    case "closed":
      clearVoice(call, value?.reason === "idle" ? "Voice session ended after silence."
        : value?.reason === "session_limit" ? "Voice session reached its time limit."
          : "Voice session ended.");
      break;
  }
}

async function startVoice() {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    showStatus("chat", "Open Home Assistant over HTTPS to use your microphone.");
    return;
  }
  el("playback").pause();
  el("playback").hidden = true;
  const call = { sources: new Set(), phase: "connecting" };
  voiceCall = call;
  voiceActive = true;
  setVoicePhase(call, "connecting");
  showStatus("chat", "Waiting for microphone permission…");
  try {
    const Audio = window.AudioContext || window.webkitAudioContext;
    const context = call.context = new Audio();
    const started = context.resume();
    started.catch(() => {});
    const microphone = navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    }).then((stream) => {
      if (voiceCall === call && call.phase !== "ending") {
        stream.getAudioTracks().forEach((track) => { track.enabled = false; });
        call.stream = stream;
      } else stream.getTracks().forEach((track) => track.stop());
      return stream;
    });
    let permissionTimer;
    let stream;
    try {
      stream = await Promise.race([microphone, new Promise((_, reject) => {
        permissionTimer = setTimeout(() => reject(new Error("Microphone permission timed out.")), 20000);
      })]);
    } finally {
      clearTimeout(permissionTimer);
    }
    if (voiceCall !== call) return;
    showStatus("chat", "Connecting voice…");
    await started;
    await context.audioWorklet.addModule("static/recorder.js");
    if (voiceCall !== call) return;
    const { ticket } = await (await post("voice-ticket", {
      thread_id: activeThreadId, debug: el("debug").checked, deep: el("deep").checked,
    })).json();
    if (voiceCall !== call) return;

    const url = new URL("api/voice-audio", document.baseURI);
    url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
    const socket = call.socket = new WebSocket(url, ["bratan-voice", ticket]);
    socket.binaryType = "arraybuffer";
    call.node = new AudioWorkletNode(context, "bratan-recorder", {
      channelCount: 1, channelCountMode: "explicit", numberOfOutputs: 0,
      processorOptions: { targetRate: VOICE_INPUT_RATE },
    });
    call.node.port.onmessage = (event) => {
      if (call.phase !== "listening" || socket.readyState !== WebSocket.OPEN) return;
      call.chunks.push(new Uint8Array(event.data));
      call.captured += event.data.byteLength;
      if (call.captured < 1280) return; // 40 ms of 16 kHz PCM
      if (socket.bufferedAmount > 24_000) {
        clearVoice(call, "The microphone connection fell behind.");
        return;
      }
      const frame = new Uint8Array(call.captured);
      let offset = 0;
      for (const chunk of call.chunks) {
        frame.set(chunk, offset);
        offset += chunk.length;
      }
      socket.send(frame);
      call.chunks = [];
      call.captured = 0;
    };
    call.source = context.createMediaStreamSource(stream);
    call.source.connect(call.node);
    socket.onmessage = (event) => {
      if (voiceCall !== call) return;
      if (event.data instanceof ArrayBuffer) queueVoiceAudio(call, event.data);
      else handleVoiceEvent(call, JSON.parse(event.data));
    };
    socket.onclose = () => clearVoice(call, call.phase === "ending"
      ? "Voice session ended." : "The voice connection closed.");
    socket.onerror = () => clearVoice(call, "Voice could not connect through Home Assistant.");
  } catch (error) {
    clearVoice(call, error.name === "NotAllowedError" ? "Microphone access was denied." : error.message);
  }
}

window.addEventListener("pagehide", () => {
  if (voiceCall) clearVoice(voiceCall, "");
});
