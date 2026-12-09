"use strict";

const LIVE_RATE = 24000;
let liveCall;

function appendLiveCaption(call, role, text, fresh = false) {
  if (!text) return;
  if (!call.caption[role] || fresh) call.caption[role] = addMessage(role, "");
  call.caption[role].appendText(text);
  scrollConversation();
}

function showLiveResult(call, { id, text }) {
  if (!call.results.has(id)) {
    const message = addMessage("assistant", text);
    call.results.set(id, message);
    call.inputs.get(id)?.container.after(message.container);
  } else call.results.get(id).setText(text);
  scrollConversation();
}

function playLiveAudio(call, bytes) {
  const context = call.context;
  const pcm = new DataView(bytes);
  if (!pcm.byteLength || pcm.byteLength % 2) return;
  const now = context.currentTime;
  if (call.nextAudio > now + 0.8) {
    // Keep a lagging tab from playing stale speech when it catches up.
    for (const source of call.sources) source.stop();
    call.sources.clear();
    call.nextAudio = now + 0.03;
  }
  const buffer = context.createBuffer(1, pcm.byteLength / 2, LIVE_RATE);
  const samples = buffer.getChannelData(0);
  for (let index = 0; index < samples.length; index++) {
    samples[index] = pcm.getInt16(index * 2, true) / 32768;
  }
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  source.onended = () => call.sources.delete(source);
  call.sources.add(source);
  const start = Math.max(now + 0.025, call.nextAudio);
  source.start(start);
  call.nextAudio = start + buffer.duration;
}

async function clearLive(call, message) {
  if (liveCall !== call) return;
  liveCall = undefined;
  liveActive = false;
  clearTimeout(call.closeTimer);
  call.stream?.getTracks().forEach((track) => track.stop());
  for (const source of call.sources) {
    try { source.stop(); } catch { /* Finished between events. */ }
  }
  call.node?.disconnect();
  if (call.socket && call.socket.readyState < WebSocket.CLOSING) call.socket.close();
  await call.context?.close().catch(() => {});
  syncComposer();
  showStatus("chat", message);
  refreshStatus().catch(() => {});
  if (activeThreadId) refreshThreads().catch(() => {});
}

function stopLive() {
  const call = liveCall;
  if (!call || call.stopping) return;
  call.stopping = true;
  call.userStopped = true;
  call.stream?.getTracks().forEach((track) => track.stop());
  for (const source of call.sources) source.stop();
  call.sources.clear();
  if (call.socket?.readyState !== WebSocket.OPEN) {
    clearLive(call, "Live ended.");
    return;
  }
  call.socket.send("stop");
  showStatus("chat", "Ending Live call…");
  call.closeTimer = setTimeout(() => clearLive(call,
    "Voice closed. Check the conversation for any pending command result."), 32000);
}

async function startLive() {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    showStatus("chat", "Open Home Assistant over HTTPS to start a Live call.");
    return;
  }
  el("playback").pause();
  el("playback").hidden = true;
  const call = {
    sources: new Set(), nextAudio: 0, caption: {}, chunks: [], captured: 0, ready: false,
    trace: createDebugTrace(), results: new Map(), inputs: new Map(),
  };
  liveCall = call;
  liveActive = true;
  syncComposer();
  showStatus("chat", "Waiting for microphone permission…");
  try {
    const Audio = window.AudioContext || window.webkitAudioContext;
    let context;
    try { context = new Audio({ sampleRate: LIVE_RATE }); }
    catch { context = new Audio(); }
    call.context = context;
    const started = context.resume();
    started.catch(() => {});
    const microphone = navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    }).then((stream) => {
      if (liveCall === call) call.stream = stream;
      else stream.getTracks().forEach((track) => track.stop());
      return stream;
    });
    let permissionTimer;
    let stream;
    try {
      stream = await Promise.race([microphone, new Promise((_, reject) => {
        permissionTimer = setTimeout(() => reject(new Error(
          "Microphone permission timed out. Allow microphone access for this site and try Record again.",
        )), 20000);
      })]);
    } finally {
      clearTimeout(permissionTimer);
    }
    if (liveCall !== call) return;
    showStatus("chat", "Connecting to OpenAI Live…");
    await started;
    await context.audioWorklet.addModule("static/recorder.js");
    if (liveCall !== call) return;
    const { ticket } = await (await post("live-ticket", { thread_id: activeThreadId, debug: el("debug").checked })).json();
    if (liveCall !== call) return;

    const url = new URL("api/live-audio", document.baseURI);
    url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(url, ["bratan-audio", ticket]);
    call.socket = socket;
    socket.binaryType = "arraybuffer";
    call.node = new AudioWorkletNode(context, "bratan-recorder", {
      channelCount: 1, channelCountMode: "explicit", numberOfOutputs: 0,
      processorOptions: { targetRate: LIVE_RATE },
    });
    call.node.port.onmessage = (event) => {
      if (!call.ready || call.stopping || socket.readyState !== WebSocket.OPEN) return;
      call.chunks.push(new Uint8Array(event.data));
      call.captured += event.data.byteLength;
      if (call.captured < 1920) return;
      if (socket.bufferedAmount > 24_000) {
        clearLive(call, "Live ended because the microphone connection fell behind.");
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
      if (liveCall !== call) return;
      if (event.data instanceof ArrayBuffer) {
        if (!call.stopping) playLiveAudio(call, event.data);
        return;
      }
      const data = JSON.parse(event.data);
      if (data.type === "ready") {
        call.ready = true;
        showStatus("chat", "Live · microphone on · " + data.value.idle_seconds
          + " seconds silence · " + data.value.max_seconds / 60 + " minute call limit");
      } else if (data.type === "input") {
        appendLiveCaption(call, "user", data.value.text, data.value.new);
        call.inputs.set(data.value.id, call.caption.user);
        if (data.value.new) call.caption.assistant = undefined;
      } else if (data.type === "output") {
        appendLiveCaption(call, "assistant", data.value);
      } else if (data.type === "result") {
        appendLiveCaption(call, "assistant", data.value, true);
      } else if (data.type === "turn_result") {
        showLiveResult(call, data.value);
        showStatus("chat", "Live · listening");
      } else if (data.type === "work") {
        showStatus("chat", "Live · processing your request…");
      } else if (data.type === "interrupt") {
        for (const source of call.sources) source.stop();
        call.sources.clear();
        call.nextAudio = call.context.currentTime;
      } else if (data.type === "debug") {
        call.trace.append(data.value);
      } else if (data.type === "review") {
        addReview(data.value);
      } else if (data.type === "warning") {
        showStatus("chat", data.value);
      } else if (data.type === "ending") {
        call.stopping = true;
        call.stream?.getTracks().forEach((track) => track.stop());
        showStatus("chat", data.value.backend_pending
          ? "Closing Live · waiting for the pending command result…" : "Closing Live…");
      } else if (data.type === "error") {
        clearLive(call, data.value);
      } else if (data.type === "closed") {
        clearLive(call, data.value?.message || "Live ended.");
      }
    };
    socket.onclose = () => clearLive(call, call.userStopped ? "Live ended by request."
      : call.ready ? "Live connection was interrupted." : "Live could not connect.");
    socket.onerror = () => clearLive(call, "Live could not connect through Home Assistant.");
  } catch (error) {
    await clearLive(call, error.name === "NotAllowedError"
      ? "Microphone access was denied." : error.message);
  }
}

window.addEventListener("pagehide", () => {
  if (liveCall) stopLive();
});
