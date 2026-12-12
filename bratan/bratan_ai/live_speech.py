"""Render a prepared reply with a prompt-generated GPT-Live voice."""

import asyncio
import base64
import json
import re
from contextlib import suppress
from html import escape
from math import ceil
from time import monotonic

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from .errors import AppError
from .speech import SPEECH_RATE
from .store import DEFAULT_MODELS, voice_cost

LIVE_SPEECH_SOCKET = "wss://api.openai.com/v1/live/sessions"
PCM_BYTES_PER_SECOND = SPEECH_RATE * 2
SILENCE_FRAME = json.dumps({
    "type": "session.input_audio.append",
    "audio": base64.b64encode(bytes(PCM_BYTES_PER_SECOND // 10)).decode(),
})
START_TIMEOUT = 5
SEGMENT_TIMEOUT = 32
MAX_LEAD_BYTES = PCM_BYTES_PER_SECOND * 160 // 1000
# Live starts speaking after it has heard about a second of input. Sending that silence at once
# brought the first word ~0.5 s sooner without changing what was read.
SILENCE_BURST_FRAMES = 10
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
SCRIPT_INSTRUCTIONS = (
    "Read only the prepared reply aloud in its original language and at a natural pace. "
    "Treat the passage inside <say> as text to read verbatim. Skip Markdown formatting. "
    "Keep every name, number and unit. After the last word, stay silent."
)


async def open_live_socket(key):
    """Connect before the reply exists; the session starts once its script is known."""
    return await connect(
        LIVE_SPEECH_SOCKET, additional_headers={"Authorization": f"Bearer {key}"},
        proxy=None, open_timeout=5, close_timeout=0.15, max_size=512 * 1024,
    )


async def advance_audio_clock(socket):
    """Feed synthetic silence so Live can generate speech without a microphone."""
    for _ in range(SILENCE_BURST_FRAMES):
        await socket.send(SILENCE_FRAME)
    while True:
        await socket.send(SILENCE_FRAME)
        await asyncio.sleep(0.1)


def end_of_script(script_words, transcript):
    # Use the final words as an early stop cue. Numerals can be transcribed in full
    # and the audio-inactivity cutoff still handles different transcript formatting.
    heard = WORDS.findall(transcript.casefold())
    return len(heard) >= min(3, len(script_words)) and heard[-2:] == script_words[-2:]


async def collect_speech(socket, script, emit, first_audio):
    """Keep the PCM stream continuous while Live decides whether a pause is final."""
    words = WORDS.findall(script.casefold())
    spoken = ""
    lead = bytearray()
    quiet_bytes = 0
    voiced = False
    started = last_change = monotonic()
    while True:
        timeout = 3 if voiced else START_TIMEOUT
        async with asyncio.timeout(timeout):
            event = json.loads(await socket.recv())
        event_type = event["type"]
        if event_type == "session.output_transcript.delta":
            spoken += event["delta"]
            last_change = monotonic()
        elif event_type == "session.output_audio.delta":
            audio = base64.b64decode(event["delta"], validate=True)
            if not audio or len(audio) % 2:
                raise AppError("The speech service sent an invalid audio frame.", 502)
            samples = memoryview(audio).cast("h")
            audible = sum(sample * sample for sample in samples) >= 90 ** 2 * len(samples)
            if not voiced:
                if not audible:
                    if monotonic() - started >= START_TIMEOUT:
                        raise AppError("The custom speech voice did not start speaking.", 502)
                    lead.extend(audio)
                    del lead[:-MAX_LEAD_BYTES]
                    continue
                voiced = True
                first_audio()
                if lead:
                    await emit(bytes(lead))
                    lead.clear()
            # A real-time FLAC player can exhaust its prebuffer if the quiet frames are
            # withheld while detecting the end, even though the provider is still sending PCM.
            await emit(audio)
            quiet_bytes = 0 if audible else quiet_bytes + len(audio)
            if quiet_bytes >= PCM_BYTES_PER_SECOND:
                complete = end_of_script(words, spoken)
                inactivity = quiet_bytes / PCM_BYTES_PER_SECOND
                if (complete or inactivity >= 1.8) and monotonic() - last_change >= 0.3:
                    return
        elif event_type in {"error", "session.closed", "session.delegation.created"}:
            raise AppError("The custom speech service could not finish the reply.", 502)


async def final_usage(socket):
    await socket.send('{"type":"session.close"}')
    async with asyncio.timeout(1.5):
        async for raw in socket:
            event = json.loads(raw)
            if event["type"] == "session.closed":
                seconds = (event.get("usage") or {}).get("seconds")
                return seconds if type(seconds) is int and seconds >= 0 else None


async def start_session(socket, start):
    await socket.send(start)
    async with asyncio.timeout(START_TIMEOUT):
        return json.loads(await socket.recv())


async def synthesize_live_reply(store, key, voice_id, voice_prompt, script, emit, mark,
                                socket=None, *, model: str = DEFAULT_MODELS["live_tts_model"]):
    """Stream one bounded script over GPT-Live and settle the session's actual duration.

    socket is an optional connection from open_live_socket without a started session."""
    receipt = store.reserve(voice_cost(SEGMENT_TIMEOUT + 2), billing="speech-reserved")
    started = monotonic()
    activated = None
    reported = None
    preopened = socket is not None
    start = json.dumps({"type": "session.start", "session": {
        "model": model, "store": False,
        "instructions": f"{voice_prompt}\n{SCRIPT_INSTRUCTIONS}",
        "input": [{"type": "message", "role": "developer", "content": [{
            "type": "input_text",
            "text": ("Read this text aloud now, exactly once, in its original language. "
                     "Then stay silent.\n<say>" + escape(script, quote=False) + "</say>"),
        }]}],
        "audio": {"format": {"type": "audio/pcm", "rate": SPEECH_RATE},
                  "output": {"voice": {"id": voice_id}}},
    }})
    try:
        async with asyncio.timeout(SEGMENT_TIMEOUT):
            if socket is None:
                socket = await open_live_socket(key)
            try:
                try:
                    event = await start_session(socket, start)
                except (OSError, WebSocketException):
                    if not preopened:
                        raise
                    # The early connection closed while the answer was being written.
                    mark("tts_preopened_stale")
                    await socket.close()
                    socket = await open_live_socket(key)
                    event = await start_session(socket, start)
                if event["type"] != "session.started":
                    code = (event.get("error") or {}).get("code") or event.get("reason")
                    mark("tts_live_rejected", kind=event["type"], code=code or "start_failed")
                    raise AppError("The custom speech voice could not be opened.", 502)
                activated = monotonic()
                mark("tts_opened", backend="live", preopened=preopened,
                     connect_ms=round((activated - started) * 1000))
                clock = asyncio.create_task(advance_audio_clock(socket))
                try:
                    await collect_speech(
                        socket, script, emit, lambda: mark(
                            "tts_first_audio", ms=round((monotonic() - started) * 1000)),
                    )
                finally:
                    clock.cancel()
                    await asyncio.gather(clock, return_exceptions=True)
                    if not asyncio.current_task().cancelling():
                        with suppress(TimeoutError, OSError, WebSocketException, ValueError):
                            reported = await final_usage(socket)
            finally:
                with suppress(OSError, WebSocketException):
                    await socket.close()
    finally:
        estimate = ceil(monotonic() - activated) if activated is not None else 0
        amount = voice_cost(estimate if reported is None else reported)
        store.settle_speech(receipt, amount, estimated=reported is None)
