"""One request and one playback at a time on a paired speaker."""

import asyncio
import logging
import os
import struct
from collections import deque
from time import monotonic

from websockets.exceptions import ConnectionClosed, WebSocketException

from .errors import AppError
from .journal import HOUSEHOLD
from .speech import stream_reply, transcribe
from .voice import VoiceConversation, VoiceTurn

LOGGER = logging.getLogger("uvicorn.error").getChild("speaker")
MIC_RATE = 16_000
MIC_BLOCK = MIC_RATE * 2 // 50  # 20 ms of mono PCM
ONSET_BLOCKS = 4
MAX_REQUEST_BLOCKS = 25 * 50
PLAYBACK_TIMEOUT = 90
FOLLOW_UP_TIMEOUT = 7


class Utterance:
    """Keep a little lead-in, then close on the configured amount of quiet."""

    def __init__(self, pause_ms):
        self.pause_blocks = (pause_ms + 19) // 20
        self.lead_in = deque(maxlen=15)
        self.remainder = bytearray()
        self.audio = bytearray()
        self.onset = 0
        self.quiet = 0

    def feed(self, data):
        self.remainder.extend(data)
        while len(self.remainder) >= MIC_BLOCK:
            block = bytes(self.remainder[:MIC_BLOCK])
            del self.remainder[:MIC_BLOCK]
            samples = struct.unpack("<320h", block)
            loud = sum(sample * sample for sample in samples) > len(samples) * 300**2
            if not self.audio:
                self.lead_in.append(block)
                self.onset = self.onset + 1 if loud else max(0, self.onset - 1)
                if self.onset >= ONSET_BLOCKS:
                    self.audio.extend(b"".join(self.lead_in))
                continue
            self.audio.extend(block)
            self.quiet = 0 if loud else self.quiet + 1
            if self.quiet >= self.pause_blocks or len(self.audio) >= MAX_REQUEST_BLOCKS * MIC_BLOCK:
                # Keep 160 ms of the trailing silence for low-energy final syllables.
                trim = max(0, self.quiet - 8) * MIC_BLOCK
                return bytes(self.audio[:len(self.audio) - trim])
        return None


class SpeakerSession(VoiceConversation):
    def __init__(self, socket, app):
        super().__init__(socket, app, HOUSEHOLD, household=True)
        settings = app.store.settings()
        self.pause_ms = settings["live_pause_ms"]
        self.idle_seconds = settings["live_idle_seconds"]
        self.max_seconds = settings["live_max_seconds"]

    async def microphone(self):
        utterance = Utterance(self.pause_ms)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.idle_seconds
        while True:
            remaining = 4 if utterance.audio else max(0, deadline - loop.time())
            async with asyncio.timeout(remaining):
                message = await self.browser.receive()
            data = message.get("bytes")
            if data is None:
                raise EndCall("stopped")
            if not 2 <= len(data) <= 8192 or len(data) % 2:
                raise AppError("Invalid speaker microphone frame.")
            speech_started = bool(utterance.audio)
            audio = utterance.feed(data)
            if not speech_started and utterance.audio:
                await self.send("speech_started")
            if audio is not None:
                await self.send("processing")
                return audio

    async def expect(self, *events):
        while True:
            message = await self.browser.receive()
            if message["type"] == "websocket.disconnect" or message.get("text") == "stop":
                raise EndCall("stopped")
            if message.get("text") in events:
                return message["text"]

    async def render(self, key, result, timings):
        audio_started = False
        captured, transcribed, answered = timings

        async def emit(data):
            nonlocal audio_started
            if not audio_started:
                LOGGER.info(
                    "Speaker turn timing: transcription %.0f ms, text %.0f ms, "
                    "synthesis to first PCM %.0f ms",
                    (transcribed - captured) * 1000, (answered - transcribed) * 1000,
                    (monotonic() - answered) * 1000,
                )
                await self.send("reply", result[:500])
                audio_started = True
            await self.browser.send_bytes(data)

        try:
            await stream_reply(self.app.store, key, result, emit)
        except (AppError, OSError, ValueError, TimeoutError, WebSocketException) as error:
            if not audio_started:
                raise
            LOGGER.warning("Speaker synthesis ended early (%s)", type(error).__name__)
        await self.send("audio_end")

    async def playback(self, key, result, timings):
        render = asyncio.create_task(self.render(key, result, timings))
        player = asyncio.create_task(self.expect("playback_finished", "listen"))
        try:
            async with asyncio.timeout(PLAYBACK_TIMEOUT):
                done, _ = await asyncio.wait((render, player), return_when=asyncio.FIRST_COMPLETED)
                if render in done:
                    render.result()
                event = await player
                if not render.done():
                    render.cancel()
                    await asyncio.gather(render, return_exceptions=True)
            if event == "playback_finished":
                async with asyncio.timeout(FOLLOW_UP_TIMEOUT):
                    await self.expect("listen")
        finally:
            for task in (render, player):
                task.cancel()
            await asyncio.gather(render, player, return_exceptions=True)

    async def conversation(self, key):
        await self.send("ready")
        while True:
            audio = await self.microphone()
            captured = monotonic()
            transcript = await transcribe(self.app.store, key, audio, MIC_RATE)
            transcribed = monotonic()
            if not transcript:
                # An empty recognition uses the same native playback-to-listening transition.
                await self.send("no_speech")
                async with asyncio.timeout(FOLLOW_UP_TIMEOUT):
                    await self.expect("listen")
                continue
            turn = VoiceTurn(text=transcript)
            self.begin_turn(turn)
            answer = asyncio.create_task(self.answer(turn, list(self.history)))
            try:
                await asyncio.shield(answer)
            except asyncio.CancelledError:
                # The call can reach its limit after a device action was dispatched.
                await asyncio.gather(answer, return_exceptions=True)
                raise
            await self.playback(key, turn.result, (captured, transcribed, monotonic()))

    async def run(self):
        key = self.app.store.read_key() or os.getenv("OPENAI_API_KEY")
        if not key:
            await self.send("error", "Add an OpenAI API key in Secrets first.")
            return
        deadline = asyncio.timeout(self.max_seconds)
        try:
            async with deadline:
                await self.conversation(key)
        except EndCall as stop:
            await self.send("closed", {"reason": str(stop)})
        except TimeoutError:
            await self.send("closed", {"reason": "session_limit" if deadline.expired() else "idle"})
        except AppError as error:
            await self.send("error", str(error))
        except (ConnectionClosed, OSError, ValueError, WebSocketException) as error:
            LOGGER.warning("Paired speaker session ended (%s)", type(error).__name__)
            await self.send("error", "The speaker audio connection was interrupted.")


class EndCall(Exception):
    """A local stop or disconnect ended the conversation."""
