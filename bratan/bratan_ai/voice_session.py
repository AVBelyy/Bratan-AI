"""One request and one playback at a time for dashboard and room microphones."""

import asyncio
import logging
import os
import struct
from collections import deque
from math import sqrt
from time import monotonic

from starlette.websockets import WebSocketDisconnect
from websockets.exceptions import ConnectionClosed, WebSocketException

from .errors import AppError
from .speech import MAX_SPEECH_BYTES, SPEECH_RATE, stream_reply, transcribe
from .voice import VoiceConversation, VoiceTurn

LOGGER = logging.getLogger("uvicorn.error").getChild("voice")
MIC_RATE = 16_000
MIC_BLOCK = MIC_RATE * 2 // 50  # 20 ms of mono PCM
ONSET_BLOCKS = 3
LEAD_IN_BLOCKS = 25  # 500 ms for soft consonants and the beginning of the first word.
TAIL_BLOCKS = 25
MAX_REQUEST_BLOCKS = 25 * 50
SYNTHESIS_TIMEOUT = 45
PLAYBACK_TIMEOUT = SYNTHESIS_TIMEOUT + MAX_SPEECH_BYTES // (SPEECH_RATE * 2) + 10
FOLLOW_UP_TIMEOUT = 7


class Utterance:
    """Keep a little lead-in, then close on the configured amount of quiet."""

    def __init__(self, pause_ms):
        self.pause_blocks = (pause_ms + 19) // 20
        self.lead_in = deque(maxlen=LEAD_IN_BLOCKS)
        self.remainder = bytearray()
        self.audio = bytearray()
        self.onset = 0
        self.quiet = 0
        self.noise = 0.0

    def feed(self, data):
        self.remainder.extend(data)
        while len(self.remainder) >= MIC_BLOCK:
            block = bytes(self.remainder[:MIC_BLOCK])
            del self.remainder[:MIC_BLOCK]
            samples = struct.unpack("<320h", block)
            rms = sqrt(sum(sample * sample for sample in samples) / len(samples))
            if not self.audio:
                self.lead_in.append(block)
                loud = rms > max(120, self.noise * 2.5)
                if not loud:
                    self.noise += (rms - self.noise) * 0.08
                self.onset = self.onset + 1 if loud else max(0, self.onset - 1)
                if self.onset >= ONSET_BLOCKS:
                    self.audio.extend(b"".join(self.lead_in))
                continue
            self.audio.extend(block)
            loud = rms > max(90, self.noise * 1.6)
            self.quiet = 0 if loud else self.quiet + 1
            if self.quiet >= self.pause_blocks:
                trim = max(0, self.quiet - TAIL_BLOCKS) * MIC_BLOCK
                return bytes(self.audio[:len(self.audio) - trim])
            if len(self.audio) >= (MAX_REQUEST_BLOCKS + self.quiet) * MIC_BLOCK:
                raise AppError("The spoken request was too long. Please try a shorter request.")
        return None


class VoiceSession(VoiceConversation):
    def __init__(
        self, socket, app, user, *, thread_id=None, household=False, debug=False, deep=False,
    ):
        super().__init__(socket, app, user, thread_id=thread_id, household=household, debug=debug)
        self.deep = deep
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
            try:
                async with asyncio.timeout(remaining):
                    message = await self.browser.receive()
            except TimeoutError as error:
                if utterance.audio:
                    raise AppError("Microphone audio stopped mid-request. Please try again.") from error
                raise
            data = message.get("bytes")
            if data is None:
                raise EndCall("stopped")
            if not 2 <= len(data) <= 8192 or len(data) % 2:
                raise AppError("Invalid microphone audio frame.")
            speech_started = bool(utterance.audio)
            audio = utterance.feed(data)
            if not speech_started and utterance.audio:
                await self.send("speech_started")
            if audio is not None:
                LOGGER.info("Captured %.0f ms of voice input", len(audio) * 500 / MIC_RATE)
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
        pcm = bytearray()
        captured, transcribed, answered = timings

        async def emit(data):
            if len(pcm) + len(data) > MAX_SPEECH_BYTES:
                raise AppError("The reply is too long to play. Ask for a shorter answer.", 502)
            pcm.extend(data)

        try:
            async with asyncio.timeout(SYNTHESIS_TIMEOUT):
                await stream_reply(self.app.store, key, result, emit)
            if not pcm:
                raise AppError("The speech service returned no audio.", 502)
        except (AppError, OSError, ValueError, TimeoutError, WebSocketException) as error:
            LOGGER.warning("Voice synthesis failed before playback (%s)", type(error).__name__)
            await self.send("error", str(error) if isinstance(error, AppError)
                            else "The voice service could not finish the reply.")
            return False

        LOGGER.info(
            "Voice turn timing: transcription %.0f ms, text %.0f ms, synthesis %.0f ms, "
            "playback %.2f s",
            (transcribed - captured) * 1000, (answered - transcribed) * 1000,
            (monotonic() - answered) * 1000, len(pcm) / (SPEECH_RATE * 2),
        )
        await self.send("reply", result[:500])
        for offset in range(0, len(pcm), 48_000):
            await self.browser.send_bytes(bytes(pcm[offset:offset + 48_000]))
        await self.send("audio_end")
        return True

    async def playback(self, key, result, timings):
        render = asyncio.create_task(self.render(key, result, timings))
        player = asyncio.create_task(self.expect("playback_finished", "listen"))
        try:
            async with asyncio.timeout(PLAYBACK_TIMEOUT):
                done, _ = await asyncio.wait((render, player), return_when=asyncio.FIRST_COMPLETED)
                if render in done:
                    if not render.result():
                        return False
                event = await player
                if not render.done():
                    render.cancel()
                    await asyncio.gather(render, return_exceptions=True)
            if event == "playback_finished":
                async with asyncio.timeout(FOLLOW_UP_TIMEOUT):
                    await self.expect("listen")
            return True
        finally:
            for task in (render, player):
                task.cancel()
            await asyncio.gather(render, player, return_exceptions=True)

    async def process_turn(self, key, audio):
        captured = monotonic()
        transcript = await transcribe(self.app.store, key, audio, MIC_RATE)
        transcribed = monotonic()
        if not transcript:
            return None
        turn = VoiceTurn(text=transcript, deep=self.deep)
        self.deep = False
        answer = asyncio.create_task(self.request(turn))
        try:
            await asyncio.shield(answer)
        except asyncio.CancelledError:
            # Finish and save a dispatched request even if the user ended the call.
            await asyncio.gather(answer, return_exceptions=True)
            raise
        return turn.result, (captured, transcribed, monotonic())

    async def conversation(self, key):
        await self.send("ready")
        while True:
            audio = await self.microphone()
            stop = asyncio.create_task(self.expect())
            process = asyncio.create_task(self.process_turn(key, audio))
            try:
                done, _ = await asyncio.wait((process, stop), return_when=asyncio.FIRST_COMPLETED)
                if stop in done:
                    stop.result()
                response = process.result()
            finally:
                for task in (stop, process):
                    task.cancel()
                await asyncio.gather(stop, process, return_exceptions=True)
            if response is None:
                LOGGER.info("Voice turn had no usable transcript")
                await self.send("no_speech", "I didn't catch that. Please try again.")
                async with asyncio.timeout(FOLLOW_UP_TIMEOUT):
                    await self.expect("listen")
            elif not await self.playback(key, *response):
                return

    async def warn_at_limit(self):
        warning_seconds = min(30, self.max_seconds / 2)
        await asyncio.sleep(self.max_seconds - warning_seconds)
        await self.send("warning", f"Voice session ends in {warning_seconds:g} seconds.")

    async def run(self):
        key = self.app.store.read_key() or os.getenv("OPENAI_API_KEY")
        if not key:
            await self.send("error", "Add an OpenAI API key in Secrets first.")
            return
        deadline = asyncio.timeout(self.max_seconds)
        warning = asyncio.create_task(self.warn_at_limit())
        try:
            async with deadline:
                await self.conversation(key)
        except EndCall as stop:
            await self.send("closed", {"reason": str(stop)})
        except TimeoutError:
            await self.send("closed", {"reason": "session_limit" if deadline.expired() else "idle"})
        except AppError as error:
            await self.send("error", str(error))
        except (
            ConnectionClosed, OSError, ValueError, WebSocketDisconnect, WebSocketException,
        ) as error:
            LOGGER.warning("Voice session ended (%s)", type(error).__name__)
            await self.send("error", "The voice connection was interrupted.")
        finally:
            warning.cancel()
            await asyncio.gather(warning, return_exceptions=True)


class EndCall(Exception):
    """A local stop or disconnect ended the conversation."""
