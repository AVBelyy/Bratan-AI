"""One request and one playback at a time for dashboard and room microphones."""

import asyncio
import logging
import os
import struct
from collections import deque
from math import sqrt
from time import monotonic
from uuid import uuid4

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
        call_id=None,
    ):
        super().__init__(socket, app, user, thread_id=thread_id, household=household, debug=debug)
        self.deep = deep
        settings = app.store.settings()
        self.pause_ms = settings["live_pause_ms"]
        self.idle_seconds = settings["live_idle_seconds"]
        self.max_seconds = settings["live_max_seconds"]
        self.call_id = call_id or uuid4().hex[:16]
        self.started = monotonic()
        self.turn_number = 0
        self.phase = "connect"

    def mark(self, event, **fields):
        details = "".join(f" {key}={value}" for key, value in fields.items())
        LOGGER.info(
            "voice call=%s turn=%d side=%s ms=%.0f event=%s%s",
            self.call_id, self.turn_number, "app-speaker" if self.household else "app-dashboard",
            (monotonic() - self.started) * 1000, event, details,
        )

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
                    raise AppError(
                        "Microphone audio stopped mid-request. Please try again.",
                    ) from error
                raise
            data = message.get("bytes")
            if data is None:
                raise EndCall("stopped")
            if not 2 <= len(data) <= 8192 or len(data) % 2:
                raise AppError("Invalid microphone audio frame.")
            speech_started = bool(utterance.audio)
            audio = utterance.feed(data)
            if not speech_started and utterance.audio:
                self.turn_number += 1
                self.mark("speech_started")
                await self.send("speech_started")
            if audio is not None:
                self.mark("capture_finished", audio_ms=len(audio) * 500 // MIC_RATE)
                await self.send("processing")
                return audio

    async def expect(self, *events):
        while True:
            message = await self.browser.receive()
            if message["type"] == "websocket.disconnect" or message.get("text") == "stop":
                raise EndCall("stopped")
            if message.get("text") in events:
                return message["text"]

    async def render(self, key, result):
        pcm = bytearray()

        async def emit(data):
            if len(pcm) + len(data) > MAX_SPEECH_BYTES:
                raise AppError("The reply is too long to play. Ask for a shorter answer.", 502)
            pcm.extend(data)

        try:
            self.phase = "synthesis"
            self.mark("synthesis_started")
            async with asyncio.timeout(SYNTHESIS_TIMEOUT):
                await stream_reply(self.app.store, key, result, emit)
            if not pcm:
                raise AppError("The speech service returned no audio.", 502)
        except (AppError, OSError, ValueError, TimeoutError, WebSocketException) as error:
            self.phase = "synthesis_failed"
            self.mark("synthesis_failed", error=type(error).__name__)
            await self.send("error", str(error) if isinstance(error, AppError)
                            else "The voice service could not finish the reply.")
            return False

        self.phase = "sending_audio"
        self.mark("synthesis_finished", pcm_bytes=len(pcm), audio_ms=len(pcm) * 500 // SPEECH_RATE)
        await self.send("reply", result[:500])
        for offset in range(0, len(pcm), 48_000):
            await self.browser.send_bytes(bytes(pcm[offset:offset + 48_000]))
        await self.send("audio_end")
        self.phase = "waiting_for_player"
        self.mark("audio_sent")
        return True

    async def playback(self, key, result):
        render = asyncio.create_task(self.render(key, result))
        player = asyncio.create_task(self.expect("playback_finished", "listen"))
        try:
            async with asyncio.timeout(PLAYBACK_TIMEOUT):
                done, _ = await asyncio.wait((render, player), return_when=asyncio.FIRST_COMPLETED)
                if render in done:
                    if not render.result():
                        return False
                event = await player
                self.mark("player_control_received", control=event)
                if not render.done():
                    render.cancel()
                    await asyncio.gather(render, return_exceptions=True)
            if event == "playback_finished":
                self.phase = "reopening_microphone"
                async with asyncio.timeout(FOLLOW_UP_TIMEOUT):
                    await self.expect("listen")
            return True
        finally:
            for task in (render, player):
                task.cancel()
            await asyncio.gather(render, player, return_exceptions=True)

    async def process_turn(self, key, audio):
        self.phase = "transcription"
        self.mark("transcription_started")
        transcript = await transcribe(self.app.store, key, audio, MIC_RATE)
        self.mark("transcription_finished", usable=bool(transcript))
        if not transcript:
            return None
        turn = VoiceTurn(text=transcript, deep=self.deep)
        self.deep = False
        self.phase = "answer"
        self.mark("answer_started", request=turn.id)
        answer = asyncio.create_task(self.request(turn))
        try:
            await asyncio.shield(answer)
        except asyncio.CancelledError:
            # Finish and save a dispatched request even if the user ended the call.
            await asyncio.gather(answer, return_exceptions=True)
            raise
        self.mark("answer_finished", request=turn.id, source=turn.answer_source)
        return turn.result

    async def conversation(self, key):
        await self.send("ready")
        self.mark("ready")
        while True:
            self.phase = "listening"
            self.mark("listening")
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
                self.phase = "reopening_microphone"
                await self.send("no_speech", "I didn't catch that. Please try again.")
                async with asyncio.timeout(FOLLOW_UP_TIMEOUT):
                    await self.expect("listen")
            elif not await self.playback(key, response):
                return

    async def warn_at_limit(self):
        warning_seconds = min(30, self.max_seconds / 2)
        await asyncio.sleep(self.max_seconds - warning_seconds)
        await self.send("warning", f"Voice session ends in {warning_seconds:g} seconds.")

    async def run(self):
        key = self.app.store.read_key() or os.getenv("OPENAI_API_KEY")
        if not key:
            self.mark("closed", phase=self.phase, reason="no_api_key")
            await self.send("error", "Add an OpenAI API key in Secrets first.")
            return
        deadline = asyncio.timeout(self.max_seconds)
        warning = asyncio.create_task(self.warn_at_limit())
        reason = "ended"
        try:
            async with deadline:
                await self.conversation(key)
        except EndCall as stop:
            reason = str(stop)
            await self.send("closed", {"reason": str(stop)})
        except TimeoutError:
            reason = "session_limit" if deadline.expired() else "idle"
            await self.send("closed", {"reason": reason})
        except AppError as error:
            reason = type(error).__name__
            await self.send("error", str(error))
        except (
            ConnectionClosed, OSError, ValueError, WebSocketDisconnect, WebSocketException,
        ) as error:
            reason = type(error).__name__
            await self.send("error", "The voice connection was interrupted.")
        except asyncio.CancelledError:
            reason = "cancelled"
            raise
        finally:
            self.mark("closed", phase=self.phase, reason=reason)
            warning.cancel()
            await asyncio.gather(warning, return_exceptions=True)


class EndCall(Exception):
    """A local stop or disconnect ended the conversation."""
