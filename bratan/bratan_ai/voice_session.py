"""One request and one playback at a time for dashboard and room microphones.

While the user speaks, microphone audio streams to live transcription. After a short pause the
transcript is committed and the agent and reply synthesis start speculatively. The configured
speech pause confirms the turn: only then is the journal turn opened, are home changes allowed
and is reply audio released, streaming to the client as it is synthesized. Speech that resumes
before confirmation cancels the speculative work; the next speculation transcribes the whole
utterance as one upload so the resumed sentence is not split.

Every milestone is logged as `voice call=<id> turn=<n> ... event=<name>` without transcript or
reply text. Each turn ends with one `event=turn_summary` line, and the call with one `event=closed`
line that lists the outcome of every turn, so wakes that led to no request can be counted.
"""

import asyncio
import logging
import os
import re
import struct
from collections import Counter, deque
from contextlib import suppress
from math import sqrt
from time import monotonic
from uuid import uuid4

from starlette.websockets import WebSocketDisconnect
from websockets.exceptions import ConnectionClosed, WebSocketException

from .errors import AppError
from .live_speech import open_live_socket, synthesize_live_reply
from .provider import DebugFrame
from .speech import MAX_SPEECH_BYTES, SPEECH_RATE, speech_parts, stream_reply, transcribe
from .streaming import LiveTranscriber, SentenceChunker, SpeechStream
from .voice import VOICE_REQUEST_SECONDS, VoiceConversation, VoiceTurn

LOGGER = logging.getLogger("uvicorn.error").getChild("voice")
MIC_RATE = 16_000
MIC_BLOCK = MIC_RATE * 2 // 50  # 20 ms of mono PCM
ONSET_BLOCKS = 3
RESUME_BLOCKS = 3  # 60 ms of renewed speech after a tentative end cancels speculation.
LEAD_IN_BLOCKS = 25  # 500 ms for soft consonants and the beginning of the first word.
TAIL_BLOCKS = 25
MAX_REQUEST_BLOCKS = 25 * 50
# Background level: the quietest tenth of the last 3 s of 20 ms blocks. Gaps between words keep
# it at the room's level while the user speaks, so a steady background is not taken for speech.
FLOOR_BLOCKS = 150
FLOOR_MIN_BLOCKS = 10
# Speech starts above 4x the background and ends below 3x. Voice PE's enhanced channel idles
# at ~90 RMS with block-to-block swings past 1.5x, against speech at 1000-2400 RMS.
ONSET_RATIO = 4
QUIET_RATIO = 3
# A tentative end of speech starts speculative work; the configured pause confirms the turn.
TENTATIVE_MS = 600
SPECULATIVE = True
REPLY_CHUNK = 48_000
SYNTHESIS_TIMEOUT = 45
PLAYBACK_TIMEOUT = SYNTHESIS_TIMEOUT + MAX_SPEECH_BYTES // (SPEECH_RATE * 2) + 10
FOLLOW_UP_TIMEOUT = 7
SPEECH_ERRORS = (AppError, OSError, ValueError, TimeoutError, WebSocketException)


def stop_command(words):
    """The pattern of a turn that only says stop words, or None when the home set none.

    Such a turn ends the conversation, like a speaker's local stop word. The words may repeat,
    with or without punctuation or spaces between them."""
    if not words:
        return None
    choices = "|".join(r"\W+".join(map(re.escape, word.split()))
                       for word in sorted(words, key=len, reverse=True))
    return re.compile(rf"^\W*(?:{choices})(?:\W*(?:{choices}))*\W*$", re.IGNORECASE)


class TurnDetector:
    """Energy endpointing with a tentative and a confirmed end of speech.

    feed() returns the events found in the new audio: "onset", "tentative" (quiet for the
    tentative interval), "resumed" (sustained speech after a tentative end) and "confirmed"
    (quiet for the full pause). Onset keeps a little lead-in; the end-of-speech threshold is more
    sensitive than the onset threshold so quiet endings stay in the recording. Both thresholds
    follow the background level, which `levels` can carry over from the previous turn."""

    def __init__(self, pause_ms: int, tentative_ms: int = TENTATIVE_MS, levels=None,
                 wake_sound_ms: int = 0):
        self.pause_blocks = max(1, (pause_ms + 19) // 20)
        self.tentative_blocks = min(max(1, (tentative_ms + 19) // 20), self.pause_blocks)
        # The speaker's wake sound plays over the start of the stream: it neither starts a turn
        # nor counts as background, but speech over it stays in the recording.
        self.wake_sound_blocks = (wake_sound_ms + 19) // 20
        self.lead_in = deque(maxlen=LEAD_IN_BLOCKS + self.wake_sound_blocks)
        self.remainder = bytearray()
        self.audio = bytearray()
        self.onset = 0
        self.quiet = 0
        self.loud_run = 0
        self.levels = deque(maxlen=FLOOR_BLOCKS) if levels is None else levels

    @property
    def noise(self) -> float:
        if len(self.levels) < FLOOR_MIN_BLOCKS:
            return 0.0
        return sorted(self.levels)[len(self.levels) // 10]

    @property
    def speaking(self) -> bool:
        return bool(self.audio)

    def trimmed(self) -> bytes:
        """The utterance with at most TAIL_BLOCKS of trailing quiet."""
        trim = max(0, self.quiet - TAIL_BLOCKS) * MIC_BLOCK
        return bytes(self.audio[:len(self.audio) - trim])

    def feed(self, data: bytes) -> list[str]:
        self.remainder.extend(data)
        events = []
        while len(self.remainder) >= MIC_BLOCK:
            block = bytes(self.remainder[:MIC_BLOCK])
            del self.remainder[:MIC_BLOCK]
            samples = struct.unpack("<320h", block)
            rms = sqrt(sum(sample * sample for sample in samples) / len(samples))
            if self.wake_sound_blocks:
                self.wake_sound_blocks -= 1
                self.lead_in.append(block)
                continue
            self.levels.append(rms)
            if not self.audio:
                self.lead_in.append(block)
                loud = rms > max(120, self.noise * ONSET_RATIO)
                self.onset = self.onset + 1 if loud else max(0, self.onset - 1)
                if self.onset >= ONSET_BLOCKS:
                    self.audio.extend(b"".join(self.lead_in))
                    events.append("onset")
                continue
            self.audio.extend(block)
            if rms > max(90, self.noise * QUIET_RATIO):
                self.loud_run += 1
                if self.loud_run >= RESUME_BLOCKS:
                    # A click or a brief noise does not end a pause; sustained sound does.
                    if self.quiet >= self.tentative_blocks:
                        events.append("resumed")
                    self.quiet = 0
            else:
                self.loud_run = 0
                self.quiet += 1
                if self.quiet == self.tentative_blocks:
                    events.append("tentative")
                if self.quiet == self.pause_blocks:
                    events.append("confirmed")
                    return events
            if len(self.audio) >= (MAX_REQUEST_BLOCKS + self.quiet) * MIC_BLOCK:
                raise AppError("The spoken request was too long. Please try a shorter request.")
        return events


class Speculation:
    """Transcript, answer and reply audio for one tentative end of speech."""

    def __init__(self, session, key: str, generation: int, audio: bytes, *, live: bool):
        self.session, self.key, self.generation = session, key, generation
        self.audio = audio
        self.live = live
        self.transcript = None
        self.stt_mode = "live" if live else "upload"
        self.transcribed = asyncio.Event()
        self.prepared = asyncio.Event()
        self.turn = None
        self.pcm = asyncio.Queue()
        self.pcm_bytes = 0
        self.spoken_text = []
        self.speech_failure = None
        self.agent_task = None
        self.speaker_task = None
        self.answering = asyncio.Event()
        self.speech = SpeechStream(session.app.store, key, self.mark, session.reply_voice,
                                   model=session.tts_model)
        self.opening = None if session.reply_voice_id else asyncio.create_task(self.open_speech())
        # A Live voice session needs the finished script, but its connection can open now.
        self.voice_key = session.reply_voice_key or key
        self.live_socket = (asyncio.create_task(open_live_socket(self.voice_key))
                            if session.reply_voice_id else None)
        self.task = asyncio.create_task(self.run())

    def mark(self, event, **fields):
        self.session.mark(event, gen=self.generation, **fields)

    async def take_live_socket(self):
        """The early Live connection, or None to connect when the reply starts."""
        task, self.live_socket = self.live_socket, None
        if task is None:
            return None
        try:
            return await task
        except SPEECH_ERRORS as error:
            self.mark("tts_preopen_failed", error=type(error).__name__)
            return None

    async def close_live_socket(self):
        task, self.live_socket = self.live_socket, None
        if task is None:
            return
        task.cancel()
        (socket,) = await asyncio.gather(task, return_exceptions=True)
        if not isinstance(socket, BaseException):
            with suppress(OSError, WebSocketException):
                await socket.close()

    async def open_speech(self):
        try:
            await self.speech.open()
        except SPEECH_ERRORS as error:
            self.mark("tts_unavailable", error=type(error).__name__)
            raise

    async def transcribe(self) -> str:
        session = self.session
        if self.live:
            self.mark("stt_commit", mode="live", audio_ms=len(self.audio) * 500 // MIC_RATE)
            try:
                return await session.stt.commit()
            except AppError as error:
                self.mark("stt_fallback", reason=type(error).__name__)
                self.stt_mode = "upload_after_live_failure"
        self.mark("stt_commit", mode="upload", audio_ms=len(self.audio) * 500 // MIC_RATE)
        return await transcribe(session.app.store, self.key, self.audio, MIC_RATE, model=session.upload_stt_model)

    async def run(self):
        session = self.session
        started = monotonic()
        try:
            try:
                self.transcript = await self.transcribe()
            finally:
                self.transcribed.set()
            self.mark("stt_final", mode=self.stt_mode, chars=len(self.transcript),
                      ms=round((monotonic() - started) * 1000), usable=bool(self.transcript))
            if not self.transcript:
                return
            self.turn = session.begin(VoiceTurn(text=self.transcript))
            if self.turn.tools is not None:
                self.turn.tools.on_write_wait = lambda tool: self.mark("write_gate_wait", tool=tool)
            await self.answer()
        finally:
            self.prepared.set()
            self.answering.set()

    async def answer(self):
        # A Live voice renders a bounded, complete script with a fresh session. Give it
        # the whole short answer so it can sustain the accent and delivery across sentences.
        chunker = None if self.session.reply_voice_id else SentenceChunker()
        segments = asyncio.Queue()
        self.speaker_task = asyncio.create_task(self.speak(segments))
        fed = []
        first = monotonic()

        async def on_delta(text):
            if not fed:
                self.mark("agent_first_text", ms=round((monotonic() - first) * 1000))
            fed.append(text)
            if chunker is not None:
                for segment in chunker.feed(text):
                    segments.put_nowait(segment)

        self.mark("agent_started")
        self.agent_task = asyncio.create_task(self.session.answer(self.turn, on_delta))
        self.prepared.set()
        self.answering.set()
        try:
            try:
                await self.agent_task
            except asyncio.CancelledError:
                if not self.turn.committed:
                    raise
                self.mark("agent_interrupted")
            except Exception as error:
                # answer() reports its own failures; anything else is a defect worth logging.
                LOGGER.exception("voice call=%s agent crashed", self.session.call_id)
                self.mark("agent_crashed", error=type(error).__name__)
                self.turn.result = "The backend request failed. Check its debug trace."
            turn = self.turn
            self.mark("agent_finished", source=turn.work.answer_source, complete=turn.complete,
                      chars=len(turn.result), ms=round((monotonic() - first) * 1000))
            streamed = "".join(fed)
            if chunker is None or not streamed:
                segments.put_nowait(turn.result)
            else:
                for segment in chunker.flush():
                    segments.put_nowait(segment)
                if turn.result != streamed:
                    # An error replaced a partially streamed answer; say what happened.
                    segments.put_nowait(turn.result)
        finally:
            segments.put_nowait(None)  # The speaker always ends, so the client always gets an end.
        await self.speaker_task

    async def speak(self, segments):
        try:
            if self.opening:
                await self.opening
            while (segment := await segments.get()) is not None:
                self.spoken_text.append(segment)
                if self.session.reply_voice_id:
                    parts = list(speech_parts(segment))
                    for number, part in enumerate(parts, 1):
                        socket = await self.take_live_socket()
                        if number < len(parts):
                            # The next part connects while this one is being spoken.
                            self.live_socket = asyncio.create_task(
                                open_live_socket(self.voice_key))
                        await synthesize_live_reply(
                            self.session.app.store, self.voice_key, self.session.reply_voice_id,
                            self.session.reply_voice_prompt, part, self.emit, self.mark,
                            socket=socket, model=self.session.live_tts_model,
                        )
                else:
                    await self.speech.speak(segment, self.emit)
        except SPEECH_ERRORS as error:
            if self.pcm_bytes:
                self.speech_failure = "midstream"
                self.mark("tts_failed_midstream", error=type(error).__name__)
                return
            self.mark("tts_fallback", error=type(error).__name__)
            rest = self.spoken_text[-1:] if self.spoken_text else []
            while (segment := await segments.get()) is not None:
                rest.append(segment)
            try:
                await stream_reply(self.session.app.store, self.key, " ".join(rest), self.emit,
                                   self.session.reply_voice, model=self.session.tts_model)
            except SPEECH_ERRORS as fallback:
                self.speech_failure = (
                    str(fallback) if isinstance(fallback, AppError)
                    else "The voice service could not finish the reply."
                )
                self.mark("tts_failed", error=type(fallback).__name__)
        finally:
            await self.speech.close()
            await self.close_live_socket()
            self.pcm.put_nowait(None)

    async def emit(self, pcm: bytes):
        if self.pcm_bytes + len(pcm) > MAX_SPEECH_BYTES:
            raise AppError("The reply is too long to play. Ask for a shorter answer.", 502)
        self.pcm_bytes += len(pcm)
        self.pcm.put_nowait(pcm)

    async def cancel(self, reason: str):
        """Abandon uncommitted work: nothing has been persisted and no write has run."""
        stage = ("transcribing" if not self.transcribed.is_set()
                 else "answering" if self.agent_task and not self.agent_task.done()
                 else "speaking")
        self.mark("speculation_cancelled", reason=reason, stage=stage)
        tasks = [
            task for task in (self.task, self.opening, self.agent_task, self.speaker_task)
            if task is not None
        ]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.speech.close()
        await self.close_live_socket()

    async def stop_speech(self):
        """The listener stopped playback: stop synthesizing, but let the answer finish."""
        if self.speaker_task is not None and not self.speaker_task.done():
            self.mark("tts_stopped")
            self.speaker_task.cancel()
            await asyncio.gather(self.speaker_task, return_exceptions=True)


class VoiceSession(VoiceConversation):
    def __init__(
        self, socket, app, user, *, thread_id=None, household=False, debug=False,
        call_id=None, speaker_entity=None, wake_sound_ms=0, announcement=None,
    ):
        super().__init__(socket, app, user, thread_id=thread_id, household=household, debug=debug,
                         speaker_entity=speaker_entity)
        # A due reminder that Bratan opened this call to say, or None for a call the user began.
        self.announcement = announcement
        if announcement is not None:
            self.notes.append({"role": "developer", "content": announcement.note})
        settings = app.store.settings()
        self.reply_voice_id = getattr(app, "reply_voice_id", None) or ""
        self.reply_voice_prompt = getattr(app, "reply_voice_prompt", None) or ""
        self.reply_voice_key = getattr(app, "reply_voice_key", None) or ""
        self.pause_ms = settings["live_pause_ms"]
        self.reply_voice = settings["reply_voice"]
        self.live_stt_model = settings["live_stt_model"]
        self.upload_stt_model = settings["upload_stt_model"]
        self.tts_model = settings["tts_model"]
        self.live_tts_model = settings["live_tts_model"]
        self.wake_sound_ms = wake_sound_ms  # Applies to the first turn of the call only.
        self.idle_seconds = settings["live_idle_seconds"]
        self.max_seconds = settings["live_max_seconds"]
        self.stop_command = stop_command(settings["stop_words"])
        self.call_id = call_id or uuid4().hex[:16]
        self.started = monotonic()
        self.turn_number = 0
        self.phase = "connect"
        self.stt = None
        self.stt_opening = None
        self.previous_answer = None
        # The room's background level carries over from one turn to the next.
        self.levels = deque(maxlen=FLOOR_BLOCKS)
        self.timeline = {}
        self.counts = Counter()
        # For the whole call: each turn's outcome in order, and when speech first began.
        self.outcomes = []
        self.ready_at = None
        self.first_onset_ms = None

    def mark(self, event, **fields):
        elapsed = (monotonic() - self.started) * 1000
        # The latest occurrence wins: later generations replace abandoned speculations.
        self.timeline[event] = elapsed
        self.counts[event] += 1
        details = "".join(f" {key}={value}" for key, value in fields.items())
        LOGGER.info(
            "voice call=%s turn=%d side=%s ms=%.0f event=%s%s",
            self.call_id, self.turn_number, "app-speaker" if self.household else "app-dashboard",
            elapsed, event, details,
        )

    async def expect(self, *events):
        while True:
            message = await self.browser.receive()
            if message["type"] == "websocket.disconnect" or message.get("text") == "stop":
                raise EndCall("stopped")
            text = message.get("text")
            if text == "playback_started":
                self.mark("client_playback_started")
            elif text in events:
                return text

    async def ensure_transcriber(self, key):
        """Keep one live transcription session open per call; replace it after a failure."""
        if self.stt_opening is not None and not self.stt_opening.done():
            return
        if self.stt is not None and self.stt.failure is None:
            return
        if self.stt is not None:
            await self.stt.close()  # Already failed: closing does not wait for the server.
        self.stt = LiveTranscriber(self.app.store, key, self.mark, model=self.live_stt_model)
        self.stt_opening = asyncio.create_task(self.stt.open())

    async def capture_turn(self, key):
        """Listen until a confirmed end of speech with words; returns its speculation."""
        await self.ensure_transcriber(key)
        detector = TurnDetector(self.pause_ms, TENTATIVE_MS if SPECULATIVE else self.pause_ms,
                                self.levels, wake_sound_ms=self.wake_sound_ms)
        self.wake_sound_ms = 0
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.idle_seconds
        speculation, generation, resumed, streamed, live_turn = None, 0, False, 0, False
        try:
            while True:
                remaining = 4 if detector.speaking else max(0, deadline - loop.time())
                try:
                    async with asyncio.timeout(remaining):
                        message = await self.browser.receive()
                except TimeoutError as error:
                    if detector.speaking:
                        raise AppError(
                            "Microphone audio stopped mid-request. Please try again.",
                        ) from error
                    raise
                data = message.get("bytes")
                if data is None:
                    raise EndCall("stopped")
                if not 2 <= len(data) <= 8192 or len(data) % 2:
                    raise AppError("Invalid microphone audio frame.")
                events = detector.feed(data)
                if "onset" in events:
                    self.turn_number += 1
                    self.timeline, self.counts = {}, Counter()
                    self.mark("speech_started")
                    if self.first_onset_ms is None and self.ready_at is not None:
                        self.first_onset_ms = round(self.timeline["speech_started"] - self.ready_at)
                    await self.send("speech_started")
                    if warm := getattr(self.app.provider, "warm", None):
                        warm()  # The agent's connection is ready when the request is.
                if (detector.speaking and not live_turn and not generation
                        and self.stt is not None and self.stt.available):
                    # Speech that began while the session was connecting is sent as a catch-up.
                    await self.stt.begin()
                    live_turn, streamed = True, 0
                    if "onset" not in events:
                        self.mark("stt_late_start", audio_ms=len(detector.audio) * 500 // MIC_RATE)
                # The tentative endpoint commits what was said. Later audio has no use there:
                # a confirmed turn keeps that transcript, a resumed one is uploaded whole.
                if live_turn and not resumed and not generation and self.stt.available:
                    await self.stt.append(bytes(detector.audio[streamed:]))
                    streamed = len(detector.audio)
                for event in events:
                    if event == "tentative":
                        generation += 1
                        live = live_turn and not resumed and self.stt.available
                        self.mark("tentative_endpoint", gen=generation,
                                  stt="live" if live else "upload")
                        speculation = Speculation(
                            self, key, generation, detector.trimmed(), live=live,
                        )
                    elif event == "resumed" and speculation is not None:
                        # The turn continues; the next speculation transcribes it whole.
                        resumed = True
                        self.mark("speech_resumed", gen=generation)
                        await speculation.cancel("speech_resumed")
                        speculation = None
                    elif event == "confirmed":
                        self.mark("confirmed", gen=generation, pause_ms=self.pause_ms)
                        self.timeline["speech_end"] = self.timeline["confirmed"] - self.pause_ms
                        # "processing" closes a speaker's microphone, so it waits for a usable
                        # transcript. Sound without words keeps listening on the same stream.
                        await speculation.transcribed.wait()
                        if speculation.transcript is None:
                            # Re-raise the transcription error from the speculation.
                            await asyncio.gather(speculation.task)
                        if not speculation.transcript:
                            heard, speculation = speculation, None
                            await heard.cancel("no_speech")
                            self.end_turn("no_speech")
                            detector = TurnDetector(self.pause_ms, TENTATIVE_MS if SPECULATIVE
                                                    else self.pause_ms, self.levels)
                            generation, resumed, streamed, live_turn = 0, False, 0, False
                            continue
                        self.phase = "processing"
                        await self.send("processing")
                        await speculation.prepared.wait()
                        if speculation.turn is None:
                            await asyncio.gather(speculation.task)  # Raises the failure.
                        confirmed, speculation = speculation, None
                        return confirmed
        finally:
            if speculation is not None:
                await speculation.cancel("call_ended")
            if self.stt is not None:
                self.stt.settle()

    async def deliver(self, speculation):
        """Stream the reply PCM to the client as it is synthesized."""
        self.phase = "sending_audio"
        self.mark("reply_started", ready_ms=speculation.pcm_bytes * 500 // SPEECH_RATE)
        text = "".join(speculation.spoken_text) or speculation.turn.result
        await self.send("reply", text[:500])
        sent = 0
        while (pcm := await speculation.pcm.get()) is not None:
            if not sent:
                self.mark("first_audio_sent")
            for offset in range(0, len(pcm), REPLY_CHUNK):
                await self.browser.send_bytes(pcm[offset:offset + REPLY_CHUNK])
            sent += len(pcm)
        if not sent:
            await self.send("error", speculation.speech_failure
                            or "The speech service returned no audio.")
            return False
        await self.send("audio_end")
        self.phase = "waiting_for_player"
        self.mark("audio_sent", pcm_bytes=sent, audio_ms=sent * 500 // SPEECH_RATE,
                  failure=speculation.speech_failure or "none")
        return True

    async def respond(self, speculation):
        """Commit a confirmed turn, stream its reply and save the answer."""
        turn = speculation.turn
        if self.previous_answer is not None and not self.previous_answer.done():
            # A reply stopped early may still be finishing; one turn runs at a time.
            self.phase = "previous_answer"
            self.mark("waiting_for_previous_answer")
            await asyncio.gather(asyncio.shield(self.previous_answer), return_exceptions=True)
        self.phase = "commit"
        try:
            await self.commit(turn)
        except AppError as error:
            await speculation.cancel("commit_failed")
            self.mark("commit_failed", error=type(error).__name__)
            self.summarize(speculation, "commit_failed")
            await self.send("error", str(error))
            return False
        self.mark("turn_committed", gen=speculation.generation)
        finisher = asyncio.create_task(self.save_when_answered(speculation))
        render = asyncio.create_task(self.deliver(speculation))
        player = asyncio.create_task(self.expect("playback_finished", "listen"))
        delivered, event = False, None
        try:
            async with asyncio.timeout(PLAYBACK_TIMEOUT):
                done, _ = await asyncio.wait((render, player), return_when=asyncio.FIRST_COMPLETED)
                if render in done:
                    delivered = render.result()
                    if not delivered:
                        return False
                event = await player
                self.mark("player_control_received", control=event)
            if event == "playback_finished":
                self.phase = "reopening_microphone"
                async with asyncio.timeout(FOLLOW_UP_TIMEOUT):
                    await self.expect("listen")
            return True
        finally:
            stopped_early = not render.done()
            if stopped_early:
                await speculation.stop_speech()
            for task in (render, player):
                task.cancel()
            await asyncio.gather(render, player, return_exceptions=True)
            outcome = "stopped" if stopped_early else "answered" if delivered else "not_delivered"
            # The answer and its home changes finish and are saved even if the call ends. After
            # a local stop the microphone reopens while a slow answer completes.
            self.previous_answer = asyncio.create_task(
                self.conclude(speculation, finisher, outcome))
            if not stopped_early:
                await asyncio.gather(asyncio.shield(self.previous_answer), return_exceptions=True)

    async def conclude(self, speculation, finisher, outcome):
        await asyncio.gather(asyncio.shield(finisher), return_exceptions=True)
        timing = self.summarize(speculation, outcome)
        await self.capture(speculation.turn, DebugFrame("Voice turn timing", timing).view())

    async def save_when_answered(self, speculation):
        turn = speculation.turn
        await speculation.answering.wait()
        agent = speculation.agent_task
        if agent is not None:
            try:
                async with asyncio.timeout(VOICE_REQUEST_SECONDS + 5):
                    await asyncio.gather(asyncio.shield(agent), return_exceptions=True)
            except TimeoutError:
                agent.cancel()
                await asyncio.gather(agent, return_exceptions=True)
        await self.finish(turn)
        self.mark("turn_saved", status="complete" if turn.complete else "interrupted")

    def turn_timing(self, speculation) -> dict:
        """Milestones in milliseconds after the end of the user's speech."""
        end = self.timeline.get("speech_end")
        values = {"stt": speculation.stt_mode, "speculations": speculation.generation}
        for event in ("tentative_endpoint", "stt_final", "agent_first_text", "agent_finished",
                      "tts_first_audio", "confirmed", "first_audio_sent", "audio_sent"):
            if end is not None and event in self.timeline:
                values[f"{event}_ms"] = round(self.timeline[event] - end)
        values["reply_audio_ms"] = speculation.pcm_bytes * 500 // SPEECH_RATE
        return values

    def summarize(self, speculation, outcome) -> dict:
        timing = self.turn_timing(speculation)
        summary = {"outcome": outcome, "ttfu_ms": timing.pop("first_audio_sent_ms", "none"),
                   "cancelled": self.counts["speculation_cancelled"],
                   "write_waits": self.counts["write_gate_wait"], **timing}
        self.end_turn(**summary)
        return summary

    def end_turn(self, outcome, **fields):
        self.outcomes.append(outcome)
        self.mark("turn_summary", outcome=outcome, **fields)

    def mark_closed(self, reason):
        """The call's last line: how it ended and what each of its turns came to."""
        fields = {"phase": self.phase, "reason": reason,
                  "outcomes": ",".join(self.outcomes) or "none",
                  "first_onset_ms": "none" if self.first_onset_ms is None else self.first_onset_ms}
        if self.speaker_entity:
            fields["speaker"] = self.speaker_entity
        self.mark("closed", **fields)

    async def conversation(self, key):
        await self.ensure_transcriber(key)
        await self.send("ready")
        self.mark("ready")
        self.ready_at = self.timeline["ready"]
        try:
            if self.announcement is not None and not await self.announce():
                return
            while True:
                self.phase = "listening"
                self.mark("listening")
                speculation = await self.capture_turn(key)
                if self.stop_command and self.stop_command.match(speculation.transcript):
                    await speculation.cancel("stop_command")  # Nothing was saved or changed.
                    self.end_turn("stop_command")
                    raise EndCall("stopped")
                elif not await self.respond(speculation):
                    return
        finally:
            if self.previous_answer is not None:
                await asyncio.gather(asyncio.shield(self.previous_answer), return_exceptions=True)
            if self.stt_opening is not None:
                self.stt_opening.cancel()
                await asyncio.gather(self.stt_opening, return_exceptions=True)
            if self.stt is not None:
                await self.stt.close()

    async def announce(self):
        """Play the reminder this call was opened for; True once the microphone reopens."""
        announcement = self.announcement
        audio = announcement.audio
        self.phase = "announcing"
        self.mark("announcement_sent", reminder=announcement.reminder_id,
                  audio_ms=len(audio) * 500 // SPEECH_RATE)
        await self.send("reply", announcement.text[:500])
        for offset in range(0, len(audio), REPLY_CHUNK):
            await self.browser.send_bytes(audio[offset:offset + REPLY_CHUNK])
        await self.send("audio_end")
        self.phase = "waiting_for_player"
        try:
            async with asyncio.timeout(len(audio) / (SPEECH_RATE * 2) + 30):
                event = await self.expect("playback_finished", "playback_failed", "listen")
        except (EndCall, TimeoutError):
            # A stop word after playback began ends the call, but the reminder was heard.
            started = "client_playback_started" in self.timeline
            announcement.resolve(None if started else "playback_unconfirmed")
            self.end_turn("announced" if started else "announcement_unconfirmed")
            raise
        if event == "playback_failed":
            announcement.resolve("playback_failed")
            self.end_turn("announcement_failed")
            return False
        announcement.resolve(None)
        self.end_turn("announced")
        if event == "playback_finished":
            self.phase = "reopening_microphone"
            async with asyncio.timeout(FOLLOW_UP_TIMEOUT):
                await self.expect("listen")
        return True

    async def warn_at_limit(self):
        warning_seconds = min(30, self.max_seconds / 2)
        await asyncio.sleep(self.max_seconds - warning_seconds)
        await self.send("warning", f"Voice session ends in {warning_seconds:g} seconds.")

    async def run(self):
        key = self.app.store.read_key() or os.getenv("OPENAI_API_KEY")
        if not key:
            self.mark_closed("no_api_key")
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
            self.mark_closed(reason)
            warning.cancel()
            await asyncio.gather(warning, return_exceptions=True)


class EndCall(Exception):
    """A local stop or disconnect ended the conversation."""
