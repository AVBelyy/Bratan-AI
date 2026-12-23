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
import json
import logging
import re
import struct
from array import array
from collections import Counter, deque
from dataclasses import dataclass
from math import sqrt
from time import monotonic
from uuid import uuid4

from starlette.websockets import WebSocketDisconnect
from websockets.exceptions import ConnectionClosed, WebSocketException

from .diagnostics import LoopLag
from .errors import AppError
from .options import Options
from .provider import ROUND_LOG, DebugFrame
from .speech import (
    SPEECH_RATE,
    Notice,
    SpeechStream,
    SpeechText,
    speech_parts,
    speech_text,
    transcribe,
)
from .speech_check import DECIDE_MS, Note, SpeechCheck
from .speech_providers import (
    INWORLD_CONNECT_TIMEOUT,
    INWORLD_OPEN_CEILING,
    ElevenTranscriber,
    InworldNativeSpeech,
    InworldSpeech,
    can_fallback,
    eleven_context,
    eleven_replay,
    eleven_request_timeout,
    inworld_native_enabled,
)
from .store import NO_KEY, charged_to
from .streaming import LiveTranscriber, SentenceChunker
from .voice import VoiceConversation, VoiceTurn

LOGGER = logging.getLogger("uvicorn.error").getChild("voice")
MIC_RATE = 16_000
MIC_BLOCK = MIC_RATE * 2 // 50  # 20 ms of mono PCM
BLOCK_MS = 20
ONSET_BLOCKS = 3
RESUME_BLOCKS = 3  # 60 ms of renewed speech after a tentative end cancels speculation.
LEAD_IN_BLOCKS = 25  # 500 ms for soft consonants and the beginning of the first word.
TAIL_BLOCKS = 25
MAX_REQUEST_BLOCKS = 25 * 50
# Background level: the quietest tenth of the last 3 s of 20 ms blocks. Gaps between words keep
# it at the room's level while the user speaks, so a steady background is not taken for speech.
FLOOR_BLOCKS = 150
FLOOR_MIN_BLOCKS = 10
REPLY_CHUNK = 48_000
SYNTHESIS_TIMEOUT = 45
FOLLOW_UP_TIMEOUT = 7
SPEECH_ERRORS = (AppError, OSError, ValueError, TimeoutError, WebSocketException)
# An ElevenLabs request still without a transcript after this share of its own timeout gets an
# OpenAI upload beside it, and the first transcript wins.
HEDGE = 0.8
# Inworld still connecting this long after the reply's first text gets OpenAI beside it, and the
# first connection to open says the reply.
TTS_HEDGE = 0.3
# All of an ElevenLabs transcription, fallback included, ends this long after the tentative end:
# 4 s, and 0.2 s more for each second of the request (an upload of 20.6 s took 4.5 s).
STT_DEADLINE = 4
STT_DEADLINE_PER_SECOND = 0.2
# A speaker can report the end of a reply before its last audio has played, and reopen its
# microphone over it. The speaker reports how much of the reply was left; the reply's own quiet
# end covers part of that. What remains is masked like the wake sound: it starts no turn, but
# speech that goes on past it keeps its beginning. Measured on Voice PE: sound starts about
# 240 ms after the player reports playing.
PLAYBACK_DELAY_MS = 240
ECHO_MARGIN_MS = 120
MAX_ECHO_MS = 1000
# Speech that began no longer ago than this can be the wake word that another speaker has just
# heard: its device reports the word once it ends.
WAKE_WORD_MS = 1200
QUIET_FRAME = SPEECH_RATE * 2 // 100  # 10 ms of reply PCM


def quiet_end_ms(pcm: bytes) -> int:
    """How long the end of reply audio stays below its speech: under -30 dB of the loudest
    10 ms of its last 1.5 s."""
    pcm = pcm[len(pcm) % 2:]
    frames = [pcm[start:start + QUIET_FRAME] for start in range(0, len(pcm), QUIET_FRAME)]
    levels = []
    for frame in frames:
        samples = array("h", frame[:len(frame) // 2 * 2])
        levels.append(sqrt(sum(sample * sample for sample in samples) / len(samples))
                      if samples else 0.0)
    if not levels:
        return 0
    threshold = max(60.0, max(levels) * 0.03)
    quiet = 0
    for level in reversed(levels):
        if level > threshold:
            break
        quiet += 1
    return quiet * 10


@dataclass(frozen=True)
class Endpointing:
    """How loud speech is against the room's background level, as RMS of 20 ms blocks.

    Speech starts above onset_ratio times the background and at least onset_floor, and ends below
    quiet_ratio times it and quiet_floor. The defaults suit Voice PE's enhanced channel, which
    idles at ~90 RMS with block-to-block swings past 1.5x, against speech at 1000-2400 RMS. A
    speaker can send its own values (the `vad` option of its bratan_voice entry)."""

    onset_ratio: float = 4.0
    quiet_ratio: float = 3.0
    onset_floor: int = 120
    quiet_floor: int = 90

    @classmethod
    def from_payload(cls, values) -> Endpointing:
        """A speaker's values; any that are missing or out of range keep their default."""
        if not isinstance(values, dict):
            return cls()
        chosen = {}
        for name, (low, high) in ENDPOINTING_RANGES.items():
            value = values.get(name)
            if type(value) in (int, float) and low <= value <= high:
                chosen[name] = type(getattr(cls, name))(value)
        return cls(**chosen)


ENDPOINTING_RANGES = {
    "onset_ratio": (1.5, 20), "quiet_ratio": (1.2, 20),
    "onset_floor": (0, 10_000), "quiet_floor": (0, 10_000),
}


def new_turn_stats() -> dict:
    """What an utterance uploaded for transcription, and the level of its speech (logs only)."""
    return {"uploads": 0, "uploaded_ms": 0, "speech_rms": 0}


def stop_command(words):
    """The pattern of a turn that only says stop words, or None when the home set none.

    Such a turn ends the conversation, like a speaker's local stop word. The words may repeat,
    with or without punctuation or spaces between them."""
    if not words:
        return None
    choices = "|".join(r"\W+".join(map(re.escape, word.split()))
                       for word in sorted(words, key=len, reverse=True))
    return re.compile(rf"^\W*(?:{choices})(?:\W*(?:{choices}))*\W*$", re.IGNORECASE)


# The speech events a turn's trace summarizes (speech_summary).
TRAIL_EVENTS = frozenset({
    "stt_commit", "stt_hedge", "stt_hedge_result", "stt_fallback", "stt_provider_fallback",
    "stt_connect_failed", "stt_deadline", "stt_final",
    "tts_provider_skipped", "tts_connect_start", "tts_opened", "tts_context_created",
    "tts_connect_failed", "tts_connect_cancelled", "tts_connect_limit", "tts_hedge",
    "tts_hedge_result", "tts_segment_failed", "tts_first_audio", "tts_failed",
    "tts_failed_midstream",
})
PROVIDER_NAMES = {"elevenlabs": "ElevenLabs", "openai": "OpenAI", "inworld": "Inworld"}
STT_MODES = {"live": "live", "eleven_replay": "replay", "upload": "upload"}


def seconds(ms) -> str:
    return f"{ms / 1000:.1f} s" if isinstance(ms, int | float) else "?"


def speech_summary(trail) -> list[str]:
    """A line for each of the turn's speech components: the providers it tried, in order, and how
    each attempt went, as "TTS: Inworld, connect failed (TimeoutError in tls, 2.0 s) → OpenAI,
    connected in 3.0 s, first audio in 0.4 s"."""
    stt, tts, tts_steps = [], [], {}

    def failure(fields):
        return (f"{fields.get('error')} in {fields.get('stage')}, "
                f"{seconds(fields.get('connect_ms'))}")

    def tts_step(fields, text=None):
        """The step of the attempt an event belongs to, begun with text if it is new."""
        attempt = fields.get("attempt") or (tts[-1][0] if tts else "primary")
        if attempt not in tts_steps:
            name = PROVIDER_NAMES.get(fields.get("provider"), fields.get("provider"))
            tts_steps[attempt] = [text or name]
            tts.append((attempt, tts_steps[attempt]))
        return tts_steps[attempt]

    hedging = False
    for event, at, fields in trail:
        name = PROVIDER_NAMES.get(fields.get("provider"), fields.get("provider"))
        if event == "stt_commit":
            if not (hedging and fields.get("mode") == "upload"):
                stt.append([f"{name} {STT_MODES.get(fields.get('mode'), fields.get('mode'))}"])
        elif event == "stt_hedge":
            hedging = True
            if not stt:
                stt.append(["ElevenLabs"])
            stt[-1].append(f"no transcript in {seconds(fields.get('after_ms'))}, "
                           "OpenAI upload beside it")
        elif event == "stt_hedge_result":
            winner = fields.get("winner")
            if winner == "openai":
                stt.append(["OpenAI upload answered first"])
            elif stt:
                stt[-1].append("ElevenLabs answered first" if winner == "elevenlabs"
                               else "both failed")
        elif event == "stt_connect_failed" and stt:
            stt[-1].append(f"connect failed ({failure(fields)})")
        elif event == "stt_fallback" and stt:
            stt[-1].append("failed")
        elif event == "stt_provider_fallback":
            reason = str(fields.get("reason") or "")
            if reason.startswith("blocked:"):
                stt.append([f"ElevenLabs paused ({reason.removeprefix('blocked:')})"])
            elif reason.startswith("connect:"):
                detail = (f"{fields.get('connect_error')} in {fields.get('connect_stage')}, "
                          f"{seconds(fields.get('connect_ms'))}" if fields.get("connect_stage")
                          else reason.removeprefix("connect:"))
                stt.append([f"ElevenLabs not connected ({detail})"])
            elif stt and stt[-1][-1] == "failed":
                stt[-1][-1] = f"failed ({reason})"
            elif reason != "live_failed" or not stt:
                stt.append([f"ElevenLabs failed ({reason})"])
        elif event == "stt_deadline" and stt:
            stt[-1].append(f"no transcript by its deadline at {seconds(at)}")
        elif event == "stt_final" and stt:
            stt[-1].append(f"transcript at {seconds(fields.get('ms'))}")
        elif event == "tts_provider_skipped":
            tts_step(fields, f"{name} paused ({fields.get('reason')})")
        elif event == "tts_connect_start":
            tts_step(fields, f"{name} beside it" if fields.get("attempt") == "hedge" else None)
        elif event == "tts_hedge":
            tts_step(fields).append(f"not connected {seconds(fields.get('after_ms'))} after "
                                    "the first text")
        elif event == "tts_connect_limit":
            tts_step(fields).append(f"not connected {seconds(fields.get('after_ms'))} after "
                                    "the first text, given up")
        elif event == "tts_hedge_result":
            winner = fields.get("winner")
            if winner == "openai":
                tts_step({"attempt": "hedge"}, "OpenAI beside it").append("used")
            elif winner == "inworld":
                tts_step({"attempt": "primary", "provider": "inworld"}).append("used")
            elif tts:
                tts[-1][1].append("neither connected")
        elif (event == "tts_context_created"
              or event == "tts_opened" and fields.get("provider") == "openai"):
            tts_step(fields).append(f"connected in {seconds(fields.get('connect_ms'))}")
        elif event == "tts_connect_failed":
            tts_step(fields).append(f"connect failed ({failure(fields)})")
        elif event == "tts_connect_cancelled" and fields.get("attempt") == "hedge":
            tts_step(fields).append("cancelled")
        elif event == "tts_segment_failed":
            tts_step(fields).append(f"failed ({fields.get('error')})")
        elif event == "tts_first_audio":
            tts_step(fields).append(f"first audio in {seconds(fields.get('ms'))}")
        elif event in ("tts_failed", "tts_failed_midstream") and tts:
            tts_step(fields).append("failed mid-reply" if event == "tts_failed_midstream"
                                    else "failed")
    lines = []
    if stt:
        lines.append("STT: " + " → ".join(", ".join(step) for step in stt))
    if tts:
        lines.append("TTS: " + " → ".join(", ".join(steps) for _, steps in tts))
    return lines


class TurnDetector:
    """Energy endpointing with a tentative and a confirmed end of speech.

    feed() returns the events found in the new audio: "onset", "tentative" (quiet for the
    tentative interval), "resumed" (sustained speech after a tentative end) and "confirmed"
    (quiet for the full pause). Onset keeps a little lead-in; the end-of-speech threshold is more
    sensitive than the onset threshold so quiet endings stay in the recording. Both thresholds
    follow the background level, which `levels` can carry over from the previous turn."""

    def __init__(self, pause_ms: int, tentative_ms: int = Options.tentative_pause_ms, levels=None,
                 wake_sound_ms: int = 0, endpointing: Endpointing | None = None):
        self.endpointing = endpointing or Endpointing()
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
        # Measured for the logs only; no decision uses them. The speech level is that of the loud
        # blocks before the first tentative end, so a resumed sound can be compared with it.
        self.onset_levels = deque(maxlen=ONSET_BLOCKS)
        self.run_levels = deque(maxlen=RESUME_BLOCKS)
        self.speech_levels = []
        self.paused = False
        self.onset_level = 0.0
        self.resume_level = 0.0
        # Blocks fed so far, the wake sound's too, and the count at each event's latest
        # occurrence: where in the stream it happened.
        self.blocks = 0
        self.at = {}
        # The block that ended the pause the latest resumption interrupted, for overlook().
        self.resumed_from = 0

    @property
    def noise(self) -> float:
        if len(self.levels) < FLOOR_MIN_BLOCKS:
            return 0.0
        return sorted(self.levels)[len(self.levels) // 10]

    @property
    def speaking(self) -> bool:
        return bool(self.audio)

    @property
    def speech_level(self) -> float:
        """The median RMS of the turn's loud blocks before its first tentative end."""
        levels = sorted(self.speech_levels)
        return levels[len(levels) // 2] if levels else 0.0

    def trimmed(self) -> bytes:
        """The utterance with at most TAIL_BLOCKS of trailing quiet."""
        trim = max(0, self.quiet - TAIL_BLOCKS) * MIC_BLOCK
        return bytes(self.audio[:len(self.audio) - trim])

    def found(self, events: list[str], event: str):
        events.append(event)
        self.at[event] = self.blocks

    def feed(self, data: bytes) -> list[str]:
        self.remainder.extend(data)
        events = []
        while len(self.remainder) >= MIC_BLOCK:
            block = bytes(self.remainder[:MIC_BLOCK])
            del self.remainder[:MIC_BLOCK]
            self.blocks += 1
            samples = struct.unpack("<320h", block)
            rms = sqrt(sum(sample * sample for sample in samples) / len(samples))
            if self.wake_sound_blocks:
                self.wake_sound_blocks -= 1
                self.lead_in.append(block)
                continue
            self.levels.append(rms)
            if not self.audio:
                self.lead_in.append(block)
                loud = rms > max(self.endpointing.onset_floor,
                                 self.noise * self.endpointing.onset_ratio)
                if loud:
                    self.onset_levels.append(rms)
                self.onset = self.onset + 1 if loud else max(0, self.onset - 1)
                if self.onset >= ONSET_BLOCKS:
                    self.audio.extend(b"".join(self.lead_in))
                    self.onset_level = sum(self.onset_levels) / len(self.onset_levels)
                    self.speech_levels.extend(self.onset_levels)
                    self.found(events, "onset")
                continue
            self.audio.extend(block)
            if rms > max(self.endpointing.quiet_floor, self.noise * self.endpointing.quiet_ratio):
                self.loud_run += 1
                self.run_levels.append(rms)
                if not self.paused:
                    self.speech_levels.append(rms)
                if self.loud_run >= RESUME_BLOCKS:
                    # A click or a brief noise does not end a pause; sustained sound does.
                    if self.quiet >= self.tentative_blocks:
                        self.resume_level = sum(self.run_levels) / len(self.run_levels)
                        self.resumed_from = self.blocks - self.loud_run - self.quiet
                        self.found(events, "resumed")
                    self.quiet = 0
            else:
                self.loud_run = 0
                self.run_levels.clear()
                self.quiet += 1
                if self.quiet == self.tentative_blocks:
                    self.paused = True
                    self.found(events, "tentative")
                if self.quiet == self.pause_blocks:
                    self.found(events, "confirmed")
                    return events
            if len(self.audio) >= (MAX_REQUEST_BLOCKS + self.quiet) * MIC_BLOCK:
                raise AppError("The spoken request was too long. Please try a shorter request.")
        return events

    def drop(self):
        """The sound that started was not speech: listen for a start again, with its last
        blocks as the next one's lead-in."""
        tail = self.audio[-LEAD_IN_BLOCKS * MIC_BLOCK:]
        self.lead_in.clear()
        self.lead_in.extend(bytes(tail[start:start + MIC_BLOCK])
                            for start in range(0, len(tail), MIC_BLOCK))
        self.audio = bytearray()
        self.onset = self.quiet = self.loud_run = 0
        self.paused = False
        self.onset_levels.clear()
        self.run_levels.clear()
        self.speech_levels = []
        self.onset_level = self.resume_level = 0.0

    def overlook(self) -> list[str]:
        """The sound that resumed speech was not speech: the pause goes on as if it had been
        quiet. Returns "confirmed" when that makes the full pause."""
        self.quiet = self.blocks - self.resumed_from
        self.loud_run = 0
        self.run_levels.clear()
        events = []
        if self.quiet >= self.pause_blocks:
            self.found(events, "confirmed")
        return events


class Speculation:
    """Transcript, answer and reply audio for one tentative end of speech."""

    def __init__(self, session, key: str, generation: int, audio: bytes, *, live: bool):
        self.session, self.key, self.generation = session, key, generation
        self.audio = audio
        self.live = live
        self.started = monotonic()
        self.call_turn = session.turn_number
        # Its speech events, for the turn trace's summary: (event, ms after it began, fields).
        self.trail = []
        # Shared by every speculation of the utterance: what it uploaded, for its turn summary.
        self.stats = session.turn_stats
        self.abandoned = None
        self.transcript = None
        self.stt_mode = "live" if live else "upload"
        self.stt_provider = session.stt_provider
        self.stt_model = session.active_stt_model
        self.hedge = None  # An upload begun beside a slow ElevenLabs request.
        self.hedge_lost = False  # ElevenLabs answered first: the upload's transcript is unused.
        self.tts_provider = session.tts_provider
        self.tts_model = session.active_tts_model
        if (self.tts_provider == "inworld" and session.tts_openai_fallback
                and (blocked := session.health.blocked("inworld"))):
            # Its key, voice, model or tariff was refused: OpenAI says the reply as it streams.
            self.mark("tts_provider_skipped", provider="inworld", model=self.tts_model,
                      reason=blocked["code"], target="openai")
            self.tts_provider, self.tts_model = "openai", session.tts_model
        self.tts_native = self.tts_provider == "inworld" and session.inworld_native_streaming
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
        if self.tts_provider == "inworld":
            adapter = InworldNativeSpeech if self.tts_native else InworldSpeech
            # It opens long before the reply's first text, which starts its limit (speak()).
            self.speech = adapter(
                session.app.store, session.inworld_key, self.mark_tts,
                voice=session.inworld_voice, model=self.tts_model,
                snapshot=session.inworld_price, max_seconds=session.options.reply_speech_seconds,
                health=session.health, connect_timeout=INWORLD_OPEN_CEILING,
            )
        else:
            self.speech = SpeechStream(session.app.store, key, self.mark_tts, session.reply_voice,
                                       model=session.tts_model,
                                       max_seconds=session.options.reply_speech_seconds)
        self.opening = asyncio.create_task(self.open_speech())
        self.task = asyncio.create_task(self.run())

    def mark(self, event, **fields):
        if event in TRAIL_EVENTS:
            self.trail.append((event, round((monotonic() - self.started) * 1000), fields))
        self.session.mark(event, gen=self.generation, **fields)

    def mark_tts(self, event, *, attempt="primary", **fields):
        fields.setdefault("provider", self.tts_provider)
        fields.setdefault("model", self.tts_model)
        self.mark(event, attempt=attempt, **fields)

    async def open_speech(self):
        try:
            await self.speech.open()
        except SPEECH_ERRORS as error:
            self.mark_tts("tts_unavailable", error=type(error).__name__)
            raise

    async def transcribe(self) -> str:
        """The request's transcript. ElevenLabs requests keep to their own ceilings, get an upload
        beside them when slow, and end with all fallbacks at one deadline; OpenAI keeps its own
        timeouts."""
        if self.stt_provider != "elevenlabs":
            return await self.transcribe_once()
        deadline = asyncio.timeout(STT_DEADLINE + STT_DEADLINE_PER_SECOND * self.seconds)
        try:
            async with deadline:
                return await self.transcribe_once()
        except TimeoutError as error:
            if not deadline.expired():
                raise
            self.abandoned = "stt_deadline"  # An upload that answers later is logged, unused.
            self.mark("stt_deadline", provider=self.stt_provider, model=self.stt_model)
            raise AppError("The voice service could not transcribe the request.", 504) from error

    @property
    def seconds(self) -> float:
        return len(self.audio) / (MIC_RATE * 2)

    async def transcribe_once(self) -> str:
        session = self.session
        if self.live:
            self.mark("stt_commit", mode="live", audio_ms=len(self.audio) * 500 // MIC_RATE,
                      provider=self.stt_provider, model=self.stt_model)
            try:
                if self.stt_provider == "elevenlabs":
                    return await self.hedged(session.stt.commit(bounded=self.bounded),
                                             session.stt.commit_timeout())
                return await session.stt.commit()
            except AppError as error:
                if not can_fallback(error):
                    raise
                self.mark("stt_fallback", reason=type(error).__name__,
                          provider=self.stt_provider, model=self.stt_model)
                self.stt_mode = "upload_after_live_failure"
                if self.stt_provider == "elevenlabs" and not session.stt_openai_fallback:
                    # A fresh session may still recover an interrupted live request.
                    self.live = False
        if self.stt_provider == "elevenlabs":
            # Resumed speech must be transcribed as a whole, not appended to a committed
            # fragment. A locally cancelled manual commit invalidates the old socket, but
            # does not indicate a provider outage. Replay on a fresh ElevenLabs stream.
            stt = session.stt
            failure = stt.failure if stt is not None else None
            blocked = session.eleven_blocked()
            # A session stream that has heard no request, such as the one resumed speech began,
            # is the fresh stream a replay needs, and is open sooner than a new one.
            fresh = stt is not None and failure is None and not stt.requests and not blocked
            if stt is not None and not fresh:
                # The old stream will receive no more audio in this utterance. Account for it
                # before reserving the replay or fallback, rather than holding both budgets.
                stt.settle()
            if not blocked and not self.live and (not session.stt_openai_fallback
                                                  or failure in (None, "commit_cancelled")):
                self.stt_mode = "eleven_replay"
                self.mark("stt_commit", mode=self.stt_mode, provider=self.stt_provider,
                          model=self.stt_model, audio_ms=len(self.audio) * 500 // MIC_RATE,
                          reason=failure or ("fresh_stream" if fresh else "buffered_audio"))
                try:
                    if fresh:
                        opening = session.stt_opening is not None and not session.stt_opening.done()
                        return await self.hedged(self.replay_on(stt), eleven_request_timeout(
                            self.seconds, connecting=opening))
                    return await self.hedged(eleven_replay(
                        session.app.store, session.eleven_key, self.audio, self.mark,
                        model=self.stt_model, snapshot=session.eleven_price,
                        health=session.health, bounded=self.bounded,
                        context=session.stt_context,
                    ), eleven_request_timeout(self.seconds, connecting=True))
                except SPEECH_ERRORS as error:
                    if not session.stt_openai_fallback or not can_fallback(error):
                        raise
                    failure = type(error).__name__
                    self.mark("stt_fallback", reason=failure,
                              provider=self.stt_provider, model=self.stt_model)
            if not session.stt_openai_fallback:
                raise AppError("ElevenLabs transcription is unavailable.", 502)
            connected = getattr(stt, "connect_failure", None) or {}
            self.mark("stt_provider_fallback", source="elevenlabs", target="openai",
                      model=session.upload_stt_model,
                      reason=f"blocked:{blocked['code']}" if blocked else failure or "live_failed",
                      **{f"connect_{key}": value for key, value in connected.items()})
            self.stt_mode = "upload_after_live_failure" if self.stt_mode != "upload" else "upload"
        self.stt_provider, self.stt_model = "openai", session.upload_stt_model
        # An upload begun beside the failed request has its answer, or its failure.
        return await asyncio.shield(self.hedge or self.upload())

    @property
    def bounded(self) -> bool:
        """Whether an ElevenLabs request keeps its own timeout. With the fallback on, a slow one
        gets an upload beside it instead, and the deadline ends both."""
        return not self.session.stt_openai_fallback

    def upload(self, *, beside=False) -> asyncio.Future:
        """The whole request to OpenAI's upload model. A sent upload runs to the end and OpenAI
        bills it, even when resumed speech abandons this speculation first, or ElevenLabs answers
        before an upload beside it. What it heard then is logged, not used."""
        session = self.session
        audio_ms = len(self.audio) * 500 // MIC_RATE
        self.mark("stt_commit", mode="upload", audio_ms=audio_ms,
                  provider="openai", model=session.upload_stt_model)
        self.stats["uploads"] += 1
        self.stats["uploaded_ms"] += audio_ms
        started = monotonic()
        upload = asyncio.ensure_future(transcribe(
            session.app.store, self.key, self.audio, MIC_RATE, model=session.upload_stt_model))
        upload.add_done_callback(lambda done: self.heard_late(done, started, beside))
        return upload

    async def hedged(self, request, timeout: float) -> str:
        """An ElevenLabs request's transcript. With the fallback on, a request still unanswered
        after HEDGE of its timeout gets an upload beside it. Neither gives the other up: the
        first transcript wins, and the deadline ends both."""
        primary = asyncio.ensure_future(request)
        started = monotonic()
        winner = None
        try:
            if not self.session.stt_openai_fallback:
                return await primary
            done, _ = await asyncio.wait({primary}, timeout=HEDGE * timeout)
            if done:
                return primary.result()
            self.mark("stt_hedge", provider=self.stt_provider, model=self.stt_model,
                      after_ms=round(HEDGE * timeout * 1000))
            hedge = self.hedge = self.upload(beside=True)
            waiting = {primary, hedge}
            while waiting:
                done, waiting = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                if primary in done and primary.exception() is None:
                    winner, self.hedge_lost = "elevenlabs", True  # The upload runs on, unused.
                    return primary.result()
                if hedge in done and hedge.exception() is None:
                    winner = "openai"
                    self.stt_provider, self.stt_model = "openai", self.session.upload_stt_model
                    self.stt_mode = "upload_after_live_failure"
                    return hedge.result()
            winner = "none"
            return primary.result()  # Its failure; the caller then reports the upload's.
        finally:
            if winner is not None:
                self.mark("stt_hedge_result", winner=winner,
                          ms=round((monotonic() - started) * 1000))
            if not primary.done():
                primary.cancel()
                await asyncio.gather(primary, return_exceptions=True)
                if winner == "openai":
                    self.mark("stt_hedge_loser", provider="elevenlabs", outcome="cancelled",
                              ms=round((monotonic() - started) * 1000))

    async def replay_on(self, stt):
        """The whole request on the session's stream that has heard none of it, once open."""
        opening = self.session.stt_opening
        if opening is not None and not opening.done():
            # Shielded: an abandoned speculation must not stop the session's stream opening.
            await asyncio.gather(asyncio.shield(opening), return_exceptions=True)
        if not stt.available:
            # It is the stream a replay would open: its failure is the replay's.
            raise AppError("ElevenLabs transcription is unavailable.", 502)
        await stt.begin()
        try:
            await stt.append(self.audio)
        except asyncio.CancelledError:
            stt.fail("request_cancelled")  # Part of a request reached it: it takes no other.
            raise
        return await stt.commit(bounded=self.bounded)

    def heard_late(self, upload, started, beside):
        """Log an upload that nothing used: the losing side of a hedge, or one this speculation
        was abandoned before. Its cost is what the usage record holds for it."""
        if upload.cancelled():
            return
        error = upload.exception()  # Retrieved here too: an abandoned upload has no waiter.
        fields = {} if error else {"chars": len(upload.result())}
        fields["ms"] = round((monotonic() - started) * 1000)
        if error is None:
            fields["micro_usd"] = getattr(upload.result(), "micro_usd", None)
        if beside and self.hedge_lost:
            self.mark("stt_hedge_loser", provider="openai",
                      outcome="failed" if error else "discarded", **fields)
        elif self.abandoned is not None and error is None:
            self.mark("stt_late_result", mode="upload", **fields, used=False)

    async def run(self):
        session = self.session
        started = monotonic()
        try:
            try:
                self.transcript = await self.transcribe()
            finally:
                self.transcribed.set()
            self.mark("stt_final", mode=self.stt_mode, provider=self.stt_provider,
                      model=self.stt_model, chars=len(self.transcript),
                      ms=round((monotonic() - started) * 1000), usable=bool(self.transcript))
            if not self.transcript or session.only_stop_words(self.transcript):
                return  # Stop words end the call: there is nothing to answer.
            self.turn = session.begin(VoiceTurn(text=self.transcript))
            if self.turn.tools is not None:
                self.turn.tools.on_write_wait = lambda tool: self.mark("write_gate_wait", tool=tool)
            await self.answer()
        finally:
            self.prepared.set()
            self.answering.set()

    async def answer(self):
        # Both providers get the same link/citation filter. Only supported, opted-in Inworld
        # models get incremental text; manual Inworld and OpenAI retain the exact old chunker.
        chunker = None if self.tts_native else SentenceChunker()
        text_filter = SpeechText()
        segments = asyncio.Queue()
        self.speaker_task = asyncio.create_task(self.speak(segments))
        fed = []
        first = monotonic()

        def enqueue(text, *, done=False):
            parts = (([text] if text else []) if chunker is None else
                     chunker.feed(text) + (chunker.flush() if done else []))
            for part in parts:
                segments.put_nowait(part)

        async def on_delta(text):
            if not fed:
                self.mark("agent_first_text", ms=round((monotonic() - first) * 1000))
            fed.append(text)
            enqueue(text_filter.feed(text))

        self.mark("agent_started")
        # The agent's model rounds log their timing as this call's lines.
        logging_rounds = ROUND_LOG.set(self.mark)
        try:
            self.agent_task = asyncio.create_task(self.session.answer(self.turn, on_delta))
        finally:
            ROUND_LOG.reset(logging_rounds)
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
                self.turn.notice = True
            turn = self.turn
            self.mark("agent_finished", source=turn.work.answer_source, complete=turn.complete,
                      chars=len(turn.result), ms=round((monotonic() - first) * 1000))
            streamed = "".join(fed)
            # The app's own messages are said in the language the listener spoke.
            result = Notice(turn.result, turn.text) if turn.notice else turn.result
            if not streamed:
                script = result if turn.notice else speech_text(result).strip()
                if script:
                    segments.put_nowait(script)
            else:
                enqueue(text_filter.flush(), done=True)
                if turn.result != streamed:
                    # An error replaced a partially streamed answer; say what happened.
                    if self.tts_native:
                        result = (Notice(" " + result, result.sample) if turn.notice
                                  else " " + result)
                    segments.put_nowait(result)
        finally:
            segments.put_nowait(None)  # The speaker always ends, so the client always gets an end.
        await self.speaker_task

    async def speak(self, segments):
        ended, backup, rest = False, None, []
        try:
            try:
                segment = await self.first_text(segments)
                backup = await self.connected(segment)
                if backup is not None:
                    # OpenAI opened before Inworld: it says the reply from its first text on.
                    self.note_spoken(segment)
                    rest = [segment]
                else:
                    while segment is not None:
                        self.note_spoken(segment)
                        if (self.tts_provider == "inworld" and isinstance(segment, Notice)
                                and segment.sample and not self.pcm_bytes
                                and self.session.tts_openai_fallback):
                            # OpenAI can translate app notices into the listener's language;
                            # Inworld is a literal renderer, not an instruction-following model.
                            raise AppError("Local notice requires language-aware rendering.",
                                           502, code="notice_translation")
                        await self.speech.speak(segment, self.emit)
                        segment = (await self.speech.next_segment(segments) if self.tts_native
                                   else await segments.get())
                    ended = True
                    if self.tts_provider == "inworld" and self.spoken_text:
                        await self.speech.finish()
                    return
            except SPEECH_ERRORS as error:
                code = getattr(error, "code", None)
                if self.pcm_bytes:
                    self.speech_failure = "midstream"
                    self.mark_tts("tts_failed_midstream", error=type(error).__name__)
                    return
                if (not can_fallback(error) or code == "no_speech_connection"
                        or (self.tts_provider == "inworld"
                            and not self.session.tts_openai_fallback)):
                    self.speech_failure = (str(error) if isinstance(error, AppError)
                                           else "The voice service could not finish the reply.")
                    self.mark_tts("tts_failed", error=type(error).__name__)
                    return
                self.mark_tts("tts_fallback", error=type(error).__name__, reason=code,
                              target="openai")
                await self.speech.close()
                # Native may already have submitted many text fragments without emitting PCM.
                # Preserve ALL of them, verbatim, on fallback rather than only the last fragment.
                rest = list(self.spoken_text) if self.tts_native else self.spoken_text[-1:]
                if code == "notice_translation":
                    rest = self.spoken_text[-1:]
            self.tts_provider, self.tts_model = "openai", self.session.tts_model
            try:
                await self.speak_fallback(rest, None if ended else segments, backup)
            except SPEECH_ERRORS as fallback:
                self.speech_failure = (
                    str(fallback) if isinstance(fallback, AppError)
                    else "The voice service could not finish the reply."
                )
                self.mark("tts_failed", error=type(fallback).__name__)
        finally:
            if not self.opening.done():
                self.opening.cancel()  # Nothing is left for it to say.
                await asyncio.gather(self.opening, return_exceptions=True)
            await self.speech.close()
            self.pcm.put_nowait(None)

    def note_spoken(self, segment):
        if not self.spoken_text:
            self.note_synthesis_start()
        self.spoken_text.append(segment)

    async def first_text(self, segments):
        """The reply's first text, or None for a reply without any. A speech connection that
        fails before it raises at once, so the fallback opens while the agent still writes."""
        text = asyncio.ensure_future(segments.get())
        try:
            await asyncio.wait({text, self.opening}, return_when=asyncio.FIRST_COMPLETED)
            if not text.done():
                self.opening.result()  # Its failure; an open connection waits for the text.
            return await text
        finally:
            if not text.done():
                text.cancel()  # The queue keeps a segment that a cancelled get did not take.
                await asyncio.gather(text, return_exceptions=True)

    async def connected(self, text):
        """Wait for the reply's speech connection once its first text is ready. Inworld has
        INWORLD_CONNECT_TIMEOUT from then to open. With the fallback on, OpenAI opens beside it
        after TTS_HEDGE, and the first to open says the reply: an open OpenAI stream is returned
        when it was first, None when the primary connection is ready."""
        if text is None:
            return None  # Nothing to say: finish() and close() need no open connection.
        if self.opening.done() or self.tts_provider != "inworld":
            await self.opening
            return None
        loop = asyncio.get_running_loop()
        limit = loop.time() + INWORLD_CONNECT_TIMEOUT
        if self.session.tts_openai_fallback:
            done, _ = await asyncio.wait({self.opening}, timeout=TTS_HEDGE)
            if done:
                self.opening.result()
                return None
            return await self.race(limit)
        done, _ = await asyncio.wait({self.opening}, timeout=INWORLD_CONNECT_TIMEOUT)
        if not done:
            await self.give_up_opening()
            raise TimeoutError("Inworld did not connect after the reply's first text.")
        self.opening.result()
        return None

    async def give_up_opening(self):
        self.opening.cancel()
        await asyncio.gather(self.opening, return_exceptions=True)
        self.mark_tts("tts_connect_limit", after_ms=round(INWORLD_CONNECT_TIMEOUT * 1000))

    async def race(self, limit):
        """Inworld, still connecting, against an OpenAI connection opened beside it now."""
        self.mark_tts("tts_hedge", after_ms=round(TTS_HEDGE * 1000), target="openai")
        loop = asyncio.get_running_loop()
        started = monotonic()

        def hedge_mark(event, **fields):
            self.mark(event, attempt="hedge", provider="openai", model=self.session.tts_model,
                      **fields)

        backup = SpeechStream(self.session.app.store, self.key, hedge_mark,
                              self.session.reply_voice, model=self.session.tts_model,
                              max_seconds=self.session.options.reply_speech_seconds)
        opening_backup = asyncio.ensure_future(backup.open())
        waiting, winner = {self.opening, opening_backup}, None
        try:
            while waiting and winner is None:
                timeout = max(0, limit - loop.time()) if self.opening in waiting else None
                done, waiting = await asyncio.wait(waiting, timeout=timeout,
                                                   return_when=asyncio.FIRST_COMPLETED)
                if not done:  # Inworld's limit passed; OpenAI may still open.
                    waiting.discard(self.opening)
                    await self.give_up_opening()
                # Inworld first when both opened at once: it is the voice the home chose.
                for task, name in ((self.opening, "inworld"), (opening_backup, "openai")):
                    if task in done and task.exception() is None:
                        winner = name
                        break
            self.mark_tts("tts_hedge_result", winner=winner or "none",
                          ms=round((monotonic() - started) * 1000))
            if winner is None:
                raise AppError("The voice service could not connect.", 502,
                               code="no_speech_connection")
            if winner == "inworld":
                return None
            self.tts_provider, self.tts_model = "openai", self.session.tts_model
            return backup
        finally:
            if winner != "openai":
                opening_backup.cancel()
                await asyncio.gather(opening_backup, return_exceptions=True)
                await backup.close()
            elif not self.opening.done():
                self.opening.cancel()
                await asyncio.gather(self.opening, return_exceptions=True)

    async def speak_fallback(self, rest, segments, speech=None):
        """OpenAI says the parts the primary provider left unsaid, then the rest of the reply as
        it streams in, without waiting for its end. Native fragments are put into sentences
        again; the app's notices stay whole, said in the listener's language. An OpenAI stream
        that already opened beside the primary one is used as it is."""
        def retry_mark(event, **fields):
            self.mark_tts(event, attempt="retry", **fields)

        chunker = SentenceChunker() if self.tts_native else None
        if speech is not None:
            await self.speech.close()
            self.speech = speech
        else:
            self.speech = SpeechStream(self.session.app.store, self.key, retry_mark,
                                       self.session.reply_voice, model=self.session.tts_model,
                                       max_seconds=self.session.options.reply_speech_seconds)
            await self.speech.open()  # While the agent is still writing.

        async def say(pieces):
            for piece in pieces:
                for script in speech_parts(piece):
                    if isinstance(piece, Notice):
                        script = Notice(script, piece.sample)
                    await self.speech.speak(script, self.emit)

        async def add(part):
            if chunker is None:
                await say([part])
            elif isinstance(part, Notice):
                await say([*chunker.flush(), part])
            else:
                await say(chunker.feed(part))

        for part in rest:
            await add(part)
        while segments is not None and (segment := await segments.get()) is not None:
            self.note_spoken(segment)
            await add(segment)
        await say(chunker.flush() if chunker is not None else [])

    def note_synthesis_start(self):
        # Queue the marker with this speculation's audio. An abandoned attempt never advances
        # the speaker's ring, and synthesis proceeds without waiting for the speaker.
        if self.session.household:
            self.pcm.put_nowait(b"")

    async def emit(self, pcm: bytes):
        if self.pcm_bytes + len(pcm) > SPEECH_RATE * 2 * self.session.options.reply_speech_seconds:
            raise AppError("The reply is too long to play. Ask for a shorter answer.", 502)
        self.pcm_bytes += len(pcm)
        self.pcm.put_nowait(pcm)

    async def cancel(self, reason: str):
        """Abandon uncommitted work: nothing has been persisted and no write has run."""
        stage = ("transcribing" if not self.transcribed.is_set()
                 else "transcribed" if self.agent_task is None
                 else "answering" if not self.agent_task.done()
                 else "speaking")
        self.abandoned = reason
        self.mark("speculation_cancelled", reason=reason, stage=stage)
        tasks = [
            task for task in (self.task, self.opening, self.agent_task, self.speaker_task)
            if task is not None
        ]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.speech.close()

    async def stop_speech(self):
        """The listener stopped playback: stop synthesizing, but let the answer finish."""
        if self.speaker_task is not None and not self.speaker_task.done():
            self.mark("tts_stopped")
            self.speaker_task.cancel()
            await asyncio.gather(self.speaker_task, return_exceptions=True)


@dataclass
class Pending:
    """A start ("onset") or resumption ("resume") of speech that the enforced speech check holds
    back until it hears speech in the sound."""

    kind: str
    at: int  # Where in the listening stream it happened.
    event_ms: int  # When, in the call's log lines.
    note: Note | None  # Its speech_check line; None when the check failed.


class Utterance:
    """One request as it is heard: its speech detector, what it has streamed to live
    transcription, and the speculative answer begun at its latest tentative endpoint."""

    def __init__(self, session, wake_sound_ms: int = 0):
        self.session = session
        self.detector = TurnDetector(session.pause_ms, session.options.tentative_pause_ms,
                                     session.levels, wake_sound_ms=wake_sound_ms,
                                     endpointing=session.endpointing)
        self.speculation: Speculation | None = None
        self.generation = 0  # Tentative endpoints so far; each begins a speculation.
        self.heard = False  # Its start of speech began a turn.
        self.fresh = False  # The turn began after its audio was last streamed.
        # A start or resumption of speech that the enforced speech check has yet to decide.
        self.pending: Pending | None = None
        self.live = False  # Live transcription of its current segment has begun.
        self.streamed = 0  # Bytes of its audio sent to that transcription.
        # Tentative endpoints before the session's transcriber began to hear it: a stream that
        # committed cannot take more of the request, so resumed speech may start a fresh one.
        self.segment = 0
        # Where its audio starts in the listening stream, for the speech check.
        self.offset = session.check.samples if session.check else 0

    def sample(self, event: str) -> int:
        """Where in the listening stream the detector's latest such event happened."""
        return self.offset + self.detector.at[event] * (MIC_BLOCK // 2)

    def since(self, at: int) -> int:
        """Milliseconds of audio the detector has heard after this sample of the stream."""
        return (self.offset + self.detector.blocks * (MIC_BLOCK // 2) - at) * 1000 // MIC_RATE

    def speech_ms(self) -> int:
        """How long ago its speech began, 0 before it does."""
        return self.since(self.sample("onset")) if self.detector.speaking else 0

    async def stream(self):
        """Send new speech to live transcription, up to the next tentative endpoint."""
        session, detector, stt = self.session, self.detector, self.session.stt
        current = self.generation == self.segment
        if self.heard and not self.live and current and stt is not None and stt.available:
            # Speech that began while the transcriber was connecting is sent as a catch-up:
            # the whole request so far, when resumed speech started a fresh stream.
            await stt.begin()
            self.live, self.streamed = True, 0
            if self.segment:
                session.mark("stt_resume_caught_up", gen=self.generation,
                             audio_ms=len(detector.audio) * 500 // MIC_RATE)
            elif not self.fresh:
                session.mark("stt_late_start", audio_ms=len(detector.audio) * 500 // MIC_RATE)
        self.fresh = False
        # The tentative endpoint commits what was said. Later audio has no use there:
        # a confirmed turn keeps that transcript; a resumed one goes to a fresh stream or is
        # transcribed whole.
        if self.live and current and stt.available:
            await stt.append(bytes(detector.audio[self.streamed:]))
            self.streamed = len(detector.audio)

    def tentative(self, key: str):
        """Begin answering what has been said so far."""
        session = self.session
        self.generation += 1
        live = self.live and self.generation == self.segment + 1 and session.stt.available
        session.mark("tentative_endpoint", gen=self.generation, stt="live" if live else "upload")
        session.turn_stats["speech_rms"] = round(self.detector.speech_level)
        self.speculation = Speculation(
            session, key, self.generation, self.detector.trimmed(), live=live,
        )

    async def resume(self, **check):
        """The request goes on. Where the provider allows, a fresh stream starts now and is caught
        up with the whole request, so the next tentative endpoint commits it like live speech;
        otherwise the next speculation transcribes it whole."""
        detector = self.detector
        self.session.mark("speech_resumed", gen=self.generation, rms=round(detector.resume_level),
                          speech_rms=round(detector.speech_level), floor=round(detector.noise),
                          **check)
        await self.cancel("speech_resumed")
        if self.session.restart_transcriber():
            self.live, self.streamed, self.segment = False, 0, self.generation

    async def cancel(self, reason: str):
        if self.speculation is not None:
            await self.speculation.cancel(reason)
            self.speculation = None


class VoiceSession(VoiceConversation):
    def __init__(
        self, socket, app, user, *, thread_id=None, household=False, debug=False,
        call_id=None, speaker_entity=None, wake_sound_ms=0, announcement=None,
        endpointing: Endpointing | None = None, on_over=lambda: None,
    ):
        super().__init__(socket, app, user, thread_id=thread_id, household=household, debug=debug,
                         speaker_entity=speaker_entity)
        # A due reminder that Bratan opened this call to say, or None for a call the user began.
        self.announcement = announcement
        if announcement is not None:
            self.notes.append({"role": "developer", "content": announcement.note})
        settings = app.store.settings()
        self.options = app.options
        self.pause_ms = settings["live_pause_ms"]
        self.reply_voice = settings["reply_voice"]
        self.live_stt_model = settings["live_stt_model"]
        self.upload_stt_model = settings["upload_stt_model"]
        self.tts_model = settings["tts_model"]
        self.stt_provider = settings["stt_provider"]
        self.tts_provider = settings["tts_provider"]
        self.health = app.speech_health
        self.inworld_native_streaming = inworld_native_enabled(settings)
        self.stt_openai_fallback = settings["stt_openai_fallback"]
        self.tts_openai_fallback = settings["tts_openai_fallback"]
        self.eleven_price = (app.store.speech_tariff("elevenlabs", "stt",
                                                    settings["eleven_stt_model"])
                             if self.stt_provider == "elevenlabs" else None)
        self.inworld_price = (app.store.speech_tariff("inworld", "tts",
                                                     settings["inworld_tts_model"])
                              if self.tts_provider == "inworld" else None)
        self.inworld_voice = settings["inworld_voice"]
        self.stt_context = eleven_context(settings["languages"])
        self.eleven_key = (self.external_key("elevenlabs")
                           if self.stt_provider == "elevenlabs" else "")
        self.inworld_key = (self.external_key("inworld")
                            if self.tts_provider == "inworld" else "")
        self.active_stt_model = (settings["eleven_stt_model"] if self.stt_provider == "elevenlabs"
                                 else self.live_stt_model)
        self.active_tts_model = (settings["inworld_tts_model"] if self.tts_provider == "inworld"
                                 else self.tts_model)
        self.wake_sound_ms = wake_sound_ms  # Applies to the first turn of the call only.
        # The latest reply's quiet end, and how much of it was left to play when the speaker
        # reopened its microphone (None: not reported).
        self.reply_quiet_ms = 0
        self.reply_tail_ms = None
        self.endpointing = endpointing or Endpointing()
        self.idle_seconds = settings["live_idle_seconds"]
        self.max_seconds = settings["live_max_seconds"]
        # Silero's view of each turn's audio (speech_check.py): logged in shadow; enforced, a
        # sound without speech neither starts a turn nor resumes one.
        mode = self.options.turn_check_speech
        self.check = (SpeechCheck(self.options.turn_check_speech_threshold, self.mark,
                                  enforce=mode == "enforce")
                      if mode in ("shadow", "enforce") else None)
        # A resumption is decided before the detector could hear the next tentative end; a start
        # waits for the end of its sound.
        self.resume_window_ms = min(DECIDE_MS, self.options.tentative_pause_ms - 64)
        # The first start of speech in a call the user opened is the request. A wake sound can
        # hide its beginning from the check, so it is never vetoed.
        self.request_due = announcement is None
        self.stop_command = stop_command(settings["stop_words"])
        self.call_id = call_id or uuid4().hex[:16]
        self.started = monotonic()
        self.turn_number = 0
        self.phase = "connect"
        self.stt = None
        self.stt_opening = None
        self.retired_stt: set[asyncio.Task] = set()  # Replaced streams that are still closing.
        # The answer before this turn's, or the last one of the call before: it may still be
        # finishing after a local stop, and one turn runs at a time.
        self.previous_answer = getattr(app, "last_answer", None)
        self.on_over = on_over  # Called once the call has ended for its client: another may begin.
        self.utterance: Utterance | None = None  # The request being listened for.
        self.limit = None  # The timeout that ends the call, and why it does.
        self.limit_reason = "session_limit"
        # The room's background level carries over from one turn to the next.
        self.levels = deque(maxlen=FLOOR_BLOCKS)
        self.timeline = {}
        self.counts = Counter()
        # For the whole call: each turn's outcome in order, and when speech first began.
        self.outcomes = []
        self.closed_reason = None
        self.ready_at = None
        self.first_onset_ms = None
        self.turn_stats = new_turn_stats()
        self.lag = LoopLag()

    def external_key(self, provider):
        try:
            return self.app.store.speech_key(provider)
        except AppError:
            LOGGER.warning("speech provider=%s event=credential_unavailable", provider)
            return ""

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
            elif text and text.startswith("{"):
                self.note_client(text)
            elif text in events:
                return text

    def note_client(self, text):
        """A report from the speaker that answers nothing the call waits for."""
        try:
            report = json.loads(text)
        except ValueError:
            return
        if not isinstance(report, dict) or type(ms := report.get("ms")) is not int:
            return
        if report.get("type") == "reply_tail":
            self.reply_tail_ms = ms
        elif report.get("type") == "reply_playing" and "reply_started" in self.timeline:
            # The speaker counts from the reply's announcement, so a late report still counts.
            self.timeline["client_playback_started"] = self.timeline["reply_started"] + ms

    def echo_mask_ms(self) -> int:
        """How long the start of the next turn may still hold the reply's own speech."""
        tail, self.reply_tail_ms = self.reply_tail_ms, None
        if tail is None:
            return 0
        mask = tail + PLAYBACK_DELAY_MS - self.reply_quiet_ms + ECHO_MARGIN_MS
        mask = max(0, min(MAX_ECHO_MS, mask))
        self.mark("reply_echo", tail_ms=tail, quiet_ms=self.reply_quiet_ms, mask_ms=mask)
        return mask

    def waits_for_speech(self) -> bool:
        """Whether the call only listens and nobody has begun a request. Speech that has just
        begun can be the wake word that another speaker heard."""
        return (self.phase == "listening" and self.utterance is not None
                and self.utterance.speech_ms() < WAKE_WORD_MS)

    def hand_over(self) -> bool:
        """End the call, which only listens, for a speaker that has heard the wake word."""
        if self.phase != "listening" or self.limit.expired():
            return False
        self.limit_reason = "handed_over"
        self.limit.reschedule(asyncio.get_running_loop().time())
        return True

    async def ensure_transcriber(self, key):
        """Keep one live transcription session open per call; replace it after a failure."""
        if self.stt_opening is not None and not self.stt_opening.done():
            return
        if self.stt is not None and self.stt.failure is None:
            return
        if self.stt is not None:
            await self.stt.close()  # Already failed: closing does not wait for the server.
        if self.stt_provider == "elevenlabs":
            if blocked := self.eleven_blocked():
                # Its key, account or model was refused: requests are uploaded instead.
                self.mark("stt_provider_skipped", provider="elevenlabs",
                          model=self.active_stt_model, reason=blocked["code"], target="openai")
                return
            self.stt = self.eleven_transcriber()
        else:
            def stt_mark(event, **fields):
                self.mark(event, provider="openai", model=self.live_stt_model, **fields)
            self.stt = LiveTranscriber(self.app.store, key, stt_mark, model=self.live_stt_model)
        self.stt_opening = asyncio.create_task(self.stt.open())

    def eleven_transcriber(self):
        return ElevenTranscriber(
            self.app.store, self.eleven_key, self.mark, model=self.active_stt_model,
            snapshot=self.eleven_price, health=self.health, context=self.stt_context,
        )

    def eleven_blocked(self) -> dict | None:
        """The ElevenLabs error that keeps calls on the OpenAI fallback for now, if any."""
        return self.health.blocked("elevenlabs") if self.stt_openai_fallback else None

    def restart_transcriber(self) -> bool:
        """ElevenLabs cannot clear a stream, so resumed speech goes on to one that has heard none
        of the request: the session's stream if unused, else a fresh one, usually open by the
        next endpoint. Returns whether there is one."""
        old = self.stt
        if self.stt_provider != "elevenlabs" or old is None or self.eleven_blocked():
            return False
        if old.failure is None and not old.requests:
            return True
        self.stt = self.eleven_transcriber()
        self.stt_opening = asyncio.create_task(self.stt.open())
        # The old stream closes beside the call: closing waits for the provider.
        retired = asyncio.create_task(old.close())
        self.retired_stt.add(retired)
        retired.add_done_callback(self.retired_stt.discard)
        self.mark("stt_restart", reason=old.failure or "committed")
        return True

    async def capture_turn(self, key):
        """Listen until a confirmed end of speech with words; returns its speculation. Stop
        words end the call instead."""
        await self.ensure_transcriber(key)
        if self.check:
            self.check.start()
        utterance = self.utterance = Utterance(self, self.wake_sound_ms or self.echo_mask_ms())
        self.wake_sound_ms = 0
        deadline = asyncio.get_running_loop().time() + self.idle_seconds
        try:
            while True:
                data = await self.microphone(utterance.detector.speaking, deadline)
                # Block by block, so that the speech check decides a sound before the detector
                # can hear what follows it.
                for start in range(0, len(data), MIC_BLOCK):
                    piece = data[start:start + MIC_BLOCK]
                    if self.check:
                        self.check.feed(piece)
                    events = utterance.detector.feed(piece)
                    if self.check and self.check.enforce:
                        events = await self.judge(utterance, events)
                    for event in events:
                        if event == "onset":
                            await self.begin_turn(utterance)
                            self.note_speech("onset", utterance)
                        elif event == "tentative":
                            await utterance.stream()
                            utterance.tentative(key)
                        elif event == "resumed" and utterance.speculation is not None:
                            await utterance.resume()
                            self.note_speech("resume", utterance)
                        elif event == "confirmed":
                            if (speculation := await self.confirm(utterance)) is not None:
                                return speculation
                            # Sound without words: listen on.
                            utterance = self.utterance = Utterance(self)
                    # Audio keeps coming through the pause, so stop words end the call once
                    # their transcript is in, without waiting for the pause to confirm the turn.
                    if self.stop_heard(utterance):
                        await self.end_on_stop_words(utterance, "tentative")
                await utterance.stream()
        finally:
            if pending := utterance.pending:
                self.check.decide(pending.note, "unfinished", utterance.since(pending.at))
            await utterance.cancel("call_ended")
            if self.stt is not None:
                self.stt.settle()
            if self.check:
                self.check.finish()

    async def judge(self, utterance, events):
        """The enforced speech check: a start or resumption of speech waits until Silero hears
        speech in its sound. A start without speech is dropped when its sound ends; a resumption
        without speech, after half a second, and the pause goes on as if it had been quiet.
        Returns the events that go on."""
        check, detector = self.check, utterance.detector
        if "onset" in events:
            events = [event for event in events if event != "onset"]
            if self.request_due:
                self.request_due = False
                await self.begin_turn(utterance, check="exempt")
                check.decide(self.note_speech("onset", utterance), "exempt", 0)
            else:
                utterance.pending = self.hold("onset", utterance)
        if "resumed" in events:
            events = [event for event in events if event != "resumed"]
            if utterance.speculation is not None:
                utterance.pending = self.hold("resume", utterance)
        pending = utterance.pending
        if pending is None:
            return events
        waited = utterance.since(pending.at)
        if check.hears(pending.at):
            utterance.pending = None
            check.decide(pending.note, "kept", waited)
            if pending.kind == "onset":
                await self.begin_turn(utterance, check="kept", check_ms=waited)
            else:
                await utterance.resume(check="kept", check_ms=waited)
            return events
        if pending.kind == "onset":
            if "tentative" not in events and "confirmed" not in events:
                return events  # The sound goes on: speech in it can still start the turn.
            self.veto(utterance, pending, waited, detector.onset_level)
            detector.drop()
            return []
        if not check.heard_past(pending.at, self.resume_window_ms) and "tentative" not in events:
            return events
        self.veto(utterance, pending, waited, detector.resume_level)
        return [event for event in events if event != "tentative"] + detector.overlook()

    def hold(self, kind, utterance) -> Pending:
        """A start or resumption of speech heard now that waits for the check's decision."""
        at = utterance.sample("onset" if kind == "onset" else "resumed")
        event_ms = round((monotonic() - self.started) * 1000)
        note = self.check.note(kind, at, gen=utterance.generation, event_ms=event_ms)
        return Pending(kind, at, event_ms, note)

    def veto(self, utterance, pending, waited, level):
        utterance.pending = None
        self.mark("speech_vetoed", kind=pending.kind, gen=utterance.generation,
                  event_ms=pending.event_ms, speech=self.check.highest(pending.at),
                  sound_ms=waited, rms=round(level), floor=round(utterance.detector.noise))
        self.check.decide(pending.note, "vetoed", waited)

    async def confirm(self, utterance):
        """A confirmed end of speech: its speculation if it heard words, or None. Stop words
        that the pause did not end the call on yet end it now."""
        detector = utterance.detector
        self.mark("confirmed", gen=utterance.generation, pause_ms=self.pause_ms)
        # A pause that went on through sounds the check overlooked can outlast the setting.
        overlooked_ms = max(0, detector.quiet - detector.pause_blocks) * BLOCK_MS
        self.timeline["speech_end"] = self.timeline["confirmed"] - self.pause_ms - overlooked_ms
        speculation = utterance.speculation
        # "processing" closes a speaker's microphone, so it waits for a usable transcript. Sound
        # without words keeps listening on the same stream.
        await speculation.transcribed.wait()
        self.note_speech_stats(utterance, "confirmed")
        if speculation.transcript is None:
            # Re-raise the transcription error from the speculation.
            try:
                await asyncio.gather(speculation.task)
            except Exception as error:
                reason = speculation.abandoned or type(error).__name__
                self.speech_failed("stt", speculation, reason)
                self.end_turn("stt_failed", reason=reason, **self.turn_timing(speculation),
                              **speculation.stats)
                raise
        if not speculation.transcript:
            utterance.speculation = None
            await speculation.cancel("no_speech")
            self.end_turn("no_speech", **self.turn_timing(speculation), **speculation.stats)
            return None
        if self.only_stop_words(speculation.transcript):
            await self.end_on_stop_words(utterance, "confirmed")
        self.phase = "processing"
        await self.send("processing")
        await speculation.prepared.wait()
        if speculation.turn is None:
            await asyncio.gather(speculation.task)  # Raises the failure.
        utterance.speculation = None
        return speculation

    def note_speech_stats(self, utterance, end):
        """The speech check's view of the request, from its lead-in to its `end` event."""
        if self.check:
            self.turn_stats.update(self.check.stats(
                utterance.sample("onset") - LEAD_IN_BLOCKS * MIC_BLOCK // 2,
                utterance.sample(end)))

    def only_stop_words(self, transcript) -> bool:
        """Whether a transcript says nothing but the home's stop words."""
        return bool(self.stop_command and transcript and self.stop_command.match(transcript))

    def stop_heard(self, utterance) -> bool:
        """Whether the pause going on follows only stop words: the user is quiet, and no
        resumption of speech awaits the speech check."""
        speculation = utterance.speculation
        return (speculation is not None and speculation.transcribed.is_set()
                and utterance.pending is None and not utterance.detector.loud_run
                and self.only_stop_words(speculation.transcript))

    async def end_on_stop_words(self, utterance, endpoint):
        """Stop words end the call, like a speaker's own stop word. Nothing was saved or
        changed: the agent never got them."""
        speculation, utterance.speculation = utterance.speculation, None
        await speculation.cancel("stop_command")
        if endpoint == "tentative":
            self.note_speech_stats(utterance, endpoint)
        self.end_turn("stop_command", endpoint=endpoint, **self.turn_timing(speculation),
                      **speculation.stats)
        raise EndCall("stopped")

    def note_speech(self, kind, utterance):
        """Give the speech check a start ("onset") or resumption ("resume") of speech heard now;
        returns its note."""
        if not self.check:
            return None
        return self.check.note(kind, utterance.sample("onset" if kind == "onset" else "resumed"),
                               gen=utterance.generation,
                               event_ms=round((monotonic() - self.started) * 1000))

    async def microphone(self, speaking: bool, deadline: float) -> bytes:
        """The next microphone frame. Listening ends at the idle deadline, and a request fails
        if its audio stops for four seconds."""
        remaining = 4 if speaking else max(0, deadline - asyncio.get_running_loop().time())
        try:
            async with asyncio.timeout(remaining):
                message = await self.browser.receive()
        except TimeoutError as error:
            if speaking:
                raise AppError(
                    "Microphone audio stopped mid-request. Please try again.",
                ) from error
            raise
        data = message.get("bytes")
        if data is None:
            raise EndCall("stopped")
        if not 2 <= len(data) <= 8192 or len(data) % 2:
            raise AppError("Invalid microphone audio frame.")
        return data

    async def begin_turn(self, utterance, **check):
        """Speech begins a new turn."""
        utterance.heard = utterance.fresh = True
        detector = utterance.detector
        self.turn_number += 1
        self.timeline, self.counts = {}, Counter()
        self.turn_stats = new_turn_stats()
        self.lag.take()  # Each turn's summary has the largest lag since its speech began.
        self.mark("speech_started", rms=round(detector.onset_level), floor=round(detector.noise),
                  **check)
        if self.first_onset_ms is None and self.ready_at is not None:
            self.first_onset_ms = round(self.timeline["speech_started"] - self.ready_at)
        await self.send("speech_started")
        if warm := getattr(self.app.provider, "warm", None):
            warm()  # The agent's connection is ready when the request is.

    async def deliver(self, speculation):
        """Stream the reply PCM to the client as it is synthesized."""
        self.phase = "sending_audio"
        self.mark("reply_started", ready_ms=speculation.pcm_bytes * 500 // SPEECH_RATE)
        text = "".join(speculation.spoken_text) or speculation.turn.result
        await self.send("reply", text[:500])
        sent = 0
        end = b""  # The reply's last 1.5 s, for its quiet end.
        while (pcm := await speculation.pcm.get()) is not None:
            if not pcm:
                await self.send("synthesizing")
                continue
            if not sent:
                self.mark("first_audio_sent")
            for offset in range(0, len(pcm), REPLY_CHUNK):
                await self.browser.send_bytes(pcm[offset:offset + REPLY_CHUNK])
            sent += len(pcm)
            end = (end + pcm)[-SPEECH_RATE * 3:]
        self.reply_quiet_ms = quiet_end_ms(end)
        if not sent:
            await self.send("error", speculation.speech_failure
                            or "The speech service returned no audio.")
            return False
        await self.send("audio_end")
        self.phase = "waiting_for_player"
        self.mark("audio_sent", pcm_bytes=sent, audio_ms=sent * 500 // SPEECH_RATE,
                  quiet_ms=self.reply_quiet_ms, failure=speculation.speech_failure or "none")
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
            await self.send("error", str(error), **error.details)
            return False
        self.mark("turn_committed", gen=speculation.generation)
        finisher = asyncio.create_task(self.save_when_answered(speculation))
        render = asyncio.create_task(self.deliver(speculation))
        player = asyncio.create_task(self.expect("playback_finished", "listen"))
        delivered, event = False, None
        try:
            # Synthesis, then playback of the longest reply allowed.
            async with asyncio.timeout(
                    SYNTHESIS_TIMEOUT + self.options.reply_speech_seconds + 10):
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
        if outcome == "not_delivered":
            self.speech_failed("tts", speculation, "no_audio")
        frame = {"summary": speech_summary(speculation.trail), "call_id": self.call_id,
                 "call_turn": speculation.call_turn, **timing}
        await self.capture(speculation.turn, DebugFrame("Voice turn timing", frame).view())
        await self.frames_saved(speculation.turn)

    def speech_failed(self, route, speculation, reason):
        """A turn that speech left without an answer, for Settings: it has no chat to show it."""
        failures = getattr(self.app, "call_failures", None)
        if failures is None:
            return
        prefix = route.upper() + ": "
        summary = next((line for line in speech_summary(speculation.trail)
                        if line.startswith(prefix)), "")
        failures.add(route, call_id=self.call_id, reason=reason, summary=summary,
                     side="speaker" if self.household else "dashboard")

    async def save_when_answered(self, speculation):
        turn = speculation.turn
        await speculation.answering.wait()
        agent = speculation.agent_task
        if agent is not None:
            try:
                async with asyncio.timeout(self.options.answer_timeout_seconds + 5):
                    await asyncio.gather(asyncio.shield(agent), return_exceptions=True)
            except TimeoutError:
                agent.cancel()
                await asyncio.gather(agent, return_exceptions=True)
        await self.finish(turn)
        self.mark("turn_saved", status="complete" if turn.complete else "interrupted",
                  thread_id=turn.thread_id or "none", turn_id=turn.turn_id or "none")

    def turn_timing(self, speculation) -> dict:
        """Milestones in milliseconds after the end of the user's speech."""
        end = self.timeline.get("speech_end")
        values = {"stt": speculation.stt_mode, "speculations": speculation.generation,
                  "stt_provider": speculation.stt_provider, "stt_model": speculation.stt_model,
                  "tts_provider": speculation.tts_provider, "tts_model": speculation.tts_model,
                  "tts_strategy": ("sentence_boundary" if speculation.tts_native else "manual")
                  if speculation.tts_provider == "inworld" else "openai"}
        for event in ("tentative_endpoint", "stt_final", "agent_first_text", "agent_finished",
                      "tts_first_audio", "confirmed", "first_audio_sent", "audio_sent"):
            if end is not None and event in self.timeline:
                values[f"{event}_ms"] = round(self.timeline[event] - end)
        if end is not None and (playing := self.timeline.get("client_playback_started")):
            # When the player began; Voice PE sounds PLAYBACK_DELAY_MS later.
            values["playing_ms"] = round(playing - end)
        values["reply_audio_ms"] = speculation.pcm_bytes * 500 // SPEECH_RATE
        return values

    def summarize(self, speculation, outcome) -> dict:
        timing = self.turn_timing(speculation)
        summary = {"outcome": outcome, "ttfu_ms": timing.pop("first_audio_sent_ms", "none"),
                   "cancelled": self.counts["speculation_cancelled"],
                   "write_waits": self.counts["write_gate_wait"], **self.lag.take(),
                   **speculation.stats, **timing}
        self.end_turn(**summary)
        return summary

    def end_turn(self, outcome, **fields):
        if "loop_lag_ms" not in fields:
            fields.update(self.lag.take())
        self.outcomes.append(outcome)
        self.mark("turn_summary", outcome=outcome, **fields)

    def mark_closed(self, reason):
        """The call's last line: how it ended and what each of its turns came to."""
        self.closed_reason = reason
        fields = {"phase": self.phase, "reason": reason,
                  "outcomes": ",".join(self.outcomes) or "none",
                  "first_onset_ms": "none" if self.first_onset_ms is None else self.first_onset_ms}
        if self.check:
            fields.update(self.check.close())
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
                # What hearing and answering this utterance spends joins its turn. Tasks it
                # starts, such as a reply still being spoken, keep its tab.
                async with charged_to(self.turn_spending()):
                    speculation = await self.capture_turn(key)
                    if not await self.respond(speculation):
                        return
        finally:
            self.app.last_answer = self.previous_answer
            self.on_over()
            if self.previous_answer is not None:
                await asyncio.gather(asyncio.shield(self.previous_answer), return_exceptions=True)
            if self.stt_opening is not None:
                self.stt_opening.cancel()
                await asyncio.gather(self.stt_opening, return_exceptions=True)
            if self.stt is not None:
                self.stt.settle()  # run() closes the session once the client knows the end.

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
        self.reply_quiet_ms = quiet_end_ms(audio[-SPEECH_RATE * 3:])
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
        key = self.app.store.api_key()
        if not key:
            self.mark_closed("no_api_key")
            await self.send("error", NO_KEY)
            return
        self.limit = asyncio.timeout(self.max_seconds)
        warning = asyncio.create_task(self.warn_at_limit())
        self.lag.start()
        reason = "ended"
        try:
            async with self.limit, charged_to(self.spending):
                await self.conversation(key)
        except EndCall as stop:
            reason = str(stop)
            await self.send("closed", {"reason": str(stop)})
        except TimeoutError:
            reason = self.limit_reason if self.limit.expired() else "idle"
            await self.send("closed", {"reason": reason})
        except AppError as error:
            reason = type(error).__name__
            await self.send("error", str(error), **error.details)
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
            await self.lag.stop()
            if self.stt_opening is not None and not self.stt_opening.done():
                self.stt_opening.cancel()
                await asyncio.gather(self.stt_opening, return_exceptions=True)
            if self.stt is not None:
                # Closing waits for the provider, up to 0.2 s, so it comes after the client heard
                # that the call ended.
                await self.stt.close()
            await asyncio.gather(*self.retired_stt, return_exceptions=True)


class EndCall(Exception):
    """A local stop or disconnect ended the conversation."""
