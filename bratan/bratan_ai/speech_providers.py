"""Streaming speech adapters. All audio stays in memory; logs contain only protocol metadata.

ADAPTERS has one class for each provider a home can choose: it says what the provider can do and
opens its streams, so that a call or a reminder works with any of them alike (speech_route)."""

import asyncio
import base64
import json
import logging
import re
import time
from contextlib import suppress
from datetime import UTC, datetime
from functools import partial
from math import ceil
from time import monotonic
from urllib.parse import urlencode
from uuid import uuid4

import requests
from babel import Locale, UnknownLocaleError
from websockets.asyncio.client import connect
from websockets.exceptions import (
    ConnectionClosed,
    ConnectionClosedOK,
    InvalidStatus,
    WebSocketException,
)

from .context import in_america
from .diagnostics import (
    Answered,
    ConnectStages,
    connection_stats,
    log_provider,
    provider_failed,
)
from .errors import AppError
from .model_registry import EXTERNAL, PROVIDERS, ROUTES
from .rates import METERS, price_row
from .speech import (
    CONNECT_TIMEOUT,
    LOGGER,
    SENTENCE_ENDED,
    SILENCE_LIMIT,
    SPEECH_RATE,
    SPOKEN,
    SpeechStream,
    Transcript,
    diagnostic_token,
    error_fields,
    speech_parts,
    speech_text,
    stream_reply,
)
from .store import CALL_HOLD
from .streaming import LiveTranscriber

ELEVEN_SOCKET = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
INWORLD_SOCKET = "wss://api.inworld.ai/tts/v1/voice:streamBidirectional"
INWORLD_VOICES = "https://api.inworld.ai/tts/v1/voices"
# Mistral's own choice of place, and the United States: 0.3 s sooner in America, for 10% more.
MISTRAL_HOST, MISTRAL_US_HOST = "api.mistral.ai", "api.us.mistral.ai"
# The languages that Mistral can be told to speak. Untold it goes by the text, and misreads one
# without a word, such as "21:30." or "−3 °C". Told Russian, it garbled the numbers of an English
# reply or said them in Russian 9 times of 17, and untold never (Dec 29).
MISTRAL_LANGUAGES = frozenset(
    "ar bg ca cs da de el en es fi fil fr hi hr hu id is it ja ko lv nl no pl pt ro ru sk sl sv "
    "ta th tr uk vi yue zh".split())
WORD = re.compile(r"(?<!°)[^\W\d_]")  # A letter that is not a degree's, in any script.
# Only models documented to accept the native strategy. Free-form model IDs retain manual mode.
INWORLD_SENTENCE_MODELS = frozenset({"inworld-tts-2", "inworld-tts-2-flash"})
ELEVEN_RATE = 16000
ELEVEN_CHUNK = 3200  # 100 ms of mono PCM16.
# A backlog (a catch-up or a whole buffered request) goes in 1 s chunks: a 5 s request is
# transcribed ~130 ms sooner than in 100 ms chunks (Dec 22 measurement).
ELEVEN_BURST = 32000
ELEVEN_CONTEXT = 50  # Characters of preceding text that ElevenLabs recommends at most.
# Each provider's own ceilings, about three times the slowest seen in production on Dec 19–22:
# ElevenLabs connected within 493 ms and answered live commits within 318 ms, Inworld connected
# within 577 ms. A commit after a backlog also waits for that audio: a replay of 17 s took 2.2 s.
ELEVEN_CONNECT_TIMEOUT = 1.5
ELEVEN_COMMIT_TIMEOUT = 1.5
ELEVEN_BACKLOG_TIMEOUT = 0.15  # Seconds more per second of backlog.
# A transcript's language label follows it: on Dec 22 a median 15 ms later, 99.8% within 150 ms.
ELEVEN_LABEL_TIMEOUT = 0.15
# ElevenLabs closes a stream 15 s after its latest transcript (measured Dec 29). One that it closes
# after more than these seconds without a word was idle, not broken: a new one is as good.
ELEVEN_IDLE = 5
# Inworld's and Mistral's limit once the reply's first text is ready. A call opens them at the
# tentative end of speech, long before that, so there they may take up to TTS_OPEN_CEILING.
# Mistral opens in a median 0.6 s, but one time in twenty in 1.6 to 2.7 s (Dec 29).
INWORLD_CONNECT_TIMEOUT = 2
MISTRAL_CONNECT_TIMEOUT = 3
TTS_OPEN_CEILING = 30
# Mistral keeps finished sentences until about a hundred characters have come. A writer silent for
# this long after one, such as for a tool, has it said now.
MISTRAL_PATIENCE = 0.15
# Mistral's Dmitri is 5 dB quieter than Inworld's Timofey (46 phrases, Dec 29), and Mistral has no
# setting for it. Peaks above the knee, a share of full scale, are rounded: 5 dB would clip them.
MISTRAL_GAIN = 10 ** (5 / 20)
MISTRAL_KNEE = 0.7
# How long a connection opened ahead of its reply may take to show that it still works.
MISTRAL_PONG_TIMEOUT = 1
# Errors that recur on every request until the key, the account or the settings change.
ELEVEN_ACCOUNT_ERRORS = frozenset({"auth_error", "quota_exceeded", "unaccepted_terms"})
INWORLD_REFUSALS = {3: "invalid_argument", 5: "not_found", 7: "permission_denied",
                    16: "unauthenticated"}
BLOCK_SECONDS = 600
# The HTTP statuses that a wrong key or setting, or an account without money, gets every time, with
# advice for those that may come without words.
REFUSALS = {400: "", 401: "", 402: "A spending limit is reached, or no credits are left.", 403: ""}
# Inworld and Mistral take square brackets for steering tags and drop the words in them.
STEERING_BRACKETS = str.maketrans("[]", "()")
# Mistral makes a nonsense syllable of an emoji (in 4 of 12 replies on Dec 29).
EMOJI = re.compile("(?:[\u2300-\u27bf\u2b00-\u2bff\U0001f000-\U0001faff][\ufe0f\u200d]*)+")
SPEECH_ERRORS = (AppError, OSError, ValueError, TimeoutError, WebSocketException)


def ms(start):
    return round((monotonic() - start) * 1000)


def louder(audio: bytes) -> bytes:
    """Mistral's 16-bit samples as loud as Inworld's, none of them clipped."""
    import numpy as np  # Here, as in wake_check, which has it loaded when Bratan starts.

    level = np.frombuffer(audio, "<i2") * (MISTRAL_GAIN / 32768)
    size, room = np.abs(level), 1 - MISTRAL_KNEE
    rounded = MISTRAL_KNEE + room * np.tanh((size - MISTRAL_KNEE) / room)
    level = np.where(size > MISTRAL_KNEE, np.copysign(rounded, level), level)
    return np.rint(level * 32768).astype("<i2").tobytes()


def known_locales(languages):
    """The home's languages that Unicode CLDR knows."""
    for code in languages:
        with suppress(UnknownLocaleError, ValueError):
            yield Locale.parse(code, sep="-")


def home_languages(languages) -> dict[str, str | None]:
    """The home's languages: the code of each in ElevenLabs' labels, and its name for the agent."""
    return {locale.language: locale.get_language_name("en") for locale in known_locales(languages)}


def eleven_context(languages) -> str:
    """Text to precede the audio: the home's languages by their own names (Unicode CLDR).

    ElevenLabs favors the languages this text is written in when the audio is unclear. One left
    out would be heard worse than with no text, so there is none unless all of them fit. Nor is
    there for a single language, which has not been measured."""
    names = []
    for locale in known_locales(languages):
        name = locale.language_name
        if name and name not in names:
            names.append(name)
    text = ", ".join(names)
    return text if len(names) > 1 and len(text) <= ELEVEN_CONTEXT else ""


def can_fallback(error):
    return not isinstance(error, AppError) or error.code != "spending_cap"


def tariff_snapshot(store, provider, component, model, tariff, snapshot):
    if snapshot is not None:
        return snapshot
    if tariff is None:
        return store.speech_tariff(provider, component, model)
    # Explicit tariffs are supported for legacy callers and transport fixtures.
    [kind] = EXTERNAL[provider, component]["meters"]
    return price_row(provider, component, model, kind, "legacy_configured",
                     tariff / METERS[kind][0], datetime.now(UTC).isoformat(timespec="seconds"))


def priced(snapshot, quantity):
    return ceil(quantity * snapshot["micro_usd"]) if snapshot is not None else None


def provider_message(value) -> str:
    """A provider's error text for Settings, on one line. Logs keep to codes."""
    return " ".join(value.split())[:300] if isinstance(value, str) else ""


def refusal_reason(body) -> str:
    """What a provider's HTTP refusal says in words, such as which spending limit is reached and
    when it resets."""
    try:
        told = json.loads(body or b"{}")
        return provider_message(told.get("message") or told.get("detail"))
    except (ValueError, AttributeError):
        return ""


def eleven_url(model, languages) -> str:
    """A transcription stream. For a home that set its languages, each transcript comes again
    with the language it was heard in."""
    query = {"model_id": model, "audio_format": "pcm_16000", "commit_strategy": "manual"}
    if model.startswith("scribe_v3"):
        query["multilang_mode"] = "true"
    if languages:
        query |= {"include_timestamps": "true", "include_language_detection": "true"}
    return ELEVEN_SOCKET + "?" + urlencode(query)


def eleven_request_timeout(backlog_seconds, *, connecting=False):
    """The longest an ElevenLabs request may take: connecting, then a commit after a backlog."""
    return (ELEVEN_CONNECT_TIMEOUT * connecting + ELEVEN_COMMIT_TIMEOUT
            + ELEVEN_BACKLOG_TIMEOUT * backlog_seconds)


class ProviderHealth:
    """Account and configuration errors (a refused key, no quota, an unknown model or voice, no
    tariff) recur on every request. After one, calls skip the provider for BLOCK_SECONDS, or until
    its settings change, and use its fallback. Settings shows the error."""

    def __init__(self):
        self.errors: dict[str, dict] = {}

    def block(self, provider, code, message):
        now = time.time()
        self.errors[provider] = {"code": code, "message": provider_message(message),
                                 "at": now, "until": now + BLOCK_SECONDS}
        log_provider("paused", provider, code=code, seconds=BLOCK_SECONDS)

    def blocked(self, provider) -> dict | None:
        entry = self.errors.get(provider)
        if entry is not None and entry["until"] <= time.time():
            del self.errors[provider]
            return None
        return entry

    def clear(self, provider):
        if self.errors.pop(provider, None) is not None:
            log_provider("resumed", provider, level=logging.INFO)

    def view(self) -> dict:
        return {provider: entry for provider in list(self.errors)
                if (entry := self.blocked(provider)) is not None}


class ElevenTranscriber:
    """One manual-commit STT connection per call; never commit an abandoned buffer twice."""

    def __init__(self, store, key, mark, *, model, tariff=None, snapshot=None,
                 health=None, context="", languages=None):
        self.store, self.key, self.mark, self.health = store, key, mark, health
        self.context = context  # Goes with the stream's first audio; ElevenLabs takes it once.
        self.languages = languages or {}  # The only ones a transcript names (home_languages).
        self.label = None  # The code of the latest transcript's language, once it comes.
        self.model = model
        self.snapshot = tariff_snapshot(store, "elevenlabs", "stt", model, tariff, snapshot)
        self.tariff = self.snapshot["micro_usd"] * 3600 if self.snapshot else None
        self.socket = self.reader = self.failure = self.receipt = self.pending = None
        self.buffer = bytearray()
        self.streamed_bytes = 0
        self.backlog = 0  # Bytes of this request sent faster than real time.
        self.dirty = False
        self.requests = 0  # Requests begun on this stream.
        self.first_partial = False
        self.started = self.commit_at = None
        self.connect_failure = None  # Where opening the stream failed, for the turn's trace.

    @property
    def available(self):
        return self.socket is not None and self.reader is not None and self.failure is None

    def log(self, event, **fields):
        self.mark(event, provider="elevenlabs", model=self.model, **fields)

    def fail(self, reason, cause=None):
        """The stream is of no more use. `cause` is ElevenLabs' part in it, if it had one."""
        if self.failure is None:
            self.failure = reason
            self.log("stt_unavailable", reason=reason, **connection_stats(self.socket))
            provider_failed("elevenlabs", "stt", self.model, cause)
        if self.pending is not None and not self.pending.done():
            self.pending.set_exception(AppError("ElevenLabs transcription is unavailable.", 502))
            self.pending.exception()

    def refuse(self, code, message, status=400, cause=None):
        """A key, account or settings error: calls skip ElevenLabs for a while."""
        if self.health is not None:
            self.health.block("elevenlabs", code, message)
        raise AppError(message, status) from cause

    async def open(self):
        stages = ConnectStages(self.log, "stt")
        self.log("stt_connect_start", timeout_ms=round(ELEVEN_CONNECT_TIMEOUT * 1000))
        try:
            if self.snapshot is None and not self.store.awaits_price("elevenlabs"):
                self.refuse("no_tariff", f"Set a price for {self.model} in Settings → Models.")
            if not self.key:
                self.refuse("no_key", "Add an ElevenLabs API key in Settings.")
            url = eleven_url(self.model, self.languages)
            async with asyncio.timeout(ELEVEN_CONNECT_TIMEOUT):
                await stages.dial(url)
                try:
                    self.socket = await connect(
                        url, additional_headers={"xi-api-key": self.key}, proxy=None,
                        open_timeout=ELEVEN_CONNECT_TIMEOUT, close_timeout=0.2,
                        max_size=1024 * 1024, **stages.options(),
                    )
                except InvalidStatus as error:
                    status = error.response.status_code
                    if status in REFUSALS:
                        self.refuse(f"http_{status}", f"ElevenLabs refused the connection "
                                    f"(HTTP {status}). {REFUSALS[status]}".rstrip(), 502, error)
                    raise
                event = json.loads(await self.socket.recv())
                kind = diagnostic_token(event.get("message_type"))
                if kind != "session_started":
                    self.log("stt_provider_error", code=kind)
                    refused = "ElevenLabs refused the transcription session."
                    if kind in ELEVEN_ACCOUNT_ERRORS or kind == "invalid_request":
                        self.refuse(kind, provider_message(event.get("error")) or refused, 502,
                                    Answered(None, event))
                    raise AppError(refused, 502) from Answered(None, event)
            if self.health is not None:
                self.health.clear("elevenlabs")
            self.reader = asyncio.create_task(self.read())
            self.log("stt_opened", connect_ms=stages.ms(), context_chars=len(self.context),
                     session_id=diagnostic_token(event.get("session_id")))
        except SPEECH_ERRORS as error:
            failed = stages.failed()
            self.connect_failure = {"error": type(error).__name__, "stage": failed["stage"],
                                    "ms": stages.ms()}
            self.log("stt_connect_failed", connect_ms=stages.ms(), **failed, **error_fields(error))
            self.fail(f"connect:{type(error).__name__}", error)

    async def read(self):
        latest = monotonic()
        try:
            async for raw in self.socket:
                latest = monotonic()
                event = json.loads(raw)
                kind = diagnostic_token(event.get("message_type")) or ""
                if kind == "partial_transcript":
                    if event.get("text") and not self.first_partial and self.started is not None:
                        self.first_partial = True
                        self.log("stt_first_partial", ms=ms(self.started))
                elif kind == "committed_transcript":
                    transcript = event.get("text")
                    if not isinstance(transcript, str) or len(transcript) > 6000:
                        self.fail("invalid_transcript", ValueError())
                        return
                    commit_ms = ms(self.commit_at) if self.commit_at is not None else None
                    if self.failure in ("commit_timeout", "commit_cancelled"):
                        # The request was given up before its transcript came: it is unused.
                        self.log("stt_late_result", mode="live", chars=len(transcript.strip()),
                                 commit_ms=commit_ms, used=False, given_up=self.failure)
                        return
                    self.log("stt_live_result", chars=len(transcript.strip()), commit_ms=commit_ms)
                    if self.pending is None or self.pending.done():
                        self.fail("unexpected_commit")
                        return
                    self.dirty = False
                    self.label = asyncio.get_running_loop().create_future()
                    self.pending.set_result(transcript.strip())
                elif kind == "committed_transcript_with_timestamps":
                    if self.label is not None and not self.label.done():
                        self.label.set_result(diagnostic_token(event.get("language_code")))
                elif (kind == "error" or kind.endswith("_error") or event.get("error")
                      or kind in {"quota_exceeded", "rate_limited", "throttled",
                                  "resource_exhausted", "unaccepted_terms",
                                  "session_time_limit_exceeded", "queue_overflow"}):
                    self.log("stt_provider_error", code=diagnostic_token(kind))
                    if kind in ELEVEN_ACCOUNT_ERRORS and self.health is not None:
                        self.health.block("elevenlabs", kind, event.get("error"))
                    self.fail(diagnostic_token(kind) or "provider_error", Answered(None, event))
                    return
            if monotonic() - latest > ELEVEN_IDLE:
                self.fail("idle")
            else:
                self.fail("closed", ConnectionResetError())
        except (OSError, ValueError, WebSocketException) as error:
            self.fail(f"read:{type(error).__name__}", error)

    async def begin(self):
        self.settle()
        if self.dirty:
            # ElevenLabs has no clear-buffer event. Never let an abandoned request
            # contaminate the next user turn.
            self.fail("uncommitted_audio")
            return
        self.requests += 1
        self.buffer.clear()
        self.streamed_bytes = self.backlog = 0
        self.first_partial = False
        self.started, self.commit_at = monotonic(), None
        # Hold enough for the bounded utterance (25s plus lead-in and tentative pause).
        self.receipt = self.store.reserve(
            max(CALL_HOLD, priced(self.snapshot, 42) or 0), billing="transcription-reserved",
            provider="elevenlabs", model=self.model)

    async def send(self, pcm, *, commit=False):
        event = {"message_type": "input_audio_chunk",
                 "audio_base_64": base64.b64encode(pcm).decode("ascii"),
                 "sample_rate": ELEVEN_RATE, "commit": commit}
        if self.context:
            event["previous_text"], self.context = self.context, ""
        try:
            await self.socket.send(json.dumps(event))
            self.streamed_bytes += len(pcm)
            if pcm:
                self.dirty = True
        except (OSError, WebSocketException) as error:
            self.fail(f"send:{type(error).__name__}", error)

    async def append(self, pcm):
        if not self.available or not pcm:
            return
        self.buffer.extend(pcm)
        while len(self.buffer) >= ELEVEN_CHUNK and self.available:
            size = min(len(self.buffer) - len(self.buffer) % ELEVEN_CHUNK, ELEVEN_BURST)
            chunk = bytes(self.buffer[:size])
            del self.buffer[:size]
            if size > ELEVEN_CHUNK:
                self.backlog += size
            await self.send(chunk)

    def commit_timeout(self):
        return eleven_request_timeout(self.backlog / (ELEVEN_RATE * 2))

    async def commit(self, *, bounded=True):
        """The request's transcript. Unbounded, it waits until the caller gives it up: an OpenAI
        upload beside a slow request makes its own timeout pointless."""
        if not self.available:
            raise AppError("ElevenLabs transcription is unavailable.", 502)
        self.pending = asyncio.get_running_loop().create_future()
        self.commit_at = monotonic()
        try:
            # Flush the remaining <100ms together with the manual commit.
            pcm = bytes(self.buffer)
            self.buffer.clear()
            await self.send(pcm, commit=True)
            async with asyncio.timeout(self.commit_timeout() if bounded else None):
                text = await self.pending
        except TimeoutError as error:
            self.fail("commit_timeout", error)
            raise AppError("ElevenLabs transcription timed out.", 504) from error
        except asyncio.CancelledError:
            self.fail("commit_cancelled")
            raise
        finally:
            self.pending = None
        return Transcript(text, language=await self.heard_language() if text else None)

    async def heard_language(self) -> str | None:
        """The latest transcript's language, if it is one of the home's. A late label is not
        waited for."""
        if not self.languages:
            return None
        started, code = monotonic(), None
        with suppress(TimeoutError):
            async with asyncio.timeout(ELEVEN_LABEL_TIMEOUT):
                code = await self.label
        self.log("stt_language", code=code, ms=ms(started))
        return self.languages.get(code)

    def settle(self):
        if self.receipt is not None:
            seconds = self.streamed_bytes / (ELEVEN_RATE * 2)
            cost = priced(self.snapshot, seconds)
            self.store.settle_external(
                self.receipt, "elevenlabs", self.model,
                {"seconds": seconds}, cost, billing="transcription-estimate",
                snapshot=self.snapshot)
            self.log("stt_usage", audio_ms=round(seconds * 1000), micro_usd=cost,
                     usd_per_hour=self.tariff / 1e6 if self.tariff is not None else None,
                     estimated=True)
            self.receipt = None

    async def close(self):
        self.settle()
        stats = connection_stats(self.socket)  # The healthy line to compare a failure with.
        if self.reader:
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
            self.reader = None
        if self.socket is not None:
            try:
                await self.socket.close()
            except (OSError, WebSocketException):
                pass
            self.socket = None
            self.log("stt_closed", **stats)


async def eleven_replay(store, key, audio, mark, *, model, tariff=None, snapshot=None,
                        health=None, bounded=True, context="", languages=None):
    """A whole buffered request after speech resumes or a live connection fails."""
    stt = ElevenTranscriber(store, key, mark, model=model, tariff=tariff, snapshot=snapshot,
                            health=health, context=context, languages=languages)
    try:
        await stt.open()
        if not stt.available:
            raise AppError("ElevenLabs transcription is unavailable.", 502)
        await stt.begin()
        await stt.append(audio)
        return await stt.commit(bounded=bounded)
    finally:
        await stt.close()


async def check_eleven(key, model, languages) -> str | None:
    """ElevenLabs' reason it refuses a session with this model or key, or None when it starts
    one. No audio is sent, so it costs nothing."""
    try:
        async with asyncio.timeout(10), connect(
            eleven_url(model, languages), additional_headers={"xi-api-key": key},
            proxy=None, open_timeout=5, close_timeout=0.2,
        ) as socket:
            event = json.loads(await socket.recv())
    except InvalidStatus as error:
        return f"HTTP {error.response.status_code}"
    except (OSError, TimeoutError, ValueError, WebSocketException) as error:
        raise AppError("ElevenLabs could not be reached to check the model.", 502) from error
    if event.get("message_type") == "session_started":
        return None
    return (provider_message(event.get("error")) or diagnostic_token(event.get("message_type"))
            or "ElevenLabs refused the session.")


async def check_inworld(key, model, voice) -> str | None:
    """Inworld's reason it cannot speak with this model, voice or key, or None when it creates a
    speech context with them. No text is sent, so it costs nothing."""
    try:
        async with asyncio.timeout(10), connect(
            INWORLD_SOCKET, additional_headers={"Authorization": "Basic " + key},
            proxy=None, open_timeout=5, close_timeout=0.2,
        ) as socket:
            try:
                await socket.send(json.dumps({"contextId": "check", "create": {
                    "voiceId": voice, "modelId": model,
                    "audioConfig": {"audioEncoding": "PCM", "sampleRateHertz": SPEECH_RATE},
                }}))
                event = json.loads(await socket.recv())
            except ConnectionClosedOK as error:
                if refused_key(error):
                    return "Inworld closed the connection. Check the API key."
                raise
            result = event.get("result") or {}
            if "contextCreated" in result:
                await socket.send(json.dumps({"contextId": "check", "closeContext": {}}))
                return None
    except InvalidStatus as error:
        return f"HTTP {error.response.status_code}"
    except (OSError, TimeoutError, ValueError, WebSocketException) as error:
        raise AppError("Inworld could not be reached to check the voice.", 502) from error
    status = result.get("status") or {}
    return provider_message(status.get("message")) or f"Inworld status {status.get('code')}."


def refused_key(error: ConnectionClosedOK) -> bool:
    """Inworld accepts the connection of an invalid key, then closes it normally (Dec 22)."""
    return error.rcvd is not None and error.rcvd.code == 1000


def inworld_voices(key) -> list[dict]:
    """The voices this Inworld key may use, for the voice field."""
    try:
        response = requests.get(INWORLD_VOICES, headers={"Authorization": "Basic " + key},
                                timeout=(4, 8))
        response.raise_for_status()
        voices = response.json().get("voices")
    except (requests.RequestException, ValueError, AttributeError) as error:
        raise AppError("Inworld's voices could not be loaded.", 502) from error
    return [{"id": voice["voiceId"], "name": str(voice.get("displayName") or voice["voiceId"]),
             "languages": [code for code in voice.get("languages") or [] if isinstance(code, str)]}
            for voice in voices or [] if isinstance(voice, dict)
            and isinstance(voice.get("voiceId"), str)]


class InworldSpeech:
    """Bidirectional TTS using one context per reply and flushes at sentence boundaries."""

    provider, strategy_name = "inworld", "manual"
    refusals = REFUSALS

    def __init__(self, store, key, mark=None, *, model, voice, max_seconds,
                 tariff=None, snapshot=None, health=None, connect_timeout=INWORLD_CONNECT_TIMEOUT):
        self.store, self.key, self.model, self.voice = store, key, model, voice
        self.health = health
        self.connect_timeout = connect_timeout
        self.label = PROVIDERS[self.provider]["label"]
        self.snapshot = tariff_snapshot(store, self.provider, "tts", model, tariff, snapshot)
        self.tariff = self.snapshot["micro_usd"] * 1e6 if self.snapshot else None
        self.mark = mark or self.log
        self.id = uuid4().hex[:16]
        self.socket = None
        self.segments = self.total = 0
        self.max_bytes = SPEECH_RATE * 2 * max_seconds
        self.finished = self.created = False
        self.unspoken = False  # Text without a letter or digit was skipped.

    def log(self, event, **fields):
        LOGGER.info("speech id=%s event=%s%s", self.id, event,
                    "".join(f" {key}={value}" for key, value in fields.items()))

    def note(self, event, **fields):
        self.mark(event, provider=self.provider, model=self.model, **fields)

    def refuse(self, code, message, status=400, cause=None):
        """A key, account or settings error: calls skip the provider for a while."""
        if self.health is not None:
            self.health.block(self.provider, code, message)
        raise AppError(message, status) from cause

    async def send(self, event):
        await self.socket.send(json.dumps({"contextId": self.id, **event}))

    def strategy(self):
        return {"autoMode": False}

    def address(self) -> tuple[str, str]:
        """The URL to connect to, and what authorizes it."""
        return INWORLD_SOCKET, "Basic " + self.key

    async def create(self, stages):
        """The reply's context, on the open connection."""
        try:
            await self.send({"create": {
                "voiceId": self.voice, "modelId": self.model, **self.strategy(),
                "audioConfig": {"audioEncoding": "PCM", "sampleRateHertz": SPEECH_RATE},
            }})
            self.note("tts_opened", connect_ms=stages.ms(), context_id=self.id)
            created = await self.result()
        except ConnectionClosedOK as error:
            if refused_key(error):
                self.refuse("closed", "Inworld closed the connection without creating "
                            "the speech context. Check the API key.", 502, error)
            raise
        if "contextCreated" not in created:
            raise AppError("Inworld did not create the speech context.", 502)

    async def open(self):
        """Connect and create the reply's context, before its text exists. A refused key, voice
        or model fails here, while the fallback can still say the whole reply."""
        stages = ConnectStages(self.note, "tts")
        self.note("tts_connect_start", timeout_ms=round(self.connect_timeout * 1000))
        try:
            if self.snapshot is None and not self.store.awaits_price(self.provider):
                self.refuse("no_tariff", f"Set a price for {self.model} in Settings → Models.")
            if not self.key:
                self.refuse("no_key", f"Add {PROVIDERS[self.provider]['key']} in Settings.")
            url, authorization = self.address()
            async with asyncio.timeout(self.connect_timeout):
                await stages.dial(url)
                try:
                    self.socket = await connect(
                        url, additional_headers={"Authorization": authorization},
                        proxy=None, open_timeout=self.connect_timeout, close_timeout=0.15,
                        max_size=1024 * 1024, **stages.options(),
                    )
                except InvalidStatus as error:
                    status = error.response.status_code
                    if status in self.refusals:
                        advice = refusal_reason(error.response.body) or self.refusals[status]
                        self.refuse(f"http_{status}", f"{self.label} refused the connection "
                                    f"(HTTP {status}). {advice}".rstrip(), 502, error)
                    raise
                await self.create(stages)
            self.note("tts_context_created", context_id=self.id, strategy=self.strategy_name,
                      connect_ms=stages.ms())
        except (Exception, asyncio.CancelledError) as error:
            self.note("tts_connect_cancelled" if isinstance(error, asyncio.CancelledError)
                      else "tts_connect_failed", connect_ms=stages.ms(), **stages.failed(),
                      **error_fields(error))
            provider_failed(self.provider, "tts", self.model, error)
            raise

    async def result(self):
        event = json.loads(await self.socket.recv())
        result = event.get("result") or {}
        status = result.get("status") or {}
        if "error" in event or status.get("code", 0):
            code = status.get("code") or "provider_error"
            self.note("tts_provider_error", code=code)
            told = Answered(None, event.get("error") or status)
            if not self.created and code in INWORLD_REFUSALS:
                self.refuse(INWORLD_REFUSALS[code], provider_message(status.get("message"))
                            or "Inworld refused the speech context.", 502, told)
            raise AppError("Inworld rejected the speech request.", 502) from told
        if result.get("contextId") not in (None, self.id):
            raise AppError("Inworld sent an unexpected context.", 502)
        if "contextCreated" in result:
            self.created = True
            if self.health is not None:
                self.health.clear("inworld")
        return result

    async def speak(self, script, emit):
        if not SPOKEN.search(script):
            # Inworld says nothing for it: without audio, a reply's first part would fail.
            self.unspoken = True
            self.note("tts_segment_skipped", chars=len(script))
            return 0
        self.segments += 1
        number = self.segments
        # Space keeps words separate across flushes in one context.
        text = str(script).translate(STEERING_BRACKETS) + " "
        submitted_chars = len(text.encode("utf-16-le")) // 2
        receipt = self.store.reserve(
            max(CALL_HOLD, priced(self.snapshot, submitted_chars) or 0), billing="speech-reserved",
            provider="inworld", model=self.model)
        started = monotonic()
        pcm = used = 0
        first_ms = None
        requested = reported = complete = False
        self.note("tts_segment_start", segment=number, chars=len(text))
        try:
            await self.send({"sendText": {"text": text}})
            requested = True
            await self.send({"flushContext": {}})
            async with asyncio.timeout(SILENCE_LIMIT) as silence:
                while True:
                    result = await self.result()
                    chunk = result.get("audioChunk") or {}
                    usage = chunk.get("usage") or {}
                    count = usage.get("processedCharactersCount")
                    if type(count) is int and count >= 0:
                        used += count
                        reported = True
                    if encoded := chunk.get("audioContent"):
                        audio = base64.b64decode(encoded, validate=True)
                        if not audio or len(audio) % 2 or self.total + len(audio) > self.max_bytes:
                            raise AppError("Inworld sent invalid or excessive audio.", 502)
                        if not pcm:
                            first_ms = ms(started)
                            if number == 1:
                                self.note("tts_first_audio", ms=first_ms)
                        pcm += len(audio)
                        self.total += len(audio)
                        await emit(audio)
                        silence.reschedule(asyncio.get_running_loop().time() + SILENCE_LIMIT)
                    if "flushCompleted" in result:
                        if not pcm:
                            raise AppError("Inworld returned no audio.", 502)
                        complete = True
                        break
        except (Exception, asyncio.CancelledError) as error:
            self.note("tts_segment_cancelled" if isinstance(error, asyncio.CancelledError)
                      else "tts_segment_failed", segment=number, ms=ms(started),
                      audio_ms=pcm * 500 // SPEECH_RATE, **error_fields(error),
                      **connection_stats(self.socket))
            raise
        finally:
            # Positive usage is incremental, not cumulative. For an interrupted flush,
            # estimate the submitted characters if there is no complete usage report.
            estimated = not (complete and reported and used > 0)
            chars = max(used, submitted_chars if requested else 0) if estimated else used
            cost = priced(self.snapshot, chars)
            self.store.settle_external(
                receipt, "inworld", self.model,
                {"characters": chars}, cost, billing="speech-estimate" if estimated else "speech",
                snapshot=self.snapshot)
            self.note("tts_usage", segment=number, characters=chars, micro_usd=cost,
                      usd_per_million=self.tariff / 1e6 if self.tariff is not None else None,
                      estimated=estimated)
        self.note("tts_segment_finished", segment=number, chars=len(text), first_audio_ms=first_ms,
                  audio_ms=pcm * 500 // SPEECH_RATE, ms=ms(started))
        return pcm

    def check_spoken(self):
        if self.unspoken and not self.segments:
            # The fallback may still say something for it; Inworld would return no audio.
            raise AppError("The reply has nothing Inworld can say.", 502, code="unspeakable")

    async def finish(self):
        if self.socket is None or self.finished:
            return
        self.check_spoken()
        started = monotonic()
        # Audio was fully delivered by the flush. Do not extend playback latency waiting
        # indefinitely for a bookkeeping acknowledgement.
        try:
            async with asyncio.timeout(0.5):
                await self.send({"closeContext": {}})
                while "contextClosed" not in await self.result():
                    pass
        except SPEECH_ERRORS as error:
            self.note("tts_context_close_unconfirmed", **error_fields(error))
        self.finished = True
        self.note("tts_context_finished", ms=ms(started))

    async def close(self):
        if self.socket is None:
            return
        started = monotonic()
        stats = connection_stats(self.socket)  # The healthy line to compare a failure with.
        try:
            # Closing the transport aborts any outstanding synthesis without requesting more.
            await self.socket.close()
        except (OSError, WebSocketException) as error:
            self.note("tts_close_failed", **error_fields(error))
        self.socket = None  # Only now: a cancelled close is done again.
        self.note("tts_closed", ms=ms(started), complete=self.finished, **stats)


class InworldNativeSpeech(InworldSpeech):
    """One duplex context per reply: send text as it arrives and read PCM independently.

    There is no one-to-one relationship between text fragments and synthesis batches.
    The server flushes complete sentences, and closeContext flushes the unfinished tail.
    Cancel never flushes pending text. One reservation covers all dispatched characters.
    """

    strategy_name = "sentence_boundary"
    patience = None  # The seconds without more text after which to call nudge(), if any.

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reader = None
        self.receipt = None
        self.hold = self.submitted = self.used = 0
        self.reported = self.closing = self.cancelled = self.context_closed = False
        self.started = self.heard_at = None
        self.held = ""  # The reply's start while it has no letter or digit.
        self.close_lock = asyncio.Lock()

    def strategy(self):
        return {"autoMode": True, "autoModeStrategy": "SENTENCE_BOUNDARY"}

    def reserve_text(self, chars):
        total = self.submitted + chars
        amount = max(CALL_HOLD, priced(self.snapshot, total) or 0)
        if self.receipt is None:
            self.receipt = self.store.reserve(amount, billing="speech-reserved",
                                              provider=self.provider, model=self.model)
        elif amount > self.hold:
            self.store.grow_reservation(self.receipt, amount)
        self.hold = amount
        # Count an uncertain send conservatively: it could have reached the provider.
        self.submitted = total

    def check_open(self):
        """Raise what ended the context, if it has ended."""
        if self.reader is not None and self.reader.done():
            self.reader.result()
            raise AppError(f"{self.label} speech context closed early.", 502)

    def begins(self) -> bool:
        """Whether the next text is the first that the provider gets."""
        return self.reader is None

    async def write(self, text):
        await self.send({"sendText": {"text": text}})

    async def nudge(self):
        """The writer has paused: have the provider say what it could."""

    async def cancel(self):
        """Give up what is not said yet, and collect its usage."""
        await self.send({"cancelContext": {}})
        if not self.reader.done():
            await asyncio.shield(self.reader)

    async def speak(self, script, emit):
        """Enqueue the exact filtered fragment; no inserted spaces or per-fragment flushes."""
        if not script:
            return 0
        self.check_open()
        text = str(script).translate(STEERING_BRACKETS)
        if self.begins():
            # Inworld says nothing for text without a letter or digit, so a reply's start waits
            # for its first word: a reply with none goes to the fallback instead.
            text = self.held + text
            if not SPOKEN.search(text):
                self.held = text
                return 0
            self.held = ""
        chars = len(text.encode("utf-16-le")) // 2
        self.reserve_text(chars)
        if self.reader is None:
            self.started = monotonic()
            self.reader = asyncio.create_task(self.receive(emit))
            self.note("tts_native_started", strategy=self.strategy_name)
        await self.write(text)
        return 0

    async def next_segment(self, queue):
        """Wake up on an asynchronous synthesis failure even if the agent has stalled.

        If both tasks are ready, return the queued fragment first. The next send/finish
        surfaces the reader's error; the caller retains that fragment for fallback.
        """
        if self.reader is None:
            return await queue.get()
        pending = asyncio.create_task(queue.get())
        try:
            done, _ = await asyncio.wait((pending, self.reader), timeout=self.patience,
                                         return_when=asyncio.FIRST_COMPLETED)
            if not done:
                await self.nudge()
                await asyncio.wait((pending, self.reader), return_when=asyncio.FIRST_COMPLETED)
            if not pending.done():
                self.check_open()
            return await pending
        finally:
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)

    async def receive(self, emit):
        while True:
            result = await self.result()
            chunk = result.get("audioChunk") or {}
            count = (chunk.get("usage") or {}).get("processedCharactersCount")
            if type(count) is int and count >= 0:
                self.used += count
                self.reported = True
            if encoded := chunk.get("audioContent"):
                audio = base64.b64decode(encoded, validate=True)
                if not audio or len(audio) % 2 or self.total + len(audio) > self.max_bytes:
                    raise AppError("Inworld sent invalid or excessive audio.", 502)
                if not self.cancelled:
                    if not self.total:
                        self.note("tts_first_audio", ms=ms(self.started))
                    self.total += len(audio)
                    self.heard_at = monotonic()
                    await emit(audio)
            if "flushCompleted" in result:
                self.segments += 1
                self.note("tts_native_batch", batch=self.segments, characters=self.used)
            if "contextClosed" in result:
                self.context_closed = True
                if not (self.closing or self.cancelled):
                    raise AppError("Inworld speech context closed early.", 502)
                return

    def check_spoken(self):
        if self.held:
            raise AppError(f"The reply has nothing {self.label} can say.", 502, code="unspeakable")

    async def hear_out(self):
        """Wait for the audio still to come, for as long as some does. An interruption leaves the
        reader to close(), which collects the usage."""
        self.heard_at = monotonic()
        while not self.reader.done():
            left = self.heard_at + SILENCE_LIMIT - monotonic()
            if left <= 0:
                raise TimeoutError(f"{self.label} gave no sound for {SILENCE_LIMIT} s.")
            await asyncio.wait({self.reader}, timeout=left)
        self.reader.result()

    async def finish(self):
        if self.socket is None or self.finished:
            return
        if self.reader is None:
            # No spoken fragments (e.g. a stop command or empty response).
            await super().finish()
            return
        self.check_open()
        self.closing = True
        await self.send({"closeContext": {}})
        await self.hear_out()
        if not self.context_closed or not self.total:
            raise AppError("Inworld returned no audio or incomplete speech.", 502)
        self.finished = True
        self.note("tts_context_finished", ms=ms(self.started), strategy=self.strategy_name)

    def settle(self):
        if self.receipt is None:
            return
        estimated = not (self.finished and self.reported and self.used > 0)
        chars = max(self.used, self.submitted) if estimated else self.used
        cost = priced(self.snapshot, chars)
        self.store.settle_external(
            self.receipt, self.provider, self.model, {"characters": chars}, cost,
            billing="speech-estimate" if estimated else "speech", snapshot=self.snapshot)
        self.receipt = None
        self.note("tts_usage", characters=chars, reported_characters=self.used,
                  submitted_characters=self.submitted, micro_usd=cost,
                  usd_per_million=self.tariff / 1e6 if self.tariff is not None else None,
                  estimated=estimated, strategy=self.strategy_name)

    async def close(self):
        async with self.close_lock:
            try:
                if self.socket is not None and self.reader is not None and not self.context_closed:
                    self.cancelled = True  # Discard late PCM; still collect usage.
                    with suppress(*SPEECH_ERRORS):
                        # Bounded wait: a resumed user utterance must not wait for synthesis.
                        async with asyncio.timeout(0.25):
                            await self.cancel()
                    self.note("tts_native_cancelled", acknowledged=self.context_closed)
            finally:
                if self.reader is not None:
                    self.reader.cancel()
                    await asyncio.gather(self.reader, return_exceptions=True)
                self.settle()
                await super().close()


class MistralSpeech(InworldNativeSpeech):
    """One session per reply, its text sent as the agent writes it, as to Inworld's native
    streaming. Mistral decides by itself when it has enough text to begin, and is told when a
    generation is complete: at the reply's end, and after a sentence at which the writer pauses.
    Closing the connection gives up what is not said yet."""

    provider, strategy_name, patience = "mistral", "responsive", MISTRAL_PATIENCE
    refusals = {**REFUSALS, 401: "Check the API key.",
                403: "Check the model ID and what the key may use."}

    def __init__(self, *args, host, expressiveness, language, **kwargs):
        super().__init__(*args, **kwargs)
        self.host, self.expressiveness, self.language = host, expressiveness, language
        self.ahead = None  # The task that opens it before its reply comes, if one does.
        self.text = ""  # Of the generation that is being written.
        self.worded, self.numbers = False, ""  # The reply's start waits here for a word.
        self.due = 0  # Generations whose audio has not ended.
        self.header, self.rest = True, b""  # Each is a WAV; the bytes kept for the next event.

    def address(self):
        return (f"wss://{self.host}/v1/audio/speech/realtime?"
                + urlencode({"model": self.model})), "Bearer " + self.key

    def prepare(self):
        """Open it now, for a reply that comes later."""
        self.ahead = asyncio.create_task(super().open())

    async def open(self):
        ahead, self.ahead = self.ahead, None
        if ahead is not None:
            started, waited = monotonic(), not ahead.done()
            with suppress(*SPEECH_ERRORS):
                await ahead
                async with asyncio.timeout(MISTRAL_PONG_TIMEOUT):
                    await (await self.socket.ping())  # It may have died without a word.
                if not waited:  # Its own lines went to the call's log, not to this reply's.
                    self.note("tts_context_created", context_id=self.id, ahead=True,
                              strategy=self.strategy_name, connect_ms=ms(started))
                return
            await super().close()
        await super().open()

    async def close(self):
        if self.ahead is not None:
            self.ahead.cancel()
            await asyncio.gather(self.ahead, return_exceptions=True)
        await super().close()

    async def send(self, event):
        await self.socket.send(json.dumps(event))

    async def result(self):
        event = json.loads(await self.socket.recv())
        if event.get("type") == "error":
            error = event.get("error") or {}
            self.note("tts_provider_error", code=error.get("code"))
            raise AppError(provider_message(error.get("message"))
                           or "Mistral rejected the speech request.", 502) from Answered(
                               None, error)
        return event

    async def configure(self, **options):
        # Its "pcm" has 32-bit samples; a WAV has the 16-bit ones that the speakers play.
        await self.send({"type": "session.update", "session": {
            "voice": self.voice, "expressiveness": self.expressiveness,
            "response_format": "wav", "streaming_mode": "responsive", **options}})

    async def create(self, stages):
        try:
            await self.configure()
            self.note("tts_opened", connect_ms=stages.ms(), context_id=self.id)
            while (await self.result()).get("type") != "session.updated":
                pass  # It greets with session.created.
        except ConnectionClosed as error:
            # It closes a session alike for an unknown voice, which every reply would get, and for
            # a passing "Internal server error" (1 of 295 openings on Dec 29).
            reason = provider_message(error.rcvd and error.rcvd.reason)
            if "not found" in reason:
                self.refuse("session", reason, 502, error)
            raise
        if self.health is not None:
            self.health.clear(self.provider)

    def begins(self):
        """Each generation waits for its first word: of a lone "…" or line break Mistral makes
        nothing, or many seconds of babble."""
        return not self.text

    async def write(self, text):
        def ending(emoji):
            """An emoji after a word stands for the end of its sentence."""
            before = (self.text + text[:emoji.start()]).rstrip()
            return "." if before[-1:].isalnum() else ""

        if not self.text:
            self.due += 1
        text = EMOJI.sub(ending, text)
        self.text += text
        text = self.numbers + text
        self.worded = self.worded or WORD.search(text) is not None
        self.numbers = "" if self.worded else text
        if self.worded and text:
            await self.append(text)

    async def append(self, text):
        await self.send({"type": "input_text.append", "text": text})

    async def nudge(self):
        if self.worded and SENTENCE_ENDED.search(self.text):
            self.text = ""
            with suppress(OSError, WebSocketException):  # The reader tells of a lost connection.
                await self.send({"type": "input_text.flush"})

    async def cancel(self):
        """Closing the connection does it."""

    def samples(self, data) -> bytes:
        """The whole 16-bit samples in data, without the header of a new generation."""
        data = self.rest + data
        if self.header:
            start = data.find(b"data") + 8  # The samples follow this name and their size.
            if not 8 <= start <= len(data):
                self.rest = data
                return b""
            data, self.header = data[start:], False
        end = len(data) // 2 * 2
        self.rest = data[end:]
        return data[:end]

    async def receive(self, emit):
        while True:
            event = await self.result()
            if event.get("type") == "speech.audio.delta":
                audio = self.samples(base64.b64decode(event.get("audio_data") or "", validate=True))
                if self.total + len(audio) > self.max_bytes:
                    raise AppError("Mistral sent excessive audio.", 502)
                if audio and not self.cancelled:
                    if not self.total:
                        self.note("tts_first_audio", ms=ms(self.started))
                    self.total += len(audio)
                    self.heard_at = monotonic()
                    await emit(louder(audio))
            elif event.get("type") == "speech.audio.done":
                self.due -= 1
                self.segments += 1
                self.header, self.rest = True, b""
                self.note("tts_native_batch", batch=self.segments, characters=self.submitted)
                if self.closing and not self.due:
                    return

    async def finish(self):
        if self.socket is None or self.finished:
            return
        if self.reader is None:
            self.check_spoken()
        else:
            self.check_open()
            self.closing = True
            if self.due:
                if self.numbers:  # No word tells the language, so the home's own is told.
                    await self.configure(language=self.language)
                    await self.append(self.numbers)
                await self.send({"type": "input_text.end"})
                await self.hear_out()
            if not self.total:
                raise AppError("Mistral returned no audio.", 502)
            self.context_closed = True
            self.note("tts_context_finished", ms=ms(self.started), strategy=self.strategy_name)
        self.finished = True


def mistral_speech(store, key, settings, mark=None, *, host=MISTRAL_HOST,
                   **options) -> MistralSpeech:
    return MistralSpeech(
        store, key, mark, model=settings["mistral_tts_model"], voice=settings["mistral_voice"],
        host=host, expressiveness=settings["mistral_expressiveness"],
        language=next((code for code in home_languages(settings["languages"])
                       if code in MISTRAL_LANGUAGES), None),
        **{"connect_timeout": MISTRAL_CONNECT_TIMEOUT, **options})


def mistral_voices(key, host) -> list[dict]:
    """The voices this Mistral key may use, for the voice field, from the address that says the
    replies: another has the same slugs, but other ids (measured Dec 29)."""
    voices, page = [], {"page_size": 100}  # The most it takes.
    try:
        for _ in range(10):
            response = requests.get(f"https://{host}/v2/audio/voices", params=page,
                                    headers={"Authorization": "Bearer " + key}, timeout=(4, 8))
            response.raise_for_status()
            listed = response.json()
            voices += [{"id": voice.get("slug") or voice["id"], "name": voice["name"],
                        "languages": voice.get("languages") or []} for voice in listed["data"]]
            if not listed.get("next_page_token"):
                break
            page = {**page, "page_token": listed["next_page_token"]}
    except (requests.RequestException, ValueError, KeyError, TypeError) as error:
        raise AppError("Mistral's voices could not be loaded.", 502) from error
    return voices


class OpenAIRecognition:
    """OpenAI's live transcription, with its own timeouts. What it misses, and speech that goes on
    after its endpoint, is uploaded whole."""

    provider = "openai"
    external = False
    fallback = True

    def __init__(self, app, settings):
        self.store, self.model = app.store, settings["live_stt_model"]

    def blocked(self) -> None:
        return None

    def stream(self, mark):
        return LiveTranscriber(self.store, self.store.api_key(),
                               partial(mark, provider=self.provider, model=self.model),
                               model=self.model)


class CallProvider:
    """What a call tells the provider that says its replies. Most connect fast enough without.

    stream() is a reply's speech, opened long before the reply's first text, which starts the
    open_limit. The stream of a fallback that takes over gets a connect_timeout instead."""

    def prepare(self, mark):
        """The call has begun: a reply may follow. mark writes to the call's log."""

    async def close(self):
        """The call is over."""


class ExternalProvider(CallProvider):
    """A provider with a key and a tariff of its own, as one call uses it. With a fallback, that
    one stands behind it: beside it when it is slow, instead of it when it fails or while its key,
    account or settings are refused (ProviderHealth)."""

    provider: str
    external = True

    def __init__(self, app, settings, component):
        self.store, self.health = app.store, app.speech_health
        self.label = PROVIDERS[self.provider]["label"]
        self.model = settings[ROUTES[component]["adapters"][self.provider]["model"]]
        self.price = self.store.speech_tariff(self.provider, component, self.model)
        self.fallback = settings[ROUTES[component]["fallback"]["selector"]] != "none"
        self.key = self.read_key()

    def read_key(self) -> str:
        try:
            return self.store.speech_key(self.provider)
        except AppError:
            LOGGER.warning("speech provider=%s event=credential_unavailable", self.provider)
            return ""

    def blocked(self) -> dict | None:
        """The error that keeps calls on the fallback for now, if any."""
        return self.health.blocked(self.provider) if self.fallback else None


class ElevenRecognition(ExternalProvider):
    """Live transcription, and replay(): a whole buffered request, such as one that goes on after
    its endpoint, on a stream that has heard none of it. ElevenLabs cannot clear a stream."""

    provider = "elevenlabs"

    def __init__(self, app, settings):
        super().__init__(app, settings, "stt")
        self.context = eleven_context(settings["languages"])
        self.languages = home_languages(settings["languages"])

    def stream(self, mark):
        return ElevenTranscriber(self.store, self.key, mark, model=self.model,
                                 snapshot=self.price, health=self.health, context=self.context,
                                 languages=self.languages)

    def replay(self, audio, mark, *, bounded):
        return eleven_replay(self.store, self.key, audio, mark, model=self.model,
                             snapshot=self.price, health=self.health, bounded=bounded,
                             context=self.context, languages=self.languages)

    @staticmethod
    def timeout(backlog_seconds, *, connecting=False) -> float:
        return eleven_request_timeout(backlog_seconds, connecting=connecting)

    async def check(self) -> str | None:
        return await check_eleven(self.key, self.model, self.languages)


class OpenAIVoice(CallProvider):
    """OpenAI's Realtime speech: a sentence at a time. It can say the app's own notices in the
    listener's language."""

    provider, strategy = "openai", "openai"
    external = native = literal = False
    open_limit = CONNECT_TIMEOUT

    def __init__(self, app, settings):
        self.store, self.model = app.store, settings["tts_model"]
        self.voice, self.max_seconds = settings["reply_voice"], app.options.reply_speech_seconds

    def blocked(self) -> None:
        return None

    def stream(self, mark, *, connect_timeout=CONNECT_TIMEOUT):
        return SpeechStream(self.store, self.store.api_key(), mark, self.voice, model=self.model,
                            max_seconds=self.max_seconds, connect_timeout=connect_timeout)

    async def say(self, text, emit):
        """Finished text, such as a reminder."""
        await stream_reply(self.store, self.store.require_key(), text, emit, self.voice,
                           model=self.model, max_seconds=self.max_seconds)


class InworldVoice(ExternalProvider):
    """Inworld says exactly the text it gets, so it cannot put the app's notices into another
    language. Models that detect sentence boundaries can take the text as it is written."""

    provider = "inworld"
    literal = True

    def __init__(self, app, settings):
        super().__init__(app, settings, "tts")
        self.voice, self.max_seconds = settings["inworld_voice"], app.options.reply_speech_seconds
        # An opt-in capability of the selected model, not a global speech mode.
        self.native = (settings["inworld_native_streaming"]
                       and self.model in INWORLD_SENTENCE_MODELS)
        self.strategy = "sentence_boundary" if self.native else "manual"

    @property
    def open_limit(self) -> float:
        """How long it may take to connect once the reply's first text is ready."""
        return INWORLD_CONNECT_TIMEOUT

    def stream(self, mark, *, connect_timeout=TTS_OPEN_CEILING):
        adapter = InworldNativeSpeech if self.native else InworldSpeech
        return adapter(self.store, self.key, mark, voice=self.voice, model=self.model,
                       snapshot=self.price, max_seconds=self.max_seconds, health=self.health,
                       connect_timeout=connect_timeout)

    async def say(self, text, emit):
        """Finished text, such as a reminder, in parts: only text still being written gains from
        native streaming."""
        speech = InworldSpeech(self.store, self.key, model=self.model, voice=self.voice,
                               snapshot=self.price, max_seconds=self.max_seconds)
        try:
            await speech.open()
            for script in speech_parts(text):
                await speech.speak(script, emit)
            await speech.finish()
        finally:
            await speech.close()

    async def check(self) -> str | None:
        return await check_inworld(self.key, self.model, self.voice)

    def voices(self) -> list[dict]:
        return inworld_voices(self.key)


class MistralVoice(ExternalProvider):
    """Mistral says exactly the text it gets, as it is written. One opening in twenty takes it
    1.6 to 2.7 s, longer than a reply's first text does, so a call has the connection of its next
    reply open ahead."""

    provider, strategy = "mistral", "responsive"
    native = literal = True
    open_limit = MISTRAL_CONNECT_TIMEOUT

    def __init__(self, app, settings):
        super().__init__(app, settings, "tts")
        american = in_america(app.home.clock_context()["timezone"])
        self.host = MISTRAL_US_HOST if american else MISTRAL_HOST
        self.speech = partial(mistral_speech, self.store, self.key, settings, snapshot=self.price,
                              max_seconds=app.options.reply_speech_seconds, host=self.host)
        self.mark = self.next = None  # The call's log, and the speech of its next reply.

    def prepare(self, mark):
        self.mark = mark
        if not self.blocked():
            self.next = self.reply(partial(mark, ahead=True))
            self.next.prepare()

    def reply(self, mark, connect_timeout=TTS_OPEN_CEILING) -> MistralSpeech:
        return self.speech(mark, health=self.health, connect_timeout=connect_timeout)

    def stream(self, mark, *, connect_timeout=TTS_OPEN_CEILING):
        speech, self.next = self.next or self.reply(mark, connect_timeout), None
        speech.mark = mark
        if self.mark is not None:
            self.prepare(self.mark)
        return speech

    async def close(self):
        speech, self.mark, self.next = self.next, None, None
        if speech is not None:
            await speech.close()

    async def say(self, text, emit):
        """Finished text, such as a reminder."""
        speech = self.speech()
        try:
            await speech.open()
            await speech.speak(speech_text(text), emit)
            await speech.finish()
        finally:
            await speech.close()

    async def check(self) -> str | None:
        """Mistral's reason it cannot speak with these settings, or None when a session takes
        them. No text is sent, so it costs nothing."""
        speech = self.speech(connect_timeout=10)
        try:
            await speech.open()
        except AppError as error:
            return str(error)
        except SPEECH_ERRORS as error:
            raise AppError("Mistral could not be reached to check the voice.", 502) from error
        finally:
            await speech.close()

    def voices(self) -> list[dict]:
        return mistral_voices(self.key, self.host)


ADAPTERS = {
    "stt": {"openai": OpenAIRecognition, "elevenlabs": ElevenRecognition},
    "tts": {"openai": OpenAIVoice, "inworld": InworldVoice, "mistral": MistralVoice},
}


def speech_route(component, app, settings):
    """The provider that Settings chose to hear requests (stt) or say replies (tts), with its
    model, key and price as they are now."""
    return ADAPTERS[component][settings[ROUTES[component]["selector"]]](app, settings)


def backup_voice(app, settings):
    """Who says a reply that the chosen provider cannot, or None. It may be the same provider,
    which then tries once more."""
    adapter = ADAPTERS["tts"].get(settings["tts_fallback"])
    return adapter(app, settings) if adapter else None
