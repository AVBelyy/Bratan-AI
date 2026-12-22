"""Streaming speech adapters. All audio stays in memory; logs contain only protocol metadata."""

import asyncio
import base64
import json
from datetime import UTC, datetime
from math import ceil
from time import monotonic
from urllib.parse import urlencode
from uuid import uuid4

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from .errors import AppError
from .rates import SPEECH_METERS, price_row
from .speech import (
    CONNECT_TIMEOUT,
    LOGGER,
    SEGMENT_TIMEOUT,
    SPEECH_RATE,
    SPOKEN,
    diagnostic_token,
    error_fields,
    speech_parts,
)
from .store import CALL_HOLD
from .streaming import COMMIT_TIMEOUT, Resampler

ELEVEN_SOCKET = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
INWORLD_SOCKET = "wss://api.inworld.ai/tts/v1/voice:streamBidirectional"
# Only models documented to accept the native strategy. Free-form model IDs retain manual mode.
INWORLD_SENTENCE_MODELS = frozenset({"inworld-tts-2", "inworld-tts-2-flash"})
ELEVEN_BACKGROUND_MODELS = frozenset({"scribe_v3_live", "scribe_v2_realtime"})
ELEVEN_RATE = 16000
ELEVEN_CHUNK = 3200  # 100 ms of mono PCM16.
# A backlog (a catch-up or a whole buffered request) goes in 1 s chunks: a 5 s request is
# transcribed ~130 ms sooner than in 100 ms chunks (Dec 22 measurement).
ELEVEN_BURST = 32000
SPEECH_ERRORS = (AppError, OSError, ValueError, TimeoutError, WebSocketException)


def ms(start):
    return round((monotonic() - start) * 1000)


def can_fallback(error):
    return not isinstance(error, AppError) or error.code != "spending_cap"


def tariff_snapshot(store, provider, component, model, tariff, snapshot):
    if snapshot is not None:
        return snapshot
    if tariff is None:
        return store.speech_tariff(provider, component, model)
    # Explicit tariffs are supported for legacy callers and transport fixtures.
    kind, factor = SPEECH_METERS[provider, component]
    return price_row(provider, component, model, kind, "legacy_configured", tariff / factor,
                     datetime.now(UTC).isoformat(timespec="seconds"))


def priced(snapshot, quantity):
    return ceil(quantity * snapshot["micro_usd"]) if snapshot is not None else None


def eleven_background_enabled(settings):
    return (settings.get("stt_provider") == "elevenlabs"
            and settings.get("eleven_background_filter", False)
            and settings.get("eleven_stt_model") in ELEVEN_BACKGROUND_MODELS)


class ElevenTranscriber:
    """One manual-commit STT connection per call; never commit an abandoned buffer twice."""

    def __init__(self, store, key, mark, *, model, tariff=None, snapshot=None, rate=16000,
                 background_filter=False):
        self.store, self.key, self.mark = store, key, mark
        self.model, self.rate = model, rate
        self.background_filter = bool(background_filter and model in ELEVEN_BACKGROUND_MODELS)
        self.snapshot = tariff_snapshot(store, "elevenlabs", "stt", model, tariff, snapshot)
        self.tariff = self.snapshot["micro_usd"] * 3600 if self.snapshot else None
        self.socket = self.reader = self.failure = self.receipt = self.pending = None
        self.resampler = Resampler(rate, ELEVEN_RATE) if rate != ELEVEN_RATE else None
        self.buffer = bytearray()
        self.streamed_bytes = 0
        self.dirty = False
        self.requests = 0  # Requests begun on this stream.
        self.first_partial = False
        self.started = self.commit_at = None

    @property
    def available(self):
        return self.socket is not None and self.reader is not None and self.failure is None

    def log(self, event, **fields):
        self.mark(event, provider="elevenlabs", model=self.model,
                  background_filter=self.background_filter, **fields)

    def fail(self, reason):
        if self.failure is None:
            self.failure = reason
            self.log("stt_unavailable", reason=reason)
        if self.pending is not None and not self.pending.done():
            self.pending.set_exception(AppError("ElevenLabs transcription is unavailable.", 502))
            self.pending.exception()

    async def open(self):
        started = monotonic()
        self.log("stt_connect_start")
        try:
            if self.snapshot is None:
                raise AppError("Set a price for this ElevenLabs model in Settings → Models.", 400)
            if not self.key:
                raise AppError("Add an ElevenLabs API key in Settings.", 400)
            query = {"model_id": self.model, "audio_format": "pcm_16000",
                     "commit_strategy": "manual"}
            if self.model.startswith("scribe_v3"):
                query["multilang_mode"] = "true"
            if self.background_filter:
                query["filter_background_audio"] = "true"
            async with asyncio.timeout(CONNECT_TIMEOUT):
                self.socket = await connect(
                    ELEVEN_SOCKET + "?" + urlencode(query),
                    additional_headers={"xi-api-key": self.key}, proxy=None,
                    open_timeout=CONNECT_TIMEOUT, close_timeout=0.2, max_size=1024 * 1024,
                )
                event = json.loads(await self.socket.recv())
                if event.get("message_type") != "session_started":
                    self.log("stt_provider_error",
                             code=diagnostic_token(event.get("message_type")))
                    raise AppError("ElevenLabs refused the transcription session.", 502)
            self.reader = asyncio.create_task(self.read())
            self.log("stt_opened", connect_ms=ms(started),
                     session_id=diagnostic_token(event.get("session_id")))
        except SPEECH_ERRORS as error:
            self.log("stt_connect_failed", connect_ms=ms(started), **error_fields(error))
            self.fail(f"connect:{type(error).__name__}")

    async def read(self):
        try:
            async for raw in self.socket:
                event = json.loads(raw)
                kind = diagnostic_token(event.get("message_type")) or ""
                if kind == "partial_transcript":
                    if event.get("text") and not self.first_partial and self.started is not None:
                        self.first_partial = True
                        self.log("stt_first_partial", ms=ms(self.started))
                elif kind == "committed_transcript":
                    transcript = event.get("text")
                    if not isinstance(transcript, str) or len(transcript) > 6000:
                        self.fail("invalid_transcript")
                        return
                    self.log("stt_live_result", chars=len(transcript.strip()),
                             commit_ms=ms(self.commit_at) if self.commit_at is not None else None)
                    if self.pending is None or self.pending.done():
                        self.fail("unexpected_commit")
                        return
                    self.dirty = False
                    self.pending.set_result(transcript.strip())
                elif (kind == "error" or kind.endswith("_error") or event.get("error")
                      or kind in {"quota_exceeded", "rate_limited", "throttled",
                                  "resource_exhausted", "unaccepted_terms",
                                  "session_time_limit_exceeded", "queue_overflow"}):
                    self.log("stt_provider_error", code=diagnostic_token(kind))
                    self.fail(diagnostic_token(kind) or "provider_error")
                    return
            self.fail("closed")
        except (OSError, ValueError, WebSocketException) as error:
            self.fail(f"read:{type(error).__name__}")

    async def begin(self):
        self.settle()
        if self.dirty:
            # ElevenLabs has no clear-buffer event. Never let an abandoned request
            # contaminate the next user turn.
            self.fail("uncommitted_audio")
            return
        self.requests += 1
        self.buffer.clear()
        self.streamed_bytes = 0
        self.first_partial = False
        self.started, self.commit_at = monotonic(), None
        if self.resampler is not None:
            self.resampler = Resampler(self.rate, ELEVEN_RATE)
        # Hold enough for the bounded utterance (25s plus lead-in and tentative pause).
        self.receipt = self.store.reserve(
            max(CALL_HOLD, priced(self.snapshot, 42) or 0), billing="transcription-reserved",
            provider="elevenlabs", model=self.model)

    async def send(self, pcm, *, commit=False):
        if not self.available:
            return
        try:
            await self.socket.send(json.dumps({
                "message_type": "input_audio_chunk",
                "audio_base_64": base64.b64encode(pcm).decode("ascii"),
                "sample_rate": ELEVEN_RATE, "commit": commit,
            }))
            self.streamed_bytes += len(pcm)
            if pcm:
                self.dirty = True
        except (OSError, WebSocketException) as error:
            self.fail(f"send:{type(error).__name__}")

    async def append(self, pcm):
        if not self.available or not pcm:
            return
        self.buffer.extend(self.resampler.convert(pcm) if self.resampler else pcm)
        while len(self.buffer) >= ELEVEN_CHUNK and self.available:
            size = min(len(self.buffer) - len(self.buffer) % ELEVEN_CHUNK, ELEVEN_BURST)
            chunk = bytes(self.buffer[:size])
            del self.buffer[:size]
            await self.send(chunk)

    async def commit(self):
        if not self.available:
            raise AppError("ElevenLabs transcription is unavailable.", 502)
        self.pending = asyncio.get_running_loop().create_future()
        self.commit_at = monotonic()
        try:
            # Flush the remaining <100ms together with the manual commit.
            pcm = bytes(self.buffer)
            self.buffer.clear()
            await self.send(pcm, commit=True)
            async with asyncio.timeout(COMMIT_TIMEOUT):
                return await self.pending
        except TimeoutError as error:
            self.fail("commit_timeout")
            raise AppError("ElevenLabs transcription timed out.", 504) from error
        except asyncio.CancelledError:
            self.fail("commit_cancelled")
            raise
        finally:
            self.pending = None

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
            self.log("stt_closed")


async def eleven_replay(store, key, audio, mark, *, model, tariff=None, snapshot=None,
                        background_filter=False):
    """A whole buffered request after speech resumes or a live connection fails."""
    stt = ElevenTranscriber(store, key, mark, model=model, tariff=tariff, snapshot=snapshot,
                            background_filter=background_filter)
    try:
        await stt.open()
        if not stt.available:
            raise AppError("ElevenLabs transcription is unavailable.", 502)
        await stt.begin()
        await stt.append(audio)
        return await stt.commit()
    finally:
        await stt.close()


class InworldSpeech:
    """Bidirectional TTS using one context per reply and flushes at sentence boundaries."""

    def __init__(self, store, key, mark=None, *, model, voice, max_seconds,
                 tariff=None, snapshot=None):
        self.store, self.key, self.model, self.voice = store, key, model, voice
        self.snapshot = tariff_snapshot(store, "inworld", "tts", model, tariff, snapshot)
        self.tariff = self.snapshot["micro_usd"] * 1e6 if self.snapshot else None
        self.mark = mark or self.log
        self.id = uuid4().hex[:16]
        self.socket = None
        self.segments = self.total = 0
        self.max_bytes = SPEECH_RATE * 2 * max_seconds
        self.finished = False

    def log(self, event, **fields):
        LOGGER.info("speech id=%s event=%s%s", self.id, event,
                    "".join(f" {key}={value}" for key, value in fields.items()))

    def note(self, event, **fields):
        self.mark(event, provider="inworld", model=self.model, **fields)

    async def send(self, event):
        await self.socket.send(json.dumps({"contextId": self.id, **event}))

    def strategy(self):
        return {"autoMode": False}

    async def open(self):
        started = monotonic()
        self.note("tts_connect_start", timeout_ms=CONNECT_TIMEOUT * 1000)
        try:
            if self.snapshot is None:
                raise AppError("Set a price for this Inworld model in Settings → Models.", 400)
            if not self.key:
                raise AppError("Add an Inworld API key in Settings.", 400)
            self.socket = await connect(
                INWORLD_SOCKET, additional_headers={"Authorization": "Basic " + self.key},
                proxy=None, open_timeout=CONNECT_TIMEOUT, close_timeout=0.15,
                max_size=1024 * 1024,
            )
            await self.send({"create": {
                "voiceId": self.voice, "modelId": self.model, **self.strategy(),
                "audioConfig": {"audioEncoding": "PCM", "sampleRateHertz": SPEECH_RATE},
            }})
            self.note("tts_opened", connect_ms=ms(started), context_id=self.id)
        except (Exception, asyncio.CancelledError) as error:
            self.note("tts_connect_cancelled" if isinstance(error, asyncio.CancelledError)
                      else "tts_connect_failed", connect_ms=ms(started), **error_fields(error))
            raise

    async def result(self):
        event = json.loads(await self.socket.recv())
        result = event.get("result") or {}
        status = result.get("status") or {}
        if "error" in event or status.get("code", 0):
            self.note("tts_provider_error", code=status.get("code") or "provider_error")
            raise AppError("Inworld rejected the speech request.", 502)
        if result.get("contextId") not in (None, self.id):
            raise AppError("Inworld sent an unexpected context.", 502)
        return result

    async def speak(self, script, emit):
        if self.segments and not SPOKEN.search(script):
            self.note("tts_segment_skipped", chars=len(script))
            return 0
        self.segments += 1
        number = self.segments
        # Space keeps words separate across flushes in one context.
        text = str(script) + " "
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
            async with asyncio.timeout(SEGMENT_TIMEOUT):
                while True:
                    result = await self.result()
                    if "contextCreated" in result:
                        self.note("tts_context_created", context_id=self.id)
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
                    if "flushCompleted" in result:
                        if not pcm:
                            raise AppError("Inworld returned no audio.", 502)
                        complete = True
                        break
        except (Exception, asyncio.CancelledError) as error:
            self.note("tts_segment_cancelled" if isinstance(error, asyncio.CancelledError)
                      else "tts_segment_failed", segment=number, ms=ms(started),
                      audio_ms=pcm * 500 // SPEECH_RATE, **error_fields(error))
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

    async def finish(self):
        if self.socket is None or self.finished:
            return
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
        try:
            # Closing the transport aborts any outstanding synthesis without requesting more.
            await self.socket.close()
        except (OSError, WebSocketException) as error:
            self.note("tts_close_failed", **error_fields(error))
        finally:
            self.socket = None
            self.note("tts_closed", ms=ms(started), complete=self.finished)


def inworld_native_enabled(settings):
    """An opt-in capability of the selected Inworld model, not a global speech mode."""
    return (settings.get("tts_provider") == "inworld"
            and settings.get("inworld_native_streaming", False)
            and settings.get("inworld_tts_model") in INWORLD_SENTENCE_MODELS)


class InworldNativeSpeech(InworldSpeech):
    """One duplex context per reply: send text as it arrives and read PCM independently.

    There is no one-to-one relationship between text fragments and synthesis batches.
    The server flushes complete sentences, and closeContext flushes the unfinished tail.
    Cancel never flushes pending text. One reservation covers all dispatched characters.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reader = None
        self.receipt = None
        self.hold = self.submitted = self.used = 0
        self.reported = self.closing = self.cancelled = self.context_closed = False
        self.started = None
        self.close_lock = asyncio.Lock()

    def strategy(self):
        return {"autoMode": True, "autoModeStrategy": "SENTENCE_BOUNDARY"}

    async def open(self):
        await super().open()
        # The manual path reads this acknowledgement on its first flush. Confirm it now so
        # an unsupported strategy fails before accepting any text (and can use the fallback).
        async with asyncio.timeout(CONNECT_TIMEOUT):
            result = await self.result()
        if "contextCreated" not in result:
            raise AppError("Inworld did not create the speech context.", 502)
        self.note("tts_context_created", context_id=self.id, strategy="sentence_boundary")

    def reserve_text(self, chars):
        total = self.submitted + chars
        amount = max(CALL_HOLD, priced(self.snapshot, total) or 0)
        if self.receipt is None:
            self.receipt = self.store.reserve(amount, billing="speech-reserved",
                                              provider="inworld", model=self.model)
        elif amount > self.hold:
            self.store.grow_reservation(self.receipt, amount)
        self.hold = amount
        # Count an uncertain send conservatively: it could have reached the provider.
        self.submitted = total

    async def speak(self, script, emit):
        """Enqueue the exact filtered fragment; no inserted spaces or per-fragment flushes."""
        if not script:
            return 0
        if self.reader is not None and self.reader.done():
            self.reader.result()
            raise AppError("Inworld speech context closed early.", 502)
        chars = len(str(script).encode("utf-16-le")) // 2
        self.reserve_text(chars)
        if self.reader is None:
            self.started = monotonic()
            self.reader = asyncio.create_task(self.receive(emit))
            self.note("tts_native_started", strategy="sentence_boundary")
        await self.send({"sendText": {"text": str(script)}})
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
            await asyncio.wait((pending, self.reader), return_when=asyncio.FIRST_COMPLETED)
            if pending.done():
                return pending.result()
            self.reader.result()
            raise AppError("Inworld speech context closed early.", 502)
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
                    await emit(audio)
            if "flushCompleted" in result:
                self.segments += 1
                self.note("tts_native_batch", batch=self.segments, characters=self.used)
            if "contextClosed" in result:
                self.context_closed = True
                if not (self.closing or self.cancelled):
                    raise AppError("Inworld speech context closed early.", 502)
                return

    async def finish(self):
        if self.socket is None or self.finished:
            return
        if self.reader is None:
            # No spoken fragments (e.g. a stop command or empty response).
            await super().finish()
            return
        if self.reader.done():
            self.reader.result()
            raise AppError("Inworld speech context closed early.", 502)
        self.closing = True
        await self.send({"closeContext": {}})
        # Shield so interruption can still send cancelContext and drain usage acknowledgements.
        async with asyncio.timeout(SEGMENT_TIMEOUT):
            await asyncio.shield(self.reader)
        if not self.context_closed or not self.total:
            raise AppError("Inworld returned no audio or incomplete speech.", 502)
        self.finished = True
        self.note("tts_context_finished", ms=ms(self.started), strategy="sentence_boundary")

    def settle(self):
        if self.receipt is None:
            return
        estimated = not (self.finished and self.reported and self.used > 0)
        chars = max(self.used, self.submitted) if estimated else self.used
        cost = priced(self.snapshot, chars)
        self.store.settle_external(
            self.receipt, "inworld", self.model, {"characters": chars}, cost,
            billing="speech-estimate" if estimated else "speech", snapshot=self.snapshot)
        self.receipt = None
        self.note("tts_usage", characters=chars, reported_characters=self.used,
                  submitted_characters=self.submitted, micro_usd=cost,
                  usd_per_million=self.tariff / 1e6 if self.tariff is not None else None,
                  estimated=estimated, strategy="sentence_boundary")

    async def close(self):
        async with self.close_lock:
            try:
                if self.socket is not None and self.reader is not None and not self.context_closed:
                    self.cancelled = True  # Discard late PCM; still collect usage.
                    try:
                        # Bounded wait: a resumed user utterance must not wait for synthesis.
                        async with asyncio.timeout(0.25):
                            await self.send({"cancelContext": {}})
                            if not self.reader.done():
                                await asyncio.shield(self.reader)
                    except SPEECH_ERRORS:
                        pass
                    self.note("tts_native_cancelled", acknowledged=self.context_closed)
            finally:
                if self.reader is not None:
                    self.reader.cancel()
                    await asyncio.gather(self.reader, return_exceptions=True)
                self.settle()
                await super().close()


async def inworld_reply(store, key, reply, emit, *, settings, max_seconds):
    # Finished reminder text keeps the existing manual path: native benefits incremental LLM output.
    speech = InworldSpeech(store, key, model=settings["inworld_tts_model"],
                          voice=settings["inworld_voice"],
                          snapshot=store.speech_tariff("inworld", "tts",
                                                      settings["inworld_tts_model"]),
                          max_seconds=max_seconds)
    try:
        await speech.open()
        for script in speech_parts(reply):
            await speech.speak(script, emit)
        await speech.finish()
    finally:
        await speech.close()
