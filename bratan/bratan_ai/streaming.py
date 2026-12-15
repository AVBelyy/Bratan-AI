"""Streaming services for a voice call: live transcription, resampling and reply segmentation."""

import asyncio
import base64
import json
import re
import sys
from array import array
from time import monotonic

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from .errors import AppError
from .speech import (
    SPEECH_PART_LIMIT,
    transcription_prompt,
    transcription_usage,
)
from .store import CALL_HOLD, DEFAULT_MODELS

LIVE_TRANSCRIPTION_SOCKET = "wss://api.openai.com/v1/realtime?intent=transcription"
# Measured on Russian/English requests: "minimal" changed words in complex sentences; "medium"
# kept them with the same ~0.5 s from commit to the final transcript.
LIVE_TRANSCRIPTION_DELAY = "medium"
LIVE_TRANSCRIPTION_RATE = 24_000
COMMIT_TIMEOUT = 4


async def check_languages(key: str, languages, *,
                          model: str = DEFAULT_MODELS["live_stt_model"]) -> str | None:
    """OpenAI's reason transcription cannot favor these languages, or None when it can.

    An unsupported code would make every transcription fail. Configuring a transcription
    session sends no audio and costs nothing."""
    try:
        async with asyncio.timeout(10), connect(
            LIVE_TRANSCRIPTION_SOCKET, additional_headers={"Authorization": f"Bearer {key}"},
            proxy=None, open_timeout=5, close_timeout=0.15,
        ) as socket:
            await socket.recv()  # session.created
            await socket.send(json.dumps({"type": "session.update", "session": {
                "type": "transcription",
                "audio": {"input": {
                    "format": {"type": "audio/pcm", "rate": LIVE_TRANSCRIPTION_RATE},
                    "transcription": {"model": model, "languages": list(languages)},
                    "turn_detection": None,
                }},
            }}))
            async for raw in socket:
                event = json.loads(raw)
                if event.get("type") == "session.updated":
                    return None
                if event.get("type") == "error":
                    error = event.get("error") or {}
                    return str(error.get("message") or error.get("code") or "Unknown language.")
    except (OSError, TimeoutError, ValueError, WebSocketException) as error:
        raise AppError("OpenAI could not be reached to check the languages.", 502) from error
    raise AppError("OpenAI closed the connection while checking the languages.", 502)


class Resampler:
    """Stateful linear resampler for mono PCM16 that keeps continuity across chunks."""

    def __init__(self, source: int, target: int):
        self.step = source / target
        self.position = 0.0
        self.previous = None

    def convert(self, pcm: bytes) -> bytes:
        samples = array("h")
        samples.frombytes(pcm)
        if sys.byteorder != "little":
            samples.byteswap()
        if not samples:
            return b""
        if self.previous is None:
            self.previous, self.position = samples[0], 1.0  # start at the first real sample
        data = [self.previous, *samples]
        out = array("h")
        position, limit, step = self.position, len(data) - 1, self.step
        while position < limit:
            index = int(position)
            first = data[index]
            out.append(int(first + (data[index + 1] - first) * (position - index)))
            position += step
        self.position = position - limit
        self.previous = data[limit]
        if sys.byteorder != "little":
            out.byteswap()
        return out.tobytes()


class LiveTranscriber:
    """One gpt-live-transcribe session per call. Audio streams while the user speaks; a commit
    returns the final transcript of everything appended since the previous commit or clear."""

    def __init__(self, store, key: str, mark, *, rate: int = 16_000,
                 model: str = DEFAULT_MODELS["live_stt_model"]):
        self.store, self.key, self.mark, self.model = store, key, mark, model
        self.resampler = Resampler(rate, LIVE_TRANSCRIPTION_RATE)
        self.rate = rate
        self.socket = None
        self.reader = None
        self.commits: list[asyncio.Future] = []
        self.transcripts: dict[str, asyncio.Future] = {}
        self.failure = None
        self.receipt = None
        self.streamed_bytes = 0
        # What OpenAI reported for the transcripts of the current utterance, if it did.
        self.reported: list[dict] = []

    @property
    def available(self) -> bool:
        return self.socket is not None and self.failure is None

    async def open(self) -> None:
        started = monotonic()
        try:
            self.socket = await connect(
                LIVE_TRANSCRIPTION_SOCKET,
                additional_headers={"Authorization": f"Bearer {self.key}"},
                proxy=None, open_timeout=5, close_timeout=0.2, max_size=1024 * 1024,
            )
            languages = self.store.settings()["languages"]
            transcription = {"model": self.model, "prompt": transcription_prompt(languages)}
            if self.model.startswith(DEFAULT_MODELS["live_stt_model"]):
                transcription["delay"] = LIVE_TRANSCRIPTION_DELAY
                if languages:
                    transcription["languages"] = list(languages)
            await self.socket.send(json.dumps({"type": "session.update", "session": {
                "type": "transcription",
                "audio": {"input": {
                    "format": {"type": "audio/pcm", "rate": LIVE_TRANSCRIPTION_RATE},
                    "transcription": transcription,
                    "turn_detection": None,
                }},
            }}))
        except (OSError, TimeoutError, WebSocketException) as error:
            self.fail(f"connect:{type(error).__name__}")
            return
        self.reader = asyncio.create_task(self.read())
        self.mark("stt_opened", connect_ms=round((monotonic() - started) * 1000))

    def fail(self, reason: str) -> None:
        if self.failure is None:
            self.failure = reason
            self.mark("stt_unavailable", reason=reason)
        error = AppError("Live transcription is unavailable.", 502)
        for future in [*self.commits, *self.transcripts.values()]:
            if not future.done():
                future.set_exception(error)
                future.exception()  # Mark retrieved; callers that wait still receive it.
        self.commits.clear()

    async def read(self) -> None:
        try:
            async for raw in self.socket:
                event = json.loads(raw)
                kind = event.get("type")
                if kind == "input_audio_buffer.committed":
                    if self.commits:
                        future = self.commits.pop(0)
                        if not future.done():  # A cancelled waiter keeps the commit order.
                            future.set_result(event.get("item_id"))
                elif kind == "conversation.item.input_audio_transcription.completed":
                    if usage := transcription_usage(event.get("usage")):
                        self.reported.append(usage)
                    transcript = event.get("transcript") or ""
                    # Logged even when resumed speech abandoned the commit that waited for it.
                    self.mark("stt_live_result", chars=len(transcript.strip()))
                    future = self.transcripts.setdefault(
                        event.get("item_id"), asyncio.get_running_loop().create_future())
                    if not future.done():
                        future.set_result(transcript)
                elif kind == "conversation.item.input_audio_transcription.failed":
                    future = self.transcripts.get(event.get("item_id"))
                    if future and not future.done():
                        future.set_exception(AppError("The live transcription failed.", 502))
                        future.exception()
                elif kind == "error":
                    code = (event.get("error") or {}).get("code") or "error"
                    self.mark("stt_error_event", code=code)
                    if self.commits:
                        # A rejected commit (for example an empty buffer) has no committed event.
                        future = self.commits.pop(0)
                        if not future.done():
                            future.set_exception(
                                AppError("The live transcription rejected audio.", 502))
                            future.exception()
            self.fail("closed")
        except (OSError, ValueError, WebSocketException) as error:
            self.fail(f"read:{type(error).__name__}")

    async def begin(self) -> None:
        """Start a new utterance: discard uncommitted audio and hold toward its transcription."""
        self.settle()
        self.receipt = self.store.reserve(CALL_HOLD, billing="transcription-reserved")
        self.streamed_bytes = 0
        self.reported = []
        self.resampler = Resampler(self.rate, LIVE_TRANSCRIPTION_RATE)
        await self.send({"type": "input_audio_buffer.clear"})

    async def append(self, pcm: bytes) -> None:
        if not self.available or not pcm:
            return
        audio = self.resampler.convert(pcm)
        self.streamed_bytes += len(audio)
        await self.send({"type": "input_audio_buffer.append",
                         "audio": base64.b64encode(audio).decode("ascii")})

    async def commit(self) -> str:
        if not self.available:
            raise AppError("Live transcription is unavailable.", 502)
        committed = asyncio.get_running_loop().create_future()
        self.commits.append(committed)
        await self.send({"type": "input_audio_buffer.commit"})
        try:
            async with asyncio.timeout(COMMIT_TIMEOUT):
                item = await committed
                future = self.transcripts.setdefault(
                    item, asyncio.get_running_loop().create_future())
                transcript = await future
        except TimeoutError as error:
            # The session's commit order is now uncertain; the rest of the call uses uploads.
            self.fail("commit_timeout")
            raise AppError("Live transcription timed out.", 504) from error
        if len(transcript) > 6000:
            raise AppError("The transcription service returned an invalid result.", 502)
        return transcript.strip()

    async def send(self, event: dict) -> None:
        if not self.available:
            return
        try:
            await self.socket.send(json.dumps(event))
        except (OSError, WebSocketException) as error:
            self.fail(f"send:{type(error).__name__}")

    def settle(self) -> None:
        if self.receipt is not None:
            # OpenAI bills the audio streamed to the session, unless it reported otherwise.
            used = [{"seconds": self.streamed_bytes / (LIVE_TRANSCRIPTION_RATE * 2)}]
            if self.reported:
                reported = {}
                for usage in self.reported:
                    for kind, amount in usage.items():
                        reported[kind] = reported.get(kind, 0) + amount
                used.insert(0, reported)
            self.store.settle_transcription(self.receipt, self.model, used,
                                            estimated=not self.reported)
            self.receipt = None
            self.reported = []

    async def close(self) -> None:
        self.settle()
        if self.reader:
            self.reader.cancel()
        if self.socket is not None:
            try:
                await self.socket.close()
            except (OSError, WebSocketException):
                pass


SENTENCE_END = re.compile(r"[.!?…][\"'»”)\]]*\s+|\n+")


class SentenceChunker:
    """Split streamed reply text into segments that can be synthesized independently.

    A boundary is sentence punctuation followed by whitespace, or a line break, so decimals such
    as 25.6 stay intact. Short sentences are joined with the next one: the text arrives much
    faster than it is spoken, and one request per short reply keeps its intonation natural."""

    def __init__(self, *, first: int = 60, minimum: int = 120, limit: int = SPEECH_PART_LIMIT):
        self.first, self.minimum, self.limit = first, minimum, limit
        self.buffer = ""
        self.emitted = 0

    def feed(self, text: str) -> list[str]:
        self.buffer += text
        segments = []
        while True:
            threshold = self.first if not self.emitted else self.minimum
            cut = None
            for match in SENTENCE_END.finditer(self.buffer):
                if len(self.buffer[:match.start() + 1].strip()) >= threshold:
                    cut = match
                    break
            if cut is None:
                if len(self.buffer) <= self.limit:
                    return segments
                # No boundary within the limit: split at the last comma or space.
                window = self.buffer[:self.limit]
                index = max(window.rfind(", "), window.rfind(" "))
                index = index + 1 if index > 0 else self.limit
                segment, self.buffer = window[:index], self.buffer[index:]
            else:
                segment, self.buffer = self.buffer[:cut.end()], self.buffer[cut.end():]
            if segment.strip():
                segments.append(segment.strip())
                self.emitted += 1

    def flush(self) -> list[str]:
        rest, self.buffer = self.buffer.strip(), ""
        if not rest:
            return []
        self.emitted += 1
        return [rest]
