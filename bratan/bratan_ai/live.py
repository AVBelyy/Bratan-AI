import asyncio
import base64
import json
import logging
import os
import secrets
import sys
from array import array
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from math import ceil
from time import monotonic
from uuid import uuid4

from starlette.websockets import WebSocketDisconnect
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from .errors import AppError
from .prompts import LIVE_PROMPT
from .provider import DebugFrame
from .store import voice_cost
from .voice import VOICE_REQUEST_SECONDS, VoiceConversation, VoiceTurn

LIVE_SOCKET = "wss://api.openai.com/v1/live/sessions"
LIVE_MODELS = ("gpt-live-1.1", "gpt-live-1")
LIVE_SECONDS = 600
LIVE_IDLE_SECONDS = 15
LIVE_PAUSE_MS = 3000
# Covers the provider startup, the first 15-second renewal, and graceful close.
LIVE_RESERVATION = voice_cost(30)
LIVE_BUDGET_STEP = 15
_LOGGER = logging.getLogger("uvicorn.error").getChild("live")
PROTOCOL = "bratan-audio"
LIVE_BACKEND_CONTRACT = """
Backend capabilities: discover devices, read current states and history, control devices,
capture camera frames with consent, and manage conversation and memory.
For signed-in administrators the backend can also edit device and room setup and diagnose
automations. Delegate such requests normally and rely on the backend's current result.
Delegate every user request to the backend before answering it. A correction, reversal,
cancellation, or additional instruction is a NEW request: delegate it even if an earlier
request concerned the same device. An earlier result never executes a later command.
For spoken permission or yes to a pending request, delegate again. The backend independently
checks consent for the exact plan and may execute without a button. Report a manual button
requirement only when the backend requires it. Wait for its actual result before reporting
success. An acknowledgement is not execution. Never ask for permission again merely because
you omitted delegating an already explicit command; delegate that command instead.
The application groups transcript fragments and supplies the completed request's result.
When new user speech interrupts a reply, listen and use the latest backend result; do not
resume a superseded answer. Stopping speech does not by itself cancel backend work.
"""


@dataclass(frozen=True)
class LiveTicket:
    user: str
    model: str
    expires: float
    thread_id: str | None = None
    debug: bool = False


class LiveTickets:
    def __init__(self):
        self.pending: dict[str, LiveTicket] = {}

    def issue(self, user: str, model: str, thread_id: str | None = None, *, debug=False) -> str:
        now = monotonic()
        self.pending = {key: value for key, value in self.pending.items() if value.expires > now}
        if len(self.pending) >= 20:
            raise AppError("Too many Live sessions are waiting to connect.", 429)
        key = secrets.token_urlsafe(24)
        self.pending[key] = LiveTicket(user, model, now + 25, thread_id, debug)
        return key

    def consume(self, key: str, user: str) -> LiveTicket | None:
        ticket = self.pending.get(key)
        if ticket is None or ticket.user != user:
            return None
        self.pending.pop(key)
        return ticket if ticket.expires > monotonic() else None


class LiveSession(VoiceConversation):
    def __init__(self, browser, app, user: str, *, thread_id=None, debug=False):
        super().__init__(browser, app, user, thread_id=thread_id, debug=debug)
        self.spoken = ""
        self.utterance: VoiceTurn | None = None
        self.work: VoiceTurn | None = None
        self.turns: deque[VoiceTurn] = deque(maxlen=40)
        self.last_input = self.last_activity
        self.last_voice = self.last_activity
        self.voice_run_ms = 0
        self.playable = None
        self.orphan_delegations = set()
        self.delegation: asyncio.Task | None = None
        self.delegation_result = None
        self.close_reason = "provider"
        self.ending = False
        self.budget_receipts = []
        self.provider_started_at = None
        self.provider_ended_at = None
        self.provider_seconds = None
        self.playback_until = self.last_activity
        settings = app.store.settings() if app is not None else {}
        self.max_seconds = settings.get("live_max_seconds", LIVE_SECONDS)
        self.idle_seconds = settings.get("live_idle_seconds", LIVE_IDLE_SECONDS)
        self.pause_seconds = settings.get("live_pause_ms", LIVE_PAUSE_MS) / 1000

    async def receive_audio(self, upstream) -> None:
        while True:
            message = await self.browser.receive()
            if message["type"] == "websocket.disconnect" or message.get("text") == "stop":
                return
            audio = message.get("bytes")
            if audio is None or not 2 <= len(audio) <= 8192 or len(audio) % 2:
                raise AppError("Invalid Live microphone frame.")
            samples = array("h", audio)
            if sys.byteorder != "little":
                samples.byteswap()
            # PCM energy supplements delayed transcripts; silent transport packets do not
            # keep a call alive. This is an activity hint, not speech recognition.
            now = monotonic()
            if sum(sample * sample for sample in samples) > len(samples) * 300**2:
                self.last_voice = self.last_activity = now
                self.voice_run_ms += len(audio) / 48
                if self.playable is not None and self.voice_run_ms >= 120:
                    self.playable = None
                    self.playback_until = now
                    await self.send("interrupt")
            else:
                self.voice_run_ms = 0
            await upstream.send(
                json.dumps(
                    {
                        "type": "session.input_audio.append",
                        "audio": base64.b64encode(audio).decode("ascii"),
                    }
                )
            )

    async def debug_event(self, label, event):
        await self.capture_trace(
            DebugFrame(label, event).view(),
            session=event.get("type") in {"session.start", "session.started"},
        )

    async def send_event(self, upstream, event):
        await upstream.send(json.dumps(event))
        await self.debug_event("OpenAI Live request", event)

    def record_exchange(self):
        if self.utterance is not None:
            turn = self.utterance
            if not turn.dispatched and turn.text.strip():
                self.choose_thread(turn.text)
                turn.result = (
                    "Live ended before this request was submitted. No backend work was started."
                )
                if self.thread_id:
                    identifier, _ = self.app.journal.start(
                        self.thread_id, self.user, "live", turn.text, turn.id
                    )
                    for frame in (*self.session_trace, *turn.trace):
                        self.app.journal.append_trace(identifier, frame)
                    self.app.journal.finish(
                        identifier,
                        turn.result,
                        completed=False,
                    )
                turn.dispatched = True
                return {"id": turn.id, "text": turn.result, "status": "interrupted"}
            return

    async def delegate(self, upstream, identifier: str | None, messages: list[dict]) -> None:
        turn = self.work or VoiceTurn()
        await self.answer(turn, messages)
        result = self.delegation_result = turn.result[:1200]
        if upstream is None:
            return
        turn.commentary_id = "result_" + uuid4().hex
        # Old work still completes and is journaled after a user interruption.
        with suppress(WebSocketException, OSError):
            await self.send_event(
                upstream,
                {
                    "type": "session.commentary.append"
                    if (self.work is None or self.utterance is turn) and not self.ending
                    else "session.thinking.append",
                    "event_id": turn.commentary_id,
                    "delegation_id": next(iter(turn.identifiers), identifier),
                    "content": result,
                },
            )

    async def emit_audio(self, audio):
        self.last_activity = monotonic()
        self.playback_until = max(self.last_activity, self.playback_until) + len(audio) / 48_000
        await self.browser.send_bytes(audio)

    async def request_delegation(self, upstream, identifier=None):
        """Queue work, never freeze an individual ASR fragment into a request."""
        turn = self.utterance
        if turn is None or not turn.text.strip():
            return
        if identifier:
            turn.identifiers.add(identifier)
            await self.send_event(
                upstream,
                {
                    "type": "session.thinking.append",
                    "event_id": uuid4().hex,
                    "delegation_id": identifier,
                    "content": "",
                },
            )
            if turn.result is not None:
                # Repeated provider delegations do not replay actions or spoken results.
                await self.send_event(
                    upstream,
                    {
                        "type": "session.thinking.append",
                        "delegation_id": identifier,
                        "content": turn.result[:1200],
                    },
                )
                return
        if self.delegation is None or self.delegation.done():
            self.delegation = asyncio.create_task(self.process_utterances(upstream))

    async def process_utterances(self, upstream):
        while (turn := self.utterance) is not None and not turn.dispatched:
            # Live has no final-transcript event. Require quiet in BOTH incoming
            # transcripts and microphone activity. Thinking pauses stay in this turn.
            while not self.ending:
                remaining = max(self.last_input, self.last_voice) + self.pause_seconds - monotonic()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(remaining, 0.1))
            if self.ending:
                return
            self.begin_turn(turn)
            self.work = turn
            self.spoken = ""
            await self.debug_event(
                "Live utterance submitted",
                {
                    "utterance_id": turn.id,
                    "request_text": turn.text,
                    "start_ms": turn.start_ms,
                    "end_ms": turn.end_ms,
                    "pause_ms": round(self.pause_seconds * 1000),
                },
            )
            if not turn.identifiers:
                await self.debug_event(
                    "Live backend recovery",
                    {
                        "reason": "complete_utterance_without_delegation",
                        "request_text": turn.text,
                    },
                )
            await self.send("work", {"id": turn.id, "status": "running"})
            await self.delegate(upstream, next(iter(turn.identifiers), None), list(self.history))
            self.work = None

    async def idle(self):
        while True:
            busy = self.delegation is not None and not self.delegation.done()
            if (
                not busy
                and monotonic() - max(self.last_activity, self.playback_until) >= self.idle_seconds
            ):
                return
            await asyncio.sleep(1)

    async def limit(self):
        warning = min(30, self.max_seconds / 2)
        await asyncio.sleep(self.max_seconds - warning)
        await self.send("warning", f"Live will end in {warning:g} seconds at the call limit.")
        await asyncio.sleep(warning)

    async def budget(self):
        while True:
            await asyncio.sleep(LIVE_BUDGET_STEP)
            if self.app is not None and self.budget_receipts:
                try:
                    self.budget_receipts.append(
                        self.app.store.reserve(voice_cost(15), billing="voice-reserved")
                    )
                except AppError:
                    return

    async def drain_backend(self):
        if self.delegation and not self.delegation.done():
            # Closing the microphone does not undo a dispatched home action. Let its
            # existing bounded request finish and journal its verified/unknown outcome.
            try:
                await asyncio.wait_for(asyncio.shield(self.delegation), VOICE_REQUEST_SECONDS + 1)
            except TimeoutError, WebSocketException:
                self.delegation.cancel()
                await asyncio.gather(self.delegation, return_exceptions=True)

    async def receive_provider(self, upstream, closing: asyncio.Event) -> int | None:
        async for raw in upstream:
            event = json.loads(raw)
            kind = event.get("type")
            if kind not in {
                "session.output_audio.delta",
                "session.input_transcript.delta",
                "session.output_transcript.delta",
            }:
                await self.debug_event("OpenAI Live event", event)
            if kind == "session.closed":
                seconds = event.get("usage", {}).get("seconds")
                self.provider_seconds = seconds if type(seconds) is int and seconds >= 0 else None
                return self.provider_seconds
            if closing.is_set():
                continue
            if kind == "session.commentary.appended":
                turn = self.utterance
                if (
                    turn is not None
                    and turn.result is not None
                    and event.get("client_event_id") == turn.commentary_id
                    and monotonic() - self.last_voice >= self.pause_seconds
                ):
                    self.playable = turn.id
            elif kind == "session.output_audio.delta":
                if self.app is not None and self.playable is None:
                    continue
                audio = base64.b64decode(event["delta"], validate=True)
                await self.emit_audio(audio)
            elif kind == "session.input_transcript.delta":
                delta = event.get("delta", "")
                start, end = event.get("start_ms", 0), event.get("end_ms", 0)
                if not delta:
                    continue
                new_turn = self.utterance is None or self.utterance.dispatched
                if new_turn:
                    self.utterance = VoiceTurn(start_ms=start)
                    self.utterance.identifiers.update(self.orphan_delegations)
                    self.orphan_delegations.clear()
                    self.turns.append(self.utterance)
                    self.playable = None
                    self.playback_until = monotonic()
                    await self.send("interrupt")
                turn = self.utterance
                if len(turn.text) + len(delta) > 6000:
                    raise AppError("This Live utterance is too long. Please use shorter requests.")
                turn.text += delta
                turn.end_ms = end
                self.last_activity = self.last_input = monotonic()
                turn.received_at = turn.received_at or self.last_input
                await self.send("input", {"text": delta, "new": new_turn, "id": turn.id})
                frame = DebugFrame(
                    "Live input transcript",
                    {
                        "utterance_id": turn.id,
                        "text": delta,
                        "start_ms": start,
                        "end_ms": end,
                        "new_turn": new_turn,
                    },
                ).view()
                turn.trace.append(frame)
                if self.debug:
                    await self.send("debug", frame)
                await self.request_delegation(upstream)
            elif kind == "session.output_transcript.delta":
                if self.playable is None:
                    continue
                delta = event.get("delta", "")
                self.spoken = (self.spoken + delta)[-6000:]
                self.last_activity = monotonic()
                # Backend results are canonical chat messages; heard paraphrases are
                # retained separately and never replace conversation context.
                await self.debug_event(
                    "Live spoken transcript",
                    {
                        "utterance_id": self.playable,
                        "text": delta,
                        "start_ms": event.get("start_ms"),
                        "end_ms": event.get("end_ms"),
                    },
                )
            elif kind == "session.delegation.created":
                identifier = event["delegation"]["id"]
                offset = event.get("offset_ms")
                turn = self.utterance
                if turn is None:
                    self.orphan_delegations.add(identifier)
                    await self.send_event(
                        upstream,
                        {
                            "type": "session.thinking.append",
                            "delegation_id": identifier,
                            "content": "",
                        },
                    )
                    continue
                if type(offset) is int:
                    turn = next((t for t in reversed(self.turns) if t.start_ms <= offset), turn)
                if turn is not None and turn is not self.utterance:
                    turn.identifiers.add(identifier)
                    await self.send_event(
                        upstream,
                        {
                            "type": "session.thinking.append",
                            "delegation_id": identifier,
                            "content": (turn.result or "The earlier request is still running.")[
                                :1200
                            ],
                        },
                    )
                else:
                    await self.request_delegation(upstream, identifier)
            elif kind == "error":
                raise AppError("OpenAI Live stopped the session.", 502)
        return None

    async def run(self, model: str, key: str) -> int | None:
        try:
            return await self.stream(model, key)
        finally:
            # Local request work may finish after the chargeable audio session ends.
            self.provider_ended_at = monotonic()
            self.ending = True
            await self.drain_backend()
            if self.app is not None:
                with suppress(AppError):
                    pending = self.record_exchange()
                    if pending:
                        await self.send("turn_result", pending)
            await self.debug_event("Live session ended", {"reason": self.close_reason})

    async def stream(self, model: str, key: str) -> int | None:
        async with connect(
            LIVE_SOCKET,
            additional_headers={"Authorization": f"Bearer {key}"},
            proxy=None,
            open_timeout=5,
            close_timeout=1,
            max_size=512 * 1024,
            max_queue=8,
        ) as upstream:
            async with asyncio.timeout(8):
                self.provider_started_at = monotonic()
                await self.send_event(
                    upstream,
                    {
                        "type": "session.start",
                        "session": {
                            "model": model,
                            "instructions": (
                                self.app.store.settings()["live_prompt"]
                                if self.app
                                else LIVE_PROMPT
                            )
                            + LIVE_BACKEND_CONTRACT,
                            "store": False,
                            "input": self.app.journal.recent_context(self.thread_id, self.user)
                            if self.thread_id
                            else [],
                            "audio": {
                                "format": {"type": "audio/pcm", "rate": 24000},
                                "output": {"voice": "cedar"},
                            },
                            "delegation": {"type": "client", "acknowledgement_delay_ms": 800},
                        },
                    },
                )
                while True:
                    message = json.loads(await upstream.recv())
                    await self.debug_event("OpenAI Live event", message)
                    if message.get("type") == "session.started":
                        break
                    if message.get("type") in {"error", "session.closed"}:
                        usage = message.get("usage", {}).get("seconds")
                        if type(usage) is int and usage >= 0:
                            self.provider_seconds = usage
                        elif message.get("type") == "error":
                            self.provider_started_at = None
                        raise AppError(
                            "OpenAI could not start Live. Check the key and model permissions.",
                            502,
                        )
            self.last_activity = self.playback_until = monotonic()
            await self.send(
                "ready",
                {
                    "max_seconds": self.max_seconds,
                    "idle_seconds": self.idle_seconds,
                    "pause_ms": round(self.pause_seconds * 1000),
                },
            )
            closing = asyncio.Event()
            input_task = asyncio.create_task(self.receive_audio(upstream))
            output_task = asyncio.create_task(self.receive_provider(upstream, closing))
            idle_task = asyncio.create_task(self.idle())
            limit_task = asyncio.create_task(self.limit())
            budget_task = asyncio.create_task(self.budget())
            try:
                done, _ = await asyncio.wait(
                    {input_task, output_task, idle_task, limit_task, budget_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if output_task in done:
                    return output_task.result()
                if input_task in done:
                    input_task.result()
                self.close_reason = (
                    "stopped"
                    if input_task in done
                    else "idle"
                    if idle_task in done
                    else "budget"
                    if budget_task in done
                    else "session_limit"
                )
                self.ending = True
                input_task.cancel()
                await self.send(
                    "ending",
                    {
                        "reason": self.close_reason,
                        "backend_pending": bool(self.delegation and not self.delegation.done()),
                    },
                )
                closing.set()
                await self.debug_event(
                    "Live session ending",
                    {
                        "reason": self.close_reason,
                        "backend_pending": bool(self.delegation and not self.delegation.done()),
                    },
                )
                await self.send_event(upstream, {"type": "session.close"})
                try:
                    return await asyncio.wait_for(output_task, timeout=4)
                except TimeoutError:
                    return None
            finally:
                self.ending = True
                if sys.exc_info()[0] is not None:
                    self.close_reason = "interrupted"
                input_task.cancel()
                closing.set()
                tasks = [input_task, output_task, idle_task, limit_task, budget_task]
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)


async def run_live(session: LiveSession, model: str):
    app = session.app
    try:
        if model not in LIVE_MODELS:
            raise AppError("Enable a GPT-Live model in Models first.")
        if app.live_slot.locked():
            raise AppError("Only one Live voice session can run at a time.", 429)
        async with app.live_slot:
            key = app.store.read_key() or os.getenv("OPENAI_API_KEY")
            if not key:
                raise AppError("Add an OpenAI API key in Secrets first.")
            receipt = app.store.reserve(LIVE_RESERVATION, billing="voice-reserved")
            session.budget_receipts.append(receipt)
            seconds = None
            try:
                seconds = await session.run(model, key)
            finally:
                reported = session.provider_seconds if seconds is None else seconds
                elapsed = 0
                if session.provider_started_at is not None:
                    ended_at = session.provider_ended_at or monotonic()
                    elapsed = max(0, ceil(ended_at - session.provider_started_at))
                app.store.settle_voice_session(
                    session.budget_receipts, elapsed if reported is None else reported,
                    estimated=reported is None and session.provider_started_at is not None,
                )
                _LOGGER.info(
                    "Live billing: client=dashboard seconds=%d source=%s",
                    elapsed if reported is None else reported,
                    "reported" if reported is not None else "elapsed" if elapsed else "not-started",
                )
            messages = {
                "stopped": "Live ended by request.",
                "idle": f"Live ended after {session.idle_seconds} seconds of silence.",
                "session_limit": (
                    f"Live ended at the {session.max_seconds // 60}-minute call limit."
                ),
                "budget": "Live ended because the OpenAI spending cap was reached.",
                "provider": "The voice provider ended the Live session.",
                "interrupted": "The Live connection was interrupted.",
            }
            await session.send(
                "closed",
                {"reason": session.close_reason, "message": messages[session.close_reason]},
            )
    except AppError as error:
        await session.send("error", str(error))
    except OSError, TimeoutError, ValueError, WebSocketException, WebSocketDisconnect:
        await session.send(
            "error",
            "Live could not connect or was interrupted. Check the key and model permissions.",
        )
