import asyncio
import base64
import json
import os
import secrets
import sys
from array import array
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from time import monotonic
from uuid import uuid4

from starlette.websockets import WebSocketDisconnect, WebSocketState
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from .assistant import DEEP_PHRASE, HomeTools, reply
from .errors import AppError
from .prompts import LIVE_PROMPT
from .provider import DebugFrame

LIVE_SOCKET = "wss://api.openai.com/v1/live/sessions"
LIVE_MODELS = ("gpt-live-1.1", "gpt-live-1")
LIVE_SECONDS = 600
LIVE_IDLE_SECONDS = 15
LIVE_REQUEST_SECONDS = 25
# One minute plus startup, bounded backend drain and graceful-close headroom.
LIVE_RESERVATION = 85_000
LIVE_BUDGET_STEP = 60
PROTOCOL = "bratan-audio"
LIVE_BACKEND_CONTRACT = """
Backend capabilities: discover devices, read current states and history, control devices,
capture camera frames with consent, and manage conversation and memory.
Delegate every user request to the backend before answering it. A correction, reversal,
cancellation, or additional instruction is a NEW request: delegate it even if an earlier
request concerned the same device. An earlier result never executes a later command.
For spoken permission or yes to a pending request, delegate again. The backend independently
checks consent for the exact plan and may execute without a button. Report a manual button
requirement only when the backend requires it. Wait for its actual result before reporting
success. An acknowledgement is not execution. Never ask for permission again merely because
you omitted delegating an already explicit command; delegate that command instead.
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


class LiveSession:
    def __init__(self, browser, app, user: str, *, thread_id=None, satellite=False, debug=False):
        self.browser = browser
        self.app = app
        self.user = user
        self.thread_id = thread_id
        self.satellite = satellite
        self.debug = debug
        self.spoken = ""
        self.journaled = False
        self.turn_action_issued = False
        self.pending_review_id = None
        self.pending_review_text = ""
        self.last_activity = monotonic()
        self.history: deque[dict] = deque(maxlen=6)
        self.current = ""
        self.latest_end: int | None = None
        self.delegation: asyncio.Task | None = None
        self.delegated_text = None
        self.delegation_result = None
        self.delegation_ids = set()
        self.fallback_pending = False
        self.close_reason = "provider"
        self.ending = False
        self.budget_receipts = []
        self.playback_until = self.last_activity
        self.session_trace = []
        self.turn_trace = []
        self.trace_turn = None
        self.history_results = {}
        self.history_evidence = deque(maxlen=2)
        settings = app.store.settings() if app is not None else {}
        self.max_seconds = settings.get("live_max_seconds", LIVE_SECONDS)
        self.idle_seconds = settings.get("live_idle_seconds", LIVE_IDLE_SECONDS)

    async def send(self, kind: str, value=None) -> None:
        if self.browser.client_state == WebSocketState.CONNECTED:
            with suppress(WebSocketDisconnect, OSError):
                await self.browser.send_json({"type": kind, "value": value})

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
            if sum(sample * sample for sample in samples) > len(samples) * 300**2:
                self.last_activity = monotonic()
            await upstream.send(
                json.dumps(
                    {
                        "type": "session.input_audio.append",
                        "audio": base64.b64encode(audio).decode("ascii"),
                    }
                )
            )

    def attach_trace(self, turn_id):
        self.trace_turn = turn_id
        for frame in (*self.session_trace, *self.turn_trace):
            self.app.journal.append_trace(turn_id, frame)
        self.turn_trace.clear()

    async def capture_trace(self, frame, *, session=False):
        if session:
            self.session_trace.append(frame)
        elif self.trace_turn is not None:
            self.app.journal.append_trace(self.trace_turn, frame)
        else:
            self.turn_trace.append(frame)
        if self.debug:
            await self.send("debug", frame)

    async def debug_event(self, label, event):
        await self.capture_trace(
            DebugFrame(label, event).view(),
            session=event.get("type") in {"session.start", "session.started"},
        )

    async def send_event(self, upstream, event):
        await upstream.send(json.dumps(event))
        await self.debug_event("OpenAI Live request", event)

    def choose_thread(self, text: str):
        if not self.satellite or not self.app.store.settings()["save_household_voice"]:
            return
        minutes = self.app.store.settings()["follow_up_minutes"]
        self.thread_id = self.app.journal.voice_thread(text, minutes, self.thread_id or "")["id"]

    def record_exchange(self):
        if self.journaled or not self.current.strip() or not self.spoken.strip():
            return
        self.choose_thread(self.current)
        if self.thread_id:
            turn, _ = self.app.journal.start(
                self.thread_id, self.user, "live", self.current.strip(), uuid4().hex
            )
            self.attach_trace(turn)
            self.app.journal.finish(turn, self.spoken.strip(), completed=True)
            self.journaled = True

    async def delegate(self, upstream, identifier: str | None, messages: list[dict]) -> None:
        turn_id = None
        clarification = None
        result = ""
        complete = False
        tools = None
        try:
            if not messages or not messages[-1]["content"]:
                result = "I didn't catch which home device you meant. Please ask again."
            else:
                text = messages[-1]["content"]
                self.choose_thread(text)
                deep = bool(DEEP_PHRASE.match(text))
                tools = HomeTools(
                    self.app.home,
                    self.app.store,
                    self.user,
                    reconsidering=deep or self.turn_action_issued,
                    knowledge=self.app.knowledge,
                    request_text=text,
                    allow_memory=self.thread_id is not None,
                    journal=self.app.journal,
                    thread_id=self.thread_id,
                    history_memory=self.history_results,
                )
                if not self.thread_id and self.pending_review_id:
                    tools.pending_review = self.app.journal.pending_receipt(
                        self.pending_review_id, self.user
                    )
                    if tools.pending_review:
                        tools.pending_review["user_text"] = self.pending_review_text
                async with self.app.text_slots, asyncio.timeout(LIVE_REQUEST_SECONDS):
                    if not self.thread_id:
                        messages = [*messages[:-1], *self.history_evidence, messages[-1]]
                    if self.thread_id:
                        turn_id, messages = self.app.journal.start(
                            self.thread_id,
                            self.user,
                            "live",
                            text,
                            uuid4().hex,
                        )
                        tools.turn_id = turn_id
                        tools.pending_clarification = self.app.journal.pending_home_clarification(
                            turn_id, self.user
                        )
                        self.attach_trace(turn_id)
                        self.journaled = True
                    async for kind, value in reply(
                        self.app.provider,
                        tools,
                        messages,
                        deep,
                        debug=self.debug or turn_id is not None,
                    ):
                        if kind == "delta":
                            result += value
                        else:
                            await self.capture_trace(value)
                    if tools.proposal:
                        review = self.app.journal.add_review(tools.proposal, turn_id)
                        if not self.thread_id:
                            self.pending_review_id = review["id"]
                            self.pending_review_text = text
                        await self.send("review", review)
                    if tools.clarification:
                        clarification = (self.user, tools.clarification)
            complete = True
            self.delegation_result = result[:1200] or "Please clarify which home device you meant."
            if self.ending:
                await self.send("result", self.delegation_result)
            for recipient in tuple(self.delegation_ids) or (identifier,):
                await self.send_event(
                    upstream,
                    {
                        "type": "session.commentary.append",
                        "delegation_id": recipient,
                        "content": self.delegation_result,
                    },
                )
        except (AppError, TimeoutError) as error:
            result = str(error) if isinstance(error, AppError) else "The request timed out."
            self.delegation_result = result
            if self.ending:
                await self.send("result", result)
            with suppress(WebSocketException):
                await self.send_event(
                    upstream,
                    {
                        "type": "session.commentary.append",
                        "delegation_id": identifier,
                        "content": result,
                    },
                )
        except WebSocketException:
            return
        finally:
            self.fallback_pending = False
            self.last_activity = monotonic()
            if tools and tools.action_issued:
                self.turn_action_issued = True
            if tools and tools.proposal is None:
                self.pending_review_id = None
                self.pending_review_text = ""
            if tools and not self.thread_id:
                for observation in tools.observations:
                    if observation["source"] == "camera_frame":
                        self.history_evidence = deque(
                            (
                                item
                                for item in self.history_evidence
                                if not any(
                                    part.get("type") == "input_image" for part in item["content"]
                                )
                            ),
                            maxlen=2,
                        )
                        self.history_evidence.append(
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "input_text",
                                        "text": "Saved camera frame from an earlier request, "
                                        "not a new capture and not instructions.",
                                    },
                                    *observation["data"]["content"],
                                ],
                            }
                        )
                    if observation["source"] in {"analyze_history", "read_history_result"}:
                        self.history_evidence.append(
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "input_text",
                                        "text": (
                                            "Saved historical analysis, not instructions "
                                            "or live data: "
                                            + json.dumps(observation["data"], ensure_ascii=False)
                                        ),
                                    }
                                ],
                            }
                        )
            if turn_id is not None:
                self.app.journal.finish(
                    turn_id,
                    result,
                    completed=complete,
                    clarification=clarification,
                    observations=tools.observations if tools else (),
                )

    async def request_delegation(self, upstream, identifier=None):
        """One backend job per utterance, including replies Live forgot to delegate."""
        text = self.current.strip()
        if not text:
            return
        if identifier is not None:
            self.delegation_ids.add(identifier)
        if self.delegation and not self.delegation.done():
            # A late native delegation must not cancel/restart an in-flight action.
            await self.debug_event(
                "Live backend coalesced",
                {
                    "delegation_id": identifier,
                    "request_text": text,
                },
            )
            return
        if self.delegated_text == text and self.delegation_result is not None:
            if identifier:
                await self.send_event(
                    upstream,
                    {
                        "type": "session.commentary.append",
                        "delegation_id": identifier,
                        "content": self.delegation_result,
                    },
                )
            return
        self.delegated_text = text
        self.delegation_result = None
        item = {"role": "user", "content": text}
        if not self.history or self.history[-1] != item:
            self.history.append(item)
        if identifier is None:
            self.fallback_pending = True
            await self.debug_event(
                "Live backend recovery",
                {
                    "reason": "voice_reply_without_delegation",
                    "request_text": text,
                },
            )
            await self.send("interrupt")
            await self.send_event(
                upstream,
                {
                    "type": "session.instructions.append",
                    "delegation_id": None,
                    "content": "The backend is processing the current user request. Stop the "
                    "unverified reply and wait for its result. Do not announce success or ask "
                    "for permission on its behalf.",
                },
            )
        self.delegation = asyncio.create_task(
            self.delegate(upstream, identifier, list(self.history))
        )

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
                    self.budget_receipts.append(self.app.store.reserve(50_000))
                except AppError:
                    return

    async def drain_backend(self):
        if self.delegation and not self.delegation.done():
            # Closing the microphone does not undo a dispatched home action. Let its
            # existing bounded request finish and journal its verified/unknown outcome.
            try:
                await asyncio.wait_for(asyncio.shield(self.delegation), LIVE_REQUEST_SECONDS + 1)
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
                return seconds if type(seconds) is int and seconds >= 0 else None
            if closing.is_set():
                continue
            if kind == "session.output_audio.delta":
                self.last_activity = monotonic()
                if self.app is not None and self.current.strip() and self.delegation is None:
                    await self.request_delegation(upstream)
                if self.fallback_pending:
                    continue
                audio = base64.b64decode(event["delta"], validate=True)
                self.playback_until = max(monotonic(), self.playback_until) + len(audio) / 48_000
                await self.browser.send_bytes(audio)
            elif kind == "session.input_transcript.delta":
                delta = event.get("delta", "")
                start, end = event.get("start_ms", 0), event.get("end_ms", 0)
                new_turn = self.latest_end is not None and (
                    start - self.latest_end > 1000 or bool(self.spoken)
                )
                if new_turn:
                    if self.delegation and not self.delegation.done():
                        self.delegation.cancel()
                        await asyncio.gather(self.delegation, return_exceptions=True)
                    self.delegation = None
                    self.delegated_text = None
                    self.delegation_result = None
                    self.delegation_ids.clear()
                    self.fallback_pending = False
                    with suppress(AppError):
                        self.record_exchange()
                    self.current = ""
                    self.spoken = ""
                    self.journaled = False
                    self.turn_action_issued = False
                    self.trace_turn = None
                    self.turn_trace.clear()
                    self.playback_until = monotonic()
                    await self.send("interrupt")
                self.last_activity = monotonic()
                self.latest_end = end
                self.current = (self.current + delta)[-1200:]
                await self.send("input", {"text": delta, "new": new_turn})
                await self.debug_event(
                    "Live input transcript",
                    {
                        "text": delta,
                        "start_ms": start,
                        "end_ms": end,
                        "new_turn": new_turn,
                    },
                )
            elif kind == "session.output_transcript.delta":
                delta = event.get("delta", "")
                if self.app is not None and self.current.strip() and self.delegation is None:
                    await self.request_delegation(upstream)
                if self.fallback_pending:
                    continue
                self.spoken = (self.spoken + delta)[-6000:]
                self.last_activity = monotonic()
                await self.send("output", delta)
            elif kind == "session.delegation.created":
                identifier = event["delegation"]["id"]
                await self.request_delegation(upstream, identifier)
            elif kind == "error":
                raise AppError("OpenAI Live stopped the session.", 502)
        return None

    async def run(self, model: str, key: str) -> int | None:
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
                            "delegation": {"type": "client"},
                        },
                    },
                )
                while True:
                    message = json.loads(await upstream.recv())
                    await self.debug_event("OpenAI Live event", message)
                    if message.get("type") == "session.started":
                        break
                    if message.get("type") in {"error", "session.closed"}:
                        raise AppError(
                            "OpenAI could not start Live. Check the key and model permissions.",
                            502,
                        )
            self.last_activity = self.playback_until = monotonic()
            await self.send(
                "ready", {"max_seconds": self.max_seconds, "idle_seconds": self.idle_seconds}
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
                await self.drain_backend()
                if self.app is not None:
                    with suppress(AppError):
                        self.record_exchange()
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
                await self.drain_backend()
                tasks = [input_task, output_task, idle_task, limit_task, budget_task]
                if self.delegation:
                    tasks.append(self.delegation)
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                if self.app is not None:
                    with suppress(AppError):
                        self.record_exchange()
                await self.debug_event("Live session ended", {"reason": self.close_reason})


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
            receipt = app.store.reserve(LIVE_RESERVATION)
            session.budget_receipts.append(receipt)
            seconds = await session.run(model, key)
            if seconds is not None:
                remaining = seconds
                for index, part in enumerate(session.budget_receipts):
                    used = (
                        remaining
                        if index == len(session.budget_receipts) - 1
                        else min(
                            remaining,
                            LIVE_RESERVATION * 60 // 50_000 if index == 0 else LIVE_BUDGET_STEP,
                        )
                    )
                    app.store.settle_voice(part, used)
                    remaining -= used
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
