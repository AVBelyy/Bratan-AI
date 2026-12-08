import asyncio
import base64
import json
import os
import secrets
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
from .journal import HOUSEHOLD

LIVE_SOCKET = "wss://api.openai.com/v1/live/sessions"
LIVE_MODELS = ("gpt-live-1.1", "gpt-live-1")
LIVE_SECONDS = 45
LIVE_RESERVATION = 55_000
PROTOCOL = "bratan-audio"
INSTRUCTIONS = (
    "You are Братан AI, a friendly assistant for this home. Speak briefly in the user's language. "
    "Listen while you speak and yield when the user wants to interrupt. Delegate any question "
    "about a specific home device, sensor, alias, or action to the backend. Wait for verified "
    "facts about the home and never invent them. Delegate requests to open, resume, or refer back "
    "to a previous conversation, and requests to remember something. An on/off proposal needs "
    "confirmation in the dashboard. Never claim a device changed because a proposal was created."
)


@dataclass(frozen=True)
class LiveTicket:
    user: str
    model: str
    expires: float
    thread_id: str | None = None


class LiveTickets:
    def __init__(self):
        self.pending: dict[str, LiveTicket] = {}

    def issue(self, user: str, model: str, thread_id: str | None = None) -> str:
        now = monotonic()
        self.pending = {key: value for key, value in self.pending.items() if value.expires > now}
        if len(self.pending) >= 20:
            raise AppError("Too many Live sessions are waiting to connect.", 429)
        key = secrets.token_urlsafe(24)
        self.pending[key] = LiveTicket(user, model, now + 25, thread_id)
        return key

    def consume(self, key: str, user: str) -> LiveTicket | None:
        ticket = self.pending.get(key)
        if ticket is None or ticket.user != user:
            return None
        self.pending.pop(key)
        return ticket if ticket.expires > monotonic() else None


class LiveSession:
    def __init__(self, browser, app, user: str, *, thread_id=None, satellite=False):
        self.browser = browser
        self.app = app
        self.user = user
        self.thread_id = thread_id
        self.satellite = satellite
        self.spoken = ""
        self.journaled = False
        self.last_activity = monotonic()
        self.history: deque[dict] = deque(maxlen=6)
        self.current = ""
        self.latest_end: int | None = None
        self.delegation: asyncio.Task | None = None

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
            await upstream.send(json.dumps({
                "type": "session.input_audio.append",
                "audio": base64.b64encode(audio).decode("ascii"),
            }))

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
            turn, _ = self.app.journal.start(self.thread_id, self.user, "live",
                                             self.current.strip(), uuid4().hex)
            self.app.journal.finish(turn, self.spoken.strip(), completed=True)
            self.journaled = True

    async def delegate(self, upstream, identifier: str, messages: list[dict]) -> None:
        turn_id = None
        result = ""
        complete = False
        try:
            if not messages or not messages[-1]["content"]:
                result = "I didn't catch which home device you meant. Please ask again."
            else:
                text = messages[-1]["content"]
                self.choose_thread(text)
                deep = bool(DEEP_PHRASE.match(text))
                tools = HomeTools(self.app.home, self.app.store, self.user, reconsidering=deep,
                                  knowledge=self.app.knowledge, request_text=text,
                                  allow_memory=self.thread_id is not None)
                async with self.app.text_slots, asyncio.timeout(25):
                    if self.thread_id:
                        turn_id, messages = self.app.journal.start(
                            self.thread_id, self.user, "live", text, uuid4().hex,
                        )
                        self.journaled = True
                    context = self.app.knowledge.for_turn(text, self.user)
                    if any(context.values()):
                        messages = [*messages, {"role": "developer", "content":
                                    "Scoped user context: " + json.dumps(context, ensure_ascii=False)}]
                    async for _, value in reply(self.app.provider, tools, messages, deep):
                        result += value
                    if tools.proposal:
                        await self.send("review", self.app.journal.add_review(tools.proposal, turn_id))
            await upstream.send(json.dumps({
                "type": "session.commentary.append",
                "delegation_id": identifier,
                "content": result[:1200] or "Please clarify which home device you meant.",
            }))
            complete = True
        except (AppError, TimeoutError) as error:
            with suppress(WebSocketException):
                await upstream.send(json.dumps({
                    "type": "session.commentary.append",
                    "delegation_id": identifier,
                    "content": str(error) if isinstance(error, AppError) else "The request timed out.",
                }))
        except WebSocketException:
            return
        finally:
            if turn_id is not None:
                self.app.journal.finish(turn_id, result, completed=complete)

    async def idle(self):
        while monotonic() - self.last_activity < 20:
            await asyncio.sleep(1)

    async def receive_provider(self, upstream, closing: asyncio.Event) -> int | None:
        async for raw in upstream:
            event = json.loads(raw)
            kind = event.get("type")
            if kind == "session.closed":
                seconds = event.get("usage", {}).get("seconds")
                return seconds if type(seconds) is int and seconds >= 0 else None
            if closing.is_set():
                continue
            if kind == "session.output_audio.delta":
                self.last_activity = monotonic()
                await self.browser.send_bytes(base64.b64decode(event["delta"], validate=True))
            elif kind == "session.input_transcript.delta":
                delta = event.get("delta", "")
                start, end = event.get("start_ms", 0), event.get("end_ms", 0)
                new_turn = self.latest_end is not None and start - self.latest_end > 1000
                if new_turn:
                    if self.delegation and not self.delegation.done():
                        self.delegation.cancel()
                        await asyncio.gather(self.delegation, return_exceptions=True)
                    self.delegation = None
                    with suppress(AppError):
                        self.record_exchange()
                    self.current = ""
                    self.spoken = ""
                    self.journaled = False
                    await self.send("interrupt")
                self.last_activity = monotonic()
                self.latest_end = end
                self.current = (self.current + delta)[-1200:]
                await self.send("input", {"text": delta, "new": new_turn})
            elif kind == "session.output_transcript.delta":
                delta = event.get("delta", "")
                self.spoken = (self.spoken + delta)[-6000:]
                await self.send("output", delta)
            elif kind == "session.delegation.created":
                identifier = event["delegation"]["id"]
                if self.delegation:
                    self.delegation.cancel()
                    await asyncio.gather(self.delegation, return_exceptions=True)
                user_text = self.current.strip()
                if user_text:
                    item = {"role": "user", "content": user_text}
                    if not self.history or self.history[-1] != item:
                        self.history.append(item)
                self.delegation = asyncio.create_task(
                    self.delegate(upstream, identifier, list(self.history))
                )
            elif kind == "error":
                raise AppError("OpenAI Live stopped the session.", 502)
        return None

    async def run(self, model: str, key: str) -> int | None:
        async with connect(
            LIVE_SOCKET, additional_headers={"Authorization": f"Bearer {key}"}, proxy=None,
            open_timeout=5, close_timeout=1, max_size=512 * 1024, max_queue=8,
        ) as upstream:
            async with asyncio.timeout(8):
                await upstream.send(json.dumps({
                    "type": "session.start",
                    "session": {
                        "model": model, "instructions": INSTRUCTIONS, "store": False,
                        "input": self.app.journal.recent_context(self.thread_id, self.user)
                        if self.thread_id else [],
                        "audio": {"format": {"type": "audio/pcm", "rate": 24000}},
                        "delegation": {"type": "client"},
                    },
                }))
                while True:
                    message = json.loads(await upstream.recv())
                    if message.get("type") == "session.started":
                        break
                    if message.get("type") in {"error", "session.closed"}:
                        raise AppError(
                            "OpenAI could not start Live. Check the key and model permissions.", 502,
                        )
            await self.send("ready", LIVE_SECONDS)
            closing = asyncio.Event()
            input_task = asyncio.create_task(self.receive_audio(upstream))
            output_task = asyncio.create_task(self.receive_provider(upstream, closing))
            idle_task = asyncio.create_task(self.idle())
            try:
                done, _ = await asyncio.wait(
                    {input_task, output_task, idle_task}, timeout=LIVE_SECONDS,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if output_task in done:
                    return output_task.result()
                if input_task in done:
                    input_task.result()
                closing.set()
                if self.delegation:
                    self.delegation.cancel()
                await upstream.send(json.dumps({"type": "session.close"}))
                try:
                    return await asyncio.wait_for(output_task, timeout=4)
                except TimeoutError:
                    return None
            finally:
                tasks = [input_task, output_task, idle_task]
                if self.delegation:
                    tasks.append(self.delegation)
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                if self.app is not None:
                    with suppress(AppError):
                        self.record_exchange()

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
            seconds = await session.run(model, key)
            if seconds is not None:
                app.store.settle_voice(receipt, seconds)
            await session.send("closed")
    except AppError as error:
        await session.send("error", str(error))
    except (OSError, TimeoutError, ValueError, WebSocketException, WebSocketDisconnect):
        await session.send("error", "Live could not connect or was interrupted. Check the key and model permissions.")
