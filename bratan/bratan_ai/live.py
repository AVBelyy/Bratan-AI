import asyncio
import base64
import json
import secrets
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from time import monotonic

from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from .assistant import DEEP_PHRASE, HomeTools, reply
from .errors import AppError

LIVE_SOCKET = "wss://api.openai.com/v1/live/sessions"
LIVE_MODELS = ("gpt-live-1.1", "gpt-live-1")
LIVE_SECONDS = 45
LIVE_RESERVATION = 55_000
PROTOCOL = "bratan-audio"
INSTRUCTIONS = (
    "You are Братан AI, a friendly assistant for this home. Speak briefly in the user's language. "
    "Listen while you speak and yield when the user wants to interrupt. Delegate any question "
    "about a specific home device, sensor, alias, or action to the backend. Wait for verified "
    "facts about the home and never invent them. An on/off proposal needs explicit confirmation "
    "in the dashboard. Never claim a device changed because a proposal was created."
)


@dataclass(frozen=True)
class LiveTicket:
    user: str
    model: str
    expires: float


class LiveTickets:
    def __init__(self):
        self.pending: dict[str, LiveTicket] = {}

    def issue(self, user: str, model: str) -> str:
        now = monotonic()
        self.pending = {key: value for key, value in self.pending.items() if value.expires > now}
        if len(self.pending) >= 20:
            raise AppError("Too many Live sessions are waiting to connect.", 429)
        key = secrets.token_urlsafe(24)
        self.pending[key] = LiveTicket(user, model, now + 25)
        return key

    def consume(self, key: str, user: str) -> LiveTicket | None:
        ticket = self.pending.get(key)
        if ticket is None or ticket.user != user:
            return None
        self.pending.pop(key)
        return ticket if ticket.expires > monotonic() else None


class LiveSession:
    def __init__(self, browser: WebSocket, app, user: str):
        self.browser = browser
        self.app = app
        self.user = user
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

    async def delegate(self, upstream, identifier: str, messages: list[dict]) -> None:
        try:
            if not messages or not messages[-1]["content"]:
                result = "I didn't catch which home device you meant. Please ask again."
            else:
                deep = bool(DEEP_PHRASE.match(messages[-1]["content"]))
                tools = HomeTools(self.app.home, self.app.store, self.user, reconsidering=deep)
                result = ""
                async with self.app.text_slots, asyncio.timeout(25):
                    async for _, value in reply(self.app.provider, tools, messages, deep):
                        result += value
                    if tools.proposal:
                        await self.send("review", self.app.reviews.add(tools.proposal))
            await upstream.send(json.dumps({
                "type": "session.commentary.append",
                "delegation_id": identifier,
                "content": result[:1200] or "Please clarify which home device you meant.",
            }))
        except (AppError, TimeoutError):
            await upstream.send(json.dumps({
                "type": "session.commentary.append",
                "delegation_id": identifier,
                "content": "The home lookup did not complete. Ask again or use dashboard chat.",
            }))
        except WebSocketException:
            return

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
                await self.browser.send_bytes(base64.b64decode(event["delta"], validate=True))
            elif kind == "session.input_transcript.delta":
                delta = event.get("delta", "")
                start, end = event.get("start_ms", 0), event.get("end_ms", 0)
                new_turn = self.latest_end is not None and start - self.latest_end > 1000
                if new_turn:
                    self.current = ""
                self.latest_end = end
                self.current = (self.current + delta)[-1200:]
                await self.send("input", {"text": delta, "new": new_turn})
            elif kind == "session.output_transcript.delta":
                await self.send("output", event.get("delta", ""))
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
            try:
                done, _ = await asyncio.wait(
                    {input_task, output_task}, timeout=LIVE_SECONDS,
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
                tasks = [input_task, output_task]
                if self.delegation:
                    tasks.append(self.delegation)
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
