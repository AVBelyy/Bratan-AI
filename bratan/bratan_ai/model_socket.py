"""A standing WebSocket to OpenAI's Responses API for the agent's requests.

Nearly all of a request is its start: the tools, instructions, home catalog and memories. The first
request with a start goes whole, and the connection then gives OpenAI that start, without asking
for an answer. The next ones continue it, each in a lane of its own, with only what follows: 8 KB
instead of 100, at the same price. OpenAI holds the start in the connection's memory, until the
connection closes.

The connection opens when someone begins to speak or to write, or with a request, and closes after
some quiet minutes. No request waits for it: one that it cannot take, or that gets no answer there,
goes over HTTP.
"""

import asyncio
import json
import logging
from contextlib import suppress
from contextvars import Context
from copy import deepcopy
from time import monotonic

from websockets.asyncio.client import connect

from .connections import tls
from .diagnostics import diagnostic_token
from .prompt_cache import cached_items

LOGGER = logging.getLogger("uvicorn.error").getChild("model")
SOCKET = "wss://api.openai.com/v1/responses"
# The first event of a response that OpenAI accepted: what it said of it, for the round's timing.
RESPONSE_HEADERS = "bratan.response_headers"
START = "start"  # The lane that holds the start. A lane keeps only its latest response.
LANES = [f"request-{number}" for number in range(8)]  # OpenAI runs up to 16 responses at once.
ENDS = {"response.completed", "response.incomplete", "response.failed", "error"}
QUIET_SECONDS = 10 * 60
LIFE_SECONDS = 55 * 60  # OpenAI ends a connection after an hour.
CHECK_SECONDS = 30
RETRY_SECONDS = 60
# OpenAI accepts a request in about 0.3 s. One that it has not by then goes over HTTP.
ACCEPT_SECONDS = 1.5
EVENT_SECONDS = 18  # As long as a response over HTTP may pause.


class Unanswered(Exception):
    """Nothing of the answer came over the connection, so the request can be sent again."""


def failure(event: dict) -> str:
    """The code of an error or of a failed response."""
    error = event.get("error") or (event.get("response") or {}).get("error") or {}
    return diagnostic_token(error.get("code")) or diagnostic_token(error.get("type")) or "unknown"


class Lane:
    """One request's events, as event_stream.EventStream gives those of a response over HTTP.
    A response on the connection cannot be stopped: OpenAI finishes it even if nobody reads on."""

    def __init__(self, connection, heard):
        self.connection = connection
        self.heard = heard  # Gets every event too, and None if the connection ends first.
        self.events = asyncio.Queue()
        self.accepted = self.begun = False

    def put(self, event: dict | None):
        self.events.put_nowait(event)
        self.heard(event)

    async def next(self) -> dict | None:
        event, reason = None, "timeout"
        with suppress(TimeoutError):
            async with asyncio.timeout(EVENT_SECONDS if self.accepted else ACCEPT_SECONDS):
                event, reason = await self.events.get(), "closed"
        if event is None or event["type"] in ("error", "response.failed"):
            self.connection.retire()
            if not self.begun:
                raise Unanswered(failure(event) if event else reason)
            return event
        self.accepted = True
        if event["type"] == "response.created":
            return {"type": RESPONSE_HEADERS, "meta": {
                "transport": "websocket", "headers_at": monotonic(),
                "request_id": diagnostic_token(event["response"].get("id"))}}
        if event["type"] != "response.in_progress":
            self.begun = True
        return event


class ModelSocket:
    def __init__(self):
        self.task: asyncio.Task | None = None  # Opens the connection and reads it to its end.
        self.key = None  # The API key it was opened with.
        self.outbox: asyncio.Queue | None = None  # Messages to send, while it is open.
        self.start: dict | None = None  # The message that gives the latest request's start.
        self.giving = 0  # How many of those messages are under way.
        self.root = None  # The id under which OpenAI holds the start, once it does.
        self.lanes: dict[str, Lane] = {}  # The requests under way.
        self.used = self.until = self.retry_at = 0.0

    def open(self, key: str) -> None:
        """Have the connection ready for a request that may come soon."""
        self.used = monotonic()
        if self.task is not None and not self.task.done():
            if key != self.key:
                self.retire()
        elif self.used >= self.retry_at:
            self.key = key
            # A fresh context: neither its log lines nor its charges belong to a conversation.
            self.task = asyncio.create_task(self.run(key), context=Context())

    def request(self, key: str, body: dict, heard) -> Lane | None:
        """The events of a request, which `heard` gets too, to the end. It continues its start if
        OpenAI holds that, else it goes whole. None: it goes over HTTP, for no connection is open
        or none of its lanes is free."""
        self.open(key)
        message = {"type": "response.create",
                   **{name: value for name, value in body.items() if name != "stream"}}
        count, lane = cached_items(body), None
        start = {**message, "stream_id": START, "generate": False, "input": body["input"][:count]}
        new = count and (self.start is None or any(self.start[part] != start[part]
                                                   for part in ("model", "tools", "input")))
        if new:
            self.start, self.root = deepcopy(start), None
        name = next((name for name in LANES if name not in self.lanes), None)
        ready = self.outbox is not None and monotonic() < self.until
        if ready and name is not None:
            if count and self.root is not None:
                message |= {"previous_response_id": self.root, "input": body["input"][count:]}
            lane = self.lanes[name] = Lane(self, heard)
            self.outbox.put_nowait(json.dumps({**message, "stream_id": name}))
        if new and ready:
            self.give_start()  # For the next one. This one goes first and does not wait for it.
        return lane

    def give_start(self) -> None:
        """OpenAI's usage and cost reports count nothing for this message (December 2026)."""
        self.giving += 1
        self.outbox.put_nowait(json.dumps(self.start))

    def retire(self) -> None:
        """Take no more requests: the connection closes after those under way."""
        self.until = 0.0
        self.retry_at = monotonic() + RETRY_SECONDS

    async def run(self, key: str) -> None:
        started, writer = monotonic(), None
        try:
            async with connect(
                SOCKET, additional_headers={"Authorization": f"Bearer {key}"}, proxy=None,
                open_timeout=5, close_timeout=1, max_size=4 * 1024 * 1024, ssl=tls(SOCKET),
            ) as socket:
                LOGGER.info("model event=socket_opened ms=%d", (monotonic() - started) * 1000)
                self.until, self.outbox = monotonic() + LIFE_SECONDS, asyncio.Queue()
                if self.start is not None:
                    self.give_start()
                writer = asyncio.create_task(self.write(socket, self.outbox))
                while self.lanes or monotonic() < min(self.until, self.used + QUIET_SECONDS):
                    try:
                        async with asyncio.timeout(CHECK_SECONDS):
                            raw = await socket.recv()
                    except TimeoutError:
                        if self.lanes and monotonic() - self.used > EVENT_SECONDS:
                            # Whoever asked has given up. While it stays, no other can open.
                            raise ConnectionError("silent") from None
                    else:
                        self.take(json.loads(raw))
                self.until = 0.0  # It takes no request while it closes.
            LOGGER.info("model event=socket_closed seconds=%d", monotonic() - started)
        except Exception as error:  # noqa: BLE001 - whatever ended it, requests go over HTTP
            self.retire()
            LOGGER.warning("model event=socket_failed error=%s code=%s seconds=%d",
                           type(error).__name__, diagnostic_token(str(error)),
                           monotonic() - started)
        finally:
            self.outbox, self.root, self.giving = None, None, 0
            lanes, self.lanes = self.lanes, {}
            for lane in lanes.values():
                lane.put(None)
            if writer is not None:
                writer.cancel()
                await asyncio.gather(writer, return_exceptions=True)

    @staticmethod
    async def write(socket, outbox: asyncio.Queue) -> None:
        while True:
            await socket.send(await outbox.get())

    def take(self, event: dict) -> None:
        name, kind = event.get("stream_id"), event["type"]
        if name in self.lanes:
            (self.lanes.pop(name) if kind in ENDS else self.lanes[name]).put(event)
        elif name == START and kind == "response.completed":
            self.giving -= 1
            if not self.giving:  # Else a later start is under way in its place.
                self.root = event["response"]["id"]
                LOGGER.info("model event=socket_ready")
        elif name == START and kind in ENDS:
            # The answers under way do not need it. Nor does the next connection get it again: a
            # model that knows no cache marks refuses each start that has them.
            LOGGER.warning("model event=start_refused code=%s", failure(event))
            self.start = None
            self.retire()
        elif kind in ENDS:  # OpenAI speaks of the connection itself, such as its age.
            raise ConnectionError(failure(event))

    async def close(self) -> None:
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
