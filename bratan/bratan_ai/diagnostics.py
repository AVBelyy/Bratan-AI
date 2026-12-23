"""Timings and socket statistics for the logs and traces: where a provider connection spends its
time, what TCP saw when it failed, how late the event loop runs, and which calls speech failed.
None of it holds audio, text or credentials."""

import asyncio
import re
import socket
import struct
import sys
import threading
import time
from collections import Counter, deque
from functools import partial
from time import monotonic
from urllib.parse import urlsplit

from websockets.asyncio.client import ClientConnection

TCP_INFO = getattr(socket, "TCP_INFO", None)  # Linux only; elsewhere no statistics are read.
TCP_INFO_BYTES = 104  # struct tcp_info up to tcpi_total_retrans.
TCP_STATES = {1: "established", 2: "syn_sent"}


def diagnostic_token(value):
    """Only short protocol identifiers/codes, never headers, messages or content verbatim."""
    return (value if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.:-]{1,100}", value)
            and not value.startswith(("sk-", "Bearer")) else None)


def tcp_fields(raw: bytes) -> dict:
    """Round-trip time and retransmissions from Linux's struct tcp_info."""
    if len(raw) < TCP_INFO_BYTES:
        return {}
    state = raw[0]
    values = struct.unpack_from("=24I", raw, 8)
    return {
        "tcp_state": TCP_STATES.get(state, state),
        "tcp_rtt_ms": round(values[15] / 1000, 1), "tcp_rttvar_ms": round(values[16] / 1000, 1),
        "tcp_rto_ms": values[0] // 1000, "tcp_retrans": values[23], "tcp_lost": values[6],
        "tcp_unacked": values[4], "tcp_idle_ms": values[11],
    }


def tcp_stats(sock) -> dict:
    """What the kernel knows about a TCP socket's connection, or nothing if it is closed."""
    if sock is None or TCP_INFO is None:
        return {}
    try:
        if sock.fileno() < 0:
            return {}
        return tcp_fields(sock.getsockopt(socket.IPPROTO_TCP, TCP_INFO, TCP_INFO_BYTES))
    except (OSError, ValueError, AttributeError):
        return {}


def connection_stats(connection) -> dict:
    """tcp_stats of an open WebSocket connection's socket."""
    transport = getattr(connection, "transport", None)
    return tcp_stats(transport.get_extra_info("socket")) if transport is not None else {}


class StagedConnection(ClientConnection):
    """Observe the existing transport and upgrade without another DNS lookup or connection."""

    def __init__(self, *args, observe, **kwargs):
        super().__init__(*args, **kwargs)
        self.observe = observe

    def connection_made(self, transport):
        super().connection_made(transport)
        # For wss://, asyncio calls this only after TCP and TLS have succeeded.
        self.observe("transport_ready")

    def process_event(self, event):
        handshake = self.response is None
        super().process_event(event)
        if handshake:
            headers = self.response.headers

            def header(name):
                values = headers.get_all(name)
                return diagnostic_token(values[0]) if len(values) == 1 else None

            ids = {"request_id": header("x-request-id"), "edge_id": header("cf-ray")}
            self.observe("upgrade_response", status=self.response.status_code,
                         **{name: value for name, value in ids.items() if value})


class ConnectStages:
    """The steps of opening a provider's WebSocket, marked as each ends: the DNS lookup, the TCP
    connection, TLS, the HTTP upgrade, then the provider's first message. A failure names the
    step it stopped in, with what TCP saw then."""

    NEXT = {"dns": "tcp", "tcp": "tls", "transport_ready": "upgrade",
            "upgrade_response": "session"}

    def __init__(self, mark, prefix):
        self.mark, self.prefix = mark, prefix
        self.started = monotonic()
        self.stage = "dns"
        self.sock = None
        self.given_up = {}  # A TCP connection's statistics when it was given up.

    def ms(self) -> int:
        return round((monotonic() - self.started) * 1000)

    def observe(self, event, **fields):
        # A refused upgrade stops in the upgrade; an accepted one waits for the provider.
        refused = event == "upgrade_response" and fields.get("status") != 101
        self.stage = "upgrade" if refused else self.NEXT.get(event, self.stage)
        self.mark(f"{self.prefix}_{event}", connect_ms=self.ms(), **fields)

    def options(self) -> dict:
        """connect() options that observe the TLS and upgrade steps on the dialed socket."""
        return {"sock": self.sock,
                "create_connection": partial(StagedConnection, observe=self.observe)}

    async def dial(self, url: str):
        """A TCP connection to url's host, for connect(sock=...). Addresses are tried in the
        order DNS gives them, as asyncio's own connect does."""
        parts = urlsplit(url)
        port = parts.port or (443 if parts.scheme in ("wss", "https") else 80)
        loop = asyncio.get_running_loop()
        addresses = await loop.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)
        self.observe("dns", addresses=len(addresses))
        failure = None
        for family, kind, proto, _, address in addresses:
            sock = socket.socket(family, kind, proto)
            try:
                sock.setblocking(False)
                await loop.sock_connect(sock, address)
            except BaseException as error:
                self.given_up = tcp_stats(sock)  # A SYN without an answer shows as retransmits.
                sock.close()
                if not isinstance(error, OSError):
                    raise
                failure = error
                continue
            self.sock, self.given_up = sock, {}
            self.observe("tcp", family=6 if family == socket.AF_INET6 else 4)
            return sock
        raise failure or OSError(f"No address for {parts.hostname}.")

    def failed(self) -> dict:
        """Fields for a failed connection's line: the step it stopped in and TCP's view."""
        return {"stage": self.stage, **(self.given_up or tcp_stats(self.sock))}


def running(frame) -> str:
    """The innermost function of Bratan on a thread's stack, or without one the innermost."""
    stack = []
    while frame is not None:
        stack.append((frame.f_globals.get("__name__", ""), frame.f_code.co_qualname))
        frame = frame.f_back
    module, function = next((item for item in stack if item[0].startswith(__package__)), stack[0])
    return f"{module.removeprefix(__package__ + '.')}.{function}"


class LoopLag:
    """How late the event loop runs a short timer while a call is open, and the function that
    held it up the longest. A busy loop or a starved CPU delays every socket read and timer by as
    much, whatever the network does."""

    INTERVAL = 0.05

    def __init__(self):
        self.peak = 0.0
        self.held = 0.0, None  # The longest delay that the watching thread saw, and its function.
        self.beat = 0.0  # When the timer last ran.
        self.task = None
        self.stopped = threading.Event()

    def start(self):
        self.beat = monotonic()
        self.task = asyncio.create_task(self.sample())
        threading.Thread(target=self.watch, args=(threading.get_ident(),), daemon=True).start()

    async def sample(self):
        while True:
            await asyncio.sleep(self.INTERVAL)
            now = monotonic()
            self.peak = max(self.peak, now - self.beat - self.INTERVAL)
            self.beat = now

    def watch(self, loop_thread):
        """While the timer is late, note what the loop's thread runs. A delay of 0.15 s or more
        is always seen, a shorter one sometimes."""
        beat, seen = None, Counter()
        while not self.stopped.wait(self.INTERVAL):
            if self.beat != beat:
                beat, seen = self.beat, Counter()
            late = monotonic() - beat - self.INTERVAL
            frame = sys._current_frames().get(loop_thread) if late >= self.INTERVAL else None
            if frame is not None:
                seen[running(frame)] += 1
                if late > self.held[0]:
                    self.held = late, seen.most_common(1)[0][0]

    def take(self) -> dict:
        """The largest lag since the last take, as log fields."""
        peak, self.peak = self.peak, 0.0
        (_, function), self.held = self.held, (0.0, None)
        lag = {"loop_lag_ms": round(peak * 1000)}
        return {**lag, "loop_lag_in": function} if function else lag

    async def stop(self):
        self.stopped.set()
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None


class CallFailures:
    """The latest voice turns that speech recognition or reply speech left without an answer,
    by route, for Settings. Kept in memory for a day."""

    KEEP = 5
    SECONDS = 24 * 3600

    def __init__(self):
        self.entries: dict[str, deque] = {}

    def add(self, route, *, call_id, side, reason, summary):
        self.entries.setdefault(route, deque(maxlen=self.KEEP)).appendleft({
            "at": time.time(), "call_id": call_id, "side": side, "reason": reason,
            "summary": summary,
        })

    def view(self) -> dict:
        cutoff = time.time() - self.SECONDS
        return {route: [entry for entry in entries if entry["at"] > cutoff]
                for route, entries in self.entries.items()
                if any(entry["at"] > cutoff for entry in entries)}
