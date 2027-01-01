"""What every route shares: the app's state, the Supervisor's address and request parsing."""

import asyncio
import json
import secrets
from dataclasses import dataclass, field
from time import monotonic

from starlette.requests import Request

from .costs import Costs
from .diagnostics import CallFailures
from .errors import AppError
from .history import ComputeWorker
from .home import HomeAssistant
from .inventory import Inventory
from .journal import Journal
from .knowledge import Knowledge
from .options import Options
from .promises import Promises
from .provider import OpenAIProvider
from .reminders import Reminders
from .satellite import Satellites
from .speech_providers import ProviderHealth
from .store import Store

SUPERVISOR_PEER = "172.30.32.2"  # Home Assistant ingress reaches the app from this address.


@dataclass(frozen=True)
class VoiceTicket:
    user: str
    thread_id: str
    debug: bool
    expires: float


class VoiceTickets:
    def __init__(self):
        self.pending: dict[str, VoiceTicket] = {}

    def issue(self, user, thread_id, *, debug=False):
        now = monotonic()
        self.pending = {key: ticket for key, ticket in self.pending.items() if ticket.expires > now}
        if len(self.pending) >= 20:
            raise AppError("Too many voice sessions are waiting to connect.", 429)
        key = secrets.token_urlsafe(24)
        self.pending[key] = VoiceTicket(user, thread_id, debug, now + 25)
        return key

    def consume(self, key, user):
        ticket = self.pending.get(key)
        if ticket is None or ticket.user != user:
            return None
        self.pending.pop(key)
        return ticket if ticket.expires > monotonic() else None


@dataclass
class Runtime:
    store: Store
    home: HomeAssistant
    provider: OpenAIProvider
    journal: Journal
    knowledge: Knowledge
    inventory: Inventory
    tickets: VoiceTickets
    demo: bool
    text_slots: asyncio.Semaphore
    voice_slot: asyncio.Lock
    satellites: Satellites
    reminders: Reminders | None = None
    promises: Promises | None = None
    costs: Costs | None = None
    options: Options = Options()
    history_worker: ComputeWorker = field(default_factory=ComputeWorker)
    speech_health: ProviderHealth = field(default_factory=ProviderHealth)
    call_failures: CallFailures = field(default_factory=CallFailures)
    # The last voice call's latest answer, which may still be finishing after the call.
    last_answer: asyncio.Task | None = None

    def warm(self) -> None:
        """Someone begins a request: open the connections that its answer needs."""
        if warm := getattr(self.provider, "warm", None):
            warm()


def runtime(request: Request) -> Runtime:
    return request.app.state.runtime


async def request_body(request: Request, maximum: int) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > maximum:
            raise AppError("The request is too large.", 413)
    return bytes(body)


async def json_body(request: Request, maximum: int = 16_000) -> dict:
    if request.headers.get("content-type", "").partition(";")[0] != "application/json":
        raise AppError("Expected a JSON request.", 415)
    try:
        value = json.loads(await request_body(request, maximum))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise AppError("The request contains invalid JSON.") from error
    if not isinstance(value, dict):
        raise AppError("Expected a JSON object.")
    return value


def packet(kind: str, value, **metadata) -> bytes:
    event = {"type": kind, "value": value, **metadata}
    return (json.dumps(event, ensure_ascii=False) + "\n").encode()
