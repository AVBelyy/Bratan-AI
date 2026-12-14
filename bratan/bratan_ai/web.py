import asyncio
import base64
import hashlib
import io
import json
import logging
import math
import os
import re
import secrets
import sqlite3
import struct
import wave
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass, replace
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from time import monotonic
from urllib.parse import parse_qs

from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from .assistant import DemoProvider, HomeTools, capture_camera_frame, change_batch, reply
from .discovery import control_domain
from .errors import AppError
from .home import Entity, HomeAssistant
from .inventory import Inventory
from .journal import HOUSEHOLD, TRACE_RETENTION, Journal, retention_period, utcnow
from .knowledge import Knowledge
from .provider import EFFORTS, OpenAIProvider, tool_definitions
from .reminders import AFTER_SPEAKER, PARTS_OF_DAY, URGENCIES, Courier, Reminders
from .satellite import Satellites, satellite_listener
from .speech import check_voice
from .store import Store
from .streaming import check_languages
from .vault import Vault
from .voice_session import VoiceSession

STATIC = Path(__file__).with_name("static")
SUPERVISOR_PEER = "172.30.32.2"
LOGGER = logging.getLogger(__name__)
MAX_AUDIO = 2 * 1024 * 1024
MAX_MESSAGES = 9
VOICE_PROTOCOL = "bratan-voice"
LANGUAGE_CODE = re.compile(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})*")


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
    audio_slot: asyncio.Lock
    voice_slot: asyncio.Lock
    satellites: Satellites
    reply_voice_id: str = ""
    reply_voice_prompt: str = ""
    reply_voice_key: str = ""
    reminders: Reminders | None = None


class DemoHome:
    def __init__(self):
        self.temperature = Entity("sensor.example_temperature", "demo-1",
                                  "Example temperature", "22.5", "°C")
        self.lamp = Entity("light.example_lamp", "demo-2", "Example lamp", "off",
                           actions=(("on", "turn_on"), ("off", "turn_off")))

    async def catalog(self):
        return [self.temperature, self.lamp]

    async def local_pipelines(self):
        return [{"id": "demo", "name": "Synthetic speech fixture", "language": "en"}]

    async def speech(self, pipeline, stage, value, rate=16000):
        return "What is the temperature?"

    async def speech_audio(self, pipeline, text):
        audio = io.BytesIO()
        with wave.open(audio, "wb") as output:
            output.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
            samples = (int(2000 * math.sin(index * math.tau * 440 / 16000))
                       for index in range(3200))
            output.writeframes(struct.pack("<3200h", *samples))
        return audio.getvalue(), "audio/wav"

    async def change(self, entity, desired, is_allowed):
        if not is_allowed():
            raise AppError("Write access to this device was revoked.", 403)
        if self.lamp.state == desired:
            return {"outcome": "already_set", "state": desired}
        self.lamp = replace(self.lamp, state=desired)
        return {"outcome": "verified", "state": desired}


def runtime(request: Request) -> Runtime:
    return request.app.state.runtime


class IngressGuard:
    def __init__(self, app, demo: bool, assets: dict[str, str] | None = None):
        self.app = app
        self.demo = demo
        self.assets = assets or {}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        peer = (scope.get("client") or ("",))[0]
        headers = Headers(scope=scope)
        if self.demo:
            trusted = peer in {"127.0.0.1", "::1"}
            user = "local-demo-user"
        else:
            trusted = peer == SUPERVISOR_PEER
            user = headers.get("x-remote-user-id")

        if not trusted or not user:
            response = JSONResponse({"error": "Use Home Assistant ingress to open Братан AI."}, 403)
        elif scope["method"] not in {"GET", "HEAD"} and (
            headers.get("x-bratan-request") != "1"
            or headers.get("sec-fetch-site") == "cross-site"
        ):
            response = JSONResponse({"error": "Request origin rejected."}, 403)
        else:
            scope.setdefault("state", {})["user"] = user
            is_asset = scope["path"].startswith("/static/")
            if not self.demo and not is_asset:
                try:
                    verified = await scope["app"].state.runtime.home.is_admin(user)
                except AppError as error:
                    response = JSONResponse({"error": str(error)}, error.status)
                else:
                    response = None if verified else JSONResponse(
                        {"error": "A Home Assistant administrator is required."}, 403
                    )
            else:
                response = None

        # An asset requested with its current version never changes; other assets are checked
        # for changes on each use, and everything else is never stored.
        cache = b"no-store"
        if response is None and is_asset:
            version = parse_qs(scope.get("query_string", b"").decode("latin-1")).get("v", [""])[0]
            current = self.assets.get(scope["path"].removeprefix("/static/"))
            cache = (b"private, max-age=31536000, immutable" if version and version == current
                     else b"no-cache")

        async def send_headers(message):
            if message["type"] == "http.response.start":
                message["headers"].extend([
                    (b"cache-control", cache if message["status"] in {200, 304} else b"no-store"),
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"),
                    (
                        b"content-security-policy",
                        b"default-src 'self'; media-src 'self' blob:; "
                        b"base-uri 'none'; frame-ancestors 'self'; form-action 'none'",
                    ),
                ])
            await send(message)

        if response is None:
            await self.app(scope, receive, send_headers)
        else:
            await response(scope, receive, send_headers)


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


def parse_messages(raw) -> list[dict]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_MESSAGES:
        raise AppError("Enter a message or start a new chat.")
    items = []
    for item in raw:
        if not isinstance(item, dict):
            raise AppError("Invalid conversation.")
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            raise AppError("Invalid conversation.")
        content = content.strip()
        if not content or len(content) > 2000:
            raise AppError("Messages must contain 1 to 2,000 characters.")
        items.append({"role": role, "content": content})
    if items[-1]["role"] != "user":
        raise AppError("The last message must come from the user.")
    return items


def to_micro_dollars(value: object) -> int:
    if not isinstance(value, str) or not re.fullmatch(r"(?:[0-9]{1,4}|10000)(?:\.[0-9]{1,2})?", value):
        raise AppError("Enter a USD amount between 0 and 10,000 with up to two decimals.")
    amount = Decimal(value)
    if amount > 10_000:
        raise AppError("The spending caps are at most $10,000.")
    return int(amount * 1_000_000)


def packet(kind: str, value, **metadata) -> bytes:
    event = {"type": kind, "value": value, **metadata}
    return (json.dumps(event, ensure_ascii=False) + "\n").encode()


def versioned_page(static: Path) -> tuple[bytes, dict[str, str]]:
    """index.html with a content version on each asset it loads, and every asset's version."""
    versions = {
        path.relative_to(static).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        for path in sorted(static.rglob("*")) if path.is_file()
    }
    page = re.sub(
        r'(?<=")static/([^"?#]+)(?=")',
        lambda match: f"{match[0]}?v={versions[match[1]]}" if match[1] in versions else match[0],
        (static / "index.html").read_text(),
    )
    return page.encode(), versions


async def index(request: Request) -> Response:
    return Response(request.app.state.page, media_type="text/html")


async def overview(request: Request) -> Response:
    app = runtime(request)
    current = app.store.settings()
    return JSONResponse({
        "demo": app.demo, "model": current["model"],
        "efforts": EFFORTS, "settings": current,
        "has_key": bool(app.store.vault.envelope.exists() or app.store.vault.legacy.exists()
                        or os.getenv("OPENAI_API_KEY")),
        "usage": app.store.usage(),
    })


async def spending_history(request: Request) -> Response:
    return JSONResponse(runtime(request).store.spending_history())


def language_codes(value) -> list[str]:
    """The household's languages from the Voice settings: lowercase codes, in the given order."""
    message = "List languages as codes such as en, es or zh, separated by commas."
    if not isinstance(value, str) or len(value) > 200:
        raise AppError(message)
    codes = list(dict.fromkeys(code.lower() for code in re.split(r"[\s,;]+", value) if code))
    if len(codes) > 10 or not all(LANGUAGE_CODE.fullmatch(code) for code in codes):
        raise AppError(message)
    return codes


def stop_word_list(value) -> list[str]:
    """Stop words from the Voice settings, without repeats; each may have several words."""
    message = "List up to 10 stop words of at most 40 characters, separated by commas."
    if not isinstance(value, str) or len(value) > 500:
        raise AppError(message)
    words = {}
    for item in value.split(","):
        word = " ".join(item.split())
        if word:
            words.setdefault(word.casefold(), word)
    if len(words) > 10 or any(len(word) > 40 or not re.search(r"\w", word)
                              for word in words.values()):
        raise AppError(message)
    return list(words.values())


async def settings(request: Request) -> Response:
    app = runtime(request)
    body = await json_body(request, maximum=64_000)
    prior = app.store.settings()
    changed = {}
    if "pipeline" in body:
        pipeline = body["pipeline"]
        if not isinstance(pipeline, str) or len(pipeline) > 128:
            raise AppError("Select a valid local pipeline.")
        if pipeline and not any(pipeline == row["id"] for row in await app.home.local_pipelines()):
            raise AppError("Select an Assist pipeline that uses local Wyoming speech engines.")
        changed["pipeline"] = pipeline

    model_labels = {
        "model": "text",
        "live_stt_model": "live transcription",
        "upload_stt_model": "fallback transcription",
        "tts_model": "reply speech",
        "live_tts_model": "custom GPT-Live speech",
    }
    for name, label in model_labels.items():
        if name in body:
            model = body[name]
            if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,199}", model.strip()):
                raise AppError(f"Enter a valid {label} model ID.")
            changed[name] = model.strip()

    if "effort" in body:
        effort = body["effort"]
        if effort not in EFFORTS:
            raise AppError("Choose a supported reasoning effort.")
        changed["effort"] = effort

    for name, message in (
        ("save_household_voice", "Choose whether to save home speaker conversations."),
        ("parallel_tools", "Choose whether to enable parallel read tools."),
    ):
        if name in body:
            if type(body[name]) is not bool:
                raise AppError(message)
            changed[name] = int(body[name])

    for name, minimum, maximum, step, message in (
        ("live_pause_ms", 500, 15000, 1, "Choose a voice speech pause from 0.5 to 15 seconds."),
        ("live_idle_seconds", 5, 300, 1, "Choose a voice inactivity timeout from 5 to 300 seconds."),
        ("live_max_seconds", 60, 1800, 60, "Choose a voice call limit from 1 to 30 whole minutes."),
    ):
        if name in body:
            value = body[name]
            if type(value) is not int or not minimum <= value <= maximum or value % step:
                raise AppError(message)
            changed[name] = value

    for part in PARTS_OF_DAY:
        name = f"reminder_{part}"
        if name in body:
            value = body[name]
            if not isinstance(value, str) or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
                raise AppError("Choose reminder times as HH:MM.")
            changed[name] = value
    for name, choices, message in (
        ("reminder_urgency_limit", URGENCIES, "Choose quiet, normal or urgent."),
        ("reminder_after_speaker", AFTER_SPEAKER, "Choose quiet, normal or no push."),
    ):
        if name in body:
            if body[name] not in choices:
                raise AppError(message)
            changed[name] = body[name]

    if "languages" in body:
        languages = language_codes(body["languages"])
        if languages and languages != prior["languages"] and not app.demo:
            # An unsupported code would make every transcription fail, so OpenAI checks them.
            key = app.store.read_key() or os.getenv("OPENAI_API_KEY")
            if not key:
                raise AppError(
                    "Add an OpenAI API key in Settings → OpenAI before choosing languages.")
            if reason := await check_languages(key, languages):
                raise AppError(f"OpenAI speech recognition cannot use these languages: {reason}")
        changed["languages"] = ",".join(languages)
    if "stop_words" in body:
        changed["stop_words"] = ",".join(stop_word_list(body["stop_words"]))

    if "text_prompt" in body:
        prompt = body["text_prompt"]
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 6000:
            raise AppError("The system prompt must contain 1–6,000 characters.")
        changed["text_prompt"] = prompt

    for period in ("daily", "monthly"):
        if period in body:
            changed[period] = to_micro_dollars(body[period])

    if "reply_voice" in body or "tts_model" in changed:
        reply_voice = body.get("reply_voice", prior["reply_voice"])
        if not isinstance(reply_voice, str) or not re.fullmatch(r"[\w.-]{1,64}", reply_voice.strip()):
            raise AppError("Enter the name of an OpenAI voice for spoken replies.")
        reply_voice = reply_voice.strip().lower()
        tts_model = changed.get("tts_model", prior["tts_model"])
        if (reply_voice, tts_model) != (prior["reply_voice"], prior["tts_model"]) and not app.demo:
            key = app.store.read_key() or os.getenv("OPENAI_API_KEY")
            if key:
                if reason := await check_voice(key, reply_voice, model=tts_model):
                    raise AppError(f"OpenAI cannot speak replies with {tts_model} and voice “{reply_voice}”: {reason}")
            elif reply_voice != prior["reply_voice"]:
                raise AppError("Add an OpenAI API key in Settings → OpenAI before choosing a reply voice.")
            changed.update(reply_voice=reply_voice, tts_model=tts_model)
        else:
            if "reply_voice" in body:
                changed["reply_voice"] = reply_voice
    app.store.save_settings(**changed)
    return await overview(request)


async def api_key(request: Request) -> Response:
    app = runtime(request)
    if app.demo:
        raise AppError("The demo uses a fixture model and does not accept credentials.", 403)
    body = await json_body(request)
    if body.get("clear") is True:
        app.store.clear_key()
    elif isinstance(key := body.get("key"), str):
        app.store.replace_key(key.strip())
    else:
        raise AppError("Enter an OpenAI API key.")
    return JSONResponse({"has_key": bool(app.store.read_key() or os.getenv("OPENAI_API_KEY"))})


async def pipelines(request: Request) -> Response:
    return JSONResponse(await runtime(request).home.local_pipelines())


async def home_view(request: Request) -> Response:
    app = runtime(request)
    available = await app.home.catalog()
    grants = app.store.grants()
    return JSONResponse({
        "entities": [{**asdict(item), "writable": item.writable, "approved": item.identity in grants,
                      "supports_on_off": bool(control_domain(item) and {"on", "off"} <= dict(item.actions).keys())}
                     for item in available],
    })


async def grant(request: Request) -> Response:
    app = runtime(request)
    body = await json_body(request)
    identity = body.get("identity")
    enabled = body.get("enabled")
    if not isinstance(identity, str) or not isinstance(enabled, bool):
        raise AppError("Choose a device and grant state.")
    if enabled and not any(
        item.identity == identity and control_domain(item) and {"on", "off"} <= dict(item.actions).keys()
        for item in await app.home.catalog()
    ):
        raise AppError("Choose a registered entity with on/off actions.")
    app.store.save_grant(identity, enabled)
    return Response(status_code=204)


async def control_permissions(request: Request) -> Response:
    app = runtime(request)
    catalog = await app.home.catalog()
    types = {kind for entity in catalog if (kind := control_domain(entity))}
    if any(entity.domain == "camera" for entity in catalog):
        types.add("camera")
    if request.method == "POST":
        body = await json_body(request)
        if "default_target" in body:
            target, domain = body["default_target"], body.get("domain")
            if (not isinstance(domain, str) or domain not in types
                    or not isinstance(target, str) or len(target) > 150
                    or (target and not any(
                e.identity == target and control_domain(e) == domain for e in catalog
            ))):
                raise AppError("Choose a discovered device or group of the same type.")
            app.store.save_default_target(domain, target)
            return Response(status_code=204)
        domain, area, mode = (body.get(key) for key in ("domain", "area", "mode"))
        if (not isinstance(domain, str) or domain not in types or not isinstance(area, str) or len(area) > 120
                or mode not in ("inherit", "confirm", "consent", "allow", "block")
                or domain == "camera" and mode == "allow"):
            raise AppError("Choose a device type, room and permission.")
        if area and mode != "inherit" and not any(
            (e.area_id or e.area) == area for e in catalog
        ):
            raise AppError("Choose a discovered Home Assistant room.")
        app.store.save_control_permission(domain, area, mode)
        return Response(status_code=204)
    return JSONResponse({
        "rules": [{"domain": domain, "area": area, "mode": mode}
                  for (domain, area), mode in app.store.control_permissions().items()],
        "defaults": app.store.default_targets(),
        "types": sorted(types),
        "targets": [{"identity": e.identity, "domain": control_domain(e), "name": e.name, "area": e.area}
                    for e in catalog if control_domain(e)],
    })


async def review(request: Request) -> Response:
    if request.method == "GET":
        return JSONResponse(runtime(request).journal.household_reviews())
    app = runtime(request)
    body = await json_body(request)
    key = body.get("id")
    if not isinstance(key, str) or len(key) > 64 or not isinstance(body.get("confirm"), bool):
        raise AppError("Invalid review request.")
    receipt = app.journal.claim_review(key, request.state.user, body["confirm"])
    if not body["confirm"]:
        return JSONResponse({"outcome": "declined"})
    payload = json.loads(receipt["entity"])
    batch = payload.pop("_batch", ())
    question = payload.pop("_camera", None)
    power = payload.pop("_power", None)
    entity = Entity(**payload)
    try:
        if question:
            result = await review_camera(app, entity, Entity(**power) if power else None, question,
                                         turn_id=receipt["turn_id"], debug=body.get("debug") is True)
        elif batch:
            result = {"outcome": "batch", "changes": await change_batch(
                app.home, app.store, tuple((Entity(**data), target) for data, target in batch), confirmed=True,
            )}
        else:
            result = await app.home.change(
                entity, receipt["target"], lambda: entity.identity in app.store.grants(),
            )
    except AppError as error:
        app.journal.settle_review(key, {"outcome": "blocked", "reason": str(error)})
        raise
    except BaseException:
        app.journal.settle_review(key, {"outcome": "uncertain"})
        raise
    app.journal.settle_review(key, {name: value for name, value in result.items() if name != "debug"})
    return JSONResponse(result)


async def review_camera(app, camera, power, question, *, turn_id=None, debug=False):
    if not (app.store.read_key() or os.getenv("OPENAI_API_KEY")):
        raise AppError("Add an OpenAI API key in Settings → OpenAI first.")
    if app.text_slots.locked():
        raise AppError("The assistant is busy. Try the camera request again.", 429)
    try:
        async with app.text_slots, asyncio.timeout(32):
            frame = await capture_camera_frame(app.home, app.store, camera, power)
            return {"outcome": "camera", **await describe_frame(
                app, frame, question, debug=debug, turn_id=turn_id,
                camera={"name": camera.name, "entity_id": camera.id},
            )}
    except TimeoutError as error:
        raise AppError("Camera analysis timed out.", 504) from error


async def threads(request: Request) -> Response:
    app = runtime(request)
    actor = request.state.user
    if request.method == "GET":
        return JSONResponse(app.journal.list(actor, request.query_params.get("archived") == "1"))
    body = await json_body(request)
    return JSONResponse(app.journal.create(HOUSEHOLD if body.get("household") is True else actor))


async def thread_view(request: Request) -> Response:
    app = runtime(request)
    identifier = request.path_params["thread_id"]
    actor = request.state.user
    if request.method == "GET":
        before = request.query_params.get("before")
        if before is not None and (not before.isdigit() or len(before) > 15):
            raise AppError("Choose a valid page cursor.")
        return JSONResponse(app.journal.page(identifier, actor, int(before) if before else None))
    body = await json_body(request)
    app.journal.edit(identifier, actor, body.get("operation"))
    return Response(status_code=204)


async def thread_trace(request: Request) -> Response:
    return JSONResponse(runtime(request).journal.trace(
        request.path_params["thread_id"], request.path_params["turn_id"], request.state.user,
    ))


async def knowledge_view(request: Request) -> Response:
    app = runtime(request)
    data = app.knowledge.view(request.state.user)
    if any(row["entity_ref"] for row in data["memories"]):
        entities = {entity.identity: entity for entity in await app.home.catalog()}
        for row in data["memories"]:
            if row["entity_ref"]:
                entity = entities.get(row["entity_ref"])
                row["entity_name"] = entity.name if entity else "Unavailable entity"
    data["tools"] = tool_definitions()
    return JSONResponse(data)


async def memory(request: Request) -> Response:
    app = runtime(request)
    body = await json_body(request)
    actor = request.state.user
    if identifier := body.get("id"):
        app.knowledge.update(identifier, actor, body.get("operation"), body.get("text"))
    else:
        app.knowledge.save(body.get("text"), HOUSEHOLD, "requested")
    return Response(status_code=204)


async def tool_permission(request: Request) -> Response:
    app = runtime(request)
    body = await json_body(request)
    name, enabled = body.get("name"), body.get("enabled")
    if (not isinstance(name, str) or type(enabled) is not bool
            or name not in {item["name"] for item in tool_definitions()}):
        raise AppError("Choose a valid tool and enabled state.")
    app.knowledge.set_tool(name, enabled)
    return Response(status_code=204)


async def inventory_view(request: Request) -> Response:
    app = runtime(request)
    if request.method == "POST":
        body = await json_body(request)
        app.inventory.set_override(body.get("identity"), body)
        if not app.demo:
            app.home.publish_inventory()
        return Response(status_code=204)
    if request.query_params.get("format") == "toml":
        return FileResponse(app.inventory.export_path, filename="inventory.toml")
    return JSONResponse(app.inventory.view())




async def chat(request: Request) -> Response:
    app = runtime(request)
    body = await json_body(request, maximum=36_000)
    actor = request.state.user
    thread_id = body.get("thread_id")
    request_id = body.get("request_id")
    if thread_id is not None:
        if not isinstance(thread_id, str) or not isinstance(request_id, str) or len(request_id) > 64:
            raise AppError("Invalid conversation request.")
        if not isinstance(body.get("text"), str):
            raise AppError("Enter a message.")
        messages = parse_messages([{"role": "user", "content": body["text"]}])
    else:
        messages = parse_messages(body.get("messages"))
    text = messages[-1]["content"]
    tools = HomeTools(app.home, app.store, actor,
                      knowledge=app.knowledge, request_text=text, allow_memory=thread_id is not None,
                      journal=app.journal, thread_id=thread_id, admin_setup=True,
                      reminders=app.reminders)
    if app.text_slots.locked():
        raise AppError("The assistant is busy. Try again once a reply finishes.", 429)

    async def stream():
        answer = ""
        completed = False
        turn_id = None
        response_sent_at = None
        try:
            async with app.text_slots, asyncio.timeout(60):
                context = messages
                if thread_id:
                    channel = "local_voice" if body.get("channel") == "local_voice" else "text"
                    created = utcnow()
                    turn_id, context = app.journal.start(
                        thread_id, actor, channel, text, request_id, created=created,
                    )
                    tools.turn_id = turn_id
                    tools.pending_clarification = app.journal.pending_home_clarification(turn_id, actor)
                show_trace = body.get("debug") is True
                async for kind, value in reply(app.provider, tools, context,
                                               debug=show_trace or turn_id is not None):
                    if kind == "delta":
                        answer += value
                        if turn_id is not None and response_sent_at is None and value.strip():
                            response_sent_at = utcnow()
                            yield packet(
                                kind, value, created=created, response_sent_at=response_sent_at,
                            )
                            continue
                    elif kind == "debug" and turn_id is not None:
                        app.journal.append_trace(turn_id, value)
                    if kind != "debug" or show_trace:
                        yield packet(kind, value)
                if tools.proposal:
                    yield packet("review", app.journal.add_review(tools.proposal, turn_id))
                completed = True
                if turn_id is not None:
                    app.journal.finish(
                        turn_id, answer, completed=True,
                        clarification=(actor, tools.clarification) if tools.clarification else None,
                        observations=tools.observations, response_sent_at=response_sent_at,
                    )
                yield packet("done", {"turn_id": turn_id})
        except AppError as error:
            if turn_id is not None:
                app.journal.append_trace(turn_id, {"label": "Request error", "data": {"error": str(error)}})
            yield packet("error", str(error))
        except TimeoutError:
            yield packet("error", "The assistant timed out. You can send a shorter request.")
        except Exception as error:
            LOGGER.warning("Chat failed (%s)", type(error).__name__)
            yield packet("error", "The assistant could not complete the request.")
        finally:
            if turn_id is not None and not completed:
                app.journal.finish(
                    turn_id, answer, completed=False, observations=tools.observations,
                    response_sent_at=response_sent_at,
                )

    return StreamingResponse(
        stream(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"},
    )


def selected_pipeline(app: Runtime) -> str:
    pipeline = app.store.settings()["pipeline"]
    if not pipeline:
        raise AppError("Choose a local Assist speech pipeline in Settings.")
    return pipeline


async def transcribe(request: Request) -> Response:
    app = runtime(request)
    pipeline = selected_pipeline(app)
    try:
        rate = int(request.headers.get("x-bratan-sample-rate", "0"))
    except ValueError as error:
        raise AppError("Invalid microphone sample rate.") from error
    if not 8000 <= rate <= 96000:
        raise AppError("Unsupported microphone sample rate.")
    if request.headers.get("content-type") != "application/octet-stream":
        raise AppError("Expected raw mono PCM audio.", 415)
    audio = await request_body(request, MAX_AUDIO)
    if not rate // 5 <= len(audio) <= 26 * rate or len(audio) % 2:
        raise AppError("Record between 0.1 and 13 seconds of speech.")
    if app.audio_slot.locked():
        raise AppError("The speech engine is busy. Try again shortly.", 429)
    async with app.audio_slot:
        return JSONResponse({"text": await app.home.speech(pipeline, "stt", audio, rate)})


async def speak(request: Request) -> Response:
    app = runtime(request)
    pipeline = selected_pipeline(app)
    text = (await json_body(request)).get("text")
    if not isinstance(text, str) or not 1 <= len(text) <= 2000:
        raise AppError("Speech needs a response of 1 to 2,000 characters.")
    if app.audio_slot.locked():
        raise AppError("The speech engine is busy. Try again shortly.", 429)
    async with app.audio_slot:
        audio, mime = await app.home.speech_audio(pipeline, text)
        return Response(audio, media_type=mime)


async def describe_frame(app, frame, question, *, debug=False, turn_id=None, camera=None):
    image, mime = frame
    content = [
        {"type": "input_text", "text": question.strip()},
        {"type": "input_image", "detail": "low",
         "image_url": f"data:{mime};base64," + base64.b64encode(image).decode("ascii")},
    ]
    if turn_id is not None:
        app.journal.append_observation(turn_id, "camera_frame", {
            "result": {"camera": camera, "question": question.strip(), "historical_frame": True},
            "content": content[1:],
        })
    answer, trace = [], []
    async for item in app.provider.stream([{"role": "user", "content": content}], set(),
                                          debug=debug or turn_id is not None, definitions=[]):
        if isinstance(item, str):
            answer.append(item)
        elif hasattr(item, "view"):
            event = item.view()
            if turn_id is not None:
                app.journal.append_trace(turn_id, event)
            if debug:
                trace.append(event)
    return {"text": "".join(answer), **({"debug": trace} if debug else {})}


async def voice_ticket(request: Request) -> Response:
    app = runtime(request)
    if app.demo:
        raise AppError("The demo uses a local voice fixture.")
    if not (app.store.read_key() or os.getenv("OPENAI_API_KEY")):
        raise AppError("Add an OpenAI API key in Settings → OpenAI first.")
    body = await json_body(request)
    thread_id = body.get("thread_id")
    if not isinstance(thread_id, str):
        raise AppError("Choose a conversation first.")
    with app.store.connect() as db:
        app.journal.access(db, thread_id, request.state.user, active=True)
    ticket = app.tickets.issue(
        request.state.user, thread_id, debug=body.get("debug") is True,
    )
    return JSONResponse({"ticket": ticket})


async def voice_audio(socket: WebSocket) -> None:
    app = socket.app.state.runtime
    protocols = socket.scope.get("subprotocols", [])
    user = socket.headers.get("x-remote-user-id", "")
    if (app.demo or not socket.client or socket.client.host != SUPERVISOR_PEER or not user
            or len(protocols) != 2 or protocols[0] != VOICE_PROTOCOL
            or socket.headers.get("sec-fetch-site") == "cross-site"):
        await socket.close(code=1008)
        return
    ticket = app.tickets.consume(protocols[1], user)
    if ticket is None:
        await socket.close(code=1008)
        return
    try:
        verified = await app.home.is_admin(user)
        if verified:
            with app.store.connect() as db:
                app.journal.access(db, ticket.thread_id, user, active=True)
    except AppError:
        verified = False
    if not verified:
        await socket.close(code=1008)
        return

    await socket.accept(subprotocol=VOICE_PROTOCOL)
    session = VoiceSession(
        socket, app, user, thread_id=ticket.thread_id, debug=ticket.debug,
    )
    try:
        if app.voice_slot.locked():
            await session.send("error", "Another voice conversation is active.")
        else:
            async with app.voice_slot:
                await session.run()
    finally:
        if socket.application_state == socket.client_state == WebSocketState.CONNECTED:
            with suppress(OSError, WebSocketDisconnect):
                await socket.close()


async def satellites_view(request: Request) -> Response:
    app = runtime(request)
    satellites = app.satellites
    if request.method == "POST":
        body = await json_body(request)
        if "revoke" in body:
            await satellites.revoke(body["revoke"])
            return Response(status_code=204)
        entity_id = body.get("speaker_entity")
        if entity_id is None:
            return JSONResponse(satellites.pair(body.get("label")), status_code=201)
        if not satellites.enabled:
            raise AppError("Enable the satellite listener in the Home Assistant app options.")
        speaker = next((item for item in await app.home.voice_speakers()
                        if item["entity_id"] == entity_id), None)
        if speaker is None:
            raise AppError("Choose a discovered Home Assistant voice speaker.", 404)
        return JSONResponse(satellites.pair(speaker["name"][:80], speaker_entity=entity_id),
                            status_code=201)
    speakers = await app.home.voice_speakers() if satellites.enabled else []
    return JSONResponse({"enabled": satellites.enabled, "paired": satellites.paired(),
                         "speakers": speakers})


async def reminders_view(request: Request) -> Response:
    app = runtime(request)
    if app.reminders is None:
        if request.method == "POST":
            raise AppError("Reminders need Home Assistant; the demo has none.")
        return JSONResponse({"available": False, "upcoming": [], "recent": []})
    if request.method == "POST":
        body = await json_body(request)
        if body.get("operation") not in ("cancel", "done"):
            raise AppError("Choose cancel or done.")
        await app.reminders.update({"id": body.get("id"), "operation": body["operation"]},
                                   user=request.state.user)
        return Response(status_code=204)
    return JSONResponse({"available": True, **app.reminders.view()})


async def public_error(_: Request, error: AppError) -> Response:
    return JSONResponse({"error": str(error)}, error.status)


async def unexpected_error(_: Request, error: Exception) -> Response:
    LOGGER.warning("Request failed (%s)", type(error).__name__)
    return JSONResponse({"error": "The app could not complete the request."}, 500)


async def prune_traces(journal: Journal, retention: timedelta) -> None:
    """Expire debug frames now and every few hours; the conversation text is kept."""
    while True:
        try:
            frames, blobs = journal.prune_traces(retention)
            if frames or blobs:
                LOGGER.info("Expired %d debug frames and %d stored parts", frames, blobs)
        except sqlite3.Error as error:
            LOGGER.warning("Could not expire debug frames (%s)", type(error).__name__)
        await asyncio.sleep(6 * 3600)


def create_app(directory: Path, token: str = "", *, demo: bool = False,
               satellite_tls: tuple[Path, Path] | None = None,
               trace_ttl: str = TRACE_RETENTION,
               reply_voice_id: str = "", reply_voice_prompt: str = "",
               reply_voice_key_import: Path | None = None) -> Starlette:
    try:
        retention = retention_period(trace_ttl)
    except ValueError:
        LOGGER.warning("trace_ttl %r is not like 30d or 12h; keeping traces %s",
                       trace_ttl, TRACE_RETENTION)
        retention = retention_period(TRACE_RETENTION)

    @asynccontextmanager
    async def lifespan(app: Starlette):
        store = Store(directory)
        reply_voice_key = ""
        if reply_voice_id and not demo:
            speech_vault = Vault(directory / "reply-voice")
            try:
                if reply_voice_key_import is not None and reply_voice_key_import.is_file():
                    speech_vault.directory.mkdir(mode=0o700, exist_ok=True)
                    speech_vault.save(reply_voice_key_import.read_text().strip())
                    LOGGER.info("Imported the dedicated reply voice credential")
                reply_voice_key = speech_vault.read()
            except (AppError, OSError):
                LOGGER.warning("The dedicated reply voice credential could not be loaded")
        if demo and not store.settings()["pipeline"]:
            current = store.settings()
            store.save_settings("demo", current["daily"], current["monthly"])
            store.save_grant("demo-2", True)
        inventory = Inventory(store)
        home = DemoHome() if demo else HomeAssistant(token, inventory)
        if demo:
            inventory.update([{
                "identity": item.identity, "entity_id": item.id, "label": item.name,
                "area": "Demo room", "device": "Synthetic fixture", "model": "",
                "integration": "demo", "device_class": item.domain, "unit": item.unit,
                "enabled": True, "hidden": False,
            } for item in await home.catalog()])
        app.state.runtime = Runtime(
            store=store, home=home, provider=DemoProvider() if demo else OpenAIProvider(store),
            journal=Journal(store), knowledge=Knowledge(store), inventory=inventory,
            tickets=VoiceTickets(), demo=demo, text_slots=asyncio.Semaphore(2),
            audio_slot=asyncio.Lock(), voice_slot=asyncio.Lock(),
            satellites=Satellites(store, enabled=satellite_tls is not None and not demo),
            reply_voice_id=reply_voice_id, reply_voice_prompt=reply_voice_prompt,
            reply_voice_key=reply_voice_key,
        )
        watcher = None if demo else asyncio.create_task(home.watch())
        pruner = asyncio.create_task(prune_traces(app.state.runtime.journal, retention))
        courier = courier_task = None
        if not demo:
            runtime_state = app.state.runtime
            runtime_state.reminders = Reminders(store, home, runtime_state.satellites)
            courier = Courier(runtime_state)
            runtime_state.reminders.on_change = courier.poke
            courier_task = asyncio.create_task(courier.run())
        try:
            async with satellite_listener(app.state.runtime, *(satellite_tls or (None, None))):
                yield
        finally:
            pruner.cancel()
            with suppress(asyncio.CancelledError):
                await pruner
            if courier_task:
                courier_task.cancel()
                with suppress(asyncio.CancelledError):
                    await courier_task
                await courier.close()
            if watcher:
                home.stop()
                watcher.cancel()
                with suppress(asyncio.CancelledError):
                    await watcher

    routes = [
        Route("/", index),
        Route("/api/status", overview),
        Route("/api/usage", spending_history),
        Route("/api/settings", settings, methods=["POST"]),
        Route("/api/key", api_key, methods=["POST"]),
        Route("/api/pipelines", pipelines),
        Route("/api/home", home_view),
        Route("/api/grant", grant, methods=["POST"]),
        Route("/api/control-permissions", control_permissions, methods=["GET", "POST"]),
        Route("/api/review", review, methods=["GET", "POST"]),
        Route("/api/threads", threads, methods=["GET", "POST"]),
        Route("/api/threads/{thread_id}", thread_view, methods=["GET", "POST"]),
        Route("/api/threads/{thread_id}/trace/{turn_id:int}", thread_trace),
        Route("/api/knowledge", knowledge_view),
        Route("/api/memory", memory, methods=["POST"]),
        Route("/api/tools", tool_permission, methods=["POST"]),
        Route("/api/inventory", inventory_view, methods=["GET", "POST"]),
        Route("/api/chat", chat, methods=["POST"]),
        Route("/api/transcribe", transcribe, methods=["POST"]),
        Route("/api/speak", speak, methods=["POST"]),
        Route("/api/voice-ticket", voice_ticket, methods=["POST"]),
        WebSocketRoute("/api/voice-audio", voice_audio),
        Route("/api/satellites", satellites_view, methods=["GET", "POST"]),
        Route("/api/reminders", reminders_view, methods=["GET", "POST"]),
        Mount("/static", StaticFiles(directory=STATIC), name="static"),
    ]
    app = Starlette(
        routes=routes, lifespan=lifespan,
        exception_handlers={AppError: public_error, Exception: unexpected_error},
    )
    app.state.page, assets = versioned_page(STATIC)
    app.add_middleware(IngressGuard, demo=demo, assets=assets)
    return app
