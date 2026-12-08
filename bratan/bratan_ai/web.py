import asyncio
import io
import json
import logging
import math
import os
import re
import struct
import wave
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from pathlib import Path

from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect
from websockets.exceptions import WebSocketException

from .assistant import DEEP_PHRASE, DemoProvider, HomeTools, Reviews, reply
from .errors import AppError
from .home import Entity, HomeAssistant
from .live import LIVE_MODELS, LIVE_RESERVATION, PROTOCOL, LiveSession, LiveTickets
from .provider import MODEL, OpenAIProvider
from .store import Store

STATIC = Path(__file__).with_name("static")
SUPERVISOR_PEER = "172.30.32.2"
LOGGER = logging.getLogger(__name__)
MAX_AUDIO = 2 * 1024 * 1024
MAX_MESSAGES = 9


@dataclass
class Runtime:
    store: Store
    home: HomeAssistant
    provider: OpenAIProvider
    reviews: Reviews
    tickets: LiveTickets
    demo: bool
    text_slots: asyncio.Semaphore
    audio_slot: asyncio.Lock
    live_slot: asyncio.Lock


class DemoHome:
    def __init__(self):
        self.temperature = Entity("sensor.example_temperature", "demo-1",
                                  "Example temperature", "22.5", "°C")
        self.lamp = Entity("light.example_lamp", "demo-2", "Example lamp", "off")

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
    def __init__(self, app, demo: bool):
        self.app = app
        self.demo = demo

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

        async def send_headers(message):
            if message["type"] == "http.response.start":
                message["headers"].extend([
                    (b"cache-control", b"no-store"),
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
    if not isinstance(value, str) or not re.fullmatch(r"(?:[0-9]|10)(?:\.[0-9]{1,2})?", value):
        raise AppError("Enter a USD amount between 0 and 10 with up to two decimals.")
    amount = Decimal(value)
    if amount > 10:
        raise AppError("The prototype spending caps are at most $10.")
    return int(amount * 1_000_000)


def packet(kind: str, value) -> bytes:
    return (json.dumps({"type": kind, "value": value}, ensure_ascii=False) + "\n").encode()


async def index(_: Request) -> Response:
    return FileResponse(STATIC / "index.html")


async def overview(request: Request) -> Response:
    app = runtime(request)
    return JSONResponse({
        "demo": app.demo, "model": MODEL, "settings": app.store.settings(),
        "has_key": bool(app.store.read_key() or os.getenv("OPENAI_API_KEY")),
        "usage": app.store.usage(),
    })


async def settings(request: Request) -> Response:
    app = runtime(request)
    body = await json_body(request)
    pipeline = body.get("pipeline", "")
    live_model = body.get("live_model", "")
    if not isinstance(pipeline, str) or len(pipeline) > 128:
        raise AppError("Select a valid local pipeline.")
    if live_model not in ("", *LIVE_MODELS) or (app.demo and live_model):
        raise AppError("Select a supported Live voice model.")
    if pipeline and not any(pipeline == row["id"] for row in await app.home.local_pipelines()):
        raise AppError("Select an Assist pipeline that uses local Wyoming speech engines.")
    app.store.save_settings(pipeline, to_micro_dollars(body.get("daily")),
                            to_micro_dollars(body.get("monthly")), live_model)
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
        "aliases": app.store.aliases(),
        "entities": [{**asdict(item), "writable": item.writable, "approved": item.identity in grants}
                     for item in available],
    })


async def alias(request: Request) -> Response:
    app = runtime(request)
    body = await json_body(request)
    label = body.get("label")
    if not isinstance(label, str) or not 1 <= len(label.strip()) <= 80:
        raise AppError("Enter an alias between 1 and 80 characters.")
    if body.get("delete") is True:
        app.store.delete_alias(label)
    else:
        if not any(item.identity == body.get("identity") for item in await app.home.catalog()):
            raise AppError("Choose a currently discovered entity.")
        previous = body.get("previous")
        if previous is not None and (not isinstance(previous, str) or len(previous) > 80):
            raise AppError("Invalid previous alias.")
        app.store.save_alias(label.strip(), body["identity"], previous)
    return Response(status_code=204)


async def grant(request: Request) -> Response:
    app = runtime(request)
    body = await json_body(request)
    identity = body.get("identity")
    enabled = body.get("enabled")
    if not isinstance(identity, str) or not isinstance(enabled, bool):
        raise AppError("Choose a device and grant state.")
    if enabled and not any(
        item.identity == identity and item.writable for item in await app.home.catalog()
    ):
        raise AppError("Only registered switches and lights support write grants.")
    app.store.save_grant(identity, enabled)
    return Response(status_code=204)


async def review(request: Request) -> Response:
    app = runtime(request)
    body = await json_body(request)
    key = body.get("id")
    if not isinstance(key, str) or len(key) > 64 or not isinstance(body.get("confirm"), bool):
        raise AppError("Invalid review request.")
    proposal = app.reviews.take(key, request.state.user)
    if not body["confirm"]:
        return JSONResponse({"outcome": "declined"})
    result = await app.home.change(
        proposal.entity, proposal.desired, lambda: proposal.entity.identity in app.store.grants(),
    )
    return JSONResponse(result)


async def chat(request: Request) -> Response:
    app = runtime(request)
    body = await json_body(request, maximum=36_000)
    messages = parse_messages(body.get("messages"))
    match = DEEP_PHRASE.match(messages[-1]["content"])
    deeper = bool(match) or body.get("deep") is True
    tools = HomeTools(app.home, app.store, request.state.user, reconsidering=bool(match))
    if app.text_slots.locked():
        raise AppError("The assistant is busy. Try again once a reply finishes.", 429)

    async def stream():
        try:
            async with app.text_slots, asyncio.timeout(60):
                async for kind, value in reply(app.provider, tools, messages, deeper):
                    yield packet(kind, value)
                if tools.proposal:
                    yield packet("review", app.reviews.add(tools.proposal))
                yield packet("done", None)
        except AppError as error:
            yield packet("error", str(error))
        except TimeoutError:
            yield packet("error", "The assistant timed out. You can send a shorter request.")
        except Exception as error:
            LOGGER.warning("Chat failed (%s)", type(error).__name__)
            yield packet("error", "The assistant could not complete the request.")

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


async def live_ticket(request: Request) -> Response:
    app = runtime(request)
    model = app.store.settings()["live_model"]
    if app.demo or model not in LIVE_MODELS:
        raise AppError("Enable a GPT-Live model in Settings first.")
    if not (app.store.read_key() or os.getenv("OPENAI_API_KEY")):
        raise AppError("Add an OpenAI API key in Settings first.")
    return JSONResponse({"ticket": app.tickets.issue(request.state.user, model)})


async def live_audio(socket: WebSocket) -> None:
    app = socket.app.state.runtime
    protocols = socket.scope.get("subprotocols", [])
    user = socket.headers.get("x-remote-user-id", "")
    if (app.demo or not socket.client or socket.client.host != SUPERVISOR_PEER or not user
            or len(protocols) != 2 or protocols[0] != PROTOCOL
            or socket.headers.get("sec-fetch-site") == "cross-site"):
        await socket.close(code=1008)
        return
    ticket = app.tickets.consume(protocols[1], user)
    try:
        verified = ticket is not None and await app.home.is_admin(user)
    except AppError:
        verified = False
    if not verified or ticket.model != app.store.settings()["live_model"]:
        await socket.close(code=1008)
        return

    await socket.accept(subprotocol=PROTOCOL)
    session = LiveSession(socket, app, user)
    try:
        if app.live_slot.locked():
            raise AppError("Only one Live voice session can run at a time.", 429)
        async with app.live_slot:
            key = app.store.read_key() or os.getenv("OPENAI_API_KEY")
            if not key:
                raise AppError("Add an OpenAI API key in Settings first.")
            receipt = app.store.reserve(LIVE_RESERVATION)
            seconds = await session.run(ticket.model, key)
            if seconds is not None:
                app.store.settle_voice(receipt, seconds)
            await session.send("closed")
    except AppError as error:
        await session.send("error", str(error))
    except (OSError, TimeoutError, ValueError, WebSocketException, WebSocketDisconnect):
        await session.send("error", "Live could not connect or was interrupted. Check the key and model permissions.")
    finally:
        try:
            await socket.close()
        except (OSError, WebSocketDisconnect):
            pass


async def public_error(_: Request, error: AppError) -> Response:
    return JSONResponse({"error": str(error)}, error.status)


async def unexpected_error(_: Request, error: Exception) -> Response:
    LOGGER.warning("Request failed (%s)", type(error).__name__)
    return JSONResponse({"error": "The app could not complete the request."}, 500)


def create_app(directory: Path, token: str = "", *, demo: bool = False) -> Starlette:
    @asynccontextmanager
    async def lifespan(app: Starlette):
        store = Store(directory)
        if demo and not store.settings()["pipeline"]:
            current = store.settings()
            store.save_settings("demo", current["daily"], current["monthly"])
            store.save_grant("demo-2", True)
        app.state.runtime = Runtime(
            store, DemoHome() if demo else HomeAssistant(token),
            DemoProvider() if demo else OpenAIProvider(store),
            Reviews(), LiveTickets(), demo, asyncio.Semaphore(2), asyncio.Lock(), asyncio.Lock(),
        )
        yield

    routes = [
        Route("/", index),
        Route("/api/status", overview),
        Route("/api/settings", settings, methods=["POST"]),
        Route("/api/key", api_key, methods=["POST"]),
        Route("/api/pipelines", pipelines),
        Route("/api/home", home_view),
        Route("/api/alias", alias, methods=["POST"]),
        Route("/api/grant", grant, methods=["POST"]),
        Route("/api/review", review, methods=["POST"]),
        Route("/api/chat", chat, methods=["POST"]),
        Route("/api/transcribe", transcribe, methods=["POST"]),
        Route("/api/speak", speak, methods=["POST"]),
        Route("/api/live-ticket", live_ticket, methods=["POST"]),
        WebSocketRoute("/api/live-audio", live_audio),
        Mount("/static", StaticFiles(directory=STATIC), name="static"),
    ]
    app = Starlette(
        routes=routes, lifespan=lifespan,
        exception_handlers={AppError: public_error, Exception: unexpected_error},
    )
    app.add_middleware(IngressGuard, demo=demo)
    return app
