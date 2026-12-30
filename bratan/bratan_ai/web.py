import asyncio
import base64
import hashlib
import logging
import re
import sqlite3
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict
from pathlib import Path
from urllib.parse import parse_qs

from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles

from . import prompts
from .assistant import (
    HomeTools,
    capture_camera_frame,
    change_batch,
    proposal_from_receipt,
    reply,
)
from .costs import Costs
from .demo import DemoHome, DemoProvider
from .discovery import control_domain
from .errors import AppError
from .home import HomeAssistant
from .inventory import Inventory
from .journal import HOUSEHOLD, Journal, utcnow
from .knowledge import Knowledge
from .options import Options
from .promise_keeper import PromiseKeeper
from .promises import Promises
from .provider import OpenAIProvider
from .reminders import Courier, Reminders
from .runtime import (
    SUPERVISOR_PEER,
    Runtime,
    VoiceTickets,
    json_body,
    packet,
    runtime,
)
from .satellite import Satellites, satellite_listener
from .speech_providers import ProviderHealth, eleven_context
from .store import SpendingTab, Store, charged_to
from .tools import tool_definitions
from .wake_check import WakeChecker, WakeClips
from .web_settings import (
    admin_key,
    api_key,
    maps_key,
    overview,
    provider_prices,
    settings,
    speech_key,
    speech_voices,
    spending_history,
)
from .web_voice import satellites_view, voice_audio, voice_ticket, wake_clips

STATIC = Path(__file__).with_name("static")
LOGGER = logging.getLogger(__name__)
# Only children of uvicorn.error reach the app log at INFO.
RETENTION_LOGGER = logging.getLogger("uvicorn.error").getChild("retention")
MAX_MESSAGES = 9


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

        if trusted and not user and scope["path"] == "/health":
            # The Supervisor's watchdog restarts an app that stops answering (config.yaml).
            response = Response(status_code=204)
        elif not trusted or not user:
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
                    response = JSONResponse(error.payload(), error.status)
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


async def home_view(request: Request) -> Response:
    app = runtime(request)
    available = await app.home.catalog()
    return JSONResponse({
        "entities": [{**asdict(item), "writable": item.writable,
                      "supports_on_off": bool(control_domain(item)
                                              and {"on", "off"} <= dict(item.actions).keys())}
                     for item in available],
    })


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
        if (not isinstance(domain, str) or domain not in types
                or not isinstance(area, str) or len(area) > 120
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
        "targets": [{"identity": e.identity, "domain": control_domain(e), "name": e.name,
                     "area": e.area}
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
    proposal = proposal_from_receipt(receipt)
    try:
        if proposal.camera:
            # Describing the frame is spent on the conversation, and the turn, that asked.
            thread_id = receipt["thread_id"]
            tab = SpendingTab(thread_id, receipt["turn_id"]) if thread_id else None
            async with charged_to(tab):
                result = await review_camera(
                    app, proposal.entity, proposal.power, proposal.question,
                    turn_id=receipt["turn_id"], debug=body.get("debug") is True,
                )
        else:
            result = {"outcome": "batch", "changes": await change_batch(
                app.home, app.store, proposal.batch, confirmed=True,
            )}
    except AppError as error:
        app.journal.settle_review(key, {"outcome": "blocked", "reason": str(error)})
        raise
    except BaseException:
        app.journal.settle_review(key, {"outcome": "uncertain"})
        raise
    app.journal.settle_review(
        key, {name: value for name, value in result.items() if name != "debug"})
    return JSONResponse(result)


async def review_camera(app, camera, power, question, *, turn_id=None, debug=False):
    app.store.require_key()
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
    data["tools"] = [{**tool, "enabled": app.knowledge.enabled(tool["name"])}
                     for tool in tool_definitions()]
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
    if (type(enabled) is not bool
            or name not in [tool["name"] for tool in tool_definitions()]):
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
        if (not isinstance(thread_id, str) or not isinstance(request_id, str)
                or len(request_id) > 64):
            raise AppError("Invalid conversation request.")
        if not isinstance(body.get("text"), str):
            raise AppError("Enter a message.")
        messages = parse_messages([{"role": "user", "content": body["text"]}])
    else:
        messages = parse_messages(body.get("messages"))
    text = messages[-1]["content"]
    tools = HomeTools(app.home, app.store, actor,
                      knowledge=app.knowledge, request_text=text,
                      allow_memory=thread_id is not None,
                      journal=app.journal, thread_id=thread_id, admin_setup=True,
                      reminders=app.reminders, promises=app.promises,
                      history_worker=app.history_worker)
    if app.text_slots.locked():
        raise AppError("The assistant is busy. Try again once a reply finishes.", 429)

    async def stream():
        answer = ""
        completed = False
        turn_id = None
        response_sent_at = None
        tab = SpendingTab(thread_id) if thread_id else None
        try:
            async with app.text_slots, asyncio.timeout(60), charged_to(tab):
                context = messages
                if thread_id:
                    channel = "local_voice" if body.get("channel") == "local_voice" else "text"
                    created = utcnow()
                    turn_id, context = app.journal.start(
                        thread_id, actor, channel, text, request_id, created=created,
                    )
                    app.store.assign(tab, thread_id, turn_id)
                    tools.turn_id = turn_id
                    tools.pending_clarification = app.journal.pending_home_clarification(
                        turn_id, actor)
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
                    elif kind == "debug":
                        if turn_id is not None:
                            app.journal.append_trace(turn_id, value)
                        if not show_trace:
                            continue
                        value = {"created": utcnow(), **value}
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
                app.journal.append_trace(
                    turn_id, {"label": "Request error", "data": {"error": str(error)}})
            yield packet("error", str(error), **error.details)
        except TimeoutError:
            yield packet("error", "The assistant timed out. You can send a shorter request.")
        except Exception as error:  # noqa: BLE001 - the page shows that the request failed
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
    async for item in app.provider.stream([{"role": "user", "content": content},
                                           {"role": "developer", "content": prompts.FRAME}], set(),
                                          debug=debug or turn_id is not None, definitions=[]):
        if isinstance(item, str):
            answer.append(item)
        elif hasattr(item, "view"):
            event = item.view()
            if turn_id is not None:
                app.journal.append_trace(turn_id, event)
            if debug:
                trace.append({"created": utcnow(), **event})
    return {"text": "".join(answer), **({"debug": trace} if debug else {})}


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
        if str(body.get("id")).startswith("p_"):
            app.promises.cancel(body["id"])
        else:
            await app.reminders.update({"id": body.get("id"), "operation": body["operation"]},
                                       user=request.state.user)
        return Response(status_code=204)
    return JSONResponse({"available": True, **app.reminders.view(),
                         "promises": app.promises and await app.promises.view()})


async def public_error(_: Request, error: AppError) -> Response:
    return JSONResponse(error.payload(), error.status)


async def unexpected_error(_: Request, error: Exception) -> Response:
    LOGGER.warning("Request failed (%s)", type(error).__name__)
    return JSONResponse({"error": "The app could not complete the request."}, 500)


async def expire(runtime: Runtime) -> None:
    """Delete what has outlived its retention, now and every few hours."""
    options = runtime.options
    while True:
        try:
            expired = runtime.journal.prune_conversations(options.conversation_ttl)
            for name in ("reminders", "promises"):
                if book := getattr(runtime, name):
                    expired[f"finished_{name}"] = book.prune(options.conversation_ttl)
            expired["spending_receipts"] = runtime.store.prune_usage(options.usage_ttl)
            expired["debug_frames"], expired["trace_parts"] = runtime.journal.prune_traces(
                options.trace_ttl)
            if runtime.satellites.clips is not None:
                expired["wake_clips"] = await asyncio.to_thread(
                    runtime.satellites.clips.prune, options.wake_clip_ttl)
            if any(expired.values()):
                RETENTION_LOGGER.info("Expired %s", " ".join(
                    f"{name}={count}" for name, count in expired.items() if count))
        except (sqlite3.Error, OSError) as error:
            RETENTION_LOGGER.warning("Could not expire old data (%s)", type(error).__name__)
        await asyncio.sleep(6 * 3600)


def create_app(directory: Path, token: str = "", *, demo: bool = False,
               satellite_tls: tuple[Path, Path] | None = None,
               options: Options | None = None) -> Starlette:
    options = options or Options()

    @asynccontextmanager
    async def lifespan(app: Starlette):
        store = Store(directory)
        eleven_context(store.settings()["languages"])  # Loads the names before the first call.
        if demo and not store.control_permissions():
            store.save_control_permission("light", "", "confirm")  # Shows the review card.
        inventory = Inventory(store)
        home = DemoHome() if demo else HomeAssistant(token, inventory)
        home.use_units(store.settings())
        if demo:
            inventory.update([{
                "identity": item.identity, "entity_id": item.id, "label": item.name,
                "area": "Demo room", "device": "Synthetic fixture", "model": "",
                "integration": "demo", "device_class": item.domain, "unit": item.unit,
                "enabled": True, "hidden": False,
            } for item in await home.catalog()])
        health = ProviderHealth()
        provider = DemoProvider() if demo else OpenAIProvider(store, health)
        app.state.runtime = Runtime(
            store=store, home=home, provider=provider,
            journal=Journal(store), knowledge=Knowledge(store), inventory=inventory,
            tickets=VoiceTickets(), demo=demo, text_slots=asyncio.Semaphore(2),
            voice_slot=asyncio.Lock(),
            satellites=Satellites(store, enabled=satellite_tls is not None and not demo,
                                  checker=WakeChecker(options),
                                  clips=WakeClips(Path(directory) / "wake_clips")),
            options=options, speech_health=health,
        )
        watcher = None if demo else asyncio.create_task(home.watch())
        app.state.runtime.costs = Costs(store, home)
        prices = None if demo else asyncio.create_task(app.state.runtime.costs.run())
        later = []  # What acts by itself: each with its task.
        if not demo:
            runtime_state = app.state.runtime
            runtime_state.reminders = Reminders(store, home, runtime_state.satellites)
            runtime_state.promises = Promises(store, home, runtime_state.reminders)
            for book, kind in ((runtime_state.reminders, Courier),
                               (runtime_state.promises, PromiseKeeper)):
                worker = kind(runtime_state)
                book.on_change = worker.poke
                later.append((worker, asyncio.create_task(worker.run())))
        satellites = app.state.runtime.satellites
        if satellites.enabled and satellites.checker.active:
            # The judges' models load now rather than on the first wake word.
            satellites.checker.worker.submit(satellites.checker.warm)
        pruner = asyncio.create_task(expire(app.state.runtime))
        try:
            async with satellite_listener(app.state.runtime, *(satellite_tls or (None, None))):
                yield
        finally:
            pruner.cancel()
            with suppress(asyncio.CancelledError):
                await pruner
            if prices:
                prices.cancel()
                with suppress(asyncio.CancelledError):
                    await prices
            for worker, task in later:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                await worker.close()
            if watcher:
                home.stop()
                watcher.cancel()
                with suppress(asyncio.CancelledError):
                    await watcher
            if not demo:
                await provider.close()
            await app.state.runtime.history_worker.close()
            app.state.runtime.satellites.checker.close()

    routes = [
        Route("/", index),
        Route("/api/status", overview),
        Route("/api/usage", spending_history),
        Route("/api/settings", settings, methods=["POST"]),
        Route("/api/key", api_key, methods=["POST"]),
        Route("/api/speech-key/{provider}", speech_key, methods=["POST"]),
        Route("/api/speech-voices/{provider}", speech_voices),
        Route("/api/maps-key", maps_key, methods=["POST"]),
        Route("/api/provider-prices/{provider}", provider_prices, methods=["POST"]),
        Route("/api/admin-key", admin_key, methods=["POST"]),
        Route("/api/home", home_view),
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
        Route("/api/voice-ticket", voice_ticket, methods=["POST"]),
        WebSocketRoute("/api/voice-audio", voice_audio),
        Route("/api/satellites", satellites_view, methods=["GET", "POST"]),
        Route("/api/wake-clips", wake_clips),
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
