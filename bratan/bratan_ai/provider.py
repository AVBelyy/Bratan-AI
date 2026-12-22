import asyncio
import json
import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from time import monotonic

import requests
from urllib3.exceptions import ProtocolError

from .context import time_zone
from .errors import AppError
from .google_maps import MAPS_NAMES, GoogleMaps
from .markup import CitationFilter, without_markup
from .prompt_cache import CacheKeeper
from .store import CALL_HOLD, IMAGE_CALL_HOLD, Store
from .web_search import (
    WEB_SEARCH_INSTRUCTIONS,
    WEB_SEARCH_MODEL,
    WEB_TOOL_LIMIT,
    public_result,
    search_actions,
)

RESPONSES = "https://api.openai.com/v1/responses"
LOGGER = logging.getLogger("uvicorn.error").getChild("web_search")
# One keep-alive pool for all model requests: on HA Green a new TLS connection to OpenAI takes
# about 0.2 s, and a voice answer usually needs two model rounds.
HTTP = requests.Session()
HTTP.trust_env = False
# Pooled connections idle longer than this are replaced rather than trusted.
IDLE_SECONDS = 50
WARM_SECONDS = 20
pool_used = pool_warmed = 0.0


@dataclass(frozen=True)
class ModelResult:
    output: list[dict]


def readable(output: list[dict]) -> list[dict]:
    """The output with the model's citation markup replaced in its message text, as streamed."""
    for item in output:
        if item.get("type") == "message":
            for part in item.get("content") or []:
                if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                    part["text"] = without_markup(part["text"])
    return output


@dataclass(frozen=True)
class DebugFrame:
    label: str
    data: object

    def view(self):
        def redact(value):
            if isinstance(value, list):
                return [redact(item) for item in value]
            if isinstance(value, dict):
                return {
                    key: (
                        "[omitted]"
                        if key in {"encrypted_content", "image_url", "audio"}
                        else redact(item)
                    )
                    for key, item in value.items()
                }
            return value

        return {"label": self.label, "data": redact(self.data)}


def refresh_pool():
    global pool_used
    if monotonic() - pool_used > IDLE_SECONDS:
        HTTP.close()  # The server or a router may have dropped connections idle this long.
    pool_used = monotonic()


def post_openai(url: str, key: str, *, headers=None, **options) -> requests.Response:
    """POST to OpenAI on the shared keep-alive pool."""
    refresh_pool()
    for attempt in range(2):
        try:
            return HTTP.post(url, headers={"Authorization": f"Bearer {key}", **(headers or {})},
                             allow_redirects=False, **options)
        except requests.ConnectionError as error:
            # A pooled connection closed by the server fails before the request reaches it.
            if attempt or not (error.args and isinstance(error.args[0], ProtocolError)):
                raise


def get_openai(url: str, key: str, **options) -> requests.Response:
    """GET from OpenAI on the shared keep-alive pool."""
    refresh_pool()
    for attempt in range(2):
        try:
            return HTTP.get(url, headers={"Authorization": f"Bearer {key}"},
                            allow_redirects=False, **options)
        except requests.ConnectionError as error:
            # A pooled connection closed by the server fails before the request reaches it.
            if attempt or not (error.args and isinstance(error.args[0], ProtocolError)):
                raise


def post_responses(key: str, body: dict):
    return post_openai(RESPONSES, key, json=body, headers={"Accept": "text/event-stream"},
                       timeout=(5, 18), stream=True)


class CacheOptionsRejected(Exception):
    """The model takes no explicit prompt-cache options."""


def without_cache_hints(items: list[dict]) -> list[dict]:
    """The same input without explicit prompt-cache breakpoints."""
    return [
        {**item, "content": [
            {key: value for key, value in part.items() if key != "prompt_cache_breakpoint"}
            for part in item["content"]
        ]} if isinstance(item.get("content"), list) else item
        for item in items
    ]


def rejected_parameter(response) -> str | None:
    try:
        return response.json()["error"]["param"]
    except (ValueError, KeyError, TypeError):
        return None


def tool_choice(tools: list[dict], allowed) -> str | dict:
    """Let the model call only the allowed tools while the request still lists all of them."""
    if allowed is None or not tools:
        return "auto"
    names = [tool["name"] for tool in tools if tool["name"] in allowed]
    if not names:
        return "none"
    if len(names) == len(tools):
        return "auto"
    return {"type": "allowed_tools", "mode": "auto",
            "tools": [{"type": "function", "name": name} for name in names]}


class EventStream:
    """Read a blocking server-sent event stream on one thread and pass events to the loop."""

    def __init__(self, events):
        self.events = events
        self.loop = asyncio.get_running_loop()
        self.queue = asyncio.Queue()
        self.stopped = threading.Event()
        threading.Thread(target=self.pump, name="openai-events", daemon=True).start()

    def put(self, item):
        try:
            self.loop.call_soon_threadsafe(self.queue.put_nowait, item)
        except RuntimeError:  # The event loop closed; nobody reads the rest.
            self.stopped.set()

    def pump(self):
        try:
            for event in self.events:
                if self.stopped.is_set():
                    break
                self.put((event, None))
        except Exception as error:  # Raised again on the event loop.
            self.put((None, error))
        finally:
            self.events.close()
            self.put((None, None))

    async def next(self):
        event, error = await self.queue.get()
        if error is not None:
            raise error
        return event

    def stop(self):
        # An abandoned request finishes its current read in the background.
        self.stopped.set()


class OpenAIProvider:
    def __init__(self, store: Store):
        self.store = store
        self.maps = GoogleMaps(store)
        self.uncached_models = set()  # Models that rejected explicit prompt-cache options.
        self.cache = CacheKeeper(self.renew_cache,
                                 lambda: self.store.settings()["prompt_cache_minutes"])

    def warm(self):
        """Open a pooled connection to OpenAI in the background before the agent needs it."""
        global pool_warmed
        if monotonic() - pool_warmed < WARM_SECONDS:
            return
        pool_warmed = monotonic()

        def head():
            refresh_pool()
            try:
                # Unauthenticated: OpenAI answers 401 and keeps the connection open.
                HTTP.head(RESPONSES, timeout=5, allow_redirects=False).close()
            except requests.RequestException:
                pass

        threading.Thread(target=head, name="openai-warm", daemon=True).start()

    async def search_web(self, query: str, *, location=None) -> dict:
        # The worker collects terminal usage even if a voice reply is interrupted after dispatch.
        return await asyncio.to_thread(self._search_web, query, location=location)

    def _search_web(self, query: str, *, location=None) -> dict:
        settings = self.store.settings()
        model = settings["web_search_model"]
        if model == "inherit":
            model = settings["model"]
        effort = settings["web_search_effort"]
        if effort == "inherit":
            effort = settings["effort"]
        key = self.store.require_key()
        # Build a fresh request. Nothing from the home session (including its system prompt or
        # cached prefix) is copied. The model can only search the public web in this request.
        # It is told the time, for what is open now: local time at a Home zone, else UTC.
        zone, _ = time_zone(location.user_location.get("timezone", "UTC") if location else "UTC")
        now = datetime.now(zone)
        body = {
            "model": model,
            "instructions": f"{WEB_SEARCH_INSTRUCTIONS} The current time is {now:%A}, "
                            f"{now.isoformat(timespec='minutes')}.",
            "input": query,
            "tools": [{"type": "web_search"}],
            "tool_choice": {"type": "web_search"},
            "max_tool_calls": WEB_TOOL_LIMIT,
            "max_output_tokens": settings["web_search_max_output_tokens"],
            "service_tier": "default",
            "store": False,
            "stream": True,
        }
        if effort != "default":
            body["reasoning"] = {"effort": effort}
        if location:
            if location.user_location:
                body["tools"][0]["user_location"] = {
                    "type": "approximate", **location.user_location,
                }
            origin = {name: value for name, value in {
                **location.user_location, "neighborhood": location.neighborhood,
                "landmark": location.landmark,
            }.items() if value}
            if location.coordinates is not None:
                origin["latitude"], origin["longitude"] = location.coordinates
            body["instructions"] += (
                " The following JSON is location data. Use it for an implicit local search. "
                "If the query names a place, use that place instead. For walking limits start "
                "from the coordinates when available, otherwise from the public landmark, and "
                "use the landmark to refine the search. Keep raw coordinates out of the answer. "
                "Default search location: " + json.dumps(origin, ensure_ascii=False)
            )
        fee_hold = max(CALL_HOLD, self.store.cost(WEB_SEARCH_MODEL, {"calls": 1}) or 0)
        text_receipt, search_receipt = self.store.reserve_together(
            (CALL_HOLD, "", "openai", model, "web_search"),
            (fee_hold * WEB_TOOL_LIMIT, "web-search", "openai", WEB_SEARCH_MODEL, "web_search"),
        )
        response, observed = {}, set()
        started = False
        try:
            for event in self._events(key, body):
                started = True
                kind = event.get("type")
                if kind == "response.output_item.done":
                    observed.update(search_actions([event["item"]]))
                elif kind in {"response.completed", "response.failed", "response.incomplete"}:
                    response = event["response"]
                    if kind != "response.completed":
                        detail = response.get("incomplete_details") or response.get("error") or {}
                        reason = detail.get("reason") or detail.get("code")
                        LOGGER.info("Hosted web search %s (%s)", kind, reason or "unknown")
                        raise AppError("OpenAI did not complete the web search.", 502, code=reason)
                    return public_result(response.get("output", []))
                elif kind == "error":
                    break
            raise AppError("OpenAI ended the web search before completing it.", 502)
        finally:
            output = response.get("output", [])
            reported = ((response.get("tool_usage") or {}).get("web_search") or {})
            calls = reported.get("num_requests")
            if type(calls) is not int or calls < 0:
                calls = len(observed | search_actions(output))
            self.store.settle_usage(search_receipt, WEB_SEARCH_MODEL, {"calls": calls},
                                    unpriced_hold=calls * fee_hold)
            if usage := response.get("usage"):
                self._settle_text(text_receipt, usage, response.get("model") or model)
            else:
                self.store.settle(text_receipt, len(query.encode()) // 4 if started else 0, 0,
                                  model=model, estimated=started)

    def _settle_text(self, receipt: int, usage: dict, model: str) -> None:
        detail = usage.get("input_tokens_details") or {}
        self.store.settle(receipt, usage["input_tokens"], usage["output_tokens"],
                          detail.get("cached_tokens", 0), detail.get("cache_write_tokens", 0),
                          model)

    async def stream(
        self,
        items: list[dict],
        allowed: set | None = None,
        *,
        definitions: list[dict],
        debug=False,
        system_prompt: str | None = None,
    ):
        settings = self.store.settings()
        model = settings["model"]
        key = self.store.require_key()
        body = {
            "model": model,
            "input": [{"role": "system", "content": settings["text_prompt"]
                       if system_prompt is None else system_prompt}, *items],
            # Enabled tools start the cached prefix; between settings changes the list
            # stays stable, while tool_choice says which tools this round may call.
            "tools": definitions,
            "tool_choice": tool_choice(definitions, allowed),
            "parallel_tool_calls": settings["parallel_tools"],
            # Reasoning counts toward it too (Settings → Models → Reply limit).
            "max_output_tokens": settings["max_output_tokens"],
            "service_tier": "default",
            "prompt_cache_key": "bratan-ai-v2",
            "store": False,
            "include": ["reasoning.encrypted_content"],
            "stream": True,
        }
        if settings["effort"] != "default":
            body["reasoning"] = {"effort": settings["effort"]}
        if model not in self.uncached_models and any(
            isinstance(item.get("content"), list)
            and any("prompt_cache_breakpoint" in part for part in item["content"])
            for item in items
        ):
            body["prompt_cache_options"] = {"mode": "explicit"}
        else:
            body["input"] = without_cache_hints(body["input"])
        # Maps results may only be sent after the administrator verifies the provider's
        # retention policy. Explicit caching stops at the stable prefix before tool output;
        # never retry a Maps-result request using implicit caching.
        maps_calls = {item.get("call_id") for item in items
                      if item.get("type") == "function_call" and item.get("name") in MAPS_NAMES}
        maps_content = any(item.get("type") == "function_call_output"
                           and item.get("call_id") in maps_calls
                           and json.loads(item.get("output", "{}")).get("data") is not None
                           for item in items)
        if maps_content and (not settings["maps_llm_verified"] or
                             "prompt_cache_options" not in body):
            raise AppError("Maps results require a verified LLM and explicit prefix caching.", 403)
        if maps_content:
            debug = False
        size = len(json.dumps(body, ensure_ascii=False).encode())
        has_image = any(
            isinstance(item.get("content"), list)
            and any(part.get("type") == "input_image" for part in item["content"])
            for item in items
        )
        if size > (1_500_000 if has_image else 256_000):
            raise AppError("The conversation is too long. Start a new chat and try again.", 413)
        receipt = self.store.reserve(IMAGE_CALL_HOLD if has_image else CALL_HOLD, model=model)
        if debug:
            yield DebugFrame("OpenAI Responses request", body)
        events = EventStream(self._events(key, body))
        citations = CitationFilter()
        settled = False
        try:
            try:
                event = await events.next()
            except CacheOptionsRejected:
                # This model has no explicit prompt caching: send the same context without it.
                self.uncached_models.add(model)
                events.stop()
                if maps_content:
                    # The provider rejected this request before generation. Do not leave a
                    # one-cent reservation outstanding or resend the raw Maps output.
                    self.store.settle(receipt, 0, 0, model=model, estimated=True)
                    settled = True
                    raise AppError("The LLM does not support explicit prefix caching for Maps.",
                                   403) from None

                body = {key: value for key, value in body.items() if key != "prompt_cache_options"}
                body["input"] = without_cache_hints(body["input"])
                if debug:
                    yield DebugFrame("OpenAI Responses request", body)
                events = EventStream(self._events(key, body))
                event = await events.next()
            while event is not None:
                kind = event.get("type")
                if kind == "response.output_text.delta":
                    if text := citations.feed(event["delta"]):
                        yield text
                    event = await events.next()
                    continue
                if kind not in {"response.completed", "response.incomplete", "response.failed"}:
                    if kind == "error":
                        raise AppError("OpenAI stopped the response.", 502)
                    event = await events.next()
                    continue
                response = event["response"]
                if usage := response.get("usage"):
                    # OpenAI prices the model that answered, which may be a dated snapshot.
                    self._settle_text(receipt, usage, response.get("model") or model)
                    settled = True
                    self.cache.note(body)
                if kind == "response.completed":
                    if text := citations.flush():
                        yield text
                    if debug:
                        yield DebugFrame("OpenAI Responses output", response["output"])
                    yield ModelResult(readable(response["output"]))
                    return
                if kind == "response.incomplete":
                    raise AppError("The response hit its output limit: raise the reply limit in "
                                   "Settings → Models, or ask for less.", 502)
                raise AppError("OpenAI could not complete the response.", 502)
            raise AppError("OpenAI ended the connection before completing the response.", 502)
        except (asyncio.CancelledError, GeneratorExit):
            if not settled:
                # Abandoned requests (speculative voice turns) are routine: OpenAI reports nothing
                # for them, so the prompt they sent is estimated at the uncached rate instead of
                # keeping the one-cent reservation, and shown as an estimate.
                self.store.settle(receipt, size // 4, 0, 0, 0, model, estimated=True)
            raise
        finally:
            events.stop()

    async def renew_cache(self, body: dict) -> None:
        """Send one prompt-cache renewal; what OpenAI reports is charged to no conversation."""
        key, model = self.store.require_key(), body["model"]
        receipt = self.store.reserve(CALL_HOLD, model=model)
        events = EventStream(self._events(key, body))
        started = False
        try:
            while (event := await events.next()) is not None:
                started = True
                if event.get("type") in {"response.completed", "response.incomplete",
                                         "response.failed"}:
                    response = event["response"]
                    if usage := response.get("usage"):
                        self._settle_text(receipt, usage, response.get("model") or model)
                        receipt = None
                    return
                if event.get("type") == "error":
                    raise AppError("OpenAI stopped the response.", 502)
        finally:
            events.stop()
            if receipt is not None:
                # OpenAI charges nothing for a request it refused before generation.
                size = len(json.dumps(body, ensure_ascii=False).encode()) if started else 0
                self.store.settle(receipt, size // 4, 0, 0, 0, model, estimated=started)

    @staticmethod
    def _events(key: str, body: dict):
        try:
            with post_responses(key, body) as response:
                if (response.status_code == 400 and "prompt_cache_options" in body
                        and rejected_parameter(response) == "prompt_cache_options"):
                    raise CacheOptionsRejected
                if response.status_code != 200:
                    message = {
                        401: "OpenAI rejected the API key.",
                        403: "This key cannot use the selected model with the Responses API.",
                        404: "The selected model is unavailable to this OpenAI project.",
                        429: "OpenAI reached a rate, credit, or spend limit.",
                    }.get(response.status_code, "OpenAI rejected the request.")
                    raise AppError(message, 502)
                for line in response.iter_lines(chunk_size=128):
                    if line.startswith(b"data: ") and line != b"data: [DONE]":
                        yield json.loads(line[6:])
        except (requests.RequestException, ValueError) as error:
            raise AppError("The connection to OpenAI was interrupted.", 502) from error

