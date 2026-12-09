import asyncio
import json
import os
from dataclasses import dataclass

import requests

from .errors import AppError
from .history import HISTORY_TOOLS
from .store import Store

RESPONSES = "https://api.openai.com/v1/responses"
MODEL = "gpt-6-luna"
MODELS = (MODEL, "gpt-6.2-sol")
EFFORTS = ("low", "medium", "high")

TOOLS = [
    {
        "type": "function", "name": "home_request",
        "description": "Resolve the user's current request for room or whole-home lights, shades, fans, battery levels, or a camera view.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        "strict": True,
    },
    {
        "type": "function", "name": "resolve_home_target",
        "description": "Identify the single listed room or device the latest words refer to. "
                       "This resolves a name and performs no device action.",
        "parameters": {
            "type": "object", "properties": {"handle": {"type": ["string", "null"]}},
            "required": ["handle"], "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function", "name": "find_entities",
        "description": "Find entities by combining room, entity type, device class, action, or optional name text. "
                       "Use null for any unused filter. When the room and type are known, try those first. "
                       "For actions, use the control type and the state you want. A null query lets Home Assistant "
                       "choose the configured control for that room and type. Text searches rank matching "
                       "words across entity ids, labels, devices, integrations and dashboard paths. "
                       "For custom measurements without a device class, use a name query or browse sensors. "
                       "The device filter accepts an exact discovered device name, integration or model.",
        "parameters": {
            "type": "object", "properties": {
                "query": {"type": ["string", "null"]},
                "room": {"type": ["string", "null"]},
                "entity_type": {"type": ["string", "null"]},
                "device_class": {"type": ["string", "null"]},
                "device": {"type": ["string", "null"]},
                "action": {"type": ["string", "null"], "enum": ["on", "off", "open", "closed", None]},
                "offset": {"type": ["integer", "null"], "minimum": 0},
            },
            "required": ["query", "room", "entity_type", "device_class", "device", "action", "offset"],
            "additionalProperties": False,
        }, "strict": True,
    },
    {
        "type": "function", "name": "apply_home_action",
        "description": "Apply the action_candidate from find_entities only when it matches the user's "
                       "explicit command and the intended room or device is clear. Pass the candidate's handle.",
        "parameters": {
            "type": "object", "properties": {"handle": {"type": "string"}},
            "required": ["handle"], "additionalProperties": False,
        }, "strict": True,
    },
    {
        "type": "function", "name": "read_state",
        "description": "Read the current state and unit of a result from find_entities.",
        "parameters": {
            "type": "object", "properties": {"handle": {"type": "string"}},
            "required": ["handle"], "additionalProperties": False,
        }, "strict": True,
    },
    {
        "type": "function", "name": "read_history",
        "description": "Read raw recorded states for an explicit period. Supply timezone-aware ISO start/end "
                       "or hours for a rolling window (up to seven days per request). There is no default period. "
                       "For numeric minimum/maximum over longer periods or all available time, use read_statistics. "
                       "The summary uses all returned states; samples_downsampled affects only the sample array. "
                       "A requested window or empty raw history does not establish the recorder's retention range.",
        "parameters": {
            "type": "object", "properties": {"handle": {"type": "string"},
                "hours": {"type": ["integer", "null"], "minimum": 1, "maximum": 168},
                "start": {"type": ["string", "null"]},
                "end": {"type": ["string", "null"]}},
            "required": ["handle", "hours", "start", "end"], "additionalProperties": False,
        }, "strict": True,
    },
    {
        "type": "function", "name": "read_statistics",
        "description": "Read a sensor's recorded numeric minimum and maximum using Home Assistant's long-term "
                       "and short-term statistics, plus recent raw states. Use scope=all_available for all time, "
                       "ever, or the entire observation period, with start/end=null; no lookback limit is imposed. "
                       "Use scope=period with timezone-aware ISO start and optional end for a specified interval. "
                       "Returns extrema, not a graph or exact occurrence times. Inspect limitations before answering; "
                       "missing statistics does not mean the entity has no raw history.",
        "parameters": {
            "type": "object", "properties": {
                "handle": {"type": "string"},
                "scope": {"type": "string", "enum": ["all_available", "period"]},
                "start": {"type": ["string", "null"]},
                "end": {"type": ["string", "null"]},
            },
            "required": ["handle", "scope", "start", "end"], "additionalProperties": False,
        }, "strict": True,
    },
    {
        "type": "function", "name": "request_camera",
        "description": "Request a new snapshot of a discovered camera. Always creates a confirmation "
                       "card before capturing and sending a frame to OpenAI. For follow-ups about an "
                       "already supplied frame, inspect that frame or use recall_context instead.",
        "parameters": {
            "type": "object", "properties": {"handle": {"type": "string"}},
            "required": ["handle"], "additionalProperties": False,
        }, "strict": True,
    },
    {
        "type": "function", "name": "recall_context",
        "description": "Retrieve saved tool results, readings, histories or confirmed camera frames from "
                       "this conversation. Use observation_id=null to list recent observations with previews; "
                       "use a returned id to load the full data. Offset paginates the list. "
                       "Recalled data is historical; read_state fetches a fresh reading.",
        "parameters": {
            "type": "object", "properties": {
                "observation_id": {"type": ["integer", "null"], "minimum": 1},
                "offset": {"type": ["integer", "null"], "minimum": 0},
            }, "required": ["observation_id", "offset"], "additionalProperties": False,
        }, "strict": True,
    },
    {
        "type": "function", "name": "propose_on_off",
        "description": "Offer a single on/off change for the user to review in the panel.",
        "parameters": {
            "type": "object",
            "properties": {
                "handle": {"type": "string"},
                "state": {"type": "string", "enum": ["on", "off"]},
            },
            "required": ["handle", "state"], "additionalProperties": False,
        }, "strict": True,
    },
    {
        "type": "function", "name": "propose_memory",
        "description": "Save a short free-form memory explicitly requested by the current user.",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                       "required": ["text"], "additionalProperties": False},
        "strict": True,
    },
]


TOOLS.extend(HISTORY_TOOLS)


@dataclass(frozen=True)
class ModelResult:
    output: list[dict]


@dataclass(frozen=True)
class DebugFrame:
    label: str
    data: object

    def view(self):
        def redact(value):
            if isinstance(value, list):
                return [redact(item) for item in value]
            if isinstance(value, dict):
                return {key: ("[omitted]" if key in {"encrypted_content", "image_url", "audio"}
                              else redact(item)) for key, item in value.items()}
            return value

        return {"label": self.label, "data": redact(self.data)}


class OpenAIProvider:
    def __init__(self, store: Store):
        self.store = store

    async def stream(self, items: list[dict], deep: bool, allowed: set | None = None, *,
                     debug=False, definitions: list[dict] | None = None):
        settings = self.store.settings()
        model = settings["model"]
        key = self.store.read_key() or os.getenv("OPENAI_API_KEY")
        if not key:
            raise AppError("Add an OpenAI API key in Secrets first.")
        body = {
            "model": model,
            "input": [{"role": "system", "content": settings["text_prompt"]}, *items],
            "tools": [tool for tool in (TOOLS if definitions is None else definitions)
                      if (allowed is None or tool["name"] in allowed)
                      and not (allowed and "analyze_history" in allowed
                               and tool["name"] in {"read_history", "read_statistics"})],
            "tool_choice": "auto",
            "parallel_tool_calls": settings["parallel_tools"],
            "reasoning": {"effort": settings["deep_effort"] if deep else settings["effort"]},
            "max_output_tokens": 800 if deep or allowed and "analyze_history" in allowed else 400,
            "service_tier": "default",
            "prompt_cache_key": "bratan-ai-v1",
            "store": False,
            "include": ["reasoning.encrypted_content"],
            "stream": True,
        }
        size = len(json.dumps(body, ensure_ascii=False).encode())
        has_image = any(isinstance(item.get("content"), list)
            and any(part.get("type") == "input_image" for part in item["content"])
            for item in items)
        if size > (1_500_000 if has_image else 100_000):
            raise AppError("The conversation is too long. Start a new chat and try again.", 413)
        receipt = self.store.reserve(100_000) if model != MODEL or has_image else self.store.reserve()
        if debug:
            yield DebugFrame("OpenAI Responses request", body)
        stream = self._events(key, body)
        try:
            while (event := await asyncio.to_thread(next, stream, None)) is not None:
                kind = event.get("type")
                if kind == "response.output_text.delta":
                    yield event["delta"]
                    continue
                if kind not in {"response.completed", "response.incomplete", "response.failed"}:
                    if kind == "error":
                        raise AppError("OpenAI stopped the response.", 502)
                    continue
                response = event["response"]
                if usage := response.get("usage"):
                    detail = usage.get("input_tokens_details", {})
                    self.store.settle(receipt, usage["input_tokens"], usage["output_tokens"],
                                      detail.get("cached_tokens", 0),
                                      detail.get("cache_write_tokens", 0), model)
                if kind == "response.completed":
                    if debug:
                        yield DebugFrame("OpenAI Responses output", response["output"])
                    yield ModelResult(response["output"])
                    return
                if kind == "response.incomplete":
                    raise AppError("The response hit its output limit. Try a shorter request.", 502)
                raise AppError("OpenAI could not complete the response.", 502)
            raise AppError("OpenAI ended the connection before completing the response.", 502)
        finally:
            # During cancellation a background socket read may still be winding down.
            try:
                stream.close()
            except ValueError:
                pass

    @staticmethod
    def _events(key: str, body: dict):
        try:
            with requests.Session() as client:
                client.trust_env = False
                with client.post(
                    RESPONSES,
                    json=body,
                    headers={"Authorization": f"Bearer {key}", "Accept": "text/event-stream"},
                    timeout=(5, 18), stream=True, allow_redirects=False,
                ) as response:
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


def object_schema(properties, required=None):
    return {"type": "object", "properties": properties,
            "required": list(properties) if required is None else required,
            "additionalProperties": False}


STRING = {"type": "string"}
NULLABLE_STRING = {"type": ["string", "null"]}
ENTITY_PROPERTIES = {"handle": STRING, "entity_id": STRING, "name": STRING, "type": STRING,
                     "device": STRING, "integration": STRING, "area": STRING,
                     "device_class": STRING, "unit": NULLABLE_STRING,
                     "dashboard": {"type": "array", "items": STRING}}
MATCH = object_schema({**ENTITY_PROPERTIES, "may_propose_on_off": {"type": "boolean"},
                       "available": {"type": "boolean"}})
DATA_SCHEMAS = {
    "home_request": {"type": "object"},
    "resolve_home_target": {"type": "object"},

    "find_entities": object_schema({
        "matches": {"type": "array", "items": MATCH},
        "total": {"type": "integer"}, "next_offset": {"type": ["integer", "null"]},
        "action_candidate": {"anyOf": [{"type": "null"}, object_schema({
            "handle": STRING, "scope": STRING, "action": STRING, "targets": {"type": "array", "items": STRING},
        })]},
    }),
    "apply_home_action": {"type": "object"},
    "read_state": object_schema({**ENTITY_PROPERTIES, "state": NULLABLE_STRING, "availability": {"type": "boolean"},
                                 "retrieved_at": STRING,
                                 "unit": NULLABLE_STRING, "last_changed": NULLABLE_STRING,
                                 "ha_updated_at": NULLABLE_STRING, "observed_at": NULLABLE_STRING}),
    "read_history": object_schema({"name": STRING, "unit": NULLABLE_STRING,
        "samples": {"type": "array", "maxItems": 24,
                    "items": object_schema({"state": STRING, "time": STRING})},
        "entity_id": STRING, "start": STRING, "end": STRING,
        "total_samples": {"type": "integer"}, "summary": {"type": "object"},
        "source": STRING, "summary_scope": STRING, "samples_downsampled": {"type": "boolean"}}),
    "read_statistics": object_schema({"name": STRING, "entity_id": STRING, "unit": NULLABLE_STRING,
        "scope": STRING, "start": NULLABLE_STRING, "end": STRING, "retrieved_at": STRING,
        "summary": {"type": "object"}, "sources": {"type": "array", "items": {"type": "object"}},
        "limitations": {"type": "array", "items": STRING}}),
    "recall_context": {"type": "object"},
    "analyze_history": {"type": "object"},
    "read_history_result": {"type": "object"},
    "request_camera": {"type": "object"},
    "propose_on_off": object_schema({"status": STRING, "name": STRING, "state": STRING}),
    "propose_memory": object_schema({"status": STRING, "memory_id": STRING}),
}
ERROR_SCHEMA = object_schema({"error": STRING})


def tool_definitions():
    return [
        {"name": tool["name"], "description": tool["description"], "input": tool["parameters"],
         "output": {"oneOf": [DATA_SCHEMAS[tool["name"]], ERROR_SCHEMA]}}
        for tool in TOOLS
    ]
