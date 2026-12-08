import asyncio
import json
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from urllib.parse import urlsplit

import requests
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from .errors import AppError

CORE = "http://supervisor/core"
CORE_SOCKET = "ws://supervisor/core/websocket"
READ_DOMAINS = {"sensor", "binary_sensor", "light", "switch", "input_boolean"}
WRITE_DOMAINS = {"light", "switch"}
ENTITY_ID = re.compile(r"[a-z0-9_]+\.[a-z0-9_]+\Z")
UNAVAILABLE = {"unknown", "unavailable"}


@dataclass(frozen=True)
class Entity:
    id: str
    identity: str
    name: str
    state: str
    unit: str | None = None
    changed: str | None = None

    @property
    def domain(self) -> str:
        return self.id.split(".", 1)[0]

    @property
    def writable(self) -> bool:
        return self.domain in WRITE_DOMAINS and not self.identity.startswith("unregistered:")

    def reading(self) -> dict:
        return {
            "name": self.name,
            "state": self.state if self.state not in UNAVAILABLE else None,
            "availability": self.state not in UNAVAILABLE,
            "unit": self.unit,
            "last_changed": self.changed,
        }


def entity_from_state(state: dict, registry: dict | None) -> Entity | None:
    entity_id = state.get("entity_id", "")
    if not ENTITY_ID.fullmatch(entity_id) or entity_id.split(".")[0] not in READ_DOMAINS:
        return None
    attributes = state.get("attributes", {})
    if registry and registry.get("hidden_by"):
        return None
    value = str(state.get("state", "unknown"))
    # Keep model context bounded even when an integration exposes arbitrary state strings.
    return Entity(
        id=entity_id,
        identity=(registry or {}).get("id") or f"unregistered:{entity_id}",
        name=str(attributes.get("friendly_name") or entity_id)[:120],
        state=value[:160],
        unit=(str(attributes["unit_of_measurement"])[:24]
              if attributes.get("unit_of_measurement") is not None else None),
        changed=state.get("last_changed"),
    )


class HomeAssistant:
    def __init__(self, token: str):
        self.token = token

    @asynccontextmanager
    async def socket(self, timeout: int = 10):
        try:
            async with asyncio.timeout(timeout):
                async with connect(
                    CORE_SOCKET, proxy=None, open_timeout=5, close_timeout=1,
                    max_size=16 * 1024 * 1024,
                ) as ws:
                    greeting = json.loads(await ws.recv())
                    if greeting.get("type") != "auth_required":
                        raise AppError("Home Assistant authentication is unavailable.", 503)
                    await ws.send(json.dumps({"type": "auth", "access_token": self.token}))
                    if json.loads(await ws.recv()).get("type") != "auth_ok":
                        raise AppError("Home Assistant authentication failed.", 503)
                    yield ws
        except (OSError, TimeoutError, WebSocketException, ValueError) as error:
            raise AppError("Home Assistant is temporarily unavailable.", 503) from error

    @staticmethod
    async def call(ws, number: int, command: str, **fields):
        await ws.send(json.dumps({"id": number, "type": command, **fields}))
        while True:
            result = json.loads(await ws.recv())
            if result.get("id") == number and result.get("type") == "result":
                if not result.get("success"):
                    raise AppError("Home Assistant declined a request.", 503)
                return result.get("result")

    async def is_admin(self, user: str) -> bool:
        async with self.socket() as ws:
            users = await self.call(ws, 1, "config/auth/list")
            return any(
                row["id"] == user and row["is_active"] and not row.get("system_generated")
                and (row["is_owner"] or "system-admin" in row["group_ids"])
                for row in users
            )

    async def catalog(self) -> list[Entity]:
        async with self.socket() as ws:
            states = await self.call(ws, 1, "get_states")
            registry = await self.call(ws, 2, "config/entity_registry/list")
        by_id = {entry["entity_id"]: entry for entry in registry}
        return sorted(
            (entity for state in states
             if (entity := entity_from_state(state, by_id.get(state["entity_id"])))),
            key=lambda entity: (entity.name.casefold(), entity.id),
        )

    async def change(self, entity: Entity, desired: str, is_allowed) -> dict:
        if not entity.writable or desired not in {"on", "off"}:
            raise AppError("Only registered lights and switches support on/off.", 403)

        async with self.socket() as ws:
            entry = await self.call(ws, 1, "config/entity_registry/get", entity_id=entity.id)
            if entry["id"] != entity.identity or entry.get("hidden_by") or entry.get("disabled_by"):
                raise AppError("The device changed. Start a new request.", 409)
            states = await self.call(ws, 2, "get_states")
            existing = next((row for row in states if row["entity_id"] == entity.id), None)
            if not existing or existing["state"] not in {"on", "off"}:
                raise AppError("The device is unavailable. No command was sent.", 409)
            if not is_allowed():
                raise AppError("Write access to this device was revoked.", 403)
            if existing["state"] == desired:
                return {"outcome": "already_set", "state": desired}

            try:
                await asyncio.wait_for(
                    self.call(ws, 3, "call_service", domain=entity.domain, service=f"turn_{desired}",
                              target={"entity_id": entity.id}), timeout=4,
                )
            except (AppError, OSError, TimeoutError, WebSocketException, ValueError):
                # A missing reply does not tell us whether Core dispatched the action.
                pass

        try:
            async with self.socket() as ws:
                for attempt in range(4):
                    if attempt:
                        await asyncio.sleep(0.35)
                    rows = await self.call(ws, attempt + 1, "get_states")
                    if any(row["entity_id"] == entity.id and row["state"] == desired for row in rows):
                        entry = await self.call(
                            ws, 5, "config/entity_registry/get", entity_id=entity.id
                        )
                        if entry["id"] == entity.identity:
                            return {"outcome": "verified", "state": desired}
                        break
        except AppError:
            pass
        return {"outcome": "unknown", "state": None}

    async def local_pipelines(self, ws=None) -> list[dict]:
        if ws is None:
            async with self.socket() as socket:
                return await self.local_pipelines(socket)
        config = await self.call(ws, 1, "assist_pipeline/pipeline/list")
        registry = await self.call(ws, 2, "config/entity_registry/list")
        wyoming = {entry["entity_id"] for entry in registry if entry.get("platform") == "wyoming"}
        return [
            {"id": pipe["id"], "name": pipe["name"], "language": pipe["language"]}
            for pipe in config["pipelines"]
            if pipe.get("stt_engine") in wyoming and pipe.get("tts_engine") in wyoming
        ]

    async def speech(self, pipeline: str, stage: str, value: str | bytes, rate: int = 16000):
        async with self.socket(timeout=29) as ws:
            available = await self.local_pipelines(ws)
            if not any(item["id"] == pipeline for item in available):
                raise AppError("Select a local Whisper and Piper Assist pipeline in Settings.")
            args = {"sample_rate": rate} if stage == "stt" else {"text": value}
            await ws.send(json.dumps({
                "id": 3, "type": "assist_pipeline/run", "pipeline": pipeline,
                "start_stage": stage, "end_stage": stage, "input": args, "timeout": 23,
            }))
            while True:
                message = json.loads(await ws.recv())
                if message.get("id") != 3:
                    continue
                if message.get("type") == "result" and not message.get("success"):
                    raise AppError("Home Assistant could not start the speech pipeline.", 503)
                event = message.get("event", {})
                name, data = event.get("type"), event.get("data") or {}
                if name == "run-start" and stage == "stt":
                    prefix = bytes([data["runner_data"]["stt_binary_handler_id"]])
                    for offset in range(0, len(value), 8192):
                        await ws.send(prefix + value[offset:offset + 8192])
                    await ws.send(prefix)
                if name == "stt-end":
                    text = data["stt_output"].get("text", "").strip()
                    if text:
                        return text
                if name == "tts-end":
                    return data["tts_output"]["url"]
                if name in {"error", "run-end"}:
                    raise AppError("The local speech engine did not return a result.", 503)

    async def speech_audio(self, pipeline: str, text: str) -> tuple[bytes, str]:
        url = await self.speech(pipeline, "tts", text)
        parsed = urlsplit(url)
        if not re.fullmatch(r"/api/tts_(?:proxy|stream)/[\w.-]+", parsed.path):
            raise AppError("Home Assistant returned an unsupported speech audio URL.", 503)
        # Keep the HA bearer token on the fixed Supervisor origin.
        return await asyncio.to_thread(self._get_audio, parsed.path, parsed.query)

    def _get_audio(self, path: str, query: str) -> tuple[bytes, str]:
        url = CORE + path + (f"?{query}" if query else "")
        try:
            with requests.Session() as client:
                client.trust_env = False
                with client.get(
                    url, headers={"Authorization": f"Bearer {self.token}"},
                    timeout=(4, 20), stream=True, allow_redirects=False,
                ) as response:
                    mime = response.headers.get("Content-Type", "").split(";", 1)[0]
                    if response.status_code != 200 or mime not in {
                        "audio/mpeg", "audio/wav", "audio/x-wav", "audio/ogg", "audio/flac",
                    }:
                        raise AppError("Home Assistant speech playback failed.", 503)
                    audio = bytearray()
                    for chunk in response.iter_content(16384):
                        audio.extend(chunk)
                        if len(audio) > 2 * 1024 * 1024:
                            raise AppError("The speech audio exceeded the playback limit.", 503)
                    return bytes(audio), mime
        except requests.RequestException as error:
            raise AppError("Home Assistant speech playback is unavailable.", 503) from error
