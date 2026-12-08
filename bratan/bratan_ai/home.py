import asyncio
import json
import logging
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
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
INVENTORY_FIELDS = ("friendly_name", "device_class", "unit_of_measurement")
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Entity:
    id: str
    identity: str
    name: str
    state: str
    unit: str | None = None
    changed: str | None = None
    area: str = ""
    device: str = ""
    model: str = ""
    integration: str = ""
    device_class: str = ""
    updated: str | None = None
    observed_at: str | None = None
    note: str = ""
    aliases: tuple[str, ...] = ()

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
            "ha_updated_at": self.updated,
            "observed_at": self.observed_at,
        }


def entity_from_state(state: dict, registry: dict | None, devices=None, areas=None) -> Entity | None:
    entity_id = state.get("entity_id", "")
    if not ENTITY_ID.fullmatch(entity_id):
        return None
    attributes = state.get("attributes", {})
    if registry and (registry.get("hidden_by") or registry.get("disabled_by")):
        return None
    value = str(state.get("state", "unknown"))
    registry = registry or {}
    device = (devices or {}).get(registry.get("device_id"), {})
    area = (areas or {}).get(registry.get("area_id") or device.get("area_id"), "")
    # Keep model context bounded even when an integration exposes arbitrary state strings.
    return Entity(
        id=entity_id,
        identity=registry.get("id") or f"unregistered:{entity_id}",
        name=str(attributes.get("friendly_name") or entity_id)[:120],
        state=value[:160],
        unit=(str(attributes["unit_of_measurement"])[:24]
              if attributes.get("unit_of_measurement") is not None else None),
        changed=state.get("last_changed"),
        area=area,
        device=device.get("name_by_user") or device.get("name") or "",
        model=device.get("model") or "",
        integration=registry.get("platform") or "",
        device_class=attributes.get("device_class") or registry.get("device_class") or "",
        updated=state.get("last_updated"),
        observed_at=next((attributes[k] for k in ("measurement_timestamp", "measured_at")
                          if isinstance(attributes.get(k), str)), None),
        aliases=tuple(str(value)[:100] for value in (registry.get("aliases") or [])[:20]),
    )


class HomeAssistant:
    def __init__(self, token: str, inventory=None):
        self.token = token
        self.inventory = inventory
        self._states: dict[str, dict] = {}
        self._registry: dict[str, dict] = {}
        self._devices: dict[str, dict] = {}
        self._areas: dict[str, str] = {}
        self._fresh = 0.0
        self._watching = False
        self._snapshot_lock = asyncio.Lock()
        self._inventory_write: asyncio.TimerHandle | None = None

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

    async def refresh(self, *, force=False) -> None:
        async with self._snapshot_lock:
            now = asyncio.get_running_loop().time()
            if not force and self._fresh and (self._watching or now - self._fresh < 15):
                return
            async with self.socket() as ws:
                states = await self.call(ws, 1, "get_states")
                registry = await self.call(ws, 2, "config/entity_registry/list")
                devices = await self.call(ws, 3, "config/device_registry/list")
                areas = await self.call(ws, 4, "config/area_registry/list")
            self._states = {row["entity_id"]: row for row in states}
            self._registry = {row["entity_id"]: row for row in registry}
            self._devices = {row["id"]: row for row in devices}
            self._areas = {row["area_id"]: row["name"] for row in areas}
            self._fresh = now
            if self._inventory_write:
                self._inventory_write.cancel()
            self.publish_inventory()

    def publish_inventory(self):
        self._inventory_write = None
        if self.inventory:
            try:
                self.inventory.update(self.inventory_snapshot())
            except OSError:
                LOGGER.warning("Could not update inventory export. Retrying.")
                self.schedule_inventory()

    def schedule_inventory(self):
        if self.inventory and self._inventory_write is None:
            self._inventory_write = asyncio.get_running_loop().call_later(2, self.publish_inventory)

    def apply_state_event(self, data: dict):
        key = data.get("entity_id")
        if not key:
            return
        incoming = data.get("new_state")
        old = self._states.get(key)
        if not incoming:
            if old and (data.get("old_state") or {}).get("last_updated") == old.get("last_updated"):
                self._states.pop(key)
                self.schedule_inventory()
            return
        if old and incoming.get("last_updated", "") < old.get("last_updated", ""):
            return
        self._states[key] = incoming
        before = (old or {}).get("attributes", {})
        after = incoming.get("attributes", {})
        if old is None or any(before.get(field) != after.get(field) for field in INVENTORY_FIELDS):
            self.schedule_inventory()

    def stop(self):
        if self._inventory_write:
            self._inventory_write.cancel()
            self._inventory_write = None

    def inventory_snapshot(self):
        rows = []
        for key in self._states.keys() | self._registry.keys():
            registry = self._registry.get(key, {})
            state = self._states.get(key, {})
            device = self._devices.get(registry.get("device_id"), {})
            attributes = state.get("attributes", {})
            if not ENTITY_ID.fullmatch(key):
                continue
            rows.append({
                "identity": registry.get("id") or f"unregistered:{key}",
                "entity_id": key,
                "label": attributes.get("friendly_name") or registry.get("name")
                or registry.get("original_name") or key,
                "area": self._areas.get(registry.get("area_id") or device.get("area_id"), ""),
                "device": device.get("name_by_user") or device.get("name") or "",
                "model": device.get("model") or "",
                "integration": registry.get("platform") or "",
                "device_class": attributes.get("device_class") or registry.get("device_class") or "",
                "unit": attributes.get("unit_of_measurement"),
                "enabled": not bool(registry.get("disabled_by")),
                "hidden": bool(registry.get("hidden_by")),
                "aliases": list(registry.get("aliases") or []),
            })
        return rows

    async def catalog(self) -> list[Entity]:
        await self.refresh()
        overrides = self.inventory.overrides() if self.inventory else {}
        items = []
        for key, state in self._states.items():
            if key.split(".", 1)[0] not in READ_DOMAINS:
                continue
            item = entity_from_state(state, self._registry.get(key), self._devices, self._areas)
            if item:
                override = overrides.get(item.identity, {})
                items.append(replace(item, name=override.get("label") or item.name,
                                     area=override.get("area") or item.area,
                                     note=override.get("note") or ""))
        return sorted(items, key=lambda entity: (entity.name.casefold(), entity.id))

    async def read(self, entity: Entity) -> Entity | None:
        await self.refresh()
        if not self._watching:
            await self.refresh(force=True)
        reference = next((key for key, value in self._registry.items()
                          if value.get("id") == entity.identity), entity.id)
        state = self._states.get(reference)
        if not state:
            return None
        current = entity_from_state(state, self._registry.get(reference), self._devices, self._areas)
        if not current or current.identity != entity.identity:
            return None
        override = self.inventory.overrides().get(entity.identity, {}) if self.inventory else {}
        return replace(current, name=override.get("label") or current.name,
                       area=override.get("area") or current.area)

    async def watch(self) -> None:
        events = ("state_changed", "entity_registry_updated", "device_registry_updated",
                  "area_registry_updated")
        while True:
            try:
                async with self.socket(timeout=None) as ws:
                    for number, event in enumerate(events, 1):
                        async with asyncio.timeout(5):
                            await self.call(ws, number, "subscribe_events", event_type=event)
                    await self.refresh(force=True)
                    self._watching = True
                    async for raw in ws:
                        event = json.loads(raw).get("event")
                        if not isinstance(event, dict):
                            continue
                        if event.get("event_type") != "state_changed":
                            await self.refresh(force=True)
                            continue
                        self.apply_state_event(event.get("data") or {})
            except AppError:
                pass
            finally:
                self._watching = False
                self._fresh = 0.0
            await asyncio.sleep(5)

    def fetch_core(self, path: str, *, maximum: int, params=None) -> tuple[bytes, str]:
        try:
            with requests.Session() as client:
                client.trust_env = False
                with client.get(
                    CORE + "/api/" + path, params=params, stream=True, timeout=(3, 4),
                    headers={"Authorization": "Bearer " + self.token}, allow_redirects=False,
                ) as response:
                    if response.status_code != 200:
                        raise AppError("Home Assistant could not provide this reading.", 503)
                    data = bytearray()
                    for part in response.iter_content(chunk_size=8192):
                        data.extend(part)
                        if len(data) > maximum:
                            raise AppError("The Home Assistant response exceeded the size limit.", 413)
                    return bytes(data), response.headers.get("Content-Type", "").partition(";")[0].lower()
        except requests.RequestException as error:
            raise AppError("Home Assistant could not provide this reading.", 503) from error

    async def history(self, entity: Entity, hours: int) -> dict:
        current = await self.read(entity)
        if not current:
            raise AppError("This entity is unavailable.", 404)
        end = datetime.now(UTC)
        start = end - timedelta(hours=hours)
        body, _ = await asyncio.to_thread(self.fetch_core, "history/period/" + start.isoformat(),
            maximum=256_000, params={"filter_entity_id": current.id, "end_time": end.isoformat(),
                                      "minimal_response": "", "no_attributes": ""})
        try:
            groups = json.loads(body)
            readings = groups[0] if groups else []
            samples = [{"state": str(row["state"])[:100], "time": row["last_changed"]}
                       for row in readings[-24:]]
        except (ValueError, TypeError, KeyError, IndexError) as error:
            raise AppError("Home Assistant returned an invalid history response.", 502) from error
        return {"name": current.name, "unit": current.unit, "samples": samples,
                "truncated": len(readings) > 24}

    async def snapshot(self, identity: str) -> tuple[bytes, str]:
        await self.refresh(force=True)
        matches = [key for key, row in self._registry.items() if key.startswith("camera.")
                   and row.get("id") == identity and not row.get("hidden_by") and not row.get("disabled_by")]
        if len(matches) != 1 or not ENTITY_ID.fullmatch(matches[0]):
            raise AppError("Choose an enabled camera from the inventory.", 404)
        key = matches[0]
        if self._states.get(key, {}).get("state") not in {"idle", "streaming", "recording", "on"}:
            raise AppError("This camera is off or unavailable. Check its state in Home Assistant.", 409)
        frame, mime = await asyncio.to_thread(self.fetch_core, "camera_proxy/" + key, maximum=1_000_000)
        signatures = {"image/jpeg": b"\xff\xd8\xff", "image/png": b"\x89PNG\r\n\x1a\n"}
        if mime not in signatures or not frame.startswith(signatures[mime]):
            raise AppError("Home Assistant did not return a JPEG or PNG frame.", 502)
        return frame, mime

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
