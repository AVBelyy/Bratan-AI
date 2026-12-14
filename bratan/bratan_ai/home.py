import asyncio
import json
import logging
import math
import re
from contextlib import asynccontextmanager, contextmanager, nullcontext, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from .controls import service_plan, state_matches
from .errors import AppError
from .mcp import HomeContextMCP, HomeSetupMCP

CORE = "http://supervisor/core"
CORE_SOCKET = "ws://supervisor/core/websocket"
ENTITY_ID = re.compile(r"[a-z0-9_]+\.[a-z0-9_]+\Z")
UNAVAILABLE = {"unknown", "unavailable"}
INVENTORY_FIELDS = ("friendly_name", "device_class", "unit_of_measurement")
READ_ATTRIBUTES = ("brightness", "current_position", "percentage", "current_temperature",
                   "temperature", "current_humidity", "humidity", "hvac_action", "preset_mode",
                   "fan_mode", "color_temp_kelvin")
LOGGER = logging.getLogger(__name__)


def slug(text: str) -> str:
    """A device name as Home Assistant spells it in a service name, for ASCII names."""
    return re.sub(r"[^a-z0-9]+", "_", re.sub(r"['’]", "", text.casefold())).strip("_")


def reading_attributes(attributes):
    values = {key: value for key in READ_ATTRIBUTES if (value := attributes.get(key)) is not None
              and (type(value) in {int, bool} or type(value) is float and math.isfinite(value)
                   or isinstance(value, str) and len(value) <= 100)}
    brightness = values.get("brightness")
    if type(brightness) in {int, float} and math.isfinite(brightness):
        values["brightness_pct"] = round(brightness * 100 / 255, 1)
    return tuple(values.items())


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
    dashboard: tuple[str, ...] = ()
    options: tuple[str, ...] = ()
    members: tuple[str, ...] = ()
    area_id: str = ""
    area_aliases: tuple[str, ...] = ()
    actions: tuple[tuple[str, str], ...] = ()
    device_id: str = ""
    values: tuple = ()
    members_truncated: bool = False
    camera_power: str = ""

    @property
    def domain(self) -> str:
        return self.id.split(".", 1)[0]

    @property
    def writable(self) -> bool:
        return bool(self.actions) and not self.identity.startswith("unregistered:")

    def reading(self) -> dict:
        return {
            "name": self.name,
            "state": self.state if self.state not in UNAVAILABLE else None,
            "availability": self.state not in UNAVAILABLE,
            "unit": self.unit,
            "last_changed": self.changed,
            "ha_updated_at": self.updated,
            "observed_at": self.observed_at,
            "attributes": dict(self.values),
        }


def entity_from_state(state: dict, registry: dict | None, devices=None, areas=None, services=None) -> Entity | None:
    entity_id = state.get("entity_id", "")
    if not ENTITY_ID.fullmatch(entity_id):
        return None
    attributes = state.get("attributes", {})
    if registry and (registry.get("hidden_by") or registry.get("disabled_by")):
        return None
    value = str(state.get("state", "unknown"))
    registry = registry or {}
    device = (devices or {}).get(registry.get("device_id"), {})
    area_id = registry.get("area_id") or device.get("area_id") or ""
    area = (areas or {}).get(area_id, {})
    if isinstance(area, str):
        area = {"name": area}
    domain = entity_id.split(".", 1)[0]
    available = (services or {}).get(domain, {})
    features = attributes.get("supported_features", 0)
    features = features if type(features) is int else 0
    actions = []
    if {"turn_on", "turn_off"} <= available.keys():
        actions.extend((("on", "turn_on"), ("off", "turn_off")))
    if {f"open_{domain}", f"close_{domain}"} <= available.keys():
        if domain != "cover" or features & 1:
            actions.append(("open", f"open_{domain}"))
        if domain != "cover" or features & 2:
            actions.append(("closed", f"close_{domain}"))
    # Service existence alone is not an entity capability: inspect HA feature metadata.
    modes = attributes.get("supported_color_modes") or []
    if (domain == "light" and "turn_on" in available
            and any(mode not in {"onoff", "unknown"} for mode in modes)):
        actions.append(("brightness", "turn_on"))
    if domain == "cover" and "set_cover_position" in available and features & 4:
        actions.append(("position", "set_cover_position"))
    if domain == "fan" and "set_percentage" in available and features & 1:
        actions.append(("speed", "set_percentage"))
    options = tuple(value for value in (attributes.get("options") or []) if isinstance(value, str))[:40]
    if "select_option" in available:
        actions.extend((option, "select_option") for option in options)
    # Keep model context bounded even when an integration exposes arbitrary state strings.
    return Entity(
        id=entity_id,
        identity=registry.get("id") or f"unregistered:{entity_id}",
        name=str(attributes.get("friendly_name") or entity_id)[:120],
        state=value[:160],
        unit=(str(attributes["unit_of_measurement"])[:24]
              if attributes.get("unit_of_measurement") is not None else None),
        changed=state.get("last_changed"),
        area=area.get("name", ""),
        device=device.get("name_by_user") or device.get("name") or "",
        model=device.get("model") or "",
        integration=registry.get("platform") or "",
        device_class=attributes.get("device_class") or registry.get("device_class") or "",
        updated=state.get("last_updated"),
        observed_at=next((attributes[k] for k in ("measurement_timestamp", "measured_at")
                          if isinstance(attributes.get(k), str)), None),
        aliases=tuple(str(value)[:100] for value in (registry.get("aliases") or [])[:20]),
        options=options,
        members=tuple(value for value in (attributes.get("entity_id") or []) if isinstance(value, str))[:100],
        area_id=area_id,
        area_aliases=tuple(value for value in (area.get("aliases") or []) if isinstance(value, str))[:20],
        actions=tuple(actions) if not registry.get("entity_category") else (),
        device_id=registry.get("device_id") or "",
        values=reading_attributes(attributes),
        members_truncated=len(attributes.get("entity_id") or []) > 100,
    )


def change_outcome(row: dict, desired, service: str) -> str | None:
    """verified, moving for a cover on its way, or None while the change is not visible."""
    if state_matches(row, desired, service):
        return "verified"
    if ((desired in ("open", "closed") or isinstance(desired, dict) and desired["action"] == "position")
            and row["state"] in {"opening", "closing"}):
        return "moving"
    return None


class HomeAssistant:
    SETTLE_SECONDS = 1
    REPORT_SECONDS = 1.5
    ADMIN_SECONDS = 30

    def __init__(self, token: str, inventory=None):
        self.token = token
        self.mcp = HomeContextMCP(token)
        self.http = requests.Session()  # Core's REST API, kept alive between reads.
        self.http.trust_env = False
        self.setup_mcp = HomeSetupMCP(token)
        self.setup_lock = asyncio.Lock()
        self.inventory = inventory
        self._states: dict[str, dict] = {}
        self._registry: dict[str, dict] = {}
        self._devices: dict[str, dict] = {}
        self._areas: dict[str, dict] = {}
        self._services: dict[str, dict] = {}
        self._config: dict = {}
        self._dashboard: dict[str, set[str]] = {}
        self._dashboard_due = 0.0
        self._dashboard_known = False
        self._dashboard_lock = asyncio.Lock()
        self._replay: list[dict] | None = None
        self._dirty: set[str] = set()
        self._settling: dict[str, asyncio.Task] = {}
        self._tasks: set[asyncio.Task] = set()
        self._waiters: dict[str, set[asyncio.Queue]] = {}
        self._admins: dict[str, float] = {}
        self._profile = None
        self._catalog: list[Entity] = []
        self._fresh = 0.0
        self._watching = False
        self._snapshot_lock = asyncio.Lock()
        self._inventory_write: asyncio.TimerHandle | None = None
        self.analysis_lock = asyncio.Lock()

    @asynccontextmanager
    async def socket(self, timeout: int = 10, maximum: int = 16 * 1024 * 1024):
        try:
            async with asyncio.timeout(timeout):
                async with connect(
                    CORE_SOCKET, proxy=None, open_timeout=5, close_timeout=1,
                    max_size=maximum,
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
                    error = AppError("Home Assistant declined a request.", 503)
                    error.code = (result.get("error") or {}).get("code")
                    raise error
                return result.get("result")

    async def is_admin(self, user: str) -> bool:
        # Each dashboard request checks its user: a confirmed administrator is trusted for
        # ADMIN_SECONDS, while any other answer is checked again on the next request.
        loop = asyncio.get_running_loop()
        if self._admins.get(user, 0.0) > loop.time():
            return True
        async with self.socket() as ws:
            users = await self.call(ws, 1, "config/auth/list")
        admin = any(
            row["id"] == user and row["is_active"] and not row.get("system_generated")
            and (row["is_owner"] or "system-admin" in row["group_ids"])
            for row in users
        )
        if admin:
            self._admins[user] = loop.time() + self.ADMIN_SECONDS
        else:
            self._admins.pop(user, None)
        return admin

    @property
    def watching(self) -> bool:
        """Whether state and registry events keep the snapshot current."""
        return self._watching

    async def refresh(self, *, force=False) -> None:
        async with self._snapshot_lock:
            now = asyncio.get_running_loop().time()
            if not force and self._fresh and (self._watching or now - self._fresh < 15):
                return
            # The watcher keeps applying state events while the snapshot is read; they are
            # applied again to the new snapshot, which skips the ones it already contains.
            self._replay = []
            try:
                async with self.socket() as ws:
                    states = await self.call(ws, 1, "get_states")
                    registry = await self.call(ws, 2, "config/entity_registry/list")
                    devices = await self.call(ws, 3, "config/device_registry/list")
                    areas = await self.call(ws, 4, "config/area_registry/list")
                    try:
                        services = await self.call(ws, 5, "get_services")
                    except AppError:
                        services = self._services
                    try:
                        self._config = await self.call(ws, 6, "get_config")
                    except AppError:
                        pass
            finally:
                replay, self._replay = self._replay, None
            self._states = {row["entity_id"]: row for row in states}
            self._registry = {row["entity_id"]: row for row in registry}
            self._devices = {row["id"]: row for row in devices}
            self._areas = {row["area_id"]: row for row in areas}
            self._services = services if isinstance(services, dict) else {}
            for data in replay:
                self.apply_state_event(data)
            self._fresh = now
            if self._inventory_write:
                self._inventory_write.cancel()
            self.publish_inventory()

    async def refresh_dashboards(self, *, force=False):
        from .discovery import dashboard_entities

        # Callers that arrive during discovery wait for its result rather than starting another.
        async with self._dashboard_lock:
            now = asyncio.get_running_loop().time()
            if not force and now < self._dashboard_due:
                return
            self._dashboard_due = now + 30  # Retried this soon if Home Assistant is starting.
            try:
                async with self.socket() as ws:
                    dashboards = await self.call(ws, 1, "lovelace/dashboards/list")
                    paths = [row["url_path"] for row in dashboards if row.get("url_path")][:12]
                    discovered, complete = {}, True
                    for number, path in enumerate([*paths, None], 2):
                        try:
                            config = await self.call(ws, number, "lovelace/config",
                                                     **({"url_path": path} if path else {}))
                        except AppError as error:
                            # An auto-generated dashboard has no saved configuration.
                            complete = complete and getattr(error, "code", None) == "config_not_found"
                            continue
                        if isinstance(config, dict):
                            for entity_id, views in dashboard_entities(config, path or "lovelace").items():
                                discovered.setdefault(entity_id, set()).update(views)
            except AppError:
                LOGGER.info("Lovelace discovery unavailable. Using entity registry metadata.")
                return
            if complete:
                self._dashboard_due = now + 180
            elif self._dashboard_known:
                return  # Keep the known placement until every dashboard answers again.
            self._dashboard_known = True
            if discovered != self._dashboard:
                self._dashboard = discovered
                self.schedule_inventory()
                self._profile = None

    def background(self, coroutine) -> asyncio.Task:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def after_events(self, name: str):
        """Read registries or dashboards again once a burst of change events settles."""
        self._dirty.add(name)
        task = self._settling.get(name)
        if task is None or task.done():
            self._settling[name] = self.background(self._settle(name))

    async def _settle(self, name: str):
        while name in self._dirty:
            await asyncio.sleep(self.SETTLE_SECONDS)
            self._dirty.discard(name)
            if name == "dashboards":
                await self.refresh_dashboards(force=True)
                continue
            try:
                await self.refresh(force=True)
            except AppError:
                # The next turn reads Home Assistant itself instead of trusting the snapshot.
                self._fresh = 0.0
                return

    def publish_inventory(self):
        from .discovery import DiscoveryProfile

        self._inventory_write = None
        self._catalog = self.catalog_snapshot()
        self._profile = DiscoveryProfile(self._catalog, areas=self._areas.values())
        if self.inventory:
            try:
                self.inventory.update(self.inventory_snapshot(), self._profile.export())
            except OSError:
                LOGGER.warning("Could not update inventory export. Retrying.")
                self.schedule_inventory()

    def schedule_inventory(self):
        if self._inventory_write is None:
            self._inventory_write = asyncio.get_running_loop().call_later(2, self.publish_inventory)

    def apply_state_event(self, data: dict):
        key = data.get("entity_id")
        if not key:
            return
        if self._replay is not None:
            self._replay.append(data)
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
        for queue in self._waiters.get(key, ()):
            queue.put_nowait(incoming)
        before = (old or {}).get("attributes", {})
        after = incoming.get("attributes", {})
        if old is None or any(before.get(field) != after.get(field)
                              for field in (*INVENTORY_FIELDS, "options", "entity_id", "supported_features", "supported_color_modes")):
            self.schedule_inventory()

    def stop(self):
        if self._inventory_write:
            self._inventory_write.cancel()
            self._inventory_write = None
        for task in self._tasks:
            task.cancel()

    def inventory_snapshot(self):
        rows = []
        for key in self._states.keys() | self._registry.keys():
            registry = self._registry.get(key, {})
            state = self._states.get(key, {})
            device = self._devices.get(registry.get("device_id"), {})
            area_id = registry.get("area_id") or device.get("area_id") or ""
            area = self._areas.get(area_id, {})
            attributes = state.get("attributes", {})
            if not ENTITY_ID.fullmatch(key):
                continue
            rows.append({
                "identity": registry.get("id") or f"unregistered:{key}",
                "entity_id": key,
                "label": attributes.get("friendly_name") or registry.get("name")
                or registry.get("original_name") or key,
                "area": area.get("name", ""),
                "area_id": area_id,
                "area_aliases": list(area.get("aliases") or []),
                "device": device.get("name_by_user") or device.get("name") or "",
                "model": device.get("model") or "",
                "integration": registry.get("platform") or "",
                "device_class": attributes.get("device_class") or registry.get("device_class") or "",
                "unit": attributes.get("unit_of_measurement"),
                "enabled": not bool(registry.get("disabled_by")),
                "hidden": bool(registry.get("hidden_by")),
                "aliases": list(registry.get("aliases") or []),
                "dashboard": sorted(self._dashboard.get(key, ())),
            })
        return rows

    async def catalog(self) -> list[Entity]:
        profile = await self.discovery_profile()
        return [self.current_value(item) for item in profile.entities if item.id in self._states]

    def speaker_room(self, entity_id: str) -> str | None:
        """Use the current registry snapshot, including entities hidden from the agent catalog."""
        entity = self._registry.get(entity_id, {})
        device = self._devices.get(entity.get("device_id"), {})
        area = self._areas.get(entity.get("area_id") or device.get("area_id"), {})
        return area.get("name")

    async def voice_speakers(self) -> list[dict]:
        await self.refresh()
        speakers = []
        for entity_id, entry in self._registry.items():
            if (not entity_id.startswith("assist_satellite.") or entry.get("platform") != "esphome"
                    or entry.get("disabled_by")):
                continue
            device = self._devices.get(entry.get("device_id"), {})
            speakers.append({
                "entity_id": entity_id,
                "name": device.get("name_by_user") or device.get("name") or entry.get("name")
                or entry.get("original_name") or entity_id,
                "room": self.speaker_room(entity_id),
            })
        return sorted(speakers, key=lambda item: (
            (item["room"] or "").casefold(), item["name"].casefold(), item["entity_id"],
        ))

    def room_names(self, entity_id: str) -> list[str]:
        """The name of the entity's room, then that room's aliases."""
        entity = self._registry.get(entity_id, {})
        device = self._devices.get(entity.get("device_id"), {})
        area = self._areas.get(entity.get("area_id") or device.get("area_id"), {})
        names = [area.get("name"), *(area.get("aliases") or ())]
        return [name for name in names if isinstance(name, str) and name.strip()]

    def entity_state(self, entity_id: str) -> str | None:
        return (self._states.get(entity_id) or {}).get("state")

    def service_available(self, domain: str, service: str) -> bool:
        return service in (self._services.get(domain) or {})

    async def people(self) -> list[dict]:
        """Household members, each with the Companion app devices that can receive a push.

        A person's device trackers lead to their devices. The legacy notify.mobile_app_<device>
        service accepts push options; a notify entity on the device takes a title and message."""
        await self.refresh()
        notify = self._services.get("notify") or {}
        people = []
        for entity_id, state in self._states.items():
            if not entity_id.startswith("person."):
                continue
            attributes = state.get("attributes") or {}
            phones, seen = [], set()
            for tracker in attributes.get("device_trackers") or ():
                entry = self._registry.get(tracker) or {}
                device_id = entry.get("device_id")
                if entry.get("platform") != "mobile_app" or not device_id or device_id in seen:
                    continue
                seen.add(device_id)
                device = self._devices.get(device_id, {})
                notifiers = sorted(
                    key for key, row in self._registry.items()
                    if key.startswith("notify.") and row.get("device_id") == device_id
                    and not row.get("disabled_by")
                )
                names = [key.split(".", 1)[1] for key in notifiers]
                names += [tracker.split(".", 1)[1], slug(device.get("name") or "")]
                service = next((f"mobile_app_{name}" for name in names
                                if name and f"mobile_app_{name}" in notify), None)
                if service or notifiers:
                    phones.append({
                        "name": device.get("name_by_user") or device.get("name") or tracker,
                        "service": service, "entity": notifiers[0] if notifiers else None,
                    })
            people.append({
                "entity_id": entity_id, "name": attributes.get("friendly_name") or entity_id,
                "user_id": attributes.get("user_id"), "state": state.get("state"),
                "phones": phones,
            })
        return sorted(people, key=lambda person: (person["name"].casefold(), person["entity_id"]))

    async def call_service(self, domain: str, service: str, data: dict | None = None, *,
                           target: dict | None = None) -> None:
        async with self.socket() as ws:
            await self.call(ws, 1, "call_service", domain=domain, service=service,
                            service_data=data or {}, **({"target": target} if target else {}))

    async def discovery_profile(self):
        await self.refresh()
        if not self._dashboard_known:
            await self.refresh_dashboards()
        elif asyncio.get_running_loop().time() >= self._dashboard_due:
            # Later turns use the known placement while dashboards are read again.
            self.background(self.refresh_dashboards())
        if self._profile is None:
            if self._inventory_write:
                self._inventory_write.cancel()
            self.publish_inventory()
        return self._profile

    async def setup_metadata(self, *, labels=False, force=False):
        await self.refresh(force=force)
        entries = []
        if labels:
            async with self.socket() as ws:
                entries = await self.call(ws, 1, "config/label_registry/list")
        return self._devices, self._areas, {row["label_id"]: row for row in entries}

    def current_value(self, item):
        state = self._states.get(item.id, {})
        attrs = state.get("attributes", {})
        return replace(item, state=str(state.get("state", "unavailable"))[:160],
                       values=reading_attributes(attrs),
                       changed=state.get("last_changed"), updated=state.get("last_updated"),
                       observed_at=next((attrs[key] for key in ("measurement_timestamp", "measured_at")
                                         if isinstance(attrs.get(key), str)), None))

    def clock_context(self):
        timezone = self._config.get("time_zone", "UTC")
        try:
            now = datetime.now(ZoneInfo(timezone))
        except (ZoneInfoNotFoundError, ValueError):
            timezone, now = "UTC", datetime.now(UTC)
        return {"now": now.isoformat(), "weekday": f"{now:%A}", "timezone": timezone}

    def catalog_snapshot(self) -> list[Entity]:
        overrides = self.inventory.overrides() if self.inventory else {}
        items = []
        for key, state in self._states.items():
            item = entity_from_state(state, self._registry.get(key), self._devices, self._areas, self._services)
            if item:
                override = overrides.get(item.identity, {})
                items.append(replace(item, name=override.get("label") or item.name,
                                     area=override.get("area") or item.area,
                                     note=override.get("note") or "",
                                     camera_power=override.get("camera_power") or "",
                                     dashboard=tuple(sorted(self._dashboard.get(key, ())))))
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
        current = entity_from_state(state, self._registry.get(reference), self._devices, self._areas, self._services)
        if not current or current.identity != entity.identity:
            return None
        override = self.inventory.overrides().get(entity.identity, {}) if self.inventory else {}
        return replace(current, name=override.get("label") or current.name,
                       area=override.get("area") or current.area)

    async def watch(self) -> None:
        events = ("state_changed", "entity_registry_updated", "device_registry_updated",
                  "area_registry_updated", "service_registered", "service_removed")
        while True:
            try:
                async with self.socket(timeout=None) as ws:
                    for number, event in enumerate(events, 1):
                        async with asyncio.timeout(5):
                            await self.call(ws, number, "subscribe_events", event_type=event)
                    with suppress(AppError, TimeoutError):
                        async with asyncio.timeout(5):
                            await self.call(ws, len(events) + 1, "subscribe_events",
                                            event_type="lovelace_updated")
                    await self.refresh(force=True)
                    await self.refresh_dashboards(force=True)
                    self._watching = True
                    async for raw in ws:
                        event = json.loads(raw).get("event")
                        if not isinstance(event, dict):
                            continue
                        kind = event.get("event_type")
                        if kind == "state_changed":
                            self.apply_state_event(event.get("data") or {})
                        else:
                            # Registry and service events arrive in bursts, for example when
                            # an integration reloads: read Home Assistant once they settle.
                            self.after_events("dashboards" if kind == "lovelace_updated"
                                              else "registries")
            except AppError:
                pass
            finally:
                self._watching = False
                self._fresh = 0.0
            await asyncio.sleep(5)

    def fetch_core(self, path: str, *, maximum: int, params=None) -> tuple[bytes, str]:
        try:
            with self.http.get(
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

    async def history(self, entity: Entity, hours: int | None = None, *, start=None, end=None) -> dict:
        current = await self.read(entity)
        if not current:
            raise AppError("This entity is unavailable.", 404)
        now = datetime.now(UTC)
        try:
            if (hours is None and start is None or hours is not None
                    and (type(hours) is not int or not 1 <= hours <= 168 or start is not None)):
                raise ValueError
            end = datetime.fromisoformat(end) if end else now
            start = datetime.fromisoformat(start) if start else end - timedelta(hours=hours)
            if (not start.tzinfo or not end.tzinfo or start >= end
                    or end - start > timedelta(hours=168) or end > now + timedelta(minutes=1)):
                raise ValueError
        except (ValueError, TypeError) as error:
            raise AppError("Supply start or rolling hours, covering at most seven days with timezone-aware dates. "
                           "Use read_statistics for longer numeric periods or all available time.") from error
        body, _ = await asyncio.to_thread(self.fetch_core, "history/period/" + start.isoformat(),
            maximum=1_000_000, params={"filter_entity_id": current.id, "end_time": end.isoformat(),
                                      "minimal_response": "", "no_attributes": ""})
        try:
            groups = json.loads(body)
            readings = groups[0] if groups else []
            if len(readings) > 24:
                sample = [readings[index * (len(readings) - 1) // 23] for index in range(24)]
            else:
                sample = readings
            samples = [{"state": str(row["state"])[:100], "time": row["last_changed"]} for row in sample]
            numeric = []
            for row in readings:
                try:
                    value = float(row["state"])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    numeric.append(value)
            summary = {"first": {"state": str(readings[0]["state"]), "time": readings[0]["last_changed"]}
                       if readings else None,
                       "last": {"state": str(readings[-1]["state"]), "time": readings[-1]["last_changed"]}
                       if readings else None,
                       "min": min(numeric) if numeric else None, "max": max(numeric) if numeric else None}
        except (ValueError, TypeError, KeyError, IndexError) as error:
            raise AppError("Home Assistant returned an invalid history response.", 502) from error
        return {"name": current.name, "unit": current.unit, "samples": samples,
                "entity_id": current.id, "start": start.isoformat(), "end": end.isoformat(),
                "total_samples": len(readings), "summary": summary, "source": "recorder_history",
                "summary_scope": "all_returned_states", "samples_downsampled": len(readings) > 24}

    async def statistics(self, entity: Entity, scope: str, *, start=None, end=None) -> dict:
        now = datetime.now(UTC)
        try:
            if scope == "all_available":
                if start is not None or end is not None:
                    raise ValueError
                first, last = None, now
            elif scope == "period":
                first = datetime.fromisoformat(start)
                last = datetime.fromisoformat(end) if end else now
                if (not first.tzinfo or not last.tzinfo or first >= last
                        or last > now + timedelta(minutes=1)):
                    raise ValueError
            else:
                raise ValueError
        except (ValueError, TypeError) as error:
            raise AppError("Use scope=all_available with no dates, or scope=period with a timezone-aware "
                           "start and optional end, ending no later than now.") from error

        current = await self.read(entity)
        if not current:
            raise AppError("This entity is unavailable.", 404)
        async with self.socket(timeout=15) as ws:
            metadata = await self.call(ws, 1, "recorder/get_statistics_metadata", statistic_ids=[current.id])
            if not isinstance(metadata, list):
                raise AppError("Home Assistant returned invalid statistics metadata.", 502)
            meta = next((row for row in metadata if isinstance(row, dict)
                         and row.get("statistic_id") == current.id), None)
            if meta is None:
                raise AppError("This sensor has no available statistics. Raw recorded history may still exist; "
                               "this does not establish the period it covers.", 404)
            if meta.get("mean_type", 1 if meta.get("has_mean") else 0) != 1:
                raise AppError("This sensor's statistics do not preserve numeric minima and maxima. "
                               "Use raw history for an explicit period; all-time extrema are not established.", 404)
            unit = meta.get("display_unit_of_measurement", current.unit)
            fields = {"statistic_id": current.id, "types": ["min", "max"]}
            # HA converts stored statistics to the display unit; never relabel stored Fahrenheit as Celsius.
            if meta.get("unit_class") and unit is not None:
                fields["units"] = {meta["unit_class"]: unit}
            if first is not None:
                fields["fixed_period"] = {"start_time": first.isoformat(), "end_time": last.isoformat()}
            # Omitting the period asks HA for all retained statistics, without an invented lower bound.
            recorded = await self.call(ws, 2, "recorder/statistic_during_period", **fields)
        if not isinstance(recorded, dict):
            raise AppError("Home Assistant returned an invalid statistics response.", 502)
        summary = {}
        for key in ("min", "max"):
            value = recorded.get(key)
            if value is not None and (type(value) not in {float, int} or not math.isfinite(value)):
                raise AppError("Home Assistant returned an invalid numeric statistic.", 502)
            summary[key] = value
        sources = [{"source": "recorder_statistics", "summary": dict(summary),
                    "scope": scope, "start": first.isoformat() if first else None,
                    "end": last.isoformat()}]
        limitations = ["Statistics preserve interval extrema, not their exact occurrence timestamps. "
                       "Older period boundaries have hourly resolution; retained short-term boundaries have "
                       "five-minute resolution. Requested dates do not identify the first or last stored record."]
        if any(value is None for value in summary.values()):
            limitations.append("Compiled extrema are missing for this scope. Recent raw states alone cannot "
                               "establish the extrema for the full requested period or all available time.")
        # Statistics are compiled periodically. Read the last hour too, including the unfinished interval.
        recent_start = max(first, last - timedelta(hours=1)) if first else last - timedelta(hours=1)
        try:
            recent = await self.history(current, start=recent_start.isoformat(), end=last.isoformat())
            if recent["unit"] != unit:
                raise AppError("Recent raw history and statistics have different display units.")
            for key, choose in (("min", min), ("max", max)):
                value = recent["summary"][key]
                if value is not None:
                    summary[key] = choose(summary[key], value) if summary[key] is not None else value
            sources.append({"source": "recorder_history", "start": recent["start"], "end": recent["end"],
                            "total_samples": recent["total_samples"], "summary": recent["summary"]})
        except AppError as error:
            limitations.append("Recent raw history could not be combined: " + str(error)
                               + " Extrema cover compiled statistics only; the latest readings may be missing.")
        if all(value is None for value in summary.values()):
            limitations.append("No numeric extrema were returned. This does not establish absence of raw history.")
        return {"name": current.name, "entity_id": current.id, "unit": unit, "scope": scope,
                "start": first.isoformat() if first else None, "end": last.isoformat(),
                "retrieved_at": datetime.now(UTC).isoformat(), "summary": summary,
                "sources": sources, "limitations": limitations}

    async def analysis_statistics(self, entities, start, end, metrics, *, resolution=None):
        """Only the analysis planner calls this, after admitting a bounded plan."""
        rows, metadata = [], []
        async with self.socket(timeout=8, maximum=2_000_000) as ws:
            metas = await self.call(ws, 1, "recorder/get_statistics_metadata",
                                    statistic_ids=[e.id for e in entities])
            if not isinstance(metas, list):
                raise AppError("Invalid Home Assistant statistics metadata.", 502)
            for number, entity in enumerate(entities, 2):
                meta = next((m for m in metas if m.get("statistic_id") == entity.id), None)
                if not meta:
                    raise AppError("Statistics are unavailable for " + entity.name
                                   + ". Raw history may still exist.", 404)
                if (set(metrics) & {"min", "max", "mean"}
                        and meta.get("mean_type", 1 if meta.get("has_mean") else 0) != 1):
                    raise AppError("This statistic does not preserve numeric extrema or arithmetic means.", 422)
                if "change" in metrics and not meta.get("has_sum"):
                    raise AppError("Use change only for a statistic with an accumulated sum.", 422)
                unit = meta.get("display_unit_of_measurement", entity.unit)
                metadata.append({"entity_id": entity.id, "unit": unit})
                fields = {"types": list(metrics)}
                if meta.get("unit_class") and unit is not None:
                    fields["units"] = {meta["unit_class"]: unit}
                if resolution:
                    fields.update(statistic_ids=[entity.id], start_time=start, end_time=end,
                                  period=resolution)
                    result = await self.call(ws, number, "recorder/statistics_during_period", **fields)
                    points = result.get(entity.id, []) if isinstance(result, dict) else None
                    if not isinstance(points, list):
                        raise AppError("Invalid Home Assistant statistics series.", 502)
                    rows.extend({**point, "entity_id": entity.id} for point in points)
                else:
                    fields["statistic_id"] = entity.id
                    fields["fixed_period"] = {"end_time": end}
                    if start is not None:
                        fields["fixed_period"]["start_time"] = start
                    result = await self.call(ws, number, "recorder/statistic_during_period", **fields)
                    if not isinstance(result, dict):
                        raise AppError("Invalid Home Assistant statistic.", 502)
                    rows.append({**result, "entity_id": entity.id})
        return {"rows": rows, "metadata": metadata}

    async def analysis_segments(self, entities, start, end):
        """The HA action applies SQL LIMIT 1001 per entity and rejects truncation."""
        if self._services and "get_history" not in self._services.get("recorder", {}):
            raise AppError("This Home Assistant version lacks bounded recorder.get_history.", 422)
        try:
            async with self.socket(timeout=8, maximum=2_000_000) as ws:
                result = await self.call(ws, 1, "call_service", domain="recorder", service="get_history",
                    service_data={"entity_id": [e.id for e in entities], "start_time": start,
                                  "end_time": end, "allow_truncation": False}, return_response=True)
        except AppError as error:
            if getattr(error, "code", None) == "service_validation_error":
                raise AppError("The bounded raw-history request exceeded HA's record limit or was invalid. "
                               "Narrow the period; no partial history was used.", 413) from error
            raise
        body = result.get("response") if isinstance(result, dict) else None
        if not isinstance(body, dict) or not isinstance(body.get("history"), dict) or body.get("truncated"):
            raise AppError("Home Assistant returned invalid or truncated raw history.", 502)
        if any(not isinstance(points, list) or len(points) > 1001 for points in body["history"].values()):
            raise AppError("Home Assistant raw history exceeded the analysis limit.", 413)
        return body["history"]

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

    async def change(self, entity: Entity, desired, is_allowed) -> dict:
        current = await self.read(entity)
        if not current or current.identity != entity.identity:
            raise AppError("The device changed. Start a new request.", 409)
        if ((current.area_id or current.area) != (entity.area_id or entity.area)
                or set(current.members) != set(entity.members)):
            raise AppError("The device scope changed. Ask for the action again.", 409)
        entity = current
        service, data = service_plan(entity, desired)
        # A live watcher already holds every state and reports the change as an event.
        watched = self._watching
        with self._updates(entity.id) if watched else nullcontext() as updates:
            async with self.socket() as ws:
                entry = await self.call(ws, 1, "config/entity_registry/get", entity_id=entity.id)
                if entry["id"] != entity.identity or entry.get("hidden_by") or entry.get("disabled_by"):
                    raise AppError("The device changed. Start a new request.", 409)
                if watched:
                    existing = self._states.get(entity.id)
                else:
                    states = await self.call(ws, 2, "get_states")
                    existing = next((row for row in states if row["entity_id"] == entity.id), None)
                if (not existing or existing["state"] in UNAVAILABLE or (service == "select_option"
                        and desired not in existing.get("attributes", {}).get("options", []))):
                    raise AppError("The device is unavailable. No command was sent.", 409)
                # Re-admit capabilities from the latest state, including numeric feature flags.
                latest = entity_from_state(existing, entry, self._devices, self._areas, self._services)
                if latest is None or service_plan(latest, desired) != (service, data):
                    raise AppError("The device capabilities changed. Ask again.", 409)
                if not is_allowed():
                    raise AppError("Write access to this device was revoked.", 403)
                if state_matches(existing, desired, service):
                    return {"outcome": "already_set", "state": existing["state"]}
                try:
                    await asyncio.wait_for(
                        self.call(ws, 3, "call_service", domain=entity.domain, service=service,
                                  target={"entity_id": entity.id},
                                  **({"service_data": data} if data else {})), timeout=4,
                    )
                except (AppError, OSError, TimeoutError, WebSocketException, ValueError):
                    # A missing reply does not establish whether Core dispatched the command.
                    pass
            if watched and (result := await self._reported(entity, desired, service, updates)):
                return result
        # Without a report, read the state from Home Assistant itself.
        try:
            async with self.socket() as ws:
                for attempt in range(1 if watched else 4):
                    if attempt:
                        await asyncio.sleep(0.35)
                    rows = await self.call(ws, attempt + 1, "get_states")
                    row = next((row for row in rows if row["entity_id"] == entity.id), None)
                    if row and (outcome := change_outcome(row, desired, service)):
                        entry = await self.call(ws, 5, "config/entity_registry/get", entity_id=entity.id)
                        if entry["id"] == entity.identity:
                            return {"outcome": outcome, "state": row["state"]}
                        break
        except AppError:
            pass
        return {"outcome": "unknown", "state": None}

    @contextmanager
    def _updates(self, entity_id: str):
        """Collect the state events of one entity while a change is under way."""
        queue = asyncio.Queue()
        self._waiters.setdefault(entity_id, set()).add(queue)
        try:
            yield queue
        finally:
            waiters = self._waiters[entity_id]
            waiters.discard(queue)
            if not waiters:
                del self._waiters[entity_id]

    async def _reported(self, entity: Entity, desired, service: str, updates) -> dict | None:
        """The outcome once a state event shows it, or None if none does in time."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.REPORT_SECONDS
        row = self._states.get(entity.id)
        while True:
            if (row and self._registry.get(entity.id, {}).get("id") == entity.identity
                    and (outcome := change_outcome(row, desired, service))):
                return {"outcome": outcome, "state": row["state"]}
            try:
                async with asyncio.timeout(deadline - loop.time()):
                    row = await updates.get()
            except TimeoutError:
                return None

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
