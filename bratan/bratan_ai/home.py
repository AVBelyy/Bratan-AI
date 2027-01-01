import asyncio
import json
import logging
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from datetime import UTC, datetime
from functools import cached_property
from time import monotonic

import requests
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from .context import time_zone
from .controls import SETTINGS, strings
from .entities import (
    ENTITY_ID,
    GROUPED,
    Entity,
    entity_area,
    entity_from_state,
    feature_bits,
    measurements,
    slug,
)
from .errors import AppError
from .home_control import DeviceControl
from .home_recorder import Recorder
from .mcp import HomeContextMCP, HomeSetupMCP
from .search_location import HomeSearchLocation
from .units import Units

CORE = "http://supervisor/core"
CORE_SOCKET = "ws://supervisor/core/websocket"
# A change to these attributes refreshes the inventory.
INVENTORY_ATTRIBUTES = tuple({
    "friendly_name", "device_class", "unit_of_measurement", "options", "event_types",
    "supported_color_modes", *GROUPED,
    *(name for setting in SETTINGS.values() for name in (setting.options, *setting.limits)),
} - {""})
LOGGER = logging.getLogger("uvicorn.error").getChild("home")


class RecorderGate:
    """Home Assistant's recorder serves one history analysis at a time. After a read that timed
    out or failed on HA's side it rests: cancelling a request may not stop HA's query."""

    REST_SECONDS = 30

    def __init__(self):
        self.lock = asyncio.Lock()
        self.rest_until = 0.0

    def resting(self) -> bool:
        return self.rest_until > monotonic()

    def rest(self) -> None:
        self.rest_until = monotonic() + self.REST_SECONDS


class HomeBase(ABC):
    """What the assistant uses of a home. The defaults describe a home without Home Assistant's
    optional services, such as the demo; HomeAssistant provides every one of them."""

    watching = False  # Whether state events keep the snapshot current.
    mcp = None  # Exposed-entity summaries through Home Assistant's MCP server.
    setup_mcp = None  # Registry setup through Home Assistant's MCP server.
    analysis_statistics = analysis_segments = None  # History analysis over the recorder.
    units = Units()  # What the agent is told measurements in.

    def use_units(self, settings: dict) -> None:
        """Tell the agent measurements in the units that the settings choose."""
        self.units = replace(self.units, temperature=settings["temperature_unit"],
                             system=settings["unit_system"])

    @cached_property
    def recorder_gate(self) -> RecorderGate:
        return RecorderGate()

    @cached_property
    def search_location(self) -> HomeSearchLocation:
        return HomeSearchLocation(self)

    def home_coordinates(self) -> tuple[float, float] | None:
        return None

    def home_country(self) -> str:
        return ""

    @abstractmethod
    async def catalog(self) -> list[Entity]:
        """Every entity that the assistant may know of."""

    async def refresh(self, *, force=False) -> None:
        """Read the home again; force skips the freshness checks."""

    async def discovery_profile(self):
        return None

    async def read(self, entity: Entity) -> Entity | None:
        return next((item for item in await self.catalog() if item.identity == entity.identity),
                    None)

    def clock_context(self) -> dict:
        now = datetime.now(UTC)
        return {"now": now.isoformat(), "weekday": f"{now:%A}", "timezone": "UTC"}


class HomeAssistant(DeviceControl, Recorder, HomeBase):
    SETTLE_SECONDS = 1
    ADMIN_SECONDS = 30
    RECONNECT_SECONDS = 5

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
        self._identities: dict[str, str] = {}  # Registry id → entity_id.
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
        self._features: dict[str, int] = {}
        self._unreadable: set[str] = set()  # Entities that the log has named.
        self._admins: dict[str, float] = {}
        self._profile = None
        self._catalog: list[Entity] = []
        self._current: dict[str, tuple] = {}  # What current_value() made, and of what.
        self._fresh = 0.0  # When the last reading began, and when one last failed.
        self._failed = 0.0
        self._watching = False
        self._snapshot_lock = asyncio.Lock()
        self._inventory_write: asyncio.TimerHandle | None = None

    def use_units(self, settings: dict) -> None:
        before = self.units
        super().use_units(settings)
        if self.units != before:
            self._profile = None  # The catalog names the limits of thermostats.

    @asynccontextmanager
    async def socket(self, timeout: int = 10, maximum: int = 16 * 1024 * 1024):
        try:
            async with asyncio.timeout(timeout):
                ws = await connect(CORE_SOCKET, proxy=None, open_timeout=5, close_timeout=1,
                                   max_size=maximum)
                try:
                    greeting = json.loads(await ws.recv())
                    if greeting.get("type") != "auth_required":
                        raise AppError("Home Assistant authentication is unavailable.", 503)
                    await ws.send(json.dumps({"type": "auth", "access_token": self.token}))
                    if json.loads(await ws.recv()).get("type") != "auth_ok":
                        raise AppError("Home Assistant authentication failed.", 503)
                    yield ws
                finally:  # Nobody has to wait for Home Assistant to agree.
                    self.background(ws.close())
        except (OSError, TimeoutError, WebSocketException, ValueError) as error:
            raise AppError("Home Assistant is temporarily unavailable.", 503) from error

    @staticmethod
    async def call(ws, number: int, command: str, **fields):
        await ws.send(json.dumps({"id": number, "type": command, **fields}))
        while True:
            result = json.loads(await ws.recv())
            if result.get("id") == number and result.get("type") == "result":
                if not result.get("success"):
                    raise AppError("Home Assistant declined a request.", 503,
                                   code=(result.get("error") or {}).get("code"))
                return result.get("result")

    async def questions(self, commands: list[dict]) -> list[dict]:
        """Home Assistant's whole answers to these commands, with its own words for an error."""
        answers = {}
        async with self.socket() as ws:
            for number, command in enumerate(commands):
                await ws.send(json.dumps({"id": number + 1, **command}))
            while len(answers) < len(commands):
                answer = json.loads(await ws.recv())
                answers[answer["id"]] = answer
        return [answers[number + 1] for number in range(len(commands))]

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

    def _current_enough(self) -> bool:
        return bool(self._fresh) and (
            self._watching or asyncio.get_running_loop().time() - self._fresh < 15)

    async def refresh(self, *, force=False) -> None:
        # Nobody waits for a reading that only events asked for.
        if not force and self._current_enough():
            return
        asked = asyncio.get_running_loop().time()
        async with self._snapshot_lock:
            # One reading is for all who wait: they do not ask a slow Home Assistant in turn.
            if self._fresh >= asked or not force and self._current_enough():
                return
            if self._failed >= asked:
                raise AppError("Home Assistant is temporarily unavailable.", 503)
            now = asyncio.get_running_loop().time()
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
                    await self._add_aliases(ws, registry)
            except AppError:
                self._failed = asyncio.get_running_loop().time()
                raise
            finally:
                replay, self._replay = self._replay, None
            self._states = {row["entity_id"]: row for row in states}
            for key, row in self._states.items():
                self.learn_features(key, row.get("attributes", {}))
            self._registry = {row["entity_id"]: row for row in registry}
            self._identities = {row["id"]: row["entity_id"] for row in registry if row.get("id")}
            self._devices = {row["id"]: row for row in devices}
            self._areas = {row["area_id"]: row for row in areas}
            self._services = services if isinstance(services, dict) else {}
            system = self._config.get("unit_system") or {}
            self.units = replace(
                self.units, home_temperature=system.get("temperature", self.units.home_temperature),
                home_system="us" if system.get("length") == "mi" else "metric")
            for data in replay:
                self.apply_state_event(data)
            self._fresh = now
            if self._inventory_write:
                self._inventory_write.cancel()
            self.publish_inventory()

    async def _add_aliases(self, ws, registry: list[dict]) -> None:
        """Home Assistant's list of entities leaves out their aliases, so these are asked for, and
        again only for an entry that has changed."""
        asked = []
        for row in registry:
            known = self._registry.get(row["entity_id"], {})
            if "aliases" in known and known.get("modified_at") == row.get("modified_at"):
                row["aliases"] = known["aliases"]
            elif not (row.get("hidden_by") or row.get("disabled_by")):
                asked.append(row)
        if not asked:
            return
        try:
            entries = await self.call(ws, 7, "config/entity_registry/get_entries",
                                      entity_ids=[row["entity_id"] for row in asked])
        except AppError:
            return
        for row in asked:  # None among them stands for the entity's name.
            row["aliases"] = strings((entries.get(row["entity_id"]) or {}).get("aliases"), 20)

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
                            complete = complete and (
                                getattr(error, "code", None) == "config_not_found"
                            )
                            continue
                        if isinstance(config, dict):
                            found = dashboard_entities(config, path or "lovelace")
                            for entity_id, views in found.items():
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
        self._current = {}
        if self.inventory:
            try:
                self.inventory.update(self.inventory_snapshot(), self._profile.export())
            except OSError:
                LOGGER.warning("Could not update inventory export. Retrying.")
                self.schedule_inventory()

    def schedule_inventory(self):
        if self._inventory_write is None:
            self._inventory_write = asyncio.get_running_loop().call_later(2, self.publish_inventory)

    def learn_features(self, key: str, attributes: dict) -> bool:
        """Whether a device shows a feature for the first time. Some come and go: a player may
        offer to pause only while it plays. The catalog keeps every one that the device has had,
        so that the model's cached prompt does not change with them, and each command is checked
        against those of the moment."""
        known = self._features.get(key, 0)
        self._features[key] = known | feature_bits(attributes)
        return self._features[key] != known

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
        if self.learn_features(key, after) or old is None or any(
                before.get(field) != after.get(field) for field in INVENTORY_ATTRIBUTES):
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
            area_id, area = entity_area(registry, self._devices, self._areas)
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
                "device_class": (
                    attributes.get("device_class") or registry.get("device_class") or ""
                ),
                "unit": attributes.get("unit_of_measurement"),
                "enabled": not bool(registry.get("disabled_by")),
                "hidden": bool(registry.get("hidden_by")),
                "aliases": list(registry.get("aliases") or []),
                "dashboard": sorted(self._dashboard.get(key, ())),
            })
        return rows

    async def catalog(self) -> list[Entity]:
        profile = await self.discovery_profile()
        return [now for item in profile.entities if item.id in self._states
                and (now := self.readable(item.id, self.current_value, item))]

    def speaker_room(self, entity_id: str) -> str | None:
        """Use the current registry snapshot, including entities hidden from the agent catalog."""
        return entity_area(self._registry.get(entity_id), self._devices, self._areas)[1].get("name")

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
        area = entity_area(self._registry.get(entity_id), self._devices, self._areas)[1]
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

    def readable(self, key: str, build, *given) -> Entity | None:
        """What build makes of an entity, or None for one whose state makes no sense: no single
        integration may take the rest of the home away."""
        try:
            return build(*given)
        except Exception:
            if key not in self._unreadable:
                self._unreadable.add(key)
                LOGGER.exception("the state of %s makes no sense", key)
            return None

    def current_value(self, item):
        """The entity as it is now. A new state is always a new row, so the same row, entity and
        units give the same result: a turn reads the whole home, and most of it has not changed."""
        state = self._states[item.id]
        row, units, source, current = self._current.get(item.id, (None,) * 4)
        if row is state and units == self.units and (item is source or item is current):
            return current
        attrs = state.get("attributes", {})
        current = replace(item, **measurements(state, self.units),
                          changed=state.get("last_changed"), updated=state.get("last_updated"),
                          observed_at=next((attrs[key]
                                            for key in ("measurement_timestamp", "measured_at")
                                            if isinstance(attrs.get(key), str)), None))
        self._current[item.id] = state, self.units, item, current
        return current

    def clock_context(self):
        zone, timezone = time_zone(self._config.get("time_zone", "UTC"))
        now = datetime.now(zone)
        return {"now": now.isoformat(), "weekday": f"{now:%A}", "timezone": timezone}

    def home_coordinates(self) -> tuple[float, float] | None:
        zone = self._states.get("zone.home", {}).get("attributes", {})
        for source in (zone, self._config):
            latitude, longitude = source.get("latitude"), source.get("longitude")
            if (type(latitude) in (float, int) and type(longitude) in (float, int)
                    and -90 <= latitude <= 90 and -180 <= longitude <= 180):
                return latitude, longitude
        return None

    def home_country(self) -> str:
        code = self._config.get("country")
        if isinstance(code, str) and len(code) == 2 and code.isascii() and code.isalpha():
            return code.upper()
        return ""

    def _entity(self, key: str, overrides: dict) -> Entity | None:
        """The one way an entity is built: Home Assistant's state and registries, then the
        user's Inventory overrides and the dashboards that show it."""
        item = entity_from_state(self._states[key], self._registry.get(key), self._devices,
                                 self._areas, self._services, self.units,
                                 self._features.get(key))
        if not item:
            return None
        override = overrides.get(item.identity, {})
        return replace(item, name=override.get("label") or item.name,
                       area=override.get("area") or item.area,
                       note=override.get("note") or "",
                       camera_power=override.get("camera_power") or "",
                       dashboard=tuple(sorted(self._dashboard.get(key, ()))))

    def _overrides(self) -> dict:
        return self.inventory.overrides() if self.inventory else {}

    def catalog_snapshot(self) -> list[Entity]:
        overrides = self._overrides()
        items = [item for key in self._states
                 if (item := self.readable(key, self._entity, key, overrides))]
        return sorted(items, key=lambda entity: (entity.name.casefold(), entity.id))

    async def read(self, entity: Entity) -> Entity | None:
        await self.refresh(force=not self._watching)
        reference = self._identities.get(entity.identity, entity.id)
        if reference not in self._states:
            return None
        current = self.readable(reference, self._entity, reference, self._overrides())
        return current if current and current.identity == entity.identity else None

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
                    LOGGER.info("home event=followed")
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
            except Exception:  # It must be followed again whatever ended that.
                LOGGER.exception("the home could not be followed")
            finally:
                if self._watching:
                    LOGGER.info("home event=lost")
                self._watching = False
                self._fresh = 0.0
            await asyncio.sleep(self.RECONNECT_SECONDS)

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
                mime = response.headers.get("Content-Type", "").partition(";")[0].lower()
                return bytes(data), mime
        except requests.RequestException as error:
            raise AppError("Home Assistant could not provide this reading.", 503) from error

    async def snapshot(self, identity: str) -> tuple[bytes, str]:
        await self.refresh(force=not self._watching)
        matches = [key for key, row in self._registry.items() if key.startswith("camera.")
                   and row.get("id") == identity
                   and not row.get("hidden_by") and not row.get("disabled_by")]
        if len(matches) != 1 or not ENTITY_ID.fullmatch(matches[0]):
            raise AppError("Choose an enabled camera from the inventory.", 404)
        key = matches[0]
        if self._states.get(key, {}).get("state") not in {"idle", "streaming", "recording", "on"}:
            raise AppError(
                "This camera is off or unavailable. Check its state in Home Assistant.", 409)
        frame, mime = await asyncio.to_thread(
            self.fetch_core, "camera_proxy/" + key, maximum=1_000_000)
        signatures = {"image/jpeg": b"\xff\xd8\xff", "image/png": b"\x89PNG\r\n\x1a\n"}
        if mime not in signatures or not frame.startswith(signatures[mime]):
            raise AppError("Home Assistant did not return a JPEG or PNG frame.", 502)
        return frame, mime
