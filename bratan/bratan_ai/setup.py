"""Resolve Bratan catalog references and call the native HA setup tools."""

import json
import re
import time
from contextlib import suppress
from dataclasses import dataclass

from .context import entity_handle, local_reading
from .errors import AppError
from .journal import HOUSEHOLD
from .toolkit import NULL_STRING, OFFSET, STRING, Tool, enum, function, names

PURPOSE = ("names, rooms, notes and automations in the Home Assistant setup: explaining or editing "
           "them")
SETUP_TOOLS = (
    Tool(
        function(
            "find_home_setup",
            "Find registered HA devices, rooms (including empty rooms), or existing labels. "
            "Use this or find_entities to resolve names and aliases before editing setup. "
            "Results contain exact IDs and, for devices, handles usable by existing entity tools.",
            {"kind": enum("device", "room", "label"), "query": NULL_STRING, "offset": OFFSET},
        ),
        requires=("setup",), purpose=PURPOSE, home=True,
    ),
    Tool(
        function(
            "update_device_setup",
            "On an explicit request, move or rename one registered HA device or add an existing "
            "label. Device is an exact device ID, an exact entity handle/ID on the device, or a "
            "unique exact catalog name or alias. Room and label accept exact IDs or unique names "
            "(including registered room aliases). Use null for unchanged fields. Ask if ambiguous. "
            "Use control_home for ordinary operation and update_room_setup for room changes.",
            {"device": STRING, "room": NULL_STRING, "new_name": NULL_STRING,
             "add_label": NULL_STRING},
        ),
        writes=True, requires=("setup",), purpose=PURPOSE, home=True,
    ),
    Tool(
        function(
            "update_room_setup",
            "On an explicit request, create a Home Assistant room with new_name, or update a "
            "room's name or add one spoken alias while preserving existing aliases. Resolve the "
            "target using its exact room ID, name, or unique alias. Other fields are null.",
            {"operation": enum("create", "update"), "room": NULL_STRING,
             "new_name": NULL_STRING, "add_alias": NULL_STRING},
        ),
        writes=True, requires=("setup",), purpose=PURPOSE, home=True,
    ),
    Tool(
        function(
            "inspect_automation",
            "Read existing automation setup and runs; never runs an automation. List discovers "
            "automation IDs (all other fields null except offset). Config gives triggers, "
            "conditions and actions. Traces lists retained runs; trace reads one exact trace_id "
            "from those runs. For the last three operations, use an exact automation entity ID, "
            "entity handle, or unique exact automation name/alias. Use find_entities with "
            "entity_type=automation to resolve aliases. Use null for unused fields. No stored "
            "trace is not proof it never ran.",
            {"operation": enum("list", "config", "traces", "trace"),
             "automation": NULL_STRING, "trace_id": NULL_STRING, "offset": OFFSET},
        ),
        requires=("setup",), purpose=PURPOSE, home=True,
    ),
)
SETUP_WRITES = names(SETUP_TOOLS, writes=True)
AUTOMATION_ID = re.compile(r"automation\.[a-z0-9_]+")
TRACE_ID = re.compile(r"automation:[a-zA-Z0-9_-]{4,64}")
PRIVATE_FIELD = re.compile(
    r"password|credential|secret|token|api.?key|authorization|cookie|webhook.?id|changed_variables",
    re.IGNORECASE,
)


def text_arg(value, *, optional=False):
    if value is None and optional:
        return None
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 160:
        raise AppError("Use a nonempty name or reference up to 160 characters.")
    return value.strip()


def offset_arg(value):
    if value is None:
        return 0
    if type(value) is not int or value < 0:
        raise AppError("Choose a nonnegative page offset.")
    return value


def unique_match(rows, target, kind):
    if len(rows) != 1:
        message = "is ambiguous; use an exact ID" if rows else "was not found"
        raise AppError(f"The {kind} reference {target!r} {message}.", 409 if rows else 404)
    return rows[0]


def registry_match(rows, target, kind):
    if target in rows:
        return target, rows[target]
    matches = [
        (key, row)
        for key, row in rows.items()
        if any(
            target.casefold() == value.casefold()
            for value in (row.get("name"), row.get("name_by_user"), *(row.get("aliases") or ()))
            if isinstance(value, str)
        )
    ]
    return unique_match(matches, target, kind)


def device_match(devices, entities, target):
    if target in devices:
        return target, devices[target]
    exact = [item for item in entities if target in (entity_handle(item), item.id)]
    if exact:
        device_id = exact[0].device_id
        if device_id not in devices:
            raise AppError("This entity has no registered Home Assistant device.", 404)
        return device_id, devices[device_id]
    key = target.casefold()
    matches = {
        device_id
        for device_id, row in devices.items()
        if key
        in {str(row.get(field) or "").casefold() for field in ("name", "name_by_user", "model")}
    }
    matches.update(
        item.device_id
        for item in entities
        if item.device_id in devices
        and key in {value.casefold() for value in (item.name, *item.aliases)}
    )
    device_id = unique_match(sorted(matches), target, "device")
    return device_id, devices[device_id]


def safe_diagnostics(value):
    if isinstance(value, dict):
        return {
            key: safe_diagnostics(item)
            for key, item in value.items()
            if not PRIVATE_FIELD.search(key)
        }
    if isinstance(value, list):
        return [safe_diagnostics(item) for item in value]
    return value


@dataclass(frozen=True)
class SetupChange:
    tool: str
    arguments: dict
    before: dict
    plan: dict


@dataclass
class SetupConfirmation:
    """A one-turn, session-local request to confirm one exact setup change."""

    tool: str
    arguments: dict
    change: SetupChange
    request: str
    expires: float
    claimed_request_id: str | None = None

    def matches(self, tool, change):
        return (self.claimed_request_id is None and time.monotonic() < self.expires
                and self.tool == tool and self.change == change)

    def claim(self, tool, change, request_id):
        if not self.matches(tool, change):
            raise AppError("Setup confirmation expired or changed. Ask again.", 409)
        self.claimed_request_id = request_id

    def context(self):
        return {"tool": self.tool, "arguments": self.arguments, "plan": self.change.plan}


class HomeSetup:
    def __init__(self, home, *, household=False):
        self.home = home
        self.mcp = home.setup_mcp
        # Only the authenticated paired-speaker transport sets this flag. It authorizes
        # household requests, not arbitrary unauthenticated or non-admin dashboard users.
        self.household = household

    async def find(self, arguments, entities):
        kind = arguments.get("kind")
        if kind not in ("device", "room", "label"):
            raise AppError("Choose device, room or label.")
        query = (text_arg(arguments.get("query"), optional=True) or "").casefold()
        offset = offset_arg(arguments.get("offset"))
        devices, areas, labels = await self.home.setup_metadata(labels=kind == "label")
        rows = []
        if kind == "device":
            by_device = {}
            for item in entities:
                if item.device_id:
                    by_device.setdefault(item.device_id, []).append(item)
            for device_id, device in devices.items():
                related = by_device.get(device_id, [])
                aliases = sorted({alias for item in related for alias in item.aliases})
                rows.append(
                    {
                        "device_id": device_id,
                        "name": device.get("name_by_user") or device.get("name"),
                        "model": device.get("model"),
                        "manufacturer": device.get("manufacturer"),
                        "room": areas.get(device.get("area_id"), {}).get("name"),
                        "aliases": aliases[:20],
                        "entities": [
                            {"handle": entity_handle(e), "name": e.name} for e in related[:8]
                        ],
                    }
                )
        elif kind == "room":
            rows = [
                {"area_id": key, "name": row["name"], "aliases": row.get("aliases", [])}
                for key, row in areas.items()
            ]
        else:
            rows = [{"label_id": key, "name": row["name"]} for key, row in labels.items()]
        id_key = {"device": "device_id", "room": "area_id", "label": "label_id"}[kind]
        matches = sorted(
            (row for row in rows if query in json.dumps(row, ensure_ascii=False).casefold()),
            key=lambda row: ((row.get("name") or "").casefold(), row[id_key]),
        )
        end = offset + 12
        return {
            "matches": matches[offset:end],
            "total": len(matches),
            "next_offset": end if end < len(matches) else None,
        }

    async def settings(self, kind, key):
        result = await self.mcp.call(f"config__get_{kind}_settings", {f"{kind}_id": key})
        settings = result.get("result")
        if not isinstance(settings, dict) or settings.get(f"{kind}_id") != key:
            raise AppError("Home Assistant returned unexpected setup settings.", 502)
        return settings

    async def prepare(self, name, arguments, entities):
        if name == "update_device_setup":
            return await self.prepare_device(arguments, entities)
        return await self.prepare_room(arguments)

    async def prepare_device(self, arguments, entities):
        target = text_arg(arguments.get("device"))
        new_name = text_arg(arguments.get("new_name"), optional=True)
        room = text_arg(arguments.get("room"), optional=True)
        label = text_arg(arguments.get("add_label"), optional=True)
        if not any((new_name, room, label)):
            raise AppError("Choose a new device name, a destination room or a label to add.")
        devices, areas, labels = await self.home.setup_metadata(labels=label is not None)
        key, _ = device_match(devices, entities, target)
        before = await self.settings("device", key)
        updates, changes = {}, {}
        if new_name and new_name != (before.get("name_by_user") or before.get("name")):
            updates["name_by_user"] = changes["new_name"] = new_name
        if room:
            area_id, area = registry_match(areas, room, "room")
            if area_id != before.get("area_id"):
                updates["area_id"] = area_id
                changes["destination_room"] = {
                    "id": area_id,
                    "name": area["name"],
                    "aliases": area.get("aliases", []),
                }
        if label:
            label_id, entry = registry_match(labels, label, "label")
            assigned = set(before.get("labels") or ())
            if label_id not in assigned:
                updates["labels"] = sorted(assigned | {label_id})
                changes["add_label"] = {"id": label_id, "name": entry["name"]}
        plan = {
            "operation": "update Home Assistant device settings",
            "target_reference": target,
            "device_id": key,
            "device_name": before.get("name_by_user") or before.get("name"),
            "device_model": before.get("model"),
            "current_room": areas.get(before.get("area_id"), {}).get("name"),
            "entity_names_and_aliases": sorted(
                {
                    v
                    for item in entities
                    if item.device_id == key
                    for v in (item.name, *item.aliases)
                }
            )[:30],
            "changes": changes,
        }
        return SetupChange(
            "config__update_device_settings", {"device_id": key, **updates}, before, plan
        )

    async def prepare_room(self, arguments):
        operation = arguments.get("operation")
        target = text_arg(arguments.get("room"), optional=True)
        name = text_arg(arguments.get("new_name"), optional=True)
        alias = text_arg(arguments.get("add_alias"), optional=True)
        _, areas, _ = await self.home.setup_metadata()
        if operation == "create" and name and target is None and alias is None:
            matches = [row for row in areas.values() if row["name"].casefold() == name.casefold()]
            plan = {"operation": "create Home Assistant room", "changes": {"new_name": name}}
            if matches:
                return SetupChange("config__create_area", {}, matches[0], {**plan, "changes": {}})
            self.check_room_names(areas, None, [name])
            return SetupChange("config__create_area", {"name": name}, {}, plan)
        if operation != "update" or not target or not (name or alias):
            raise AppError(
                "Create a named room, or choose an existing room to rename or add an alias."
            )
        area_id, _ = registry_match(areas, target, "room")
        before = await self.settings("area", area_id)
        updates, changes = {}, {}
        if name and name != before["name"]:
            updates["name"] = changes["new_name"] = name
        if alias:
            aliases = before.get("aliases") or []
            if alias.casefold() not in {v.casefold() for v in [name or before["name"], *aliases]}:
                updates["aliases"] = sorted([*aliases, alias])
                changes["add_alias"] = alias
        self.check_room_names(areas, area_id, changes.values())
        plan = {
            "operation": "update Home Assistant room settings",
            "area_id": area_id,
            "room_name": before["name"],
            "room_aliases": before.get("aliases", []),
            "target_reference": target,
            "changes": changes,
        }
        return SetupChange(
            "config__update_area_settings", {"area_id": area_id, **updates}, before, plan
        )

    @staticmethod
    def check_room_names(areas, current_id, names):
        proposed = {name.casefold() for name in names}
        for key, room in areas.items():
            if key != current_id and proposed.intersection(
                item.casefold() for item in [room["name"], *(room.get("aliases") or [])]
            ):
                raise AppError("That name already identifies another room.", 409)

    async def execute(self, change, tool, arguments, user, grant, request_id, *,
                      confirmation=None, permission_check=None):
        async with self.home.setup_lock:
            if not (self.household and user == HOUSEHOLD) and not await self.home.is_admin(user):
                raise AppError("A Home Assistant administrator is required.", 403)
            await self.home.refresh(force=True)
            current = await self.prepare(tool, arguments, await self.home.catalog())
            if current != change:
                raise AppError(
                    "Home Assistant settings changed. Check the target and ask again.", 409
                )
            if self.household and user == HOUSEHOLD and (
                confirmation is None or confirmation.claimed_request_id != request_id
                or confirmation.tool != tool or confirmation.change != change
                or time.monotonic() >= confirmation.expires
            ):
                raise AppError("Speaker setup confirmation expired or changed. Ask again.", 409)
            if permission_check is not None and not permission_check():
                raise AppError("This setup tool is no longer enabled.", 403)
            authorization = grant.consume(user, request_id, {"actions": [change.plan]})
            try:
                result = await self.mcp.call(change.tool, change.arguments)
                settings = result.get("result")
                if not isinstance(settings, dict):
                    raise AppError("Home Assistant returned unexpected setup settings.", 502)
                kind = "device" if change.tool == "config__update_device_settings" else "area"
                id_field = f"{kind}_id"
                settings_id = change.arguments.get(id_field, settings.get(id_field))
                if not settings_id or settings.get(id_field) != settings_id:
                    raise AppError("Home Assistant did not confirm the target ID.", 502)
                settings = await self.settings(kind, settings_id)
                for key, value in change.arguments.items():
                    actual = settings.get(key)
                    if isinstance(value, list) and isinstance(actual, list):
                        actual = sorted(actual)
                    if actual != value:
                        raise AppError(
                            "Home Assistant did not confirm the requested settings.", 502
                        )
                await self.home.refresh(force=True)
            except AppError as error:
                # The wire request might have reached HA. Never replay a write automatically.
                with suppress(AppError):
                    await self.home.refresh(force=True)
                return {
                    "status": "unverified",
                    "reason": str(error),
                    "authorization": authorization,
                }
            return {"status": "verified", "settings": settings, "authorization": authorization}

    async def inspect(self, arguments, entities):
        operation = arguments.get("operation")
        target = text_arg(arguments.get("automation"), optional=True)
        trace_id = text_arg(arguments.get("trace_id"), optional=True)
        offset = offset_arg(arguments.get("offset"))
        if operation == "list" and target is None and trace_id is None:
            data = await self.mcp.call("automation__list_automations", {"offset": offset})
        elif operation in ("config", "traces", "trace") and target and offset == 0:
            entity_id = self.automation_id(target, entities)
            if operation == "trace":
                if not trace_id or not TRACE_ID.fullmatch(trace_id):
                    raise AppError("Use a trace ID returned for the chosen automation.")
                data = await self.mcp.call("trace__get_trace", {"trace_id": trace_id})
                if data.get("entity_id") != entity_id:
                    raise AppError("The trace does not belong to the chosen automation.", 409)
            else:
                if trace_id:
                    raise AppError("Select a trace ID only when reading a particular run.")
                native = "automation__get_config" if operation == "config" else "trace__list_traces"
                data = await self.mcp.call(native, {"entity_id": entity_id})
                data = {**data, "entity_id": entity_id}
        else:
            raise AppError("Choose an automation and a diagnostic operation.")
        clean = safe_diagnostics(data)
        timezone = self.home.clock_context()["timezone"]
        for field, timestamps in (
            ("automations", ("last_triggered",)),
            ("traces", ("start", "finish")),
            ("steps", ("timestamp",)),
        ):
            for row in clean.get(field, []):
                self.local_times(row, timestamps, timezone)
        self.local_times(clean, ("start", "finish"), timezone)
        if len(json.dumps(clean, ensure_ascii=False).encode()) > 32_000:
            return {
                "status": "needs_narrowing",
                "source": "ha_mcp",
                "reason": "The configuration or trace exceeds Bratan's diagnostic output limit.",
            }
        if self.home.units.chosen:
            clean["units"] = ("These numbers are in the units that Home Assistant shows. "
                              "find_entities and read_home may give the same device in others.")
        return {"source": "ha_mcp", "timezone": timezone, **clean}

    @staticmethod
    def local_times(row, keys, timezone):
        for key in keys:
            if key in row:
                row[key] = local_reading({"retrieved_at": row[key]}, timezone)["retrieved_at"]

    @staticmethod
    def automation_id(target, entities):
        if AUTOMATION_ID.fullmatch(target):
            return target
        key = target.casefold()
        matches = [
            item.id
            for item in entities
            if item.domain == "automation"
            and (
                entity_handle(item) == target
                or key in {v.casefold() for v in (item.name, *item.aliases)}
            )
        ]
        return unique_match(matches, target, "automation")
