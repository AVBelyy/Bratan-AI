"""Compact, query-independent home metadata. Language understanding stays in the model."""

import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime, tzinfo
from functools import lru_cache
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .controls import capabilities

CATALOG_BYTES = 96_000
# A moment with its offset, as ISO 8601 writes it, with a T or a space before the time.
MOMENT = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:\d\d)")


def time_zone(name) -> tuple[tzinfo, str]:
    """A time zone and its name, or UTC when Home Assistant names none that exists."""
    try:
        return ZoneInfo(name), name
    except ZoneInfoNotFoundError, ValueError, TypeError:
        return UTC, "UTC"


def in_america(timezone: str) -> bool:
    """Whether Mistral's servers in the United States are the near ones."""
    return timezone.startswith("America/")


def in_home_time(data: str, timezone: str) -> str:
    """Data for the model with every moment in Home Assistant's zone. In UTC the evening has the
    next day's date already, which the model then takes for today's."""
    zone, _ = time_zone(timezone)

    def local(moment):
        try:
            return datetime.fromisoformat(moment[0]).astimezone(zone).isoformat(moment[0][10])
        except (ValueError, OverflowError):  # There is no such day, or none before it.
            return moment[0]

    return MOMENT.sub(local, data)


def entity_handle(entity):
    return identity_handle(entity.identity)


@lru_cache(maxsize=20_000)  # Every search and home change goes through the whole home.
def identity_handle(identity):
    return "entity_" + hashlib.sha256(identity.encode()).hexdigest()[:20]


def entity_summary(entity):
    return {
        "handle": entity_handle(entity),
        "entity_id": entity.id,
        "name": entity.name,
        "type": entity.domain,
        "area": entity.area,
        "device": entity.device,
        "connected_via": entity.via,
        "integration": entity.integration,
        "device_class": entity.device_class,
        "unit": entity.unit,
        "aliases": list(entity.aliases),
        "note": entity.note,
        "dashboard": list(entity.dashboard),
        "actions": capabilities(entity),
        "ranges": {action: limits for action, *limits in entity.ranges},
        "options": list(entity.options),
        "members": list(entity.members),
        "power_handle": identity_handle(entity.camera_power) if entity.camera_power else None,
    }


PART_NOTE = (
    "These rows were picked from the whole home, the likeliest first: what the request may mean, "
    "and some that it does not. Call find_entities only for a device that is not among them. "
    "all_here names the types and classes of which every device is listed, at home or in one "
    "room; left_out counts what else there is at home."
)
SECONDARY_NOTE = (
    "Diagnostic and configuration entities (HA entity_category), read-only: read them by "
    "handle; find_entities returns full metadata."
)


def secondary(entity) -> bool:
    """A read-only diagnostic or configuration entity nobody annotated: a short catalog row."""
    return bool(entity.category) and not (capabilities(entity) or entity.aliases or entity.note)


def left_out(entities, home) -> dict:
    """What a catalog of a part of the home tells about the rest."""
    listed, every = (Counter((entity.device_class or entity.domain, entity.area)
                             for entity in some) for some in (entities, home))
    missing, more = every - listed, Counter()
    for (kind, _), count in missing.items():
        more[kind] += count
    here = {f"{kind} in {room}" if kind in more else kind for kind, room in listed
            if kind not in more or room and (kind, room) not in missing}
    return {"note": PART_NOTE, "all_here": sorted(here), "left_out": dict(sorted(more.items()))}


def catalog_context(entities, store, *, rooms=(), budget=CATALOG_BYTES, home=None):
    """Pack metadata without states, keyword ranking or silently omitted rows. A device's model,
    integration and hub appear once, and read-only diagnostic and configuration entities get a
    short row: find_entities returns their full metadata. If these are only the entities that a
    request may mean, the likeliest first, `home` has all of them, for the rooms and for what is
    left out."""
    by_id = {entity.id: entity_handle(entity) for entity in home or entities}
    room_names = {row["name"]: set(row.get("aliases") or ()) for row in rooms}
    for entity in home or entities:
        if entity.area:
            room_names.setdefault(entity.area, set()).update(entity.area_aliases)
    details = {}
    for entity in entities:
        if entity.device and (entity.model or entity.integration):
            details.setdefault(entity.device, set()).add(
                (entity.model, entity.integration, entity.via))
    # Devices are listed by name: one whose entities disagree keeps the details on each row.
    devices = {name: list(next(iter(found))) for name, found in sorted(details.items())
               if len(found) == 1}
    rows, short, used = [], [], 0
    ordered = entities if home else sorted(
        entities, key=lambda e: (e.area.casefold(), e.domain, e.name.casefold(), e.id))
    for entity in ordered:
        brief = secondary(entity)
        if brief:
            row = [entity_handle(entity), entity.name, entity.device, entity.device_class]
        else:
            # Fixed columns avoid repeating a dozen field names for every entity.
            row = [
                entity_handle(entity),
                entity.name,
                entity.domain,
                entity.area,
                entity.device,
                entity.device_class,
                entity.unit,
                capabilities(entity),
            ]
            listed = entity.device in devices
            extra = {
                key: value
                for key, value in {
                    "aliases": list(entity.aliases),
                    "note": entity.note,
                    "model": "" if listed else entity.model,
                    "integration": "" if listed else entity.integration,
                    "connected_via": "" if listed else entity.via,
                    "dashboard": list(entity.dashboard),
                    # A lamp gets as close to a color temperature as it can, whatever is asked.
                    "ranges": {action: limits for action, *limits in entity.ranges
                               if action != "color_temperature"},
                    "options": list(entity.options),
                    # Home Assistant reports group members in no fixed order.
                    "members": sorted(by_id.get(key, key) for key in entity.members),
                    "power_handle": identity_handle(entity.camera_power)
                    if entity.camera_power
                    else None,
                }.items()
                if value
            }
            if extra:
                row.append(extra)
        size = len(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode()) + 1
        if used + size > budget:
            break
        (short if brief else rows).append(row)
        used += size
    by_identity = {entity.identity: entity_handle(entity) for entity in entities}
    included = len(rows) + len(short)
    data = {
        "rooms": [
            {"name": name, "aliases": sorted(aliases)}
            for name, aliases in sorted(room_names.items())
        ],
        "entity_types": sorted({entity.domain for entity in entities}),
        "columns": [
            "handle",
            "name",
            "type",
            "room",
            "device",
            "device_class",
            "unit",
            "actions",
            "details?",
        ],
        "total": len(entities),
        "included": included,
        "complete": included == len(entities),
        "continuation": None
        if included == len(entities)
        else "Use find_entities by room/type or offset.",
        "defaults": {
            kind: by_identity[identity]
            for kind, identity in store.default_targets().items()
            if identity in by_identity
        },
    }
    if home:
        for key in ("entity_types", "total", "included", "complete", "continuation"):
            del data[key]
        data |= left_out(ordered[:included], home)
    used_devices = {row[4] for row in rows} | {row[2] for row in short}
    if listed_devices := {name: row for name, row in devices.items() if name in used_devices}:
        data["devices_columns"] = ["model", "integration", "connected_via"]
        data["devices"] = listed_devices
    data["entities"] = rows
    if short:
        data["secondary_columns"] = ["handle", "name", "device", "device_class"]
        data["secondary"] = short
        data["secondary_note"] = SECONDARY_NOTE
    return data


def catalog_text(entities, store, profile) -> str:
    """The catalog as the model reads it. A profile keeps its text: of what the catalog shows,
    only the entities that Home Assistant has now, their units and the default devices can change
    while the profile stays."""
    shows = [(entity.id, entity.unit) for entity in entities], store.default_targets()
    if profile and profile.catalog and profile.catalog[0] == shows:
        return profile.catalog[1]
    text = json.dumps(
        catalog_context(entities, store, rooms=profile.rooms.values() if profile else ()),
        ensure_ascii=False, separators=(",", ":"))
    if profile:
        profile.catalog = shows, text
    return text
