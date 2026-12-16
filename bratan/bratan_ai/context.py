"""Compact, query-independent home metadata. Language understanding stays in the model."""

import hashlib
import json
from datetime import UTC, datetime, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .controls import capabilities

CATALOG_BYTES = 96_000


def time_zone(name) -> tuple[tzinfo, str]:
    """A time zone and its name, or UTC when Home Assistant names none that exists."""
    try:
        return ZoneInfo(name), name
    except ZoneInfoNotFoundError, ValueError, TypeError:
        return UTC, "UTC"


def local_reading(reading, timezone):
    """Render authoritative aware timestamps in HA time; preserve historical key names."""
    zone, timezone = time_zone(timezone)
    result = {**reading, "timezone": timezone}
    for key in ("last_changed", "ha_updated_at", "observed_at", "retrieved_at"):
        value = result.get(key)
        if not isinstance(value, str):
            continue
        try:
            stamp = datetime.fromisoformat(value)
            if stamp.tzinfo is not None:
                result[key] = stamp.astimezone(zone).isoformat()
        except ValueError:
            pass
    return result


def entity_handle(entity):
    return identity_handle(entity.identity)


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
        "integration": entity.integration,
        "device_class": entity.device_class,
        "unit": entity.unit,
        "aliases": list(entity.aliases),
        "note": entity.note,
        "dashboard": list(entity.dashboard),
        "actions": capabilities(entity),
        "options": list(entity.options),
        "members": list(entity.members),
        "power_handle": identity_handle(entity.camera_power) if entity.camera_power else None,
    }


def catalog_context(entities, store, *, rooms=(), budget=CATALOG_BYTES):
    """Pack metadata without states, keyword ranking or silently omitted rows."""
    by_id = {entity.id: entity_handle(entity) for entity in entities}
    room_names = {row["name"]: set(row.get("aliases") or ()) for row in rooms}
    for entity in entities:
        if entity.area:
            room_names.setdefault(entity.area, set()).update(entity.area_aliases)
    rows, used = [], 0
    ordered = sorted(entities, key=lambda e: (e.area.casefold(), e.domain, e.name.casefold(), e.id))
    for entity in ordered:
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
        extra = {
            key: value
            for key, value in {
                "aliases": list(entity.aliases),
                "note": entity.note,
                "model": entity.model,
                "integration": entity.integration,
                "dashboard": list(entity.dashboard),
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
        rows.append(row)
        used += size
    by_identity = {entity.identity: entity_handle(entity) for entity in entities}
    return {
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
        "entities": rows,
        "total": len(entities),
        "included": len(rows),
        "complete": len(rows) == len(entities),
        "continuation": None
        if len(rows) == len(entities)
        else "Use find_entities by room/type or offset.",
        "defaults": {
            kind: by_identity[identity]
            for kind, identity in store.default_targets().items()
            if identity in by_identity
        },
    }
