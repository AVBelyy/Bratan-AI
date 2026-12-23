"""The entity model: what Bratan knows of a Home Assistant entity, built from HA's state and
registries, and how a requested change shows in its state."""

import math
import re
from dataclasses import dataclass

from .controls import state_matches
from .units import Units, convert_shown, in_unit

ENTITY_ID = re.compile(r"[a-z0-9_]+\.[a-z0-9_]+\Z")
UNAVAILABLE = {"unknown", "unavailable"}
READ_ATTRIBUTES = ("brightness", "current_position", "percentage", "current_temperature",
                   "temperature", "current_humidity", "humidity", "hvac_action", "preset_mode",
                   "fan_mode", "color_temp_kelvin")
# These entities show temperatures of their own, in the unit that temperature_unit names or else
# in that of Home Assistant's unit system.
THERMAL = {"climate", "water_heater", "weather"}
AS_SHOWN = Units()


def slug(text: str) -> str:
    """A device name as Home Assistant spells it in a service name, for ASCII names."""
    return re.sub(r"[^a-z0-9]+", "_", re.sub(r"['’]", "", text.casefold())).strip("_")


def reading_attributes(attributes, domain="", units=AS_SHOWN):
    values = {key: value for key in READ_ATTRIBUTES if (value := attributes.get(key)) is not None
              and (type(value) in {int, bool} or type(value) is float and math.isfinite(value)
                   or isinstance(value, str) and len(value) <= 100)}
    brightness = values.get("brightness")
    if type(brightness) in {int, float} and math.isfinite(brightness):
        values["brightness_pct"] = round(brightness * 100 / 255, 1)
    if domain in THERMAL:
        unit = attributes.get("temperature_unit") or units.home_temperature
        for key in ("current_temperature", "temperature"):
            if type(values.get(key)) in {int, float}:
                values[key] = convert_shown(values[key], unit, units.told(unit))
                values["temperature_unit"] = units.told(unit)
    return tuple(values.items())


def measurements(row: dict, units=AS_SHOWN) -> dict:
    """What an entity's state shows, in the units that the agent is told."""
    attributes = row.get("attributes", {})
    device_class = attributes.get("device_class") or ""
    shown = attributes.get("unit_of_measurement")
    shown = str(shown)[:24] if shown is not None else None
    unit = units.told(shown, device_class)
    return {"state": in_unit(str(row.get("state", "unknown")), shown, unit, device_class)[:160],
            "unit": unit, "shown_unit": shown if shown != unit else None,
            "values": reading_attributes(
                attributes, row.get("entity_id", "").split(".", 1)[0], units)}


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
    category: str = ""  # Home Assistant's entity_category: diagnostic, config or none.
    shown_unit: str | None = None  # Home Assistant's unit, if the agent is told another.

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


def entity_area(registry: dict | None, devices=None, areas=None) -> tuple[str, dict]:
    """The entity's own room, else its device's room, as (area_id, area registry row)."""
    registry = registry or {}
    device = (devices or {}).get(registry.get("device_id"), {})
    area_id = registry.get("area_id") or device.get("area_id") or ""
    area = (areas or {}).get(area_id, {})
    return area_id, {"name": area} if isinstance(area, str) else area


def strings(values, limit: int) -> tuple[str, ...]:
    """The first limit strings of an attribute's list; anything else in it is skipped."""
    return tuple(value for value in (values or []) if isinstance(value, str))[:limit]


def entity_from_state(
    state: dict, registry: dict | None, devices=None, areas=None, services=None, units=AS_SHOWN
) -> Entity | None:
    entity_id = state.get("entity_id", "")
    if not ENTITY_ID.fullmatch(entity_id):
        return None
    attributes = state.get("attributes", {})
    if registry and (registry.get("hidden_by") or registry.get("disabled_by")):
        return None
    registry = registry or {}
    device = (devices or {}).get(registry.get("device_id"), {})
    area_id, area = entity_area(registry, devices, areas)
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
    options = strings(attributes.get("options"), 40)
    if "select_option" in available:
        actions.extend((option, "select_option") for option in options)
    # Keep model context bounded even when an integration exposes arbitrary state strings.
    return Entity(
        id=entity_id,
        identity=registry.get("id") or f"unregistered:{entity_id}",
        name=str(attributes.get("friendly_name") or entity_id)[:120],
        **measurements(state, units),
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
        members=strings(attributes.get("entity_id"), 100),
        area_id=area_id,
        area_aliases=strings(area.get("aliases"), 20),
        actions=tuple(actions) if not registry.get("entity_category") else (),
        device_id=registry.get("device_id") or "",
        category=str(registry.get("entity_category") or "")[:24],
        members_truncated=len(attributes.get("entity_id") or []) > 100,
    )


def motions(row: dict, desired, service: str) -> set[str]:
    """The states of a cover or valve on its way to what is asked: opening or closing, either when
    it reports no position to tell them apart, and none for any other change."""
    if isinstance(desired, dict):
        if desired["action"] != "position":
            return set()
        current = row.get("attributes", {}).get("current_position")
        if type(current) not in {int, float}:
            return {"opening", "closing"}
        return {"opening" if desired["value"] > current else "closing"}
    if service == "select_option":
        return set()
    return {"open": {"opening"}, "closed": {"closing"}}.get(desired, set())


def change_outcome(row: dict, desired, service: str) -> str | None:
    """verified, moving for a cover on its way, or None while the change is not visible, as when
    a cover still moves the other way."""
    if state_matches(row, desired, service):
        return "verified"
    return "moving" if row["state"] in motions(row, desired, service) else None


def expected_outcome(row: dict, desired, service: str) -> dict | None:
    """What a device in this state reports for a command that works; None if that is unclear."""
    if state_matches(row, desired, service):
        return {"outcome": "already_set", "state": row["state"]}
    if ways := motions(row, desired, service):
        return {"outcome": "moving", "state": ways.pop()} if len(ways) == 1 else None
    if isinstance(desired, dict):
        desired = "on" if desired["value"] else "off"
    return {"outcome": "verified", "state": desired}
