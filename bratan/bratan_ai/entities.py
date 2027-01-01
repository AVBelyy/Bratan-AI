"""The entity model: what Bratan knows of a Home Assistant entity, built from HA's state and
registries."""

import math
import re
from dataclasses import dataclass

from .controls import SET_BY, UNAVAILABLE, number, offered, shown_color, strings
from .units import FAHRENHEIT, Units, convert, convert_shown, in_unit, whole

ENTITY_ID = re.compile(r"[a-z0-9_]+\.[a-z0-9_]+\Z")
# The attributes that name the members of a group: of Home Assistant's own groups and of Hue, and
# of those that other integrations tell of, such as ZHA and MQTT.
GROUPED = ("entity_id", "group_entities")
READ_ATTRIBUTES = ("brightness", "current_position", "percentage", "current_temperature",
                   "temperature", "current_humidity", "humidity", "hvac_action", "preset_mode",
                   "fan_mode", "color_temp_kelvin")
# Those that a device measures or does by itself, and brightness, which also comes in percent.
NOT_SETTINGS = {"brightness", "current_temperature", "current_humidity", "hvac_action"}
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
    if (volume := number(attributes.get("volume_level"))) is not None:
        values["volume_pct"] = round(volume * 100)
    if domain == "light" and (color := shown_color(attributes)):
        values["color"] = color
    if domain == "humidifier" and isinstance(attributes.get("mode"), str):
        values["mode"] = attributes["mode"][:100]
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
    via: str = ""  # The device that this one is connected through, such as a hub.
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
    # The lowest and highest value of an action, as (action, lowest, highest, unit).
    ranges: tuple[tuple[str, float, float, str], ...] = ()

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
            "availability": self.state != "unavailable",
            "unit": self.unit,
            "last_changed": self.changed,
            "ha_updated_at": self.updated,
            "observed_at": self.observed_at,
            "attributes": dict(self.values),
        }

    def settings(self) -> dict:
        """The state and the values that a later request may want back."""
        return {"state": self.state, **{
            name: value for name, value in self.values if name not in NOT_SETTINGS}}


def entity_area(registry: dict | None, devices=None, areas=None) -> tuple[str, dict]:
    """The entity's own room, else its device's room, as (area_id, area registry row)."""
    registry = registry or {}
    device = (devices or {}).get(registry.get("device_id"), {})
    area_id = registry.get("area_id") or device.get("area_id") or ""
    area = (areas or {}).get(area_id, {})
    return area_id, {"name": area} if isinstance(area, str) else area


def feature_bits(attributes: dict) -> int:
    features = attributes.get("supported_features")
    return features if type(features) is int else 0


def told_ranges(actions: tuple, attributes: dict, units: Units) -> tuple:
    """The limits of what a device can be set to, as (action, lowest, highest, unit): those of a
    temperature in the unit that the agent is told."""
    ranges = []
    for action, service in actions:
        setting = SET_BY.get((action, service))
        if setting is None or not setting.limits:
            continue
        low, high = (attributes[name] for name in setting.limits)
        unit = setting.unit
        if unit == "°":
            shown = attributes.get("temperature_unit") or units.home_temperature
            unit = units.told(shown)
            if unit != shown:  # Home Assistant has rounded them: half a °C or a °F is enough.
                parts = 1 if unit == FAHRENHEIT else 2
                low, high = (round(convert(value, shown, unit) * parts) / parts
                             for value in (low, high))
        ranges.append((action, whole(low), whole(high), unit))
    return tuple(ranges)


def entity_from_state(
    state: dict, registry: dict | None, devices=None, areas=None, services=None, units=AS_SHOWN,
    features=None,
) -> Entity | None:
    """The entity of a state; features are those that it is known for, else those it has now."""
    entity_id = state.get("entity_id", "")
    if not ENTITY_ID.fullmatch(entity_id):
        return None
    attributes = state.get("attributes", {})
    if registry and (registry.get("hidden_by") or registry.get("disabled_by")):
        return None
    registry = registry or {}
    device = (devices or {}).get(registry.get("device_id"), {})
    hub = (devices or {}).get(device.get("via_device_id"), {})
    area_id, area = entity_area(registry, devices, areas)
    domain = entity_id.split(".", 1)[0]
    members = next(filter(None, (strings(attributes.get(name), 101) for name in GROUPED)), ())
    actions, options = (), ()
    if available := (services or {}).get(domain):
        if features is None:
            features = feature_bits(attributes)
        actions, options = offered(domain, attributes, available, features)
    if registry.get("entity_category"):
        actions = ()
    # Keep model context bounded even when an integration exposes arbitrary state strings.
    return Entity(
        id=entity_id,
        identity=registry.get("id") or f"unregistered:{entity_id}",
        name=str(attributes.get("friendly_name") or entity_id)[:120],
        **measurements(state, units),
        changed=state.get("last_changed"),
        area=area.get("name", ""),
        device=device.get("name_by_user") or device.get("name") or "",
        via=hub.get("name_by_user") or hub.get("name") or "",
        model=device.get("model") or "",
        integration=registry.get("platform") or "",
        device_class=str(attributes.get("device_class") or registry.get("device_class") or ""),
        updated=state.get("last_updated"),
        observed_at=next((attributes[k] for k in ("measurement_timestamp", "measured_at")
                          if isinstance(attributes.get(k), str)), None),
        aliases=tuple(alias[:100] for alias in strings(registry.get("aliases"), 20)),
        options=options or strings(attributes.get("options") or attributes.get("event_types"), 40),
        members=members[:100],
        area_id=area_id,
        area_aliases=strings(area.get("aliases"), 20),
        actions=actions,
        ranges=told_ranges(actions, attributes, units),
        device_id=registry.get("device_id") or "",
        category=str(registry.get("entity_category") or "")[:24],
        members_truncated=len(members) > 100,
    )
