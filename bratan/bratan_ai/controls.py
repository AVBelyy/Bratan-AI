"""What a device can be told to do, by Home Assistant's services and the metadata of its state,
never by words in its name, and how its state shows that it has done it."""

import re
from colorsys import rgb_to_hsv
from dataclasses import dataclass
from math import cos, dist, inf, isfinite, nextafter, pi, sin

from .errors import AppError
from .units import CELSIUS, FAHRENHEIT, convert_shown, whole

UNAVAILABLE = {"unknown", "unavailable"}
# The actions that take no value, and what each makes of a device.
SIMPLE = {"turn_on": "on", "turn_off": "off", "open": "open", "close": "closed",
          "play": "playing", "pause": "paused"}
COLOR = re.compile(r"#[0-9A-Fa-f]{6}\Z")
COLOR_MODES = {"hs", "xy", "rgb", "rgbw", "rgbww"}
EXCLUDED = {
    "camera",
    "lock",
    "alarm_control_panel",
    "button",
    "siren",
    "update",
    "script",
    "automation",
    "scene",
    "input_button",
}


@dataclass(frozen=True)
class Setting:
    """A value that an action gives to a device, in the words of Home Assistant's metadata."""

    service: str
    field: str  # What the service calls the value.
    shown: str = ""  # The attribute that shows it. Without one, the state itself does.
    options: str = ""  # The attribute that lists the values to choose from.
    limits: tuple[str, ...] = ()  # The attributes with the lowest and the highest value.
    step: str = ""  # The attribute with the device's own step.
    unit: str = ""  # %, K, or ° for the unit of the thermostat.
    sent: int = 100  # What 100% is in the service, and in the attribute.
    full: int = 100


TEMPERATURE = Setting("set_temperature", "temperature", "temperature", unit="°",
                      limits=("min_temp", "max_temp"), step="target_temp_step")
HUMIDITY = Setting("set_humidity", "humidity", "humidity", unit="%",
                   limits=("min_humidity", "max_humidity"), step="target_humidity_step")
OPTION = Setting("select_option", "option", options="options")
SETTINGS = {
    ("light", "brightness"): Setting("turn_on", "brightness_pct", "brightness", unit="%",
                                     full=255),
    ("cover", "position"): Setting("set_cover_position", "position", "current_position",
                                   unit="%"),
    ("fan", "speed"): Setting("set_percentage", "percentage", "percentage", unit="%",
                              step="percentage_step"),
    ("media_player", "volume"): Setting("volume_set", "volume_level", "volume_level", unit="%",
                                        sent=1, full=1),
    ("climate", "temperature"): TEMPERATURE,
    ("water_heater", "temperature"): TEMPERATURE,
    ("climate", "humidity"): HUMIDITY,
    ("humidifier", "humidity"): HUMIDITY,
    ("climate", "mode"): Setting("set_hvac_mode", "hvac_mode", options="hvac_modes"),
    ("water_heater", "mode"): Setting("set_operation_mode", "operation_mode", "operation_mode",
                                      options="operation_list"),
    ("humidifier", "mode"): Setting("set_mode", "mode", "mode", options="available_modes"),
    ("fan", "mode"): Setting("set_preset_mode", "preset_mode", "preset_mode",
                             options="preset_modes"),
    ("light", "color"): Setting("turn_on", "rgb_color", "rgb_color"),
    ("light", "color_temperature"): Setting(
        "turn_on", "color_temp_kelvin", "color_temp_kelvin", unit="K",
        limits=("min_color_temp_kelvin", "max_color_temp_kelvin")),
    ("select", "select"): OPTION,
    ("input_select", "select"): OPTION,
}
ACTIONS = tuple(dict.fromkeys((*SIMPLE, *(action for _, action in SETTINGS))))
UNITS = {action: setting.unit for (_, action), setting in SETTINGS.items()}
SET_BY = {(action, setting.service): setting for (_, action), setting in SETTINGS.items()}
# The bits of supported_features without which Home Assistant refuses a command.
NEEDS = {
    ("climate", "turn_on"): 256, ("climate", "turn_off"): 128,
    ("climate", "set_temperature"): 1, ("climate", "set_humidity"): 4,
    ("cover", "open_cover"): 1, ("cover", "close_cover"): 2, ("cover", "set_cover_position"): 4,
    ("fan", "turn_on"): 32, ("fan", "turn_off"): 16,
    ("fan", "set_percentage"): 1, ("fan", "set_preset_mode"): 8,
    ("humidifier", "set_mode"): 1,
    ("media_player", "turn_on"): 128, ("media_player", "turn_off"): 256,
    ("media_player", "media_play"): 16384, ("media_player", "media_pause"): 1,
    ("media_player", "volume_set"): 4,
    ("water_heater", "turn_on"): 8, ("water_heater", "turn_off"): 8,
    ("water_heater", "set_temperature"): 1, ("water_heater", "set_operation_mode"): 2,
}
# Actions of one kind exclude each other, and those that go alone exclude any other.
KINDS = {"play": "playback", "pause": "playback", "color_temperature": "color", "speed": "mode"}
ALONE = {"turn_off", "open", "close"}
# The states that show a command, if they are more than one.
SHOWN_AS = {"media_play": {"playing", "buffering"},
            "media_pause": {"paused", "idle", "off", "standby"}}


def number(value) -> float | None:
    return value if type(value) in {int, float} and isfinite(value) else None


def strings(values, limit: int) -> tuple[str, ...]:
    """The first limit strings of an attribute's list; anything else in it is skipped."""
    return tuple(value for value in (values or []) if isinstance(value, str))[:limit]


def offered(domain: str, attributes: dict, services: dict, features: int) -> tuple:
    """The actions that a device takes, each as what becomes of the device, or as the setting,
    with the service; and the options of its mode or select."""
    found, options = [], ()
    if {"turn_on", "turn_off"} <= services.keys():
        found += [("on", "turn_on"), ("off", "turn_off")]
    found += [("open", f"open_{domain}"), ("closed", f"close_{domain}"),
              ("playing", "media_play"), ("paused", "media_pause")]
    modes = set(attributes.get("supported_color_modes") or ())
    lit = {"brightness": modes - {"onoff", "unknown"}, "color": modes & COLOR_MODES,
           "color_temperature": modes & {"color_temp"}}
    for (kind, action), setting in SETTINGS.items():
        if kind != domain or domain == "light" and not lit[action]:
            continue
        if setting.options and not (options := strings(attributes.get(setting.options), 40)):
            continue
        if None not in [number(attributes.get(name)) for name in setting.limits]:
            found.append((action, setting.service))
    # A service of the domain need not work for this device: its features tell.
    return tuple((name, service) for name, service in found if service in services
                 and not NEEDS.get((domain, service), 0) & ~features), options


def capabilities(entity) -> list[str]:
    if (
        not entity.writable
        or entity.members_truncated
        or entity.domain in EXCLUDED
        or entity.domain == "cover"
        and entity.device_class in {"garage", "door", "gate"}
    ):
        return []
    offers = dict(entity.actions)
    return [action for action in ACTIONS if SIMPLE.get(action, action) in offers]


def control_domain(entity):
    return entity.domain if capabilities(entity) else ""


def checked(action: str, value):
    """An action's value in the form that it takes on any device, or else an AppError."""
    if action in SIMPLE:
        if value is not None:
            raise AppError("This action takes value=null; other settings stay unchanged.")
    elif action in {"mode", "select"}:
        if not isinstance(value, str) or len(value) > 160:
            raise AppError("Choose an exact discovered option.")
    elif action == "color":
        if not isinstance(value, str) or not COLOR.match(value):
            raise AppError("Choose a color as #RRGGBB.")
        value = value.upper()
    else:
        value = None if number(value) is None else whole(value)
        if UNITS[action] == "%":
            if value is None or not 0 <= value <= 100:
                raise AppError("Choose an integer percentage from 0 to 100.")
            # What a device showed can have a fraction, and its least light is not off.
            value = max(round(value), int(value > 0))
        if value is None:
            raise AppError("Choose a number.")
    return value


def desired_value(entity, action: str, value):
    """What an action asks of a device, as labels, receipts and consent plans keep it."""
    if action not in capabilities(entity):
        raise AppError("This entity does not support that action.", 403)
    value = checked(action, value)
    if action in SIMPLE:
        return SIMPLE[action]
    if action in {"mode", "select"} and value not in entity.options:
        raise AppError("Choose an exact discovered option.")
    desired = {"action": action, "value": value}
    for name, low, high, unit in entity.ranges:
        if name != action:
            continue
        if action == "color_temperature":  # As warm or as cold as this lamp gets.
            desired["value"] = round(min(max(value, low), high))
        elif not low <= value <= high:
            raise AppError(f"Choose a {action} from {low} to {value_label(high, unit)}.")
        if unit != "%":
            desired["unit"] = unit
    return value if action == "select" else desired


def value_label(value, unit="%") -> str:
    return value if isinstance(value, str) else f"{value}%" if unit == "%" else f"{value} {unit}"


def action_label(desired) -> str:
    if isinstance(desired, str):
        return desired
    return (desired["action"].replace("_", " ") + " "
            + value_label(desired["value"], desired.get("unit", "%")))


def asked_action(entity, desired) -> str:
    """The action that makes a device what is asked."""
    if isinstance(desired, dict):
        return desired.get("action")
    if entity.domain in {"select", "input_select"}:
        return "select"
    return next((action for action, state in SIMPLE.items() if state == desired), "")


def service_for(entity, desired) -> str:
    """The service that makes a device what is asked, if it still takes that."""
    action = asked_action(entity, desired)
    value = (desired.get("value") if isinstance(desired, dict)
             else desired if action == "select" else None)
    if desired_value(entity, action, value) != desired:
        raise AppError("The device or its units changed. Ask for the action again.", 409)
    return dict(entity.actions)[SIMPLE.get(action, action)]


def native_value(desired, row: dict, home_unit: str):
    """What is asked of a device, a temperature in the unit in which Home Assistant takes it."""
    if setting_of(desired) != "temperature":
        return desired
    attributes, unit, value = row.get("attributes", {}), desired["unit"], desired["value"]
    to = attributes.get("temperature_unit") or home_unit
    if to == unit:
        return desired
    away = inf if value > 0 else -inf
    result = scaled(value, to)
    # Home Assistant converts it once more, to the device's unit, and there may be no fraction for
    # the device to cut off: 22 °C would arrive as 21.999999999999996 by way of 71.6 °F.
    while abs(scaled(result, unit)) < abs(value):
        result = nextafter(result, away)
    low, high = (number(attributes.get(name)) for name in TEMPERATURE.limits)
    if low is not None and high is not None:
        result = min(max(result, low), high)
    return {**desired, "value": result, "unit": to}


def scaled(degrees: float, to: str) -> float:
    """°C in °F or °F in °C, as Home Assistant converts them."""
    return degrees * 1.8 + 32 if to == FAHRENHEIT else (degrees - 32) / 1.8


def service_data(desired, service: str) -> dict:
    """What the service is told."""
    if isinstance(desired, str):
        return {"option": desired} if service == "select_option" else {}
    setting, value = SET_BY[desired["action"], service], desired["value"]
    if desired["action"] == "color":
        value = list(bytes.fromhex(value[1:]))
    elif setting.sent != 100:
        value = value * setting.sent / 100
    return {setting.field: value}


def contradictory(actions: list) -> bool:
    """Whether one device cannot get all of these changes in one plan, (action, value) each."""
    kinds = [KINDS.get(action, action) for action, _ in actions]
    return len(kinds) > 1 and (len(set(kinds)) < len(kinds) or ("mode", "off") in actions
                               or any(action in ALONE for action, _ in actions))


def in_order(changes: dict) -> list[tuple[str, list]]:
    """The commands that make the changes of one device, (desired, service) by any key, as each
    service with the keys that it covers. Power comes first, then the mode, as other settings may
    belong to it. What one service takes goes in one command, and a thermostat is on in any mode."""
    def rank(key):
        desired, _ = changes[key]
        return 0 if desired == "on" else 1 if setting_of(desired) == "mode" else 2

    commands = {}
    for key in sorted(changes, key=rank):
        commands.setdefault(changes[key][1], []).append(key)
    if "set_hvac_mode" in commands and "turn_on" in commands:
        commands["set_hvac_mode"] += commands.pop("turn_on")
    return list(commands.items())


def setting_of(desired) -> str:
    """Which setting a change gives a value, or "" for one without a value and for an option."""
    return desired["action"] if isinstance(desired, dict) else ""


def shown_color(attributes: dict) -> str | None:
    """The color of a light as #RRGGBB, unless its light is white, of a color temperature."""
    rgb = attributes.get("rgb_color")
    if (attributes.get("color_mode") in COLOR_MODES and isinstance(rgb, (list, tuple))
            and len(rgb) == 3 and all(type(part) is int and 0 <= part <= 255 for part in rgb)):
        return f"#{bytes(rgb).hex().upper()}"
    return None


def shown_value(row: dict, desired: dict, service: str):
    """What a device shows of a setting, in the terms in which it is asked; None for nothing."""
    setting, attributes = SET_BY[desired["action"], service], row.get("attributes", {})
    if desired["action"] == "color":
        return shown_color(attributes)
    value = attributes.get(setting.shown) if setting.shown else row.get("state")
    if setting.options:
        return value if isinstance(value, str) else None
    value = number(value)
    return value if value is None or setting.full == 100 else value * 100 / setting.full


def shown_label(row: dict, desired, asked, service: str) -> dict:
    """What a device shows instead of what was asked of it, in the unit in which it was asked."""
    if isinstance(desired, str) or not SET_BY[desired["action"], service].shown:
        return {}  # Its state says it all.
    value, unit = shown_value(row, asked, service), desired.get("unit", "%")
    if value is None:
        return {}
    if unit in {CELSIUS, FAHRENHEIT}:
        value = convert_shown(value, asked["unit"], unit)
    elif not isinstance(value, str):
        value = round(value)
    return {"shows": value_label(value, unit)}


def difference(desired: dict, shown) -> float:
    """How far a shown value is from what is asked."""
    asked = desired["value"]
    if shown is None:
        return inf
    if desired["action"] == "color":
        return dist(on_wheel(asked), on_wheel(shown))
    if isinstance(asked, str):
        return 0 if asked == shown else inf
    return abs(asked - shown)


def on_wheel(color: str) -> tuple[float, float]:
    """A color on the wheel of hues, white in the middle and full colors 100 away from it: how
    bright it is does not count."""
    hue, saturation, _ = rgb_to_hsv(*(part / 255 for part in bytes.fromhex(color[1:])))
    return 100 * saturation * cos(2 * pi * hue), 100 * saturation * sin(2 * pi * hue)


def own_step(row: dict, desired: dict, service: str) -> float | None:
    """How far apart the values are that the device itself has, if Home Assistant tells."""
    name = SET_BY[desired["action"], service].step
    return number(row.get("attributes", {}).get(name)) if name else None


def margin(row: dict, desired: dict, service: str) -> float:
    """How far from what was asked a device may show it, and have it all the same: as much as is
    lost when a value is rounded or converted on its way."""
    action = desired["action"]
    if action == "temperature":
        # Home Assistant rounds to whole °F, and shows °C in the steps of the device.
        return 0.49 if desired["unit"] == FAHRENHEIT else (
            0.49 * min(own_step(row, desired, service) or 0.5, 1))
    if action == "color_temperature":
        return desired["value"] * 0.02
    return 5 if action == "color" else 1


def state_matches(row: dict, desired, service: str) -> bool:
    """Whether a device shows what is asked."""
    state = row.get("state")
    if state in UNAVAILABLE or state is None:
        return False
    if service == "turn_on" and isinstance(desired, str):
        return state not in {"off", "standby"}
    if isinstance(desired, str):
        return state in SHOWN_AS.get(service, {desired})
    if desired["action"] == "brightness" and (state == "off" or desired["value"] == 0):
        return state == "off" and desired["value"] == 0
    shown = shown_value(row, desired, service)
    return difference(desired, shown) <= margin(row, desired, service)


def came_near(before: dict, row: dict, desired, service: str) -> bool:
    """Whether a device that took a command has changed to the nearest value that it has: within
    a step of its own, or for a color, nearer than it was."""
    if isinstance(desired, str):
        return False
    old, new = (shown_value(state, desired, service) for state in (before, row))
    if desired["action"] == "color":
        return difference(desired, new) < difference(desired, old)
    step = own_step(row, desired, service)
    if desired["action"] == "temperature":  # The step is in the device's unit, maybe °C.
        step = max(step or 1, 1) * (1.8 if desired["unit"] == FAHRENHEIT else 1)
    return step is not None and old != new and difference(desired, new) < step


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


def expected_outcome(row: dict, desired, service: str) -> dict | None:
    """What a device in this state reports for a command that works; None if that is unclear."""
    if state_matches(row, desired, service):
        return {"outcome": "already_set", "state": row["state"]}
    if ways := motions(row, desired, service):
        return {"outcome": "moving", "state": ways.pop()} if len(ways) == 1 else None
    state, action = row["state"], setting_of(desired)
    if service in {"set_hvac_mode", "set_operation_mode"}:
        state = desired["value"]
    elif action in {"brightness", "speed"}:
        state = "on" if desired["value"] else "off"
    elif action in {"color", "color_temperature"} or service == "set_preset_mode":
        state = "on"
    elif not action:
        # What a thermostat or a player does once it is on is up to it.
        if desired == "on" and row["entity_id"].partition(".")[0] in {
                "climate", "media_player", "water_heater"}:
            return None
        state = desired
    return {"outcome": "verified", "state": state}
