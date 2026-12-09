"""Explicit device capabilities and exact-entity service plans, without language matching."""

from .errors import AppError

SIMPLE = {"turn_on": "on", "turn_off": "off", "open": "open", "close": "closed"}
PERCENT = {
    "brightness": ("light", "turn_on", "brightness_pct"),
    "position": ("cover", "set_cover_position", "position"),
    "speed": ("fan", "set_percentage", "percentage"),
}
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


def capabilities(entity):
    if (
        not entity.writable
        or entity.members_truncated
        or entity.domain in EXCLUDED
        or entity.domain == "cover"
        and entity.device_class in {"garage", "door", "gate"}
    ):
        return []
    actions = dict(entity.actions)
    result = [name for name, target in SIMPLE.items() if target in actions]
    result.extend(name for name in PERCENT if name in actions)
    if "select_option" in actions.values() and entity.options:
        result.append("select")
    return result


def control_domain(entity):
    return entity.domain if capabilities(entity) else ""


def desired_value(entity, action, value):
    if action not in capabilities(entity):
        raise AppError("This entity does not support that action.", 403)
    if action in SIMPLE:
        if value is not None:
            raise AppError(
                "Power and open/close actions take value=null; other settings stay unchanged."
            )
        return SIMPLE[action]
    if action in PERCENT:
        if type(value) is not int or not 0 <= value <= 100:
            raise AppError("Choose an integer percentage from 0 to 100.")
        return {"action": action, "value": value}
    if action == "select" and isinstance(value, str) and value in entity.options:
        return value
    raise AppError("Choose an exact discovered option.")


def action_label(desired):
    if isinstance(desired, dict):
        return f"{desired['action']} {desired['value']}%"
    return desired


def service_plan(entity, desired):
    if isinstance(desired, dict):
        action, value = desired.get("action"), desired.get("value")
        desired_value(entity, action, value)
        domain, service, field = PERCENT[action]
        if entity.domain != domain:
            raise AppError("The entity type changed. Start a new request.", 409)
        return service, {field: value}
    service = dict(entity.actions).get(desired)
    if not service or not capabilities(entity):
        raise AppError("This entity no longer supports the requested action.", 403)
    return service, {"option": desired} if service == "select_option" else {}


def state_matches(row, desired, service):
    state, attrs = row.get("state"), row.get("attributes", {})
    if state in {"unknown", "unavailable", None}:
        return False
    if isinstance(desired, dict):
        action, value = desired["action"], desired["value"]
        if action == "brightness":
            actual = attrs.get("brightness")
            return (value == 0 and state == "off") or (
                state == "on"
                and type(actual) in {int, float}
                and abs(actual * 100 / 255 - value) <= 1
            )
        field = "current_position" if action == "position" else "percentage"
        actual = attrs.get(field)
        return type(actual) in {int, float} and abs(actual - value) <= 1
    if service == "turn_on":
        return state not in {"off", "standby"}
    return state == desired
