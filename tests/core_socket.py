"""Home Assistant behind a HomeAssistant object, for tests of what the app sends it and hears."""

import asyncio
import json
from contextlib import asynccontextmanager
from math import inf

from bratan_ai.home import HomeAssistant

SERVICES = {
    "light": {"turn_on": {}, "turn_off": {}}, "switch": {"turn_on": {}, "turn_off": {}},
    "fan": {"turn_on": {}, "turn_off": {}, "set_percentage": {}, "set_preset_mode": {}},
    "climate": {"turn_on": {}, "turn_off": {}, "set_temperature": {}, "set_humidity": {},
                "set_hvac_mode": {}},
    "water_heater": {"turn_on": {}, "turn_off": {}, "set_temperature": {},
                     "set_operation_mode": {}},
    "humidifier": {"turn_on": {}, "turn_off": {}, "set_humidity": {}, "set_mode": {}},
    "media_player": {"turn_on": {}, "turn_off": {}, "volume_set": {}, "media_play": {},
                     "media_pause": {}},
    "select": {"select_option": {}}, "input_select": {"select_option": {}},
    "cover": {"open_cover": {}, "close_cover": {}, "set_cover_position": {}},
    "valve": {"open_valve": {}, "close_valve": {}}, "scene": {"turn_on": {}},
}
SHOWS = {"open_cover": "opening", "close_cover": "closing", "open_valve": "opening",
         "close_valve": "closing", "media_play": "playing", "media_pause": "paused"}


def device(domain, name, state, **attributes):
    return {"entity_id": f"{domain}.example_{name}", "state": state, "last_updated": "0000",
            "attributes": {"friendly_name": f"Example {name}", **attributes}}


def lamp(state="off", name="lamp", **attributes):
    return device("light", name, state, supported_color_modes=["brightness"], **attributes)


def shade(state, position=None, name="shade"):
    known = {} if position is None else {"current_position": position}
    return device("cover", name, state, supported_features=7, **known)


class Refused(Exception):
    """Home Assistant answers a command with an error."""


class Core:
    """Home Assistant behind a HomeAssistant that hears its events, or that does not, as before
    its watcher has connected. A device shows what it was told once `ready` is set, or what
    `reports` has for it: a state, None for nothing in time, Refused for an error, or how to wait
    for one of these. Then Home Assistant answers the command, once `answering` is set."""

    def __init__(self, *rows, reports=None, watching=True):
        self.sent, self.reports = [], reports or {}
        self.ready, self.answering = asyncio.Event(), asyncio.Event()
        self.ready.set(), self.answering.set()
        self.connections, self.timeout = [], None
        self.missed = {}  # States that the home object has not heard of.
        self.home = home = HomeAssistant("fixture")
        home.REPORT_SECONDS = 0.25 if None in self.reports.values() else 5
        home._states = {row["entity_id"]: row for row in rows}
        home._registry = {key: {"id": key.partition(".")[2], "entity_id": key}
                          for key in home._states}
        home._identities = {row["id"]: key for key, row in home._registry.items()}
        home._services = SERVICES
        home._watching, home._fresh = watching, 1.0
        home._dashboard_known, home._dashboard_due = True, inf
        home.socket = self.socket

    @asynccontextmanager
    async def socket(self, timeout=10):
        self.timeout = timeout
        self.connections.append(connection := Connection(self))
        yield connection

    async def answer(self, connection, number, command, *, entity_ids=(), service=None,
                     target=None, service_data=None, **_):
        if command == "config/entity_registry/get_entries":
            return {entity_id: self.home._registry.get(entity_id) for entity_id in entity_ids}
        if command == "subscribe_events":
            connection.subscription = number
            return None
        if command == "get_states":
            return list({**self.home._states, **self.missed}.values())
        assert command == "call_service", command
        entity_id = target["entity_id"]
        self.sent.append((entity_id, service, service_data or {}))
        await self.ready.wait()
        row = self.home._states[entity_id]
        report = (self.reports[entity_id] if entity_id in self.reports
                  else self.obeyed(row, service, service_data or {}))
        if callable(report):
            report = await report()
        if isinstance(report, Refused):
            raise report
        self.show(entity_id, report)
        await self.answering.wait()

    @staticmethod
    def obeyed(row, service, data):
        if service == "select_option":
            return data["option"]
        if service == "set_cover_position":
            higher = data["position"] > row["attributes"].get("current_position", 0)
            return "opening" if higher else "closing"
        if service == "set_percentage":
            return "on" if data["percentage"] else "off", {"percentage": data["percentage"]}
        if service == "set_hvac_mode":
            return data["hvac_mode"]
        if service == "set_operation_mode":
            return data["operation_mode"], data
        if service == "turn_on" and data:
            shown = {}
            if "brightness_pct" in data:
                shown["brightness"] = round(data["brightness_pct"] * 2.55)
            if "rgb_color" in data:
                shown |= {"rgb_color": data["rgb_color"], "color_mode": "xy",
                          "color_temp_kelvin": None}
            if "color_temp_kelvin" in data:
                shown |= {"rgb_color": [255, 200, 150], "color_mode": "color_temp",
                          "color_temp_kelvin": data["color_temp_kelvin"]}
            return "off" if shown.get("brightness") == 0 else "on", shown
        if data:  # Any other value shows under its own name.
            return "on" if service == "set_preset_mode" else row["state"], data
        return SHOWS.get(service) or service.removeprefix("turn_")

    def show(self, entity_id, state):
        """The device reports a state, as (state, changed attributes) or the state alone."""
        if state is None:
            return
        state, changed = state if isinstance(state, tuple) else (state, {})
        old = self.home._states[entity_id]
        event = {"entity_id": entity_id, "new_state": {
            **old, "state": state, "last_updated": f"{int(old['last_updated']) + 1:04}",
            "attributes": {**old["attributes"], **changed}}}
        if self.home._watching:
            self.home.apply_state_event(event)
        for connection in self.connections:
            if connection.subscription:
                connection.put({"id": connection.subscription, "type": "event",
                                "event": {"event_type": "state_changed", "data": event}})


class Connection:
    """One WebSocket to a Core, after authentication. Commands run at once, each in a task of its
    own, as Home Assistant runs them."""

    def __init__(self, core):
        self.core, self.subscription = core, None
        self.asked, self.messages, self.tasks = [], asyncio.Queue(), set()

    async def send(self, text):
        message = json.loads(text)
        number, command = message.pop("id"), message.pop("type")
        self.asked.append(command)
        task = asyncio.create_task(self.run(number, command, message))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def run(self, number, command, fields):
        try:
            result = await self.core.answer(self, number, command, **fields)
        except Refused as error:
            self.put({"id": number, "type": "result", "success": False,
                      "error": {"code": str(error)}})
        except Exception as error:  # noqa: BLE001 - a wrong test fails rather than waits
            self.messages.put_nowait(error)
        else:
            self.put({"id": number, "type": "result", "success": True, "result": result})

    def put(self, message):
        self.messages.put_nowait(json.dumps(message))

    async def recv(self):
        message = await self.messages.get()
        if isinstance(message, Exception):
            raise message
        return message

    def __aiter__(self):
        return self

    __anext__ = recv
