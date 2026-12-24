"""Demo mode: a synthetic home and a deterministic model behind the same agent loop."""

import json
from dataclasses import replace

from .entities import Entity, measurements
from .errors import AppError
from .home import HomeBase
from .provider import DebugFrame, ModelResult


class DemoHome(HomeBase):
    def __init__(self):
        self.temperature = Entity("sensor.example_temperature", "demo-1",
                                  "Example temperature", "22.5", "°C")
        self.lamp = Entity("light.example_lamp", "demo-2", "Example lamp", "off",
                           actions=(("on", "turn_on"), ("off", "turn_off")))

    async def catalog(self):
        shown = {"state": self.temperature.state,
                 "attributes": {"unit_of_measurement": self.temperature.unit}}
        return [replace(self.temperature, **measurements(shown, self.units)), self.lamp]

    async def change(self, changes, is_allowed):
        if not is_allowed():
            raise AppError("Write access to this device was revoked.", 403)
        [(_, desired)] = changes  # The lamp is the only device that changes.
        outcome = "already_set" if self.lamp.state == desired else "verified"
        self.lamp = replace(self.lamp, state=desired)
        return [{"outcome": outcome, "state": desired}]



class DemoProvider:
    """A deterministic demo using the same tool loop with synthetic devices."""

    async def stream(self, items: list[dict], allowed=None, *, definitions, debug=False):
        del allowed
        if debug:  # The frames of a real round, so that the dashboard shows the same trace.
            yield DebugFrame("OpenAI Responses request",
                             {"model": "demo", "input": items, "tools": definitions})
        for event in self.script(items):
            if debug and isinstance(event, ModelResult):
                yield DebugFrame("OpenAI Responses output", event.output)
            yield event

    def script(self, items):
        prompt = next(item["content"] for item in reversed(items) if item.get("role") == "user")
        prompt = prompt.casefold()
        last = items[-1]
        if last.get("type") != "function_call_output":
            if "temperature" in prompt:
                yield self.call("find_entities", {"query": "Example temperature"})
                return
            if any(word in prompt for word in ("lamp", "light")):
                yield self.call("find_entities", {"query": "Example lamp"})
                return
            text = "Demo mode. Ask for the temperature or ask to turn on the lamp."
        else:
            data = json.loads(last["output"])
            if matches := data.get("matches"):
                handle = matches[0]["handle"]
                if any(word in prompt for word in ("turn on", "turn off")):
                    state = "off" if "off" in prompt else "on"
                    yield self.call(
                        "control_home",
                        {
                            "changes": [
                                {"targets": [handle], "action": "turn_" + state, "value": None}
                            ]
                        },
                    )
                else:
                    yield self.call("read_home", {"targets": [handle]})
                return
            if data.get("status") == "waiting_for_user_confirmation":
                text = "Confirm the change below."
            elif error := data.get("error"):
                text = error
            elif (reading := (data.get("readings") or [{}])[0]).get("state") is not None:
                unit = reading.get("unit") or ""
                text = f"{reading['name']}: {reading['state']} {unit}".strip()
            else:
                text = "This device is unavailable."
        midpoint = len(text) // 2
        yield text[:midpoint]
        yield text[midpoint:]
        yield ModelResult([])

    @staticmethod
    def call(name: str, arguments: dict) -> ModelResult:
        return ModelResult(
            [
                {
                    "type": "function_call",
                    "name": name,
                    "call_id": f"demo_{name}",
                    "arguments": json.dumps(arguments),
                }
            ]
        )
