"""A home for tests of promises: devices whose states a test sets, and the part of Home Assistant
that evaluates conditions and tells of changes on a WebSocket."""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace

from bratan_ai.assistant import HomeTools
from bratan_ai.context import entity_handle
from bratan_ai.entities import Entity
from bratan_ai.errors import AppError
from bratan_ai.home import HomeBase
from bratan_ai.journal import Journal
from bratan_ai.knowledge import Knowledge
from bratan_ai.promises import Promises
from bratan_ai.reminders import Reminders
from bratan_ai.store import Store

ZONE = "Europe/Berlin"
PHONE = {"name": "Alex phone", "service": "mobile_app_alex_phone", "entity": None}
ALEX = {"entity_id": "person.alex", "name": "Alex", "user_id": "user-alex", "state": "home",
        "phones": [PHONE]}
KIM = {"entity_id": "person.kim", "name": "Kim", "user_id": "user-kim", "state": "home",
       "phones": [{"name": "Kim phone", "service": "mobile_app_kim_phone", "entity": None}]}
SPEAKER = {"entity_id": "assist_satellite.kitchen_speaker", "name": "Kitchen speaker",
           "room": "Kitchen"}
SWITCHED = (("on", "turn_on"), ("off", "turn_off"))


def device(entity_id, state="off", *, seconds_ago=1000.0, **fields) -> Entity:
    """An entity by its ID, which also names it: "Lamp" for light.example_lamp."""
    domain, _, name = entity_id.partition(".")
    fields = {"name": name.removeprefix("example_").replace("_", " ").capitalize(),
              "actions": SWITCHED if domain in ("light", "switch") else (), **fields}
    return Entity(entity_id, entity_id, state=state, changed=moment(time.time() - seconds_ago),
                  **fields)


def translated(*states) -> dict:
    """Home Assistant's names of a domain's states, beside those of its attributes."""
    prefix = "component.x.entity_component._."
    return {"frontend/get_translations": {"resources": {
        **{f"{prefix}state.{state}": state.title() for state in states},
        f"{prefix}name": "Thing", f"{prefix}state_attributes.mode.state.eco": "Eco"}}}


def moment(seconds) -> str:
    return datetime.fromtimestamp(seconds, UTC).isoformat()


def handle(entity_id) -> str:
    return entity_handle(device(entity_id))


def is_(entity_id, state, **fields) -> dict:
    ids = [entity_id] if isinstance(entity_id, str) else entity_id
    handles = [handle(item) for item in ids]
    return {"condition": "state", "entity_id": handles[0] if len(handles) == 1 else handles,
            "state": state, **fields}


def number(entity_id, **limits) -> dict:
    return {"condition": "numeric_state", "entity_id": handle(entity_id), **limits}


def when(date=None, time=None, delay=None, delay_unit=None) -> dict:
    return {"date": date, "time": time, "part_of_day": None, "delay": delay,
            "delay_unit": delay_unit}


def after(amount, unit="minutes") -> dict:
    return when(delay=amount, delay_unit=unit)


def switch(*targets, action="turn_on", value=None) -> dict:
    """A home change of devices by their entity IDs, or of a kind of them."""
    [*targets] = targets if isinstance(targets[0], dict) else [[handle(item) for item in targets]]
    return {"tool": "control_home", "arguments": {"changes": [
        {"targets": target, "action": action, "value": value} for target in targets]}}


def kind(type_, **fields) -> dict:
    return {"type": type_, "integration": None, "device_class": None, "name": None, "rooms": None,
            "except": None, **fields}


def tell(text="Dinner is ready", **fields) -> dict:
    return {"tool": "tell", "arguments": {"text": text, "person": None, "delivery": "push",
                                          "room": None, "icon": None, "urgency": "normal",
                                          **fields}}


def ask(request="What is the weather?", **fields) -> dict:
    return {"tool": "ask", "arguments": {"request": request, "person": None, "delivery": "push",
                                         "room": None, "icon": None, **fields}}


def promise(*steps, **fields) -> dict:
    """The arguments of create_promise, which tells something unless it has other steps."""
    for name in ("becomes_true", "event", "only_if"):
        if isinstance(fields.get(name), dict):
            fields[name] = json.dumps(fields[name])
    return {"summary": "Tell it", "at": None, "weekdays": None, "becomes_true": None,
            "event": None, "said": None, "lasting": None, "only_if": None, "until": None,
            "repeat": False, "replaces": None, "do": list(steps) or [tell()], **fields}


def part(type_=None, room=None, device_=None) -> dict:
    """An item of except: what is all of this."""
    return {"type": type_, "room": room, "device": device_ and handle(device_)}


def heard(identifier, *, leave=None, how="said_now") -> dict:
    """The arguments of run_promise."""
    return {"heard": how, "id": identifier, "except": leave}


def books(directory, place) -> SimpleNamespace:
    """The app's parts that promises need."""
    store = Store(directory)
    speakers = SimpleNamespace(enabled=True, announcements={}, paired=lambda: [
        {"speaker_entity": speaker["entity_id"]} for speaker in place.speakers])
    reminders = Reminders(store, place, speakers)
    return SimpleNamespace(store=store, home=place, knowledge=Knowledge(store), provider=None,
                           journal=Journal(store), text_slots=asyncio.Semaphore(1),
                           history_worker=None, reminders=reminders,
                           promises=Promises(store, place, reminders))


def agent(app, user="user-alex", **options) -> HomeTools:
    return HomeTools(app.home, app.store, user, knowledge=app.knowledge, reminders=app.reminders,
                     promises=app.promises, **options)


class Problem(Exception):
    """What Home Assistant answers instead of a value: its error's code and words."""


class Home(HomeBase):
    watching = True

    def __init__(self, *entities, people=(ALEX,)):
        self.entities = {item.id: item for item in entities}
        self.household, self.speakers = list(people), [SPEAKER]
        self.facts = {}  # What each other kind of condition is now: a value or a Problem.
        self.attributes = {}  # Of an entity, as Home Assistant tells them.
        self.answers = {}  # Home Assistant's results for other commands.
        self.asked, self.sockets, self.changes, self.wants = [], [], [], {}
        self.opened = 0  # How many sockets there have been.
        self.refreshed = []  # Whether each time was by force.
        self.away, self.states = False, ["RUNNING"]
        # The time stands still, however slow the machine: only a test moves it on.
        self.start, self.ahead = int(time.time()), 0
        self.triggers_valid = {"triggers": {"valid": True, "error": None}}

    def now(self) -> float:
        return self.start + self.ahead

    # What the agent and the reminders use.

    def reachable(self):
        if self.away:
            raise AppError("Home Assistant is unavailable.", 503)

    async def refresh(self, *, force=False):
        self.reachable()
        self.refreshed.append(force)

    async def catalog(self):
        self.reachable()
        return list(self.entities.values())

    async def people(self):
        self.reachable()
        return [dict(person) for person in self.household]

    async def voice_speakers(self):
        return [dict(speaker) for speaker in self.speakers]

    def room_names(self, entity_id):
        return ["Kitchen"]

    def speaker_room(self, entity_id):
        return "Kitchen"

    def clock_context(self):
        return {"now": moment(self.now()), "weekday": "Monday", "timezone": ZONE}

    def expected_changes(self, changes):
        return [{"outcome": "already_set" if self.entities[entity.id].state == desired
                 else "in_progress"} for entity, desired in changes]

    async def change(self, changes, is_allowed):
        """Each device does what it is told, unless `wants` has other outcomes for it."""
        results = []
        for entity, desired in changes:
            self.changes.append((entity.id, desired))
            outcome = self.wants[entity.id].pop(0) if self.wants.get(entity.id) else "verified"
            if isinstance(outcome, Exception):
                raise outcome
            if outcome == "verified":
                self.show(entity.id, desired)
            results.append({"outcome": outcome})
        return results

    # Home Assistant's side.

    def show(self, entity_id, state, *, seconds_ago=0.0):
        """A device's new state, or None for a device that is gone. As in Home Assistant, those
        who watch a condition hear of it before those who watch the device."""
        before = self.entities.get(entity_id)
        if state is None:
            del self.entities[entity_id]
        elif before is None or before.state != state:
            self.entities[entity_id] = replace(before or device(entity_id), state=state,
                                               changed=moment(self.now() - seconds_ago))
        for socket in self.sockets:
            socket.tell_conditions()
            socket.tell_devices(entity_id, before and before.state)

    def turn(self, kind, value):
        """What another kind of condition is from now on, such as the sun's."""
        self.facts[kind] = value
        for socket in self.sockets:
            socket.tell_conditions()

    def holds(self, condition) -> bool:
        kind = condition["condition"]
        if kind not in ("state", "numeric_state"):
            fact = self.facts[kind]
            if isinstance(fact, Problem):
                raise fact
            return fact
        found = self.entities.get(condition["entity_id"])
        if found is None:
            raise Problem("home_assistant_error", f"unknown entity {condition['entity_id']}")
        if kind == "state":
            wanted = condition["state"]
            return found.state in (wanted if isinstance(wanted, list) else [wanted])
        value = (self.attributes[found.id].get(condition["attribute"])
                 if "attribute" in condition else found.state)
        if value in (None, "unavailable", "unknown"):
            return False
        try:
            return condition.get("above", -1e9) < float(value) < condition.get("below", 1e9)
        except ValueError:
            raise Problem("home_assistant_error", f"{found.id} is not a number") from None

    def answer(self, command) -> dict:
        self.asked.append(command)
        kind = command["type"]
        if kind == "test_condition":
            try:
                return {"success": True, "result": {"result": self.holds(command["condition"])}}
            except Problem as problem:
                code, message = problem.args
                return {"success": False, "error": {"code": code, "message": message}}
        if kind == "validate_config":
            return {"success": True, "result": self.triggers_valid}
        if kind == "history/history_during_period":
            return {"success": True, "result": {
                entity_id: self.recorded(entity_id, rows)
                for entity_id, rows in self.answers.get(kind, {}).items()}}
        if kind in self.answers:
            return {"success": True, "result": self.answers[kind]}
        return {"success": False, "error": {"code": "unknown_command"}}

    def recorded(self, entity_id, rows) -> list[dict]:
        """The recorder's rows, of which the last is the present state unless they have times."""
        entity = self.entities.get(entity_id)
        changed = entity and entity.changed or moment(self.now())
        latest = datetime.fromisoformat(changed).timestamp()
        return [{"lu": latest - 60 * ahead, **row}
                for ahead, row in zip(range(len(rows) - 1, -1, -1), rows, strict=True)]

    async def questions(self, commands):
        self.reachable()
        return [self.answer(command) for command in commands]

    async def call(self, ws, number, command, **fields):
        assert command == "get_config"
        ws.take(number)
        return {"state": self.states.pop(0) if len(self.states) > 1 else self.states[0]}

    @asynccontextmanager
    async def socket(self, timeout=10):
        self.reachable()
        self.opened += 1
        self.sockets.append(socket := Socket(self))
        try:
            yield socket
        finally:
            self.sockets.remove(socket)

    def hang_up(self, error=None):
        """The connection ends, as when Home Assistant restarts."""
        for socket in list(self.sockets):
            socket.messages.put_nowait(error or StopAsyncIteration())


class Socket:
    """What was subscribed to on one connection, and what Home Assistant says on it."""

    def __init__(self, home):
        self.home, self.messages = home, asyncio.Queue()
        self.conditions, self.devices, self.triggers = {}, {}, {}
        self.last = 0

    def take(self, number):
        assert number > self.last, "Home Assistant takes only ever higher numbers."
        self.last = number

    async def send(self, text):
        command = json.loads(text)
        number, kind = command["id"], command["type"]
        self.take(number)
        self.home.asked.append(command)
        if kind == "unsubscribe_events":
            for topics in (self.conditions, self.devices, self.triggers):
                topics.pop(command["subscription"], None)
            return self.put(number, "result", success=True)
        if kind == "subscribe_entities":
            self.devices[number] = command["entity_ids"]
            self.put(number, "result", success=True)
            return self.put(number, "event", event={"a": {
                entity_id: self.compressed(entity_id) for entity_id in command["entity_ids"]
                if entity_id in self.home.entities}})
        if kind == "subscribe_trigger":
            self.triggers[number] = command["trigger"]
            return self.put(number, "result", success=True)
        assert kind == "subscribe_condition", kind
        value = self.value(command["condition"])
        if value.get("error") == "invalid_format":
            return self.put(number, "result", success=False, error={"code": "invalid_format"})
        self.conditions[number] = command["condition"], value
        self.put(number, "result", success=True)
        return self.put(number, "event", event=value)

    def value(self, condition) -> dict:
        try:
            return {"result": self.home.holds(condition)}
        except Problem as problem:
            return {"error": problem.args[0]}

    def compressed(self, entity_id) -> dict:
        entity = self.home.entities[entity_id]
        return {"s": entity.state, "a": self.home.attributes.get(entity_id, {}),
                "lc": datetime.fromisoformat(entity.changed).timestamp()}

    def tell_conditions(self):
        for number, (condition, known) in list(self.conditions.items()):
            if (value := self.value(condition)) != known:
                self.conditions[number] = condition, value
                self.put(number, "event", event=value)

    def tell_devices(self, entity_id, before):
        now, attributes = self.home.entities.get(entity_id), self.home.attributes.get(entity_id, {})
        same = now is not None and now.state == before
        for number, entity_ids in self.devices.items():
            if entity_id in entity_ids:
                self.put(number, "event", event=(
                    {"r": [entity_id]} if now is None
                    else {"a": {entity_id: self.compressed(entity_id)}} if before is None
                    else {"c": {entity_id: {"+": {"a": attributes} if same
                                            else self.compressed(entity_id)}}}))
        for number, trigger in self.triggers.items():
            if trigger.get("entity_id") == entity_id and not same:
                self.put(number, "event", event={"variables": {"trigger": {
                    "platform": "state", "entity_id": entity_id,
                    "from_state": before and {"state": before, "attributes": attributes},
                    "to_state": now and {"state": now.state, "attributes": attributes}}}})

    def put(self, number, kind, **fields):
        self.messages.put_nowait(json.dumps({"id": number, "type": kind, **fields}))

    def __aiter__(self):
        return self

    async def __anext__(self):
        message = await self.messages.get()
        if isinstance(message, BaseException):
            raise message
        return message
