"""The answer to a home change, drafted from its expected result while the devices still change:
it is heard, shown and saved only when their real result is the same."""

import asyncio
import copy
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import replace
from math import inf
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from bratan_ai.assistant import ONE_REQUEST, ROUNDS, HomeTools, entity_handle, reply
from bratan_ai.errors import AppError
from bratan_ai.home import HomeAssistant
from bratan_ai.home_control import NOT_SENT
from bratan_ai.journal import HOUSEHOLD
from bratan_ai.provider import DebugFrame, ModelResult, RoundTiming
from bratan_ai.speech import Notice
from bratan_ai.store import Store
from bratan_ai.voice_session import VoiceSession
from test_speaker import SpeakerSocket, configure, logged, services, session_app, wait_for

SERVICES = {
    "light": {"turn_on": {}, "turn_off": {}}, "switch": {"turn_on": {}, "turn_off": {}},
    "fan": {"turn_on": {}, "turn_off": {}, "set_percentage": {}},
    "climate": {"turn_on": {}, "turn_off": {}}, "select": {"select_option": {}},
    "cover": {"open_cover": {}, "close_cover": {}, "set_cover_position": {}},
    "valve": {"open_valve": {}, "close_valve": {}},
}
MOTION = {"open_cover": "opening", "close_cover": "closing", "open_valve": "opening",
          "close_valve": "closing"}


def device(domain, name, state, **attributes):
    return {"entity_id": f"{domain}.example_{name}", "state": state, "last_updated": "0000",
            "attributes": {"friendly_name": f"Example {name}", **attributes}}


def lamp(state="off", name="lamp", **attributes):
    return device("light", name, state, supported_color_modes=["brightness"], **attributes)


def shade(state, position=None, name="shade"):
    known = {} if position is None else {"current_position": position}
    return device("cover", name, state, supported_features=7, **known)


class Core:
    """Home Assistant behind a HomeAssistant that hears its events. A device shows what it was told
    once `ready` is set, or what `reports` has for it: a state, or None for nothing at all."""

    def __init__(self, *rows, reports=None):
        self.sent, self.reports, self.ready = [], reports or {}, asyncio.Event()
        self.ready.set()
        self.home = home = HomeAssistant("fixture")
        home.REPORT_SECONDS = 0.05
        home._states = {row["entity_id"]: row for row in rows}
        home._registry = {key: {"id": key.partition(".")[2], "entity_id": key}
                          for key in home._states}
        home._identities = {row["id"]: key for key, row in home._registry.items()}
        home._services = SERVICES
        home._watching, home._fresh = True, 1.0
        home._dashboard_known, home._dashboard_due = True, inf
        home.socket, home.call = self.socket, self.call

    @asynccontextmanager
    async def socket(self, **_):
        yield None

    async def call(self, _ws, _number, command, *, entity_id=None, service=None, target=None,
                   service_data=None, **_):
        if command == "config/entity_registry/get":
            return self.home._registry[entity_id]
        if command == "get_states":
            return list(self.home._states.values())
        assert command == "call_service"
        entity_id = target["entity_id"]
        self.sent.append((entity_id, service, service_data or {}))
        await self.ready.wait()
        row = self.home._states[entity_id]
        self.show(entity_id, self.reports[entity_id] if entity_id in self.reports
                  else self.obeyed(row, service, service_data or {}))

    @staticmethod
    def obeyed(row, service, data):
        if service == "select_option":
            return data["option"]
        if service == "set_cover_position":
            higher = data["position"] > row["attributes"].get("current_position", 0)
            return "opening" if higher else "closing"
        if service == "set_percentage":
            return "on" if data["percentage"] else "off", {"percentage": data["percentage"]}
        if "brightness_pct" in data:
            level = data["brightness_pct"]
            return "on" if level else "off", {"brightness": round(level * 2.55)}
        return MOTION.get(service) or service.removeprefix("turn_")

    def show(self, entity_id, state):
        """The device reports a state, as (state, changed attributes) or the state alone."""
        if state is None:
            return
        state, changed = state if isinstance(state, tuple) else (state, {})
        old = self.home._states[entity_id]
        self.home.apply_state_event({"entity_id": entity_id, "new_state": {
            **old, "state": state, "last_updated": f"{int(old['last_updated']) + 1:04}",
            "attributes": {**old["attributes"], **changed}}})


def call(name, call_id="call-1", **arguments):
    return {"type": "function_call", "name": name, "call_id": call_id,
            "arguments": json.dumps(arguments)}


def change(*parts, call_id="call-1"):
    """A control_home call; each part is (device rows or None, action, value)."""
    return call("control_home", call_id, changes=[
        {"targets": rows and [
            entity_handle(SimpleNamespace(identity=row["entity_id"].partition(".")[2]))
            for row in rows], "action": action, "value": value}
        for rows, action, value in parts])


def told(items):
    """The words a model finds for the last result: what became of each device."""
    result = json.loads(items[-1]["output"])
    lines = result.get("applied")
    return "Nothing changed." if lines is None else "; ".join(
        f"{line['name']} {line['outcome']} {line.get('state')}" for line in lines) + "."


class Model:
    """Asks for `calls`, then answers with what `answer` makes of the request: words as str, a
    pause as a number, calls as dicts, or an error."""

    def __init__(self, *calls, answer=None, first=()):
        self.first = [*first, *calls]
        self.answer = answer or (lambda items, number: [told(items)])
        self.requests, self.running = [], 0
        self.found = asyncio.Event()  # What it searches for, if it does (test_asides).

    async def stream(self, items, allowed, *, definitions, debug=False, system_prompt=None):
        number = len(self.requests)
        self.requests.append(SimpleNamespace(items=copy.deepcopy(items), allowed=allowed))
        self.running += 1
        try:
            await asyncio.sleep(0.001)  # A request always takes a while.
            if debug:
                yield DebugFrame("OpenAI Responses request", {"request": number})
            output = []
            for step in self.answer(items, number) if number else self.first:
                if isinstance(step, Exception):
                    raise step
                if isinstance(step, str):
                    yield step
                elif isinstance(step, dict):
                    output.append(step)
                else:
                    await (step.wait() if isinstance(step, asyncio.Event) else
                           asyncio.sleep(step))
            yield RoundTiming({"server_ms": None, "headers_ms": 1, "first_token_ms": 2,
                               "done_ms": 3})
            yield ModelResult(output)
        finally:
            self.running -= 1


class Ahead:
    """What the listener's side hears of a draft."""

    def __init__(self):
        self.heard = []

    def write(self, words):
        self.heard.append(words)

    def end(self):
        self.heard.append("<end>")

    def drop(self):
        self.heard.append("<drop>")


def tools_for(tmp_path, core, **options):
    return HomeTools(core.home, Store(tmp_path), HOUSEHOLD, request_text="request", **options)


async def answered(model, tools, *, debug=False, ahead=None):
    events = [event async for event in reply(
        model, tools, [{"role": "user", "content": "request"}], debug=debug, ahead=ahead)]
    words = [value for kind, value in events if kind == "delta"]
    return "".join(words), [value for kind, value in events if kind == "debug"]


# What a device is expected to report, against what it reports when it does as it is told.

LEVEL, PLACE, SPEED = ({"action": action, "value": value} for action, value in (
    ("brightness", 40), ("position", 40), ("speed", 40)))
OBEDIENT = {
    "a lamp turns on": (lamp("off"), "on", "verified", "on"),
    "a lamp turns off": (lamp("on"), "off", "verified", "off"),
    "a lamp that is on already": (lamp("on"), "on", "already_set", "on"),
    "a lamp that is off already": (lamp("off"), "off", "already_set", "off"),
    "a lamp dims": (lamp("on", brightness=255), LEVEL, "verified", "on"),
    "a lamp that is off dims": (lamp("off"), LEVEL, "verified", "on"),
    "a lamp is that bright already": (lamp("on", brightness=102), LEVEL, "already_set", "on"),
    "a lamp dims to nothing": (lamp("on", brightness=9), {"action": "brightness", "value": 0},
                               "verified", "off"),
    "a fan speeds up": (device("fan", "fan", "off", supported_features=1, percentage=0),
                        SPEED, "verified", "on"),
    "a fan stops": (device("fan", "fan", "on", supported_features=1, percentage=30),
                    {"action": "speed", "value": 0}, "verified", "off"),
    "a shade opens": (shade("closed", 0), "open", "moving", "opening"),
    "a shade closes": (shade("open", 100), "closed", "moving", "closing"),
    "a shade is down already": (shade("closed", 0), "closed", "already_set", "closed"),
    "a shade is on its way": (shade("closing", 70), "closed", "moving", "closing"),
    "a shade turns back": (shade("closing", 70), "open", "moving", "opening"),
    "a shade goes down to a position": (shade("open", 100), PLACE, "moving", "closing"),
    "a shade goes up to a position": (shade("closed", 0), PLACE, "moving", "opening"),
    "a shade turns back to a position": (shade("closing", 20), PLACE, "moving", "opening"),
    "a shade is at the position": (shade("open", 40), PLACE, "already_set", "open"),
    "a valve opens": (device("valve", "valve", "closed"), "open", "moving", "opening"),
    "another option": (device("select", "mode", "Day", options=["Day", "Night"]), "Night",
                       "verified", "Night"),
    "an option named like a motion": (
        device("select", "mode", "Day", options=["Day", "open"]), "open", "verified",
        "open"),
    "the same option": (device("select", "mode", "Day", options=["Day", "Night"]), "Day",
                        "already_set", "Day"),
}


async def real_change(core, item, desired):
    try:
        return await core.home.change(item, desired, lambda: True)
    except AppError as error:
        return {"outcome": "blocked", "reason": str(error)}


@pytest.mark.parametrize(("row", "desired", "outcome", "state"), OBEDIENT.values(), ids=OBEDIENT)
def test_a_device_that_does_as_it_is_told_reports_what_was_expected(row, desired, outcome, state):
    async def scenario():
        core = Core(row)
        [item] = await core.home.catalog()
        expected = core.home.expected_change(item, desired)
        assert expected == {"outcome": outcome, "state": state}
        assert not core.sent  # Expecting changes nothing.
        assert await real_change(core, item, desired) == expected
        assert bool(core.sent) is (outcome != "already_set")
        core.home.stop()

    asyncio.run(scenario())


def test_an_unavailable_device_and_a_missing_option_are_expected_as_they_are_reported():
    async def scenario():
        gone = device("select", "mode", "Day", options=["Day", "Night"])
        core = Core(lamp("unavailable"), gone)
        light, select = sorted(await core.home.catalog(), key=lambda item: item.id)
        core.home._states[gone["entity_id"]] = device("select", "mode", "Day", options=["Day"])
        for item, desired in ((light, "on"), (select, "Night")):
            expected = core.home.expected_change(item, desired)
            assert expected == {"outcome": "blocked", "reason": NOT_SENT}
            if item is light:
                assert await real_change(core, item, desired) == expected
        assert not core.sent
        core.home.stop()

    asyncio.run(scenario())


def test_nothing_is_expected_of_a_device_that_leaves_it_open():
    async def scenario():
        core = Core(shade("open"), lamp("on"))
        lamp_item, shade_item = sorted(await core.home.catalog(), key=lambda item: item.name)
        # A shade without a known position can go either way to it, and a removed device nowhere.
        assert core.home.expected_change(shade_item, PLACE) is None
        del core.home._states[lamp_item.id]
        assert core.home.expected_change(lamp_item, "off") is None
        core.home.stop()

    asyncio.run(scenario())


@pytest.mark.parametrize(("report", "result"), [
    ("opening", {"outcome": "moving", "state": "opening"}),
    ("open", {"outcome": "verified", "state": "open"}),
    (None, {"outcome": "unknown", "state": None}),
])
def test_a_shade_still_moving_the_other_way_is_no_report_of_the_change(report, result):
    """Asked to open while it closed, a shade was reported as "moving, closing" (December 18)."""
    async def scenario():
        row = shade("closing", 70)
        core = Core(row, reports={row["entity_id"]: report})
        [item] = await core.home.catalog()
        assert await core.home.change(item, "open", lambda: True) == result
        core.home.stop()

    asyncio.run(scenario())


# The reply loop.


def test_the_answer_is_written_while_the_devices_change(tmp_path, caplog):
    async def scenario():
        desk, ceiling, down = lamp("on", "desk"), lamp("off", "ceiling"), shade("closed", 0)
        up = shade("open", 100, "blind")
        core = Core(desk, ceiling, down, up)
        core.ready.clear()
        ahead, model = Ahead(), Model(change(([desk, ceiling], "turn_off", None),
                                             ([down, up], "close", None)))
        tools = tools_for(tmp_path, core)
        running = asyncio.create_task(answered(model, tools, debug=True, ahead=ahead))
        await wait_for(lambda: ahead.heard)
        # The words are there while the devices have reported nothing yet.
        words = ("Example desk verified off; Example ceiling already_set off; "
                 "Example shade already_set closed; Example blind moving closing.")
        assert ahead.heard == [words, "<end>"] and not running.done()
        assert {entity_id for entity_id, *_ in core.sent} == {desk["entity_id"], up["entity_id"]}
        core.ready.set()
        text, frames = await running
        assert text == words and ahead.heard == [words, "<end>"]
        assert len(model.requests) == 2 and tools.action_issued
        # The trace reads as if the round had waited, and says that it had not.
        labels = [frame["label"] for frame in frames]
        assert labels == ["Agent context", "OpenAI Responses request", "OpenAI round timing",
                          "Home Assistant tool results", "Answer drafted during the change",
                          "OpenAI Responses request", "OpenAI round timing"]
        assert frames[4]["data"].keys() == {"outcome", "ahead_ms"}
        assert frames[4]["data"]["outcome"] == "used" and frames[6]["data"]["round"] == 2
        core.home.stop()

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    [line] = logged(caplog, "draft")
    assert "outcome=used" in line


def test_a_draft_sends_the_very_request_that_would_follow_the_change(tmp_path):
    async def requests(name, draft):
        core = Core(lamp("on"), shade("open", 100))
        model = Model(change(([lamp()], "turn_off", None), ([shade("")], "position", 30)))
        tools = tools_for(tmp_path / name, core)
        core.home.clock_context = lambda: {"now": "2028-01-01T00:00:00+00:00", "timezone": "UTC"}
        if not draft:
            tools.expected_result = AsyncMock(return_value=None)
        text, _ = await answered(model, tools)
        core.home.stop()
        return text, [(request.items, request.allowed) for request in model.requests]

    async def scenario():
        with_draft, without = await requests("draft", True), await requests("plain", False)
        assert with_draft == without
        assert not with_draft[1][1][1] & ONE_REQUEST  # The second request offers no other change.

    asyncio.run(scenario())


@pytest.mark.parametrize("report", [None, "standby"], ids=["no report", "another state"])
def test_a_draft_falls_when_a_device_reports_something_else(tmp_path, caplog, report):
    async def scenario():
        good, bad = lamp("on", "good"), lamp("on", "bad")
        core = Core(good, bad, reports={bad["entity_id"]: report})
        ahead, model = Ahead(), Model(change(([good, bad], "turn_off", None)))
        text, frames = await answered(model, tools_for(tmp_path, core), debug=True, ahead=ahead)
        real = "Example good verified off; Example bad unknown None."
        assert text == real  # Only what is true comes as the answer.
        assert ahead.heard == ["Example good verified off; Example bad verified off.", "<end>",
                               "<drop>"]
        drafted, final = model.requests[1:]
        assert drafted.items[:-1] == final.items[:-1] and drafted.allowed == final.allowed
        assert "unknown" in final.items[-1]["output"]
        [note] = [frame["data"] for frame in frames
                  if frame["label"] == "Answer drafted during the change"]
        assert note["outcome"] == "dropped" and note["text"] == ahead.heard[0]
        assert [line["outcome"] for line in note["expected"][0]["applied"]] == ["verified"] * 2
        # The trace holds the rounds that count, in order; the draft's own frames are left out.
        assert [frame["data"]["round"] for frame in frames
                if frame["label"] == "OpenAI round timing"] == [1, 2]
        core.home.stop()

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    assert "outcome=dropped" in logged(caplog, "draft")[0]


def test_a_device_changed_by_someone_else_meanwhile_drops_the_draft(tmp_path):
    """The call waits for the end of the request; the light goes off by hand before it."""
    async def scenario():
        core, ahead = Core(lamp("on")), Ahead()
        tools = tools_for(tmp_path, core)
        tools.write_gate = asyncio.Event()
        model = Model(change(([lamp()], "turn_off", None)))
        running = asyncio.create_task(answered(model, tools, ahead=ahead))
        await wait_for(lambda: "<end>" in ahead.heard)
        assert ahead.heard[0] == "Example lamp verified off."
        core.show("light.example_lamp", "off")
        tools.write_gate.set()
        text, _ = await running
        assert text == "Example lamp already_set off." and ahead.heard[-1] == "<drop>"
        assert not core.sent
        core.home.stop()

    asyncio.run(scenario())


def test_a_draft_still_being_written_goes_on_as_the_answer(tmp_path):
    async def scenario():
        core, ahead, rest = Core(lamp("on")), Ahead(), asyncio.Event()
        core.ready.clear()
        model = Model(change(([lamp()], "turn_off", None)),
                      answer=lambda items, number: ["The lamp ", "is ", rest, "off."])
        deltas = []

        async def listen():
            async for kind, value in reply(model, tools_for(tmp_path, core), [], ahead=ahead):
                deltas.append((kind, value))

        running = asyncio.create_task(listen())
        await wait_for(lambda: len(ahead.heard) == 2)
        assert not deltas
        core.ready.set()
        await wait_for(lambda: deltas)
        # What was written ahead comes at once, and the rest as it is written, once.
        assert deltas == [("delta", "The lamp is ")]
        rest.set()
        await running
        assert deltas == [("delta", "The lamp is "), ("delta", "off.")]
        assert ahead.heard == ["The lamp ", "is "] and len(model.requests) == 2
        core.home.stop()

    asyncio.run(scenario())


def test_a_draft_that_fails_leaves_the_round_as_it_was(tmp_path, caplog):
    async def scenario():
        core, ahead = Core(lamp("on")), Ahead()
        core.ready.clear()
        model = Model(change(([lamp()], "turn_off", None)), answer=lambda items, number:
                      ["The lamp", AppError("OpenAI stopped the response.", 502)]
                      if number == 1 else [told(items)])
        running = asyncio.create_task(answered(model, tools_for(tmp_path, core), ahead=ahead))
        await wait_for(lambda: len(model.requests) == 2 and not model.running)
        core.ready.set()
        assert (await running)[0] == "Example lamp verified off."
        assert ahead.heard == ["The lamp", "<drop>"] and len(model.requests) == 3
        core.home.stop()

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    assert "outcome=failed" in logged(caplog, "draft")[0]


def test_a_draft_that_stands_fails_like_any_other_round(tmp_path):
    async def scenario():
        core, failing = Core(lamp("on")), asyncio.Event()
        model = Model(change(([lamp()], "turn_off", None)), answer=lambda items, number: [
            "The lamp ", failing, AppError("OpenAI stopped the response.", 502)])
        deltas = []
        with pytest.raises(AppError, match="stopped the response"):
            async for kind, value in reply(model, tools_for(tmp_path, core), []):
                deltas.append((kind, value))
                failing.set()
        assert deltas == [("delta", "The lamp ")] and len(model.requests) == 2
        core.home.stop()

    asyncio.run(scenario())


def test_the_tools_a_draft_asks_for_wait_until_it_stands(tmp_path):
    async def scenario():
        core, ahead = Core(lamp("on")), Ahead()
        core.ready.clear()
        look = call("find_entities", "call-2", query="lamp", room=None, entity_type=None,
                    device_class=None, device=None, offset=None)
        model = Model(change(([lamp()], "turn_off", None)), answer=lambda items, number:
                      ["One moment. ", look] if number == 1 else ["It is off."])
        tools = tools_for(tmp_path, core)
        searches = []
        find = tools.find_entities

        async def find_entities(arguments):
            searches.append(core.ready.is_set())
            return await find(arguments)

        tools.find_entities = find_entities
        running = asyncio.create_task(answered(model, tools, ahead=ahead))
        await wait_for(lambda: len(model.requests) == 2 and not model.running)
        assert ahead.heard == ["One moment. "] and not searches  # More may follow: no end yet.
        core.ready.set()
        assert (await running)[0] == "One moment. It is off."
        assert searches == [True] and len(model.requests) == 3
        core.home.stop()

    asyncio.run(scenario())


def test_the_last_round_is_drafted_without_tools(tmp_path):
    async def scenario():
        core = Core(lamp("on"))
        look = {"query": "lamp", "room": None, "entity_type": None, "device_class": None,
                "device": None, "offset": None}

        def answer(items, number):
            if number == ROUNDS - 2:
                return [change(([lamp()], "turn_off", None))]
            return ([told(items)] if number == ROUNDS - 1
                    else [call("find_entities", f"look-{number}", **look)])

        model = Model(call("find_entities", "look-0", **look), answer=answer)
        assert (await answered(model, tools_for(tmp_path, core)))[0] == "Example lamp verified off."
        assert len(model.requests) == ROUNDS and model.requests[-1].allowed == set()
        assert "control_home" in model.requests[-2].allowed
        core.home.stop()

    asyncio.run(scenario())


def test_words_before_the_change_come_before_its_answer(tmp_path):
    async def scenario():
        core = Core(lamp("on"))
        model = Model(change(([lamp()], "turn_off", None)), first=["Turning it off. "])
        text, _ = await answered(model, tools_for(tmp_path, core))
        assert text == "Turning it off. Example lamp verified off."
        core.home.stop()

    asyncio.run(scenario())


def asks(mode):
    def prepare(core, tools):
        tools.store.save_control_permission("light", "", mode)
        tools.approve_proposal = AsyncMock(side_effect=lambda result: result)
    return prepare


def offline(core, tools):
    core.home._watching = False
    core.home.refresh = AsyncMock()


def used_up(core, tools):
    tools.action_issued = True


UNDRAFTED = {
    "a change that asks for consent": ([change(([lamp()], "turn_off", None))], asks("consent")),
    "a change that asks for a review": ([change(([lamp()], "turn_off", None))], asks("confirm")),
    "a blocked change": ([change(([lamp()], "turn_off", None))], asks("block")),
    "a change without a target": ([change((None, "turn_off", None))], None),
    "an unknown device": ([change(([lamp(name="other")], "turn_off", None))], None),
    "a device named twice": ([change(([lamp()], "turn_off", None), ([lamp()], "turn_on", None))],
                             None),
    "a call that is no JSON": ([{**change(), "arguments": "{"}], None),
    "a call that is no object": ([{**change(), "arguments": "[]"}], None),
    "a second change in the turn": ([change(([lamp()], "turn_off", None))], used_up),
    "another call beside the change": ([change(([lamp()], "turn_off", None)),
                                        call("read_home", "call-2", targets=None, room=None,
                                             entity_type="light")], None),
    "a reading": ([call("read_home", targets=None, room=None, entity_type="light")], None),
    "a home whose events are not heard": ([change(([lamp()], "turn_off", None))], offline),
    "a shade that reports no position": ([change(([shade("")], "position", 40))], None),
}


@pytest.mark.parametrize(("calls", "prepare"), UNDRAFTED.values(), ids=UNDRAFTED)
def test_other_calls_are_answered_only_by_their_result(tmp_path, caplog, calls, prepare):
    async def scenario():
        core = Core(lamp("on"), shade("open"))
        tools = tools_for(tmp_path, core)
        if prepare:
            prepare(core, tools)
        core.home.mcp.read = AsyncMock(return_value={"content": []})
        order = []
        run = tools.run

        async def ran(name, arguments):
            result = await run(name, arguments)
            order.append(name)
            return result

        tools.run = ran
        model = Model(*calls, answer=lambda items, number: order.append("asked") or ["Done."])
        assert (await answered(model, tools))[0] == "Done."
        assert order[-1] == "asked" and len(model.requests) == 2
        core.home.stop()

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    assert not logged(caplog, "draft")
    assert all(record.levelno == logging.INFO for record in caplog.records)


def test_an_expectation_that_breaks_does_not_break_the_change(tmp_path, caplog):
    async def scenario():
        core = Core(lamp("on"))
        core.home.expected_change = lambda entity, desired: {}[entity]
        text, _ = await answered(Model(change(([lamp()], "turn_off", None))),
                                 tools_for(tmp_path, core))
        assert text == "Example lamp verified off." and core.sent
        core.home.stop()

    asyncio.run(scenario())
    assert "result of a home change ahead" in caplog.text


def test_the_draft_ends_with_a_reply_that_is_given_up(tmp_path):
    async def scenario():
        core = Core(lamp("on"))
        core.ready.clear()
        model = Model(change(([lamp()], "turn_off", None)),
                      answer=lambda items, number: ["The lamp", asyncio.Event()])
        running = asyncio.create_task(answered(model, tools_for(tmp_path, core)))
        await wait_for(lambda: len(model.requests) == 2 and model.running)
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        assert not model.running and running.cancelled()
        core.home.stop()

    asyncio.run(scenario())


# The voice.


class Voices:
    """The speech connections of a call: what each was given to say, and whether it closed."""

    def __init__(self, fail=lambda number: None):
        self.made, voices = [], self

        class Speech:
            def __init__(self, store, key, mark, voice="cedar", *, model, max_seconds):
                self.said, self.closed, self.number = [], False, len(voices.made)
                self.mark = mark
                voices.made.append(self)

            async def open(self):
                pass

            async def speak(self, script, emit):
                self.said.append(script)
                if error := fail(self.number):
                    raise error
                self.mark("tts_first_audio", ms=1)
                await emit(str(script).encode("utf-16-le"))

            async def finish(self):
                pass

            async def close(self):
                self.closed = True

        self.Speech = Speech


@asynccontextmanager
async def spoken_call(tmp_path, core, model, *, voices=None, **options):
    """A speaker's call to a home, answered by `model`."""
    app = session_app(tmp_path)
    async with app.router.lifespan_context(app):
        runtime = app.state.runtime
        configure(runtime, save_household_voice=1)
        for domain in SERVICES:
            runtime.store.save_control_permission(domain, "", "allow")
        runtime.home, runtime.provider = core.home, model
        socket, voices = SpeakerSocket(), voices or Voices()
        speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True, **options)
        Transcriber, _, transcribers, _ = services(["Request"])
        with (
            patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
            patch("bratan_ai.speech_providers.SpeechStream", voices.Speech),
            patch("bratan_ai.voice_session.transcribe", AsyncMock(return_value="Request, longer")),
            patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
        ):
            running = asyncio.create_task(speaker.run())
            await socket.event("ready")
            await wait_for(lambda: transcribers and transcribers[0].available)
            try:
                yield SimpleNamespace(socket=socket, speaker=speaker, voices=voices.made,
                                      runtime=runtime, call=running)
            finally:
                core.ready.set()
                model.found.set()
                socket.put(command="stop")
                await asyncio.wait_for(running, 3)
                core.home.stop()


def heard(socket):
    return b"".join(socket.audio).decode("utf-16-le")


def drafted(call):
    """Whether the reply's first connection has said a draft."""
    return bool(call.voices and call.voices[0].said)


def saved_turn(runtime):
    [thread] = runtime.journal.list(HOUSEHOLD)
    return runtime.journal.page(thread["id"], HOUSEHOLD)["turns"][-1]


def test_the_speaker_hears_the_draft_the_moment_the_devices_report(tmp_path, caplog):
    async def scenario():
        core, model = Core(lamp("on")), Model(change(([lamp()], "turn_off", None)))
        core.ready.clear()
        async with spoken_call(tmp_path, core, model) as call:
            call.socket.speak(quiet_blocks=40)
            words = "Example lamp verified off."
            await wait_for(lambda: drafted(call) and call.voices[0].closed)
            assert call.voices[0].said == [words] and not core.sent
            call.socket.speak(voice_blocks=0)  # The pause runs out: the request is confirmed.
            assert await call.socket.event("reply") == ""
            await wait_for(lambda: core.sent)
            await asyncio.sleep(0.02)
            # It is written and said, but neither heard nor shown: the lamp has not reported.
            # The speaker knows only that speech is on its way, and can connect to it meanwhile.
            assert not call.socket.audio and call.socket.kinds()[-1] == "synthesizing"
            assert words not in json.dumps(call.socket.events)
            core.ready.set()
            await call.socket.event("audio_end")
            assert heard(call.socket) == words and len(call.voices) == 1
            assert call.socket.kinds().count("synthesizing") == 1
            call.socket.put(command="playback_finished")
            call.socket.put(command="listen")
            await wait_for(lambda: call.speaker.phase == "listening")
            assert saved_turn(call.runtime)["response"] == words
        assert len(model.requests) == 2

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    [summary] = logged(caplog, "turn_summary", outcome="answered")
    timing = dict(field.split("=", 1) for field in summary.split() if "=" in field)
    # The words and their audio were ready before the first audio could go out.
    assert (int(timing["agent_first_text_ms"]) <= int(timing["tts_first_audio_ms"])
            <= int(timing["ttfu_ms"]))
    assert "ready_ms=0" in logged(caplog, "reply_started")[0]


def test_a_draft_that_falls_is_never_heard(tmp_path, caplog):
    async def scenario():
        core = Core(lamp("on"), reports={"light.example_lamp": None})
        core.ready.clear()
        model = Model(change(([lamp()], "turn_off", None)))
        async with spoken_call(tmp_path, core, model) as call:
            call.socket.speak()
            await wait_for(lambda: drafted(call) and call.voices[0].closed)
            core.ready.set()
            await call.socket.event("audio_end")
            real = "Example lamp unknown None."
            assert heard(call.socket) == real
            assert [voice.said for voice in call.voices] == [["Example lamp verified off."], [real]]
            assert call.socket.kinds().count("audio_end") == 1
            call.socket.put(command="playback_finished")
            call.socket.put(command="listen")
            await wait_for(lambda: call.speaker.phase == "listening")
            turn = saved_turn(call.runtime)
            assert turn["response"] == real
            [thread] = call.runtime.journal.list(HOUSEHOLD)
            frames = call.runtime.journal.trace(thread["id"], turn["id"], HOUSEHOLD)
            [timing] = [frame["data"] for frame in frames
                        if frame["label"] == "Voice turn timing"]
            # The turn tells of the speech that was heard, not of the one that was dropped.
            assert timing["summary"][-1].count("first audio") == 1
            assert timing["agent_first_text_ms"] >= timing["confirmed_ms"]
        assert all(voice.closed for voice in call.voices)

    asyncio.run(scenario())


@pytest.mark.parametrize("report", ["off", None], ids=["the draft stands", "the draft falls"])
def test_a_draft_still_being_written_when_the_devices_report_is_said_once(tmp_path, report):
    async def scenario():
        core, rest = Core(lamp("on"), reports={"light.example_lamp": report}), asyncio.Event()
        core.ready.clear()
        first = "The lamp is off now, and so is everything else in this room."  # Said by itself.
        model = Model(change(([lamp()], "turn_off", None)), answer=lambda items, number:
                      [first + " ", rest, "Good night."] if number == 1 else [told(items)])
        async with spoken_call(tmp_path, core, model) as call:
            call.socket.speak()
            await wait_for(lambda: drafted(call))
            core.ready.set()
            await wait_for(lambda: call.socket.audio)
            if report:
                assert heard(call.socket) == first
                rest.set()
            await call.socket.event("audio_end")
            assert heard(call.socket) == (first + "Good night." if report
                                          else "Example lamp unknown None.")
            call.socket.put(command="playback_finished")
            call.socket.put(command="listen")
            await wait_for(lambda: call.speaker.phase == "listening")
            assert all(voice.closed for voice in call.voices) and not model.running

    asyncio.run(scenario())


def test_the_speech_in_a_drafts_place_tells_why_it_failed(tmp_path):
    async def scenario():
        core = Core(lamp("on"), reports={"light.example_lamp": None})
        voices = Voices(fail=lambda number: AppError("No voice today.", 502) if number else None)
        model = Model(change(([lamp()], "turn_off", None)))
        async with spoken_call(tmp_path, core, model, voices=voices) as call:
            call.socket.speak()
            assert await call.socket.event("error") == "No voice today."
            assert not call.socket.audio

    asyncio.run(scenario())


def test_words_that_are_already_being_said_are_followed_only_by_what_stands(tmp_path):
    async def scenario():
        core = Core(lamp("on"), reports={"light.example_lamp": None})
        core.ready.clear()
        model = Model(change(([lamp()], "turn_off", None)), first=["Turning it off now. "])
        async with spoken_call(tmp_path, core, model) as call:
            call.socket.speak()
            await wait_for(lambda: len(model.requests) == 2 and not model.running)
            await asyncio.sleep(0.02)
            core.ready.set()
            await call.socket.event("audio_end")
            assert heard(call.socket) == "Turning it off now. Example lamp unknown None."
            assert len(call.voices) == 1
            call.socket.put(command="playback_finished")
            call.socket.put(command="listen")

    asyncio.run(scenario())


def test_speech_that_goes_on_takes_the_draft_back_and_changes_nothing(tmp_path):
    async def scenario():
        core = Core(lamp("on"), shade("open", 100))
        model = Model(change(([lamp()], "turn_off", None)), answer=lambda items, number: (
            [change(([shade("")], "close", None))] if number == 2 else [told(items)]))
        async with spoken_call(tmp_path, core, model) as call:
            call.socket.speak(quiet_blocks=40)
            await wait_for(lambda: drafted(call))  # Within the pause.
            assert not core.sent
            call.socket.speak(voice_blocks=6)  # The request goes on: "no, close the shade".
            await call.socket.event("audio_end")
            assert heard(call.socket) == "Example shade moving closing."
            assert core.sent == [("cover.example_shade", "close_cover", {})]
            assert call.voices[0].closed and call.voices[0].said == ["Example lamp verified off."]
            call.socket.put(command="playback_finished")
            call.socket.put(command="listen")

    asyncio.run(scenario())


@pytest.mark.parametrize("report", ["off", None], ids=["the draft stands", "the draft falls"])
def test_a_reply_stopped_during_the_change_is_saved_and_said_no_more(tmp_path, report):
    async def scenario():
        core = Core(lamp("on"), reports={"light.example_lamp": report})
        core.ready.clear()
        model = Model(change(([lamp()], "turn_off", None)))
        async with spoken_call(tmp_path, core, model) as call:
            call.socket.speak()
            await wait_for(lambda: drafted(call))
            call.socket.put(command="playback_finished")  # The speaker's own stop.
            call.socket.put(command="listen")
            await wait_for(lambda: call.speaker.phase == "listening")
            core.ready.set()
            await asyncio.gather(call.speaker.previous_answer)
            assert not call.socket.audio
            assert sum(bool(voice.said) for voice in call.voices) == 1
            assert saved_turn(call.runtime)["response"] == (
                "Example lamp verified off." if report else "Example lamp unknown None.")

    asyncio.run(scenario())


def test_a_reply_that_ends_before_its_draft_is_settled_says_why(tmp_path, caplog):
    """The devices take longer than an answer may: the draft's words are dropped for the notice."""
    async def scenario():
        core = Core(lamp("on"))
        core.ready.clear()
        model = Model(change(([lamp()], "turn_off", None)))
        async with spoken_call(tmp_path, core, model) as call:
            call.runtime.options = replace(call.runtime.options, answer_timeout_seconds=0.2)
            call.socket.speak()
            await call.socket.event("audio_end")
            assert heard(call.socket) == "The request timed out."
            first, second = call.voices
            assert first.said == ["Example lamp verified off."] and first.closed
            [notice] = second.said
            assert isinstance(notice, Notice)
            call.socket.put(command="playback_finished")
            call.socket.put(command="listen")

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    [summary] = logged(caplog, "turn_summary", outcome="answered")
    assert "tts_first_audio_ms" in summary and "agent_first_text_ms" not in summary


def test_a_draft_whose_speech_fails_is_said_by_another_connection(tmp_path):
    async def scenario():
        core = Core(lamp("on"))
        core.ready.clear()
        voices = Voices(fail=lambda number: AppError("The speech service failed.", 502)
                        if number == 0 else None)
        model = Model(change(([lamp()], "turn_off", None)))
        async with spoken_call(tmp_path, core, model, voices=voices) as call:
            call.socket.speak()
            await wait_for(lambda: len(call.voices) == 2 and call.voices[1].closed)
            assert not call.socket.audio
            core.ready.set()
            await call.socket.event("audio_end")
            assert heard(call.socket) == "Example lamp verified off."
            assert len(call.voices) == 2 and len(model.requests) == 2
            call.socket.put(command="playback_finished")
            call.socket.put(command="listen")

    asyncio.run(scenario())
