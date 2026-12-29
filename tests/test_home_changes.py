"""The answer to a home change comes while the devices are still at it: it says what they are
doing, and a second sentence follows if one of them did not do that."""

import asyncio
import copy
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from bratan_ai import prompts
from bratan_ai.assistant import ROUNDS, HomeTools, entity_handle, reply
from bratan_ai.errors import AppError
from bratan_ai.home_control import NOT_NOW, NOT_SENT
from bratan_ai.journal import HOUSEHOLD
from bratan_ai.provider import DebugFrame, ModelResult, RoundTiming
from bratan_ai.speech import Notice
from bratan_ai.store import Store
from bratan_ai.voice_session import VoiceSession
from core_socket import SERVICES, Core, Refused, device, lamp, shade
from test_speaker import SpeakerSocket, configure, logged, services, session_app, wait_for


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
    """The words a model finds for what it hears last: what the devices do, or have not done."""
    last = items[-1]
    result = json.loads(last["output"] if "output" in last
                        else last["content"].removeprefix(prompts.CHANGE_NEWS))
    if "applied" not in result:
        return result.get("error", "Nothing changed.")
    return "; ".join(" ".join(filter(None, (line["name"], line["outcome"], line.get("state"))))
                     for line in result["applied"]) + "."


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


def tools_for(tmp_path, core, **options):
    return HomeTools(core.home, Store(tmp_path), HOUSEHOLD, request_text="request", **options)


async def answered(model, tools, *, debug=False, pause=None):
    events = [event async for event in reply(
        model, tools, [{"role": "user", "content": "request"}], debug=debug, pause=pause)]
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
    # Home Assistant takes commands for what it knows no state of.
    "an option while none is chosen": (
        device("select", "scene", "unknown", options=["Read", "Unwind"]), "Unwind", "verified",
        "Unwind"),
    "a lamp in an unknown state turns on": (lamp("unknown"), "on", "verified", "on"),
    "a lamp in an unknown state turns off": (lamp("unknown"), "off", "verified", "off"),
    "a shade in an unknown state opens": (shade("unknown"), "open", "moving", "opening"),
}


async def real_change(core, item, desired):
    [result] = await core.home.change([(item, desired)], lambda: True)
    return result


@pytest.mark.parametrize(("row", "desired", "outcome", "state"), OBEDIENT.values(), ids=OBEDIENT)
def test_what_is_told_at_once_is_what_a_device_does_as_it_is_told(row, desired, outcome, state):
    async def scenario():
        core = Core(row)
        [item] = await core.home.catalog()
        result = {"outcome": outcome, "state": state}
        [told] = core.home.expected_changes([(item, desired)])
        # That it is done is not known yet, only that it was so already or that it sets out.
        assert told == ({"outcome": "in_progress"} if outcome == "verified" else result)
        assert not core.sent  # Nothing changes by telling.
        assert await real_change(core, item, desired) == result
        assert bool(core.sent) is (outcome != "already_set")
        core.home.stop()

    asyncio.run(scenario())


def test_what_a_device_cannot_do_now_is_told_at_once_as_it_will_be_reported():
    async def scenario():
        gone = device("select", "mode", "Day", options=["Day", "Night"])
        core = Core(lamp("unavailable"), gone, lamp("on", "removed"))
        light, removed, select = sorted(await core.home.catalog(), key=lambda item: item.id)
        core.home._states[gone["entity_id"]] = device("select", "mode", "Day", options=["Day"])
        del core.home._states[removed.id]
        for item, desired, reason in (
                (light, "on", NOT_SENT), (select, "Night", NOT_NOW), (removed, "off", NOT_SENT)):
            [told] = core.home.expected_changes([(item, desired)])
            assert told == {"outcome": "blocked", "reason": reason}
            assert await real_change(core, item, desired) == told
        assert not core.sent
        core.home.stop()

    asyncio.run(scenario())


def test_a_shade_without_a_position_is_only_known_to_be_on_its_way():
    async def scenario():
        core = Core(shade("open"))
        [item] = await core.home.catalog()  # It can go either way to a position.
        assert core.home.expected_changes([(item, PLACE)]) == [{"outcome": "in_progress"}]
        core.home.stop()

    asyncio.run(scenario())


@pytest.mark.parametrize(("report", "result"), [
    ("opening", {"outcome": "moving", "state": "opening"}),
    ("open", {"outcome": "verified", "state": "open"}),
    (None, {"outcome": "sent", "state": "closing"}),
])
def test_a_shade_still_moving_the_other_way_is_no_report_of_the_change(report, result):
    """Asked to open while it closed, a shade was reported as "moving, closing" (December 18)."""
    async def scenario():
        row = shade("closing", 70)
        core = Core(row, reports={row["entity_id"]: report})
        [item] = await core.home.catalog()
        assert await real_change(core, item, "open") == result
        core.home.stop()

    asyncio.run(scenario())


# The reply loop.


def listened(model, tools, **options):
    """A reply that is being written: its task and the words of it so far."""
    words = []

    async def listen():
        async for kind, value in reply(model, tools, [], **options):
            if kind == "delta":
                words.append(value)

    return asyncio.create_task(listen()), words


LOOK = {"query": "lamp", "room": None, "entity_type": None, "device_class": None, "device": None,
        "offset": None}


def test_the_answer_does_not_wait_for_the_devices(tmp_path, caplog):
    async def scenario():
        desk, ceiling, down = lamp("on", "desk"), lamp("off", "ceiling"), shade("closed", 0)
        up, gone = shade("open", 100, "blind"), lamp("unavailable", "gone")
        core, pause = Core(desk, ceiling, down, up, gone), Mock()
        core.ready.clear()
        model = Model(change(([desk, ceiling, gone], "turn_off", None),
                             ([down, up], "close", None)))
        tools = tools_for(tmp_path, core)
        running, said = listened(model, tools, pause=pause)
        await wait_for(lambda: pause.called)
        # The words are there, and the reply is not over: the devices have reported nothing yet.
        words = ("Example desk in_progress; Example ceiling already_set off; "
                 "Example gone blocked; Example shade already_set closed; "
                 "Example blind moving closing.")
        assert said == [words] and not running.done() and not tools.observations
        await wait_for(lambda: len(core.sent) == 2)
        assert {entity_id for entity_id, *_ in core.sent} == {desk["entity_id"], up["entity_id"]}
        first, second = model.requests
        assert "control_home" in first.allowed and "control_home" not in second.allowed
        result = json.loads(second.items[-1]["output"])
        assert result["note"] == prompts.UNDER_WAY and "before" not in str(result)
        core.ready.set()
        await running
        assert said == [words] and len(model.requests) == 2 and pause.call_count == 1
        # A later turn gets what the devices did, and how they were.
        [evidence] = tools.observations
        lines = evidence["data"]["result"]["applied"]
        assert evidence["source"] == "control_home" and "changes" in evidence["data"]["arguments"]
        assert [line["outcome"] for line in lines] == [
            "verified", "already_set", "blocked", "already_set", "moving"]
        assert lines[0]["before"] == {"state": "on"} and "note" not in evidence["data"]["result"]
        core.home.stop()

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    [line] = logged(caplog, "change")
    assert "outcome=ok devices=5 late=0 failed=1 ms=" in line
    [line] = logged(caplog, "tool")
    assert "name=control_home outcome=ok devices=5 ms=" in line


def test_a_result_with_nothing_under_way_needs_no_note(tmp_path):
    async def scenario():
        core = Core(lamp("off"), shade("open", 100))
        model = Model(change(([lamp()], "turn_off", None), ([shade("")], "close", None)))
        assert (await answered(model, tools_for(tmp_path, core)))[0] == (
            "Example lamp already_set off; Example shade moving closing.")
        assert json.loads(model.requests[1].items[-1]["output"]).keys() == {"applied"}
        core.home.stop()

    asyncio.run(scenario())


OTHERWISE = {
    "no report": (None, "Example bad sent on.", "late=1 failed=0"),
    "another state": ("standby", "Example bad sent standby.", "late=1 failed=0"),
    "a refusal": (Refused("failed"), "Example bad unknown on.", "late=0 failed=1"),
}


@pytest.mark.parametrize(("report", "news", "counts"), OTHERWISE.values(), ids=OTHERWISE)
def test_a_device_that_did_otherwise_is_told_afterwards(tmp_path, caplog, report, news, counts):
    async def scenario():
        good, bad = lamp("on", "good"), lamp("on", "bad")

        async def reported():
            return report

        core = Core(good, bad, reports={bad["entity_id"]: None if report is None else reported})
        core.home.REPORT_SECONDS = 0.25
        model = Model(change(([good, bad], "turn_off", None)))
        pause = Mock()
        text, frames = await answered(model, tools_for(tmp_path, core), debug=True, pause=pause)
        assert text == "Example good in_progress; Example bad in_progress.\n\n" + news
        assert pause.call_count == 1  # Its first words are said while the second are written.
        first, last = model.requests[1:]
        assert last.items[:len(first.items)] == first.items and last.allowed == set()
        assert last.items[-1]["role"] == "developer"
        told = json.loads(last.items[-1]["content"].removeprefix(prompts.CHANGE_NEWS))
        [line] = told["applied"]  # Only that one, and not how it was.
        assert line["name"] == "Example bad" and "before" not in line
        assert [frame["label"] for frame in frames] == [
            "Agent context", "OpenAI Responses request", "OpenAI round timing",
            "Home Assistant tool results", "OpenAI Responses request", "OpenAI round timing",
            "What the devices did", "OpenAI Responses request", "OpenAI round timing"]
        assert [frame["data"]["round"] for frame in frames
                if frame["label"] == "OpenAI round timing"] == [1, 2, 3]
        result = frames[6]["data"]
        assert [line["outcome"] for line in result["applied"]] == [
            "verified", news.split()[2]] and result["ms"] >= 0
        core.home.stop()

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    assert counts in logged(caplog, "change")[0]


@pytest.mark.parametrize(("report", "news"), [
    (None, "\n\nExample shade sent open."), ("closed", "")], ids=["it stays", "it is quick"])
def test_a_shade_that_sets_out_is_told_of_again_only_if_it_stays(tmp_path, report, news):
    async def scenario():
        core = Core(shade("open", 100), reports={"cover.example_shade": report})
        model = Model(change(([shade("")], "close", None)))
        text, _ = await answered(model, tools_for(tmp_path, core))
        assert text == "Example shade moving closing." + news
        core.home.stop()

    asyncio.run(scenario())


def test_what_happens_before_the_turn_is_confirmed_counts(tmp_path):
    """The devices get their commands only then: one is off by hand already, another is back."""
    async def scenario():
        desk, back, shut = lamp("on", "desk"), lamp("unavailable", "back"), shade("open", 100)
        core = Core(desk, back, shut)
        tools = tools_for(tmp_path, core)
        tools.write_gate, tools.on_write_wait = asyncio.Event(), Mock()
        model = Model(change(([desk], "turn_off", None), ([back], "turn_on", None),
                             ([shut], "close", None)))
        running, said = listened(model, tools)
        await wait_for(lambda: said and not model.running)
        assert said == ["Example desk in_progress; Example back blocked; "
                        "Example shade moving closing."]
        tools.on_write_wait.assert_called_once_with("control_home")
        core.show(desk["entity_id"], "off")
        core.show(back["entity_id"], "off")
        tools.write_gate.set()
        await running
        assert said[1:] == ["\n\n", "Example back verified on."]
        assert [entity_id for entity_id, *_ in core.sent] == [
            back["entity_id"], shut["entity_id"]]
        core.home.stop()

    asyncio.run(scenario())


def test_a_change_that_is_refused_as_a_whole_is_told_afterwards(tmp_path, caplog):
    async def scenario():
        core = Core(lamp("on"))
        tools = tools_for(tmp_path, core)
        tools.write_gate = asyncio.Event()
        running, said = listened(Model(change(([lamp()], "turn_off", None))), tools)
        await wait_for(lambda: said)
        tools.store.save_control_permission("light", "", "block")
        tools.write_gate.set()
        await running
        error = "Home control permissions changed. Ask for the action again."
        assert said == ["Example lamp in_progress.", "\n\n", error] and not core.sent
        assert tools.observations[0]["data"]["result"] == {"error": error}
        core.home.stop()

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    assert "outcome=failed devices=0" in logged(caplog, "change")[0]


STOPPED = AppError("OpenAI stopped the response.", 502)


UNTOLD = {  # What the lamp reports, whether it may not be changed, the round that fails, and how.
    "no second sentence": (None, False, 2, [], "Not confirmed: Example lamp."),
    "an error in its place": (None, False, 2, [STOPPED], "Not confirmed: Example lamp."),
    "no answer": (None, False, 1, [STOPPED], "Not confirmed: Example lamp."),
    "no answer and no change": ("off", True, 1, [STOPPED],
                                "Home control permissions changed. Ask for the action again."),
    "no answer to a good change": ("off", False, 1, [STOPPED], "OpenAI stopped the response."),
}


@pytest.mark.parametrize(("report", "blocked", "failing", "ending", "error"), UNTOLD.values(),
                         ids=UNTOLD)
def test_what_was_not_done_is_told_even_if_the_agent_fails(
        tmp_path, report, blocked, failing, ending, error):
    async def scenario():
        core = Core(lamp("on"), reports={"light.example_lamp": report})
        core.ready.clear()
        model = Model(change(([lamp()], "turn_off", None)), answer=lambda items, number: (
            ending if number == failing else [told(items)]))
        tools = tools_for(tmp_path, core)
        tools.write_gate = asyncio.Event()
        running, said = listened(model, tools)
        await wait_for(lambda: len(model.requests) == 2 and not model.running)
        assert not running.done() and not core.sent  # The home is changed all the same.
        if blocked:
            tools.store.save_control_permission("light", "", "block")
        tools.write_gate.set()
        await wait_for(lambda: core.sent or blocked)
        assert blocked or not running.done()
        core.ready.set()
        with pytest.raises(AppError) as raised:
            await running
        assert str(raised.value) == error
        assert said == (["Example lamp in_progress.", "\n\n"] if failing == 2 else [])
        core.home.stop()

    asyncio.run(scenario())


def test_tools_that_read_the_home_find_it_changed(tmp_path):
    async def scenario():
        core = Core(lamp("on"))
        core.ready.clear()
        look = call("find_entities", "call-2", **LOOK)
        model = Model(change(([lamp()], "turn_off", None)), answer=lambda items, number:
                      ["Turning it off. ", look] if number == 1 else ["It is off."])
        tools = tools_for(tmp_path, core)
        searches, find = [], tools.find_entities

        async def find_entities(arguments):
            searches.append(core.ready.is_set())
            return await find(arguments)

        tools.find_entities = find_entities
        running, said = listened(model, tools)
        await wait_for(lambda: len(model.requests) == 2 and not model.running and core.sent)
        # Another change is not made in this turn, which needs no waiting to say.
        assert await tools.run("control_home", {}) == {
            "error": "This tool is disabled for the current turn."}
        assert said == ["Turning it off. "] and not searches
        core.ready.set()
        await running
        assert "".join(said) == "Turning it off. It is off." and searches == [True]
        assert len(model.requests) == 3
        assert [evidence["source"] for evidence in tools.observations] == [
            "control_home", "control_home", "find_entities"]  # The refused one, then this one.
        core.home.stop()

    asyncio.run(scenario())


def test_a_wrong_call_can_be_made_again_before_the_turn_is_confirmed(tmp_path, caplog):
    async def scenario():
        core = Core(lamp("on"))
        wrong, right = (change(([lamp()], action, None), call_id=action)
                        for action in ("open", "turn_off"))
        model = Model(wrong, answer=lambda items, number: (
            [right] if number == 1 else [told(items)]))
        tools = tools_for(tmp_path, core)
        tools.write_gate = asyncio.Event()
        running, said = listened(model, tools)
        await wait_for(lambda: said)
        assert said == ["Example lamp in_progress."] and not core.sent
        tools.write_gate.set()
        await running
        assert core.sent == [("light.example_lamp", "turn_off", {})] and len(said) == 1
        core.home.stop()

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    assert [line.split("outcome=")[1].split()[0] for line in logged(caplog, "tool")] == [
        "failed", "ok"]


@pytest.mark.parametrize(("writing", "sent"), [(True, False), (False, False), (False, True)],
                         ids=["while it is written", "before the change", "during the change"])
def test_a_change_ends_with_a_reply_that_is_given_up(tmp_path, caplog, writing, sent):
    async def scenario():
        core = Core(lamp("on"))
        core.ready.clear()
        tools = tools_for(tmp_path, core)
        tools.write_gate = asyncio.Event()
        if sent:
            tools.write_gate.set()
        model = Model(change(([lamp()], "turn_off", None)), answer=lambda items, number: [
            told(items), *([asyncio.Event()] if writing else [])])
        running, said = listened(model, tools)
        await wait_for(lambda: said and bool(model.running) is writing
                       and bool(core.sent) is sent)
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        assert running.cancelled() and tools.change.task.cancelled() and not tools.observations
        assert bool(core.sent) is sent
        core.home.stop()

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    assert ["outcome=interrupted" in line for line in logged(caplog, "change")] == [True] * sent


def test_news_come_after_the_last_round_too(tmp_path):
    async def scenario():
        core = Core(lamp("on"), reports={"light.example_lamp": None})

        def answer(items, number):
            if number == ROUNDS - 2:
                return [change(([lamp()], "turn_off", None))]
            return ([told(items)] if number > ROUNDS - 2
                    else [call("find_entities", f"look-{number}", **LOOK)])

        model = Model(call("find_entities", "look-0", **LOOK), answer=answer)
        assert (await answered(model, tools_for(tmp_path, core)))[0] == (
            "Example lamp in_progress.\n\nExample lamp sent on.")
        assert [bool(request.allowed) for request in model.requests] == (
            [True] * (ROUNDS - 1) + [False] * 2)
        core.home.stop()

    asyncio.run(scenario())


def test_words_before_the_change_come_before_its_answer(tmp_path):
    async def scenario():
        core = Core(lamp("on"))
        model = Model(change(([lamp()], "turn_off", None)), first=["One moment. "])
        text, _ = await answered(model, tools_for(tmp_path, core))
        assert text == "One moment. Example lamp in_progress."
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


TURN_OFF = change(([lamp()], "turn_off", None))
AWAITED = {  # What the model is told only when it is so, and whether it waits for a confirmed turn.
    "a change that asks for consent": (TURN_OFF, asks("consent"), True),
    "a change that asks for a review": (TURN_OFF, asks("confirm"), True),
    "a home whose events are not heard": (TURN_OFF, offline, True),
    "a blocked change": (TURN_OFF, asks("block"), False),
    "a change without a target": (change((None, "turn_off", None)), None, False),
    "an unknown device": (change(([lamp(name="other")], "turn_off", None)), None, False),
    "a device named twice": (change(([lamp()], "turn_off", None), ([lamp()], "turn_on", None)),
                             None, False),
    "a call that is no JSON": ({**change(), "arguments": "{"}, None, False),
    "a call that is no object": ({**change(), "arguments": "[]"}, None, False),
    "a second change in the turn": (TURN_OFF, used_up, False),
}


@pytest.mark.parametrize(("asked", "prepare", "waits"), AWAITED.values(), ids=AWAITED)
def test_other_calls_are_answered_by_their_result(tmp_path, caplog, asked, prepare, waits):
    async def scenario():
        core = Core(lamp("on"))
        tools = tools_for(tmp_path, core)
        tools.write_gate, tools.on_write_wait = asyncio.Event(), Mock()
        if prepare:
            prepare(core, tools)
        model = Model(asked, answer=lambda items, number: ["Done."])
        running, said = listened(model, tools)
        await wait_for(lambda: tools.on_write_wait.called if waits else said)
        assert bool(said) is not waits and not core.sent
        tools.write_gate.set()
        await running
        assert said == ["Done."] and tools.change is None
        result = json.loads(model.requests[1].items[-1]["output"])
        assert "note" not in result and (prepare is offline) is bool(core.sent)
        core.home.stop()

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    assert not logged(caplog, "change")


# The voice.


class Voices:
    """The speech connections of a call: what each was given to say, and whether it closed. They
    speak while `may_speak` is set."""

    def __init__(self, fail=lambda number: None):
        self.made, self.may_speak, voices = [], asyncio.Event(), self
        self.may_speak.set()

        class Speech:
            def __init__(self, store, key, mark, voice="cedar", *, model, max_seconds,
                         connect_timeout):
                self.said, self.closed, self.number = [], False, len(voices.made)
                self.mark = mark
                voices.made.append(self)

            async def open(self):
                pass

            async def speak(self, script, emit):
                self.said.append(script)
                await voices.may_speak.wait()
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


def saved_turn(runtime):
    [thread] = runtime.journal.list(HOUSEHOLD)
    return runtime.journal.page(thread["id"], HOUSEHOLD)["turns"][-1]


def spoken(call):
    """Whether the reply's first words have been said to the end."""
    return bool(call.voices) and call.voices[0].closed


async def listen_again(call):
    """The speaker has played the reply."""
    call.socket.put(command="playback_finished")
    call.socket.put(command="listen")
    await wait_for(lambda: call.speaker.phase == "listening")


FIRST, SECOND = "Example lamp in_progress.", "Example lamp sent on."


def test_the_speaker_says_what_the_devices_do_while_they_do_it(tmp_path, caplog):
    async def scenario():
        core, model = Core(lamp("on")), Model(change(([lamp()], "turn_off", None)))
        core.ready.clear()
        async with spoken_call(tmp_path, core, model) as call:
            call.socket.speak(quiet_blocks=40)
            await wait_for(lambda: spoken(call))  # Within the pause.
            assert call.voices[0].said == [FIRST] and not core.sent and not call.socket.audio
            call.socket.speak(voice_blocks=0)  # The pause runs out: the request is confirmed.
            assert await call.socket.event("reply") == FIRST
            await wait_for(lambda: core.sent and call.socket.audio)
            await asyncio.sleep(0.02)
            # It is heard, and the reply is not over: the lamp has not reported.
            assert heard(call.socket) == FIRST and "audio_end" not in call.socket.kinds()
            core.ready.set()
            await call.socket.event("audio_end")
            assert heard(call.socket) == FIRST and len(call.voices) == 1
            assert call.socket.kinds().count("synthesizing") == 1
            await listen_again(call)
            assert saved_turn(call.runtime)["response"] == FIRST
        assert len(model.requests) == 2

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    [summary] = logged(caplog, "turn_summary", outcome="answered")
    timing = dict(field.split("=", 1) for field in summary.split() if "=" in field)
    assert timing["write_waits"] == "1" and int(timing["agent_first_text_ms"]) <= int(
        timing["tts_first_audio_ms"]) <= int(timing["ttfu_ms"]) <= int(timing["agent_finished_ms"])


@pytest.mark.parametrize("slow", [False, True], ids=["in time", "at once"])
def test_a_second_sentence_follows_when_a_device_did_not_do_it(tmp_path, caplog, slow):
    """However soon that is known, the first sentence is said before it."""
    async def scenario():
        core = Core(lamp("on"), reports={"light.example_lamp": None})
        voices = Voices()
        if slow:
            voices.may_speak.clear()
        async with spoken_call(tmp_path, core, Model(change(([lamp()], "turn_off", None))),
                               voices=voices) as call:
            call.socket.speak()
            if slow:
                await wait_for(lambda: len(call.voices) == 2)
                assert not call.voices[1].said
                voices.may_speak.set()
            await call.socket.event("audio_end")
            assert heard(call.socket) == FIRST + SECOND
            assert [voice.said for voice in call.voices] == [[FIRST], [SECOND]]
            assert call.socket.kinds().count("audio_end") == 1
            await listen_again(call)
            turn = saved_turn(call.runtime)
            assert turn["response"] == f"{FIRST}\n\n{SECOND}" and turn["status"] == "complete"
            [thread] = call.runtime.journal.list(HOUSEHOLD)
            frames = call.runtime.journal.trace(thread["id"], turn["id"], HOUSEHOLD)
            [timing] = [frame["data"] for frame in frames
                        if frame["label"] == "Voice turn timing"]
            # The turn's times are those of its first sound, and its length is that of both.
            assert timing["summary"][-1].count("first audio") == 1
            assert timing["reply_audio_ms"] == len(heard(call.socket)) * 2 * 500 // 24000
        assert all(voice.closed for voice in call.voices)

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    assert len(logged(caplog, "tts_first_audio")) == len(logged(caplog, "second_tts_first_audio"))


def test_the_second_sentence_has_a_voice_of_its_own_to_fail(tmp_path, caplog):
    async def scenario():
        core = Core(lamp("on"), reports={"light.example_lamp": None})
        voices = Voices(fail=lambda number: AppError("No voice today.", 502) if number else None)
        async with spoken_call(tmp_path, core, Model(change(([lamp()], "turn_off", None))),
                               voices=voices) as call:
            call.socket.speak()
            await call.socket.event("audio_end")
            assert heard(call.socket) == FIRST and "error" not in call.socket.kinds()
            await listen_again(call)
            assert saved_turn(call.runtime)["response"] == f"{FIRST}\n\n{SECOND}"

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    assert logged(caplog, "second_tts_failed") and not logged(caplog, "tts_failed")


@pytest.mark.parametrize(("answer", "said"), [
    (lambda items, number: [], "No answer was returned. Please try again."),
    (lambda items, number: [told(items)] if number == 1 else [STOPPED],
     "Not confirmed: Example lamp."),
], ids=["no words", "no second sentence"])
def test_the_app_says_itself_what_the_agent_did_not(tmp_path, answer, said):
    async def scenario():
        report = None if "confirmed" in said else "off"
        core = Core(lamp("on"), reports={"light.example_lamp": report})
        model = Model(change(([lamp()], "turn_off", None)), answer=answer)
        async with spoken_call(tmp_path, core, model) as call:
            call.socket.speak()
            await call.socket.event("audio_end")
            assert heard(call.socket) == (said if report else FIRST + said)
            [notice] = call.voices[1].said
            assert isinstance(notice, Notice) and notice.sample == "Request"
            await listen_again(call)

    asyncio.run(scenario())


def test_an_answer_whose_time_is_up_says_so_after_its_words(tmp_path):
    """The devices take longer than an answer may."""
    async def scenario():
        core = Core(lamp("on"))
        core.ready.clear()
        model = Model(change(([lamp()], "turn_off", None)))
        async with spoken_call(tmp_path, core, model) as call:
            call.runtime.options = replace(call.runtime.options, answer_timeout_seconds=0.2)
            call.socket.speak()
            await call.socket.event("audio_end")
            assert heard(call.socket) == FIRST + "The request timed out."
            await listen_again(call)

    asyncio.run(scenario())


def test_speech_that_goes_on_takes_the_change_back(tmp_path):
    async def scenario():
        core = Core(lamp("on"), shade("open", 100))
        model = Model(change(([lamp()], "turn_off", None)), answer=lambda items, number: (
            [change(([shade("")], "close", None))] if number == 2 else [told(items)]))
        async with spoken_call(tmp_path, core, model) as call:
            call.socket.speak(quiet_blocks=40)
            await wait_for(lambda: spoken(call))  # Within the pause.
            assert not core.sent
            call.socket.speak(voice_blocks=6)  # The request goes on: "no, close the shade".
            await call.socket.event("audio_end")
            assert heard(call.socket) == "Example shade moving closing."
            assert core.sent == [("cover.example_shade", "close_cover", {})]
            assert call.voices[0].said == [FIRST]
            await listen_again(call)

    asyncio.run(scenario())


@pytest.mark.parametrize("report", ["off", None], ids=["all is well", "a device did not do it"])
@pytest.mark.parametrize("saying", [False, True], ids=["after the words", "during the words"])
def test_a_reply_stopped_during_the_change_is_saved_and_said_no_more(tmp_path, report, saying):
    async def scenario():
        core = Core(lamp("on"), reports={"light.example_lamp": report})
        core.ready.clear()
        voices = Voices()
        if saying:
            voices.may_speak.clear()
        async with spoken_call(tmp_path, core, Model(change(([lamp()], "turn_off", None))),
                               voices=voices) as call:
            call.socket.speak()
            await wait_for(lambda: core.sent and call.voices[0].said
                           and spoken(call) is not saying)
            await listen_again(call)  # The speaker's own stop.
            core.ready.set()
            await asyncio.gather(call.speaker.previous_answer)
            assert heard(call.socket) == ("" if saying else FIRST)
            assert sum(bool(voice.said) for voice in call.voices) == 1
            assert saved_turn(call.runtime)["response"] == (
                FIRST if report else f"{FIRST}\n\n{SECOND}")

    asyncio.run(scenario())


def test_a_reply_stopped_while_both_its_voices_speak_is_silent(tmp_path):
    async def scenario():
        core = Core(lamp("on"), reports={"light.example_lamp": None})
        voices = Voices()
        voices.may_speak.clear()
        async with spoken_call(tmp_path, core, Model(change(([lamp()], "turn_off", None))),
                               voices=voices) as call:
            call.socket.speak()
            await wait_for(lambda: len(call.voices) == 2)
            await listen_again(call)
            await wait_for(lambda: all(voice.closed for voice in call.voices[:2]))
            voices.may_speak.set()
            await asyncio.gather(call.speaker.previous_answer)
            assert not call.socket.audio and not call.voices[1].said

    asyncio.run(scenario())


@pytest.mark.parametrize(("events", "error"), [
    (["Well"], "OpenAI did not complete the response."),
    ([ModelResult([call("find_entities", query="lamp")])], "reached its tool-call limit")])
def test_a_reply_that_never_ends_is_an_error(tmp_path, events, error):
    class Endless:
        async def stream(self, *_, **__):
            for event in events:
                yield event

    async def scenario():
        core = Core(lamp("on"))
        with pytest.raises(AppError, match=error):
            await answered(Endless(), tools_for(tmp_path, core))
        core.home.stop()

    asyncio.run(scenario())
