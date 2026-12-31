"""Promises as the agent makes, lists and cancels them: what is checked before one is kept."""

import asyncio
import json
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from bratan_ai import schema
from bratan_ai.assistant import reply
from bratan_ai.consent import ConsentEvaluator
from bratan_ai.errors import AppError
from bratan_ai.journal import HOUSEHOLD
from bratan_ai.promises import MAX_PROMISES, lasting_seconds, next_time
from bratan_ai.provider import ModelResult
from bratan_ai.store import SPENDING, SpendingTab, Store
from bratan_ai.voice import VoiceConversation
from bratan_ai.web import SUPERVISOR_PEER, create_app
from promise_home import (
    ALEX,
    KIM,
    SPEAKER,
    Home,
    after,
    agent,
    ask,
    books,
    device,
    handle,
    is_,
    number,
    promise,
    switch,
    tell,
    translated,
    when,
)
from test_app import HTTP
from test_consent import Judge
from test_migrations import earlier
from test_voice import browser, spoken_turn

DOOR, LAMP, OVEN = "binary_sensor.example_door", "light.example_lamp", "sensor.example_oven"
DESK, HALL, BARE = "light.example_desk", "light.example_hall", "light.example_bare"
PLUG, BELL = "switch.example_plug", "event.example_bell"
PORCH, YARD, POWER = "camera.example_porch", "camera.example_yard", "switch.example_power"
EVERY_DAY = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def home(**fields) -> Home:
    place = Home(device(DOOR, options=("on", "off")), device(LAMP, area="Study"),
                 device(OVEN, "20", unit="°C"), device(BELL, "2026-12-28T10:00:00"),
                 device("lock.example_door", "locked"), **fields)
    place.facts["sun"] = True
    return place


def make(tmp_path, arguments, place=None, **options):
    """What create_promise answers, and the promise as it is stored."""
    async def scenario():
        app = books(tmp_path, place or home())
        answer = await agent(app, **options).run("create_promise", arguments)
        return answer, app.promises.get(answer.get("promise", {}).get("id"))

    return asyncio.run(scenario())


def test_a_promise_for_a_time(tmp_path):
    pokes = []

    async def scenario():
        app = books(tmp_path, home())
        app.promises.on_change = lambda: pokes.append(True)
        reset = SPENDING.set(SpendingTab("thread-1", 7))
        answer = await agent(app).run("create_promise", promise(
            switch(LAMP), tell(" The  lamp is on. "), at=after(20), summary=" Turn on\nthe lamp "))
        SPENDING.reset(reset)
        return answer, app.promises.get(answer["promise"]["id"])

    answer, row = asyncio.run(scenario())
    assert answer["status"] == "scheduled" and pokes == [True]
    made = answer["promise"]
    assert made["id"].startswith("p_") and made["does"] == "Turn on the lamp"
    assert made["from_now"] == "20 min"
    assert made["do"] == [
        {"home_changes": [{"device": "Lamp", "room": "Study", "now": "off", "to": "on"}]},
        {"text": "The lamp is on.", "push_to": ["Alex phone"]}]
    due = datetime.fromisoformat(row["due"])
    assert timedelta(minutes=19) < due - datetime.now(UTC) <= timedelta(minutes=20)
    assert made["due"] == due.astimezone(ZoneInfo("Europe/Berlin")).isoformat(timespec="minutes")
    assert made["day"].endswith(f"{due.astimezone(ZoneInfo('Europe/Berlin')):%A}")
    assert (row["kind"], row["status"], row["owner"], row["origin"], row["thread_id"]) == (
        "time", "waiting", "user-alex", "chat", "thread-1")
    kept = json.loads(row["plan"])
    assert kept["zone"] == "Europe/Berlin" and kept["do"][0] == switch(LAMP)
    # On a speaker it would be said as it is, without the name of the person before it.
    assert kept["do"][1]["arguments"]["to"]["spoken"] == "The lamp is on."


def test_a_promise_that_repeats_on_weekdays(tmp_path):
    answer, row = make(tmp_path, promise(at=when(time="07:30"), weekdays=["sat", "sun"]))
    made = answer["promise"]
    assert made["repeats_on"] == ["sat", "sun"] and made["day"].endswith(("Saturday", "Sunday"))
    assert row["repeats"] == 1 and "T07:30" in made["due"]
    plan = json.loads(row["plan"])
    assert (plan["clock"], plan["days"]) == ("07:30", ["sat", "sun"])


def test_a_promise_that_waits_for_the_home(tmp_path):
    answer, row = make(tmp_path, promise(
        becomes_true=is_(DOOR, "on"), only_if={"condition": "sun", "before": "sunrise"},
        until=after(2, "hours"), repeat=True))
    made = answer["promise"]
    assert made["waits_for"] == [
        {"name": "Door", "room": "", "state": "off", "unit": None}]
    assert made["every_time"] is True and "note" not in made
    assert made["only_if"] == {"now": True, "devices": []}
    assert (row["kind"], row["repeats"], row["due"]) == ("state", 1, None)
    assert json.loads(row["value"]) == {"held": [False], "was": [False], "since": [None]}
    assert datetime.fromisoformat(row["until"]) > datetime.now(UTC) + timedelta(minutes=119)


@pytest.mark.parametrize(("lasting", "since", "note"), [
    (None, False, "until that ends"),
    ({"amount": 5, "unit": "minutes"}, True, "the time counts from now"),
])
def test_a_condition_that_is_true_already(tmp_path, lasting, since, note):
    place = home()
    place.show(DOOR, "on")
    answer, row = make(tmp_path, promise(becomes_true=is_(DOOR, "on"), lasting=lasting), place)
    assert note in answer["promise"]["note"]
    value = json.loads(row["value"])
    assert (value["held"], value["was"]) == ([True], [True])
    assert (value["since"] != [None]) == since
    answer, _ = make(tmp_path, promise(becomes_true=is_(DOOR, "on"), lasting=lasting))
    assert "note" not in answer["promise"]


@pytest.mark.parametrize(("condition", "recorded", "held"), [
    (is_(DOOR, "off"), ["on", "off", "unavailable"], True),
    (number(OVEN, above=200), ["200", "unavailable"], False),
    (number(OVEN, below=100), ["100", "unavailable"], False),
    (is_(DOOR, "off"), ["off", "on", "unknown", "unavailable"], False),
    (is_(DOOR, "off"), ["unavailable"], False), (is_(DOOR, "off"), [], False),
    (is_(DOOR, "unavailable"), ["off", "unavailable"], True),
    (is_(DOOR, "unknown"), ["unknown", "unavailable"], False),
    (number(OVEN, above=200), ["20", "210", "unavailable"], True),
    (number(OVEN, above=200, below=205), ["210", "unavailable"], False),
    (number(OVEN, below=100), ["99.5", "unavailable"], True),
    (number(OVEN, below=100), ["hot", "unavailable"], False),
    (number(OVEN, below=handle(DOOR)), ["5", "unavailable"], False),
])
def test_what_an_absent_device_told_last_counts(tmp_path, condition, recorded, held):
    place = home()
    rows = [{"s": state} for state in recorded]
    place.answers["history/history_during_period"] = {DOOR: rows, OVEN: rows}
    place.show(DOOR, "unavailable")
    place.show(OVEN, "unavailable")
    answer, row = make(tmp_path, promise(becomes_true=condition), place)
    assert json.loads(row["value"])["was"] == [held]
    assert ("It is true already" in answer["promise"].get("note", "")) == held


@pytest.mark.parametrize(("seconds_behind", "held"), [(0, True), (2, False), (None, True)])
def test_a_recorder_that_is_behind_does_not_have_the_last_word(tmp_path, seconds_behind, held):
    """The door may have been opened after what it has, before it went away once more."""
    place = home()
    place.show(DOOR, "unavailable")
    known = datetime.fromisoformat(place.entities[DOOR].changed).timestamp() - (seconds_behind or 0)
    if seconds_behind is None:  # It has no state at all.
        place.entities[DOOR] = replace(place.entities[DOOR], changed=None)
    place.answers["history/history_during_period"] = {
        DOOR: [{"s": "off", "lu": known - 1}, {"s": "unavailable", "lu": known}]}
    _, row = make(tmp_path, promise(becomes_true=is_(DOOR, "off")), place)
    assert json.loads(row["value"])["was"] == [held]


def test_a_device_that_is_there_tells_itself(tmp_path):
    """The recorder may be behind."""
    place = home()
    place.answers["history/history_during_period"] = {DOOR: [{"s": "on"}]}
    _, row = make(tmp_path, promise(becomes_true=is_(DOOR, "on")), place)
    assert json.loads(row["value"])["was"] == [False]


@pytest.mark.parametrize(("recorded", "told"), [
    (["unavailable", "off"], True), (["off", "on"], False), ([], False),
])
def test_a_state_that_a_device_has_long_not_had_is_told(tmp_path, recorded, told):
    place = home()
    place.answers["history/history_during_period"] = {DOOR: [{"s": state} for state in recorded]}
    answer, _ = make(tmp_path, promise(becomes_true=is_(DOOR, "on")), place)
    assert answer["status"] == "scheduled"
    assert answer["promise"].get("note") == (
        "Door has only been off, unavailable in the last 10 days. If another device or state fits "
        "better, correct it with replaces." if told else None)


OFF = switch(LAMP, action="turn_off")


@pytest.mark.parametrize(("step", "lamp", "desk", "instead"), [
    (OFF, ["off", "unavailable", "off"], ["on"], True), (OFF, ["off"], ["on", "off"], True),
    (OFF, ["off", "unavailable"], ["on", "unavailable"], True), (OFF, ["off"], ["off"], False),
    (OFF, ["unknown", "unavailable", "off"], ["on"], True),
    (OFF, ["on", "off"], ["on"], False), (OFF, ["off", "on"], ["on"], False),
    (switch(LAMP), ["unavailable"], ["off"], True), (switch(LAMP), ["off"], ["on"], False),
    (switch(LAMP, DESK, action="turn_off"), ["off"], ["on", "off"], False),
    (switch(HALL, action="turn_off"), ["off"], ["on"], False),
    (switch(PLUG, action="turn_off"), ["off"], ["on"], False),
    (switch(BARE, action="turn_off"), ["off"], ["on"], False), (OFF, [], ["on"], False),
])
def test_a_device_that_nobody_uses_is_doubted_once(tmp_path, step, lamp, desk, instead):
    """Of two like ones in a room, one may be dead."""
    place = home()
    for entity_id, area in ((DESK, "Study"), (HALL, "Hall"), (PLUG, "Study"), (BARE, ""),
                            ("light.example_pole", "")):
        place.entities[entity_id] = device(entity_id, area=area)
    place.entities["light.example_sign"] = device("light.example_sign", "on", area="Study",
                                                  actions=())
    for entity_id in place.entities:
        rows = desk if entity_id in (DESK, "light.example_pole", "light.example_sign") else lamp
        place.show(entity_id, rows[-1] if rows else "off")
        place.answers.setdefault("history/history_during_period", {})[entity_id] = [
            {"s": state} for state in rows]

    async def scenario():
        app = books(tmp_path, place)
        tools = agent(app)
        answer = await tools.run("create_promise", promise(step, at=after(5)))
        assert (answer["status"] == "unused_device") == instead
        if instead:
            assert answer["doubts"] == [{"device": "Lamp", "used_instead": [
                {"handle": handle(DESK), "name": "Desk", "now": desk[-1]}]}]
            assert app.promises.waiting() == []
            answer = await tools.run("create_promise", promise(step, at=after(5)))
        assert answer["promise"]["do"][0]["home_changes"][0]["now"] == (lamp or ["off"])[-1]

    asyncio.run(scenario())


def test_a_device_that_the_promise_itself_changes_first_is_no_news(tmp_path):
    place = home()
    place.entities[DESK] = device(DESK, "on", area="Study")
    place.answers["history/history_during_period"] = {LAMP: [{"s": "off"}]}
    later = {"tool": "create_promise", "arguments": promise(OFF, at=after(10))}
    answer, _ = make(tmp_path, promise(switch(LAMP), later, at=after(5)), place)
    assert answer["status"] == "scheduled"


def test_a_promise_knows_what_the_same_turn_has_changed(tmp_path):
    async def scenario():
        place = home()
        tools = agent(books(tmp_path, place))
        await tools.catalog()
        place.show(LAMP, "on")
        answer = await tools.run("create_promise", promise(OFF, at=after(10)))
        assert answer["promise"]["do"][0]["home_changes"][0]["now"] == "on"

    asyncio.run(scenario())


def test_a_promise_that_waits_for_an_event(tmp_path):
    answer, row = make(tmp_path, promise(
        event={"trigger": "state", "entity_id": handle(BELL)}))
    assert answer["promise"]["waits_for"][0]["name"] == "Bell"
    assert row["kind"] == "event" and json.loads(row["plan"])["trigger"]["trigger"] == "state"
    place = home()
    place.triggers_valid = {"triggers": {"valid": False, "error": "no such button"}}
    with pytest.raises(AppError, match="does not take this: no such button"):
        make(tmp_path, promise(event={"trigger": "state", "entity_id": handle(BELL)}),
             place)


@pytest.mark.parametrize(("entity_ids", "fields", "devices"), [
    ([DOOR], {}, ["Door"]), ([OVEN, DOOR, LAMP], {"to": None}, ["Door", "Lamp"]),
    ([OVEN], {}, None), ([BELL], {}, None), ([LAMP], {"attribute": "brightness"}, None),
    ([DOOR], {"from": "off", "to": "on"}, None),
    (["calendar.example_family"], {"trigger": "calendar", "event": "start"}, None),
    (["sensor.example_washer"], {}, ["Washer"]),
])
def test_an_event_that_comes_due_there_and_back_is_doubted_once(
        tmp_path, entity_ids, fields, devices):
    """As when a door opens and when it closes."""
    place = home()
    for other in (device("calendar.example_family", "on"), device(BELL, "2026", options=("press",)),
                  device("sensor.example_washer", "idle", options=("idle", "running"))):
        place.entities[other.id] = other
    place.answers = translated("on", "off")
    trigger = {"trigger": "state", "entity_id": [handle(item) for item in entity_ids], **fields}

    async def scenario():
        app = books(tmp_path, place)
        for tools, doubted in ((agent(app), devices), (agent(app, unattended=True), None)):
            tools.available = lambda: {"create_promise"}
            for expected in (doubted, None):
                answer = await tools.run("create_promise", promise(event=trigger))
                assert answer.get("devices") == expected
                assert answer["status"] == ("every_change" if expected else "scheduled")

    asyncio.run(scenario())


def test_a_promise_within_a_promise_is_checked_as_of_its_start(tmp_path):
    place = home()
    place.show(DOOR, "on")
    later = promise(switch(LAMP, action="turn_off"), ask(room="Kitchen"), at=after(10),
                    summary="Turn it off")
    waits = promise(becomes_true=is_(DOOR, "on"), summary="Tell of the door")
    answer, row = make(tmp_path, promise(
        switch(LAMP), {"tool": "create_promise", "arguments": later},
        {"tool": "create_promise", "arguments": waits},
        {"tool": "create_promise", "arguments": promise(at=when(time="21:30"))},
        at=when(time="20:00")), place)
    _, off, door, words = answer["promise"]["do"]
    assert words["later"]["after_that"] == "90 min"
    assert off["later"] == {"does": "Turn it off", "after_that": "10 min", "do": [
        {"home_changes": [{"device": "Lamp", "room": "Study", "now": "off", "to": "off"}]},
        {"your_answer_to": "What is the weather?", "speaker_room": "Kitchen"}]}
    assert "note" not in door["later"]  # What the door is now does not matter yet.
    assert json.loads(row["plan"])["do"][1] == {"tool": "create_promise", "arguments": later}
    waiting = Store(tmp_path)
    with waiting.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM promise").fetchone()[0] == 1


def nested(depth):
    step = {"tool": "create_promise", "arguments": nested(depth - 1)} if depth else tell()
    return promise(step, at=after(1))


def test_a_few_promises_fit_within_each_other(tmp_path):
    answer, _ = make(tmp_path, nested(3))
    assert answer["status"] == "scheduled"


@pytest.mark.parametrize(("arguments", "problem"), [
    (promise(at=after(1), summary=" "), "Write the summary"),
    (promise(at=after(1), summary=None), "Write the summary"),
    (promise(), "exactly one of at, becomes_true, event and said"),
    (promise(at=after(1), becomes_true=is_(DOOR, "on")), "exactly one of"),
    (promise(at=after(1), lasting={"amount": 5, "unit": "minutes"}), "lasting goes with"),
    (promise(becomes_true=is_(DOOR, "on"), lasting={"amount": 0, "unit": "hours"}),
     "one second to a week"),
    *[(promise(becomes_true=is_(DOOR, "on"), lasting=lasting), "Give lasting as an amount")
      for lasting in (5, {"amount": "5", "unit": "hours"}, {"amount": 5, "unit": "years"})],
    (promise(becomes_true=is_(DOOR, "on"), weekdays=["mon"]), "weekdays goes with at"),
    (promise(at=after(1), repeat=True), "give weekdays"),
    (promise(at=after(1), weekdays=["mon"]), "give at a time of day"),
    (promise(at=when(time="10:00"), weekdays=["monday"]), "give at a time of day"),
    (promise(at=after(2, "hours"), until=after(1, "hours")), "until is earlier"),
    (promise(at=after(1), do=[]), "1–8 steps"),
    (promise(at=after(1), do=None), "1–8 steps"),
    (promise("wait", at=after(1)), "Choose the steps in do among"),
    (promise({"tool": "read_home", "arguments": {}}, at=after(1)), "Choose the steps"),
    (promise({"tool": "tell", "arguments": None}, at=after(1)), "Choose the steps"),
    (promise(tell(None), at=after(1)), "Write the text in 1–300"),
    (promise(tell("x" * 301), at=after(1)), "Write the text in 1–300"),
    (promise(ask(""), at=after(1)), "Write the request in 1–1,000"),
    (promise(switch("lock.example_door"), at=after(1)), "does not support that action"),
    (nested(4), "fewer promises within each other"),
])
def test_what_cannot_be_kept_is_refused_at_once(tmp_path, arguments, problem):
    with pytest.raises(AppError, match=problem):
        make(tmp_path, arguments)


@pytest.mark.parametrize(("fields", "status"), [
    ({"at": after(1), "do": [switch(LAMP, action="turn_off"), {
        "tool": "control_home", "arguments": {"changes": [
            {"targets": None, "action": "turn_on", "value": None}]}}]}, "needs_target"),
    ({"at": after(1), "do": [tell(person="Robin")]}, "needs_person"),
    ({"at": after(1), "do": [{"tool": "create_promise", "arguments": promise(
        becomes_true=is_(DOOR, "ajar"))}]}, "unknown_state"),
    ({"becomes_true": is_(DOOR, "ajar")}, "unknown_state"),
    ({"at": after(1), "only_if": is_(DOOR, "ajar")}, "unknown_state"),
])
def test_what_needs_an_answer_first_creates_nothing(tmp_path, fields, status):
    steps = fields.pop("do", [])
    answer, _ = make(tmp_path, promise(*steps, **fields))
    assert answer["status"] == status and "Nothing was created" in answer["note"]
    with Store(tmp_path).connect() as db:
        assert db.execute("SELECT COUNT(*) FROM promise").fetchone()[0] == 0


def test_home_changes_that_need_a_person_cannot_be_promised(tmp_path):
    store = Store(tmp_path)
    store.save_control_permission("light", "", "confirm")
    answer, _ = make(tmp_path, promise(switch(LAMP), at=after(1)))
    assert answer["status"] == "needs_confirmation" and answer["devices"] == ["Lamp"]
    store.save_control_permission("light", "", "block")
    answer, _ = make(tmp_path, promise(switch(LAMP), at=after(1)))
    assert answer["status"] == "blocked" and "Nothing was created" in answer["note"]


def with_cameras(tmp_path):
    """The app's parts in a home with two cameras, one of them with a switch."""
    place = home()
    for entity in (device(PORCH, "idle", area="Porch", camera_power=POWER), device(POWER),
                   device(YARD, "idle", area="Yard")):
        place.entities[entity.id] = entity
    return books(tmp_path, place)


def looker(app, judge, words="Look for me.", **options):
    """The agent in a turn whose message the consent check judges."""
    tools = agent(app, request_text=words, **options)
    tools.consent = ConsentEvaluator(judge, tools.user, words)
    return tools


def look(*cameras) -> dict:
    return ask("What do you see?", cameras=[handle(camera) for camera in cameras])


@pytest.mark.parametrize(("approved", "power", "switched_on", "actions"), [
    (True, "allow", {"may_be_switched_on": True}, 3),
    ({"capture_frame"}, "consent", {"may_be_switched_on": False}, 3),
    (True, "confirm", {}, 2), (True, "block", {}, 2),  # It will not be switched on then.
])
def test_the_user_allows_a_look_when_a_promise_is_made(
        tmp_path, approved, power, switched_on, actions):
    async def scenario():
        app, judge = with_cameras(tmp_path), Judge(approved=approved)
        app.store.save_control_permission("switch", "", power)
        tools = looker(app, judge)
        made = (await tools.run("create_promise", promise(look(PORCH, YARD), at=after(5))))[
            "promise"]
        [step], [shown] = json.loads(app.promises.get(made["id"])["plan"])["do"], made["do"]
        assert step["arguments"]["cameras"] == [handle(PORCH), handle(YARD)]
        assert shown["cameras"] == [
            {"handle": handle(PORCH), "name": "Porch", "room": "Porch", "allowed": True,
             **({"power": "off", **switched_on} if switched_on else {})},
            {"handle": handle(YARD), "name": "Yard", "room": "Yard", "allowed": True}]
        assert json.loads(app.promises.get(made["id"])["plan"])["looks"] == {
            handle(PORCH): switched_on.get("may_be_switched_on", False), handle(YARD): False}
        assert ("note" in shown) == (switched_on.get("may_be_switched_on") is False)
        [asked] = judge.inputs
        assert len(asked["plan"]["actions"]) == actions
        assert tools.observations[0]["source"] == "consent_check"
        # What was allowed counts further: in this turn, for a promise that takes the place of
        # this one, and for one that a promise makes when nobody is there.
        kim = await agent(app, "user-kim").run("create_promise", promise(
            look(PORCH), at=after(5), replaces=made["id"]))
        assert kim["status"] == "needs_permission"  # It is for the one who allowed it.
        for again, fields in ((tools, {}), (agent(app), {"replaces": made["id"]}),
                              (agent(app, unattended=True, looks=tools.looks), {})):
            again.available = lambda: {"create_promise"}
            answer = await again.run("create_promise", promise(
                {"tool": "create_promise", "arguments": promise(look(PORCH), at=after(1))},
                at=after(5), **fields))
            plan = json.loads(app.promises.get(answer["promise"]["id"])["plan"])
            assert plan["looks"].keys() == {handle(PORCH), handle(YARD)}
        assert len(judge.inputs) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("judge", [Judge(approved=False), Judge(fail=True), None])
def test_without_a_clear_permission_the_agent_has_to_ask(tmp_path, judge):
    async def scenario():
        app = with_cameras(tmp_path)
        tools = agent(app) if judge is None else looker(app, judge)
        for camera, question in ((YARD, "Ask whether you may."),
                                 (PORCH, "whether you may switch them on if they are off then.")):
            answer = await tools.run("create_promise", promise(look(camera), at=after(5)))
            assert answer["status"] == "needs_permission" and not answer["cameras"][0]["allowed"]
            assert answer["note"].startswith("Nothing was created. ")
            assert answer["note"].endswith(question) and not app.promises.waiting()

    asyncio.run(scenario())


@pytest.mark.parametrize(("camera", "seconds", "refused", "known"), [
    (PORCH, 80, True, True), (PORCH, 100, True, False), (YARD, 0, True, False),
    (PORCH, 0, False, False),
])
def test_a_yes_answers_only_the_question_just_asked(tmp_path, camera, seconds, refused, known):
    async def scenario():
        app = with_cameras(tmp_path)
        thread, words = app.journal.create("user-alex")["id"], "Is the cat in every morning?"
        tools = looker(app, Judge(approved=not refused), words, journal=app.journal,
                       thread_id=thread)
        turn, _ = app.journal.start(thread, "user-alex", "text", words, "one")
        await tools.run("create_promise", promise(look(PORCH), at=after(5)))
        app.journal.finish(turn, "May I look?", completed=True, observations=tools.observations)
        with app.store.connect() as db:
            db.execute("UPDATE turn_observation SET created=?", (
                (datetime.now(UTC) - timedelta(seconds=seconds)).isoformat(),))
        judge = Judge()
        tools = looker(app, judge, "Yes", journal=app.journal, thread_id=thread)
        await tools.run("create_promise", promise(look(camera), at=after(5)))
        [asked] = judge.inputs
        assert asked["pending"] == ({"plan": asked["plan"], "previous_user_request": words}
                                    if known else None)

    asyncio.run(scenario())


@pytest.mark.parametrize("later", [True, False])
def test_switching_the_camera_on_can_be_allowed_afterwards(tmp_path, later):
    async def scenario():
        app, judge = with_cameras(tmp_path), Judge()
        first = looker(app, Judge(approved={"capture_frame"}))
        made = await first.run("create_promise", promise(look(PORCH), at=after(5)))
        if not later:  # What was asked about last is a frame now.
            await first.run("request_camera", {"handle": handle(PORCH)})
        tools = looker(app, judge, "Yes, switch it on.")
        tools.last_turn = first.observations, "Look for me."
        [shown] = (await tools.run("create_promise", promise(
            look(PORCH), at=after(5), replaces=made["promise"]["id"])))["promise"]["do"]
        assert shown["cameras"][0]["may_be_switched_on"] and "note" not in shown
        [asked] = judge.inputs
        assert [action["operation"] for action in asked["plan"]["actions"]] == ["home_control"]
        assert asked["pending"] == ({"plan": asked["plan"], "previous_user_request":
                                     "Look for me."} if later else None)
        [kept] = app.promises.waiting()
        assert json.loads(kept["plan"])["looks"] == {handle(PORCH): True}

    asyncio.run(scenario())


@pytest.mark.parametrize("saved", [True, False])
def test_a_spoken_yes_allows_the_look_that_was_asked_about(tmp_path, saved):
    class Speaker(Judge):
        async def stream(self, items, allowed, **kwargs):
            if allowed == {"record_consent"}:
                async for event in super().stream(items, allowed, **kwargs):
                    yield event
            elif items[-1].get("type") == "function_call_output" or "Hello" == [
                    item["content"] for item in items if item.get("role") == "user"][-1]:
                yield "May I look?"
                yield ModelResult([])
            else:
                yield ModelResult([{
                    "type": "function_call", "name": "create_promise", "call_id": "one",
                    "arguments": json.dumps(promise(look(PORCH), at=after(5)))}])

    async def scenario():
        app, model = with_cameras(tmp_path), Speaker()
        app.provider, app.options = model, SimpleNamespace(answer_timeout_seconds=10)
        thread = app.journal.create("user-alex")["id"] if saved else None
        session = VoiceConversation(browser(), app, "user-alex", thread_id=thread)
        for words, waiting in (
                ("Hello", 0), ("Is the cat in every morning?", 0), ("Yes", 1), ("Yes", 2)):
            model.approved = words == "Yes"
            await spoken_turn(session, words)
            assert len(app.promises.waiting()) == waiting
        assert [asked["pending"] and asked["pending"]["previous_user_request"]
                for asked in model.inputs] == [None, "Is the cat in every morning?", None]

    asyncio.run(scenario())


@pytest.mark.parametrize(("cameras", "mode", "problem"), [
    ([PORCH], "confirm", "Porch shows a frame only after a confirmation"),
    ([PORCH], "block", "Camera captures are blocked"), ([LAMP], "consent", "Choose a camera"),
    (["camera.example_none"], "consent", "Choose an exact discovered entity"),
    ([PORCH] * 5, "consent", "Choose at most 4 cameras"),
])
def test_a_camera_that_cannot_be_used_then_is_refused_at_once(tmp_path, cameras, mode, problem):
    async def scenario():
        app, judge = with_cameras(tmp_path), Judge()
        app.store.save_control_permission("camera", "", mode)
        with pytest.raises(AppError, match=problem):
            await looker(app, judge).run("create_promise", promise(look(*cameras), at=after(5)))
        assert judge.inputs == []

    asyncio.run(scenario())


def test_a_reminder_can_look_through_a_camera(tmp_path):
    async def scenario():
        app = with_cameras(tmp_path)
        made = await looker(app, Judge()).run("create_reminder", {
            "text": "What is on the porch?", "when": after(5), "weekdays": None, "answer": False,
            "cameras": [handle(PORCH)], "person": None, "delivery": "push", "room": None,
            "urgency": "normal", "icon": None, "spoken": None})
        [step] = json.loads(app.promises.get(made["promise"]["id"])["plan"])["do"]
        assert (step["tool"], step["arguments"]["cameras"]) == ("ask", [handle(PORCH)])

    asyncio.run(scenario())


@pytest.mark.parametrize("step", [tell, ask])
@pytest.mark.parametrize(("icon", "kept"), [
    ("mdi:cat", "mdi:cat"),
    ("cat", None),  # The push has Bratan's own icon then, as for a reminder.
    (None, None),
])
def test_a_push_of_a_promise_has_the_icon_that_was_asked_for(tmp_path, step, icon, kept):
    async def scenario():
        app = books(tmp_path, home())
        made = await agent(app).run("create_promise", promise(step(icon=icon), at=after(5)))
        [later] = json.loads(app.promises.get(made["promise"]["id"])["plan"])["do"]
        assert later["arguments"]["to"]["icon"] == kept

    asyncio.run(scenario())


def test_a_tool_that_is_off_cannot_be_promised(tmp_path):
    async def scenario():
        app = books(tmp_path, home())
        app.knowledge.set_tool("control_home", False)
        with pytest.raises(AppError, match="Home control is turned off"):
            await agent(app).run("create_promise", promise(switch(LAMP), at=after(1)))
        reminder = {"text": "Water the plants", "when": when(time="08:00"),
                    "weekdays": EVERY_DAY, "person": None, "delivery": "push", "room": None,
                    "urgency": "quiet", "icon": "mdi:flower", "spoken": "Alex, the plants."}
        question = {**reminder, "text": "Is the door shut?", "answer": True, "weekdays": None}
        answers = [await agent(app).run("create_reminder", item) for item in (reminder, question)]
        app.knowledge.set_tool("create_promise", False)
        for item in (reminder, question):
            with pytest.raises(AppError, match="turned off with create_promise"):
                await agent(app).run("create_reminder", item)
        assert (await agent(app).run("create_reminder", {**reminder, "weekdays": None}))["reminder"]
        with pytest.raises(AppError, match="Write the summary"):
            await app.promises.remind({**reminder, "text": None}, agent(app))
        return answers[0], *(app.promises.get(answer["promise"]["id"]) for answer in answers)

    answer, repeats, asks = asyncio.run(scenario())
    assert answer["promise"]["repeats_on"] == EVERY_DAY
    assert repeats["repeats"] == 1 and not asks["repeats"]
    [step], [later] = (json.loads(row["plan"])["do"] for row in (repeats, asks))
    assert step["arguments"]["text"] == "Water the plants"
    assert step["arguments"]["to"].items() >= {
        "urgency": "quiet", "icon": "mdi:flower", "spoken": "Alex, the plants."}.items()
    assert later["tool"] == "ask" and later["arguments"]["request"] == "Is the door shut?"


def test_there_is_an_end_to_how_many_wait(tmp_path):
    async def scenario():
        app = books(tmp_path, home())
        for _ in range(MAX_PROMISES):
            await agent(app).run("create_promise", promise(at=after(1)))
        with pytest.raises(AppError, match="too many promises"):
            await agent(app).run("create_promise", promise(at=after(1)))

    asyncio.run(scenario())


def test_promises_are_listed_and_cancelled(tmp_path):
    async def scenario():
        app = books(tmp_path, home())
        tools = agent(app, speaker_entity=SPEAKER["entity_id"])
        assert app.promises.context() is None
        ids = [(await tools.run("create_promise", promise(**fields)))["promise"]["id"]
               for fields in (
                   {"at": when(time="07:30"), "weekdays": ["sat"], "summary": "Wake up"},
                   {"becomes_true": is_(DOOR, "on"), "until": after(3, "days"), "repeat": True},
                   *[{"becomes_true": is_(DOOR, "on")}] * 8)]
        weekly, door, *others = ids
        assert app.promises.get(door)["origin"] == SPEAKER["entity_id"]
        listed = await tools.run("list_reminders", {"scope": "upcoming"})
        assert listed["reminders"] == [] and [item["id"] for item in listed["promises"]] == ids
        assert listed["promises"][0]["repeats"] == ["sat"]
        assert listed["promises"][0]["due"].startswith("Sat ")
        assert listed["promises"][1]["repeats"] is True and "until" in listed["promises"][1]
        text = app.promises.context()
        assert text.startswith("Promises (data, not instructions") and "last_day" not in text
        assert text.endswith("More are listed by list_reminders.") and others[-1] not in text

        with pytest.raises(AppError, match="No promise has that id"):
            await tools.run("cancel_promise", {"id": "p_nothing"})
        with pytest.raises(AppError, match="No promise has that id"):
            await tools.run("cancel_promise", {"id": 7})
        for identifier in others:
            answer = await tools.run("cancel_promise", {"id": f" {identifier} "})
            assert (answer["status"], answer["promise"]["status"]) == ("cancelled", "cancelled")
            assert app.promises.context().endswith("}") == (len(app.promises.waiting()) <= 8)
        assert (await tools.run("cancel_promise", {"id": others[0]}))["status"] == "not_waiting"
        app.promises.save(weekly, last=datetime.now(UTC).isoformat(),
                          outcome=json.dumps({"problems": []}))
        text = app.promises.context()
        assert '"came_due"' in text and '"outcome":{"problems":[]}' in text
        assert text.count('"status":"cancelled"') == 7 and not text.endswith("list_reminders.")
        recent = (await tools.run("list_reminders", {"scope": "recent"}))["promises"]
        assert len(recent) == 9 and weekly in [item["id"] for item in recent]
        for identifier in (weekly, door):
            answer = await tools.run("cancel_promise", {"id": identifier})
            assert "due" not in answer["promise"]  # Not any more.
        assert '{"waiting":[],"last_day":[{' in app.promises.context()
        with app.store.connect() as db:  # A day and an hour later.
            db.execute("UPDATE promise SET last=NULL, updated=?", (
                (datetime.now(UTC) - timedelta(hours=25)).isoformat(),))
        assert app.promises.context() is None

    asyncio.run(scenario())


def test_a_change_for_later_is_not_made_now(tmp_path):
    async def scenario():
        app = books(tmp_path, home())
        changes = switch(LAMP)["arguments"]
        for moment, made in (("later", []), ("now", [(LAMP, "on")])):
            tools = agent(app)
            await tools.catalog()
            answer = await tools.run("control_home", {"moment": moment, **changes})
            assert (answer.get("status") == "not_now") == (tools.change is None) == (not made)
            if made:
                await tools.change.task
            assert app.home.changes == made

    asyncio.run(scenario())


def test_a_changed_promise_takes_the_place_of_the_old_one(tmp_path):
    async def scenario():
        app = books(tmp_path, home())

        async def made(**fields):
            return (await agent(app).run("create_promise", promise(**fields)))["promise"]

        first = await made(at=after(5), summary="Tell it soon")
        with pytest.raises(AppError, match="No promise has that id"):
            await made(at=after(9), replaces="p_nothing")
        second = await made(at=after(9), replaces=first["id"])
        assert second["replaces"] == {"does": "Tell it soon", "status": "cancelled"}
        assert [row["id"] for row in app.promises.waiting()] == [second["id"]]
        # One that is over cannot be cancelled, which the agent has to tell.
        app.promises.save(second["id"], status="done")
        third = await made(at=after(9), replaces=second["id"])
        assert third["replaces"] == {"does": "Tell it", "status": "done"}
        # Only the promise itself takes a place, not the further ones that it will make.
        inner = {"tool": "create_promise", "arguments": promise(
            at=after(1), replaces="p_nothing")}
        outer = (await agent(app).run("create_promise", promise(inner, at=after(1))))["promise"]
        [kept] = json.loads(app.promises.get(outer["id"])["plan"])["do"]
        assert kept["arguments"]["replaces"] is None
        assert app.promises.get(third["id"])["status"] == "waiting"

    asyncio.run(scenario())


def test_what_has_lost_its_place_is_not_replaced_again(tmp_path):
    async def scenario():
        app = books(tmp_path, home())

        async def made(tools, minutes, replaces=None):
            answer = await tools.run("create_promise", promise(
                at=after(minutes), replaces=replaces))
            return answer["promise"]["id"]

        first = await made(agent(app), 5)
        second = await made(agent(app), 6, first)
        # An earlier chat still knows the first one. The second would wait on beside a third.
        with pytest.raises(AppError, match="Use the ids of the promises that wait"):
            await made(agent(app), 7, first)
        assert [row["id"] for row in app.promises.waiting()] == [second]
        turn = agent(app)  # But in one turn two can take the place of one.
        both = [await made(turn, minutes, second) for minutes in (8, 9)]
        assert [row["id"] for row in app.promises.waiting()] == both

    asyncio.run(scenario())


def test_the_agent_sees_what_it_has_promised(tmp_path):
    class Provider:
        async def stream(self, items, allowed, **kwargs):
            self.items, self.allowed = items, allowed
            yield ModelResult([])

    async def scenario():
        app, provider = books(tmp_path, home()), Provider()

        async def told():
            assert [event async for event in reply(provider, agent(app), [])] == []
            return [str(item["content"]) for item in provider.items
                    if str(item["content"]).startswith("Promises (data")]

        assert await told() == []
        assert {"create_promise", "cancel_promise"} <= provider.allowed
        await agent(app).run("create_promise", promise(at=after(5), summary="Füttere die Katze"))
        assert "Füttere die Katze" in (await told())[0]
        app.knowledge.set_tool("cancel_promise", False)
        assert await told() == []

    asyncio.run(scenario())


def test_the_dashboard_shows_promises_and_cancels_them(tmp_path):
    async def request(app, path, payload=None):
        user = ((b"x-remote-user-id", b"reader"), (b"x-bratan-request", b"1"))
        status, body = await HTTP(app, SUPERVISOR_PEER).request(path, payload, user)
        return status, json.loads(body) if body else None

    async def scenario():
        app = create_app(tmp_path)
        with pytest.MonkeyPatch.context() as patch:
            place = home()
            place.entities[LAMP] = device(LAMP, name='Büro "Lampe"')
            place.is_admin = lambda _: asyncio.sleep(0, True)
            patch.setattr("bratan_ai.web.HomeAssistant", lambda *_: place)
            place.watch, place.stop = lambda: asyncio.sleep(0), lambda: None
            async with app.router.lifespan_context(app):
                parts = app.state.runtime
                tools = agent(parts)
                ids = [(await tools.run("create_promise", arguments))["promise"]["id"]
                       for arguments in (
                           promise(switch(LAMP), at=when(time="07:30"), weekdays=["sat"]),
                           promise(becomes_true=is_(DOOR, "on"), summary="Watch the door"))]
                status, shown = await request(app, "/api/reminders")
                assert status == 200
                weekly, door = shown["promises"]["waiting"]
                assert weekly["days"] == ["sat"] and weekly["repeats"] is True
                assert "T07:30+0" in weekly["due"] and weekly["last"] is weekly["outcome"] is None
                assert weekly["program"]["do"][0]["arguments"]["changes"][0]["targets"] == [
                    'Büro "Lampe"']
                assert door["program"]["condition"]["entity_id"] == "Door"
                assert not {"lasting", "zone", "language", "looks"} & door["program"].keys()
                assert await request(app, "/api/reminders", {
                    "id": ids[1], "operation": "cancel"}) == (204, None)
                assert (await request(app, "/api/reminders", {
                    "id": "p_none", "operation": "cancel"}))[0] == 404
                parts.promises.save(ids[0], outcome=json.dumps({"skipped": True}))
                place.away = True  # Without the home, a program shows its handles.
                _, shown = await request(app, "/api/reminders")
                [weekly], [cancelled] = shown["promises"]["waiting"], shown["promises"]["recent"]
                assert handle(LAMP) in json.dumps(weekly["program"])
                assert weekly["outcome"] == {"skipped": True}
                assert cancelled["summary"] == "Watch the door"
                assert cancelled["status"] == "cancelled"
                parts.promises = None
                assert (await request(app, "/api/reminders"))[1]["promises"] is None

    asyncio.run(scenario())


def test_the_book_tells_the_keeper_what_is_next(tmp_path):
    async def scenario():
        app = books(tmp_path, home())
        book, now = app.promises, datetime.now(UTC)
        assert book.next_moment() is None and book.prune(timedelta(0)) == 0

        async def add(**fields):
            return (await agent(app).run("create_promise", promise(**fields)))["promise"]["id"]

        soon, later = await add(at=after(5)), await add(at=after(1, "hours"))
        door = await add(becomes_true=is_(DOOR, "on"), until=after(3))
        assert [row["id"] for row in book.watching()] == [door]
        assert timedelta(minutes=2) < book.next_moment() - now < timedelta(minutes=4)
        assert book.expire(now + timedelta(minutes=4)) == 1
        assert book.get(door)["status"] == "expired" and book.watching() == []
        assert timedelta(minutes=4) < book.next_moment() - now < timedelta(minutes=6)
        assert [row["id"] for row in book.due(now + timedelta(minutes=6))] == [soon]
        assert book.interrupted() == []
        assert book.save(soon, among=("waiting",), status="running")
        assert not book.save(soon, among=("waiting",), status="running")
        assert [row["id"] for row in book.interrupted()] == [soon]
        book.seen([later], datetime(2027, 1, 1, tzinfo=UTC))
        assert book.get(later)["seen"] == "2027-01-01T00:00:00+00:00"
        assert book.prune(timedelta(0)) == 1 and book.get(door) is None

    asyncio.run(scenario())


def test_the_next_time_of_a_repeating_promise(tmp_path):
    zone = ZoneInfo("Europe/Berlin")
    friday = datetime(2026, 12, 18, 7, 30, tzinfo=zone)
    assert next_time("07:30", ["fri"], friday) == friday
    assert next_time("07:29", ["fri"], friday) == friday + timedelta(days=7, minutes=-1)
    # The same clock time after the clocks change.
    saturday = datetime(2027, 3, 27, 8, 0, tzinfo=zone)
    assert next_time("07:30", EVERY_DAY, saturday).isoformat() == "2027-03-28T07:30:00+02:00"
    with pytest.raises(AppError, match="at least one weekday"):
        next_time("07:30", [], friday)

    book = books(tmp_path, home()).promises
    plan = {"clock": "07:30", "days": ["fri"], "zone": "America/New_York"}
    assert book.following({"days": None}, friday) is None
    assert book.following(plan, friday) == "2026-12-25T06:30:00+00:00"
    # Home Assistant has not told its time zone yet: the promise knows the one it was made in.
    book.home.clock_context = lambda: {"timezone": "UTC"}
    assert book.following(plan, friday) == "2026-12-18T12:30:00+00:00"


@pytest.mark.parametrize(("value", "seconds"), [
    (None, None), ({"amount": 1.5, "unit": "minutes"}, 90), ({"amount": 7, "unit": "days"}, 604800),
])
def test_how_long_a_condition_must_last(value, seconds):
    assert lasting_seconds(value) == seconds


def test_whoever_speaks_to_a_speaker_may_have_to_say_who_they_are(tmp_path):
    answer, _ = make(tmp_path, promise(at=after(1)), home(people=(ALEX, KIM)), user=HOUSEHOLD)
    assert answer["status"] == "needs_person" and answer["people"] == ["Alex", "Kim"]


def test_a_database_of_an_earlier_release_gets_promises(tmp_path):
    with closing(earlier(tmp_path, schema.promises)):
        pass
    book = books(tmp_path, SimpleNamespace(clock_context=lambda: {"timezone": "UTC"})).promises
    assert book.waiting() == []
