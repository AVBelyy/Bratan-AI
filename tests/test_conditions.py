"""Conditions and triggers in Home Assistant's language: as the agent writes them, what it is told
to correct, and what Bratan puts together itself."""

import asyncio
import json
from datetime import UTC, datetime, timedelta

import pytest
from bratan_ai.conditions import Conditions, alternatives, limits, parse, split, truth
from bratan_ai.errors import AppError
from bratan_ai.home import HomeAssistant
from bratan_ai.units import Units
from promise_home import Home, Problem, device, handle, is_, number, translated

DOOR, WINDOW = "binary_sensor.example_door", "binary_sensor.example_window"
LAMP, TV, BELL, GATE = ("light.example_lamp", "media_player.example_tv", "event.example_bell",
                        "event.example_gate")
OVEN, CELLAR, POWER = "sensor.example_oven", "sensor.example_cellar", "sensor.example_power"
WASHER, HEATER, ALEX = "sensor.example_washer", "climate.example_heater", "person.alex"


def home(**units):
    built = Home(
        device(DOOR), device(WINDOW), device(LAMP), device(ALEX, "home"),
        device("zone.home", "1", name="Home"), device("zone.work", "0", name="Work"),
        device(WASHER, "idle", options=("idle", "running", "finished")),
        device(OVEN, "20", unit="°C", device_class="temperature"),
        device(CELLAR, "54", unit="°F", shown_unit="°C", device_class="temperature"),
        device(POWER, "5", unit="W"), device(HEATER, "heat"),
        device(BELL, "2026-12-28T10:00:00", options=("press", "double_press")),
        device(GATE, "2026-12-28T10:00:00"), device(TV),
    )
    built.units = Units(**units)
    built.answers = translated("on", "off", "not_home")
    return built


def written(program, what="becomes_true", at_home=None):
    async def scenario():
        place = at_home or home()
        conditions = Conditions(place, await place.catalog())
        return await conditions.written(
            program if isinstance(program, str) else json.dumps(program), what)

    return asyncio.run(scenario())


def trigger(entity_id, **fields):
    return {"trigger": "state", "entity_id": handle(entity_id), **fields}


def received(entity_id, *kinds):
    return {"trigger": "event.received", "target": {"entity_id": handle(entity_id)},
            "options": {"event_type": list(kinds)}}


def test_what_is_kept_can_be_written_again():
    """As the agent knows it: with its units, and also when a device of it is gone."""
    program = {"condition": "and", "conditions": [
        number(CELLAR, above=50, below=68), number(OVEN, above=30), is_(DOOR, "on")]}
    kept, _ = written(program, "only_if")
    assert kept["conditions"][0] == number(CELLAR, above=10, below=20)
    place = home()
    for gone, above in ("", 50), (CELLAR, 10):
        place.entities.pop(gone, None)
        told = Conditions(place, place.entities.values()).as_written(kept)
        assert json.loads(told)["conditions"][0]["above"] == above
        assert json.loads(told)["conditions"][1:] == program["conditions"][1:]
    assert kept["conditions"][0]["above"] == 10
    # Nor does a template stop it that was written while the units were others.
    program = {"condition": "template", "value_template":
               f"{{{{ states('{handle(CELLAR)}') | float > 60 }}}}"}
    place = home()
    assert json.loads(Conditions(place, place.entities.values()).as_written(program)) == program


@pytest.mark.parametrize(("text", "what", "program"), [
    (is_(DOOR, "on"), "becomes_true", is_(DOOR, "on")),
    # A list with one condition, an entity ID in place of the handle, and a bare template.
    ([is_(DOOR, "on")], "becomes_true", is_(DOOR, "on")),
    ({"condition": "state", "entity_id": DOOR, "state": "on"}, "only_if", is_(DOOR, "on")),
    ("{{ is_state('binary_sensor.example_door', 'on') }}", "becomes_true",
     {"condition": "template", "value_template": f"{{{{ is_state('{handle(DOOR)}', 'on') }}}}"}),
    ("{{ states.light.example_lamp.state }}", "only_if",
     {"condition": "template", "value_template": f"{{{{ states.{handle(LAMP)}.state }}}}"}),
    # Home Assistant's after ends at midnight: only a condition of its own may leave that open.
    ({"condition": "sun", "after": "sunset"}, "becomes_true",
     {"condition": "sun", "after": "sunset"}),
    ({"condition": "time", "after": "22:00", "before": "06:00"}, "only_if",
     {"condition": "time", "after": "22:00", "before": "06:00"}),
    ({"condition": "time", "weekday": ["sat", "sun"]}, "only_if",
     {"condition": "time", "weekday": ["sat", "sun"]}),
    (is_(DOOR, "on", **{"for": "00:05:00"}), "only_if", is_(DOOR, "on", **{"for": "00:05:00"})),
    # Any change of the state, but none of an attribute alone.
    (trigger(BELL), "event", trigger(BELL, to=None)),
    (trigger(LAMP), "event", trigger(LAMP, to=None)),
    ({"trigger": "state", "entity_id": [CELLAR, POWER]}, "event",
     {"trigger": "state", "entity_id": [handle(CELLAR), handle(POWER)],
      "to": None}),
    (received(BELL, "double_press"), "event", received(BELL, "double_press")),
    (received(GATE, "whatever"), "event", received(GATE, "whatever")),
    (trigger(LAMP, attribute="brightness", to=20), "event",
     trigger(LAMP, attribute="brightness", to=20)),
    # States from the options, of a zone, of another number, and in a template.
    (is_(WASHER, ["finished", "unavailable"]), "becomes_true",
     is_(WASHER, ["finished", "unavailable"])),
    (is_(ALEX, "Work"), "becomes_true", is_(ALEX, "Work")),
    (is_(POWER, "7"), "becomes_true", is_(POWER, "7")),
    (is_(LAMP, "{{ 1 }}"), "becomes_true", is_(LAMP, "{{ 1 }}")),
    (is_(LAMP, "20", attribute="brightness"), "becomes_true",
     is_(LAMP, "20", attribute="brightness")),
    # Who is at work is not at home, and a television that is playing is on.
    (is_(ALEX, "not_home"), "becomes_true", is_(ALEX, ["not_home", "Work"])),
    ({"not": [is_(ALEX, "not_home")]}, "only_if", {"not": [is_(ALEX, ["not_home", "Work"])]}),
    (is_(ALEX, "home"), "becomes_true", is_(ALEX, "home")),
    (is_(TV, "on"), "becomes_true", is_(TV, ["on", "playing", "paused", "idle", "buffering"])),
    (is_(TV, "off"), "becomes_true", is_(TV, "off")),
    (is_([TV, LAMP], "on"), "only_if", is_([TV, LAMP], "on")),
    (is_(TV, "on", attribute="group"), "only_if", is_(TV, "on", attribute="group")),
])
def test_a_program_is_kept_with_handles(text, what, program):
    assert written(text, what) == (program, None)


@pytest.mark.parametrize(("text", "what", "problem"), [
    ("the door opens", "becomes_true", r'such as \{"condition": "state"'),
    ("[1, 2]", "becomes_true", "each part with its type"),
    ({"entity_id": handle(DOOR), "state": "on"}, "becomes_true", "each part with its type"),
    ({"condition": "or", "conditions": [{"state": "on"}]}, "only_if", "each part with its type"),
    (is_(DOOR, {"is": "on"}), "only_if", "each part with its type"),
    (is_(DOOR, "on") | {"entity_id": {"id": DOOR}}, "becomes_true", "each part with its type"),
    ("the button", "event", r'such as \{"trigger": "state"'),
    ({"event": "press"}, "event", r'such as \{"trigger": "state"'),
    ({"condition": "or", "conditions": []}, "becomes_true", "Give or its conditions"),
    (is_(DOOR, "on", **{"for": "00:05:00"}), "becomes_true", "Give lasting, not for"),
    # What a condition says too: only that works after a restart.
    (trigger(DOOR, to="on"), "event", "Use becomes_true"),
    ({"trigger": "sun", "event": "sunset"}, "event", "Use becomes_true"),
    ({"platform": "time", "at": "07:00"}, "event", "Use becomes_true"),
    ({"condition": "sun", "after": "sunset"}, "only_if", "after alone ends at midnight"),
    ({"and": [is_(DOOR, "on"), {"condition": "time", "after": "22:00"}]}, "becomes_true",
     "after alone ends at midnight"),
    (is_("light.example_other", "on"), "becomes_true", "not in the catalog"),
    ({"condition": "state", "entity_id": "light.example_other", "state": "on"}, "only_if",
     "light.example_other is not in the catalog"),
    ("{{ is_state('entity_00000000000000000000', 'on') }}", "only_if",
     "a handle is not in the catalog"),
    ({"trigger": "state", "target": {"area_id": "kitchen"}}, "event", "by entity_id"),
    # An event entity shows only when its last event was.
    (is_(BELL, "press"), "becomes_true", "event.received"),
    (trigger(BELL, attribute="event_type", to="press"), "event", "event.received"),
    (trigger(BELL, attribute="event_type"), "event", "event.received"),
    (trigger(BELL, **{"from": "unknown", "to": "press"}), "event", "event.received"),
])
def test_what_would_never_work_is_refused_with_the_right_form(text, what, problem):
    with pytest.raises(AppError, match=problem):
        written(text, what)


@pytest.mark.parametrize("text", [None, is_(DOOR, "on"), "", "x" * 4001])
def test_a_program_is_a_text_of_some_length(text):
    with pytest.raises(AppError, match="as JSON text of at most 4,000 characters"):
        parse(text, "only_if")


@pytest.mark.parametrize(("program", "what", "states"), [
    (is_(WASHER, "done"), "becomes_true",
     ["finished", "idle", "not_home", "off", "on", "running"]),
    (is_(ALEX, "away"), "only_if", ["Home", "Work", "home", "not_home", "off", "on"]),
    (trigger(LAMP, **{"from": "dim", "to": "on"}), "event",
     ["None", "not_home", "off", "on", "standby"]),
    (received(BELL, "press", "long_press"), "event", ["double_press", "press"]),
    (is_(DOOR, "5"), "only_if", ["not_home", "off", "on"]),
    (is_(OVEN, "hot"), "only_if", ["20", "not_home", "off", "on"]),
])
def test_a_state_that_a_device_never_has_is_told_with_those_it_has(program, what, states):
    place = home()
    place.answers["history/history_during_period"] = {
        LAMP: [{"s": "standby"}, {"s": "on"}, {"a": {}}]}
    _, answer = written(program, what, place)
    assert answer["status"] == "unknown_state" and answer["states"] == states
    assert answer["note"].startswith("Nothing was created")


def test_a_state_from_the_translations_or_the_recorder_is_known():
    place = home()
    place.answers["history/history_during_period"] = {LAMP: [{"s": "dim"}]}
    assert written(is_(LAMP, "dim"), at_home=place)[1] is None
    asked = dict(place.asked[-1])
    ago = datetime.now(UTC) - datetime.fromisoformat(asked.pop("start_time"))
    assert timedelta(days=9.9) < ago < timedelta(days=10.1)
    assert asked == {  # Every change, and as little as possible of each.
        "type": "history/history_during_period", "entity_ids": [LAMP], "minimal_response": True,
        "no_attributes": True, "significant_changes_only": False}
    place.answers |= translated("dim")
    assert written(is_(LAMP, "dim"), at_home=place)[1] is None
    assert [command["type"] for command in place.asked].count(
        "history/history_during_period") == 1
    place.asked.clear()
    assert written(is_(WASHER, "finished"), at_home=place)[1] is None
    assert place.asked == []  # Its options have it.


@pytest.mark.parametrize("condition", [
    is_(DOOR, "off"), is_([DOOR, LAMP], "on"), is_(LAMP, "20", attribute="brightness"),
    number(OVEN, above=100), {"or": [is_(DOOR, "on")]}, {"condition": "sun", "after": "sunset"},
    is_(ALEX, "not_home"),
])
def test_only_one_device_and_its_state_are_looked_up(condition):
    async def scenario():
        place = home()
        place.answers["history/history_during_period"] = {DOOR: [{"s": "ajar"}]}
        conditions = Conditions(place, await place.catalog())
        assert await conditions.unseen(condition) is None and place.asked == []
        assert await conditions.as_told([condition, "{{ x }}"], [None, True]) == [None, True]
        assert "has only been ajar in" in await conditions.unseen(is_(DOOR, "on"))

    asyncio.run(scenario())


def test_thresholds_are_kept_in_home_assistants_units():
    place = home(temperature="°F", home_temperature="°C")
    program, _ = written({"or": [
        number(CELLAR, above=50, below=OVEN), number(OVEN, above=30),
        number(HEATER, attribute="current_temperature", below=68),
        number(POWER, above=5), number(LAMP, attribute="temperature", above=5),
        number(HEATER, attribute="humidity", above=50)]},
        at_home=place)
    cellar, oven, heater, power, *others = program["or"]
    assert cellar["above"] == pytest.approx(10) and cellar["below"] == handle(OVEN)
    assert oven["above"] == 30  # It is told as it is.
    assert heater["below"] == pytest.approx(20)
    assert [power["above"], *(other["above"] for other in others)] == [5, 5, 50]
    same = home(temperature="°C", home_temperature="°C")
    program, _ = written(number(HEATER, attribute="temperature", above=20), at_home=same)
    assert program["above"] == 20


@pytest.mark.parametrize("program", [
    # Since when it is so, with what another device is, and by the names a template can give it.
    "{{ now() - states['sensor.example_cellar'].last_changed > timedelta(hours=12) "
    "and is_state('person.alex', 'home') }}",
    "{{ (now() - states.sensor.example_cellar.last_updated).total_seconds() > 86400 "
    "and states.sensor.example_power.state | float < 5 }}",
    "{% set cellar = states['sensor.example_cellar'] %}{{ cellar is not none "
    "and now() - cellar.last_changed > timedelta(days=1) and is_state('person.alex', 'home') }}",
    {"condition": "numeric_state", "entity_id": handle(CELLAR), "above": 86400,
     "value_template": "{{ (now() - state.last_changed).total_seconds() }}"},
    "{{ has_value('sensor.example_cellar') and states['sensor.example_power'].state != '5' }}",
])
def test_a_template_that_reads_no_value_needs_no_unit(program):
    kept, answer = written(program, at_home=home(temperature="°F", home_temperature="°C"))
    assert answer is None and handle(CELLAR) in json.dumps(kept)
    assert kept.get("above", 86400) == 86400


@pytest.mark.parametrize(("program", "problem"), [
    ("{{ states('sensor.example_cellar') | float > 50 }}", "Use numeric_state"),
    ("{{ now() - states['sensor.example_cellar'].last_changed > timedelta(hours=1) "
     "and states['sensor.example_cellar'].state | float > 50 }}", "Use numeric_state"),
    ("{% set cellar = states['sensor.example_cellar'] %}{{ cellar.state | float > 50 }}",
     "Use numeric_state"),
    ("{{ ['sensor.example_power', 'sensor.example_cellar'] | map('states') | map('float') | max "
     "> 50 }}", "Use numeric_state"),
    ("{{ states.sensor.example_cellar.attributes.lowest > 50 }}", "Use numeric_state"),
    ({"condition": "numeric_state", "entity_id": handle(CELLAR), "above": 50,
      "value_template": "{{ state.state }}"}, "Use numeric_state"),
    ({"condition": "numeric_state", "entity_id": [handle(CELLAR), handle(POWER)],
      "above": 50}, "different units in separate conditions"),
])
def test_units_that_would_be_mixed_up_are_refused(program, problem):
    with pytest.raises(AppError, match=problem):
        written(program, at_home=home(temperature="°F", home_temperature="°C"))


A, B, C = is_(DOOR, "on"), is_(WINDOW, "on"), number(OVEN, above=100)


@pytest.mark.parametrize(("condition", "tree", "leaves"), [
    (A, 0, [A]),
    ({"condition": "or", "conditions": [A, {"condition": "not", "conditions": [B]}]},
     ("or", [0, ("not", [1])]), [A, B]),
    ({"or": [A, B]}, ("or", [0, 1]), [A, B]),
    ({"condition": [A, C]}, ("and", [0, 1]), [A, C]),
    ({"not": [A, B]}, ("not", [0, 1]), [A, B]),
    (is_([DOOR, WINDOW], "on"), ("and", [0, 1]), [A, B]),
    (is_([DOOR, WINDOW], "on", match="any"), ("or", [0, 1]),
     [{**A, "match": "any"}, {**B, "match": "any"}]),
    ({"and": [A, "{{ x }}", [B, C]]}, ("and", [0, 1, ("and", [2, 3])]), [A, "{{ x }}", B, C]),
    ({"condition": "or", "conditions": [A, B], "enabled": False}, 0,
     [{"condition": "or", "conditions": [A, B], "enabled": False}]),
])
def test_what_is_put_together_is_taken_apart(condition, tree, leaves):
    assert split(condition) == (tree, leaves)
    assert parse(json.dumps(condition), "only_if") == condition


@pytest.mark.parametrize(("tree", "values", "result"), [
    (0, [None], None),
    (("and", [0, 1]), [True, True], True),
    (("and", [0, 1]), [None, False], False),
    (("and", [0, 1]), [None, True], None),
    (("or", [0, 1]), [None, True], True),
    (("or", [0, 1]), [None, False], None),
    (("or", [0, 1]), [False, False], False),
    (("not", [0, 1]), [False, False], True),
    (("not", [0, 1]), [False, True], False),
    (("not", [0, 1]), [False, None], None),
])
def test_an_unclear_part_matters_only_if_the_others_do_not_decide(tree, values, result):
    assert truth(tree, values) is result


@pytest.mark.parametrize(("condition", "between"), [
    (number(OVEN, above=1, below="2.5"), (1, 2.5)), (number(OVEN, above=1), None),
    (number(OVEN, above=1, below=handle(LAMP)), None), ("{{ x }}", None),
    (number(OVEN, above=1, below=2, value_template="{{ 5 }}"), None),
])
def test_the_limits_of_a_number(condition, between):
    assert limits(condition) == between


COLD = number(OVEN, below=10)


@pytest.mark.parametrize(("condition", "each"), [
    (A, False), ({"and": [A, B]}, False), ({"not": [{"or": [A, B]}]}, False),
    ({"or": [A, B]}, True), (is_([DOOR, WINDOW], "on", match="any"), True),
    ({"or": [{"and": [A, C]}, {"and": [B, C]}]}, True),
    ({"or": [A, is_("cover.example_gate", "open")]}, True),
    ({"or": [A, C]}, False),  # A door or a temperature: two signs of one thing.
    ({"or": [C, COLD]}, False),  # Both of one device.
    ({"or": [A, {"and": [B, C]}]}, False), ({"or": [A, "{{ x }}"]}, False),
])
def test_like_conditions_on_several_devices_count_by_themselves(condition, each):
    tree, programs = split(condition)
    assert alternatives(tree, programs) == (tree[1] if each else [tree])


def test_the_present_value_of_conditions_and_of_absent_devices():
    async def scenario():
        place = home()
        conditions = Conditions(place, await place.catalog())
        assert await conditions.values([A, number(OVEN, above=10), number(OVEN, above=100)]) == [
            False, True, False]
        assert await conditions.holds({"or": [A, number(OVEN, above=10)]})
        place.show(OVEN, "unavailable")
        conditions = Conditions(place, await place.catalog())
        assert await conditions.values([number(OVEN, above=10)]) == [False]
        assert not await conditions.holds(number(OVEN, above=10))
        place.facts["template"] = Problem("home_assistant_error", "float got invalid input")
        hot = {"condition": "template",
               "value_template": f"{{{{ states('{handle(OVEN)}') | float > 10 }}}}"}
        assert await conditions.values([hot]) == [None]
        assert not await conditions.holds(hot)
        # A device that is not in the home any more, and a program that is wrong in any case.
        gone = is_("light.example_gone", "on")
        assert conditions.native(gone)["entity_id"] == handle("light.example_gone")
        with pytest.raises(AppError, match="unknown entity"):
            await conditions.values([gone])
        place.facts["sun"] = Problem("invalid_format", "expected sunset")
        with pytest.raises(AppError, match="Home Assistant does not take this: expected sunset"):
            await conditions.values([{"condition": "sun", "after": handle(OVEN)}])

    asyncio.run(scenario())


def test_a_templates_own_error_is_told():
    class Templates(Home):
        def answer(self, command):
            return {"success": True, "result": {"result": None, "template_errors": ["no filter"]}}

    async def scenario():
        place = Templates()
        with pytest.raises(AppError, match="no filter"):
            await Conditions(place, []).values([{"condition": "template", "value_template": "{{"}])

    asyncio.run(scenario())


def test_home_assistant_checks_a_trigger():
    async def scenario():
        place = home()
        conditions = Conditions(place, await place.catalog())
        await conditions.check_trigger(trigger(BELL))
        assert place.asked[-1] == {"type": "validate_config", "triggers": [
            {"trigger": "state", "entity_id": BELL}]}
        for verdict, problem in ((
                {"triggers": {"valid": False, "error": "bad"}}, "does not take this: bad"),
                ({}, "It is not a trigger")):
            place.triggers_valid = verdict
            with pytest.raises(AppError, match=problem):
                await conditions.check_trigger(trigger(BELL))

    asyncio.run(scenario())


def test_questions_share_a_connection_and_keep_home_assistants_words():
    class Answers:
        def __init__(self):
            self.sent = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def send(self, text):
            self.sent.append(json.loads(text))

        async def recv(self):  # The last question is answered first.
            command = self.sent.pop()
            return json.dumps({"id": command["id"], "success": False,
                               "error": {"message": "about " + command["type"]}})

    async def scenario():
        place = HomeAssistant("fixture")
        place.socket = Answers
        answers = await place.questions([{"type": "one"}, {"type": "two"}])
        assert [answer["error"]["message"] for answer in answers] == ["about one", "about two"]

    asyncio.run(scenario())
