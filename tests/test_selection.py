"""What a request gets of the agent's prompt: the questions about it and what the answers mean."""

import json
from itertools import count

import pytest
from bratan_ai import prompts, selection
from bratan_ai.context import entity_handle, left_out
from bratan_ai.entities import Entity
from bratan_ai.selection import NONE, Questions, Request, read_request
from bratan_ai.toolkit import LOOKUP
from bratan_ai.tools import REGISTRY

ON = (("on", "turn_on"), ("off", "turn_off"))
numbers = count()


def entity(name, domain="light", room="Study", **fields):
    number = next(numbers)
    return Entity(f"{domain}.example_{number}", f"example-{number}", name, "on", area=room,
                  **{"actions": ON if domain == "light" else (), **fields})


LAMP, SPOT = entity("Desk lamp"), entity("Spot", room="Hall")
WARMTH = entity("Climate Temperature", "sensor", device="Climate", device_class="temperature")
DAMP = entity("Climate Humidity", "sensor", device="Climate", device_class="humidity")
CELL = entity("Climate Battery", "sensor", device="Climate", device_class="battery",
              category="diagnostic")
RESET = entity("Climate Identify", "button", device="Climate", category="config")
OWNER, HOST = entity("Alex", "person", ""), entity("Sam", "person", "")
HOME = [LAMP, SPOT, WARMTH, DAMP, CELL, RESET, OWNER]
TOOLS = [tool for tool in REGISTRY.values() if tool.name != "more_tools"]
SAYS = ('["good night"]',)
CONTROL, STATES = "controlling devices now", "show at this moment"
NOW = {CONTROL: .95, "kind": {"light": .9}, "name": {"Desk lamp": .9}}
SHOWS = {STATES: .95, "kind": {"temperature": .9}, "name": {"Climate": .9}}
PUBLIC = {"public": .9, "lookup": .9, LOOKUP: .9}


def ask(entities=HOME, tools=TOOLS, **options):
    return Questions(tools, entities, **{"words": SAYS, "search": True, **options})


def answer(questions, likely):
    """How likely each yes is: what `likely` says of the first thing that the question is about, or
    next to nothing. For a choice, of its options, and the rest is for none of them."""
    said = {}
    for name, question in questions.asked.items():
        if question["type"] == "choice":
            shares = likely.get(name.rstrip("0123456789"), {})
            said[name] = {option: shares.get(option, 0) for option in question["criteria"]}
            said[name][NONE] = max(0, 1 - sum(said[name].values()))
        else:
            said[name] = next((how for part, how in likely.items() if isinstance(how, float)
                               and part in questions.about[name]), .01)
    return said


def select(likely, request=None, *, options=None, **waiting):
    questions = ask(**(options or {}))
    return questions.select(answer(questions, likely), request or Request("request"), **waiting)


def names(entities):
    """Without the people, who always come along with the tools for the home."""
    return {item.name for item in entities if item.domain != "person"}


# What is asked.

def test_every_tool_says_what_a_request_needs_it_for():
    assert {name for name, tool in REGISTRY.items() if not tool.purpose} == {
        "find_entities", "more_tools"}
    assert all(set(tool.brings) <= set(REGISTRY) for tool in REGISTRY.values())
    for purpose in {tool.purpose for tool in TOOLS}:  # They come together, so they need the same.
        assert len({tool.home for tool in TOOLS if tool.purpose == purpose}) == 1


def test_a_short_prompt_has_the_rules_of_its_tools():
    assert prompts.rules_for(set(REGISTRY)) == prompts.AGENT_RULES
    named = set().union(*(about for _, about in prompts.RULES))
    assert named <= set(REGISTRY) - {"more_tools"}
    assert prompts.AT_HOME == {name for name, tool in REGISTRY.items() if tool.home}
    chat, control = prompts.rules_for(set()), prompts.rules_for({"control_home"})
    assert "call control_home" not in chat and "call control_home" in control
    assert "analyze_history" not in control
    assert set(chat.split("\n")) < set(control.split("\n")) < set(prompts.AGENT_RULES.split("\n"))


def criteria(entities, name="name"):
    """The options of a choice about these entities, without the last one."""
    options = ask(entities).asked[f"{name}0"]["criteria"]
    assert [*options][-1] == NONE and options[NONE] is None
    return {option: about for option, about in options.items() if option != NONE}


def test_the_questions_about_devices_are_a_few_choices():
    questions = ask()
    assert criteria(HOME) == {"Desk lamp": None, "Spot": None, "Climate": None, "Alex": None}
    assert [*criteria(HOME, "kind")] == [
        "light", "temperature", "humidity", "battery", "button", "person"]
    assert criteria(HOME, "room") == {"Study": None, "Hall": None}
    asked = [question["instructions"] for question in questions.asked.values()]
    assert any("Is this necessary" in text and "reminders and timers" in text for text in asked)
    assert any('["good night"]' in text for text in asked)
    assert max(map(len, asked)) < 400
    more = [entity(f"Lamp {number}", room=f"Room {number}") for number in range(200)]
    assert len(ask([*HOME, *more]).asked) == len(questions.asked)


@pytest.mark.parametrize(("fields", "option", "about"), [
    ({"name": "Study Ceiling"}, "Ceiling", None),  # The room is another choice.
    ({"name": "Study"}, "Study", None), ({"name": "A - study"}, "A - study", None),
    ({"name": "Studying light"}, "Studying light", None),
    ({"name": "Relay 7 Power", "device": "Relay 7"}, "Relay 7", None),
    ({"name": "Coffee", "device": "Relay 7", "aliases": ("Brew",), "note": "x" * 300},
     "Relay 7", ("Coffee, Brew, " + "x" * 300)[:200]),
    ({"name": "Signal", "device": "Relay 7", "category": "diagnostic"}, "Relay 7", None)])
def test_a_device_goes_by_its_name_and_what_else_it_is_called(fields, option, about):
    assert criteria([entity(domain="switch", **fields)]) == {option: about}


def test_what_has_one_name_is_one_option():
    home = [entity("Ceiling", room=room) for room in ("Hall", "Attic")] + [
        entity("ceiling", note="Bright")]
    assert criteria(home) == {"Ceiling": "Bright"}
    warm = [entity(f"Sensor {unit}", "sensor", device_class="temperature", unit=unit)
            for unit in ("°C", "°F", "°C")]
    assert criteria(warm, "kind") == {"temperature": "°C, °F"}


def test_very_many_names_are_several_choices(monkeypatch):
    monkeypatch.setattr(selection, "MOST_OPTIONS", 3)
    monkeypatch.setattr(selection, "MOST_NAMES", 7)
    home = [entity("Rest", category="diagnostic", actions=())] + [
        entity(f"Lamp {number}") for number in range(8)]
    questions = ask(home)
    found = [[*question["criteria"]] for name, question in questions.asked.items()
             if name.startswith("name")]
    assert found == [["Lamp 0", "Lamp 1", "Lamp 2", NONE], ["Lamp 3", "Lamp 4", "Lamp 5", NONE],
                     ["Lamp 6", NONE]]  # First what does more than report on a device.
    said = questions.shares({**answer(questions, {}), "name1": {"Lamp 4": .7, NONE: .3}}, "name")
    assert said["lamp 4"] == .7 and said[NONE] == .3  # The one that knows it best.


@pytest.mark.parametrize(("options", "asked"), [
    ({}, {"elsewhere", "everything", "public", "lookup", "nearby"}),
    ({"search": False}, {"elsewhere", "everything"}),
    ({"follow_up": True, "search": False, "entities": []}, {"clear"})])
def test_only_what_can_matter_is_asked(options, asked):
    questions = ask(**options)
    alone = {name.rstrip("0") for name, about in questions.about.items()
             if name in questions.asked and name.rstrip("0") == about}
    assert alone == asked
    assert ("kind0" in questions.asked) is ("everything" in asked)


def test_only_the_users_own_words_go_out():
    messages = [
        {"role": "user", "content": "Is it warm?"}, {"role": "assistant", "content": "Very."},
        {"role": "user", "content": [{"type": "input_text", "text": json.dumps(
            {"source": "read_home", "data": entity_handle(WARMTH)})}]},
        {"role": "user", "content": "x" * 5000}, {"role": "assistant", "content": "Oh."},
        {"role": "user", "content": "Who won?"},
        {"role": "developer", "content": "Withheld.", "google": {"question": "Who?"}},
        {"role": "user", "content": "And before?"}, {"role": "assistant", "content": "They."},
        {"role": "user", "content": "And now?"}]
    request = read_request("And now?", messages, [
        {"source": "control_home", "data": entity_handle(LAMP)}])
    assert request.before == ("x" * 300, "Who won?", "And before?")
    assert request.tools == {"control_home"} and request.handles == (entity_handle(LAMP),)
    assert request.state() == {"message": "And now?", "before": list(request.before)}
    assert Request("y" * 9000).state() == {"message": "y" * 4000}
    earlier = read_request("Who was that?", [*messages[:7], messages[-1]])
    assert earlier.tools == {"google_answer"}
    assert read_request("Warmer?", [*messages[:3], messages[-1]]).handles == (
        entity_handle(WARMTH),)


# Devices.

def rows(likely, entities=HOME):
    """The names of what comes along, in order, if the request asks what something shows."""
    found = select({STATES: .9, **likely}, options={"entities": entities}).entities
    return [item.name for item in found if item.domain != "person"]


@pytest.mark.parametrize(("likely", "found"), [
    ({"kind": {"light": .9}}, ["Desk lamp", "Spot"]),  # All of a kind.
    ({"name": {"Desk lamp": .02}}, ["Desk lamp"]),  # What is named, whatever it is,
    ({"name": {"Desk lamp": .01}}, []),  # unless that is next to impossible.
    ({"kind": {"light": .5}, "name": {"Spot": .9}}, ["Spot", "Desk lamp"]),
    ({"kind": {"light": .9}, "name": {"Spot": .3}}, ["Spot", "Desk lamp"]),  # It fits both best.
    ({"name": {"Climate": .9}}, [
        "Climate Temperature", "Climate Humidity", "Climate Battery", "Climate Identify"]),
    ({"name": {"Climate": .09}}, ["Climate Temperature", "Climate Humidity"]),
    ({"name": {"Climate": .9}, STATES: .1}, ["Climate Temperature", "Climate Humidity"]),
    ({"kind": {"battery": .9}, STATES: .1}, ["Climate Battery"])])  # There is nothing else.
def test_what_the_request_may_mean_comes_along(likely, found):
    assert rows({CONTROL: .9, **likely}) == found


@pytest.mark.parametrize(("likely", "found"), [
    ({"room": {"Hall": 1}}, ["Hall lamp"]),
    ({"room": {"Hall": .6, "Attic": .4}}, ["Hall lamp", "Attic lamp"]),
    ({"room": {"Hall": .3}}, ["Hall lamp", "Attic lamp", "Lamp"]),  # Any may be meant.
    ({"room": {"Cellar": 1}}, ["Hall lamp", "Attic lamp", "Lamp"]),  # It has no lamp.
    ({"room": {"Hall": 1}, "elsewhere": .9}, ["Hall lamp", "Attic lamp", "Lamp"]),  # All but it.
    ({"room": {"Hall": 1}, "name": {"Freezer": .5}}, ["Hall lamp", "Freezer"]),  # Only one is.
    ({"room": {"Hall": 1}, "name": {"Freezer": .2}}, ["Hall lamp"])])  # Hardly meant, nor there.
def test_a_room_tells_which_ones_are_meant(likely, found):
    home = [entity("Hall lamp", room="Hall"), entity("Attic lamp", room="Attic"),
            entity("Lamp", room=""), entity("Freezer", "switch", "Cellar")]
    assert rows({"kind": {"light": .5}, **likely}, home) == found


@pytest.mark.parametrize(("likely", "found"), [
    ({}, ["", "Attic", "Hall", "Cellar"]), ({"room": {"Hall": 1}}, ["Hall"])])
def test_a_default_target_and_what_is_where_the_user_speaks_come_first(likely, found):
    home = [entity("Lamp", room=room) for room in ("Hall", "Attic", "Cellar", "")]
    listed = select({**NOW, **likely}, options={"entities": home}, room="Attic",
                    defaults=[home[-1].identity]).entities
    assert [item.area for item in listed] == found  # A room that they name has no default.


@pytest.mark.parametrize(("likely", "found"), [
    ({}, {"Lamp", "Fan", "Heater"}), ({"room": {"Hall": 1}}, {"Lamp", "Fan"}),
    ({"everything": .6}, set())])
def test_everything_is_what_can_be_changed(likely, found):
    home = [entity("Lamp", room="Hall"), entity("Fan", "fan", "Hall", actions=ON),
            entity("Heater", "climate", "Attic", actions=ON), entity("Warmth", "sensor", "Hall"),
            entity("Siren", "switch", "Hall", actions=ON, category="config", members=("x",))]
    said = {CONTROL: .9, "everything": .9, **likely}
    assert names(select(said, options={"entities": home}).entities) - {"Siren"} == found


@pytest.mark.parametrize(("change", "found"), [
    (.5, ["Read", "Mood", "Lamp", "Rest", "Socket"]), (.4, ["Read", "Rest", "Socket"])])
def test_what_cannot_be_changed_brings_what_can_on_its_device(change, found):
    home = [entity("Read", "scene", device_id="room"), entity("Mood", "select", actions=ON,
                                                              device_id="room"),
            entity("Lamp", device_id="room"), entity("Socket", "switch", actions=ON),
            entity("Rest", "scene")]
    chosen = select({CONTROL: change, STATES: .9, "kind": {"scene": .8, "switch": .1}},
                    options={"entities": home}).entities
    assert [item.name for item in chosen] == found
    unclear = select({"kind": {"scene": .8}}, options={"entities": home})
    assert [item.name for item in unclear.entities] == ["Read", "Mood", "Lamp", "Rest"]
    assert unclear.tools == {"read_home", "control_home", "find_entities"}


def test_so_many_come_along(monkeypatch):
    monkeypatch.setattr(selection, "MOST_ROWS", 3)
    home = [entity(f"Lamp {number}") for number in range(5)]
    chosen = select({**NOW, "name": {"Lamp 4": .95}}, options={"entities": home})
    assert [item.name for item in chosen.entities] == ["Lamp 4", "Lamp 0", "Lamp 1"]


@pytest.mark.parametrize(("listed", "here"), [
    ([LAMP], ["light in Study"]), ([LAMP, SPOT], ["light"]), ([OWNER, SPOT], ["light in Hall"]),
    ([WARMTH, OWNER, HOST], ["person", "temperature"])])
def test_the_agent_knows_which_kinds_it_sees_all_of(listed, here):
    told = left_out(listed, [*HOME, HOST])
    assert told["all_here"] == here and "all_here" in told["note"]
    assert sum(told["left_out"].values()) == len(HOME) + 1 - len(listed)


def test_people_come_along_with_the_tools_for_the_home():
    assert OWNER in select(NOW).entities  # "If I am not at home", which names nobody.


# Tools.

@pytest.mark.parametrize(("likely", "tools"), [
    ({}, set()), (NOW, {"control_home", "find_entities"}),  # The catalog may lack what it means.
    ({"reminders and timers": .3}, {"create_reminder", "update_reminder", "list_reminders"}),
    ({"showed earlier": .8},  # Its rules send the agent to read_home.
     {"analyze_history", "read_history_result", "read_home", "find_entities"}),
    ({"shall happen by itself": .8},  # They tell when a reminder is meant instead.
     {"create_promise", "run_promise", "cancel_promise", "create_reminder", "find_entities"}),
    ({"good night": .9}, {"run_promise"}),
    ({LOOKUP: .9}, {"web_search", "google_answer"})])
def test_a_request_gets_the_tools_that_it_likely_needs(likely, tools):
    chosen = select(likely)
    assert chosen.tools == tools and chosen.rounds is bool(tools)


@pytest.mark.parametrize(("likely", "others"), [
    ({}, set()), ({**NOW, "camera": .04}, set()), ({**NOW, "camera": .05}, {"request_camera"}),
    ({"showed earlier": .1},  # With what its rules need.
     {"analyze_history", "read_history_result", "read_home", "find_entities"}),
    ({"good night": .9},
     {"create_promise", "cancel_promise", "create_reminder", "find_entities"})])
def test_the_agent_can_ask_only_for_what_is_possible(likely, others):
    assert select(likely).others == others


@pytest.mark.parametrize(("likely", "tools"), [
    ({"name": {"Desk lamp": .9}}, {"read_home", "control_home"}),
    ({"name": {"Climate": .9}}, {"read_home"}),  # Nothing of it can be changed.
    ({"name": {"Desk lamp": .9}, "camera": .4}, {"read_home", "control_home", "request_camera"}),
    ({"name": {"Desk lamp": .9}, "camera": .5}, {"request_camera"}),
    ({"name": {"Desk lamp": .6}}, set())])
def test_a_device_without_a_wish_can_be_read_and_changed(likely, tools):
    assert select(likely).tools - {"find_entities"} == tools


def test_a_turn_without_tools_needs_nothing():
    chosen = select({"name": {"Desk lamp": .9}}, options={"tools": []})
    assert chosen.tools == chosen.others == set() and not chosen.rounds


def test_a_turn_without_a_tool_does_not_get_it_from_another():
    left = [tool for tool in TOOLS if tool.name != "read_home"]
    assert "read_home" not in select({"showed earlier": .8}, options={"tools": left}).tools


@pytest.mark.parametrize(("clear", "kept"), [(.9, False), (.5, True)])
def test_a_follow_up_keeps_what_the_last_answer_was_about(clear, kept):
    request = Request("And the other one?", ("Is it warm?",), frozenset({"read_home"}),
                      (entity_handle(SPOT), "entity_" + "0" * 20))
    chosen = select({"clear": clear}, request, options={"follow_up": True})
    assert ("read_home" in chosen.tools) is kept
    assert names(chosen.entities) == ({"Spot"} if kept else set())
    assert not chosen.ahead  # The request itself has to ask for a reading.


@pytest.mark.parametrize(("tool", "tools", "found"), [
    ("control_home", {"control_home", "find_entities"}, {"Desk lamp"}),
    ("web_search", {"web_search", "google_answer"}, {"Desk lamp"})])  # They are for the same.
def test_what_waits_for_the_users_word_comes_along(tool, tools, found):
    chosen = select({}, wanted=frozenset({tool}), handles=(entity_handle(LAMP),))
    assert chosen.tools == tools and names(chosen.entities) == found


def test_tools_come_with_those_that_they_need():
    def found(*named, tools=TOOLS):
        return selection.related(tools, set(named))

    assert found("web_search") == {"web_search", "google_answer"}
    assert found("analyze_history") == {
        "analyze_history", "read_history_result", "read_home", "find_entities"}
    assert found("find_entities") == {"find_entities"} and found() == set()
    assert found("read_home", tools=TOOLS[:1]) == set()


def test_more_tools_can_be_added():
    chosen = select({LOOKUP: .9, CONTROL: .1}).with_tools(["control_home"])
    assert chosen.tools == {"web_search", "google_answer", "control_home"}
    assert not chosen.tools & chosen.others and chosen.rounds


# What is done before the agent reads anything.

@pytest.mark.parametrize(("likely", "ahead"), [
    (SHOWS, {"Climate Temperature"}),
    ({**SHOWS, "kind": {"temperature": .5, "humidity": .4}},
     {"Climate Temperature", "Climate Humidity"}),
    ({**SHOWS, "kind": {"temperature": .5}},  # What it names, as the kinds are not clear.
     {"Climate Temperature", "Climate Humidity", "Climate Battery", "Climate Identify"}),
    ({**SHOWS, "kind": {"temperature": .5}, "name": {"Climate": .5}}, set()),
    ({**SHOWS, CONTROL: .97}, set()),  # Something else matters more.
    ({**SHOWS, STATES: .4}, set())])
def test_a_reading_that_is_surely_asked_for_is_taken_ahead(likely, ahead):
    chosen = select(likely)
    assert set(chosen.ahead) == {entity_handle(item) for item in HOME if item.name in ahead}
    assert chosen.rounds is not bool(ahead)


def test_a_reading_ahead_leaves_a_round_for_what_else_is_asked():
    chosen = select({**SHOWS, "showed earlier": .8})
    assert chosen.ahead and chosen.rounds


@pytest.mark.parametrize(("many", "likely", "ahead"), [
    (6, {}, 6), (7, {}, 0),  # So many readings are for the agent to choose from.
    (7, {"room": {"Hall": .9}}, 1), (7, {"room": {"Hall": .3}}, 0),
    (7, {"name": {"Warmth 1": .9}}, 1), (7, {"name": {"Warmth 1": .5}}, 0)])
def test_only_a_few_readings_are_taken_ahead(many, likely, ahead):
    home = [entity(f"Warmth {number}", "sensor", "Attic" if number else "Hall",
                   device_class="temperature") for number in range(many)]
    chosen = select({**SHOWS, "name": {}, **likely}, options={"entities": home})
    assert len(chosen.ahead) == ahead


def test_of_all_that_a_device_shows_only_the_kind_that_is_meant_is_taken():
    home = [entity(f"{device} {kind}", "sensor", device=device, device_class=kind)
            for device in ("Climate", "Printer") for kind in map(str, range(7))]
    home += [entity(f"Warmth {number}", "sensor", device_class="0") for number in range(7)]
    chosen = select({STATES: .9, "kind": {"0": .9}, "name": {"Printer": .9}},
                    options={"entities": home})
    assert chosen.ahead == (entity_handle(next(
        item for item in home if item.name == "Printer 0")),)


@pytest.mark.parametrize(("likely", "question"), [
    (PUBLIC, True), ({**PUBLIC, "nearby": .9}, True), ({**PUBLIC, "public": .6}, False),
    ({**PUBLIC, "lookup": .6}, False),  # Everyone knows that.
    ({**PUBLIC, "weather": .5}, False),  # Another tool may answer it.
    ({**PUBLIC, "name": {"Desk lamp": .8}}, False),  # It may be about that one.
    ({**PUBLIC, "clear": .5}, False)])
def test_a_public_question_goes_out_as_it_is(likely, question):
    chosen = select(likely, options={"follow_up": True}, request=None) if "clear" in likely else (
        select(likely))
    assert chosen.question is question
    assert chosen.nearby is (likely.get("nearby") == .9)
    assert not question or {"web_search", "google_answer"} <= chosen.tools


def test_google_gets_a_question_that_goes_on_from_its_own_answer():
    options, likely = {"follow_up": True}, {**PUBLIC, "clear": .3}
    request = Request("And who lost?", ("Who won?",), frozenset({"google_answer"}))
    assert select(likely, request, options=options).question
    assert not select(likely, request, options=options, wanted=frozenset({"control_home"})).question


def test_the_trace_tells_what_was_likely():
    chosen = select({CONTROL: .95, "camera": .05, "kind": {"light": .9},
                     "name": {"Desk lamp": .4, "Spot": .01}, "room": {"Study": .8}})
    assert [*chosen.likely.items()][:5] == [
        ("control_home", .95), ("kind: light", .9), ("room: Study", .8), ("name: Desk lamp", .4),
        ("request_camera", .05)]
    assert chosen.likely["web_search, google_answer"] == .01  # They are asked about as one.
    assert "name: Spot" not in chosen.likely
