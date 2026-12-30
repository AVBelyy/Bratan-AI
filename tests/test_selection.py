"""What a request gets of the agent's prompt: the questions about it and what the answers mean."""

import json
from itertools import count

import pytest
from bratan_ai import prompts, selection
from bratan_ai.context import entity_handle
from bratan_ai.entities import Entity
from bratan_ai.selection import Questions, Request, read_request, things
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
HOME = [LAMP, SPOT, WARMTH, DAMP, CELL, RESET]
TOOLS = [tool for tool in REGISTRY.values() if tool.name != "more_tools"]
SAYS = ('["good night"]',)
MEMORIES = ({"id": "m1", "text": "The study is upstairs."}, {"id": "m2", "text": "Be brief."})
NOW = {"changing something at home now": .95, "Desk lamp": .9, "light": .9}
SHOWS = {"show at this moment": .95, "Climate": .9, "temperature": .9}
PUBLIC = {"public": .9, "lookup": .9, LOOKUP: .9}


def ask(entities=HOME, tools=TOOLS, **options):
    return Questions(tools, entities, **{
        "words": SAYS, "memories": MEMORIES, "search": True, **options})


def answer(questions, likely):
    """How likely each yes is: what `likely` says of a kind of device, or of the first other thing
    that the question names, or next to nothing."""
    return {name: next((how for part, how in likely.items() if part == about or (
        part not in questions.kinds and part in about)), .01)
            for name, about in questions.about.items()}


def select(likely, request=None, *, options=None, **waiting):
    questions = ask(**(options or {}))
    return questions.select(answer(questions, likely), request or Request("request"), **waiting)


def names(entities):
    return {item.name for item in entities}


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


def test_a_question_tells_what_a_thing_is_and_nothing_of_its_state():
    group = entity("Ceiling", members=(LAMP.id, SPOT.id), note="All of them. " * 20,
                   aliases=("Big light",))
    questions = ask([*HOME, group, entity("Robot dock", "button")])
    asked = [question["instructions"] for question in questions.asked.values()]
    assert [text for text, _ in things([group])][0].startswith(
        '"Ceiling", "Big light" (group of light; Study; All of them. ')
    assert ('Does the user mean "Climate" (temperature, humidity; Study) in `message`, alone or '
            "with others?") in asked  # Not what only reports on the device itself.
    assert any('"Robot dock" (button; Study)' in text for text in asked)
    assert "Does `message` concern this kind of device or measurement: humidity?" in asked
    assert any("Is this necessary" in text and "reminders and timers" in text for text in asked)
    assert any('["good night"]' in text for text in asked)
    assert any("Be brief." in text for text in asked)
    assert all(question["type"] == "noul" for question in questions.asked.values())
    assert max(map(len, asked)) < 400


@pytest.mark.parametrize(("options", "asked"), [
    ({}, {"public", "lookup", "nearby"}), ({"search": False}, set()),
    ({"follow_up": True, "search": False}, {"clear"})])
def test_only_what_can_matter_is_asked(options, asked):
    alone = {name.rstrip("0") for name, about in ask(**options).about.items()
             if name.startswith(about)}
    assert alone == asked


@pytest.mark.parametrize(("most", "count"), [(100, 12), (6, 6), (4, 3)],
                         ids=["devices", "what a room has of a type", "rooms"])
def test_a_very_large_home_is_asked_about_in_larger_parts(monkeypatch, most, count):
    monkeypatch.setattr(selection, "MOST_THINGS", most)
    home = [entity(f"{kind} {number}", domain, room) for room in ("Hall", "Attic", "")
            for number, (kind, domain) in enumerate((
                ("Lamp", "light"), ("Lamp", "light"), ("Door", "lock"), ("Door", "lock")))]
    if most == 4:  # What belongs to no room is not one thing.
        home = [item for item in home if item.area or item.domain == "light"]
    found = things(home)
    assert len(found) == count
    assert sorted(item.id for _, group in found for item in group) == sorted(
        item.id for item in home)
    if most == 6:
        assert found[0][0] == '"Lamp 0", "Lamp 1" (light; Hall)'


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
    assert request.state("Study") == {
        "message": "And now?", "before": list(request.before), "speaker_room": "Study"}
    assert Request("y" * 9000).state(None) == {"message": "y" * 4000}
    earlier = read_request("Who was that?", [*messages[:7], messages[-1]])
    assert earlier.tools == {"google_answer"}
    assert read_request("Warmer?", [*messages[:3], messages[-1]]).handles == (
        entity_handle(WARMTH),)


# Devices.

@pytest.mark.parametrize(("likely", "found"), [
    ({"Desk lamp": .9, "light": .9}, {"Desk lamp", "Spot"}),  # All of a kind that it is about.
    ({"Desk lamp": .9, "light": .2}, {"Desk lamp"}),  # What is meant, though not by its kind.
    ({"Desk lamp": .9}, set()),  # A lamp, when it is about nothing that a lamp is.
    ({"Climate": .9, "temperature": .9, "humidity": .05}, {"Climate Temperature"}),
    ({**SHOWS, "humidity": .3}, {"Climate Temperature", "Climate Humidity", "Climate Identify"}),
    ({**SHOWS, "battery": .9}, {"Climate Temperature", "Climate Battery", "Climate Identify"}),
    ({"battery": .9}, set())])  # What only reports on itself, though nobody asks what it shows.
def test_a_thing_brings_what_the_request_can_be_about(likely, found):
    chosen = select({"changing something at home now": .9, **likely})
    assert names(chosen.entities) == found
    assert [item.name for item in chosen.entities][:1] in (
        [], ["Desk lamp"], ["Climate Temperature"], ["Climate Identify"])


@pytest.mark.parametrize(("likely", "limits", "spots", "lamps"), [
    ({}, {}, 3, 4), ({}, {"ROWS": 5}, 3, 2), ({"Lamp": .4}, {"ROWS": 5}, 1, 4),
    ({"Lamp": .4}, {"ROWS": 3}, 0, 4), ({"Lamp": .4}, {"MOST_ROWS": 3}, 0, 3)],
    ids=["all", "so many", "the likely ones first", "all that it may mean", "but not too many"])
def test_so_many_of_a_kind_come_along(monkeypatch, likely, limits, spots, lamps):
    for name, limit in limits.items():
        monkeypatch.setattr(selection, name, limit)
    home = [entity(f"Spot {number}") for number in range(3)] + [
        entity(f"Lamp {number}") for number in range(4)]
    chosen = select({**NOW, **likely}, options={"entities": home})
    kinds = [item.name.split()[0] for item in chosen.entities]
    assert (kinds.count("Spot"), kinds.count("Lamp")) == (spots, lamps)


# Tools.

@pytest.mark.parametrize(("likely", "tools"), [
    ({}, set()), (NOW, {"control_home"}),
    ({"reminders and timers": .3}, {"create_reminder", "update_reminder", "list_reminders"}),
    ({"showed earlier": .8},  # Its rules send the agent to read_home.
     {"analyze_history", "read_history_result", "read_home", "find_entities"}),
    ({"good night": .9}, {"run_promise", "find_entities"}),
    ({LOOKUP: .9}, {"web_search", "google_answer"})])
def test_a_request_gets_the_tools_that_it_likely_needs(likely, tools):
    chosen = select(likely)
    assert chosen.tools == tools
    assert chosen.tools | chosen.others == {tool.name for tool in TOOLS}
    assert not chosen.tools & chosen.others and chosen.rounds is bool(tools)


@pytest.mark.parametrize(("likely", "rows", "search"), [
    (NOW, 2, False), (NOW, 1, True),  # One of the two lamps does not fit.
    ({**NOW, "light": .6}, 2, True),  # It may be about something else.
    ({**NOW, "battery": .9}, 2, False)])  # What only reports on itself is not missed.
def test_devices_are_looked_up_only_if_some_may_be_missing(monkeypatch, likely, rows, search):
    monkeypatch.setattr(selection, "ROWS", rows)
    chosen = select(likely)
    assert ("find_entities" in chosen.tools) is search
    assert "Climate Battery" not in names(chosen.entities)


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
    assert found("analyze_history") == {"analyze_history", "read_history_result", "read_home"}
    assert found("find_entities") == {"find_entities"} and found() == set()
    assert found("read_home", tools=TOOLS[:1]) == set()


def test_more_tools_can_be_added():
    chosen = select({LOOKUP: .9}).with_tools(["control_home"])
    assert chosen.tools == {"web_search", "google_answer", "control_home", "find_entities"}
    assert not chosen.tools & chosen.others and chosen.rounds


def test_memories_that_matter_come_along():
    assert select({"Be brief.": .1}).memories == {"m2"}
    assert select({}).memories == set()


# What is done before the agent reads anything.

@pytest.mark.parametrize(("likely", "ahead"), [
    (SHOWS, {"Climate Temperature"}),
    ({**SHOWS, "humidity": .5}, {"Climate Temperature", "Climate Humidity"}),
    ({**SHOWS, "temperature": .1, "Climate": .4}, set()),  # It is not clear which reading.
    ({**SHOWS, "changing something": .97}, set()),  # Something else matters more.
    ({**SHOWS, "show at this moment": .4}, set())])
def test_a_reading_that_is_surely_asked_for_is_taken_ahead(likely, ahead):
    chosen = select(likely)
    assert set(chosen.ahead) == {entity_handle(item) for item in HOME if item.name in ahead}
    assert chosen.rounds is not bool(ahead)


def test_a_reading_ahead_leaves_a_round_for_what_else_is_asked():
    chosen = select({**SHOWS, "showed earlier": .8})
    assert chosen.ahead and chosen.rounds


@pytest.mark.parametrize(("attic", "hall", "ahead"), [
    (.8, .35, {"Attic"}), (.45, .35, {"Attic", "Hall"}), (.1, .1, set())],
    ids=["the one that is meant", "both that may be", "neither"])
def test_what_is_read_ahead_is_what_the_request_means(attic, hall, ahead):
    home = [entity(name, "sensor", device_class="temperature") for name in ("Attic", "Hall")]
    chosen = select({**SHOWS, "Attic": attic, "Hall": hall}, options={"entities": home})
    assert set(chosen.ahead) == {entity_handle(item) for item in home if item.name in ahead}


def test_so_many_readings_are_not_taken_ahead():
    home = [entity(f"Warmth {number}", "sensor", device_class="temperature") for number in range(7)]
    assert not select({**SHOWS, "Warmth": .9}, options={"entities": home}).ahead
    assert len(select({**SHOWS, "Warmth": .9}, options={"entities": home[1:]}).ahead) == 6


@pytest.mark.parametrize(("likely", "question"), [
    (PUBLIC, True), ({**PUBLIC, "nearby": .9}, True), ({**PUBLIC, "public": .6}, False),
    ({**PUBLIC, "lookup": .6}, False),  # Everyone knows that.
    ({**PUBLIC, "weather outdoors": .5}, False),  # Another tool may answer it.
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
    chosen = select({"Desk lamp": .9, "light": .4})
    assert list(chosen.likely.items()) == [('"Desk lamp" (light; Study)', .9), ("light", .4)]
