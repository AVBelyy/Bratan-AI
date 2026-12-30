"""Promises that wait for words of the user: made once, worked out anew each time they are said."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest
from bratan_ai import prompts
from bratan_ai.assistant import HomeTools, turn_context
from bratan_ai.errors import AppError
from bratan_ai.journal import HOUSEHOLD
from bratan_ai.promises import NO_TARGET, Promises
from bratan_ai.store import Store
from core_socket import Core, lamp, shade
from promise_home import (
    ALEX,
    KIM,
    SPEAKER,
    SWITCHED,
    Home,
    after,
    agent,
    ask,
    books,
    device,
    handle,
    heard,
    is_,
    kind,
    part,
    promise,
    switch,
    tell,
    when,
)
from test_home_changes import Model, call, change, listened, told
from test_speaker import wait_for

DESK, SOFA, SPOT = "light.example_desk", "light.example_sofa", "light.example_spot"
LEFT, RIGHT, PLUG = "cover.example_left", "cover.example_right", "switch.example_plug"
DOOR, BOTH = "binary_sensor.example_door", "light.example_both"
COVERED = (("open", "open_cover"), ("closed", "close_cover"))
BULBS, BLINDS = kind("light", integration="hue"), kind("cover", device_class="blind")


def house(*more, **fields) -> Home:
    return Home(
        device(DESK, area="Study", area_id="study", integration="hue"),
        device(SOFA, "on", area="Lounge", area_id="lounge", integration="hue"),
        device(SPOT, area="Study", area_id="study", integration="wiz",
               actions=(*SWITCHED, ("brightness", "turn_on"))),
        device(BOTH, integration="group", members=(DESK, SOFA)),
        *(device(blind, "open", area=room, area_id=room.lower(), device_class="blind",
                 actions=COVERED) for blind, room in ((LEFT, "Study"), (RIGHT, "Lounge"))),
        device(PLUG, area="Lounge", area_id="lounge"), device(DOOR, options=("on", "off")),
        *more, **fields)


BULB = device("light.example_new", area="Attic", area_id="attic", integration="hue")


def night(*steps, **fields) -> dict:
    """The arguments of a promise for words, which switches the Hue lamps off."""
    return promise(*steps or [switch(BULBS, action="turn_off")], **{
        "said": "good night", "repeat": True, "summary": "Turn everything off", **fields})


async def made(app, *steps, tools=None, **fields) -> str:
    answer = await (tools or agent(app)).run("create_promise", night(*steps, **fields))
    assert answer["status"] == "scheduled", answer
    return answer["promise"]["id"]


async def say(app, identifier, *, tools=None, leave=None) -> dict:
    """What run_promise answers when the words are said, once the devices have done it."""
    tools = tools or agent(app)
    answer = await tools.run("run_promise", heard(identifier, leave=leave))
    if tools.change:
        await tools.change.task
    return answer


def in_books(tmp_path, scenario, place=None):
    async def run():
        app = books(tmp_path, place or house())
        return await scenario(app)

    return asyncio.run(run())


def left_to_do(app) -> list[dict]:
    return [row for row in app.promises.waiting() if "said" not in json.loads(row["plan"])]


# Making one.


def test_a_promise_for_words_is_kept_with_its_kinds(tmp_path):
    async def scenario(app):
        answer = await agent(app).run("create_promise", night(
            switch(BULBS, action="turn_off"), switch(SPOT, action="brightness", value=1),
            said=" Good night,\n sleep well ", until=after(3, "days")))
        return answer["promise"], app.promises.get(answer["promise"]["id"])

    shown, row = in_books(tmp_path, scenario)
    assert (shown["when_they_say"], shown["every_time"]) == ("Good night, sleep well", True)
    assert shown["do"] == [
        {"home_changes": [{"all": {"type": "light", "integration": "hue"}, "to": "off",
                           "devices_now": 2, "names": ["Desk", "Sofa"]}]},
        {"home_changes": [
            {"device": "Spot", "room": "Study", "now": "off", "to": "brightness 1%"}]}]
    # Nothing comes due for it: an earlier release only lists it.
    assert (row["kind"], row["due"], row["repeats"], row["status"]) == ("time", None, 1, "waiting")
    plan = json.loads(row["plan"])
    assert plan["said"] == "Good night, sleep well" and row["until"]
    assert plan["do"][0]["arguments"]["changes"][0]["targets"] == {
        "type": "light", "integration": "hue"}
    assert plan["names"] == {handle(SPOT): "Spot"}


TWICE = night(switch(DESK, SOFA, action="turn_off"), repeat=False)


@pytest.mark.parametrize(("arguments", "checks"), [
    (night(repeat=False), ["only the very next time counts"]),
    (night(switch(DESK, SOFA, action="turn_off")),
     ['Desk, Sofa: these are all that there are now of the kind {"type": "light", '
      '"integration": "hue"}. If']),
    (night(switch(LEFT, RIGHT, action="close")),
     ['of the kind {"type": "cover"} or {"type": "cover", "device_class": "blind"}. If']),
    (night(switch(BOTH, action="turn_off")), ["Desk, Sofa: these are all"]),  # A helper group.
    (night({"tool": "create_promise", "arguments": promise(
        switch(LEFT, RIGHT, action="close"), at=after(5))}), ['Left, Right: these are all']),
    (promise(switch(DESK, SOFA), at=when(time="22:00"), weekdays=["sat"]), ["Desk, Sofa"]),
    # Once and for all there is no need to think of a lamp that is added later.
    (promise(switch(DESK, SOFA), at=after(5)), []), (night(switch(SOFA, SPOT)), []),
    # At once with the question whether that is meant for every time.
    (TWICE, ["only the very next time counts", "Desk, Sofa: these are all"]),
])
def test_the_agent_looks_at_it_again_once(tmp_path, arguments, checks):
    async def scenario(app):
        tools = agent(app)
        if checks:
            answer = await tools.run("create_promise", arguments)
            assert answer["status"] == "check_first" and not app.promises.waiting()
            assert answer["note"].startswith("Nothing was created.")
            for text, check in zip(answer["checks"], checks, strict=True):
                assert check in text
        # If it is right after all, it is sent again.
        assert (await tools.run("create_promise", arguments))["status"] == "scheduled"
        # Nobody is there to think again when a promise makes a further one.
        answer = await agent(app, unattended=True).promises.create(
            arguments, agent(app, unattended=True))
        assert answer["status"] == "scheduled"

    in_books(tmp_path, scenario)


def test_what_to_look_at_is_told_once_and_not_lost(tmp_path):
    async def scenario(app):
        tools, wrong = agent(app), switch(kind("light", integration="group"))
        with pytest.raises(AppError, match="has the integration group"):
            await tools.run("create_promise", night(wrong, repeat=False))
        answer = await tools.run("create_promise", night(repeat=False))
        assert answer["status"] == "check_first" and len(answer["checks"]) == 1
        made_ = await tools.run("create_promise", night())
        # What the agent has just made it can change without a look at what it does.
        answer = await tools.run("create_promise", night(
            said="good night, bye", replaces=made_["promise"]["id"]))
        assert answer["promise"]["replaces"]["status"] == "cancelled"
        assert [item["said"] for item in app.promises.words()] == ["good night, bye"]

    in_books(tmp_path, scenario)


def test_what_has_no_device_class_is_not_left_out_in_silence(tmp_path):
    radios = [device(player, "playing", device_class=sort, actions=actions or SWITCHED)
              for player, sort, *actions in (
                  ("media_player.example_radio", "speaker", ("paused", "media_pause")),
                  ("media_player.example_pod", "", ("paused", "media_pause")),
                  ("media_player.example_tv", "tv", ("paused", "media_pause")),
                  ("media_player.example_amplifier", ""))]  # It cannot pause.
    pod = switch(radios[1].id, action="pause")
    quiet = switch(kind("media_player", device_class="speaker"), action="pause")

    async def scenario(app):
        tools = agent(app)
        answer = await tools.run("create_promise", night(quiet))
        [check] = answer["checks"]
        assert answer["status"] == "check_first" and check.startswith("Pod: the kind {")
        quiet["arguments"]["changes"] += pod["arguments"]["changes"]
        # Once it is there, there is nothing to tell, in this turn and in another.
        for turn, words in (tools, "good night"), (agent(app), "quiet"):
            answer = await turn.run("create_promise", night(quiet, said=words))
            assert answer["status"] == "scheduled"

    in_books(tmp_path, scenario, house(*radios))


@pytest.mark.parametrize(("again", "status"), [
    ({"said": "«Good night!»"}, "scheduled"),
    ({"said": "off to bed; good night"}, "scheduled"),
    ({"said": "off to bed", "replaces": True}, "scheduled"),
    ({"said": "good evening"}, "check_first"),
])
def test_a_promise_written_otherwise_is_still_the_one_that_was_looked_at(
        tmp_path, again, status):
    async def scenario(app):
        rule = app.knowledge.save("At 'good night' turn the lamps off.", "user-alex", "requested")
        lamps, tools = switch(DESK, SOFA, action="turn_off"), agent(app)
        replaced = {"replaces": rule} if again.get("replaces") else {}
        answer = await tools.run("create_promise", night(lamps, **replaced))
        assert answer["status"] == "check_first"
        blinds = switch(LEFT, RIGHT, action="close")
        answer = await tools.run("create_promise", night(lamps, blinds, **{**again, **replaced}))
        assert answer["status"] == status

    in_books(tmp_path, scenario)


def test_each_of_two_promises_in_a_turn_is_looked_at(tmp_path):
    async def scenario(app):
        tools = agent(app)
        arguments = [night(switch(DESK, SOFA, action=action), said=words, repeat=False)
                     for action, words in (("turn_on", "good evening"), ("turn_off", "good night"))]
        for status in ("check_first", "scheduled"):
            assert [(await tools.run("create_promise", item))["status"]
                    for item in arguments] == [status] * 2
        assert [item["said"] for item in app.promises.words()] == ["good evening", "good night"]

    in_books(tmp_path, scenario)


def test_a_change_without_targets_is_not_kept(tmp_path):
    async def scenario(app):
        tools, unclear = agent(app), {"targets": None, "action": "turn_off", "value": None}
        answer = await tools.run("create_promise", night(switch(PLUG), {
            "tool": "control_home", "arguments": {"changes": [unclear]}}))
        assert answer == {"status": "needs_target", "note": NO_TARGET}
        # It is not a request of now that the user's next words complete.
        assert tools.clarification is None and not app.promises.waiting()

    in_books(tmp_path, scenario)


@pytest.mark.parametrize(("arguments", "problem"), [
    (night(at=after(5)), "give said, and in do a create_promise with at"),
    *[(night(said=said), "Write said in 1–500 characters") for said in (" ", "x" * 501, 5)],
    (night(lasting={"amount": 5, "unit": "minutes"}), "lasting goes with becomes_true"),
    (night(weekdays=["mon"]), "weekdays goes with at"),
    (night(ask(cameras=["entity_camera"])), "Leave cameras empty"),
    (night(switch(kind("light", integration="zigbee"))), "has the integration zigbee"),
    (night(switch(kind("light"), action="toggle")), "Choose a supported home action"),
    (night(switch(kind("light"), action="brightness", value="much")), "Choose an integer"),
    (night(switch(BULBS, action="brightness", value=5)), "None of these devices takes this change, "
     "or only after a confirmation: Desk, Sofa"),
    (night({"tool": "control_home", "arguments": {"changes": []}}), "one plan with 1–8 changes"),
    (night({"tool": "control_home", "arguments": {"changes": None}}), "one plan with 1–8 changes"),
    (night({"tool": "control_home", "arguments": {"changes": ["off"]}}), "structured home changes"),
])
def test_what_cannot_be_kept_for_words_is_refused(tmp_path, arguments, problem):
    async def scenario(app):
        with pytest.raises(AppError, match=problem):
            await agent(app).run("create_promise", arguments)
        assert not app.promises.waiting()

    in_books(tmp_path, scenario)


def test_a_kind_leaves_out_what_does_not_take_its_change(tmp_path):
    async def scenario(app):
        app.store.save_control_permission("cover", "lounge", "confirm")
        answer = await agent(app).run("create_promise", night(
            switch(BLINDS, action="close"),
            switch(kind("light"), action="brightness", value=20)))
        return [step["home_changes"][0] for step in answer["promise"]["do"]]

    blinds, lights = in_books(tmp_path, scenario)
    assert (blinds["names"], blinds["left_out"]) == (["Left"], ["Right"])
    assert (lights["names"], lights["left_out"], lights["to"]) == (
        ["Spot"], ["Desk", "Sofa"], "brightness 20%")


def test_words_can_be_turned_off(tmp_path):
    async def scenario(app):
        kept = await made(app)
        app.knowledge.set_tool("run_promise", False)
        with pytest.raises(AppError, match="turned off in Settings"):
            await agent(app).run("create_promise", night())
        assert "disabled" in (await agent(app).run("run_promise", heard(kept)))["error"]
        return await context(app)

    assert prompts.WORDS not in str(in_books(tmp_path, scenario))


# In place of a memory, or of another promise.


def test_a_promise_takes_the_place_of_a_memory(tmp_path):
    async def scenario(app):
        rule = app.knowledge.save("At 'good night' turn the lamps off.", "user-kim", "requested")
        other = app.knowledge.save("The cat is called Toni.", "user-kim", "requested")
        tools = agent(app)
        with pytest.raises(AppError, match="takes this change"):  # Not before it is kept.
            await tools.run("create_promise", night(
                switch(BULBS, action="brightness", value=5), replaces=rule))
        assert len(app.knowledge.view("user-alex")["memories"]) == 2
        answer = await tools.run("create_promise", night(replaces=f" {rule} "))
        assert answer["promise"]["replaces"] == {
            "memory": "At 'good night' turn the lamps off.", "status": "deleted"}
        [memory] = app.knowledge.view("user-alex")["memories"]
        assert memory["id"] == other
        # Two rules in one memory become two promises, both in place of it.
        answer = await tools.run("create_promise", night(said="good evening", replaces=rule))
        assert answer["status"] == "scheduled" and "replaces" not in answer["promise"]
        with pytest.raises(AppError, match="No promise has that id"):
            await agent(app).run("create_promise", night(said="hello", replaces=rule))
        # What the agent may not change stays.
        app.knowledge.set_tool("propose_memory", False)
        with pytest.raises(AppError, match="No promise has that id"):
            await agent(app).run("create_promise", night(said="hello", replaces=other))
        assert len(app.promises.words()) == 2

    in_books(tmp_path, scenario)


@pytest.mark.parametrize("off", [None, "create_promise", "run_promise"])
def test_what_to_do_at_certain_words_is_no_memory(tmp_path, off):
    async def scenario(app):
        if off:
            app.knowledge.set_tool(off, False)
        rule, tools = {"text": "At 'good night' turn the lamps off.", "updates": None}, agent(app)
        for about in ("fact", "default"):
            answer = await tools.run("propose_memory", rule | {"about": about})
            assert answer["status"] == "saved"
        answers = [await tools.run("propose_memory", rule | {"about": "routine"}) for _ in "12"]
        # The agent hears it once, and may still have a reason to save it.
        assert [answer["status"] for answer in answers] == [
            "saved" if off else "not_saved", "saved"]
        assert off or answers[0]["note"] == prompts.NO_MEMORY

    in_books(tmp_path, scenario)


def test_a_promise_is_not_written_anew_as_a_memory(tmp_path):
    async def scenario(app):
        kept, tools = await made(app), agent(app)
        for _ in "12":
            answer = await tools.run("propose_memory", {
                "about": "default", "updates": kept, "text": "'Sleep tight' means 'good night'."})
            assert answer == {"status": "not_saved", "note": prompts.NO_MEMORY}
        assert not app.knowledge.view("user-alex")["memories"]

    in_books(tmp_path, scenario)


@pytest.mark.parametrize(("said", "same"), [
    ("Good night!", True), ("sleep tight; ok, good night", True), ("night", True),
    ("good evening", False), ("goodnight", False), ("good, night", True), ("...", False),
])
def test_a_second_promise_for_the_same_words_is_looked_at(tmp_path, said, same):
    async def scenario(app):
        first, tools = await made(app, said="good night; off to bed"), agent(app)
        answer = await tools.run("create_promise", night(tell("Sleep well"), said=said))
        if same:
            assert (answer["status"], answer["now"]["id"]) == ("compare_first", first)
            assert "with its id as replaces" in answer["note"] and len(app.promises.words()) == 1
            answer = await tools.run("create_promise", night(tell("Sleep well"), said=said))
        # It may well be something else.
        assert answer["status"] == "scheduled" and len(app.promises.words()) == 2

    in_books(tmp_path, scenario)


def test_only_a_new_promise_is_held_against_the_others(tmp_path):
    """One that changes another, or comes within another, may share its words with a third."""
    async def scenario(app):
        await made(app)
        once = await app.promises.create(night(said="bye", repeat=False), agent(
            app, unattended=True))
        tools, wish = agent(app), night(said="bye; good night", replaces=once["promise"]["id"])
        answer = await tools.run("create_promise", wish)
        assert (answer["now"]["said"], answer["now"]["repeat"]) == ("bye", False)
        assert (await tools.run("create_promise", wish))["status"] == "scheduled"
        later = {"tool": "create_promise", "arguments": night()}
        assert await made(app, later, said="tomorrow")

    in_books(tmp_path, scenario)


def test_the_agent_sees_what_a_promise_does_before_it_changes_that(tmp_path):
    steps = [
        switch(BULBS, action="turn_off"), switch(LEFT, action="close"),
        tell("Sleep well"), tell("Alex goes to bed", person="Kim", urgency="quiet", icon="mdi:bed"),
        ask("What is the weather tomorrow?", room="Kitchen", delivery="speaker"),
        {"tool": "create_promise", "arguments": promise(
            switch(PLUG, action="turn_off"), at=after(10))}]

    async def scenario(app):
        first = await made(app, *steps, only_if=is_(DOOR, "off"), until=after(3, "days"))
        tools = agent(app)
        answer = await tools.run("create_promise", night(replaces=first, said="sleep tight"))
        assert answer["status"] == "compare_first" and "Nothing was changed" in answer["note"]
        now = answer["now"]
        assert (now["said"], now["repeat"]) == ("good night", True)
        assert [step["arguments"].get("delivery") for step in now["do"][2:5]] == [
            "push", "push", "speaker"]
        assert now["until"] == app.promises.describe(app.promises.get(first))["until"]
        assert len(app.promises.words()) == 1
        # It is told in the form that create_promise takes, so that it can be sent as it is.
        answer = await tools.run("create_promise", night(
            *now["do"], replaces=first, said="good night, sleep tight", only_if=now["only_if"]))
        assert answer["promise"]["replaces"] == {
            "does": "Turn everything off", "status": "cancelled"}
        [kept] = app.promises.words()
        old, new = (json.loads(app.promises.get(identifier)["plan"])
                    for identifier in (first, kept["id"]))
        assert (old["do"], old["only_if"]) == (new["do"], new["only_if"])
        assert kept["said"] == "good night, sleep tight"

    in_books(tmp_path, scenario, house(people=(ALEX, KIM)))


# Keeping one.


@pytest.mark.parametrize("how", ["mentioned", "someone_else", None])
def test_words_that_are_only_mentioned_start_nothing(tmp_path, how):
    async def scenario(app):
        kept, tools = await made(app, switch(BULBS, action="turn_off"), tell("Bye")), agent(app)
        answer = await tools.run("run_promise", heard(kept, how=how))
        assert answer.keys() == {"status", "note"} and answer["status"] == "not_done"
        assert not app.home.changes and app.promises.get(kept)["fired"] == 0
        # To ask for it counts like saying it.
        answer = await tools.run("run_promise", heard(kept, how="asked_for"))
        assert answer["in_your_reply"] == {"say": ["Bye"]}
        await tools.change.task
        assert app.home.changes == [(DESK, "off"), (SOFA, "off")]

    in_books(tmp_path, scenario)


@pytest.mark.parametrize("often", [True, False])
def test_what_it_did_can_be_undone_in_another_conversation(tmp_path, often):
    async def scenario(app):
        tools = agent(app)
        arguments = night(switch(BULBS, action="turn_off"), switch(BLINDS, action="close"),
                          tell("Good night", person="Alex"), repeat=often)
        for status in ("scheduled",) if often else ("check_first", "scheduled"):
            answer = await tools.run("create_promise", arguments)
            assert answer["status"] == status
        undo = heard(answer["promise"]["id"], how="mentioned")
        assert (await agent(app).run("run_promise", undo)).keys() == {"status", "note"}
        await say(app, undo["id"], leave=[part(room="Lounge", type_="cover")])
        done = list(app.home.changes)
        answer = await agent(app).run("run_promise", undo)
        assert answer["status"] == "not_done" and "put these back" in answer["note"]
        # Not the desk lamp, which was off before.
        assert answer["before"] == [
            {"handle": handle(entity_id), "type": type_, "device": name, "room": room,
             "state": state} for entity_id, type_, name, room, state in (
                (SOFA, "light", "Sofa", "Lounge", "on"), (LEFT, "cover", "Left", "Study", "open"))]
        assert answer["came_due"] in app.promises.context() and app.home.changes == done
        # That is for the agent alone: not for the page, nor for what the keeper has to do.
        assert "before" not in str(await app.promises.view())
        assert "before" not in left_to_do(app)[0]["plan"]
        # Later nobody means that any more.
        long_ago = (datetime.now(UTC) - timedelta(hours=25)).isoformat()
        with app.store.connect() as db:
            db.execute("UPDATE promise SET last=? WHERE id=?", (long_ago, undo["id"]))
        assert (await agent(app).run("run_promise", undo)).keys() == {"status", "note"}

    in_books(tmp_path, scenario)


def test_what_was_just_kept_is_not_kept_again_by_mistake(tmp_path):
    """«Undo what you did when I said good night» asks for something of it, too."""
    async def scenario(app):
        kept, talks = await made(app), await made(app, tell("Sleep well"), said="sleep tight")
        for identifier in (kept, talks):
            await say(app, identifier)
        done, ask = list(app.home.changes), heard(kept, how="asked_for")
        tools = agent(app)
        answer = await tools.run("run_promise", ask)
        assert answer["status"] == "not_done" and "put these back" in answer["note"]
        assert [device["device"] for device in answer["before"]] == ["Sofa"]
        assert app.home.changes == done and app.promises.get(kept)["fired"] == 1
        # They do want it again, or say the words again, or there is nothing to undo.
        assert "applied" in await tools.run("run_promise", ask)
        await tools.change.task
        await say(app, kept)
        assert app.promises.get(kept)["fired"] == 3
        again = await agent(app).run("run_promise", heard(talks, how="asked_for"))
        assert again["status"] == "done"
        # An hour later nobody means that any more.
        app.home.show(SOFA, "on")
        await say(app, kept)
        app.promises.save(kept, last=(datetime.now(UTC) - timedelta(hours=2)).isoformat())
        assert "applied" in await agent(app).run("run_promise", ask)

    in_books(tmp_path, scenario)


def test_what_was_just_kept_is_not_cancelled_for_good_by_mistake(tmp_path):
    async def scenario(app):
        async def cancel(tools, identifier) -> str:
            answer = await tools.run("cancel_promise", {"id": identifier})
            assert ("before" in answer) == ("put these back" in answer.get("note", ""))
            return answer["status"]

        async def say_it(identifier) -> None:
            app.home.show(SOFA, "on")  # Without a change there is nothing to undo.
            await say(app, identifier)

        [kept, known, old, idle, other] = [await made(app, said=words) for words in (
            "good night", "sleep tight", "bye", "so long", "movie time")]
        for identifier in (kept, known, old):
            await say_it(identifier)
        await say(app, idle)
        long_ago = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
        app.promises.save(old, last=long_ago)
        # "Cancel all that" may well mean what it did a minute ago, and only the user can tell.
        tools = agent(app)
        assert [await cancel(tools, kept) for _ in "12"] == ["not_cancelled"] * 2
        assert await cancel(agent(app), known) == "not_cancelled"
        await say_it(known)  # A question from before that is no answer to this one.
        assert [await cancel(agent(app), identifier) for identifier in (known, kept)] == [
            "not_cancelled", "cancelled"]
        # There is nothing to undo, or not any more.
        assert [await cancel(tools, identifier) for identifier in (old, idle, other)] == [
            "cancelled"] * 3
        assert "asked" not in str(await app.promises.view())
        app.promises.cancel(known)  # The page has a button for each: that is clear.
        assert not app.promises.words()

    in_books(tmp_path, scenario)


def test_the_devices_are_those_of_the_moment(tmp_path):
    async def scenario(app):
        kept = await made(app, switch(BULBS, action="turn_off"), switch(BLINDS, action="close"))
        app.home.entities[BULB.id] = BULB
        app.home.entities[SOFA] = device(SOFA, "on", area="Attic", integration="hue", name="Couch")
        app.home.show(DESK, None)
        answer = await say(app, kept, tools=(tools := agent(app)))
        assert answer["applied"][0].keys() == {
            "handle", "type", "name", "area", "target", "outcome"}
        # The agent has not looked them up: it is told which they are, for its words at once and to
        # put them back later in the conversation.
        [evidence] = tools.observations
        for lines in (answer["applied"], evidence["data"]["result"]["applied"]):
            assert [(line["handle"], line["type"], line["name"]) for line in lines] == [
                (handle(entity_id), type_, name) for entity_id, type_, name in (
                    (SOFA, "light", "Couch"), (BULB.id, "light", "New"),
                    (LEFT, "cover", "Left"), (RIGHT, "cover", "Right"))]
        assert sorted(app.home.changes) == [
            (LEFT, "closed"), (RIGHT, "closed"), (BULB.id, "off"), (SOFA, "off")]
        row = app.promises.get(kept)
        assert (row["status"], row["fired"], row["outcome"]) == ("waiting", 1, None)
        assert datetime.now(UTC) - datetime.fromisoformat(row["last"]) < timedelta(minutes=1)
        assert app.promises.list("recent")[0]["said"] == "good night"

    in_books(tmp_path, scenario)


def test_nothing_happens_before_the_turn_is_confirmed(tmp_path):
    async def scenario(app):
        changes = await made(app, tell(), switch(BULBS))
        talks = await made(app, tell("Sleep well"), said="sleep tight")
        for kept in (changes, talks):
            before, tools = app.promises.get(kept), agent(app)
            tools.write_gate = asyncio.Event()
            running = asyncio.create_task(tools.run("run_promise", heard(kept)))
            await asyncio.sleep(0.01)
            # The answer can be thought of already, unless it is the user who has to wait for it.
            assert running.done() == (kept == changes)
            assert app.promises.get(kept) == before and not app.home.changes
            if kept == changes:  # They went on speaking, so that this never was a turn.
                await tools.change.close()
                assert app.promises.get(kept) == before and not app.home.changes
                continue
            tools.write_gate.set()
            assert await running == {"status": "done", "in_your_reply": {"say": ["Sleep well"]}}
            assert app.promises.get(kept)["fired"] == 1

    in_books(tmp_path, scenario)


def test_one_that_is_cancelled_meanwhile_stays_cancelled(tmp_path):
    async def scenario(app):
        kept, tools = await made(app), agent(app)
        tools.write_gate = asyncio.Event()
        await tools.run("run_promise", heard(kept))
        app.promises.cancel(kept)  # On the page, before the turn is confirmed.
        tools.write_gate.set()
        await tools.change.task
        assert app.promises.get(kept)["status"] == "cancelled"

    in_books(tmp_path, scenario)


@pytest.mark.parametrize(("leave", "changed"), [
    (None, {DESK, SOFA, LEFT, RIGHT}), ([part("light")], {LEFT, RIGHT}),
    ([part(room="study")], {SOFA, RIGHT}), ([part("light", "Study")], {SOFA, LEFT, RIGHT}),
    ([part("cover"), part(room="Study")], {SOFA}), ([part(device_=LEFT)], {DESK, SOFA, RIGHT}),
    ([part(device_=BOTH)], {LEFT, RIGHT}),  # A group stands for its devices.
    ([part(device_=PLUG)], {DESK, SOFA, LEFT, RIGHT}),
])
def test_some_devices_are_left_alone_this_time(tmp_path, leave, changed):
    async def scenario(app):
        kept = await made(app, switch(BULBS), switch(BLINDS, action="close"))
        await say(app, kept, leave=leave)
        assert {entity_id for entity_id, _ in app.home.changes} == changed

    in_books(tmp_path, scenario)


@pytest.mark.parametrize(("leave", "problem"), [
    (["light"], "Give except as a list of types, rooms and devices, or null"),
    ([], "Give except as a list of types, rooms and devices, or null"),
    ([part()], "Give except as a list of types, rooms and devices, or null"),
    ([part("the lamps")], "In except, give rooms, types or handles"),
    ([part("light", "Attic")], "Attic is not in the catalog"),
    ([part("cover", "Study", DESK)], "In except, no device is all of this: cover, Study, entity_"),
])
def test_what_does_not_say_what_to_leave_is_refused(tmp_path, leave, problem):
    async def scenario(app):
        kept = await made(app)
        with pytest.raises(AppError, match=problem):
            await say(app, kept, leave=leave)
        assert app.promises.get(kept)["fired"] == 0 and not app.home.changes

    in_books(tmp_path, scenario)


def test_a_part_of_it_is_shown_and_not_done(tmp_path):
    """«Turn the desk lamp off the way you do when I say good night»."""
    async def scenario(app):
        kept, tools = await made(
            app, switch(BULBS, action="turn_off"), tell("Bye"), switch(LEFT, action="close"),
            switch(PLUG, action="turn_off")), agent(app)
        app.home.show(PLUG, None)  # It is gone, and has no part in it.
        answer = await tools.run("run_promise", heard(kept, how="part"))
        assert answer["status"] == "not_done" and "control_home" in answer["note"]
        assert answer["it_would_do"] == [
            {"handle": handle(entity), "type": type_, "device": name, "room": room, "to": to}
            for entity, type_, name, room, to in (
                (DESK, "light", "Desk", "Study", "off"), (SOFA, "light", "Sofa", "Lounge", "off"),
                (LEFT, "cover", "Left", "Study", "closed"))]
        assert not app.home.changes and app.promises.get(kept)["fired"] == 0
        assert (await say(app, kept, tools=tools))["in_your_reply"] == {"say": ["Bye"]}

    in_books(tmp_path, scenario)


def test_there_may_be_nothing_left_to_change(tmp_path):
    async def scenario(app):
        kept = await made(app)
        answer = await say(app, kept, leave=[part("light")])
        assert answer == {"applied": [], "note": "No device is left to change."}
        assert app.promises.get(kept)["fired"] == 1

    in_books(tmp_path, scenario)


def test_a_promise_runs_once_in_a_turn_and_if_asked_once_at_all(tmp_path):
    async def scenario(app):
        tools = agent(app)
        assert (await tools.run("create_promise", TWICE))["status"] == "check_first"
        once = (await tools.run("create_promise", TWICE))["promise"]["id"]
        turn = agent(app)
        assert "applied" in await say(app, once, tools=turn)
        assert (await say(app, once, tools=turn))["status"] == "already_started"
        assert app.promises.get(once)["status"] == "done" and not app.promises.words()
        answer = await say(app, once)
        assert (answer["status"], answer["promise"]["status"]) == ("not_waiting", "done")
        assert len(app.home.changes) == 2

    in_books(tmp_path, scenario)


def test_only_promises_for_words_are_run(tmp_path):
    async def scenario(app):
        later = (await agent(app).run("create_promise", promise(at=after(5))))["promise"]["id"]
        with pytest.raises(AppError, match="does not wait for words"):
            await say(app, later)
        for unknown in ("p_nothing", None):
            with pytest.raises(AppError, match="No promise has that id"):
                await say(app, unknown)
        kept, talks = await made(app), await made(app, tell("Sleep well"), said="sleep tight")
        app.knowledge.set_tool("control_home", False)
        with pytest.raises(AppError, match="Home control is turned off"):
            await say(app, kept)
        assert not app.home.changes and app.promises.get(kept)["fired"] == 0
        assert (await say(app, talks))["status"] == "done"

    in_books(tmp_path, scenario)


def test_a_condition_can_stop_it(tmp_path):
    async def scenario(app):
        kept = await made(app, only_if=is_(DOOR, "off"))
        app.home.show(DOOR, "on")
        answer = await say(app, kept)
        assert answer["status"] == "not_now" and answer["only_if"][0]["state"] == "on"
        assert not app.home.changes and app.promises.get(kept)["fired"] == 0
        app.home.show(DOOR, "off")
        assert "applied" in await say(app, kept)

    in_books(tmp_path, scenario)


def test_one_device_does_not_hold_up_the_others(tmp_path):
    async def scenario(app):
        kept = await made(app, switch(SOFA, SPOT, PLUG), switch(LEFT, action="close"))
        app.home.show(SPOT, None)
        app.store.save_control_permission("switch", "", "confirm")
        answer = await say(app, kept)
        assert app.home.changes == [(SOFA, "on"), (LEFT, "closed")]
        assert answer["left_out"] == {"gone": ["Spot"], "not_allowed": ["Plug"]}

    in_books(tmp_path, scenario)


def test_what_the_user_wants_besides_counts_more(tmp_path):
    """«Good night, but leave the desk lamp on», in whatever order the agent says it."""
    async def scenario(app):
        kept = await made(app, switch(BULBS, action="turn_off"), switch(BLINDS, action="close"))
        wish = switch(DESK)["arguments"] | {"moment": "now"}
        first = agent(app)
        await first.run("control_home", wish)
        await say(app, kept, tools=first)
        assert app.home.changes == [
            (DESK, "on"), (SOFA, "off"), (LEFT, "closed"), (RIGHT, "closed")]
        app.home.changes.clear()
        then = agent(app)
        await then.run("run_promise", heard(kept))
        await then.run("control_home", wish)
        await then.change.task
        assert app.home.changes[-1] == (DESK, "on") and len(app.home.changes) == 5
        assert [evidence["source"] for evidence in then.observations] == [
            "run_promise", "control_home"]
        # The devices of control_home are in its arguments already.
        assert ["handle" in evidence["data"]["result"]["applied"][0]
                for evidence in then.observations] == [True, False]

    in_books(tmp_path, scenario)


def test_without_live_events_the_result_is_awaited(tmp_path):
    async def scenario(app):
        app.home.watching = False
        kept, tools = await made(app), agent(app)
        tools.write_gate = asyncio.Event()
        running = asyncio.create_task(say(app, kept, tools=tools))
        await asyncio.sleep(0.01)
        assert not running.done() and not app.home.changes and not app.promises.get(kept)["fired"]
        tools.write_gate.set()  # The user's turn is over.
        answer = await running
        assert [(line["type"], line["outcome"]) for line in answer["applied"]] == [
            ("light", "verified")] * 2
        assert tools.change is None and app.promises.get(kept)["fired"] == 1
        [evidence] = tools.observations
        assert evidence["data"]["result"] == answer

    in_books(tmp_path, scenario)


def test_what_is_for_the_user_goes_into_the_reply_and_the_rest_to_the_keeper(tmp_path):
    async def scenario(app):
        steps = [
            tell("Sleep well"), ask("How cold will the night be?"), switch(BULBS),
            tell("Alex goes to bed", person="Kim"), tell("Quiet, please", room="Kitchen"),
            {"tool": "create_promise", "arguments": promise(
                switch(PLUG, action="turn_off"), at=after(10))}]
        kept = await made(app, *steps, tools=agent(app, language="German"), until=after(5))
        app.promises.on_change = Mock()
        answer = await say(app, kept, tools=agent(app, HOUSEHOLD))
        assert answer["in_your_reply"] == {
            "say": ["Sleep well"], "answer": ["How cold will the night be?"]}
        assert len(answer["applied"]) == 2 and app.promises.on_change.called
        # The keeper takes the others at once, for the one who made the promise.
        [rest] = left_to_do(app)
        plan = json.loads(rest["plan"])
        assert [step["tool"] for step in plan["do"]] == ["tell", "tell", "create_promise"]
        assert (rest["kind"], rest["repeats"], rest["owner"]) == ("time", 0, "user-alex")
        assert rest["until"] is None  # That was the end of waiting for the words.
        assert plan["language"] == "German" and rest["due"] <= datetime.now(UTC).isoformat()
        assert app.promises.due(datetime.now(UTC)) == [rest]

    in_books(tmp_path, scenario, house(people=(ALEX, KIM)))


def test_a_message_to_whoever_speaks_needs_no_person_and_no_phone(tmp_path):
    async def scenario(app):
        speaker = agent(app, HOUSEHOLD, speaker_entity=SPEAKER["entity_id"])
        answer = await speaker.run("create_promise", night(
            tell("Sleep well"), ask("How cold is it?", delivery="speaker")))
        assert answer["promise"]["do"] == [
            {"in_your_reply": "Sleep well"}, {"in_your_reply": "How cold is it?"}]
        answer = await speaker.run("create_promise", night(tell("Sleep well", person="Robin")))
        assert answer["status"] == "needs_person"
        # Someone who asks for the speaker wants it said there, whoever else is in the room.
        answer = await speaker.run("create_promise", night(
            tell("Dinner", person="Kim", delivery="speaker")))
        assert answer["promise"]["do"][0]["speaker_room"] == "Kitchen"

    in_books(tmp_path, scenario, house(people=(ALEX, KIM)))


# What the agent knows of them.


async def context(app, **options) -> tuple[list[str], list[str]]:
    """What a request begins with: what is cached of it, and the rest."""
    items = await turn_context(object(), agent(app, **options), [{"role": "user", "content": "Hi"}])
    texts = [item["content"] if isinstance(item["content"], str) else item["content"][0]["text"]
             for item in items]
    [end] = [place for place, item in enumerate(items, 1) if isinstance(item["content"], list)
             and "prompt_cache_breakpoint" in item["content"][0]]
    return texts[:end], texts[end:]


def others(texts) -> list[dict]:
    """What a request tells of the promises that do not wait for words."""
    return [json.loads(text.partition("time): ")[2]) for text in texts
            if text.startswith("Promises (data")]


def test_the_words_are_part_of_the_cached_prompt(tmp_path):
    async def scenario(app):
        app.knowledge.save("The cat is called Toni.", "user-alex", "requested")
        kept = await made(app)
        door = (await agent(app).run("create_promise", promise(
            becomes_true=is_(DOOR, "on"), summary="Watch the door", repeat=True)))["promise"]["id"]
        cached, rest = await context(app)
        *_, memories, words = cached
        assert memories.startswith(prompts.MEMORIES) and words.startswith(prompts.WORDS)
        assert json.loads(words.removeprefix(prompts.WORDS)) == [
            {"id": kept, "said": "good night", "does": "Turn everything off"}]
        # The others are told of after it, and only there.
        [told_] = others(rest)
        assert [item["id"] for item in told_["waiting"]] == [door] and len(told_) == 1
        # Keeping one leaves the prompt as it was: when that was is told after it.
        await say(app, kept)
        app.promises.save(door, last=datetime.now(UTC).isoformat(), fired=1)
        again, rest = await context(app)
        [told_] = others(rest)
        assert again == cached and told_["said_last_day"] == [
            {"id": kept, "came_due": app.promises.describe(app.promises.get(kept))["came_due"]}]
        # The answer to a promise's request begins the same, and hears nothing of the others.
        alone, rest = await context(app, unattended=True)
        assert alone == cached and not others(rest)
        app.promises.cancel(kept)
        assert prompts.WORDS not in str(await context(app))

    in_books(tmp_path, scenario)


def test_words_expire_and_are_listed(tmp_path):
    async def scenario(app):
        kept = await made(app, until=after(3))
        now = datetime.now(UTC)
        assert timedelta(minutes=2) < app.promises.next_moment() - now < timedelta(minutes=4)
        listed = await agent(app).run("list_reminders", {"scope": "upcoming"})
        assert listed["promises"][0]["said"] == "good night" and listed["promises"][0]["repeats"]
        view = (await app.promises.view())["waiting"][0]
        assert (view["said"], view["due"], view["repeats"]) == ("good night", None, True)
        assert view["program"].keys() == {"said", "do"}
        assert not app.promises.watching() and not app.promises.due(now + timedelta(days=9))
        assert app.promises.expire(now + timedelta(minutes=4)) == 1
        assert app.promises.get(kept)["status"] == "expired" and not app.promises.words()

    in_books(tmp_path, scenario)


# In a whole reply, with Home Assistant's own commands and reports.


async def at_home(tmp_path, *rows, steps=None, **options):
    core, store = Core(*rows), Store(tmp_path)
    book = Promises(store, core.home, None)
    maker = HomeTools(core.home, store, HOUSEHOLD, promises=book)
    kept = await maker.run("create_promise", night(*steps or [
        switch(kind("light"), action="turn_off"), switch(kind("cover"), action="close")]))
    tools = HomeTools(core.home, store, HOUSEHOLD, promises=book, request_text="good night")
    return core, book, tools, call("run_promise", **heard(kept["promise"]["id"]))


def test_either_change_is_planned_at_once(tmp_path):
    async def scenario():
        desk, sofa = lamp("on", "desk"), lamp("on", "sofa")
        core, _, tools, night_ = await at_home(tmp_path, desk, sofa, steps=[
            switch(kind("light"), action="turn_off")])
        core.ready.clear()
        running, said = listened(Model(change(([desk], "brightness", 5), call_id="call-2"), night_),
                                 tools)
        # The lamp of the first is still under way when the other is answered.
        await wait_for(lambda: said and core.sent)
        assert said == ["Example sofa in_progress."] and len(core.sent) == 1
        core.ready.set()
        await running
        assert [service for _, service, _ in core.sent] == ["turn_on", "turn_off"]
        core.home.stop()

    asyncio.run(scenario())


def test_two_changes_of_one_request_follow_each_other(tmp_path):
    async def scenario():
        desk, sofa, blind = lamp("on", "desk"), lamp("on", "sofa"), shade("open", 100)
        core, book, tools, night_ = await at_home(tmp_path, desk, sofa, blind)
        core.ready.clear()
        besides = change(([desk], "brightness", 5), call_id="call-2")
        model = Model(night_, besides, answer=lambda items, number: [told(items[:-1]), told(items)])
        running, said = listened(model, tools)
        await wait_for(lambda: len(core.sent) == 3 and len(said) == 2)
        # The reply is there at once for both. The second waits until the first is over.
        assert said == ["Example desk in_progress; Example sofa in_progress; "
                        "Example shade moving closing.", "Example desk in_progress."]
        assert ("light.example_desk", "turn_on", {"brightness_pct": 5}) not in core.sent
        core.ready.set()
        await running
        assert core.sent[-1] == ("light.example_desk", "turn_on", {"brightness_pct": 5})
        assert [evidence["source"] for evidence in tools.observations] == [
            "run_promise", "control_home"]
        evidence = tools.observations[0]["data"]
        assert evidence["arguments"]["does"] == "Turn everything off"
        assert evidence["result"]["applied"][0]["before"] == {"state": "on"}  # To put it back.
        assert book.words() and len(model.requests) == 2
        core.home.stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("failing", [False, True])
def test_what_went_otherwise_in_either_change_is_told(tmp_path, failing):
    async def scenario():
        good, bad, late = (lamp("on", name) for name in ("good", "bad", "late"))
        core, _, tools, night_ = await at_home(
            tmp_path, good, bad, late, steps=[switch(kind("light", name="bad"), action="turn_off")])
        core.reports, core.home.REPORT_SECONDS = {
            "light.example_bad": None, "light.example_late": None}, 0.25
        model = Model(night_, change(([good, late], "turn_off", None), call_id="call-2"),
                      answer=lambda items, number: [AppError("It stopped.")] if failing
                      else [told(items)])
        running, said = listened(model, tools)
        if failing:
            with pytest.raises(AppError, match="Not confirmed: Example bad, Example late."):
                await running
        else:
            await running
            assert said[-1] == "Example bad sent on; Example late sent on."
        core.home.stop()

    asyncio.run(scenario())


def test_a_change_that_is_refused_does_not_stop_the_next(tmp_path):
    async def scenario():
        desk, blind = lamp("on", "desk"), shade("open", 100)
        core, _, tools, night_ = await at_home(tmp_path, desk, blind, steps=[
            switch(kind("light"), action="turn_off")])
        tools.write_gate = asyncio.Event()
        model = Model(night_, change(([blind], "close", None), call_id="call-2"))
        running, said = listened(model, tools, debug=True)
        await wait_for(lambda: said)
        tools.store.save_control_permission("light", "", "block")
        tools.write_gate.set()
        await running
        assert said[-1] == "Home control permissions changed. Ask for the action again."
        assert [service for _, service, _ in core.sent] == ["close_cover"]
        core.home.stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("pause", [[], [60]])  # The reply waits for the devices, or goes on.
def test_words_that_go_on_drop_both_changes(tmp_path, pause):
    async def scenario():
        desk = lamp("on", "desk")
        core, book, tools, night_ = await at_home(tmp_path, desk, steps=[
            switch(kind("light"), action="turn_off")])
        tools.write_gate = asyncio.Event()
        model = Model(night_, change(([desk], "turn_off", None), call_id="call-2"),
                      answer=lambda items, number: ["Good night.", *pause])
        running, said = listened(model, tools)
        await wait_for(lambda: said)
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        tools.write_gate.set()  # Nothing waits for that any more.
        await asyncio.sleep(0.01)
        assert not core.sent and book.words()
        assert book.get(book.words()[0]["id"])["fired"] == 0
        core.home.stop()

    asyncio.run(scenario())
