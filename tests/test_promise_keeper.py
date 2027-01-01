"""Keeping promises: when a moment has come and when it only looks so, and what is done then."""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from bratan_ai import promise_keeper, promises, prompts
from bratan_ai.assistant import HomeTools
from bratan_ai.consent import ConsentEvaluator
from bratan_ai.errors import AppError
from bratan_ai.journal import HOUSEHOLD
from bratan_ai.promise_keeper import DAY, HOUR, PromiseKeeper, leaves_place
from bratan_ai.provider import DebugFrame, ModelResult
from bratan_ai.reminders import MAX_SLEEP
from bratan_ai.store import SPENDING
from bratan_ai.tools import WRITE_TOOLS
from promise_home import (
    ALEX,
    KIM,
    SPEAKER,
    Home,
    Problem,
    after,
    agent,
    ask,
    books,
    device,
    handle,
    heard,
    is_,
    kind,
    moment,
    number,
    promise,
    switch,
    tell,
    translated,
    when,
)
from test_consent import Judge

DOOR, WINDOW = "binary_sensor.example_door", "binary_sensor.example_window"
LAMP, PLUG, OVEN = "light.example_lamp", "switch.example_plug", "sensor.example_oven"
ALEX_ID, BELL = "person.alex", "event.example_bell"
EVERY_DAY = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
OPEN = is_(DOOR, "on")


def house(**fields) -> Home:
    place = Home(device(DOOR), device(WINDOW), device(LAMP), device(PLUG),
                 device(OVEN, "20", unit="°C"), device(ALEX_ID, "home"),
                 device("person.kim", "home"), device("zone.home", "2"),
                 device(BELL, "2026-12-28T10:00:00"), **fields)
    place.answers = translated("on", "off", "home", "not_home")
    place.facts["sun"] = True
    return place


class World:
    """A keeper at work, in a home and at a time that a test changes."""

    def __init__(self, tmp_path, place=None):
        self.home, self.looks = place or house(), 0
        self.defects = 0  # How many errors a test expects that the keeper only logs.
        self.app = books(tmp_path, self.home)
        self.book, self.keeper = self.app.promises, None

    @asynccontextmanager
    async def running(self):
        """From here on promises are kept, until Bratan stops."""
        self.keeper = keeper = PromiseKeeper(self.app)
        keeper.SETTLE = keeper.RECONNECT = keeper.RETRY_SECONDS = 0
        self.book.on_change, look = keeper.poke, keeper.look

        async def counted():
            self.looks += 1
            return await look()

        keeper.look = counted
        task = asyncio.create_task(keeper.run())
        try:
            await self.settle()
            yield self
        finally:
            task.cancel()
            await keeper.close()
            self.book.on_change = None

    async def settle(self, *, steps=True):
        """Until everything that has happened is heard, and what it leads to is done."""
        quiet = 0
        while quiet < 10:
            before = self.looks
            await asyncio.sleep(0)
            busy = (self.looks != before or steps and self.keeper.tasks
                    or self.keeper.inbox.qsize()
                    or any(socket.messages.qsize() for socket in self.home.sockets))
            quiet = 0 if busy else quiet + 1

    async def show(self, entity_id, state, **fields):
        self.home.show(entity_id, state, **fields)
        await self.settle()

    async def later(self, seconds):
        self.home.ahead += seconds
        self.keeper.inbox.put_nowait((None, None))  # As when the keeper wakes by itself.
        await self.settle()

    async def promise(self, *steps, user="user-alex", speaker=None, language=None, judge=None,
                      **fields) -> str:
        tools = agent(self.app, user, speaker_entity=speaker, language=language)
        tools.consent = judge and ConsentEvaluator(judge, user, "Look for me.")
        answer = await tools.run("create_promise", promise(*steps, **fields))
        assert answer["status"] == "scheduled", answer
        if self.keeper is not None:
            await self.settle()
        return answer["promise"]["id"]

    def get(self, identifier) -> dict:
        row = self.book.get(identifier)
        return {**row, "outcome": json.loads(row["outcome"] or "null")}

    def value(self, identifier) -> dict:
        return json.loads(self.book.get(identifier)["value"])

    @property
    def said(self) -> list[tuple]:
        """What went to someone: the words, and the person or the speaker."""
        with self.app.store.connect() as db:
            return [(row["text"], row["speaker"] or row["person"])
                    for row in db.execute("SELECT * FROM reminder ORDER BY rowid")]


@pytest.fixture
def world(tmp_path, monkeypatch, caplog):
    worlds = []

    def build(place=None):
        worlds.append(made := World(tmp_path, place))

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime.fromtimestamp(made.home.now(), tz)

        for module in (promise_keeper, promises):
            monkeypatch.setattr(module, "datetime", Clock)
        monkeypatch.setattr(promises, "utcnow", lambda: Clock.now(UTC).isoformat())
        monkeypatch.setattr(promise_keeper, "time", SimpleNamespace(time=made.home.now))
        return made

    yield build
    logged = [record.exc_info[1] for record in caplog.get_records("call") if record.exc_info]
    assert len(logged) == sum(made.defects for made in worlds), logged


def keeps(scenario):
    asyncio.run(asyncio.wait_for(scenario, 100))  # Only what hangs takes that long.


# Moments.


def test_a_promise_for_a_time_is_kept_once(world):
    async def scenario():
        w = world()
        async with w.running():
            kept = await w.promise(switch(LAMP), tell("The lamp is on"), at=after(20))
            await w.later(19 * 60)
            assert w.home.changes == [] and w.get(kept)["status"] == "waiting"
            await w.later(61)
            assert w.home.changes == [(LAMP, "on")]
            assert w.said == [("The lamp is on", ALEX_ID)]
            row = w.get(kept)
            assert (row["status"], row["fired"], row["outcome"]) == ("done", 1, {})
            await w.later(DAY)
            assert len(w.said) == 1

    keeps(scenario())


def test_the_keeper_sleeps_until_something_is_due(world):
    async def scenario():
        w = world()
        async with w.running():
            assert await w.keeper.look() == pytest.approx(MAX_SLEEP, abs=3)
            await w.promise(at=after(2, "hours"))
            assert await w.keeper.look() == pytest.approx(MAX_SLEEP, abs=3)
            await w.promise(at=after(40, "seconds"))
            assert await w.keeper.look() == pytest.approx(40, abs=3)
            await w.promise(becomes_true=OPEN, lasting={"amount": 20, "unit": "seconds"})
            await w.show(DOOR, "on")
            assert await w.keeper.look() == pytest.approx(20, abs=3)

    keeps(scenario())


def test_little_is_stored_while_nothing_happens(world):
    async def scenario():
        w = world()
        async with w.running():
            kept = await w.promise(becomes_true=number(OVEN, above=200), repeat=True)
            await w.later(MAX_SLEEP)
            before = w.get(kept)
            for degrees in ("21", "22"):
                await w.show(OVEN, degrees)
                await w.later(10)
            assert w.get(kept) == before
            await w.later(MAX_SLEEP)
            assert w.get(kept) == {**before, "seen": w.get(kept)["seen"]} != before
            await w.later(2 * DAY)  # The oven is there, though it has nothing new to tell.
            assert w.said == []

    keeps(scenario())


def test_a_promise_repeats_on_its_days_until_its_end(world):
    async def scenario():
        w = world()
        async with w.running():
            kept = await w.promise(switch(LAMP), at=when(time="07:30"), weekdays=EVERY_DAY)
            last = await w.promise(switch(PLUG), at=when(time="07:30"), weekdays=EVERY_DAY,
                                   until=after(49, "hours"))
            for times in (1, 2, 3):
                due = datetime.fromisoformat(w.get(kept)["due"]).timestamp()
                await w.later(due - w.home.now() + 1)
                row = w.get(kept)
                assert (row["status"], row["fired"]) == ("waiting", times)
                assert datetime.fromisoformat(row["due"]).timestamp() - due == DAY
            assert w.home.changes.count((LAMP, "on")) == 3
            assert w.home.changes.count((PLUG, "on")) in (2, 3)  # By the time of day it is now.
            assert (w.get(last)["status"], w.get(last)["due"]) == ("done", None)

            door = await w.promise(becomes_true=OPEN, until=after(1, "hours"))
            await w.later(HOUR + 1)
            await w.show(DOOR, "on")
            assert w.get(door)["status"] == "expired" and w.said == []

    keeps(scenario())


def test_only_words_still_count_an_hour_after_their_moment(world):
    async def scenario():
        w = world()
        kept = await w.promise(switch(LAMP), tell("Take the bread out"), at=after(1),
                               only_if=is_(DOOR, "on"), summary="Bake the bread")
        w.home.ahead = 2 * HOUR
        async with w.running():
            assert w.home.changes == []
            assert w.said == [("Take the bread out", ALEX_ID), ("⚠️ Bake the bread", ALEX_ID)]
            row = w.get(kept)
            assert row["status"] == "failed"
            assert row["outcome"] == {
                "problems": [{"step": "control_home", "reason": "too_late"}]}

    keeps(scenario())


def test_a_condition_is_kept_when_it_turns_true(world):
    async def scenario():
        w = world()
        async with w.running():
            await w.promise(at=after(1, "weeks"))
            assert w.home.opened == 0  # Nothing waits for the home yet.
            once = await w.promise(switch(LAMP), becomes_true=OPEN)
            always = await w.promise(tell("The door is open"), becomes_true=OPEN, repeat=True,
                                     until=after(1, "days"))
            assert len(w.home.sockets) == 1
            for times in (1, 2):
                await w.show(DOOR, "on")
                assert w.home.changes == [(LAMP, "on")]
                assert len(w.said) == times and w.get(always)["fired"] == times
                await w.later(HOUR)
                assert len(w.said) == times  # It is still open, not again.
                await w.show(DOOR, "off")
            assert w.get(once)["status"] == "done"
            assert list(w.keeper.connection.watches) == [always]
            [socket] = w.home.sockets
            assert len(socket.conditions) == len(socket.devices) == 1
            w.book.cancel(always)
            await w.settle()
            assert w.home.sockets == [] and w.keeper.connection is None

    keeps(scenario())


@pytest.mark.parametrize(("condition", "events", "kept"), [
    # A device that goes away and comes back as it was has not changed.
    (OPEN, [("on", 0), ("unavailable", HOUR), ("on", 0)], 1),
    (is_(DOOR, "off"), [("unavailable", 5 * HOUR), ("off", 0)], 0),
    # One that comes back changed has.
    (OPEN, [("unavailable", 60), ("on", 0)], 1),
    # That it is away can be what is waited for.
    (is_(DOOR, "unavailable"), [("unavailable", 0), ("off", 0), ("unavailable", 0)], 2),
    # Unknown is believed only after a while.
    (is_(DOOR, "off"), [("on", 5), ("unknown", 5), ("on", 5)], 0),
    ({"not": [OPEN]}, [("on", 5), ("unknown", 170), ("on", 5)], 0),
    ({"not": [OPEN]}, [("on", 5), ("unknown", 200), ("on", 5)], 1),
])
def test_what_a_device_does_not_tell_does_not_count(world, condition, events, kept):
    async def scenario():
        w = world()
        async with w.running():
            await w.promise(becomes_true=condition, repeat=True)
            for state, seconds in events:
                await w.show(DOOR, state)
                await w.later(seconds)
            assert len(w.said) == kept

    keeps(scenario())


@pytest.mark.parametrize(("events", "kept"), [
    ([("205", 0), ("unavailable", 5 * HOUR), ("205", 0)], 1),
    ([("205", 0), ("unavailable", 5 * HOUR), ("195", 200), ("unavailable", 60), ("205", 0)], 2),
    ([("unavailable", 5 * HOUR), ("205", 0)], 1), ([("unavailable", 5 * HOUR), ("195", 0)], 0),
])
def test_a_number_is_what_it_was_until_it_is_told_again(world, events, kept):
    async def scenario():
        w = world()
        async with w.running():
            for condition in (number(OVEN, above=200), {"not": [number(OVEN, below=200.1)]}):
                await w.promise(becomes_true=condition, repeat=True)
            for degrees, seconds in events:
                await w.show(OVEN, degrees)
                await w.later(seconds)
            assert len(w.said) == 2 * kept

    keeps(scenario())


def test_a_television_that_is_away_while_it_is_off(world):
    async def scenario():
        w = world()
        w.home.show(PLUG, "unavailable")
        w.home.answers["history/history_during_period"] = {
            PLUG: [{"s": "on"}, {"s": "off"}, {"s": "unavailable"}]}
        async with w.running():
            await w.promise(tell("Off"), becomes_true=is_(PLUG, "off"), repeat=True)
            await w.promise(tell("On"), becomes_true=is_(PLUG, "on"), repeat=True)
            for state in ("off", "unavailable", "off", "unavailable"):
                await w.show(PLUG, state)
            assert w.said == []
            for state in ("on", "off", "unavailable", "on"):
                await w.show(PLUG, state)
            assert w.said == [("On", ALEX_ID), ("Off", ALEX_ID), ("On", ALEX_ID)]

    keeps(scenario())


def test_a_phone_has_left_only_once_it_stays_away(world):
    async def scenario():
        w = world()
        async with w.running():
            await w.promise(tell("Gone"), becomes_true=is_(ALEX_ID, "not_home"), repeat=True)
            await w.promise(tell("Back"), becomes_true=is_(ALEX_ID, "home"), repeat=True)
            await w.show(ALEX_ID, "not_home")
            await w.later(120)
            await w.show(ALEX_ID, "home")
            await w.later(HOUR)
            assert w.said == []  # The phone had lost the Wi-Fi for a moment.
            await w.show(ALEX_ID, "not_home")
            await w.later(181)
            assert w.said == [("Gone", ALEX_ID)]
            await w.show(ALEX_ID, "home")  # Whoever arrives is not kept waiting.
            assert w.said == [("Gone", ALEX_ID), ("Back", ALEX_ID)]

    keeps(scenario())


@pytest.mark.parametrize(("entity_id", "before", "state", "leaves"), [
    ("person.alex", "home", "not_home", True), ("person.alex", None, "not_home", True),
    ("person.alex", "not_home", "home", False), ("person.alex", "not_home", "Work", False),
    ("person.alex", "Work", "Gym", True), ("person.alex", None, "Work", False),
    ("person.alex", "Work", "home", False), ("person.alex", "Work", "Work", False),
    ("person.alex", "unavailable", "Work", False), ("light.example_lamp", "on", "off", False),
    ("zone.home", "2", "1", True), ("zone.home", "1", "2", False), ("zone.home", None, "0", True),
    ("zone.home", "unavailable", "0", False),
])
def test_who_leaves_a_place(entity_id, before, state, leaves):
    assert leaves_place(entity_id, before, state) == leaves


def test_one_device_that_is_away_holds_up_the_others_for_an_hour_at_most(world):
    async def scenario():
        w = world()
        async with w.running():
            template = {"condition": "template", "value_template":
                        f"{{{{ {handle(DOOR)} or {handle(WINDOW)} }}}}"}
            w.home.facts["template"] = False
            await w.promise(tell("One template"), becomes_true=template)
            await w.promise(tell("Two parts"), becomes_true={"or": [OPEN, is_(WINDOW, "on")]})
            await w.show(WINDOW, "unavailable")
            w.home.show(DOOR, "on")
            w.home.turn("template", True)
            await w.settle()
            assert w.said == [("Two parts", ALEX_ID)]
            await w.later(HOUR + 1)
            assert w.said == [("Two parts", ALEX_ID), ("One template", ALEX_ID)]

    keeps(scenario())


def test_each_of_several_devices_counts(world):
    async def scenario():
        w = world()
        either = {"or": [OPEN, is_(WINDOW, "on")]}
        w.home.show(WINDOW, "on")
        async with w.running():
            once = await w.promise(tell("One of them"), becomes_true=either)
            always = await w.promise(tell("Another one"), becomes_true=either, repeat=True)
            lasting = await w.promise(tell("For long"), becomes_true=either, repeat=True,
                                      lasting={"amount": 10, "unit": "minutes"})
            whole = await w.promise(tell("The first"), repeat=True, becomes_true={
                "or": [OPEN, {"condition": "sun", "after": "sunset", "before": "sunrise"}]})
            await w.later(300)
            await w.show(DOOR, "on")  # The window has been open all along.
            assert sorted(w.said) == [("Another one", ALEX_ID), ("One of them", ALEX_ID)]
            await w.later(301)
            assert w.get(lasting)["fired"] == 1  # The window's ten minutes.
            await w.later(300)
            assert w.get(lasting)["fired"] == 2  # And those of the door.
            await w.show(WINDOW, "off")
            await w.show(WINDOW, "on")
            assert (w.get(once)["fired"], w.get(always)["fired"]) == (1, 2)
            # Two signs of one thing: it was so already when the second one came.
            assert w.get(whole)["fired"] == 0

    keeps(scenario())


def test_one_of_several_devices_may_be_gone(world):
    async def scenario():
        w = world()
        async with w.running():
            await w.promise(becomes_true={"or": [OPEN, is_(WINDOW, "on")]}, repeat=True,
                            summary="Watch both")
            await w.show(WINDOW, None)
            w.home.hang_up()
            await w.settle()
            await w.show(DOOR, "on")
            assert len(w.said) == 1
            for _ in range(5):
                await w.later(HOUR / 4 + 10)
            assert w.said[1:] == [("⚠️ Watch both", ALEX_ID)]
            await w.show(DOOR, "off")
            await w.show(DOOR, "on")
            assert len(w.said) == 3

    keeps(scenario())


@pytest.mark.parametrize("gone", ["unavailable", None])
def test_a_template_is_not_believed_while_its_device_is_away(world, gone):
    async def scenario():
        w = world()

        def show(state):
            w.home.facts["template"] = state != "off"
            w.home.show(DOOR, state)

        w.home.facts["template"] = False
        async with w.running():
            await w.promise(becomes_true={
                "condition": "template", "value_template":
                f"{{{{ not is_state('{handle(DOOR)}', 'off') }}}}"})
            show(gone)
            await w.later(HOUR)
            show("off")
            await w.settle()
            for state in (gone, "off"):  # Both come before the keeper looks.
                show(state)
            await w.settle()
            assert w.said == []
            show("on")
            await w.settle()
            assert len(w.said) == 1

    keeps(scenario())


def test_a_condition_without_devices_asks_for_none(world):
    async def scenario():
        w = world()
        w.home.facts["sun"] = False
        async with w.running():
            await w.promise(becomes_true={"condition": "sun", "after": "sunset"})
            w.home.turn("sun", True)
            await w.settle()
            assert len(w.said) == 1
            # An empty list of them would mean all.
            assert "subscribe_entities" not in {command["type"] for command in w.home.asked}
            assert w.home.sockets == []  # Nothing waits any more.

    keeps(scenario())


def test_a_number_around_its_threshold_counts_once(world):
    async def scenario():
        w = world()
        async with w.running():
            await w.promise(becomes_true=number(OVEN, above=200), repeat=True)
            for degrees, seconds in (("201", 30), ("199", 30), ("202", 30), ("198", 170),
                                     ("201", 1), ("199", 1)):
                await w.show(OVEN, degrees)
                await w.later(seconds)
            assert len(w.said) == 1
            await w.later(180)  # It has cooled down.
            await w.show(OVEN, "201")
            assert len(w.said) == 2
            # An unknown number is in doubt, and so is its way back.
            for seconds, times in ((170, 2), (190, 3)):
                for _ in range(2):  # It is told again, as with another attribute.
                    await w.show(OVEN, "unknown")
                    await w.later(seconds)
                await w.show(OVEN, "205")
                assert len(w.said) == times

    keeps(scenario())


@pytest.mark.parametrize(("degrees", "kept"), [
    (["24.8", "25.2"], 1), (["24.8", "25", "25.2"], 1), (["24.8", "24.9", "24.8"], 0),
    (["26", 200, "24"], 2),  # From either side.
    (["25.1", 30, "24.9", 30, "25.1"], 1),  # Around it, as for any threshold.
    (["24.8", "unavailable", 60, "unknown", "25.2"], 1),
])
def test_a_number_can_pass_a_narrow_range_at_once(world, degrees, kept):
    async def scenario():
        w = world()
        exactly = number(OVEN, above=24.9, below=25.1)
        w.home.show(OVEN, "20")
        async with w.running():
            await w.promise(tell("25"), becomes_true=exactly, repeat=True)
            await w.promise(tell("Lasting"), becomes_true=exactly, repeat=True,
                            lasting={"amount": 1, "unit": "seconds"})
            await w.promise(tell("And open"), becomes_true={"and": [exactly, OPEN]}, repeat=True)
            for step in degrees:
                await (w.later(step) if isinstance(step, int) else w.show(OVEN, step))
            assert w.said == [("25", ALEX_ID)] * kept

    keeps(scenario())


def test_the_number_can_be_an_attribute(world):
    async def scenario():
        w = world()
        w.home.attributes[LAMP] = {"brightness": 80}
        async with w.running():
            await w.promise(becomes_true=number(LAMP, attribute="brightness", above=99, below=101))
            for brightness, times in ((90, 0), (None, 0), (110, 1)):
                w.home.attributes[LAMP] = {"brightness": brightness}
                await w.show(LAMP, "on")
                assert len(w.said) == times

    keeps(scenario())


def test_a_condition_that_has_to_last(world):
    async def scenario():
        w = world()
        async with w.running():
            kept = await w.promise(becomes_true=OPEN, lasting={"amount": 5, "unit": "minutes"},
                                   repeat=True)
            await w.show(DOOR, "on")
            await w.later(200)
            await w.show(DOOR, "off")
            assert w.value(kept)["since"] == [None]
            await w.show(DOOR, "on")
            await w.later(299)
            assert w.said == []
            await w.later(2)
            assert len(w.said) == 1
            await w.later(HOUR)
            assert len(w.said) == 1

    keeps(scenario())


def test_a_number_that_has_to_last_starts_again_after_a_dip(world):
    async def scenario():
        w = world()
        async with w.running():
            await w.promise(becomes_true=number(OVEN, above=200),
                            lasting={"amount": 5, "unit": "minutes"})
            for degrees, seconds in (("201", 200), ("199", 5), ("201", 299)):
                await w.show(OVEN, degrees)
                await w.later(seconds)
            assert w.said == []
            await w.later(2)
            assert len(w.said) == 1

    keeps(scenario())


def test_what_was_true_for_a_moment_counts_unless_it_has_to_last(world):
    async def scenario():
        w = world()
        async with w.running():
            await w.promise(tell("Moment"), becomes_true=OPEN, repeat=True)
            await w.promise(tell("Lasting"), becomes_true=OPEN, repeat=True,
                            lasting={"amount": 1, "unit": "seconds"})
            for _ in range(2):  # Both states come before the keeper looks.
                w.home.show(DOOR, "on")
                w.home.show(DOOR, "off")
                await w.settle()
            assert w.said == [("Moment", ALEX_ID)] * 2
            w.home.attributes[DOOR] = {"battery": 5}
            await w.show(DOOR, "off")  # Something else of the door has changed.
            assert w.said == [("Moment", ALEX_ID)] * 2

    keeps(scenario())


def test_a_change_during_a_restart_is_noticed(world):
    async def scenario():
        w = world()
        async with w.running():
            kept = await w.promise(switch(LAMP), tell("Open"), becomes_true=OPEN, repeat=True)
            lasting = await w.promise(becomes_true=is_(WINDOW, "on"),
                                      lasting={"amount": 10, "unit": "minutes"})
            await w.show(WINDOW, "on")
            await w.later(300)
        w.home.show(DOOR, "on")
        w.home.ahead += 60
        async with w.running():
            assert w.home.changes == [(LAMP, "on")]
            assert w.get(kept)["fired"] == 1 and w.get(lasting)["fired"] == 0
            await w.later(241)  # Ten minutes with those before the restart.
            assert w.get(lasting)["fired"] == 1

    keeps(scenario())


def test_a_device_that_is_away_after_a_restart_is_believed_as_before(world):
    async def scenario():
        w = world()
        async with w.running():
            await w.promise(becomes_true={"and": [OPEN, is_(WINDOW, "on")]})
            await w.show(DOOR, "on")
        w.home.show(DOOR, "unavailable")
        async with w.running():
            assert w.said == []
            await w.show(WINDOW, "on")
            assert len(w.said) == 1

    keeps(scenario())


def test_what_changed_while_nobody_looked_for_long_is_only_told(world):
    async def scenario():
        w = world()
        kept = await w.promise(switch(LAMP), tell("Open"), becomes_true=OPEN, repeat=True)
        lasting = await w.promise(switch(PLUG), becomes_true=is_(WINDOW, "on"),
                                  lasting={"amount": 10, "unit": "minutes"})
        w.book.save(lasting, value=json.dumps(
            {"held": [True], "was": [True], "since": [moment(w.home.start)]}))
        w.home.show(WINDOW, "on")
        w.home.show(DOOR, "on")
        w.home.ahead = 3 * HOUR
        async with w.running():
            assert w.home.changes == [] and w.said[0] == ("Open", ALEX_ID)
            assert w.get(kept)["outcome"]["problems"][0]["reason"] == "too_late"
            assert w.get(lasting)["fired"] == 0  # It counts from when it is known again.
            await w.show(DOOR, "off")
            await w.show(DOOR, "on")
            assert w.home.changes == [(LAMP, "on")]
            await w.later(601)
            assert w.home.changes == [(LAMP, "on"), (PLUG, "on")]

    keeps(scenario())


@pytest.mark.parametrize(("condition", "before", "hours", "after", "done"), [
    ({"not": [OPEN]}, [(DOOR, "on")], 0, [(DOOR, "off")], True),
    ({"and": [OPEN, is_(WINDOW, "off")]}, [], 0, [(DOOR, "on")], True),
    (OPEN, [], 0, [(DOOR, "on"), (DOOR, "off")], True),  # For a moment.
    # The door was opened meanwhile, and the window may have been.
    ({"and": [OPEN, is_(WINDOW, "on")]}, [(DOOR, "on"), (WINDOW, "unavailable")], 0,
     [(WINDOW, "on")], False),
    # A device that is away while it is off, such as a television.
    (OPEN, [(DOOR, "unavailable")], 2, [(DOOR, "on")], True),
])
def test_what_changes_once_somebody_looks_again_is_done(world, condition, before, hours, after,
                                                        done):
    async def scenario():
        w = world()
        if done:  # As it was when the promise was made.
            for change in before:
                w.home.show(*change)
        kept = await w.promise(switch(LAMP), becomes_true=condition)
        for change in before:
            w.home.show(*change)
        w.home.ahead = 3 * HOUR
        async with w.running():
            await w.later(hours * HOUR)
            assert w.get(kept)["fired"] == 0
            for change in after:
                w.home.show(*change)
            await w.settle()
            assert w.get(kept)["fired"] == 1
            assert w.home.changes == [(LAMP, "on")] * done

    keeps(scenario())


def test_an_event_comes_from_a_trigger(world):
    async def scenario():
        w = world()
        ring = {"trigger": "state", "entity_id": handle(BELL)}
        gone = {"trigger": "state", "entity_id": handle(PLUG), "from": "on", "to": "unavailable"}
        async with w.running():
            await w.promise(tell("Ding"), event=ring, repeat=True)
            await w.promise(tell("The plug is gone"), event=gone, repeat=True)
            [socket] = w.home.sockets
            assert len(socket.triggers) == 2 and not socket.devices
            await w.show(BELL, "2026-12-28T10:00:01")
            assert w.said == [("Ding", ALEX_ID)]
            await w.show(BELL, "unavailable")
            await w.show(BELL, "2026-12-28T10:00:01")
            assert len(w.said) == 1  # It came back, nobody rang.
            await w.show(PLUG, "unavailable")
            assert w.said[-1] == ("The plug is gone", ALEX_ID)

    keeps(scenario())


@pytest.mark.parametrize(("entity_id", "state_class", "states", "kept"), [
    (OVEN, "total", ["21", "22"], 2), (OVEN, "total", ["21", None, "21", "22"], 2),
    (OVEN, "total_increasing", ["21", "0", "1"], 2),  # A new day's count begins.
    (OVEN, "total", ["21", "0.0", "1"], 2),
    (OVEN, "measurement", ["21", "0", "1"], 3),
    (OVEN, "total", ["unknown", "20", "unavailable", "20"], 0),
    (BELL, None, ["unknown", "2026-12-28T10:00:02"], 1),  # The first press of a new button.
])
def test_any_change_of_a_value_is_an_event(world, entity_id, state_class, states, kept):
    async def scenario():
        w = world()
        w.home.attributes[entity_id] = {"state_class": state_class}
        async with w.running():
            await w.promise(event={"trigger": "state", "entity_id": handle(entity_id)}, repeat=True)
            for state in states:
                await w.show(entity_id, state)
            assert len(w.said) == kept

    keeps(scenario())


def test_an_event_may_tell_of_no_state(world):
    """As the start of a calendar event."""
    async def scenario():
        w = world()
        w.home.show("calendar.example_family", "off")
        async with w.running():
            await w.promise(event={"trigger": "calendar", "event": "start",
                                   "entity_id": handle("calendar.example_family")})
            [socket] = w.home.sockets
            [number] = socket.triggers
            socket.put(number, "event", event={"variables": {"trigger": {
                "platform": "calendar", "event": "start"}}})
            await w.settle()
            assert len(w.said) == 1

    keeps(scenario())


def test_a_count_may_be_awaited_at_zero(world):
    async def scenario():
        w = world()
        w.home.attributes[OVEN] = {"state_class": "total"}
        w.home.show(OVEN, "1")
        async with w.running():
            await w.promise(event={"trigger": "state", "entity_id": handle(OVEN), "from": "1",
                                   "to": "0"})
            await w.show(OVEN, "0")
            assert len(w.said) == 1

    keeps(scenario())


# Home Assistant and its devices, when something is wrong with them.


def test_the_connection_is_opened_again(world, caplog):
    async def scenario():
        w = world()
        w.defects, w.home.states = 1, ["STARTING", "RUNNING"]
        async with w.running():
            await w.promise(becomes_true=OPEN, repeat=True)
            [first] = w.home.sockets
            for error in (None, AppError("Home Assistant hung up."), ValueError("a defect")):
                w.home.hang_up(error)
                await w.settle()
            w.home.away = True
            w.home.hang_up()
            await w.settle()
            assert w.keeper.connection is None
            w.home.away = False
            await w.settle()
            [last] = w.home.sockets
            assert last is not first
            last.put(99, "event", event={"result": True})  # Of a subscription that has ended.
            await w.show(DOOR, "on")
            assert len(w.said) == 1

    keeps(scenario())
    assert "promises lost their connection" in caplog.text


def test_the_keeper_goes_on_after_any_error(world, monkeypatch, caplog):
    async def scenario():
        w = world()
        failures = [AppError("Home Assistant is unavailable."), RuntimeError("a defect")]
        w.defects, due = 1, w.book.due

        def failing(now):
            if failures:
                raise failures.pop(0)
            return due(now)

        monkeypatch.setattr(w.book, "due", failing)
        kept = await w.promise(at=after(1))
        w.home.ahead = 61
        async with w.running():
            assert w.get(kept)["status"] == "done"

    keeps(scenario())
    assert "promises unavailable error=AppError" in caplog.text
    assert "promises could not be looked at" in caplog.text


def test_watching_is_tried_again_at_once(world):
    async def scenario():
        w = world()
        await w.promise(becomes_true=OPEN)
        catalog, failures = w.home.catalog, [AppError("Home Assistant is unavailable.")]

        async def failing():
            if failures:
                raise failures.pop()
            return await catalog()

        w.home.catalog = failing
        async with w.running():
            await w.show(DOOR, "on")
            assert len(w.said) == 1

    keeps(scenario())


def test_a_device_that_the_catalog_learns_of_late_is_watched_at_once(world):
    """As at the end of Home Assistant's start."""
    async def scenario():
        w = world()
        await w.promise(becomes_true=OPEN)
        catalog = w.home.catalog
        w.home.refreshed.clear()

        async def late():
            return await catalog() if any(w.home.refreshed) else []

        w.home.catalog = late
        async with w.running():
            await w.show(DOOR, "on")
            assert len(w.said) == 1
            assert w.home.refreshed.count(True) == 1

    keeps(scenario())


def test_what_cannot_come_true_is_told_once(world):
    async def scenario():
        w = world()
        w.home.facts["template"] = False
        async with w.running():
            gone = await w.promise(becomes_true=is_(PLUG, "on"), summary="Watch the plug")
            refused = await w.promise(becomes_true={
                "condition": "template", "value_template": "{{ x }}"}, summary="Watch the sky")
            away = await w.promise(becomes_true=OPEN, summary="Watch the door")
            await w.show(PLUG, None)
            await w.show(DOOR, "unavailable")
            w.home.facts["template"] = Problem("invalid_format", "no such filter")
            w.home.hang_up()
            await w.settle()
            for _ in range(5):
                await w.later(HOUR / 4 + 10)
            assert sorted(w.said) == [
                ("⚠️ Watch the plug", ALEX_ID), ("⚠️ Watch the sky", ALEX_ID)]
            assert w.get(gone)["outcome"] == {"problems": [
                {"step": "condition", "reason": "refused", "devices": []}]}
            await w.later(DAY)
            await w.later(HOUR)
            assert w.said[2:] == [("⚠️ Watch the door (Door)", ALEX_ID)]
            assert {w.get(kept)["status"] for kept in (gone, refused, away)} == {"waiting"}
            w.home.facts["template"] = False
            await w.show(DOOR, "off")
            for _ in range(2):  # What is right again is watched again.
                await w.later(HOUR)
            assert w.keeper.broken.keys() == {gone}
            w.home.turn("template", True)
            await w.show(DOOR, "on")
            assert w.get(refused)["fired"] == w.get(away)["fired"] == 1

    keeps(scenario())


@pytest.mark.parametrize(("hours_away", "news"), [
    ([5, 0.5], True), ([5, 2], False), ([0.9, 0.9, 0.9], True), ([], True)])
def test_a_device_that_is_often_away_is_no_news(world, hours_away, news):
    rows, moment = [{"s": "on", "lu": 0}], 0
    for hours in hours_away:
        rows += [{"s": "unavailable", "lu": moment + 60},
                 {"s": "unavailable", "lu": moment + 60 + hours * HOUR / 2},
                 {"s": "off", "lu": (moment := moment + 60 + hours * HOUR)}]

    async def scenario():
        w = world()
        w.home.answers["history/history_during_period"] = {
            DOOR: rows + [{"s": "unavailable", "lu": moment + 60}]}
        async with w.running():
            kept = await w.promise(becomes_true=OPEN, summary="Watch the door")
            await w.show(DOOR, "unavailable")
            await w.later(DAY + 1)
            assert w.said == [("⚠️ Watch the door (Door)", ALEX_ID)] * news
            assert w.get(kept)["outcome"]["problems"][0]["devices"] == ["Door"]

    keeps(scenario())


def test_promises_that_undo_each_other_rest(world):
    async def scenario():
        w = world()
        async with w.running():
            kept = await w.promise(switch(LAMP), becomes_true=OPEN, repeat=True,
                                   summary="Follow the door")
            for _ in range(25):
                await w.show(DOOR, "on")
                await w.show(DOOR, "off")
            assert w.get(kept)["fired"] == 20
            assert w.said == [("⚠️ Follow the door", ALEX_ID)]
            await w.later(HOUR)
            await w.show(DOOR, "on")
            assert w.get(kept)["fired"] == 21

    keeps(scenario())


def test_a_request_is_not_answered_all_day_long(world):
    async def scenario():
        w = world()
        w.app.provider = Model(*["Rain."] * 26)
        later = {"tool": "create_promise", "arguments": promise(ask(), at=after(1))}
        async with w.running():
            kept = await w.promise(later, becomes_true=OPEN, repeat=True, summary="Watch the door")
            for _ in range(30):
                await w.show(DOOR, "on")
                await w.show(DOOR, "off")
                await w.later(10)
            assert w.get(kept)["fired"] == 24
            for times in (25, 26):  # From then on once an hour.
                await w.later(HOUR)
                for _ in range(2):
                    await w.show(DOOR, "on")
                    await w.show(DOOR, "off")
                assert w.get(kept)["fired"] == times
            await w.later(60)
            assert w.said.count(("Rain.", ALEX_ID)) == 26
            assert w.said.count(("⚠️ Watch the door", ALEX_ID)) == len(w.said) - 26 == 1

    keeps(scenario())


def test_a_request_can_be_answered_every_hour(world):
    async def scenario():
        w = world()
        w.app.provider = Model(*["Rain."] * 30)
        async with w.running():
            kept = await w.promise(ask(), becomes_true=OPEN, repeat=True)
            for times in range(1, 31):
                await w.show(DOOR, "on")
                await w.show(DOOR, "off")
                assert w.get(kept)["fired"] == times
                await w.later(HOUR - 1)

    keeps(scenario())


def test_a_condition_that_comes_true_during_its_steps_waits_for_the_next_time(world):
    async def scenario():
        w = world()
        async with w.running():
            kept = await w.promise(switch(LAMP), becomes_true=OPEN, repeat=True)
            w.home.away = True
            tasks = []
            for state in ("on", "off", "on"):
                w.home.show(DOOR, state)
                await w.settle(steps=False)
                tasks += w.keeper.tasks.values()
            assert w.get(kept)["status"] == "running" and w.home.changes == []
            assert len(tasks) == 3 and len(set(tasks)) == 1  # Its steps are taken once.
            w.home.away, w.home.watching = False, False
            await w.settle()
            assert w.home.changes == [(LAMP, "on")]
            assert all(w.home.refreshed)  # Nothing else keeps the catalog fresh now.
            assert w.value(kept)["was"] == [True]

    keeps(scenario())


# What must also hold.


def test_only_if_is_asked_at_the_moment(world):
    async def scenario():
        w = world()
        async with w.running():
            arrival = await w.promise(switch(LAMP), becomes_true=is_(ALEX_ID, "home"),
                                      only_if={"condition": "sun", "after": "sunset",
                                               "before": "sunrise"})
            timed = await w.promise(switch(PLUG), at=after(5), only_if=is_(WINDOW, "on"))
            w.home.turn("sun", False)
            await w.show(ALEX_ID, "not_home")
            await w.later(300)
            assert w.get(timed)["outcome"] == {"skipped": True}
            assert w.get(timed)["status"] == "done"
            await w.show(ALEX_ID, "home")
            row = w.get(arrival)  # By day it waits for the next arrival.
            assert (row["status"], row["fired"]) == ("waiting", 0)
            assert row["outcome"] == {"skipped": True}
            w.home.turn("sun", True)
            assert w.home.changes == []
            await w.show(ALEX_ID, "not_home")
            await w.later(300)
            await w.show(ALEX_ID, "home")
            assert w.home.changes == [(LAMP, "on")] and w.get(arrival)["status"] == "done"

    keeps(scenario())


@pytest.mark.parametrize(("hours_away", "believed"), [
    ([0.9], True), ([72], False), ([5, 72], False), ([5, 5, 72], True)])
def test_an_only_if_takes_the_last_word_of_a_device_that_is_away(world, hours_away, believed):
    rows, moment = [], time.time() - 100 * HOUR
    for hours in hours_away[:-1]:
        rows += [{"s": "off", "lu": moment}, {"s": "unavailable", "lu": moment + 60}]
        moment += 60 + hours * HOUR
    gone = time.time() - hours_away[-1] * HOUR
    rows += [{"s": "off", "lu": moment}, {"s": "unavailable", "lu": gone},
             {"s": "unknown", "lu": gone + 9}, {"s": "unavailable"}]

    async def scenario():
        w = world()
        w.home.show(PLUG, "unavailable")
        w.home.answers["history/history_during_period"] = {PLUG: rows}
        async with w.running():
            for state in ("off", "on"):
                await w.promise(tell(state), at=after(1), only_if=is_(PLUG, state), summary=state)
                await w.promise(tell("not " + state), at=after(1), summary="not " + state,
                                only_if={"not": [is_(PLUG, state)]})
            await w.later(61)
            assert {text for text, _ in w.said} == ({"not on", "off"} if believed else {
                f"⚠️ {text} (Plug)" for text in ("on", "off", "not on", "not off")})

    keeps(scenario())


def test_an_only_if_can_ask_whether_a_device_is_there(world):
    async def scenario():
        w = world()
        w.home.show(DOOR, "unavailable")
        async with w.running():
            await w.promise(tell("Change its battery"), at=after(1),
                            only_if=is_(DOOR, "unavailable"))
            await w.later(61)
            assert w.said == [("Change its battery", ALEX_ID)]

    keeps(scenario())


def test_an_only_if_does_not_believe_that_a_phone_has_just_left(world):
    async def scenario():
        w = world()
        async with w.running():
            for minutes in (1, 5):
                await w.promise(tell(f"Away at {minutes}"), at=after(minutes), summary="Tell",
                                only_if=is_(ALEX_ID, "not_home"))
            await w.later(30)
            await w.show(ALEX_ID, "not_home")
            await w.later(31)
            assert w.said == [("⚠️ Tell (Alex)", ALEX_ID)]
            await w.later(240)
            assert w.said[1:] == [("Away at 5", ALEX_ID)]

    keeps(scenario())


def test_an_only_if_that_stays_unclear_is_reported(world):
    async def scenario():
        w = world()
        async with w.running():
            for summary in ("Close up", "Go on"):
                await w.promise(switch(LAMP), at=after(1), only_if={"or": [
                    is_(WINDOW, "on"), {"condition": "sun", "after": "sunset",
                                        "before": "sunrise"}]}, summary=summary)
            w.home.turn("sun", False)
            w.home.show(WINDOW, "unavailable")
            await w.later(61)
            assert w.home.changes == []
            assert sorted(w.said) == [
                ("⚠️ Close up (Window)", ALEX_ID), ("⚠️ Go on (Window)", ALEX_ID)]

    keeps(scenario())


def test_an_only_if_that_home_assistant_does_not_take_any_more_is_reported(world):
    async def scenario():
        w = world()
        w.home.facts["template"] = True
        async with w.running():
            await w.promise(switch(LAMP), at=after(1), only_if="{{ x }}", summary="Light up")
            [socket] = w.home.sockets or [None]
            assert socket is None  # Only its moment matters.
            w.home.facts["template"] = Problem("invalid_format", "no such filter")
            await w.later(61)
            assert w.home.changes == [] and w.said == [("⚠️ Light up", ALEX_ID)]

    keeps(scenario())


# Steps.


def test_nobody_is_asked_about_a_rarely_used_device_once_the_moment_has_come(world):
    async def scenario():
        w = world()
        w.home.entities[LAMP] = device(LAMP, area="Study")
        w.home.entities["light.example_desk"] = device("light.example_desk", "on", area="Study")
        w.home.answers["history/history_during_period"] = {LAMP: [{"s": "off"}]}
        async with w.running():
            await w.promise({"tool": "create_promise", "arguments": promise(
                switch(LAMP, action="turn_off"), at=after(5))}, at=after(1))
            await w.later(61)
            assert [row["kind"] for row in w.book.waiting()] == ["time"] and w.said == []

    keeps(scenario())


def test_steps_go_on_where_a_restart_stopped_them(world):
    async def scenario():
        w = world()
        kept = await w.promise(switch(LAMP), switch(PLUG), at=after(1), only_if=OPEN)
        w.book.save(kept, status="running", step=1, last=moment(w.home.start))
        async with w.running():
            assert w.home.changes == [(PLUG, "on")] and w.get(kept)["status"] == "done"

    keeps(scenario())


def test_a_restart_before_the_first_step_forgets_nothing(world):
    async def scenario():
        w = world()
        async with w.running():
            kept = await w.promise(switch(LAMP), switch(PLUG), at=after(1), only_if=OPEN)
            w.home.away, w.home.ahead = True, 61
            w.keeper.inbox.put_nowait((None, None))
            await w.settle(steps=False)
            assert w.get(kept)["status"] == "running"
        w.home.away = False
        async with w.running():
            assert w.home.changes == [] and w.get(kept)["outcome"] == {"skipped": True}

    keeps(scenario())


def test_a_promise_cancelled_during_its_steps_ends_there(world):
    async def scenario():
        w = world()
        async with w.running():
            first = await w.promise(switch(LAMP), switch(PLUG), at=after(1))
            second = await w.promise(switch(PLUG), at=after(1))
            change = w.home.change

            async def cancelling(changes, is_allowed):
                w.book.cancel(first if changes[0][0].id == LAMP else second)
                await change(changes, is_allowed)
                raise AppError("Home Assistant is unavailable.")

            w.home.change = cancelling
            await w.later(61)
            assert sorted(w.home.changes) == [(LAMP, "on"), (PLUG, "on")]
            assert w.get(first)["status"] == w.get(second)["status"] == "cancelled"
            assert w.said == []

    keeps(scenario())


@pytest.mark.parametrize(("outcomes", "tries", "problem"), [
    (["unknown", "verified"], 2, None),
    (["sent", "sent"], 2, None),  # It took the command twice and has nothing to show for it.
    ([AppError("The state changed."), "already_set"], 2, None),
    (["unknown"] * 9, 6, {"reason": "not_done", "devices": ["Lamp"]}),
    ([AppError("It is busy.")] * 9, 6, {"reason": "It is busy."}),
])
def test_a_device_gets_a_few_more_tries(world, outcomes, tries, problem):
    async def scenario():
        w = world()
        w.home.wants[LAMP] = list(outcomes)
        async with w.running():
            kept = await w.promise(switch(LAMP, PLUG), at=after(1), summary="Light up")
            await w.later(61)
            lamps = [entity_id for entity_id, _ in w.home.changes if entity_id == LAMP]
            assert len(lamps) == tries
            if problem is None:
                assert w.get(kept)["status"] == "done" and w.said == []
            else:
                assert w.get(kept)["outcome"] == {
                    "problems": [{"step": "control_home", **problem}]}
                names = " (Lamp)" if "devices" in problem else ""
                assert w.said == [(f"⚠️ Light up{names}", ALEX_ID)]
            if outcomes[0] == "unknown":  # The other one had done it at once.
                assert w.home.changes.count((PLUG, "on")) == 1

    keeps(scenario())


@pytest.mark.parametrize(("action", "recorded", "now", "told"), [
    ("turn_off", ["on", "off", "unavailable"], "unavailable", False),
    ("turn_off", ["off", "on", "unavailable"], "unavailable", True),
    ("turn_off", [], "unavailable", True),
    ("turn_off", ["off"], "on", True),
    ("turn_on", ["off", "on", "unavailable"], "unavailable", True),  # Without power, it is dark.
])
def test_a_television_that_is_away_because_it_is_off_is_off(world, action, recorded, now, told):
    async def scenario():
        w = world()
        w.home.show(PLUG, now)
        w.home.wants[PLUG] = ["blocked"] * 9
        w.home.answers["history/history_during_period"] = {
            PLUG: [{"s": state} for state in recorded]}
        async with w.running():
            await w.promise(switch(PLUG, action=action), at=after(1), summary="At night")
            await w.later(61)
            assert w.said == [("⚠️ At night (Plug)", ALEX_ID)] * told
            assert len(w.home.changes) == (6 if told else 1)

    keeps(scenario())


def test_what_is_not_allowed_any_more_is_not_done(world):
    async def scenario():
        w = world()
        async with w.running():
            blocked = await w.promise(switch(LAMP), at=after(1))
            asks = await w.promise(switch(PLUG), at=after(1))
            off = await w.promise(switch(LAMP), at=after(5))
            w.app.store.save_control_permission("light", "", "block")
            w.app.store.save_control_permission("switch", "", "confirm")
            await w.later(61)
            w.app.knowledge.set_tool("control_home", False)
            await w.later(300)
            assert w.home.changes == []
            assert [w.get(kept)["outcome"]["problems"][0] for kept in (blocked, asks, off)] == [
                {"step": "control_home", "reason": "not_allowed", "devices": ["Lamp"]},
                {"step": "control_home", "reason": "not_allowed", "devices": ["Plug"]},
                {"step": "control_home", "reason": "turned_off"}]

    keeps(scenario())


def test_a_kind_is_what_there_is_at_the_moment(world):
    async def scenario():
        w = world()
        for lamp, room in (("light.example_desk", "Study"), ("light.example_hall", "Hall")):
            w.home.entities[lamp] = device(lamp, "on", area=room, area_id=room.lower())
        async with w.running():
            kept = await w.promise(
                switch(kind("light", rooms=["Study"]), action="turn_off"),
                switch(kind("switch")), at=after(1))
            # The lamp of the study goes, another comes, and the room has a new name.
            await w.show("light.example_desk", None)
            for lamp in ("light.example_shelf", "light.example_corner"):
                w.home.entities[lamp] = device(lamp, "on", area="Office", area_id="study")
            await w.later(61)
            assert sorted(w.home.changes) == [
                ("light.example_corner", "off"), ("light.example_shelf", "off"), (PLUG, "on")]
            assert w.get(kept)["outcome"] == {} and w.said == []

    keeps(scenario())


@pytest.mark.parametrize(("later", "tries", "problem"), [
    ("gone", 6, {"reason": "gone", "devices": ["Lamp"]}), ("back", 2, None),
    ("block", 1, {"reason": "not_allowed", "devices": ["Lamp"]}),
    ("unfit", 6, {"reason": "cannot_do_it", "devices": ["Lamp"]}),
    ("nothing", 6, {"reason": "nothing_fits", "devices": ["fan"]}),
])
def test_one_device_does_not_hold_up_the_others_at_the_moment(
        world, monkeypatch, later, tries, problem):
    async def scenario():
        w, looks, look = world(), [], HomeTools.promised_changes
        fan = device("fan.example_fan", name="Fan", actions=device(LAMP).actions)
        w.home.entities[fan.id] = fan
        steps = [switch(LAMP, PLUG)]
        if later == "nothing":
            steps = [switch(kind("fan"), kind("switch"))]
        async with w.running():
            kept = await w.promise(*steps, at=after(1), summary="Light up")
            lamp = w.home.entities[LAMP]
            await w.show(LAMP if later != "nothing" else fan.id, None)
            if later == "block":
                w.home.entities[LAMP] = lamp
                w.app.store.save_control_permission("light", "", "block")
            elif later == "unfit":
                w.home.entities[LAMP] = device(LAMP, actions=())

            async def counted(tools, *arguments):
                looks.append(await look(tools, *arguments))
                if later == "back":  # As when its integration has started.
                    w.home.entities[LAMP] = lamp
                return looks[-1]

            monkeypatch.setattr(HomeTools, "promised_changes", counted)
            await w.later(61)
            # The other one was changed at the first try, and only then.
            assert w.home.changes == [(PLUG, "on")] + [(LAMP, "on")] * (later == "back")
            assert len(looks) == tries
            if problem is None:
                assert w.get(kept)["status"] == "done" and w.said == []
            else:
                assert w.get(kept)["outcome"]["problems"] == [
                    {"step": "control_home", **problem}]
                assert w.said == [(f"⚠️ Light up ({problem['devices'][0]})", ALEX_ID)]

    keeps(scenario())


def test_what_the_user_said_goes_on_with_the_keeper(world):
    """The steps of a promise for words that are for others, or for later."""
    async def scenario():
        w = world(house(people=(ALEX, KIM)))
        async with w.running():
            kept = await w.promise(
                switch(LAMP), tell("Sleep well"), tell("Alex goes to bed", person="Kim"),
                {"tool": "create_promise", "arguments": promise(
                    switch(kind("switch"), action="turn_off"), at=after(10), summary="All off")},
                said="good night", repeat=True, only_if=is_(DOOR, "off"))
            assert w.home.changes == [] and w.book.next_moment() is None
            for night in (1, 2):
                w.home.show(PLUG, "on")
                tools = agent(w.app)
                await tools.run("run_promise", heard(kept))
                await tools.change.task
                w.home.show(DOOR, "on")  # That was asked before, and does not count again.
                await w.settle()
                assert w.said == [("Alex goes to bed", "person.kim")] * night
                [later, _] = w.book.waiting()
                assert later["summary"] == "All off" and w.get(kept)["fired"] == night
                await w.later(601)
                assert w.home.changes[-1] == (PLUG, "off") and len(w.book.waiting()) == 1
                w.home.show(DOOR, "off")
            assert w.said == [("Alex goes to bed", "person.kim")] * 2

    keeps(scenario())


def test_a_defect_does_not_leave_a_promise_running(world, caplog):
    async def scenario():
        w = world()
        async with w.running():
            kept = await w.promise(switch(LAMP), at=after(1))
            w.home.wants[LAMP], w.defects = [RuntimeError("a defect")], 1
            await w.later(61)
            assert w.get(kept)["status"] == "failed"
            assert w.get(kept)["outcome"]["problems"] == [
                {"step": "promise", "reason": "error_RuntimeError"}]

    keeps(scenario())
    assert "failed" in caplog.text


def test_a_further_promise_is_made_at_its_moment(world):
    async def scenario():
        w = world()
        further = {"tool": "create_promise", "arguments": promise(
            switch(LAMP, action="turn_off"), at=after(10), summary="Turn it off again")}
        waits = {"tool": "create_promise", "arguments": promise(
            becomes_true=OPEN, summary="Watch the door")}
        async with w.running():
            kept = await w.promise(switch(LAMP), further, waits, at=after(30))
            w.book.save(kept, thread_id="thread-1")
            await w.later(1801)
            made = {row["summary"]: row for row in w.book.waiting()}
            assert set(made) == {"Turn it off again", "Watch the door"}
            assert {row["thread_id"] for row in made.values()} == {"thread-1"}
            assert w.get(kept)["status"] == "done"

    keeps(scenario())


def test_a_further_promise_knows_the_speaker_that_it_was_asked_for_on(world):
    async def scenario():
        w = world()
        w.home.speakers.insert(0, {**SPEAKER, "entity_id": "assist_satellite.study_speaker"})
        async with w.running():
            await w.promise({"tool": "create_promise", "arguments": promise(
                tell(delivery="speaker"), at=after(1))}, at=after(1), user="user-alex",
                speaker="assist_satellite.kitchen_speaker")
            await w.later(61)
            await w.later(61)
            assert w.said == [("Dinner is ready", "assist_satellite.kitchen_speaker")]

    keeps(scenario())


def test_a_further_promise_that_cannot_be_made_is_reported(world):
    async def scenario():
        w = world()
        waits = {"tool": "create_promise", "arguments": promise(becomes_true=OPEN)}
        words = {"tool": "create_promise", "arguments": promise(
            tell(person="Kim"), at=after(1))}
        w.home.household.append(KIM)
        async with w.running():
            gone = await w.promise(waits, at=after(1), summary="Watch the door")
            left = await w.promise(words, at=after(1), summary="Tell Kim")
            await w.show(DOOR, None)
            w.home.household.remove(KIM)
            await w.later(61)
            [problem] = w.get(gone)["outcome"]["problems"]
            assert problem["step"] == "create_promise" and "catalog" in problem["reason"]
            assert w.get(left)["outcome"]["problems"] == [
                {"step": "create_promise", "reason": "needs_person"}]

    keeps(scenario())


# Requests that the agent answers at the moment.


class Model:
    """The provider, which answers each request with the next of these: words or an error."""

    def __init__(self, *answers):
        self.answers, self.requests, self.payers = list(answers), [], []

    async def stream(self, items, allowed, **options):
        self.requests.append((items, allowed, options))
        self.payers.append((tab := SPENDING.get()) and (tab.thread_id, tab.turn_id))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        if options["debug"]:
            yield DebugFrame("Request", {"model": "fixture"})
        yield answer
        yield ModelResult([])


@pytest.mark.parametrize(("answers", "said"), [
    (["[Weather](https://example.com): sun."], "Weather: sun."),
    ([AppError("Busy."), TimeoutError(), "Rain."], "Rain."),
    (["x" * 1500], "x" * 1000),
])
def test_a_request_is_answered_at_its_moment(world, answers, said):
    async def scenario():
        w = world()
        w.app.provider = model = Model(*answers)
        thread = w.app.journal.create("user-alex")["id"]
        async with w.running():
            await w.promise(said="good night", repeat=True)
            kept = await w.promise(ask("What is the weather?"), at=after(1))
            w.book.save(kept, thread_id=thread)
            await w.later(61)
            assert w.get(kept)["status"] == "done" and w.said == [(said, ALEX_ID)]
        items, allowed, _ = model.requests[-1]
        assert prompts.WORDS in str(items)  # It begins like the user's requests, for the cache.
        assert items[-2]["content"] == "What is the weather?"
        assert items[-1]["content"].endswith("for a notification on their phone.")
        assert "find_entities" in allowed and not allowed & WRITE_TOOLS
        [off] = [item["content"] for item in items
                 if str(item["content"]).startswith("Unavailable tools")]
        assert "propose_memory" in off and "remind" not in off and "promise" not in off
        turns = w.app.journal.page(thread, "user-alex")["turns"]
        assert [turn["channel"] for turn in turns] == ["promise"] * len(answers)
        assert turns[-1]["response"]
        assert [turn["status"] for turn in turns] == [
            *["interrupted"] * (len(answers) - 1), "complete"]
        traces = [w.app.journal.trace(thread, turn["id"], "user-alex") for turn in turns]
        assert all(traces) and [trace[-1]["label"] == "Request error" for trace in traces] == [
            isinstance(answer, AppError) for answer in answers]
        assert model.payers == [(thread, turn["id"]) for turn in turns]

    keeps(scenario())


@pytest.mark.parametrize(("approved", "power", "seen"), [
    ({"capture_frame"}, "on", True), (True, "off", True), ({"capture_frame"}, "off", False),
])
@pytest.mark.parametrize("nested", [False, True])
def test_an_answer_comes_with_the_frames_that_the_user_allowed(
        world, approved, power, seen, nested):
    """The user settled it when they made the promise: nobody and nothing decides it now."""
    async def scenario():
        w = world()
        switch_, porch = "switch.example_power", "camera.example_porch"
        for entity in (device(switch_), device(porch, "idle", camera_power=switch_),
                       device("camera.example_yard", "idle")):
            w.home.entities[entity.id] = entity
        w.home.snapshot = AsyncMock(return_value=(b"fixture", "image/png"))
        w.app.provider = model = Model("The cat is in.")
        thread, judge = w.app.journal.create("user-alex")["id"], Judge(approved=approved)
        step = ask("Is the cat in?", cameras=[handle(porch), handle("camera.example_yard")])
        gone = {"camera": "One that is no longer there",
                "error": "Choose an exact discovered entity handle."}
        async with w.running():
            if nested:
                step = {"tool": "create_promise", "arguments": promise(step, at=after(1))}
            kept = await w.promise(step, at=after(1), judge=judge)
            w.book.save(kept, thread_id=thread)
            w.home.show(switch_, power)
            if nested:
                await w.later(61)
            if not seen:
                del w.home.entities["camera.example_yard"]
            await w.later(61)
            assert w.said == [("The cat is in.", ALEX_ID)]
        [(items, *_)] = model.requests  # The frames are there from the start.
        [*_, frames] = items
        note, *images = frames["content"]
        assert [image["type"] for image in images] == ["input_image"] * 2 * seen
        assert json.loads(note["text"].removeprefix(prompts.LOOKED)) == [
            {"camera": "Porch", "frame": "attached"}, {"camera": "Yard", "frame": "attached"},
        ] if seen else [
            {"camera": "Porch", "error": "It is off, and the user did not allow switching it on."},
            gone]
        assert w.home.changes == [(switch_, "on")] * (power == "off" and seen)
        assert len(judge.inputs) == 1
        [turn] = w.app.journal.page(thread, "user-alex")["turns"]
        assert turn["user_text"] == "Is the cat in?"

    keeps(scenario())


def test_an_answer_is_in_the_language_of_the_request(world):
    async def scenario():
        w = world()
        w.app.provider = model = Model("Снег.", "Дождь.", "Rain.")
        later = {"tool": "create_promise", "arguments": promise(ask(), at=after(1))}
        async with w.running():
            for step, language in ((ask(), "Russian"), (later, "Russian"), (ask(), None)):
                await w.promise(step, at=after(1), language=language)
                await w.later(61)
                await w.later(61)
        said = ["Language of the user's latest message: Russian." == items[-1]["content"]
                for items, *_ in model.requests]
        assert said == [True, True, False]
        assert all("Russian" not in str(item["program"])
                   for item in (await w.book.view())["recent"])

    keeps(scenario())


def test_an_answer_on_a_speaker_or_none_at_all(world):
    async def scenario():
        w = world()
        w.app.provider = model = Model("Snow.", "NOTHING_TO_SAY", "")
        async with w.running():
            for _ in range(3):
                await w.promise(ask(room="Kitchen"), at=after(1))
                await w.later(61)
            assert w.said == [("Snow.", "assist_satellite.kitchen_speaker")]
        note, told = model.requests[0][0][-2:]
        assert note["content"].endswith("for a home speaker to say.")
        assert told["content"] == prompts.READ_ALOUD  # The same voice as in a call reads it.
        assert model.payers == [None] * 3  # They were not promised in a conversation.
        with w.app.store.connect() as db:
            assert db.execute("SELECT spoken FROM reminder").fetchone()[0] == "Snow."

    keeps(scenario())


def test_a_request_without_an_answer_is_reported(world):
    async def scenario():
        w = world()
        w.app.provider = Model(*[AppError("Busy.")] * 3, AppError("Busy."), "Shall I?")
        async with w.running():
            thread = w.app.journal.create("user-alex")["id"]
            kept = await w.promise(ask(), at=after(1), summary="Tell the weather")
            w.book.save(kept, thread_id=thread)
            await w.later(61)
            assert w.get(kept)["outcome"]["problems"] == [{"step": "ask", "reason": "no_answer"}]
            assert w.said == [("⚠️ Tell the weather", ALEX_ID)]

    keeps(scenario())


def test_problems_go_to_everyone_if_nobody_knows_whose_promise_it_was(world):
    async def scenario():
        nobody = {"entity_id": "person.sam", "name": "Guest", "user_id": None, "state": "home",
                  "phones": []}
        w = world(house(people=(ALEX, KIM, nobody)))
        async with w.running():
            await w.promise(switch(LAMP), at=after(1), user=HOUSEHOLD, summary="Light up",
                            speaker="assist_satellite.kitchen_speaker")
            w.home.wants[LAMP] = ["unknown"] * 12
            await w.later(61)
            assert w.said == [("⚠️ Light up (Lamp)", ALEX_ID), ("⚠️ Light up (Lamp)", "person.kim")]
            await w.promise(switch(LAMP), at=after(1), user="user-kim", summary="For Kim")
            await w.later(61)
            assert w.said[2:] == [("⚠️ For Kim (Lamp)", "person.kim")]

    keeps(scenario())


def test_nothing_is_told_without_the_home(world, monkeypatch):
    async def scenario():
        w = world()
        async with w.running():
            kept = await w.promise(switch(LAMP), at=after(1))
            w.home.wants[LAMP] = ["unknown"] * 6

            async def unavailable():
                raise AppError("Home Assistant is unavailable.")

            monkeypatch.setattr(w.home, "people", unavailable)
            await w.later(61)
            assert w.get(kept)["status"] == "failed" and w.said == []

    keeps(scenario())
