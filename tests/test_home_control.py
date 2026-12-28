"""A plan of device changes: sent at once over one connection, each device checked right before,
and answered as soon as Home Assistant shows every change."""

import asyncio
from time import monotonic
from unittest.mock import patch

import pytest
from bratan_ai import home as home_module
from bratan_ai.assistant import change_batch
from bratan_ai.errors import AppError
from bratan_ai.home import HomeAssistant
from bratan_ai.home_control import NOT_NOW, NOT_SENT
from bratan_ai.store import Store
from core_socket import Core, Refused, lamp, shade
from websockets.exceptions import ConnectionClosedError

READ = "config/entity_registry/get_entries"
VERIFIED = {"outcome": "verified", "state": "on"}


async def change(core, *changes, is_allowed=lambda: True):
    """What became of each change, given as (the device's row, what is asked)."""
    items = {item.id: item for item in core.home.catalog_snapshot()}
    try:
        return await core.home.change(
            [(items[row["entity_id"]], desired) for row, desired in changes], is_allowed)
    finally:
        assert not core.home._waiters
        core.home.stop()


def lamps(count, state="off"):
    return [lamp(state, f"lamp_{number}") for number in range(count)]


def test_a_plan_goes_out_at_once_over_one_connection():
    async def scenario():
        rows, blind = lamps(3), shade("open", 100)
        core = Core(*rows, blind)
        core.ready.clear()
        changing = asyncio.create_task(change(
            core, (rows[2], "on"), (rows[0], {"action": "brightness", "value": 40}),
            (blind, "closed"), (rows[1], "on")))
        await asyncio.sleep(0.02)
        # No command waits for the devices or for the answer to another one.
        assert core.sent == [
            (rows[2]["entity_id"], "turn_on", {}),
            (rows[0]["entity_id"], "turn_on", {"brightness_pct": 40}),
            (blind["entity_id"], "close_cover", {}), (rows[1]["entity_id"], "turn_on", {})]
        assert [connection.asked for connection in core.connections] == [
            [READ, *["call_service"] * 4]]
        assert not changing.done()
        core.ready.set()
        assert await changing == [
            VERIFIED, VERIFIED, {"outcome": "moving", "state": "closing"}, VERIFIED]
        assert len(core.connections) == 1

    asyncio.run(scenario())


async def all_heard():
    """Until everything that has been told is dealt with, however busy the machine."""
    for _ in range(50):
        await asyncio.sleep(0)


def test_the_plan_is_done_when_the_last_device_shows_its_change():
    async def scenario():
        rows = lamps(3)
        core = Core(*rows)
        core.ready.clear()
        core.answering.clear()  # Home Assistant's own answers may take longer.
        changing = asyncio.create_task(change(core, *((row, "on") for row in rows)))
        await all_heard()
        for row in rows:
            assert not changing.done()
            core.show(rows[1]["entity_id"], ("off", {"rssi": -60}))  # Not a report of the change.
            core.show(row["entity_id"], "on")
            await all_heard()
        assert changing.done() and changing.result() == [VERIFIED] * 3

    asyncio.run(scenario())


def test_a_device_has_its_time_from_home_assistants_answer_on():
    async def scenario():
        slow, silent = lamp(name="slow"), lamp(name="silent")
        core = Core(slow, silent, reports={slow["entity_id"]: None, silent["entity_id"]: None})
        core.home.REPORT_SECONDS = 0.3
        core.answering.clear()
        started = monotonic()
        changing = asyncio.create_task(change(core, (slow, "on"), (silent, "on")))
        await asyncio.sleep(0.4)  # Longer than a device has after the answer.
        core.answering.set()
        await asyncio.sleep(0.15)
        core.show(slow["entity_id"], "on")
        assert await changing == [VERIFIED, {"outcome": "sent", "state": "off"}]
        assert 0.65 < monotonic() - started < 1.5

    asyncio.run(scenario())


def test_one_devices_time_does_not_end_anothers():
    async def scenario():
        silent, slow = lamp(name="silent"), lamp(name="slow")
        core = Core(silent, slow, reports={
            silent["entity_id"]: None, slow["entity_id"]: lambda: asyncio.sleep(0.4, "on")})
        core.home.REPORT_SECONDS = 0.15
        assert await change(core, (silent, "on"), (slow, "on")) == [
            {"outcome": "sent", "state": "off"}, VERIFIED]

    asyncio.run(scenario())


def test_a_command_that_home_assistant_never_answers_is_given_up():
    async def scenario():
        rows = lamps(2)
        core = Core(*rows, reports={rows[0]["entity_id"]: None})
        core.home.ANSWER_SECONDS, core.home.REPORT_SECONDS = 0.2, 5
        core.answering.clear()
        started = monotonic()
        assert await change(core, *((row, "on") for row in rows)) == [
            {"outcome": "sent", "state": "off"}, VERIFIED]
        assert 0.15 < monotonic() - started < 1

    asyncio.run(scenario())


def test_a_refused_command_is_not_waited_for():
    async def scenario():
        rows = lamps(3)
        core = Core(*rows, reports={rows[1]["entity_id"]: Refused("home_assistant_error")})
        started = monotonic()
        assert await change(core, *((row, "on") for row in rows)) == [
            VERIFIED, {"outcome": "unknown", "state": "off"}, VERIFIED]
        assert monotonic() - started < 1

    asyncio.run(scenario())


def test_a_refusal_after_the_device_has_shown_the_change_changes_nothing():
    async def scenario():
        rows = lamps(2)
        core = Core(*rows, reports={row["entity_id"]: Refused("timeout") for row in rows})
        core.ready.clear()
        changing = asyncio.create_task(change(core, *((row, "on") for row in rows)))
        await asyncio.sleep(0.01)
        core.show(rows[0]["entity_id"], "on")
        core.ready.set()
        assert await changing == [VERIFIED, {"outcome": "unknown", "state": "off"}]

    asyncio.run(scenario())


def test_what_is_already_so_is_not_sent():
    async def scenario():
        on, off = lamp("on", "on"), lamp("off", "off")
        core = Core(on, off, reports={off["entity_id"]: None})
        assert await change(core, (on, "on")) == [{"outcome": "already_set", "state": "on"}]
        assert core.sent == []
        assert (await change(core, (on, "on"), (off, "on")))[0]["outcome"] == "already_set"
        assert [entity_id for entity_id, *_ in core.sent] == [off["entity_id"]]

    asyncio.run(scenario())


def test_a_cover_already_on_its_way_is_not_waited_for():
    async def scenario():
        blind, other = shade("opening", 30), shade("opening", 30, "other")
        core = Core(blind, other, reports={blind["entity_id"]: None, other["entity_id"]: None})
        core.home.REPORT_SECONDS = 5
        started = monotonic()
        results = await change(core, (blind, "open"), (other, {"action": "position", "value": 60}))
        assert results == [{"outcome": "moving", "state": "opening"}] * 2
        assert len(core.sent) == 2 and monotonic() - started < 1

    asyncio.run(scenario())


def gone(core, key):
    del core.home._registry[key]


def replaced(core, key):
    core.home._registry[key] = {"id": "another", "entity_id": key}


def flag(name, value):
    return lambda core, key: core.home._registry.update(
        {key: {**core.home._registry[key], name: value}})


def unavailable(core, key):
    core.home._states[key] = {**core.home._states[key], "state": "unavailable"}


def shows(**attributes):
    return lambda core, key: core.show(key, ("off", attributes))


@pytest.mark.parametrize(("happened", "reason"), [
    (gone, "The device changed."), (replaced, "The device changed."),
    (flag("hidden_by", "user"), "The device changed."),
    (flag("disabled_by", "user"), "The device changed."),
    (flag("area_id", "attic"), "The device scope changed."),
    (shows(entity_id=["light.example_other"]), "The device scope changed."),
    (shows(supported_color_modes=["onoff"]), NOT_NOW),
    (unavailable, NOT_SENT),
], ids=["removed", "replaced", "hidden", "disabled", "moved", "a group now", "no longer dims",
        "unavailable"])
def test_a_device_that_changed_since_the_plan_was_made_is_left_alone(happened, reason):
    async def scenario():
        rows = lamps(2)
        core = Core(*rows)
        items = core.home.catalog_snapshot()
        happened(core, rows[0]["entity_id"])
        dim = {"action": "brightness", "value": 40}
        first, second = await core.home.change([(item, dim) for item in items], lambda: True)
        assert first["outcome"] == "blocked" and reason in first["reason"]
        assert second == VERIFIED
        assert [entity_id for entity_id, *_ in core.sent] == [rows[1]["entity_id"]]
        core.home.stop()

    asyncio.run(scenario())


def test_permission_is_asked_for_the_plan_right_before_it_goes_out():
    async def scenario():
        rows, asked = lamps(3), []
        core = Core(*rows)

        def is_allowed(answer):
            asked.append((list(core.connections[-1].asked), list(core.sent)))
            return answer

        for answer in (False, True):
            results = await change(core, *((row, "on") for row in rows),
                                   is_allowed=lambda answer=answer: is_allowed(answer))
            assert results == ([VERIFIED] * 3 if answer else [{
                "outcome": "blocked", "reason": "Write access to this device was revoked."}] * 3)
            assert len(core.sent) == (3 if answer else 0)
        assert asked == [([READ], [])] * 2

    asyncio.run(scenario())


def test_a_home_whose_events_are_not_heard_is_heard_on_the_plans_connection():
    async def scenario():
        rows = lamps(2)
        core = Core(*rows, watching=False)
        # One lamp has been turned on since the home was read.
        core.missed = {rows[1]["entity_id"]: {**rows[1], "state": "on", "last_updated": "0001"}}
        assert await change(core, *((row, "on") for row in rows)) == [
            VERIFIED, {"outcome": "already_set", "state": "on"}]
        assert [connection.asked for connection in core.connections] == [
            [READ, "subscribe_events", "get_states", "call_service"]]

    asyncio.run(scenario())


class Line:
    """The app's own connections to a Core: the authentication, `limit` commands, and then a
    connection that is lost. Home Assistant never confirms that one closes."""

    def __init__(self, core, limit):
        self.core, self.limit, self.asked, self.closing = core, limit, [], 0
        self.socket, core.home.socket = core.home.socket, HomeAssistant.socket.__get__(core.home)

    async def connect(self, *_, **__):
        async with self.socket() as connection:
            send, self.asked = connection.send, connection.asked

        async def sending(text):
            if '"auth"' in text:
                connection.put({"type": "auth_ok"})
            elif len(self.asked) == self.limit:
                raise ConnectionClosedError(None, None)
            else:
                await send(text)

        async def close():
            self.closing += 1
            await asyncio.Event().wait()

        connection.send, connection.close = sending, close
        connection.put({"type": "auth_required"})
        return connection


@pytest.mark.parametrize(("limit", "outcomes"), [
    (0, ["blocked"] * 3), (1, ["unknown", "blocked", "blocked"]),
    (3, ["unknown"] * 3), (4, ["verified"] * 3)])
def test_what_was_not_sent_when_the_connection_was_lost_did_not_happen(limit, outcomes):
    async def scenario():
        rows = lamps(3)
        core = Core(*rows)
        line = Line(core, limit)
        started = monotonic()
        with patch.object(home_module, "connect", line.connect):
            results = await change(core, *((row, "on") for row in rows))
        assert [result["outcome"] for result in results] == outcomes
        assert line.asked == [READ, *["call_service"] * 3][:limit]
        assert all(result["reason"] == "Home Assistant is temporarily unavailable."
                   for result in results if result["outcome"] == "blocked")
        assert monotonic() - started < 1  # Nobody waits for the connection to close.

    asyncio.run(scenario())


def test_the_connection_is_closed_in_the_background():
    async def scenario():
        core = Core(lamp())
        line = Line(core, 9)
        with patch.object(home_module, "connect", line.connect):
            async with asyncio.timeout(1):
                async with core.home.socket() as ws:
                    assert await core.home.call(ws, 1, "get_states")
            await asyncio.sleep(0)
            assert line.closing == 1 and len(core.home._tasks) == 1
            with pytest.raises(AppError, match="temporarily unavailable"):
                async with core.home.socket(timeout=0.01):
                    await asyncio.sleep(1)
            await asyncio.sleep(0)
            assert line.closing == 2
        core.home.stop()

    asyncio.run(scenario())


def test_a_plan_that_is_given_up_leaves_nothing_behind():
    async def scenario():
        core = Core(lamp(), reports={"light.example_lamp": None})
        core.home.REPORT_SECONDS = 5
        changing = asyncio.create_task(change(core, (lamp(), "on")))
        await asyncio.sleep(0.02)
        running = asyncio.all_tasks()
        changing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await changing  # change() itself checks that nobody waits for the lamp any more.
        assert len(running) == 3 and asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())


def test_a_plans_report_names_each_device_in_the_order_of_the_plan(tmp_path):
    async def scenario():
        rows, late = lamps(2), shade("open", 100)
        core = Core(*rows, late, reports={late["entity_id"]: None})
        items = {item.id: item for item in core.home.catalog_snapshot()}
        dim = {"action": "brightness", "value": 40}
        assert await change_batch(core.home, Store(tmp_path), [
            (items[late["entity_id"]], "closed"), (items[rows[1]["entity_id"]], dim),
            (items[rows[0]["entity_id"]], "off")]) == [
            {"name": "Example shade", "area": "", "target": "closed", "outcome": "sent",
             "state": "open", "before": {"state": "open", "current_position": 100}},
            {"name": "Example lamp_1", "area": "", "target": "brightness 40%", **VERIFIED,
             "before": {"state": "off"}},
            {"name": "Example lamp_0", "area": "", "target": "off", "outcome": "already_set",
             "state": "off"}]
        assert len(core.connections) == 1
        core.home.stop()

    asyncio.run(scenario())
