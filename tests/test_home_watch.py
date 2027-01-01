import asyncio
import json
from contextlib import asynccontextmanager
from math import inf
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
import requests
from bratan_ai.entities import entity_from_state
from bratan_ai.errors import AppError
from bratan_ai.home import HomeAssistant
from bratan_ai.inventory import Inventory
from bratan_ai.store import Store

SERVICES = {"light": {"turn_on": {}, "turn_off": {}}}


@asynccontextmanager
async def socket(**_):
    yield None


def lamp(state, updated):
    return {"entity_id": "light.example_lamp", "state": state, "last_updated": updated,
            "attributes": {"friendly_name": "Lamp"}}


def test_state_events_that_arrive_during_a_snapshot_are_kept():
    async def scenario():
        home = HomeAssistant("fixture")
        snapshot, read, release = [lamp("off", "10:00:01")], asyncio.Event(), asyncio.Event()

        async def call(_, number, command, **__):
            if command == "get_states":
                read.set()
                await release.wait()
                return snapshot
            return {"get_services": {}, "get_config": {"time_zone": "UTC"}}.get(command, [])

        home.socket, home.call = socket, call
        refresh = asyncio.create_task(home.refresh(force=True))
        await read.wait()
        # Newer than the snapshot: kept. Older than the snapshot: ignored.
        home.apply_state_event(
            {"entity_id": "light.example_lamp", "new_state": lamp("on", "10:00:02")})
        release.set()
        await refresh
        assert home._states["light.example_lamp"]["state"] == "on"

        snapshot[0] = lamp("off", "10:00:04")
        release.clear(), read.clear()
        refresh = asyncio.create_task(home.refresh(force=True))
        await read.wait()
        home.apply_state_event(
            {"entity_id": "light.example_lamp", "new_state": lamp("on", "10:00:03")})
        release.set()
        await refresh
        assert home._states["light.example_lamp"]["state"] == "off"
        assert home._replay is None
        home.stop()

    asyncio.run(scenario())


def test_a_turn_waits_for_the_home_only_when_it_knows_no_current_one():
    async def scenario():
        home, asked, answer = HomeAssistant("fixture"), [], asyncio.Event()

        async def call(_, number, command, **__):
            asked.append(command)
            await answer.wait()
            return {} if command in ("get_services", "get_config") else []

        home.socket, home.call = socket, call
        turns = [asyncio.create_task(home.refresh()) for _ in range(2)]
        await asyncio.sleep(0)
        assert not any(turn.done() for turn in turns)
        answer.set()
        await asyncio.gather(*turns)
        assert asked.count("get_states") == 1  # One reading serves both.

        # Events keep what is known current, also while they have the registries read again.
        home._watching = True
        answer.clear()
        reading = asyncio.create_task(home.refresh(force=True))
        await asyncio.sleep(0)
        await asyncio.wait_for(home.refresh(), 20)
        assert asked.count("get_states") == 2 and not reading.done()
        answer.set()
        await reading

    asyncio.run(scenario())


@pytest.mark.parametrize(("watching", "age", "turn", "check"), [
    (True, 600, 0, 0), (False, 14, 0, 1), (False, 16, 1, 1)])
def test_what_no_events_keep_current_is_read_again(watching, age, turn, check):
    """For a turn after some seconds, and always to see what a device shows now."""
    async def scenario():
        home, readings = HomeAssistant("fixture"), []

        async def call(_, number, command, **__):
            readings.append(command)
            return {} if command in ("get_services", "get_config") else []

        home.socket, home.call = socket, call
        gone = SimpleNamespace(id="light.example_gone", identity="gone")
        for ask, expected in [(home.refresh, turn), (lambda: home.read(gone), check)]:
            home._watching, home._fresh = watching, asyncio.get_running_loop().time() - age
            readings.clear()
            await ask()
            assert readings.count("get_states") == expected
        home.stop()

    asyncio.run(scenario())


# The reading under way may miss what the others ask for: they need the next one, but only one. If
# it fails, they do not wait for Home Assistant again.
@pytest.mark.parametrize(("fails", "expected"), [(False, 2), (True, 1)])
def test_everyone_who_waits_for_the_home_shares_one_reading(fails, expected):
    async def scenario():
        home, readings, answer = HomeAssistant("fixture"), [], asyncio.Event()

        async def call(_, number, command, **__):
            if command == "get_states":
                readings.append(command)
                await answer.wait()
                if fails:
                    raise AppError("Home Assistant is temporarily unavailable.", 503)
            return {} if command in ("get_services", "get_config") else []

        home.socket, home.call = socket, call
        first = asyncio.create_task(home.refresh(force=True))
        await asyncio.sleep(0)
        others = [asyncio.create_task(home.refresh(force=True)) for _ in range(3)]
        await asyncio.sleep(0)
        answer.set()
        outcomes = await asyncio.gather(first, *others, return_exceptions=True)
        assert len(readings) == expected
        assert [isinstance(outcome, AppError) for outcome in outcomes] == [fails] * 4

    asyncio.run(scenario())


def test_a_burst_of_registry_events_reads_home_assistant_once_it_settles():
    async def scenario():
        home = HomeAssistant("fixture")
        home.SETTLE_SECONDS = 0.01
        home.refresh = AsyncMock()
        home.refresh_dashboards = AsyncMock()
        for _ in range(50):
            home.after_events("registries")
        home.after_events("dashboards")
        await asyncio.gather(*home._tasks)
        home.refresh.assert_awaited_once_with(force=True)
        home.refresh_dashboards.assert_awaited_once_with(force=True)

        # A failed read makes the next turn read Home Assistant itself.
        home._fresh = 5.0
        home.refresh = AsyncMock(side_effect=AppError("Home Assistant is unavailable.", 503))
        home.after_events("registries")
        await asyncio.gather(*home._tasks)
        assert home._fresh == 0.0
        home.stop()

    asyncio.run(scenario())


def test_only_the_first_catalog_waits_for_dashboards():
    async def scenario():
        home = HomeAssistant("fixture")
        home.refresh = AsyncMock()
        listed, gate = [], asyncio.Event()
        config = {"views": [{"path": "main",
                             "cards": [{"type": "tile", "entity": "light.example_lamp"}]}]}
        failure = None

        async def call(_, number, command, **fields):
            if command == "lovelace/dashboards/list":
                listed.append(command)
                await gate.wait()
                return []
            if failure:
                error = AppError("Home Assistant declined a request.", 503)
                error.code = failure
                raise error
            return config

        home.socket, home.call = socket, call
        # A turn that arrives during discovery waits for the same discovery.
        first = asyncio.create_task(home.discovery_profile())
        second = asyncio.create_task(home.discovery_profile())
        await asyncio.sleep(0.01)
        assert not first.done() and not second.done()
        gate.set()
        await asyncio.gather(first, second)
        assert len(listed) == 1
        assert home._dashboard == {"light.example_lamp": {"lovelace/main"}}

        # Later turns use the known placement and read dashboards in the background.
        gate.clear()
        home._dashboard_due = 0.0
        await asyncio.wait_for(home.discovery_profile(), 1)
        await asyncio.sleep(0.01)
        assert len(listed) == 2  # Still waiting for Home Assistant in the background.
        config = {"views": []}
        gate.set()
        await asyncio.gather(*home._tasks)
        assert home._dashboard == {}

        # A dashboard that cannot be read yet keeps the known placement.
        config = {"views": [{"path": "main",
                             "cards": [{"type": "tile", "entity": "light.example_lamp"}]}]}
        await home.refresh_dashboards(force=True)
        failure = "home_assistant_error"
        await home.refresh_dashboards(force=True)
        assert home._dashboard == {"light.example_lamp": {"lovelace/main"}}
        # An auto-generated dashboard has no saved configuration to read.
        failure = "config_not_found"
        await home.refresh_dashboards(force=True)
        assert home._dashboard == {}
        home.stop()

    asyncio.run(scenario())


def test_reading_one_entity_keeps_every_inventory_override(tmp_path):
    async def scenario():
        inventory = Inventory(Store(tmp_path))
        home = HomeAssistant("fixture", inventory)
        renamed = {**lamp("off", "10:00:01"), "entity_id": "light.example_renamed"}
        entry = {"id": "lamp-id", "entity_id": "light.example_renamed"}

        async def call(_, number, command, **__):
            return {"get_states": [renamed], "config/entity_registry/list": [entry],
                    "config/entity_registry/get_entries": {}, "get_services": SERVICES,
                    "get_config": {"time_zone": "UTC"}}.get(command, [])

        home.socket, home.call = socket, call
        await home.refresh(force=True)
        inventory.set_override("lamp-id", {"label": "Desk lamp", "note": "Left of the monitor"})
        item = next(e for e in home.catalog_snapshot() if e.identity == "lamp-id")
        assert (item.name, item.note) == ("Desk lamp", "Left of the monitor")
        stale = entity_from_state(lamp("off", "10:00:01"), {"id": "lamp-id"}, services=SERVICES)
        assert await home.read(stale) == item
        home.stop()

    asyncio.run(scenario())


def test_a_confirmed_administrator_is_trusted_for_a_while():
    async def scenario():
        home = HomeAssistant("fixture")
        users = [
            {"id": "admin", "is_active": True, "is_owner": False, "group_ids": ["system-admin"]},
            {"id": "reader", "is_active": True, "is_owner": False, "group_ids": ["system-users"]},
        ]
        reads = []

        async def call(_ws, _number, command, **_):
            reads.append(command)
            return users

        home.socket, home.call = socket, call
        assert await home.is_admin("admin") and await home.is_admin("admin")
        assert len(reads) == 1
        assert not await home.is_admin("reader") and not await home.is_admin("reader")
        assert len(reads) == 3
        # Once the trust expires, a demoted administrator is refused and checked every time.
        home._admins["admin"] = 0.0
        users[0]["group_ids"] = ["system-users"]
        assert not await home.is_admin("admin") and not await home.is_admin("admin")
        assert len(reads) == 5

    asyncio.run(scenario())


class Refused(Exception):
    """Home Assistant answers a command with this error code."""


class Wire:
    """Home Assistant's WebSocket: its greeting, an answer to each command, then its events."""

    def __init__(self, answers=(), events=(), greeting="auth_required", auth="auth_ok"):
        self.answers, self.events = dict(answers), events
        self.opening, self.asked = ({"type": greeting}, {"type": auth}), []

    async def recv(self):
        return json.dumps(self.messages.pop(0))

    async def send(self, text):
        message = json.loads(text)
        if message["type"] == "auth":
            return
        self.asked.append(message)
        answer = self.answers.get(message["type"], [])
        refused = isinstance(answer, Refused)
        self.messages.append({
            "id": message["id"], "type": "result", "success": not refused,
            **({"error": {"code": str(answer)}} if refused else {"result": answer})})

    async def __aiter__(self):
        for event in self.events:
            yield json.dumps({"type": "event", **event})
        await asyncio.Event().wait()

    async def close(self):
        pass


def dialed(*wires):
    """Home Assistant answers one connection after another; the last wire stays."""
    waiting = list(wires)

    async def connect(*_, **__):
        wire = waiting.pop(0) if len(waiting) > 1 else waiting[0]
        wire.messages = [*wire.opening]
        return wire

    return patch("bratan_ai.home.connect", connect)


@pytest.mark.parametrize(("wire", "refusal"), [
    ({"greeting": "hello"}, "authentication is unavailable"),
    ({"auth": "auth_invalid"}, "authentication failed"),
    ({"answers": {"config/auth/list": Refused("unauthorized")}}, "declined a request")])
def test_a_home_assistant_that_refuses_the_app_says_so(wire, refusal):
    with dialed(Wire(**wire)), pytest.raises(AppError, match=refusal) as refused:
        asyncio.run(HomeAssistant("fixture").is_admin("admin"))
    assert refused.value.status == 503


def test_the_watcher_follows_states_registries_and_dashboards():
    async def scenario():
        home = HomeAssistant("fixture")
        home.after_events = Mock()
        states = {"get_states": [lamp("off", "10:00:01")], "get_services": SERVICES,
                  "get_config": {"country": "Example"}}
        news = {"entity_id": "light.example_lamp", "new_state": lamp("on", "10:00:02")}
        watcher = Wire({"subscribe_events": None}, [
            {}, {"event": {"event_type": "state_changed", "data": news}},
            {"event": {"event_type": "area_registry_updated"}},
            {"event": {"event_type": "lovelace_updated"}}])
        with dialed(watcher, Wire(states)):
            watching = asyncio.create_task(home.watch())
            async with asyncio.timeout(20):
                while home.after_events.call_count < 2:
                    await asyncio.sleep(0.001)
            assert home.watching and home.entity_state("light.example_lamp") == "on"
            watching.cancel()
            await asyncio.gather(watching, return_exceptions=True)
        assert not home.watching
        assert [call.args for call in home.after_events.call_args_list] == [
            ("registries",), ("dashboards",)]
        assert len(watcher.asked) == 7
        assert home.home_country() == "" and home.home_coordinates() is None
        home.stop()

    asyncio.run(scenario())


def test_the_home_is_followed_again_whatever_ended_that(caplog):
    async def scenario():
        home = HomeAssistant("fixture")
        home.RECONNECT_SECONDS = 0
        news = {"entity_id": "light.example_lamp", "new_state": lamp("on", "10:00:02")}
        states = {"get_states": [lamp("off", "10:00:01")], "get_services": SERVICES,
                  "get_config": {}}
        odd, next_time = ([{"event": {"event_type": "state_changed", "data": data}}]
                          for data in (["a list"], news))
        with dialed(Wire(events=odd), Wire(states), Wire(states), Wire(events=next_time),
                    Wire(states)):
            watching = asyncio.create_task(home.watch())
            async with asyncio.timeout(20):
                while home.entity_state("light.example_lamp") != "on":
                    await asyncio.sleep(0.001)
            assert home.watching
            watching.cancel()
            await asyncio.gather(watching, return_exceptions=True)
        home.stop()

    with caplog.at_level("INFO", logger="uvicorn.error.home"):
        asyncio.run(scenario())
    assert [record.getMessage() for record in caplog.records] == [
        "home event=followed", "the home could not be followed", "home event=lost",
        "home event=followed", "home event=lost"]


def test_what_cannot_be_read_again_stays_known(tmp_path):
    async def scenario():
        inventory = Inventory(Store(tmp_path))
        home = HomeAssistant("fixture", inventory)
        home._services = SERVICES
        unavailable = Refused("unknown_command")
        with dialed(Wire({"get_states": [lamp("off", "10:00:01"), lamp("on", "1") | {
                              "entity_id": "not an entity"}],
                          "get_services": unavailable, "get_config": unavailable,
                          "lovelace/dashboards/list": unavailable})):
            await home.refresh(force=True)
            await home.refresh_dashboards(force=True)
        assert home.service_available("light", "turn_on")
        assert not home._dashboard_known
        assert [row["entity_id"] for row in home.inventory_snapshot()] == ["light.example_lamp"]
        inventory.update = Mock(side_effect=OSError("disk full"))
        home.publish_inventory()
        assert home._inventory_write is not None  # It is tried again.
        home.stop()

    asyncio.run(scenario())


def test_a_removed_device_leaves_the_snapshot_unless_the_news_is_old():
    async def scenario():
        home = HomeAssistant("fixture")
        home._states = {"light.example_lamp": lamp("on", "10:00:02")}
        removed = {"entity_id": "light.example_lamp", "new_state": None}
        home.apply_state_event({})
        home.apply_state_event({**removed, "old_state": lamp("off", "10:00:01")})
        assert home.entity_state("light.example_lamp") == "on"
        home.apply_state_event({**removed, "old_state": lamp("on", "10:00:02")})
        assert home.entity_state("light.example_lamp") is None
        home.stop()

    asyncio.run(scenario())


def test_rooms_speakers_labels_and_actions_come_from_home_assistant():
    async def scenario():
        home = HomeAssistant("fixture")
        wire = Wire({
            "get_states": [lamp("off", "10:00:01")], "get_services": SERVICES, "get_config": {},
            "config/entity_registry/list": [
                {"entity_id": "light.example_lamp", "id": "lamp-id", "area_id": "study",
                 "hidden_by": "user"},
                {"entity_id": "assist_satellite.example_browser", "platform": "browser"}],
            "config/entity_registry/get_entries": {},
            "config/area_registry/list": [
                {"area_id": "study", "name": "Study", "aliases": ["Office", " ", None]}],
            "config/label_registry/list": [{"label_id": "security", "name": "Security"}]})
        with dialed(wire):
            _, areas, labels = await home.setup_metadata(labels=True, force=True)
            await home.call_service("light", "turn_on", target={"entity_id": "all"})
        assert (list(areas), list(labels)) == (["study"], ["security"])
        assert home.room_names("light.example_lamp") == ["Study", "Office"]
        assert wire.asked[-1] == {
            "id": 1, "type": "call_service", "domain": "light", "service": "turn_on",
            "service_data": {}, "target": {"entity_id": "all"}}
        home._watching = True
        assert await home.voice_speakers() == [] and await home.catalog() == []
        gone = entity_from_state(lamp("off", "1"), {"id": "gone"}, services=SERVICES)
        home._states.clear()
        assert await home.read(gone) is None
        home.stop()

    asyncio.run(scenario())


def test_aliases_are_asked_for_once_as_the_list_of_entities_has_none():
    async def scenario():
        home = HomeAssistant("fixture")
        keys = ["light.example_lamp", "light.example_hidden", "light.example_off"]
        rows = [{"entity_id": key, "id": key[-4:], "modified_at": 1.0} for key in keys]
        rows[1]["hidden_by"], rows[2]["disabled_by"] = "user", "user"
        named = {keys[0]: {"aliases": [None, "Reading light", "x" * 200]}}
        wire = Wire({"get_states": [lamp("off", "10:00:01")], "get_services": SERVICES,
                     "get_config": {}, "config/entity_registry/list": rows,
                     "config/entity_registry/get_entries": named})

        async def aliases():
            """What the lamp is also called, and which entries were read for it."""
            wire.asked.clear()
            await home.refresh(force=True)
            return [item.aliases for item in home.catalog_snapshot()], [
                message["entity_ids"] for message in wire.asked if "entity_ids" in message]

        first = ("Reading light", "x" * 100)
        with dialed(wire):
            assert await aliases() == ([first], [keys[:1]])
            assert await aliases() == ([first], [])
            rows[0]["modified_at"], named[keys[0]] = 2.0, {"aliases": ["Sun"]}
            assert await aliases() == ([("Sun",)], [keys[:1]])
            # Without an answer the home is there all the same, and they are asked for again.
            rows[0]["modified_at"] = 3.0
            wire.answers["config/entity_registry/get_entries"] = Refused("unknown_error")
            assert await aliases() == ([()], [keys[:1]])
            wire.answers["config/entity_registry/get_entries"] = {keys[0]: None}
            assert await aliases() == ([()], [keys[:1]])
            assert await aliases() == ([()], [])
        home.stop()

    asyncio.run(scenario())


def test_an_entity_whose_state_makes_no_sense_leaves_the_others_alone(caplog):
    async def scenario():
        home = HomeAssistant("fixture")
        home._watching, home._fresh, home._dashboard_known = True, 1.0, True
        home._dashboard_due, home._services = inf, SERVICES
        odd = {**lamp("on", "1"), "entity_id": "light.example_odd"}
        home._states = {row["entity_id"]: row for row in (lamp("on", "1"), odd)}
        home.publish_inventory()
        names = [[item.id for item in await home.catalog()]]
        odd = {**odd, "attributes": {"rgb_color": [1, 2, 3], "color_mode": ["hs"]}}
        home.apply_state_event({"entity_id": odd["entity_id"], "new_state": odd})
        names.append([item.id for item in await home.catalog()])
        home.publish_inventory()
        names.append([item.id for item in await home.catalog()])
        assert await home.read(SimpleNamespace(id=odd["entity_id"], identity="odd")) is None
        home.stop()
        return names

    names = asyncio.run(scenario())
    assert names == [["light.example_lamp", "light.example_odd"], *[["light.example_lamp"]] * 2]
    assert [record.getMessage() for record in caplog.records] == [
        "the state of light.example_odd makes no sense"]


@pytest.mark.parametrize("value", [7, True, "light.example_desk", {"a": 1}, [None, 7]])
def test_an_attribute_that_should_be_a_list_and_is_none_lists_nothing(value):
    names = ("entity_id", "options", "supported_color_modes", "preset_modes")
    state = lamp("on", "1")
    state["attributes"] |= dict.fromkeys(names, value)
    item = entity_from_state(state, {"id": "lamp-id", "aliases": value}, services=SERVICES)
    assert (item.members, item.options, item.aliases, item.members_truncated) == ((), (), (), False)
    assert item.actions == (("on", "turn_on"), ("off", "turn_off"))


@pytest.mark.parametrize("count", [100, 101])
def test_a_group_says_when_it_has_more_members_than_are_known(count):
    state = lamp("on", "1")
    state["attributes"]["entity_id"] = [f"light.example_lamp_{number}" for number in range(count)]
    item = entity_from_state(state, {"id": "lamp-id"})
    assert (len(item.members), item.members_truncated) == (100, count > 100)


JPEG = b"\xff\xd8\xff frame"


@pytest.mark.parametrize("watching", [True, False])
def test_a_camera_is_looked_up_in_the_home_as_it_is_now(watching):
    home = HomeAssistant("fixture")
    home._watching, home.refresh = watching, AsyncMock()
    with pytest.raises(AppError, match="Choose an enabled camera"):
        asyncio.run(home.snapshot("camera-id"))
    home.refresh.assert_awaited_once_with(force=not watching)


@pytest.mark.parametrize(("identity", "state", "answer", "status"), [
    ("camera-id", "idle", {"body": JPEG}, 200),
    ("other-id", "idle", {}, 404), ("camera-id", "unavailable", {}, 409),
    ("camera-id", "idle", {"body": JPEG, "code": 500}, 503),
    ("camera-id", "idle", {"error": requests.ConnectionError("offline")}, 503),
    ("camera-id", "idle", {"body": bytes(1_000_001)}, 413),
    ("camera-id", "idle", {"body": JPEG, "mime": "text/html"}, 502),
    ("camera-id", "idle", {"body": b"no picture"}, 502)])
def test_a_camera_frame_is_a_whole_picture_or_a_reason(identity, state, answer, status):
    home = HomeAssistant("fixture")
    home.refresh = AsyncMock()
    home._registry = {"camera.example": {"id": "camera-id"}}
    home._states = {"camera.example": {"state": state}}
    body = answer.get("body", b"")
    response = MagicMock(status_code=answer.get("code", 200), headers={
        "Content-Type": answer.get("mime", "image/jpeg; charset=binary")})
    response.__enter__.return_value = response
    response.iter_content.return_value = [body[:5], body[5:]]
    home.http = SimpleNamespace(get=Mock(return_value=response, side_effect=answer.get("error")))
    if status == 200:
        assert asyncio.run(home.snapshot(identity)) == (JPEG, "image/jpeg")
    else:
        with pytest.raises(AppError) as refused:
            asyncio.run(home.snapshot(identity))
        assert refused.value.status == status
