import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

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
                    "get_services": SERVICES, "get_config": {"time_zone": "UTC"}}.get(command, [])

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
