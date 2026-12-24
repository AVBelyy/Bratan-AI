"""What a turn reuses of the home it read before, and that it never reads an old one."""

import asyncio
import json

import pytest
from bratan_ai import context
from bratan_ai.context import catalog_context, catalog_text, entity_handle
from bratan_ai.store import Store
from bratan_ai.units import FAHRENHEIT
from core_socket import Core, device, lamp


def sensor(state="21.5", unit="°C"):
    return device("sensor", "air", state, unit_of_measurement=unit, device_class="temperature")


async def told(core, store):
    """The catalog text of a turn; it must always be what a new one would be."""
    entities, profile = await core.home.catalog(), await core.home.discovery_profile()
    text = catalog_text(entities, store, profile)
    assert text == json.dumps(catalog_context(entities, store, rooms=profile.rooms.values()),
                              ensure_ascii=False, separators=(",", ":"))
    return text


def test_only_what_changed_is_read_again():
    async def scenario():
        core = Core(lamp("on"), sensor())
        before = {item.id: item for item in await core.home.catalog()}
        core.show("sensor.example_air", "22.5")
        after = {item.id: item for item in await core.home.catalog()}
        assert after["light.example_lamp"] is before["light.example_lamp"]
        assert after["sensor.example_air"].state == "22.5"
        assert core.home.current_value(after["sensor.example_air"]) is after["sensor.example_air"]
        core.home.use_units({"temperature_unit": FAHRENHEIT, "unit_system": "home"})
        assert core.home.current_value(after["sensor.example_air"]).state == "72.5"
        again = {item.id: item for item in await core.home.catalog()}
        assert (again["sensor.example_air"].state, again["sensor.example_air"].unit) == (
            "72.5", FAHRENHEIT)
        core.home.stop()

    asyncio.run(scenario())


def test_an_entity_of_an_earlier_catalog_keeps_its_own_names():
    async def scenario():
        core = Core(lamp("on"))
        [old] = await core.home.catalog()
        core.home._registry[old.id] = {**core.home._registry[old.id], "aliases": ["Desk"]}
        core.home.publish_inventory()
        [new] = await core.home.catalog()
        assert new.aliases == ("Desk",) and core.home.current_value(old).aliases == ()
        assert (await core.home.catalog())[0].aliases == ("Desk",)
        core.home.stop()

    asyncio.run(scenario())


def test_the_catalog_is_written_once_until_it_changes(tmp_path, monkeypatch):
    async def scenario():
        core, store = Core(lamp("on"), sensor()), Store(tmp_path)
        first = await told(core, store)
        core.show("light.example_lamp", "off")
        core.show("sensor.example_air", "23")
        with monkeypatch.context() as patch:
            patch.setattr(context, "catalog_context", None)  # It is not written again.
            assert catalog_text(await core.home.catalog(), store,
                                await core.home.discovery_profile()) is first
        core.home.stop()

    asyncio.run(scenario())


def unit(core, store):
    core.show("sensor.example_air", ("70", {"unit_of_measurement": "K"}))


def default(core, store):
    [item] = [item for item in core.home._catalog if item.domain == "light"]
    store.save_default_target("light", item.identity)


def gone(core, store):
    del core.home._states["sensor.example_air"]


def alias(core, store):
    core.home._registry["light.example_lamp"]["aliases"] = ["Desk"]
    core.home.publish_inventory()


@pytest.mark.parametrize("change", [unit, default, gone, alias])
def test_what_the_catalog_shows_is_never_old(tmp_path, change):
    async def scenario():
        core, store = Core(lamp("on"), sensor()), Store(tmp_path)
        first = await told(core, store)
        change(core, store)
        assert await told(core, store) != first
        core.home.stop()

    asyncio.run(scenario())


def test_a_home_without_a_profile_has_a_catalog(tmp_path):
    async def scenario():
        core = Core(lamp("on"))
        entities = await core.home.catalog()
        assert entity_handle(entities[0]) in catalog_text(entities, Store(tmp_path), None)
        core.home.stop()

    asyncio.run(scenario())
