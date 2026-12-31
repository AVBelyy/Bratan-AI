import asyncio
import json
import sqlite3
from contextlib import closing
from unittest.mock import AsyncMock

import pytest
from bratan_ai.assistant import HomeTools, call_outputs, entity_handle, reply, turn_context
from bratan_ai.context import in_home_time
from bratan_ai.controls import capabilities
from bratan_ai.entities import Entity
from bratan_ai.errors import AppError
from bratan_ai.home import HomeAssistant, HomeBase
from bratan_ai.journal import Journal
from bratan_ai.knowledge import Knowledge
from bratan_ai.mcp import HomeContextMCP
from bratan_ai.prompts import READ_ALOUD, TEXT_PROMPT
from bratan_ai.provider import ModelResult
from bratan_ai.store import Store
from bratan_ai.units import Units


class Home(HomeBase):
    def __init__(self):
        self.item = Entity(
            "sensor.example", "fixture", "Room sensor", "22", unit="°C", area="Study"
        )
        self.mcp = type("MCP", (), {"read": AsyncMock()})()
        self.read = AsyncMock(return_value=self.item)

    async def catalog(self):
        return [self.item]


def test_speaker_room_tracks_home_assistant_and_is_scoped_to_the_current_turn(tmp_path):
    async def scenario():
        entity_id = "assist_satellite.example"
        home = HomeAssistant("fixture")
        home.catalog = AsyncMock(return_value=[])
        home.discovery_profile = AsyncMock(return_value=None)
        home.refresh = AsyncMock()
        home._registry[entity_id] = {"platform": "esphome", "device_id": "speaker"}
        home._devices["speaker"] = {"name": "Voice PE", "area_id": "bedroom"}
        home._areas = {"bedroom": {"name": "Bedroom"}, "study": {"name": "Study"}}

        class Provider:
            async def stream(self, messages, *_args, **_kwargs):
                self.room = next((item["content"].rsplit("Speaker room: ", 1)[1]
                                  for item in messages
                                  if "Speaker room: " in str(item["content"])), None)
                yield ModelResult([])

        provider, store = Provider(), Store(tmp_path)
        assert await home.voice_speakers() == [
            {"entity_id": entity_id, "name": "Voice PE", "room": "Bedroom"},
        ]
        for source, expected in ((entity_id, "\"Study\""), (None, None), ("unknown", "null")):
            home._registry[entity_id]["area_id"] = "study"
            tools = HomeTools(home, store, "household", speaker_entity=source)
            messages = [{"role": "user", "content": "Какая здесь температура?"}]
            assert [event async for event in reply(provider, tools, messages)] == []
            assert provider.room == expected
            if source == entity_id:
                assert tools.consent.speaker_room == "Study"

    asyncio.run(scenario())


@pytest.mark.parametrize(("known", "told"), [
    ({}, []),  # A typed message.
    ({"language": "Russian"}, ["Language of the user's latest message: Russian."]),
    ({"read_aloud": True}, [READ_ALOUD]),
    ({"language": "Russian", "read_aloud": True},
     [READ_ALOUD + " Language of the user's latest message: Russian."]),
])
def test_only_a_reply_for_the_ear_is_to_be_written_as_people_speak(tmp_path, known, told):
    class Provider:
        async def stream(self, messages, *_args, **_kwargs):
            self.messages = messages
            yield ModelResult([])

    async def scenario():
        provider, said = Provider(), {"role": "user", "content": "Какая температура?"}
        tools = HomeTools(Home(), Store(tmp_path), "reader", **known)
        assert [event async for event in reply(provider, tools, [said])] == []
        after = provider.messages[provider.messages.index(said) + 1:]
        assert after == [{"role": "developer", "content": text} for text in told]

    asyncio.run(scenario())


def test_exact_read_does_not_depend_on_exposure_or_mcp(tmp_path):
    async def scenario():
        home = Home()
        tools = HomeTools(home, Store(tmp_path), "reader")
        result = await tools.run(
            "read_home", {"targets": [entity_handle(home.item)], "room": None, "entity_type": None}
        )
        assert result["source"] == "ha_registry"
        assert result["readings"][0]["state"] == "22"
        home.mcp.read.assert_not_awaited()

    asyncio.run(scenario())


def test_exposed_context_coverage_and_registry_fallback_are_explicit(tmp_path):
    async def scenario():
        home = Home()
        home.mcp.read.return_value = {
            "source": "ha_mcp",
            "coverage": "HA exposed entities only",
            "context": [],
        }
        tools = HomeTools(home, Store(tmp_path), "reader")
        arguments = {"targets": None, "room": "Study", "entity_type": "sensor"}
        assert (await tools.run("read_home", arguments))["coverage"] == "HA exposed entities only"
        home.mcp.read.assert_awaited_once_with({"area": "Study", "domain": "sensor"})
        home.mcp.read.side_effect = AppError("Unavailable", 503)
        fallback = await tools.run("read_home", arguments)
        assert fallback["source"] == "ha_registry" and len(fallback["readings"]) == 1
        home.read.assert_awaited_once()
        # Home Assistant's own summary would name its own units, whatever Settings chooses.
        home.mcp.read.reset_mock()
        home.units = Units(system="us")
        assert (await tools.run("read_home", arguments))["source"] == "ha_registry"
        home.mcp.read.assert_not_awaited()

    asyncio.run(scenario())


def test_mcp_failures_use_cooldown_without_repeated_connections(monkeypatch):
    calls = []

    class Client:
        def __init__(self, *args, **kwargs):
            calls.append("connect")

        def initialize(self):
            raise AppError("Integration is disabled", 503)

        def close(self):
            calls.append("close")

    monkeypatch.setattr("bratan_ai.mcp.ReadOnlyMCPClient", Client)

    async def scenario():
        client = HomeContextMCP("fixture")
        for _ in range(2):
            with pytest.raises(AppError):
                await client.read({})
        assert client.state == "unavailable" and calls == ["connect", "close"]

    asyncio.run(scenario())


def test_large_shared_memory_is_paginated_and_unapproved_entries_are_excluded(tmp_path):
    store = Store(tmp_path)
    knowledge = Knowledge(store)
    for index in range(35):
        knowledge.save(str(index) + "x" * 1900, "reader", "requested")
    shared = knowledge.save("A fact from another user", "other", "requested")
    pending = knowledge.save("Unapproved", "other", "imported", approved=False)
    context = knowledge.for_turn("anything", "reader")
    assert not context["memories_complete"] and context["memories_total"] == 36
    found, offset = [], 0
    while True:
        result = knowledge.read("household", offset=offset)
        found.extend(row["id"] for row in result["items"])
        if result["next_offset"] is None:
            break
        offset = result["next_offset"]
    assert len(set(found)) == 36 and shared in found and pending not in found
    assert knowledge.read("reader", shared)["text"] == "A fact from another user"
    with pytest.raises(AppError):
        knowledge.read("reader", pending)


def test_only_an_edited_prompt_is_stored_and_tool_optouts_survive_a_restart(tmp_path):
    def stored(store):
        with store.connect() as db:
            row = db.execute("SELECT value FROM setting WHERE name='text_prompt'").fetchone()
        return row and row[0]

    store = Store(tmp_path)
    assert stored(store) is None and store.settings()["text_prompt"] == TEXT_PROMPT
    store.save_settings(text_prompt="Custom instructions")
    assert Store(tmp_path).settings()["text_prompt"] == "Custom instructions"
    # Saving the default text again removes the override, so later defaults apply.
    store.save_settings(text_prompt=TEXT_PROMPT.strip())
    assert stored(store) is None and store.settings()["text_prompt"] == TEXT_PROMPT

    # A tool switched off under its old name stays off after an upgrade and a restart.
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    with closing(sqlite3.connect(legacy / "bratan.sqlite3")) as db, db:
        db.execute("CREATE TABLE tool_permission (name TEXT PRIMARY KEY, enabled INTEGER NOT NULL)")
        db.execute("INSERT INTO tool_permission VALUES ('home_request', 0)")
    assert not Knowledge(Store(legacy)).enabled("control_home")
    assert not Knowledge(Store(legacy)).enabled("control_home")


def test_security_domains_and_truncated_groups_are_not_writable():
    entity = Entity(
        "script.example",
        "script",
        "Example scene",
        "off",
        actions=(("on", "turn_on"), ("off", "turn_off")),
    )
    assert not capabilities(entity)
    group = Entity(
        "light.example",
        "group",
        "Group",
        "off",
        members_truncated=True,
        actions=(("on", "turn_on"), ("off", "turn_off")),
    )
    assert not capabilities(group)


@pytest.mark.parametrize(("written", "told"), [
    ("2026-12-31T00:22:00.226233+00:00", "2026-12-30T19:22:00.226233-05:00"),
    ("2026-07-09T06:17:29Z", "2026-07-09T02:17:29-04:00"),
    ("2026-12-31 00:22:00+00:00", "2026-12-30 19:22:00-05:00"),
    ("2026-12-30T19:30-05:00", "2026-12-30T19:30:00-05:00"),
    # Without an offset nobody knows whose time it is, and these two days do not exist there.
    ("2026-12-31T00:22:00", None), ("2026-02-30T10:00:00+00:00", None),
    ("0001-01-01T00:00:00+00:00", None)])
def test_a_moment_is_told_in_home_time(written, told):
    data = json.dumps({"rows": [{"start": written, "note": f"Since {written}."}]})
    assert in_home_time(data, "America/New_York") == data.replace(written, told or written)


def test_the_model_reads_what_tools_return_and_what_was_saved_in_home_time(tmp_path):
    moment, local = "2026-12-31T00:22:00+00:00", "2026-12-30T19:22:00-05:00"
    calls = [{"name": name, "call_id": name} for name in ("analyze_history", "web_search")]
    at_home, public = call_outputs(
        calls, {call["name"]: {"at": moment} for call in calls}, "America/New_York")
    assert json.loads(at_home["output"]) == {"at": local}
    assert json.loads(public["output"]) == {"at": moment}  # It may tell of another place.

    home, picture = Home(), {"type": "input_image", "image_url": "data:"}
    home.clock_context = lambda: {"now": local, "timezone": "America/New_York"}
    said = {"role": "user", "content": f"What was it at {moment}?"}
    saved = {"role": "user", "content": [{"type": "input_text", "text": moment}, picture]}
    context = asyncio.run(turn_context(
        object(), HomeTools(home, Store(tmp_path), "reader"), [saved, said]))
    assert context[-2:] == [
        {"role": "user", "content": [{"type": "input_text", "text": local}, picture]}, said]


def test_large_installations_do_not_expand_the_control_schema_without_bound(tmp_path):
    async def scenario():
        home = Home()
        tools = HomeTools(home, Store(tmp_path), "reader")
        tools.entities = [
            Entity(
                "light." + "example_" + str(i),
                str(i),
                "Light " + str(i),
                "off",
                actions=(("on", "turn_on"), ("off", "turn_off")),
            )
            for i in range(600)
        ]
        definition = next(d for d in tools.definitions() if d["name"] == "control_home")
        target = definition["parameters"]["properties"]["changes"]["items"]["properties"]["targets"]
        assert "enum" not in target["items"]
        found = await tools.find_entities({"query": "Light 599"})
        assert found["matches"][0]["handle"] == entity_handle(tools.entities[-1])

    asyncio.run(scenario())


@pytest.mark.parametrize("disable_during_turn", [False, True])
def test_every_round_lists_the_same_tools_and_allows_what_the_turn_permits(
    tmp_path, disable_during_turn
):
    """A stable tool list keeps the cached prompt prefix; tool_choice narrows what can run."""
    async def scenario():
        store = Store(tmp_path)
        journal = Journal(store)
        lamp = Entity("light.example", "lamp", "Lamp", "off", area="Study",
                      actions=(("on", "turn_on"), ("off", "turn_off")))
        home = Home()
        home.item = lamp
        rounds = []
        knowledge = Knowledge(store)

        class Provider:
            async def stream(self, context, allowed, **kwargs):
                rounds.append(([tool["name"] for tool in kwargs["definitions"]], set(allowed)))
                if len(rounds) == 1:
                    yield ModelResult([{"type": "function_call", "name": "control_home",
                                        "call_id": "one", "arguments": "{}"}])
                else:
                    yield ModelResult([])

        # The first turn of a voice conversation has no thread yet.
        tools = HomeTools(home, store, "household", knowledge=knowledge, journal=journal)

        async def run(*_):
            tools.action_issued = True
            if disable_during_turn:
                knowledge.set_tool("read_home", False)
            return {}

        tools.run = run
        events = [event async for event in reply(Provider(), tools,
                                                 [{"role": "user", "content": "Turn on the lamp"}])]
        assert events == []
        (first_list, first_allowed), (second_list, second_allowed) = rounds
        expected = [name for name in first_list
                    if not (disable_during_turn and name == "read_home")]
        assert second_list == expected and "recall_context" in first_list
        assert ("read_home" in second_allowed) != disable_during_turn
        assert "recall_context" not in first_allowed
        assert "control_home" in first_allowed and "control_home" not in second_allowed
        assert {"find_home_setup", "create_reminder"} <= set(first_list)
        assert not {"find_home_setup", "create_reminder"} & first_allowed

    asyncio.run(scenario())
