import asyncio
from unittest.mock import AsyncMock

import pytest
from bratan_ai.assistant import HomeTools, entity_handle
from bratan_ai.controls import capabilities
from bratan_ai.errors import AppError
from bratan_ai.home import Entity
from bratan_ai.knowledge import Knowledge
from bratan_ai.mcp import HomeContextMCP
from bratan_ai.prompts import PREVIOUS_TEXT_PROMPT, TEXT_PROMPT
from bratan_ai.store import Store


class Home:
    def __init__(self):
        self.item = Entity(
            "sensor.example", "fixture", "Room sensor", "22", unit="°C", area="Study"
        )
        self.mcp = type("MCP", (), {"read": AsyncMock()})()
        self.read = AsyncMock(return_value=self.item)

    async def catalog(self):
        return [self.item]


def test_exact_read_does_not_depend_on_exposure_or_mcp(tmp_path):
    async def scenario():
        home = Home()
        tools = HomeTools(home, Store(tmp_path), "reader", False)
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
        tools = HomeTools(home, Store(tmp_path), "reader", False)
        arguments = {"targets": None, "room": "Study", "entity_type": "sensor"}
        assert (await tools.run("read_home", arguments))["coverage"] == "HA exposed entities only"
        home.mcp.read.assert_awaited_once_with({"area": "Study", "domain": "sensor"})
        home.mcp.read.side_effect = AppError("Unavailable", 503)
        fallback = await tools.run("read_home", arguments)
        assert fallback["source"] == "ha_registry" and len(fallback["readings"]) == 1
        home.read.assert_awaited_once()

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


def test_large_knowledge_is_paginated_and_private_entries_stay_private(tmp_path):
    store = Store(tmp_path)
    knowledge = Knowledge(store)
    for index in range(35):
        knowledge.save(str(index) + "x" * 1900, "reader", "requested")
    hidden = knowledge.save("Private", "other", "requested")
    context = knowledge.for_turn("anything", "reader")
    assert not context["memories_complete"] and context["memories_total"] == 35
    found, offset = [], 0
    while True:
        result = knowledge.read("reader", "memory", offset=offset)
        found.extend(row["id"] for row in result["items"])
        if result["next_offset"] is None:
            break
        offset = result["next_offset"]
    assert len(set(found)) == 35 and hidden not in found
    with pytest.raises(AppError):
        knowledge.read("reader", "memory", hidden)
    text = "---\nname: large-skill\ndescription: Long procedure\n---\n" + "A" * 33_000
    knowledge.import_skill(text)
    loaded, offset = "", 0
    while True:
        result = knowledge.read("reader", "skill", "large-skill", offset)
        loaded += result["instructions"]
        if result["next_offset"] is None:
            break
        offset = result["next_offset"]
    assert loaded == text


def test_upgrade_preserves_custom_prompts_and_existing_tool_optouts(tmp_path):
    store = Store(tmp_path)
    with store.connect() as db:
        db.execute("UPDATE setting SET value=? WHERE name='text_prompt'", (PREVIOUS_TEXT_PROMPT,))
    assert Store(tmp_path).settings()["text_prompt"] == TEXT_PROMPT
    with store.connect() as db:
        db.execute("UPDATE setting SET value='Custom instructions' WHERE name='text_prompt'")
    assert Store(tmp_path).settings()["text_prompt"] == "Custom instructions"
    Knowledge(store).toggle("tool", "home_request", False)
    knowledge = Knowledge(Store(tmp_path))
    assert not knowledge.enabled("control_home")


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


def test_fresh_timestamps_are_rendered_in_ha_timezone_with_dst_offsets():
    from bratan_ai.context import local_reading

    result = local_reading(
        {
            "last_changed": "2026-12-09T06:17:29+00:00",
            "ha_updated_at": "2026-07-09T06:17:29+00:00",
            "retrieved_at": "2026-12-09T14:20:00+00:00",
        },
        "America/New_York",
    )
    assert result["last_changed"] == "2026-12-09T01:17:29-05:00"
    assert result["ha_updated_at"] == "2026-07-09T02:17:29-04:00"
    assert result["retrieved_at"] == "2026-12-09T09:20:00-05:00"
    assert result["timezone"] == "America/New_York"


def test_large_installations_do_not_expand_the_control_schema_without_bound(tmp_path):
    async def scenario():
        home = Home()
        tools = HomeTools(home, Store(tmp_path), "reader", False)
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
