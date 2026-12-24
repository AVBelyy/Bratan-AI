import asyncio
import inspect
import logging
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from bratan_ai.assistant import HomeTools
from bratan_ai.entities import Entity
from bratan_ai.errors import AppError
from bratan_ai.store import Store
from bratan_ai.tools import REGISTRY, TOOLS, WRITE_TOOLS
from test_discovery import Home, plan


def test_every_registered_tool_has_a_method_that_runs_it():
    for name in REGISTRY:
        assert inspect.iscoroutinefunction(getattr(HomeTools, name, None)), name


def test_a_turn_with_every_capability_is_offered_every_tool(tmp_path):
    home = SimpleNamespace(setup_mcp=object(), analysis_statistics=object(),
                           analysis_segments=object())
    tools = HomeTools(home, Store(tmp_path), "user", knowledge=SimpleNamespace(
        enabled=lambda name: True), journal=object(), reminders=object(), admin_setup=True)
    tools.search = object()
    tools.maps = object()
    tools.store.replace_maps_key("fixture-google-maps-key-not-real")
    tools.store.save_settings(maps_llm_verified=1)
    assert tools.available() == set(REGISTRY)
    bare = HomeTools(SimpleNamespace(setup_mcp=None, analysis_statistics=None,
                                     analysis_segments=None), Store(tmp_path), "user")
    assert bare.available() == {"find_entities", "read_home", "control_home", "request_camera"}


def test_tools_keep_one_order_and_names():
    assert [tool["name"] for tool in TOOLS] == list(REGISTRY)
    assert WRITE_TOOLS == {
        "update_device_setup", "update_room_setup", "control_home", "request_camera",
        "propose_memory", "create_reminder", "update_reminder",
    }


def test_the_log_names_each_tool_with_its_devices_and_time_but_not_its_content(tmp_path, caplog):
    lamps = [Entity(entity, entity[-1], "Secret lamp", "off", area="Attic",
                    actions=(("on", "turn_on"), ("off", "turn_off")))
             for entity in ("light.example_a", "light.example_b")]
    tools = HomeTools(Home(*lamps), Store(tmp_path), "reader")
    tools.home.change = AsyncMock(return_value=[{"outcome": "verified", "state": "on"},
                                                {"outcome": "sent", "state": "off"}])
    tools.store.save_control_permission("light", "", "allow")
    both = plan(lamps[0])
    both["changes"] += plan(lamps[1])["changes"]

    async def scenario():
        with pytest.raises(AppError):
            await tools.run("control_home", {"changes": []})
        await tools.run("control_home", both)
        await tools.run("read_home", {"targets": plan(lamps[0])["changes"][0]["targets"],
                                      "room": None, "entity_type": None})
        await tools.run("web_search", {"query": "Secret"})  # Not offered to this turn.
        tools._run = AsyncMock(return_value={"status": "partial", "error": None, "data": {}})
        await tools.run("search_places", {"query": "Secret"})

    with caplog.at_level(logging.INFO, logger="uvicorn.error.model"):
        asyncio.run(scenario())
    lines = [re.sub(r"ms=\d+$", "ms=", record.getMessage()) for record in caplog.records]
    assert lines == ["model event=tool name=control_home outcome=failed devices=0 ms=",
                     "model event=tool name=control_home outcome=ok devices=2 late=1 ms=",
                     "model event=tool name=read_home outcome=ok devices=1 ms=",
                     "model event=tool name=web_search outcome=error devices=0 ms=",
                     "model event=tool name=search_places outcome=partial devices=0 ms="]
