import asyncio
import inspect
import logging
import re
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from bratan_ai.assistant import (
    HOME_CHANGES,
    HomeTools,
    affected_entities,
    capture_camera_frame,
    change_batch,
    entity_handle,
    run_calls,
)
from bratan_ai.entities import Entity
from bratan_ai.errors import AppError
from bratan_ai.store import Store
from bratan_ai.tools import (
    FINAL_TOOLS,
    OPTIONAL_TOOLS,
    PUBLIC_TOOLS,
    REGISTRY,
    TOOLS,
    WRITE_TOOLS,
)
from test_discovery import Home, plan


def test_every_registered_tool_has_a_method_that_runs_it():
    for name in REGISTRY:
        assert inspect.iscoroutinefunction(getattr(HomeTools, name, None)), name


@pytest.mark.parametrize(("name", "told"), [
    ("read_home", "Do not repeat the call."),
    ("control_home", "It is unknown whether it changed anything: tell the user that.")])
def test_a_defect_of_one_tool_leaves_the_others_their_results(
        tmp_path, monkeypatch, caplog, name, told):
    monkeypatch.setattr(HomeTools, name, AsyncMock(side_effect=KeyError("private")))
    tools = HomeTools(Home(), Store(tmp_path), "user")
    outputs = asyncio.run(run_calls(tools, [
        {"call_id": tool, "name": tool, "arguments": "{}"} for tool in (name, "find_entities")]))
    assert outputs[name]["error"].endswith(told) and "private" not in outputs[name]["error"]
    assert "error" not in outputs["find_entities"]
    assert f"The tool {name} failed" in caplog.text and "KeyError" in caplog.text


def test_a_turn_with_every_capability_is_offered_every_tool(tmp_path):
    home = SimpleNamespace(setup_mcp=object(), analysis_statistics=object(),
                           analysis_segments=object())
    tools = HomeTools(home, Store(tmp_path), "user", knowledge=SimpleNamespace(
        enabled=lambda name: True), journal=object(), reminders=object(), promises=object(),
                      admin_setup=True)
    tools.search = object()
    tools.maps = object()
    tools.google = SimpleNamespace(ready=lambda: True)
    tools.store.replace_maps_key("fixture-google-maps-key-not-real")
    tools.store.save_settings(maps_llm_verified=1)
    assert tools.available() == set(REGISTRY) - {"more_tools"}  # That is for a part of them.
    bare = HomeTools(SimpleNamespace(setup_mcp=None, analysis_statistics=None,
                                     analysis_segments=None), Store(tmp_path), "user")
    assert bare.available() == {"find_entities", "read_home", "control_home", "request_camera"}


def test_tools_keep_one_order_and_names():
    assert [tool["name"] for tool in TOOLS] == list(REGISTRY)
    assert WRITE_TOOLS == {
        "update_device_setup", "update_room_setup", "control_home", "request_camera",
        "propose_memory", "create_reminder", "update_reminder", "create_promise",
        "run_promise", "cancel_promise",
    }
    assert PUBLIC_TOOLS == {"web_search", "search_places", "lookup_weather", "google_answer"}
    assert OPTIONAL_TOOLS == {"search_places", "lookup_weather", "google_answer", "more_tools"}
    assert FINAL_TOOLS == {"google_answer"} == {
        name for name, tool in REGISTRY.items() if not tool.on}


@pytest.mark.parametrize("name", REGISTRY)
def test_only_a_tool_that_changes_something_waits_for_the_end_of_a_spoken_request(tmp_path, name):
    """Those that change the home check their call first (test_home_changes)."""
    async def scenario():
        tools = HomeTools(Home(), Store(tmp_path), "reader")
        waits = name in WRITE_TOOLS - HOME_CHANGES
        tools._run, tools.write_gate = AsyncMock(return_value={"status": "ok"}), asyncio.Event()
        running = asyncio.create_task(tools.run(name, {}))
        await asyncio.sleep(0)
        assert running.done() is not waits and tools._run.await_count == (not waits)
        tools.write_gate.set()
        assert await running == {"status": "ok"}

    asyncio.run(scenario())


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
                     "model event=tool name=control_home outcome=ok devices=2 ms=",
                     "model event=tool name=read_home outcome=ok devices=1 ms=",
                     "model event=tool name=web_search outcome=error devices=0 ms=",
                     "model event=tool name=search_places outcome=partial devices=0 ms="]


LAMP = Entity("light.example_a", "lamp", "Lamp", "off", area="Attic",
              actions=(("on", "turn_on"), ("off", "turn_off")))
SWITCH = Entity("switch.example_a", "switch", "Switch", "off",
                actions=(("on", "turn_on"), ("off", "turn_off")))
CAMERA = Entity("camera.example_a", "camera", "Camera", "idle", device_id="device")
UNKNOWN = "e_unknown"


@pytest.mark.parametrize(("name", "arguments", "refusal"), [
    ("find_entities", {"query": 7}, "short strings or null"),
    ("find_entities", {"offset": -1}, "nonnegative page offset"),
    ("read_home", {"targets": []}, "1–32 distinct exact handles"),
    ("read_home", {"targets": [UNKNOWN]}, "reference is unavailable"),
    ("read_home", {"room": 7}, "known room and entity type"),
    ("read_home", {"room": "Cellar"}, "exact room/type values"),
    ("control_home", {"changes": ["the lamp"]}, "structured home changes"),
    ("recall_context", {"offset": -1}, "saved observation id"),
    ("request_camera", {"handle": UNKNOWN}, "exact discovered entity handle"),
    ("request_camera", {"handle": entity_handle(LAMP)}, "Choose a camera entity"),
    ("request_camera", {"handle": entity_handle(CAMERA), "power_handle": UNKNOWN},
     "power switch is unavailable"),
    ("request_camera", {"handle": entity_handle(CAMERA), "power_handle": entity_handle(LAMP)},
     "individual switch with a turn-on action"),
    ("request_camera", {"handle": entity_handle(CAMERA), "power_handle": entity_handle(SWITCH)},
     "Bind this camera to its power control"),
])
def test_a_tool_refuses_arguments_it_cannot_use(tmp_path, name, arguments, refusal):
    tools = HomeTools(Home(LAMP, SWITCH, CAMERA), Store(tmp_path), "reader")
    with pytest.raises(AppError, match=refusal):
        asyncio.run(getattr(tools, name)(arguments))


@pytest.mark.parametrize(("changes", "power", "refusal"), [
    ({"camera_power": "other"}, SWITCH, "configured in Inventory"),
    ({"camera_power": "gone"}, None, "power control is unavailable"),
    ({"state": "off"}, None, "off or unavailable"),
    ({}, replace(SWITCH, device_id="device"), "power control is blocked")])
def test_a_camera_that_cannot_be_turned_on_is_not_asked_for(tmp_path, changes, power, refusal):
    camera, store = replace(CAMERA, **changes), Store(tmp_path)
    store.save_control_permission("switch", "", "block")
    tools = HomeTools(Home(camera, *([power] if power else [])), store, "reader")
    with pytest.raises(AppError, match=refusal):
        asyncio.run(tools.request_camera({
            "handle": entity_handle(camera),
            "power_handle": entity_handle(power) if power else None}))
    assert tools.proposal is None


@pytest.mark.parametrize(("switch", "failures", "tries"), [
    (None, 1, 1), (replace(SWITCH, device_id="device"), 2, 3),
    (replace(SWITCH, device_id="device"), 3, 3)])
def test_a_camera_that_was_just_turned_on_gets_time_for_its_first_frame(
        tmp_path, monkeypatch, switch, failures, tries):
    monkeypatch.setattr("bratan_ai.assistant.asyncio.sleep", AsyncMock())
    store, home = Store(tmp_path), Home(CAMERA, *([switch] if switch else []))
    home.snapshot = AsyncMock(side_effect=[AppError("No frame.", 502)] * failures + [b"frame"])
    capture = capture_camera_frame(home, store, CAMERA, switch)
    if failures < tries:
        assert asyncio.run(capture) == b"frame"
    else:
        with pytest.raises(AppError, match="No frame"):
            asyncio.run(capture)
    assert home.snapshot.await_count == tries


def test_a_plan_is_checked_against_the_home_as_it_is_now(tmp_path):
    group = replace(LAMP, id="light.example_all", identity="all",
                    members=(LAMP.id, "light.example_gone"))
    twice = replace(group, members=(LAMP.id, LAMP.id))
    home, store = Home(LAMP, group, CAMERA), Store(tmp_path)
    for device, refusal in ((replace(LAMP, area="Study"), "changed"),
                            (group, "Resolve group members")):
        with pytest.raises(AppError, match=refusal):
            asyncio.run(change_batch(home, store, [(device, "on")]))
    with pytest.raises(AppError, match="full device scope is unavailable"):
        affected_entities(group, home.entities)
    assert affected_entities(twice, home.entities) == [twice, LAMP]
    store.save_control_permission("camera", "", "block")
    with pytest.raises(AppError, match="Camera permissions changed"):
        asyncio.run(capture_camera_frame(home, store, CAMERA, None))


def test_a_home_too_large_to_show_whole_asks_for_less(tmp_path):
    lamps = [replace(LAMP, id=f"light.example_n{number}", identity=str(number))
             for number in range(33)]
    home = Home(*lamps)
    tools = HomeTools(home, Store(tmp_path), "reader")
    assert asyncio.run(tools.read_home({}))["status"] == "needs_narrowing"
    home.mcp = SimpleNamespace(read=AsyncMock(return_value={"text": "x" * 24_000}))
    assert asyncio.run(tools.read_home({}))["status"] == "needs_narrowing"
    found = asyncio.run(tools.find_entities({"device": "Another device"}))
    assert not found["matches"]
    home.read = AsyncMock(return_value=None)
    with pytest.raises(AppError, match="This entity is unavailable"):
        asyncio.run(tools.reading(lamps[0]))


def test_a_search_turned_off_meanwhile_is_not_made(tmp_path):
    tools = HomeTools(Home(), Store(tmp_path), "reader")
    tools.search = None
    assert asyncio.run(tools.web_search({"query": "news"})) == {"error": "Web search is disabled."}


def test_one_saved_picture_is_recalled_at_a_time(tmp_path):
    picture = {"type": "input_image"}
    journal = SimpleNamespace(recall=lambda *_: {"content": [picture]})
    tools = HomeTools(Home(), Store(tmp_path), "reader", journal=journal, thread_id="thread")
    asyncio.run(tools.recall_context({"observation_id": 1}))
    assert tools.attachments == [picture]
    with pytest.raises(AppError, match="one saved image"):
        asyncio.run(tools.recall_context({"observation_id": 1}))
