"""Evidence survives turns and restarts without depending on debug traces."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bratan_ai.assistant import HomeTools, entity_handle, reply
from bratan_ai.discovery import DiscoveryProfile
from bratan_ai.errors import AppError
from bratan_ai.home import Entity, HomeAssistant
from bratan_ai.journal import HOUSEHOLD, Journal
from bratan_ai.provider import ModelResult
from bratan_ai.store import Store
from bratan_ai.web import create_app, describe_frame
from test_app import HTTP


def run(awaitable):
    return asyncio.run(awaitable)


def measurement():
    # An unregistered dashboard helper, with no room, device or device class.
    return Entity(
        "sensor.example_pet_visits_today", "unregistered:sensor.example_pet_visits_today", "Visits today", "3",
        unit="visits", dashboard=("overview/pet-care",),
    )


class Home:
    def __init__(self, *entities):
        self.entities = list(entities)
        self.read = AsyncMock(side_effect=lambda _: self.entities[0])

    async def catalog(self):
        return self.entities

    async def discovery_profile(self):
        return DiscoveryProfile(self.entities)


def test_custom_measurements_are_discoverable_and_readable_across_turns(tmp_path):
    async def scenario():
        store, item = Store(tmp_path), measurement()
        home = Home(item)
        first = HomeTools(home, store, "reader", False)
        context = first.home_context(await home.discovery_profile())
        assert context["entities"][0][0] == entity_handle(item)
        assert context["entities"][0][1] == item.name
        found = await first.run("find_entities", {"query": "visits today"})
        assert found["total"] == 1
        handle = found["matches"][0]["handle"]
        assert (await first.run("find_entities", {"query": "pet-care"}))["total"] == 1
        second = HomeTools(home, store, "reader", False)
        home.entities = [Entity(item.id, item.identity, item.name, "4", unit="visits")]
        reading = await second.run("read_state", {"handle": handle})
        assert reading["state"] == "4"
        assert reading["retrieved_at"]
        assert "error" in await second.run("propose_on_off", {"handle": handle, "state": "on"})

    run(scenario())


def test_chat_replays_original_tool_data_with_debug_disabled(tmp_path):
    item = measurement()

    class Model:
        async def stream(self, context, deep, allowed, *, debug, definitions=None):
            del deep, debug
            question = next(m["content"] for m in reversed(context)
                            if m.get("role") == "user" and isinstance(m.get("content"), str))
            if question == "And what was that exact value?":
                assert "recall_context" in allowed
                saved = [part["text"] for m in context if isinstance(m.get("content"), list)
                         for part in m["content"] if part["type"] == "input_text"]
                assert any('"state": "3"' in text and item.id in text for text in saved)
                yield "The saved reading was 3 visits."
                yield ModelResult([])
            elif any(m.get("type") == "function_call_output" for m in context):
                yield "I found the counter."
                yield ModelResult([])
            else:
                yield ModelResult([{"type": "function_call", "name": "read_state",
                                    "call_id": "read", "arguments": json.dumps({
                                        "handle": entity_handle(item),
                                    })}])

    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            runtime.home, runtime.provider = Home(item), Model()
            client = HTTP(app)
            _, raw = await client.post("/api/threads", {})
            thread = json.loads(raw)["id"]
            _, raw = await client.post("/api/chat", {
                "thread_id": thread, "request_id": "first", "text": "Read the daily counter",
            })
            assert b'"type": "error"' not in raw
            runtime.journal = Journal(Store(tmp_path))
            _, raw = await client.post("/api/chat", {
                "thread_id": thread, "request_id": "second", "text": "And what was that exact value?",
            })
            assert b"The saved reading was 3 visits." in raw
            runtime.home.read.assert_awaited_once()

    run(scenario())


def test_camera_follow_up_gets_same_image_after_restart_without_new_capture(tmp_path):
    async def scenario():
        store = Store(tmp_path)
        journal = Journal(store)
        thread = journal.create("reader")["id"]
        turn, _ = journal.start(thread, "reader", "text", "Describe the camera", "one")
        journal.finish(turn, "Please confirm the frame.", completed=True)

        class CameraModel:
            async def stream(self, context, deep, allowed, *, debug, definitions=None):
                yield "An animal is on the rug."
                yield ModelResult([])

        app = SimpleNamespace(journal=journal, provider=CameraModel())
        await describe_frame(app, (b"fixture-image", "image/png"), "Describe the camera", turn_id=turn)
        reopened = Journal(Store(tmp_path))
        question = "What is the animal doing in the camera, asleep or sitting?"
        next_turn, context = reopened.start(thread, "reader", "text", question, "two")
        camera = Entity("camera.example", "camera-id", "Example camera", "idle")
        tools = HomeTools(Home(camera), store, "reader", False, request_text=question,
                          journal=reopened, thread_id=thread)

        class FollowUpModel:
            async def stream(self, context, deep, allowed, *, debug, definitions=None):
                frames = [p for m in context if isinstance(m.get("content"), list)
                          for p in m["content"] if p["type"] == "input_image"]
                assert len(frames) == 1
                assert frames[0]["image_url"].endswith("Zml4dHVyZS1pbWFnZQ==")
                yield "It is sitting in the saved frame."
                yield ModelResult([])

        events = [event async for event in reply(FollowUpModel(), tools, context, False)]
        assert events[-1] == ("delta", "It is sitting in the saved frame.")
        assert tools.proposal is None
        reopened.finish(next_turn, events[-1][1], completed=True)
        with pytest.raises(AppError):
            reopened.recent_context(thread, HOUSEHOLD)
        assert "input_image" not in json.dumps(reopened.recent_context(thread, "reader"))

    run(scenario())


def test_recalling_an_older_image_replaces_the_automatically_included_frame(tmp_path):
    async def scenario():
        store, journal = Store(tmp_path), Journal(Store(tmp_path))
        thread = journal.create("reader")["id"]
        for name in ("earlier", "latest"):
            turn, _ = journal.start(thread, "reader", "text", "Describe " + name, name)
            journal.finish(turn, "An image.", completed=True)
            journal.append_observation(turn, name, {
                "result": {"label": name},
                "content": [{"type": "input_image", "image_url": "data:image/png;base64," + name}],
            })
        earlier = journal.recall(thread, "reader")["observations"][-1]["id"]
        _, context = journal.start(thread, "reader", "text", "Look at the earlier frame", "follow-up")

        class Model:
            async def stream(self, context, deep, allowed, *, debug, definitions=None):
                if not any(m.get("type") == "function_call_output" for m in context):
                    yield ModelResult([{"type": "function_call", "name": "recall_context",
                                        "call_id": "recall", "arguments": json.dumps({
                                            "observation_id": earlier, "offset": None,
                                        })}])
                else:
                    images = [p for m in context if isinstance(m.get("content"), list)
                              for p in m["content"] if p["type"] == "input_image"]
                    assert len(images) == 1
                    assert images[0]["image_url"].endswith("earlier")
                    yield "The earlier frame."
                    yield ModelResult([])

        tools = HomeTools(Home(), store, "reader", False, journal=journal, thread_id=thread)
        events = [event async for event in reply(Model(), tools, context, False)]
        assert events[-1] == ("delta", "The earlier frame.")

    run(scenario())


def test_partial_search_never_authorizes_a_device_change(tmp_path):
    async def scenario():
        light = Entity("light.example_lamp", "lamp-id", "Example lamp", "off",
                       actions=(("on", "turn_on"), ("off", "turn_off")))
        tools = HomeTools(Home(light), Store(tmp_path), "reader", False,
                          request_text="Turn on the missing lamp")
        results = await tools.run("find_entities", {"query": "missing lamp"})
        assert results["total"] == 0
        results = await tools.run("find_entities", {"query": "lamp"})
        match = results["matches"][0]
        assert "action_candidate" not in results
        assert "error" in await tools.run("propose_on_off", {"handle": match["handle"], "state": "on"})
        exact = await tools.run("find_entities", {"query": "missing lamp", "action": "on"})
        assert exact["total"] == 0
        assert "action_candidate" not in exact

    run(scenario())


def test_model_can_request_a_new_camera_frame_but_only_as_a_review(tmp_path):
    async def scenario():
        camera = Entity("camera.example", "camera-id", "Example camera", "idle")
        tools = HomeTools(Home(camera), Store(tmp_path), "reader", False,
                          request_text="Take a new frame")
        result = await tools.run("request_camera", {"handle": entity_handle(camera)})
        assert result["status"] == "waiting_for_user_confirmation"
        assert tools.proposal.camera
        assert tools.proposal.entity == camera

    run(scenario())


def test_older_evidence_can_be_recalled_with_thread_access_checks(tmp_path):
    store, item = Store(tmp_path), measurement()
    journal = Journal(store)
    thread = journal.create("reader")["id"]
    turn, _ = journal.start(thread, "reader", "text", "Read the history", "one")
    history = {"samples": [{"state": str(index), "time": "fixture"} for index in range(1000)]}
    journal.finish(turn, "History read.", completed=True, observations=[{
        "source": "read_history", "data": {"result": history},
    }])
    _, context = journal.start(thread, "reader", "text", "Compare the samples", "two")
    assert "recall_context" in json.dumps(context)
    assert len(json.dumps(context)) < 30_000
    identifier = journal.recall(thread, "reader")["observations"][0]["id"]
    tools = HomeTools(Home(item), store, "reader", False, journal=journal, thread_id=thread)
    result = run(tools.run("recall_context", {"observation_id": identifier}))
    assert result["result"] == history
    other = journal.create("reader")["id"]
    with pytest.raises(AppError):
        journal.recall(other, "reader", identifier)
    with pytest.raises(AppError):
        journal.recall(thread, "other", identifier)
    with pytest.raises(AppError):
        journal.edit(thread, "reader", "rename")
    journal.edit(thread, "reader", "delete")
    with pytest.raises(AppError):
        journal.recall(thread, "reader", identifier)
    journal.edit(thread, "reader", "restore")
    assert journal.recall(thread, "reader", identifier)["result"] == history


def test_history_preserves_exact_summary_and_calendar_boundaries(tmp_path):
    async def scenario():
        home, item = HomeAssistant("fixture"), measurement()
        home.read = AsyncMock(return_value=item)
        end = datetime.now(UTC) - timedelta(days=1)
        start = end - timedelta(hours=24)
        readings = [{"state": "99" if i == 1 else str(i % 5),
                     "last_changed": (start + timedelta(minutes=i)).isoformat()} for i in range(80)]
        calls = []

        def fetch(path, *, maximum, params):
            calls.append((path, params))
            return json.dumps([readings]).encode(), "application/json"

        home.fetch_core = fetch
        result = await home.history(item, start=start.isoformat(), end=end.isoformat())
        assert len(result["samples"]) == 24
        assert result["summary"]["max"] == 99
        assert result["summary"]["last"]["state"] == readings[-1]["state"]
        assert result["total_samples"] == 80
        assert result["samples_downsampled"]
        assert result["summary_scope"] == "all_returned_states"
        assert "truncated" not in result
        assert calls[0][1]["end_time"] == end.isoformat()
        assert calls[0][0].endswith(start.isoformat())
        with pytest.raises(AppError):
            await home.history(item, start="2020-01-01T00:00:00", end=end.isoformat())

    run(scenario())


def test_interrupted_live_request_and_evidence_survive_followup_and_restart(tmp_path):
    store = Store(tmp_path)
    journal = Journal(store)
    thread = journal.create("reader")["id"]
    turn, _ = journal.start(thread, "reader", "live", "Remember the office sensor", "one")
    journal.finish(turn, "Backend timed out after saving the preference.", completed=False,
                   observations=[{"source": "memory", "data": {"result": {"status": "saved"}}}])
    journal = Journal(Store(tmp_path))
    _, context = journal.start(thread, "reader", "live", "Did you save it?", "two")
    assert any(m.get("content") == "Remember the office sensor" for m in context)
    assert any("[Request interrupted;" in str(m.get("content")) for m in context)
    assert '"status": "saved"' in json.dumps(context, ensure_ascii=False).replace('\\"', '"')
