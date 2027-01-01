"""The dashboard's requests: what each refuses, saves and answers, and how a failure is told."""

import asyncio
import io
import json
import zipfile
from dataclasses import replace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from bratan_ai.entities import Entity
from bratan_ai.errors import AppError
from bratan_ai.home import HomeAssistant
from bratan_ai.options import Options
from bratan_ai.provider import DebugFrame, ModelResult
from bratan_ai.settings import SETTINGS
from bratan_ai.wake_check import WakeChecker
from bratan_ai.web import create_app
from bratan_ai.web_voice import SUPERVISOR_PEER, VOICE_PROTOCOL
from test_app import HTTP

LAMP = Entity("light.example_lamp", "lamp", "Lamp", "off", area="Study",
              actions=(("on", "turn_on"), ("off", "turn_off")))
CAMERA = Entity("camera.example", "camera", "Camera", "idle")


class Dashboard(HTTP):
    """The page that a Home Assistant administrator has open."""

    async def request(self, path, payload=None, headers=None, **options):
        if headers is None:
            headers = (b"x-remote-user-id", b"admin"), (b"x-bratan-request", b"1")
        return await super().request(path, payload, headers, **options)

    async def post(self, path, payload):
        status, body = await self.request(path, payload)
        return status, json.loads(body) if body else None

    async def get(self, path, query=b""):
        status, body = await self.request(path, query=query)
        return status, json.loads(body)

    async def ask(self, **payload):
        """The events of the assistant's reply."""
        _, body = await self.request("/api/chat", payload)
        return [json.loads(line) for line in body.splitlines()]


def visit(tmp_path, steps, *, demo=True, **options):
    """Run steps(client, runtime) against the demo, or the app as Home Assistant runs it."""
    async def scenario():
        app = create_app(tmp_path, "" if demo else "fixture", demo=demo, **options)
        with patch.object(HomeAssistant, "watch", AsyncMock()):
            async with app.router.lifespan_context(app):
                runtime = app.state.runtime
                if not demo:
                    runtime.home.is_admin = AsyncMock(return_value=True)
                    runtime.home.refresh = AsyncMock()
                    runtime.home.catalog = AsyncMock(return_value=[LAMP, CAMERA])
                return await steps(
                    Dashboard(app, "127.0.0.1" if demo else SUPERVISOR_PEER), runtime)
    return asyncio.run(scenario())


JSON = ((b"content-type", b"application/json"), (b"x-bratan-request", b"1"))


@pytest.mark.parametrize(("headers", "body", "status", "error"), [
    (JSON[1:], b"{}", 415, "Expected a JSON request."),
    (JSON, b"{", 400, "The request contains invalid JSON."),
    (JSON, b"\xff", 400, "The request contains invalid JSON."),
    (JSON, b"[]", 400, "Expected a JSON object."),
    (JSON, b" " * 200_000, 413, "The request is too large."),
])
def test_a_request_that_is_no_json_object_is_refused(tmp_path, headers, body, status, error):
    answer, raw = visit(tmp_path, lambda client, _: client.request(
        "/api/settings", headers=headers, body=body))
    assert (answer, json.loads(raw)["error"]) == (status, error)


@pytest.mark.parametrize(("change", "status"), [
    ({"identity": 7}, 400), ({"label": "x" * 121}, 400), ({"note": 7}, 400),
    ({"identity": "unknown"}, 404), ({"camera_power": "demo-1"}, 400), ({"reset": True}, 204)])
def test_a_name_for_a_device_is_checked_and_can_be_taken_back(tmp_path, change, status):
    named = {"identity": "demo-1", "label": "Lab", "area": "Lab", "note": ""}

    async def steps(client, runtime):
        assert (await client.post("/api/inventory", named))[0] == 204
        answer, _ = await client.post("/api/inventory", {**named, **change})
        return answer, len(runtime.inventory.view()["overrides"])

    assert visit(tmp_path, steps) == (status, status != 204)


ASKED = {"role": "user", "content": "Hello"}


@pytest.mark.parametrize(("path", "payload", "status", "error"), [
    ("chat", {"messages": []}, 400, "Enter a message or start a new chat."),
    ("chat", {"messages": ["Hello"]}, 400, "Invalid conversation."),
    ("chat", {"messages": [{**ASKED, "role": "system"}]}, 400, "Invalid conversation."),
    ("chat", {"messages": [{**ASKED, "content": " "}]}, 400, "1 to 2,000 characters"),
    ("chat", {"messages": [{**ASKED, "role": "assistant"}]}, 400, "must come from the user"),
    ("chat", {"thread_id": "a", "request_id": 7}, 400, "Invalid conversation request."),
    ("chat", {"thread_id": "a", "request_id": "b"}, 400, "Enter a message."),
    ("control-permissions", {"domain": "light", "default_target": "gone"}, 400, "same type"),
    ("control-permissions", {"domain": "light", "area": "", "mode": "maybe"}, 400, "permission"),
    ("control-permissions", {"domain": "light", "area": "Cellar", "mode": "allow"}, 400,
     "Choose a discovered Home Assistant room."),
    ("review", {"id": 7}, 400, "Invalid review request."),
    ("tools", {"name": "fly", "enabled": True}, 400, "Choose a valid tool"),
    ("reminders", {"operation": "postpone"}, 400, "Choose cancel or done."),
    ("key", {}, 400, "Enter an OpenAI API key."),
    ("speech-key/elevenlabs", {}, 400, "Enter an API key."),
    ("speech-key/unknown", {}, 404, "Unknown speech provider."),
    ("maps-key", {}, 400, "Enter a Google Maps API key."),
    ("admin-key", {}, 400, "Enter an OpenAI Admin key."),
    ("provider-prices/unknown", {"refresh": True}, 400, "no automatic price source"),
    ("provider-prices/elevenlabs", {"component": "smell"}, 400, "Unknown provider meter."),
    ("settings", {"languages": 7}, 400, SETTINGS["languages"].message),
    ("settings", {"text_prompt": " "}, 400, SETTINGS["text_prompt"].message),
    ("settings", {"reply_voice": "another"}, 400, "Add an OpenAI API key"),
    ("satellites", {"speaker_entity": "assist_satellite.example"}, 400, "Enable the satellite"),
    ("satellites", {"label": "Study"}, 400, "Enable the satellite"),
])
def test_a_request_that_makes_no_sense_is_refused_with_its_reason(
        tmp_path, path, payload, status, error):
    answer, body = visit(tmp_path, lambda client, _: client.post("/api/" + path, payload),
                         demo=False)
    assert answer == status and error in body["error"]


def test_the_demo_takes_no_key_of_a_speech_provider(tmp_path):
    status, body = visit(tmp_path, lambda client, _: client.post(
        "/api/speech-key/elevenlabs", {"key": "fixture"}))
    assert status == 403 and "does not accept credentials" in body["error"]


def test_the_home_and_its_permissions_are_shown_and_saved(tmp_path):
    async def steps(client, runtime):
        _, home = await client.get("/api/home")
        assert [(row["name"], row["writable"], row["supports_on_off"])
                for row in home["entities"]] == [("Lamp", True, True), ("Camera", False, False)]
        for change in ({"domain": "light", "default_target": "lamp"},
                       {"domain": "light", "area": "Study", "mode": "allow"},
                       {"domain": "light", "area": "", "mode": "block"},
                       {"domain": "light", "area": "", "mode": "inherit"}):
            assert (await client.post("/api/control-permissions", change))[0] == 204
        _, saved = await client.get("/api/control-permissions")
        assert saved["rules"] == [{"domain": "light", "area": "Study", "mode": "allow"}]
        assert saved["defaults"] == {"light": "lamp"} and "camera" in saved["types"]
        assert [row["identity"] for row in saved["targets"]] == ["lamp"]

    visit(tmp_path, steps, demo=False)


def test_a_home_assistant_that_cannot_name_its_administrators_shows_nothing(tmp_path):
    async def steps(client, runtime):
        runtime.home.is_admin.side_effect = AppError("Home Assistant is unavailable.", 503)
        return await client.get("/api/status")

    status, body = visit(tmp_path, steps, demo=False)
    assert (status, body["error"]) == (503, "Home Assistant is unavailable.")


def test_the_openai_key_and_the_prompt_are_saved(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    key = "sk-" + "x" * 40

    async def steps(client, runtime):
        assert await client.post("/api/key", {"key": f" {key} "}) == (200, {"has_key": True})
        assert runtime.store.api_key() == key
        assert await client.post("/api/key", {"clear": True}) == (200, {"has_key": False})
        settings = {"text_prompt": "Be brief.", "tts_model": "another-speaker"}
        assert (await client.post("/api/settings", settings))[0] == 200
        assert runtime.store.settings()["text_prompt"] == "Be brief."
        assert runtime.store.settings()["tts_model"] == "another-speaker"
        speech = "/api/speech-key/elevenlabs"
        assert await client.post(speech, {"clear": True}) == (200, {"has_key": False})
        with patch("bratan_ai.web_settings.check_key", Mock(side_effect=OSError("offline"))):
            status, body = await client.post("/api/admin-key", {"key": "sk-admin-" + "x" * 40})
        assert status == 502 and "could not be reached" in body["error"]
        runtime.costs.refresh_provider = AsyncMock()
        assert (await client.post("/api/provider-prices/openai", {"refresh": True}))[0] == 200
        runtime.costs.refresh_provider.assert_awaited_once_with("openai")

    visit(tmp_path, steps, demo=False)


def test_a_conversation_is_paged_and_moved_to_the_trash(tmp_path):
    async def steps(client, runtime):
        _, thread = await client.post("/api/threads", {})
        path = "/api/threads/" + thread["id"]
        assert (await client.get(path, b"before=yesterday"))[0] == 400
        assert (await client.post(path, {"operation": "delete"}))[0] == 204
        assert (await client.post(path, {"operation": "burn"}))[0] == 400
        assert (await client.get("/api/review")) == (200, [])
        assert (await client.get("/api/threads/gone/trace/1"))[0] == 404

    visit(tmp_path, steps)


def test_a_memory_names_its_device_and_the_inventory_can_be_downloaded(tmp_path):
    async def steps(client, runtime):
        runtime.knowledge.save("Reading lamp", "admin", "requested", entity_ref="lamp")
        runtime.knowledge.save("Sold", "admin", "requested", entity_ref="gone")
        _, known = await client.get("/api/knowledge")
        assert {row["body"]: row["entity_name"] for row in known["memories"]} == {
            "Reading lamp": "Lamp", "Sold": "Unavailable entity"}
        runtime.home._states = {"light.example_lamp": {"state": "off"}}
        runtime.home._registry = {"light.example_lamp": {"id": "lamp"}}
        runtime.home.publish_inventory()
        assert (await client.post("/api/inventory", {
            "identity": "lamp", "label": "Desk lamp", "area": "", "note": ""}))[0] == 204
        _, exported = await client.request("/api/inventory", query=b"format=toml")
        assert "Desk lamp" in exported.decode()

    visit(tmp_path, steps, demo=False)


@pytest.mark.parametrize(("failure", "said"), [
    (AppError("Not now.", 503), "Not now."),
    (TimeoutError(), "The assistant timed out. You can send a shorter request."),
    (RuntimeError("private"), "The assistant could not complete the request.")])
def test_a_reply_that_fails_says_so_and_keeps_what_was_said(tmp_path, caplog, failure, said):
    class Failing:
        async def stream(self, *_, **__):
            yield "So far"
            raise failure

    async def steps(client, runtime):
        runtime.provider = Failing()
        _, thread = await client.post("/api/threads", {})
        events = await client.ask(thread_id=thread["id"], request_id="one", text="Hello")
        assert [event["type"] for event in events] == ["delta", "error"]
        assert events[-1]["value"] == said and "unsaved" not in events[-1]
        [turn] = runtime.journal.page(thread["id"], "local-demo-user")["turns"]
        assert (turn["response"], turn["status"]) == ("So far", "interrupted")

    visit(tmp_path, steps)
    # A defect is logged with the place it happened in.
    assert ("Traceback" in caplog.text) == isinstance(failure, RuntimeError)


def test_a_message_that_its_conversation_did_not_take_is_marked_unsaved(tmp_path):
    async def steps(client, runtime):
        _, thread = await client.post("/api/threads", {})
        runtime.journal.start(thread["id"], "local-demo-user", "text", "Hello", "first")
        return [await client.ask(thread_id=key, request_id="second", text="Hello?")
                for key in (thread["id"], "missing")]

    [busy], [missing] = visit(tmp_path, steps)
    assert "already running" in busy["value"] and "unavailable" in missing["value"]
    assert busy["unsaved"] and missing["unsaved"]


def test_a_message_opens_the_connections_for_its_answer_while_it_is_written(tmp_path):
    async def steps(client, runtime):
        assert (await client.post("/api/typing", {}))[0] == 204  # The demo has none to open.
        runtime.provider.warm = opened = Mock()
        assert (await client.post("/api/typing", {}))[0] == 204
        opened.assert_called_once_with()

    visit(tmp_path, steps)


def test_only_two_replies_are_written_at_once(tmp_path):
    async def steps(client, runtime):
        for _ in range(2):
            await runtime.text_slots.acquire()
        return await client.post("/api/chat", {"messages": [ASKED]})

    status, body = visit(tmp_path, steps)
    assert status == 429 and "The assistant is busy" in body["error"]


class Describing:
    """A model that describes a picture, with its debug frame, or never does."""

    def __init__(self, failure=None):
        self.failure = failure

    async def stream(self, items, *_, **__):
        if self.failure:
            raise self.failure
        assert items[0]["content"][1]["type"] == "input_image"
        yield DebugFrame("OpenAI Responses output", [])
        yield "A quiet room."
        yield ModelResult([])


@pytest.mark.parametrize(("busy", "failure", "status"), [
    (False, None, 200), (True, None, 429), (False, TimeoutError(), 504)])
def test_a_confirmed_camera_frame_is_described(tmp_path, monkeypatch, busy, failure, status):
    from bratan_ai.assistant import Proposal

    monkeypatch.setenv("OPENAI_API_KEY", "fixture")

    async def steps(client, runtime):
        runtime.provider = Describing(failure)
        runtime.home.snapshot = AsyncMock(return_value=(b"frame", "image/png"))
        _, thread = await client.post("/api/threads", {})
        turn, _ = runtime.journal.start(thread["id"], "admin", "text", "Look", "one")
        review = runtime.journal.add_review(
            Proposal(CAMERA, "camera", "admin", 0, camera=True, question="Who is there?"), turn)
        if busy:
            for _ in range(2):
                await runtime.text_slots.acquire()
        answer, body = await client.post(
            "/api/review", {"id": review["id"], "confirm": True, "debug": True})
        assert answer == status, body
        if status == 200:
            assert body["text"] == "A quiet room."
            assert [frame["label"] for frame in body["debug"]] == ["OpenAI Responses output"]
            _, saved = await client.get(f"/api/threads/{thread['id']}/trace/{turn}")
            assert saved[-1]["label"] == "OpenAI Responses output"

    visit(tmp_path, steps, demo=False)


def test_a_declined_or_broken_change_is_settled_once(tmp_path, monkeypatch):
    async def steps(client, runtime):
        async def proposed():
            events = await client.ask(messages=[{**ASKED, "content": "Turn on the lamp"}])
            return next(event["value"]["id"] for event in events if event["type"] == "review")

        declined = {"id": await proposed(), "confirm": False}
        assert await client.post("/api/review", declined) == (200, {"outcome": "declined"})
        broken = {"id": await proposed(), "confirm": True}
        runtime.home.change = AsyncMock(side_effect=RuntimeError("private"))
        with pytest.raises(RuntimeError):  # Starlette tells the server after it has answered.
            await client.post("/api/review", broken)
        assert (await client.post("/api/review", broken))[0] in (404, 409)

    visit(tmp_path, steps)


def test_an_unexpected_failure_is_told_without_its_details(caplog):
    from bratan_ai.web import unexpected_error

    response = asyncio.run(unexpected_error(None, RuntimeError("private")))
    assert response.status_code == 500 and b"private" not in response.body
    assert "Request failed (RuntimeError)" in caplog.text and "private" not in caplog.text


def test_the_judges_load_when_speakers_can_call(tmp_path, monkeypatch):
    warm = Mock()
    monkeypatch.setattr(WakeChecker, "warm", warm)
    monkeypatch.setattr("bratan_ai.web.satellite_listener", AsyncMock())

    async def steps(client, runtime):
        assert (await client.post("/api/satellites", {"label": "Study"}))[0] == 201

    visit(tmp_path, steps, demo=False, satellite_tls=(tmp_path, tmp_path),
          options=replace(Options(), wake_check_peak="shadow"))
    warm.assert_called_once()


@pytest.mark.parametrize("clips", ["kept", "none", "unreadable"])
def test_the_kept_wake_words_are_downloaded_as_one_file(tmp_path, monkeypatch, clips):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))

    async def steps(client, runtime):
        kept = runtime.satellites.clips
        kept.directory.mkdir()
        (kept.directory / f"20261224T120000-{'a' * 16}.json").write_text("{}")
        if clips == "none":
            runtime.satellites.clips = None
        elif clips == "unreadable":
            kept.archive = Mock(side_effect=OSError("unreadable"))
        return await client.request("/api/wake-clips")

    if clips == "unreadable":
        with pytest.raises(OSError, match="unreadable"):
            visit(tmp_path, steps)
    else:
        status, body = visit(tmp_path, steps)
        if clips == "kept":
            assert zipfile.ZipFile(io.BytesIO(body)).namelist() == [
                f"wake_clips/20261224T120000-{'a' * 16}.json"]
        else:
            assert status == 404
    assert not list(tmp_path.glob("wake-clips-*"))


@pytest.mark.parametrize("case", ["guest", "expired", "no administrator", "offline", "busy"])
def test_a_dashboard_call_needs_its_ticket_and_a_free_line(tmp_path, monkeypatch, case):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")

    async def steps(client, runtime):
        assert (await client.post("/api/voice-ticket", {}))[1]["error"] == (
            "Choose a conversation first.")
        _, thread = await client.post("/api/threads", {})
        _, issued = await client.post("/api/voice-ticket", {"thread_id": thread["id"]})
        if case == "no administrator":
            runtime.home.is_admin = AsyncMock(return_value=False)
        elif case == "offline":
            runtime.home.is_admin = AsyncMock(side_effect=AppError("Offline.", 503))
        elif case == "busy":
            await runtime.voice_slot.acquire()
        incoming, sent = asyncio.Queue(), []
        incoming.put_nowait({"type": "websocket.connect"})
        ticket = "unknown" if case == "expired" else issued["ticket"]
        await client.app({
            "type": "websocket", "path": "/api/voice-audio", "client": (SUPERVISOR_PEER, 12345),
            "headers": () if case == "guest" else ((b"x-remote-user-id", b"admin"),),
            "subprotocols": [VOICE_PROTOCOL, ticket],
        }, incoming.get, AsyncMock(side_effect=sent.append))
        return sent

    sent = visit(tmp_path, steps, demo=False)
    if case == "busy":
        assert json.loads(sent[1]["text"]) == {
            "type": "error", "value": "Another voice conversation is active."}
        assert sent[-1]["type"] == "websocket.close"
    else:
        assert [(event["type"], event["code"]) for event in sent] == [("websocket.close", 1008)]
