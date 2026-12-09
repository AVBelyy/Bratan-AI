"""Missed voice delegations, turn boundaries and independent call/request lifetimes."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from bratan_ai.context import entity_handle
from bratan_ai.live import LiveSession, run_live
from bratan_ai.provider import ModelResult
from bratan_ai.store import Store
from bratan_ai.web import create_app
from starlette.websockets import WebSocketState
from test_app import HTTP
from test_consent import Home
from test_protocol import FakeSocket
from websockets.exceptions import WebSocketException


class SwitchModel:
    async def stream(self, items, deep, allowed, **kwargs):
        if any(item.get("type") == "function_call_output" for item in items):
            yield "Verified."
            yield ModelResult([])
        else:
            assert "control_home" in allowed
            text = items[-1]["content"]
            yield ModelResult(
                [
                    {
                        "type": "function_call",
                        "name": "control_home",
                        "call_id": "power",
                        "arguments": json.dumps(
                            {
                                "changes": [
                                    {
                                        "action": "turn_off" if "off" in text else "turn_on",
                                        "value": None,
                                        "targets": [entity_handle(Home().power)],
                                    }
                                ]
                            }
                        ),
                    }
                ]
            )


class Events:
    def __init__(self, *events):
        self.events = events
        self.send = AsyncMock()

    def __aiter__(self):
        async def iterate():
            for event in self.events:
                yield json.dumps(event)

        return iterate()


def browser():
    return SimpleNamespace(
        client_state=WebSocketState.CONNECTED, send_json=AsyncMock(), send_bytes=AsyncMock()
    )


def transcript(text, start=0, end=2000):
    return {
        "type": "session.input_transcript.delta",
        "delta": text,
        "start_ms": start,
        "end_ms": end,
    }


@pytest.mark.parametrize("saved", [True, False])
def test_voice_promise_without_delegation_recovers_and_late_delegation_does_not_repeat(
    tmp_path, saved
):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime, home = app.state.runtime, Home()
            home.power = replace(home.power, state="on")
            runtime.home, runtime.provider = home, SwitchModel()
            thread = runtime.journal.create("reader")["id"] if saved else None
            session = LiveSession(browser(), runtime, "reader", thread_id=thread)
            upstream = Events(
                transcript("No, turn off the camera."),
                {"type": "session.output_transcript.delta", "delta": "I'll do it."},
                {"type": "session.output_audio.delta", "delta": "eHg="},
                {"type": "session.delegation.created", "delegation": {"id": "late"}},
            )
            await session.receive_provider(upstream, asyncio.Event())
            await session.delegation
            await session.request_delegation(upstream, "another")
            assert home.power.state == "off"
            home.change.assert_awaited_once()
            home.snapshot.assert_not_awaited()
            session.browser.send_bytes.assert_not_awaited()
            assert not any(
                call.args[0]["type"] == "output"
                for call in session.browser.send_json.call_args_list
            )
            commands = [json.loads(call.args[0]) for call in upstream.send.call_args_list]
            assert commands[-1]["content"] == "Verified."
            if saved:
                page = runtime.journal.page(thread, "reader")
                assert len(page["turns"]) == 1
                assert page["turns"][0]["status"] == "complete"
                assert any(
                    event["label"] == "Live backend recovery"
                    for event in runtime.journal.trace(thread, page["turns"][0]["id"], "reader")
                )
            else:
                assert runtime.journal.list("reader") == []

    asyncio.run(scenario())


def test_correction_after_spoken_reply_is_a_new_turn_even_without_a_one_second_gap(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime, home = app.state.runtime, Home()
            runtime.home, runtime.provider = home, SwitchModel()
            thread = runtime.journal.create("reader")["id"]
            session = LiveSession(browser(), runtime, "reader", thread_id=thread)
            first = Events(
                transcript("Turn on the camera."),
                {"type": "session.delegation.created", "delegation": {"id": "one"}},
            )
            await session.receive_provider(first, asyncio.Event())
            await session.delegation
            assert session.turn_action_issued
            second = Events(
                {"type": "session.output_transcript.delta", "delta": "Verified."},
                transcript("No, turn off the camera.", start=2100, end=3500),
                {"type": "session.delegation.created", "delegation": {"id": "two"}},
            )
            await session.receive_provider(second, asyncio.Event())
            await session.delegation
            assert [call.args[1] for call in home.change.call_args_list] == ["on", "off"]
            assert [
                turn["user_text"] for turn in runtime.journal.page(thread, "reader")["turns"]
            ] == [
                "Turn on the camera.",
                "No, turn off the camera.",
            ]

    asyncio.run(scenario())


def test_idle_waits_for_playback_and_pending_work_then_counts_silence():
    async def scenario():
        clock = [100.0]
        with patch("bratan_ai.live.monotonic", side_effect=lambda: clock[0]):
            session = LiveSession(browser(), None, "reader")
            session.playback_until = 110
            pending = asyncio.Future()
            session.delegation = pending

            async def tick(_seconds):
                clock[0] += 1
                if clock[0] == 130:
                    pending.set_result(None)
                    session.last_activity = clock[0]

            with patch("bratan_ai.live.asyncio.sleep", tick):
                await session.idle()
            assert clock[0] == 145

    asyncio.run(scenario())


def test_call_limit_warns_and_finishes_active_backend_instead_of_cancelling():
    async def scenario():
        upstream = FakeSocket()
        upstream.put({"type": "session.started"})
        original_send = upstream.send

        async def send(data):
            await original_send(data)
            if json.loads(data)["type"] == "session.close":
                upstream.put({"type": "session.closed", "usage": {"seconds": 3}})

        upstream.send = send
        client = browser()

        async def receive():
            return await asyncio.Future()

        client.receive = receive
        session = LiveSession(client, None, "reader")
        session.max_seconds = 0.02
        finished = []

        async def command():
            await asyncio.sleep(0.04)
            finished.append(True)

        session.delegation = asyncio.create_task(command())

        @asynccontextmanager
        async def connect(*args, **kwargs):
            yield upstream

        with patch("bratan_ai.live.connect", connect):
            assert await session.run("gpt-live-1.1", "fixture") == 3
        assert finished == [True]
        assert session.close_reason == "session_limit"
        sent = [call.args[0] for call in client.send_json.call_args_list]
        assert any(event["type"] == "warning" for event in sent)
        assert any(
            event["type"] == "ending" and event["value"]["backend_pending"] for event in sent
        )

    asyncio.run(scenario())


def test_provider_disconnect_does_not_erase_a_verified_backend_result(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime, home = app.state.runtime, Home()
            runtime.home, runtime.provider = home, SwitchModel()
            thread = runtime.journal.create("reader")["id"]
            session = LiveSession(browser(), runtime, "reader", thread_id=thread)
            upstream = SimpleNamespace(send=AsyncMock(side_effect=WebSocketException("closed")))
            await session.delegate(
                upstream, None, [{"role": "user", "content": "Turn on the camera."}]
            )
            turn = runtime.journal.page(thread, "reader")["turns"][0]
            assert turn["status"] == "complete" and turn["response"] == "Verified."
            home.change.assert_awaited_once()

    asyncio.run(scenario())


def test_live_settings_are_validated_and_survive_restart(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            http = HTTP(app)
            assert (
                await http.post("/api/settings", {"live_idle_seconds": 12, "live_max_seconds": 600})
            )[0] == 200
            for body in [
                {"live_idle_seconds": True},
                {"live_idle_seconds": 0},
                {"live_max_seconds": 45},
                {"live_max_seconds": 3601},
            ]:
                assert (await http.post("/api/settings", body))[0] == 400
        assert Store(tmp_path).settings()["live_idle_seconds"] == 12
        assert Store(tmp_path).settings()["live_max_seconds"] == 600

    asyncio.run(scenario())


def test_long_live_usage_settles_all_reserved_chunks_with_actual_seconds(tmp_path):
    async def scenario():
        store = Store(tmp_path)
        app = SimpleNamespace(store=store, live_slot=asyncio.Lock())
        session = LiveSession(browser(), app, "reader")

        async def run(*_args):
            session.budget_receipts.extend([store.reserve(50_000), store.reserve(50_000)])
            session.close_reason = "stopped"
            return 150

        session.run = run
        with patch("bratan_ai.live.os.getenv", return_value="fixture"):
            await run_live(session, "gpt-live-1.1")
        usage = store.usage()
        assert usage["unsettled"] == 0
        assert usage["trends"]["1"]["voice"] == 150
        assert 125_000 <= usage["daily"] <= 125_002

    asyncio.run(scenario())


def test_budget_cap_closes_live_before_an_unfunded_extension(tmp_path):
    async def scenario():
        from bratan_ai.live import LIVE_RESERVATION

        store = Store(tmp_path)
        store.save_settings("", LIVE_RESERVATION, LIVE_RESERVATION)
        session = LiveSession(browser(), SimpleNamespace(store=store), "reader")
        session.budget_receipts.append(store.reserve(LIVE_RESERVATION))
        upstream = FakeSocket()
        upstream.put({"type": "session.started"})

        async def send(data):
            if json.loads(data)["type"] == "session.close":
                upstream.put({"type": "session.closed", "usage": {"seconds": 1}})

        async def receive():
            return await asyncio.Future()

        session.browser.receive = receive
        upstream.send = send

        @asynccontextmanager
        async def connect(*args, **kwargs):
            yield upstream

        with (
            patch("bratan_ai.live.connect", connect),
            patch("bratan_ai.live.LIVE_BUDGET_STEP", 0.01),
        ):
            assert await session.run("gpt-live-1.1", "fixture") == 1
        assert session.close_reason == "budget"
        assert len(session.budget_receipts) == 1

    asyncio.run(scenario())


def test_request_timeout_does_not_end_the_voice_session(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            runtime.home = Home()

            class SlowModel:
                async def stream(self, *args, **kwargs):
                    await asyncio.sleep(1)
                    yield ModelResult([])

            runtime.provider = SlowModel()
            session = LiveSession(browser(), runtime, "reader")
            upstream = SimpleNamespace(send=AsyncMock())
            with patch("bratan_ai.live.LIVE_REQUEST_SECONDS", 0.01):
                await session.delegate(
                    upstream, "one", [{"role": "user", "content": "Read a state"}]
                )
            sent = [json.loads(call.args[0]) for call in upstream.send.call_args_list]
            assert sent[-1]["content"] == "The request timed out."
            assert not session.ending
            assert not any(
                call.args[0]["type"] in {"closed", "error"}
                for call in session.browser.send_json.call_args_list
            )

    asyncio.run(scenario())
