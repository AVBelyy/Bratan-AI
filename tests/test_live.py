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
                    event["label"] == "Live utterance submitted"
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
                await http.post(
                    "/api/settings",
                    {
                        "live_idle_seconds": 12,
                        "live_max_seconds": 600,
                        "live_pause_ms": 4000,
                    },
                )
            )[0] == 200
            for body in [
                {"live_idle_seconds": True},
                {"live_idle_seconds": 0},
                {"live_max_seconds": 45},
                {"live_max_seconds": 3601},
                {"live_pause_ms": True},
                {"live_pause_ms": 0},
                {"live_pause_ms": 15001},
            ]:
                assert (await http.post("/api/settings", body))[0] == 400
        assert Store(tmp_path).settings()["live_idle_seconds"] == 12
        assert Store(tmp_path).settings()["live_max_seconds"] == 600
        assert Store(tmp_path).settings()["live_pause_ms"] == 4000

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
            with patch("bratan_ai.voice.VOICE_REQUEST_SECONDS", 0.01):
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


class MemoryModel:
    def __init__(self):
        self.requests = []

    async def stream(self, items, deep, allowed, **kwargs):
        if any(item.get("type") == "function_call_output" for item in items):
            yield "Saved the preference."
            yield ModelResult([])
            return
        self.requests.append(items)
        if len(self.requests) == 1:
            yield ModelResult(
                [
                    {
                        "type": "function_call",
                        "name": "propose_memory",
                        "call_id": "remember",
                        "arguments": json.dumps(
                            {"text": "Default sensor means the office sensor."}
                        ),
                    }
                ]
            )
        else:
            assert any(item.get("content") == "Saved the preference." for item in items)
            assert any("remember" in str(item.get("content", "")) for item in items[:-1])
            yield "Yes, the preference is saved."
            yield ModelResult([])


def test_fragmented_memory_request_waits_through_pause_and_keeps_followup_context(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            runtime.home, runtime.provider = Home(), MemoryModel()
            thread = runtime.journal.create("reader")["id"]
            session = LiveSession(browser(), runtime, "reader", thread_id=thread)
            session.pause_seconds = 0.06
            first = Events(
                transcript("Can you", 100, 300),
                {"type": "session.output_transcript.delta", "delta": "Sure!"},
                {
                    "type": "session.delegation.created",
                    "offset_ms": 400,
                    "delegation": {"id": "early"},
                },
                {"type": "session.output_audio.delta", "delta": "eHg="},
            )
            await session.receive_provider(first, asyncio.Event())
            await asyncio.sleep(0.02)
            assert runtime.provider.requests == []
            assert runtime.knowledge.view("reader")["memories"] == []
            # A >1 second gap on the audio timeline is still the same unfinished request.
            await session.receive_provider(
                Events(
                    transcript(" please remember", 1900, 2200),
                    transcript(" my default sensor is in the office.", 2300, 4800),
                ),
                asyncio.Event(),
            )
            await session.delegation
            session.browser.send_bytes.assert_not_awaited()
            page = runtime.journal.page(thread, "reader")
            assert [t["user_text"] for t in page["turns"]] == [
                "Can you please remember my default sensor is in the office."
            ]
            assert len(runtime.knowledge.view("reader")["memories"]) == 1
            turn = session.utterance
            await session.receive_provider(
                Events(
                    {"type": "session.commentary.appended", "client_event_id": turn.commentary_id},
                    {"type": "session.output_audio.delta", "delta": "eHg="},
                ),
                asyncio.Event(),
            )
            session.browser.send_bytes.assert_awaited_once()
            await session.receive_provider(
                Events(
                    transcript("Did you", 4900, 5100),
                    {"type": "session.output_transcript.delta", "delta": "Listening!"},
                    transcript(" add it?", 5300, 5600),
                ),
                asyncio.Event(),
            )
            assert session.playable is None
            await session.delegation
            page = runtime.journal.page(thread, "reader")
            assert [t["response"] for t in page["turns"]] == [
                "Saved the preference.",
                "Yes, the preference is saved.",
            ]
            assert page["turns"][1]["user_text"] == "Did you add it?"
            assert len(runtime.knowledge.view("reader")["memories"]) == 1
            results = [
                c.args[0]
                for c in session.browser.send_json.call_args_list
                if c.args[0]["type"] == "turn_result"
            ]
            assert len(results) == 2
            assert results[-1]["value"]["text"] == page["turns"][-1]["response"]

    asyncio.run(scenario())


@pytest.mark.parametrize("saved", [True, False])
def test_interrupting_inflight_work_preserves_result_and_context_without_replaying(tmp_path, saved):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime, home = app.state.runtime, Home()
            entered, release = asyncio.Event(), asyncio.Event()
            captured = []

            class BlockingModel(SwitchModel):
                async def stream(self, items, *args, **kwargs):
                    if not any(i.get("type") == "function_call_output" for i in items):
                        captured.append(items)
                        if len(captured) == 2:
                            assert any(i.get("content") == "Verified." for i in items)
                    if len(captured) == 1 and any(
                        i.get("type") == "function_call_output" for i in items
                    ):
                        entered.set()
                        await release.wait()
                    async for item in super().stream(items, *args, **kwargs):
                        yield item

            runtime.home, runtime.provider = home, BlockingModel()
            thread = runtime.journal.create("reader")["id"] if saved else None
            session = LiveSession(browser(), runtime, "reader", thread_id=thread)
            session.pause_seconds = 0.01
            upstream = Events(transcript("Turn on the camera.", 100, 1500))
            await session.receive_provider(upstream, asyncio.Event())
            await asyncio.wait_for(entered.wait(), 1)
            original = session.utterance
            worker = session.delegation
            await session.receive_provider(
                Events(
                    transcript("No, turn", 1550, 1800),
                    transcript(" off the camera.", 1900, 2700),
                    {
                        "type": "session.delegation.created",
                        "offset_ms": 1200,
                        "delegation": {"id": "late-original"},
                    },
                ),
                asyncio.Event(),
            )
            assert session.delegation is worker and not worker.cancelled()
            assert "late-original" in original.identifiers
            assert "late-original" not in session.utterance.identifiers
            release.set()
            await worker
            assert [c.args[1] for c in home.change.call_args_list] == ["on", "off"]
            commands = [json.loads(c.args[0]) for c in upstream.send.call_args_list]
            # The superseded result is silent. Interruption does not undo completed actions.
            assert any(
                c["type"] == "session.thinking.append" and c.get("content") == "Verified."
                for c in commands
            )
            assert len(captured) == 2
            if saved:
                turns = runtime.journal.page(thread, "reader")["turns"]
                assert all(t["status"] == "complete" for t in turns)
                assert [t["user_text"] for t in turns] == [
                    "Turn on the camera.",
                    "No, turn off the camera.",
                ]
            else:
                assert runtime.journal.list("reader") == []

    asyncio.run(scenario())


def test_stop_while_collecting_preserves_full_utterance_without_executing(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            runtime.home, runtime.provider = Home(), MemoryModel()
            thread = runtime.journal.create("reader")["id"]
            session = LiveSession(browser(), runtime, "reader", thread_id=thread)
            await session.receive_provider(
                Events(
                    transcript("Please remember", 100, 500),
                    transcript(" the office sensor.", 600, 1200),
                ),
                asyncio.Event(),
            )
            session.ending = True
            await session.drain_backend()
            session.record_exchange()
            turn = runtime.journal.page(thread, "reader")["turns"][0]
            assert turn["user_text"] == "Please remember the office sensor."
            assert turn["status"] == "interrupted"
            assert runtime.provider.requests == []
            assert runtime.knowledge.view("reader")["memories"] == []

    asyncio.run(scenario())


def test_microphone_activity_extends_collection_and_interrupts_playback(tmp_path):
    async def scenario():
        session = LiveSession(browser(), None, "reader")
        session.playable = "old"
        session.browser.receive = AsyncMock(
            side_effect=[
                {"type": "websocket.receive", "bytes": b"\xff\x7f" * 960},
                {"type": "websocket.receive", "bytes": b"\xff\x7f" * 960},
                {"type": "websocket.receive", "bytes": b"\xff\x7f" * 960},
                {"type": "websocket.receive", "text": "stop"},
            ]
        )
        before = session.last_voice
        await session.receive_audio(Events())
        assert session.last_voice >= before
        assert session.playable is None
        session.browser.send_json.assert_awaited_with({"type": "interrupt", "value": None})

    asyncio.run(scenario())


def test_lost_live_usage_releases_reserve_and_charges_only_elapsed_time(tmp_path):
    async def scenario():
        store = Store(tmp_path)
        store.save_settings("", 1_000_000, 10_000_000)
        runtime = SimpleNamespace(store=store, live_slot=asyncio.Lock())
        first = LiveSession(browser(), runtime, "reader")
        first.run = AsyncMock(side_effect=OSError("could not connect"))
        second = LiveSession(browser(), runtime, "reader")

        async def interrupted(*_):
            second.provider_started_at = 40
            second.provider_ended_at = 47.1
            raise OSError("connection lost after starting")

        second.run = interrupted
        with patch("bratan_ai.live.os.getenv", return_value="fixture"):
            await run_live(first, "gpt-live-1.1")
            await run_live(second, "gpt-live-1.1")
        assert store.usage()["unsettled"] == 0
        assert store.spending_history()["daily_breakdown"]["live_estimated"] == 6667
        assert store.usage()["daily"] == 6667

    asyncio.run(scenario())


def test_realtime_renderer_delivers_audio_and_settles_usage(tmp_path):
    from bratan_ai.speech import stream_reply

    async def scenario():
        store = Store(tmp_path)
        upstream = FakeSocket()
        upstream.put({"type": "response.output_audio.delta", "delta": "YWJjZA=="})
        upstream.put({"type": "response.done", "response": {
            "status": "completed",
            "usage": {"input_tokens": 20, "output_tokens": 10,
                      "output_token_details": {"audio_tokens": 8}},
        }})

        @asynccontextmanager
        async def connect(*_args, **_kwargs):
            yield upstream

        emit = AsyncMock()
        with patch("bratan_ai.speech.connect", connect):
            await stream_reply(store, "fixture", "Привет.", emit)
        emit.assert_awaited_once_with(b"abcd")
        request = json.loads(upstream.sent[0])["response"]
        assert request["conversation"] == "none"
        assert request["audio"]["output"]["format"] == {"type": "audio/pcm", "rate": 24000}
        assert request["input"][0]["content"][0]["text"] == "Привет."
        assert store.spending_history()["daily_breakdown"] == {"speech_reported": 177}
        assert store.usage()["unsettled"] == 0

    asyncio.run(scenario())


def test_bare_yes_uses_prior_clarification_and_original_full_request(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            questions = []

            class ConfirmMemory:
                async def stream(self, items, *args, **kwargs):
                    if any(i.get("type") == "function_call_output" for i in items):
                        yield "Saved."
                        yield ModelResult([])
                        return
                    question = items[-1]["content"]
                    questions.append(question)
                    if len(questions) == 1:
                        yield "Should I remember the office sensor as your default?"
                        yield ModelResult([])
                    else:
                        assert question == "Да"
                        assert any(
                            "remember my default sensor" in str(i.get("content"))
                            for i in items[:-1]
                        )
                        assert any("Should I remember" in str(i.get("content")) for i in items)
                        yield ModelResult(
                            [
                                {
                                    "type": "function_call",
                                    "name": "propose_memory",
                                    "call_id": "yes",
                                    "arguments": json.dumps(
                                        {"text": "Default sensor is in the office."}
                                    ),
                                }
                            ]
                        )

            runtime.home, runtime.provider = Home(), ConfirmMemory()
            thread = runtime.journal.create("reader")["id"]
            session = LiveSession(browser(), runtime, "reader", thread_id=thread)
            session.pause_seconds = 0.01
            await session.receive_provider(
                Events(
                    transcript("Please remember", 100, 300),
                    transcript(" my default sensor", 500, 800),
                    transcript(" is in the office.", 900, 1500),
                ),
                asyncio.Event(),
            )
            await session.delegation
            await session.receive_provider(Events(transcript("Да", 2000, 2300)), asyncio.Event())
            await session.delegation
            assert len(runtime.knowledge.view("reader")["memories"]) == 1
            assert runtime.journal.page(thread, "reader")["turns"][-1]["response"] == "Saved."

    asyncio.run(scenario())


def test_backend_exception_reports_terminal_result_and_next_turn_keeps_request(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime

            class FailingModel:
                async def stream(self, *args, **kwargs):
                    raise RuntimeError("fixture failure")
                    yield ModelResult([])

            runtime.home, runtime.provider = Home(), FailingModel()
            thread = runtime.journal.create("reader")["id"]
            session = LiveSession(browser(), runtime, "reader", thread_id=thread)
            session.pause_seconds = 0.01
            await session.receive_provider(
                Events(transcript("Remember the default sensor")), asyncio.Event()
            )
            await session.delegation
            result = next(
                c.args[0]["value"]
                for c in session.browser.send_json.call_args_list
                if c.args[0]["type"] == "turn_result"
            )
            assert result["status"] == "interrupted"
            assert "failed" in result["text"]
            _, context = runtime.journal.start(thread, "reader", "text", "What happened?", "two")
            assert any(i.get("content") == "Remember the default sensor" for i in context)
            assert any("failed" in str(i.get("content")) for i in context)

    asyncio.run(scenario())


def test_saved_patient_prompt_is_preserved_in_live_startup(tmp_path):
    async def scenario():
        store = Store(tmp_path)
        custom = "Keep listening through thinking pauses. Yield immediately when interrupted."
        store.save_settings("", 1_000_000, 1_000_000, live_prompt=custom)
        session = LiveSession(browser(), SimpleNamespace(store=store), "reader")
        session.browser.receive = AsyncMock(
            return_value={"type": "websocket.receive", "text": "stop"}
        )
        upstream = FakeSocket()
        upstream.put({"type": "session.started"})

        async def send(data):
            upstream.sent.append(data)
            if json.loads(data)["type"] == "session.close":
                upstream.put({"type": "session.closed", "usage": {"seconds": 1}})

        upstream.send = send

        @asynccontextmanager
        async def socket(*args, **kwargs):
            yield upstream

        with patch("bratan_ai.live.connect", socket):
            assert await session.run("gpt-live-1.1", "fixture") == 1
        startup = json.loads(upstream.sent[0])["session"]
        assert startup["instructions"].startswith(custom)
        assert store.settings()["live_prompt"] == custom
        assert startup["delegation"]["acknowledgement_delay_ms"] == 800

    asyncio.run(scenario())
