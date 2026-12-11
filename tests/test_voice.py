"""Voice settings, synthesis, and the text-agent path for microphone requests."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from bratan_ai.provider import ModelResult
from bratan_ai.store import Store
from bratan_ai.voice import VoiceConversation, VoiceTurn
from bratan_ai.web import create_app
from starlette.websockets import WebSocketState
from test_app import HTTP
from test_consent import Home
from test_protocol import FakeSocket


def browser():
    return SimpleNamespace(
        client_state=WebSocketState.CONNECTED, send_json=AsyncMock(), send_bytes=AsyncMock()
    )


def test_voice_settings_are_validated_and_survive_restart(tmp_path):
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
            session = VoiceConversation(browser(), runtime, "reader", thread_id=thread)
            await session.request(VoiceTurn(text="Please remember my default sensor is in the office."))
            await session.request(VoiceTurn(text="Да"))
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
            session = VoiceConversation(browser(), runtime, "reader", thread_id=thread)
            await session.request(VoiceTurn(text="Remember the default sensor"))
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


