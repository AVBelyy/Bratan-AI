"""Paired speaker turn boundaries and local stop behavior."""

import asyncio
import json
import logging
from struct import pack
from unittest.mock import AsyncMock, patch

import pytest
from bratan_ai.errors import AppError
from bratan_ai.journal import HOUSEHOLD
from bratan_ai.voice_session import MAX_REQUEST_BLOCKS, MIC_BLOCK, Utterance, VoiceSession
from bratan_ai.web import create_app
from starlette.websockets import WebSocketState

VOICE = pack("<h", 1000) * (MIC_BLOCK // 2)
QUIET = bytes(MIC_BLOCK)


def test_audio_pause_keeps_short_gaps_in_one_utterance_and_bounds_silence():
    detector = Utterance(2000)
    assert detector.feed(QUIET * 20 + VOICE * 4 + QUIET * 99) is None
    assert detector.feed(VOICE * 5 + QUIET * 99) is None
    assert detector.feed(QUIET) == QUIET * 20 + VOICE * 4 + QUIET * 99 + VOICE * 5 + QUIET * 25


def test_capture_keeps_soft_onset_and_quiet_ending_across_packet_boundaries():
    detector = Utterance(1200)
    onset = pack("<h", 60) * (MIC_BLOCK // 2) * 19
    ending = pack("<h", 110) * (MIC_BLOCK // 2) * 31
    incoming = onset + VOICE * 6 + ending + QUIET * 60
    captured = None
    for offset in range(0, len(incoming), 796):
        captured = detector.feed(incoming[offset:offset + 796])
    assert captured == onset + VOICE * 6 + ending + QUIET * 25


def test_capture_rejects_overlong_utterance_before_transcribing_partial_command():
    with pytest.raises(AppError, match="shorter request"):
        Utterance(2000).feed(VOICE * MAX_REQUEST_BLOCKS)


class SpeakerSocket:
    client_state = WebSocketState.CONNECTED

    def __init__(self):
        self.inbound = asyncio.Queue()
        self.outbound = asyncio.Queue()
        self.send_bytes = AsyncMock()

    async def receive(self):
        return await self.inbound.get()

    async def send_json(self, event):
        self.outbound.put_nowait(event)

    def put(self, *, pcm=None, command=None):
        message = {"type": "websocket.receive"}
        message.update({"bytes": pcm} if pcm is not None else {"text": command})
        self.inbound.put_nowait(message)

    async def event(self, kind):
        async with asyncio.timeout(2):
            while (event := await self.outbound.get())["type"] != kind:
                pass
        return event["value"]


def test_echo_and_native_stop_keep_two_real_turns_in_one_thread(tmp_path, caplog):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            runtime.store.save_settings(
                "", 1_000_000, 10_000_000, save_household_voice=1,
                live_pause_ms=2000,
            )
            socket = SpeakerSocket()
            speaker = VoiceSession(
                socket, runtime, HOUSEHOLD, household=True, call_id="0123456789abcdef",
            )
            speaker.idle_seconds = 0.15
            transcription = AsyncMock(side_effect=["Как у тебя дела?", "Привет"])
            async def render(_store, _key, result, emit):
                await emit(b"ab")

            def question():
                socket.put(pcm=VOICE * 4)
                for _ in range(10):
                    socket.put(pcm=QUIET * 10)

            with (
                patch("bratan_ai.voice_session.transcribe", transcription),
                patch("bratan_ai.voice_session.stream_reply", render),
                patch("bratan_ai.voice_session.os.getenv", return_value="fixture"),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                question()
                await socket.event("processing")
                await socket.event("reply")
                await socket.event("audio_end")
                question()  # Simulated leaked reply audio while the speaker owns playback.
                socket.put(command="playback_finished")
                assert transcription.await_count == 1
                socket.put(command="listen")
                question()
                await socket.event("processing")
                await socket.event("reply")
                await socket.event("audio_end")
                socket.put(command="playback_finished")
                socket.put(command="listen")
                assert (await socket.event("closed"))["reason"] == "idle"
                await call

            assert transcription.await_count == 2
            assert runtime.store.usage()["daily"] == 0  # No Live reservation.
            threads = runtime.journal.list("dashboard-admin")
            assert len(threads) == 1
            page = runtime.journal.page(threads[0]["id"], "dashboard-admin")
            assert [turn["user_text"] for turn in page["turns"]] == [
                "Как у тебя дела?", "Привет",
            ]
            assert all(turn["status"] == "complete" for turn in page["turns"])

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    events = [r.getMessage() for r in caplog.records if r.name == "uvicorn.error.voice"]
    assert len(events) > 10
    assert all("call=0123456789abcdef" in line for line in events)
    for number in (1, 2):
        turn = [line for line in events if f"turn={number} " in line]
        milestones = (
            "transcription_started", "answer_finished", "synthesis_finished",
            "audio_sent", "player_control_received",
        )
        assert [
            line.split("event=")[1].split()[0]
            for line in turn if line.split("event=")[1].split()[0] in milestones
        ] == list(milestones)
    assert all("Как у тебя дела?" not in line and "Привет" not in line for line in events)


def test_synthesis_failure_never_sends_half_a_reply(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            socket = SpeakerSocket()
            voice = VoiceSession(socket, app.state.runtime, HOUSEHOLD, household=True)

            async def incomplete(_store, _key, _result, emit):
                await emit(b"partial!")
                raise AppError("The speech service did not finish the reply.", 502)

            with patch("bratan_ai.voice_session.stream_reply", incomplete):
                assert not await voice.playback("fixture", "A full answer.")
            assert "did not finish" in await socket.event("error")
            socket.send_bytes.assert_not_awaited()

    asyncio.run(scenario())


def test_dashboard_uses_the_same_turn_protocol_in_its_selected_thread(tmp_path):
    from bratan_ai.home import HomeAssistant
    from bratan_ai.web import SUPERVISOR_PEER, VOICE_PROTOCOL
    from test_app import HTTP

    async def scenario():
        app = create_app(tmp_path)
        user = "example-admin"
        transcription = AsyncMock(side_effect=["Как у тебя дела?", "Привет"])

        async def synthesize(_store, _key, _text, emit):
            await emit(b"ab")

        incoming = asyncio.Queue()
        outgoing = asyncio.Queue()

        def question():
            incoming.put_nowait({"type": "websocket.receive", "bytes": VOICE * 4})
            for _ in range(10):
                incoming.put_nowait({"type": "websocket.receive", "bytes": QUIET * 10})

        def command(value):
            incoming.put_nowait({"type": "websocket.receive", "text": value})

        async def expect(kind):
            async with asyncio.timeout(2):
                while True:
                    event = json.loads((await outgoing.get())["text"])
                    if event["type"] == kind:
                        return event["value"]

        with (
            patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            patch.object(HomeAssistant, "is_admin", AsyncMock(return_value=True)),
            patch.object(HomeAssistant, "watch", AsyncMock()),
            patch("bratan_ai.voice_session.transcribe", transcription),
            patch("bratan_ai.voice_session.stream_reply", synthesize),
        ):
            async with app.router.lifespan_context(app):
                runtime = app.state.runtime
                runtime.store.save_settings("", 1_000_000, 10_000_000, live_pause_ms=2000)
                thread = runtime.journal.create(user)["id"]
                headers = ((b"x-remote-user-id", user.encode()),)
                status, body = await HTTP(app, SUPERVISOR_PEER).request(
                    "/api/voice-ticket", {"thread_id": thread, "debug": True},
                    headers=(*headers, (b"x-bratan-request", b"1")),
                )
                assert status == 200
                scope = {
                    "type": "websocket", "path": "/api/voice-audio",
                    "client": (SUPERVISOR_PEER, 12345), "headers": headers,
                    "subprotocols": [VOICE_PROTOCOL, json.loads(body)["ticket"]],
                }
                incoming.put_nowait({"type": "websocket.connect"})
                task = asyncio.create_task(app(scope, incoming.get, outgoing.put))
                try:
                    accepted = await asyncio.wait_for(outgoing.get(), 2)
                    assert accepted["subprotocol"] == VOICE_PROTOCOL
                    await expect("ready")
                    timestamps = []
                    for text in ("Как у тебя дела?", "Привет"):
                        question()
                        await expect("processing")
                        turn = await expect("input")
                        assert turn["text"] == text
                        result = await expect("turn_result")
                        assert result["id"] == turn["id"]
                        assert turn["created"] < result["response_sent_at"]
                        timestamps.append((turn["created"], result["response_sent_at"]))
                        await expect("reply")
                        assert (await asyncio.wait_for(outgoing.get(), 2))["bytes"] == b"ab"
                        await expect("audio_end")
                        question()  # Echo before the explicit return to listening is discarded.
                        command("playback_finished")
                        command("listen")
                    command("stop")
                    assert (await expect("closed"))["reason"] == "stopped"
                    await asyncio.wait_for(task, 2)
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

                page = runtime.journal.page(thread, user)
                assert [turn["user_text"] for turn in page["turns"]] == [
                    "Как у тебя дела?", "Привет",
                ]
                saved = [(turn["created"], turn["response_sent_at"]) for turn in page["turns"]]
                assert saved == timestamps
                assert transcription.await_count == 2
                assert runtime.store.usage()["daily"] == 0

    asyncio.run(scenario())
