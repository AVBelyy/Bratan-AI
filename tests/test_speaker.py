"""Paired speaker turn boundaries and local stop behavior."""

import asyncio
from struct import pack
from unittest.mock import AsyncMock, patch

from bratan_ai.speaker import MIC_BLOCK, SpeakerSession, Utterance
from bratan_ai.web import create_app
from starlette.websockets import WebSocketState

VOICE = pack("<h", 1000) * (MIC_BLOCK // 2)
QUIET = bytes(MIC_BLOCK)


def test_audio_pause_keeps_short_gaps_in_one_utterance_and_bounds_silence():
    detector = Utterance(2000)
    assert detector.feed(QUIET * 20 + VOICE * 4 + QUIET * 99) is None
    assert detector.feed(VOICE * 5 + QUIET * 99) is None
    assert detector.feed(QUIET) == QUIET * 11 + VOICE * 4 + QUIET * 99 + VOICE * 5 + QUIET * 8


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


def test_echo_and_native_stop_keep_two_real_turns_in_one_thread(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            runtime.store.save_settings(
                "", 1_000_000, 10_000_000, save_household_voice=1,
                live_pause_ms=2000,
            )
            socket = SpeakerSocket()
            speaker = SpeakerSession(socket, runtime)
            speaker.idle_seconds = 0.15
            transcription = AsyncMock(side_effect=["Как у тебя дела?", "Привет"])
            first_cancelled = asyncio.Event()

            async def render(_store, _key, result, emit):
                await emit(b"ab")
                if result.startswith("Всё ровно"):
                    try:
                        await asyncio.Future()
                    finally:
                        first_cancelled.set()

            def question():
                socket.put(pcm=VOICE * 4)
                for _ in range(10):
                    socket.put(pcm=QUIET * 10)

            with (
                patch("bratan_ai.speaker.transcribe", transcription),
                patch("bratan_ai.speaker.stream_reply", render),
                patch("bratan_ai.speaker.os.getenv", return_value="fixture"),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                question()
                await socket.event("processing")
                await socket.event("reply")
                question()  # Simulated leaked reply audio while the speaker owns playback.
                socket.put(command="playback_finished")
                await asyncio.wait_for(first_cancelled.wait(), 1)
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

    asyncio.run(scenario())
