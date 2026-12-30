"""A voice call in which something fails: what the listener hears of it, and how it goes on."""

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from bratan_ai.errors import AppError
from bratan_ai.journal import HOUSEHOLD
from bratan_ai.reminders import Announcement
from bratan_ai.store import NO_KEY
from bratan_ai.voice_session import Speculation, VoiceSession, speech_summary
from starlette.websockets import WebSocketDisconnect
from test_speaker import (
    DEMO_REPLY,
    VOICE,
    SpeakerSocket,
    configure,
    connected,
    eleven_session,
    logged,
    services,
    session_app,
    wait_for,
)
from test_speech_providers import RealtimeSocket


@asynccontextmanager
async def calling(tmp_path, transcripts=(), *, setup=configure, commit_error=None, **options):
    """A speaker's call, which start() begins; it ends with the block at the latest."""
    app = session_app(tmp_path)
    async with app.router.lifespan_context(app):
        runtime, socket = app.state.runtime, SpeakerSocket()
        setup(runtime)
        speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True, **options)
        Transcriber, Speech, transcribers, spoken = services(
            [*transcripts], commit_error=commit_error)
        call = SimpleNamespace(
            runtime=runtime, socket=socket, speaker=speaker, Transcriber=Transcriber,
            transcribers=transcribers, spoken=spoken, upload=AsyncMock(), task=None)

        async def start():
            call.task = asyncio.create_task(speaker.run())
            await socket.event("ready")

        call.start = start
        with (
            patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
            patch("bratan_ai.speech_providers.SpeechStream", Speech),
            patch("bratan_ai.voice_session.transcribe", call.upload),
            patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
        ):
            yield call
            socket.put(command="stop")
            await call.task


def disconnected(call):
    call.socket.receive = AsyncMock(side_effect=WebSocketDisconnect(1006))


def unprepared(call):
    call.speaker.begin = Mock(side_effect=AppError("The database is full.", 507))
    call.socket.speak()


def unsaved(call):
    call.runtime.store.save_settings(save_household_voice=1)
    call.runtime.journal.create = Mock(side_effect=AppError("The database is full.", 507))
    call.socket.speak()


@pytest.mark.parametrize(("arrange", "error"), [
    (lambda call: call.socket.put(pcm=b"odd"), "Invalid microphone audio frame."),
    (lambda call: call.socket.put(pcm=VOICE * 4),
     "Microphone audio stopped mid-request. Please try again."),
    (disconnected, "The voice connection was interrupted."),
    (unprepared, "The database is full."), (unsaved, "The database is full."),
], ids=["odd frame", "silent microphone", "disconnected", "unprepared", "unsaved"])
def test_a_call_that_breaks_off_says_why(tmp_path, monkeypatch, arrange, error):
    monkeypatch.setattr("bratan_ai.voice_session.MICROPHONE_TIMEOUT", 0.05)

    async def scenario():
        async with calling(tmp_path, ["Hello"]) as call:
            arrange(call)
            await call.start()
            assert await call.socket.event("error") == error
            await call.task
            assert not call.spoken

    asyncio.run(scenario())


def test_a_call_without_a_key_says_so(tmp_path):
    async def scenario():
        async with calling(tmp_path) as call:
            os.environ.pop("OPENAI_API_KEY")
            call.task = asyncio.create_task(call.speaker.run())
            assert await call.socket.event("error") == NO_KEY

    asyncio.run(scenario())


def test_a_call_near_its_limit_is_warned_and_then_closed(tmp_path):
    async def scenario():
        async with calling(tmp_path) as call:
            call.speaker.max_seconds = 0.2
            await call.start()
            assert await call.socket.event("warning") == "Voice session ends in 0.1 seconds."
            assert await call.socket.event("closed") == {"reason": "session_limit"}

    asyncio.run(scenario())


async def hang(*_, **__):
    await asyncio.Event().wait()


def test_a_call_given_up_while_it_opens_closes_its_stream(tmp_path):
    async def scenario():
        async with calling(tmp_path) as call:
            call.Transcriber.open = hang
            call.socket.send_json = AsyncMock(side_effect=hang)
            task = asyncio.create_task(call.speaker.run())
            await wait_for(lambda: call.socket.send_json.called)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert call.speaker.stt_opening.cancelled()
            assert call.speaker.closed_reason == "cancelled"
            call.task = asyncio.sleep(0)

    asyncio.run(scenario())


@pytest.mark.parametrize(("commands", "failure"), [
    (["playback_failed"], "playback_failed"), (["stop"], "playback_unconfirmed"),
    (["playback_started", "stop"], None)])
def test_a_reminder_was_heard_if_its_playback_began(tmp_path, commands, failure):
    async def scenario():
        reminder = Announcement("reminder", "Take the cake out.", bytes(4_800), "note", Mock())
        async with calling(tmp_path, announcement=reminder) as call:
            for command in commands:
                call.socket.put(command=command)
            await call.start()
            assert await reminder.result == failure

    asyncio.run(scenario())


def test_an_answer_that_ignores_its_timeout_is_given_up(tmp_path, monkeypatch):
    monkeypatch.setattr("bratan_ai.voice_session.ANSWER_GRACE", 0.05)

    class Stuck:
        async def stream(self, *_, **__):
            try:
                await hang()
            finally:
                await hang()
            yield

    async def scenario():
        async with calling(tmp_path, ["Hello"]) as call:
            call.runtime.provider = Stuck()
            call.runtime.options = call.speaker.options = replace(
                call.runtime.options, answer_timeout_seconds=0.05)
            await call.start()
            call.socket.speak()
            assert (await call.socket.event("turn_result"))["status"] == "interrupted"
            await wait_for(lambda: call.spoken)
            assert call.spoken[0].startswith("The request was interrupted.")

    asyncio.run(scenario())


def test_speech_that_began_before_its_stream_opened_reaches_it_whole(tmp_path, caplog):
    async def scenario():
        opened = asyncio.Event()

        async def open_later(transcriber):
            await opened.wait()
            transcriber.available = True

        async with calling(tmp_path, ["Hello"]) as call:
            call.Transcriber.open = open_later
            await call.start()
            call.socket.put(pcm=VOICE * 4)
            await wait_for(lambda: logged(caplog, "speech_started"))
            call.socket.put(pcm=VOICE)
            await wait_for(call.socket.inbound.empty)
            opened.set()
            await wait_for(lambda: call.transcribers[0].available)
            call.socket.speak()
            await call.socket.event("audio_end")
            assert bytes(call.transcribers[0].audio).count(VOICE) == 9

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert logged(caplog, "stt_late_start")


def test_the_next_request_gets_a_new_stream_after_a_failure(tmp_path):
    async def scenario():
        async with calling(tmp_path, ["One", "Two"]) as call:
            await call.start()
            for number in range(2):
                await wait_for(lambda number=number: len(call.transcribers) > number
                               and call.transcribers[number].available)
                call.socket.speak()
                await call.socket.event("audio_end")
                assert not call.speaker.hand_over()  # It is answering.
                call.transcribers[number].failure = "closed"
                for command in ("{", "{}", "playback_finished", "listen"):
                    call.socket.put(command=command)  # Reports without sense are overlooked.
            assert call.spoken == [DEMO_REPLY] * 2

    asyncio.run(scenario())


def test_a_spending_cap_is_not_worked_around_with_an_upload(tmp_path):
    async def scenario():
        cap = AppError("The daily spending cap was reached.", 429, code="spending_cap")
        async with calling(tmp_path, commit_error=cap) as call:
            await call.start()
            await wait_for(lambda: call.transcribers and call.transcribers[0].available)
            call.socket.speak()
            assert await call.socket.event("error") == str(cap)
            call.upload.assert_not_called()

    asyncio.run(scenario())


def test_a_request_that_neither_provider_transcribes_fails(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr("bratan_ai.speech_providers.ELEVEN_COMMIT_TIMEOUT", 1.0)
    monkeypatch.setattr("bratan_ai.voice_session.HEDGE", 0.1)

    async def scenario():
        def respond(event):
            if event.get("commit"):
                asyncio.get_running_loop().call_later(0.2, stream.events.put_nowait, json.dumps(
                    {"message_type": "transcriber_error"}))
            return ()

        stream = RealtimeSocket(respond)
        stream.events.put_nowait(json.dumps({"message_type": "session_started"}))
        async with calling(tmp_path, setup=eleven_session) as call:
            call.upload.side_effect = AppError("The upload failed.", 502)
            with patch("bratan_ai.speech_providers.connect", connected(stream)):
                await call.start()
                await wait_for(lambda: call.speaker.stt.available)
                call.socket.speak()
                assert await call.socket.event("error") == "The upload failed."

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert logged(caplog, "stt_hedge_result", winner="none")


def test_a_stream_that_heard_part_of_an_abandoned_request_takes_no_other():
    speculation = Speculation.__new__(Speculation)
    speculation.session, speculation.audio = SimpleNamespace(stt_opening=None), b""
    stream = SimpleNamespace(available=True, begin=AsyncMock(), fail=Mock(),
                             append=AsyncMock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(speculation.replay_on(stream))
    stream.fail.assert_called_once_with("request_cancelled")


@pytest.mark.parametrize(("trail", "line"), [
    ([("stt_hedge", {"provider": "elevenlabs", "after_ms": 800}),
      ("stt_hedge_result", {"winner": "none"})],
     "STT: ElevenLabs, no transcript in 0.8 s, OpenAI upload beside it, both failed"),
    ([("stt_commit", {"provider": "elevenlabs", "mode": "eleven_replay"}),
      ("stt_connect_failed", {"error": "OSError", "stage": "tcp", "connect_ms": 200}),
      ("stt_provider_fallback", {"source": "elevenlabs", "reason": "AppError"})],
     "STT: ElevenLabs replay, connect failed (OSError in tcp, 0.2 s) → "
     "ElevenLabs failed (AppError)"),
    ([("tts_connect_start", {"provider": "inworld"}),
      ("tts_hedge_result", {"provider": "inworld", "winner": "inworld"}),
      ("tts_segment_failed", {"error": "AppError"}),
      ("tts_connect_start", {"provider": "openai", "attempt": "hedge"}),
      ("tts_connect_cancelled", {"provider": "openai", "attempt": "hedge"})],
     "TTS: Inworld, used, failed (AppError) → OpenAI beside it, cancelled"),
    ([("tts_connect_start", {"provider": "inworld"}), ("tts_hedge_result", {"winner": "none"})],
     "TTS: Inworld, both failed"),
    ([("tts_connect_start", {"provider": "mistral", "attempt": "primary"}),
      ("tts_connect_start", {"provider": "inworld", "attempt": "hedge"}),
      ("tts_hedge_result", {"provider": "mistral", "attempt": "primary", "winner": "inworld",
                            "beside": True})],
     "TTS: Mistral → Inworld beside it, used"),
    ([("tts_connect_start", {"provider": "mistral", "attempt": "primary"}),
      ("tts_silent", {"provider": "mistral", "attempt": "primary", "after_ms": 3000}),
      ("tts_connect_start", {"provider": "mistral", "attempt": "hedge"}),
      ("tts_hedge_result", {"provider": "mistral", "attempt": "primary", "winner": "mistral",
                            "beside": True})],
     "TTS: Mistral, silent for 3.0 s → Mistral beside it, used"),
    ([("tts_provider_skipped", {"provider": "mistral", "reason": "http_401"}),
      ("tts_connect_start", {"provider": "inworld", "attempt": "primary"}),
      ("tts_segment_failed", {"provider": "inworld", "attempt": "primary", "error": "OSError"}),
      ("tts_fallback", {"provider": "inworld", "attempt": "primary", "error": "OSError"}),
      ("tts_connect_start", {"provider": "inworld", "attempt": "retry"})],
     "TTS: Mistral paused (http_401) → Inworld, failed (OSError) → Inworld"),
    ([("tts_connect_start", {"provider": "mistral", "attempt": "primary"}),
      ("tts_fallback", {"provider": "mistral", "attempt": "primary", "error": "TimeoutError"}),
      ("tts_connect_start", {"provider": "inworld", "attempt": "retry"})],
     "TTS: Mistral, failed (TimeoutError) → Inworld"),
])
def test_a_trace_names_what_each_provider_came_to(trail, line):
    assert speech_summary([(event, 0, fields) for event, fields in trail]) == [line]
