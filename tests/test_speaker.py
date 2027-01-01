"""Voice turns: speculative answers, confirmation, streamed replies and local stop behavior."""

import asyncio
import base64
import contextlib
import json
import logging
import re
from dataclasses import replace
from struct import pack, unpack
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from bratan_ai import speech_check
from bratan_ai.errors import AppError
from bratan_ai.journal import HOUSEHOLD
from bratan_ai.prompts import READ_ALOUD
from bratan_ai.provider import ModelResult
from bratan_ai.speech import Notice, Transcript
from bratan_ai.voice import SPOKEN_REPLY
from bratan_ai.voice_session import MAX_REQUEST_BLOCKS, MIC_BLOCK, TurnDetector, VoiceSession
from bratan_ai.web import create_app
from starlette.websockets import WebSocketState

VOICE = pack("<h", 1000) * (MIC_BLOCK // 2)
NOISE = pack("<h", 1500) * (MIC_BLOCK // 2)  # As loud as speech; VoiceOnly hears none in it.
QUIET = bytes(MIC_BLOCK)
TENTATIVE_QUIET = 30  # 600 ms
PAUSE_QUIET = 100  # the 2 s pause used by these tests


def test_detector_reports_tentative_and_confirmed_ends_and_keeps_the_lead_in():
    detector = TurnDetector(2000, 600)
    assert detector.feed(QUIET * 20 + VOICE * 4) == ["onset"]
    assert detector.feed(QUIET * (TENTATIVE_QUIET - 1)) == []
    assert detector.feed(QUIET) == ["tentative"]
    assert detector.feed(QUIET * (PAUSE_QUIET - TENTATIVE_QUIET - 1)) == []
    assert detector.feed(QUIET) == ["confirmed"]
    # Lead-in from before the onset and at most 500 ms of trailing quiet are kept.
    assert detector.trimmed() == QUIET * 20 + VOICE * 4 + QUIET * 25


def test_detector_resumes_only_on_sustained_speech_after_a_tentative_end():
    detector = TurnDetector(2000, 600)
    detector.feed(VOICE * 4 + QUIET * TENTATIVE_QUIET)
    assert detector.feed(VOICE * 2 + QUIET * 10) == []  # a click does not resume the turn
    assert detector.feed(VOICE * 3) == ["resumed"]
    assert detector.feed(QUIET * TENTATIVE_QUIET) == ["tentative"]
    short = TurnDetector(2000, 600)
    short.feed(VOICE * 4 + QUIET * 10)
    assert short.feed(VOICE + QUIET * TENTATIVE_QUIET) == ["tentative"]  # gaps before 600 ms


def test_detector_measures_the_speech_and_the_sound_that_resumes_it_for_the_logs():
    faint = pack("<h", 300) * (MIC_BLOCK // 2)
    detector = TurnDetector(2000, 600)
    detector.feed(QUIET * 20 + VOICE * 6 + QUIET * TENTATIVE_QUIET)
    assert detector.onset_level == 1000 and detector.speech_level == 1000
    assert detector.feed(faint * 3) == ["resumed"]  # measured; the decision is unchanged
    assert detector.resume_level == 300
    assert detector.speech_level == 1000  # sound after the first pause is not the speech level


def test_detector_notes_where_in_the_stream_each_event_happened():
    detector = TurnDetector(2000, 600)
    detector.feed(QUIET * 10 + VOICE * 4)
    assert detector.at == {"onset": 13}  # the third loud block of the stream
    detector.feed(QUIET * TENTATIVE_QUIET + VOICE * 3)
    assert detector.at == {"onset": 13, "tentative": 44, "resumed": 47}


def test_detector_drops_a_start_without_speech_and_listens_again():
    detector = TurnDetector(2000, 600)
    assert detector.feed(QUIET * 10 + NOISE * 4) == ["onset"]
    assert detector.feed(QUIET * TENTATIVE_QUIET) == ["tentative"]
    detector.drop()
    assert not detector.speaking
    assert detector.feed(QUIET * 10 + VOICE * 4) == ["onset"]
    # The request keeps its lead-in, which no longer reaches the dropped sound.
    assert detector.trimmed() == QUIET * 22 + VOICE * 4 and detector.onset_level == 1000


def test_detector_overlooks_a_resumption_without_speech():
    detector = TurnDetector(2000, 600)
    detector.feed(VOICE * 4 + QUIET * 35)
    assert detector.feed(NOISE * 3) == ["resumed"]
    assert detector.feed(NOISE * 3 + QUIET * 10) == []
    assert detector.overlook() == []  # The pause has gone on for 51 blocks, noise included.
    assert detector.feed(QUIET * (PAUSE_QUIET - 52)) == []
    assert detector.feed(QUIET) == ["confirmed"]
    long = TurnDetector(2000, 600)
    long.feed(VOICE * 4 + QUIET * 95)
    assert long.feed(NOISE * 10) == ["resumed"]
    assert long.overlook() == ["confirmed"]  # The noise outlasted the pause.


def test_capture_rejects_overlong_utterance_before_transcribing_partial_command():
    # Speech-like: loud syllables with short dips to the room's level (a constant level would be
    # background).
    dip = pack("<h", 100) * (MIC_BLOCK // 2)
    talk = (pack("<h", 3000) * (MIC_BLOCK // 2) * 4 + dip) * (MAX_REQUEST_BLOCKS // 5 + 1)
    with pytest.raises(AppError, match="shorter request"):
        TurnDetector(2000).feed(talk)


class SpeakerSocket:
    client_state = WebSocketState.CONNECTED

    def __init__(self):
        self.inbound = asyncio.Queue()
        self.outbound = asyncio.Queue()
        self.events = []
        self.audio = []
        self.send_bytes = AsyncMock(side_effect=self.audio.append)

    async def receive(self):
        return await self.inbound.get()

    async def send_json(self, event):
        self.events.append(event)
        self.outbound.put_nowait(event)

    def put(self, *, pcm=None, command=None):
        message = {"type": "websocket.receive"}
        message.update({"bytes": pcm} if pcm is not None else {"text": command})
        self.inbound.put_nowait(message)

    def speak(self, voice_blocks=4, quiet_blocks=PAUSE_QUIET):
        if voice_blocks:
            self.put(pcm=VOICE * voice_blocks)
        for start in range(0, quiet_blocks, 10):
            self.put(pcm=QUIET * min(10, quiet_blocks - start))

    async def event(self, kind):
        async with asyncio.timeout(20):  # Reached only by a hang, however busy the machine.
            while (event := await self.outbound.get())["type"] != kind:
                pass
        return event["value"]

    def kinds(self):
        return [event["type"] for event in self.events]


def services(transcripts, spoken=None, *, commit_error=None, speak_error=None):
    """Live transcription and synthesis fixtures for one test."""
    spoken = [] if spoken is None else spoken
    transcribers = []

    class Transcriber:
        def __init__(self, store, key, mark, *, model):
            self.available = False
            self.failure = None
            self.audio = bytearray()
            self.commits = 0
            transcribers.append(self)

        async def open(self):
            self.available = True

        async def begin(self):
            self.audio.clear()

        async def append(self, pcm):
            self.audio.extend(pcm)

        async def commit(self):
            self.commits += 1
            if commit_error:
                raise commit_error
            return transcripts.pop(0)

        def settle(self):
            pass

        async def close(self):
            pass

    class Speech:
        def __init__(self, store, key, mark, voice="cedar", *, model, max_seconds,
                     connect_timeout):
            self.mark = mark
            self.voice = voice

        async def open(self):
            pass

        async def speak(self, script, emit):
            spoken.append(script)
            if speak_error:
                await speak_error(emit)
            await emit(b"ab" * len(script))
            return 2 * len(script)

        async def finish(self):
            pass

        async def close(self):
            pass

    return Transcriber, Speech, transcribers, spoken


def with_retry(Speech, retried):
    """SpeechStream for one speculation: its first connection is Speech; the OpenAI connection
    a failure falls back to speaks every part it gets."""
    made = []

    class Retry:
        def __init__(self, store, key, mark, voice="cedar", *, model, max_seconds,
                     connect_timeout):
            self.mark = mark

        async def open(self):
            self.mark("tts_connect_start")

        async def speak(self, script, emit):
            retried.append(script)
            await emit(b"cd" * len(script))
            return 2 * len(script)

        async def finish(self):
            pass

        async def close(self):
            pass

    def connect(*args, **kwargs):
        made.append((Retry if made else Speech)(*args, **kwargs))
        return made[-1]
    return connect


async def wait_for(predicate, timeout=20):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.005)


# What the demo model says to anything that asks for neither a lamp nor the temperature.
DEMO_REPLY = "Demo mode. Ask for the temperature or ask to turn on the lamp."


def session_app(tmp_path):
    return create_app(tmp_path, demo=True)


def configure(runtime, **settings):
    runtime.store.save_settings(daily=1_000_000, monthly=10_000_000, live_pause_ms=2000, **settings)


@pytest.mark.parametrize("end_reason", ["stopped", "idle"])
def test_new_wake_has_no_context_from_a_closed_speaker_call(tmp_path, end_reason):
    class Provider:
        def __init__(self):
            self.user_messages = []

        async def stream(self, items, allowed, **kwargs):
            self.user_messages.append(
                [item["content"] for item in items if item.get("role") == "user"])
            yield "Готово."
            yield ModelResult([])

    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1)
            runtime.provider = Provider()
            transcript = ["Какая была температура в спальне?", "А вчера?"]
            Transcriber, Speech, transcribers, _ = services(transcript.copy())
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                for number, reason in enumerate((end_reason, "stopped")):
                    socket = SpeakerSocket()
                    speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
                    speaker.idle_seconds = 0.25
                    call = asyncio.create_task(speaker.run())
                    await socket.event("ready")
                    await wait_for(lambda number=number: len(transcribers) > number
                                   and transcribers[number].available)
                    socket.speak()
                    await socket.event("audio_end")
                    socket.put(command="playback_finished")
                    socket.put(command="listen")
                    if reason == "stopped":
                        socket.put(command="stop")
                    assert (await socket.event("closed"))["reason"] == reason
                    await call

            assert runtime.provider.user_messages == [[transcript[0]], [transcript[1]]]
            threads = runtime.journal.list(HOUSEHOLD)
            assert len(threads) == 2
            assert {thread["title"] for thread in threads} == set(transcript)

    asyncio.run(scenario())


def test_two_household_turns_stream_replies_and_ignore_echo(tmp_path, caplog):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1)
            socket = SpeakerSocket()
            speaker = VoiceSession(
                socket, runtime, HOUSEHOLD, household=True, call_id="0123456789abcdef",
            )
            speaker.idle_seconds = 0.2
            Transcriber, Speech, transcribers, spoken = services(["Как у тебя дела?", "Привет"])
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                for number in (1, 2):
                    socket.speak()
                    await socket.event("processing")
                    await socket.event("reply")
                    await socket.event("audio_end")
                    if number == 1:  # An earlier integration does not report the player's start.
                        socket.put(command=json.dumps({"type": "reply_playing", "ms": 60_000}))
                    socket.speak()  # Leaked reply audio while the speaker owns playback.
                    socket.put(command="playback_finished")
                    socket.put(command="listen")
                    if number == 1:
                        await wait_for(lambda: speaker.phase == "listening")
                assert (await socket.event("closed"))["reason"] == "idle"
                await call

            assert transcribers[0].commits == 2
            assert spoken == [DEMO_REPLY, DEMO_REPLY]
            assert socket.audio == [b"ab" * len(text) for text in spoken]
            threads = runtime.journal.list("dashboard-admin")
            assert len(threads) == 1
            page = runtime.journal.page(threads[0]["id"], "dashboard-admin")
            assert [turn["user_text"] for turn in page["turns"]] == ["Как у тебя дела?", "Привет"]
            assert all(turn["status"] == "complete" for turn in page["turns"])
            first_turn = page["turns"][0]["id"]
            trace = runtime.journal.trace(threads[0]["id"], first_turn, "dashboard-admin")
            timing = next(frame for frame in trace if frame["label"] == "Voice turn timing")
            assert timing["data"]["outcome"] == "answered"
            assert timing["data"]["stt"] == "live"
            # The trace names its call, and the call's log names the thread and the turn.
            assert timing["data"]["call_id"] == "0123456789abcdef"
            assert timing["data"]["call_turn"] == 1
            assert timing["data"]["summary"][0].startswith("STT: OpenAI live, transcript at ")
            assert type(timing["data"]["loop_lag_ms"]) is int
            return f"thread_id={threads[0]['id']} turn_id={first_turn}"

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        saved_line = asyncio.run(scenario())
    events = [r.getMessage() for r in caplog.records if r.name == "uvicorn.error.voice"]
    assert all("call=0123456789abcdef" in line for line in events)
    assert any("event=turn_saved" in line and saved_line in line for line in events)
    for number in (1, 2):
        names = [line.split("event=")[1].split()[0] for line in events if f"turn={number} " in line]
        # Speculative steps run concurrently with listening, so only their own order is fixed.
        for milestones in (
            ["speech_started", "tentative_endpoint", "confirmed", "turn_committed",
             "reply_started", "first_audio_sent", "audio_sent", "player_control_received",
             "turn_summary"],
            ["tentative_endpoint", "stt_commit", "stt_final", "agent_started", "turn_committed"],
        ):
            assert [name for name in names if name in milestones] == milestones
        summary = next(
            line for line in events if f"turn={number} " in line and "turn_summary" in line)
        assert "outcome=answered" in summary and "ttfu_ms=" in summary
        # The player began a minute after the reply was announced, and that after the speech.
        assert [int(ms) // 60_000 for ms in re.findall(r" playing_ms=(\d+)", summary)] == (
            [1] if number == 1 else [])
    [closed] = [line for line in events if "event=closed" in line]
    assert " turn=2 " in closed
    assert "reason=idle outcomes=answered,answered first_onset_ms=" in closed
    assert int(closed.split("first_onset_ms=")[1].split()[0]) >= 0
    assert all("Как у тебя дела?" not in line and "Привет" not in line for line in events)


def test_streamed_voice_skips_citations_and_keeps_them_in_the_transcript(tmp_path):
    first = "Новое кафе открывается на Верхнем Вест-Сайде, рядом с 81-й улицей."
    citations = (
        " ([Patch](https://example.org/opening), "
        "[West Side Rag](https://example.org/openings_(week)))"
    )

    async def scenario():
        continue_reply = asyncio.Event()

        class Provider:
            async def stream(self, items, allowed, **kwargs):
                yield first + " "
                await continue_reply.wait()
                yield "Она уже работает." + citations[:12]
                for char in citations[12:]:
                    yield char
                yield ModelResult([])

        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1)
            runtime.provider = Provider()
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, spoken = services(["Когда откроется кафе?"])
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak()
                assert (await socket.event("reply")).strip() == first
                await wait_for(lambda: spoken == [first])  # Audio starts before the citations.
                continue_reply.set()
                await socket.event("audio_end")
                socket.put(command="stop")
                await call
            assert spoken == [first, "Она уже работает."]
            [thread] = runtime.journal.list(HOUSEHOLD)
            [turn] = runtime.journal.page(thread["id"], HOUSEHOLD)["turns"]
            assert turn["response"] == first + " Она уже работает." + citations

    asyncio.run(scenario())


def test_reply_audio_and_turn_wait_for_the_confirmed_end_of_speech(tmp_path):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1)
            runtime.provider.warm = opened = Mock()
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, spoken = services(["Привет"])
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak(quiet_blocks=TENTATIVE_QUIET + 10)
                await wait_for(lambda: spoken)  # synthesized speculatively
                await asyncio.sleep(0.05)
                opened.assert_called_once_with()  # The connections, when the speech began.
                assert "processing" not in socket.kinds()
                assert "reply" not in socket.kinds() and not socket.audio
                assert not runtime.journal.list("dashboard-admin")  # no turn before confirmation
                socket.speak(voice_blocks=0, quiet_blocks=PAUSE_QUIET - TENTATIVE_QUIET - 10)
                await socket.event("audio_end")
                kinds = socket.kinds()
                assert kinds.index("processing") < kinds.index("input") < kinds.index("reply")
                assert socket.audio == [b"ab" * len(spoken[0])]
                socket.put(command="stop")
                await call
            assert len(runtime.journal.list("dashboard-admin")) == 1

    asyncio.run(scenario())


class SlowModel:
    """Answers each request after `release` is set; optionally saves a memory first."""

    def __init__(self, *, remember=False):
        self.requests = []
        self.release = asyncio.Event()
        self.remember = remember

    async def stream(self, items, *args, **kwargs):
        question = next(item["content"] for item in reversed(items) if item.get("role") == "user")
        if any(item.get("type") == "function_call_output" for item in items):
            yield "Запомнил."
            yield ModelResult([])
            return
        self.requests.append(question)
        await self.release.wait()
        if self.remember:
            yield ModelResult([{"type": "function_call", "name": "propose_memory",
                                "call_id": "memory", "arguments": json.dumps({"text": question})}])
        else:
            yield f"Ответ на: {question}"
            yield ModelResult([])


def test_resumed_speech_abandons_speculation_and_transcribes_the_whole_turn(tmp_path, caplog):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1)
            model = SlowModel(remember=True)
            runtime.provider = model
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, spoken = services(["Запомни код"])
            upload = AsyncMock(return_value="Запомни код от гаража")
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch("bratan_ai.voice_session.transcribe", upload),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak(quiet_blocks=TENTATIVE_QUIET + 5)
                await wait_for(lambda: model.requests == ["Запомни код"])
                socket.speak(voice_blocks=6, quiet_blocks=PAUSE_QUIET)  # the user goes on
                await wait_for(lambda: len(model.requests) == 2)
                assert runtime.knowledge.view("dashboard-admin")["memories"] == []
                model.release.set()
                await socket.event("audio_end")
                socket.put(command="stop")
                await call

            assert model.requests == ["Запомни код", "Запомни код от гаража"]
            assert upload.await_count == 1
            uploaded = upload.await_args.args[2]
            assert uploaded.count(VOICE) == 10  # both parts of the sentence, as one recording
            memories = runtime.knowledge.view("dashboard-admin")["memories"]
            assert [memory["body"] for memory in memories] == ["Запомни код от гаража"]
            [thread] = runtime.journal.list("dashboard-admin")
            page = runtime.journal.page(thread["id"], "dashboard-admin")
            assert [turn["user_text"] for turn in page["turns"]] == ["Запомни код от гаража"]
            assert spoken == ["Запомнил."]

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    lines = [r.getMessage() for r in caplog.records if r.name == "uvicorn.error.voice"]
    assert any("event=speculation_cancelled" in line and "reason=speech_resumed" in line
               and "stage=answering" in line for line in lines)
    assert any("event=stt_commit" in line and "mode=upload" in line for line in lines)
    [resumed] = [line for line in lines if "event=speech_resumed" in line]
    assert "gen=1 rms=1000 speech_rms=1000 floor=0" in resumed
    [summary] = [line for line in lines if "event=turn_summary" in line]
    uploaded_ms = int(summary.split("uploaded_ms=")[1].split()[0])
    assert "uploads=1 " in summary and uploaded_ms > 0 and "speech_rms=1000 " in summary


@pytest.mark.parametrize("household", [False, True], ids=["dashboard", "speaker"])
@pytest.mark.parametrize("initial, replay_fails, fallback", [
    ("pending", False, True),
    ("completed", False, True),
    ("pending", True, True),
    ("pending", False, False),
    ("pending", True, False),
])
def test_eleven_resumed_speech_replays_whole_request(
    tmp_path, caplog, household, initial, replay_fails, fallback,
):
    """A cancelled manual commit must not count as a provider outage. Here the next tentative
    endpoint comes before the fresh stream begun at the resumption is open, so the whole request
    is replayed on that stream once it opens."""
    from test_speech_providers import RealtimeSocket

    first_text = "Запомни код"
    full_text = "Запомни код от гаража"

    async def scenario():
        def respond_first(event):
            if event.get("commit") and initial == "completed":
                return [{"message_type": "committed_transcript", "text": first_text}]
            return []

        def respond_replay(event):
            if not event.get("commit"):
                return []
            if replay_fails:
                return [{"message_type": "transcriber_error"}]
            return [{"message_type": "committed_transcript", "text": full_text}]

        upstreams = [RealtimeSocket(respond_first), RealtimeSocket(respond_replay)]
        for upstream in upstreams:
            upstream.events.put_nowait(json.dumps({"message_type": "session_started"}))
        urls = []

        async def connect(url, **kwargs):
            upstream = upstreams[len(urls)]
            if urls and initial == "pending":
                # The first commit can still arrive after its waiter was cancelled.
                upstreams[0].events.put_nowait(json.dumps({
                    "message_type": "committed_transcript", "text": first_text,
                }))
            urls.append(url)
            return upstream

        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1, stt_provider="elevenlabs",
                      stt_fallback="openai" if fallback else "none")
            runtime.store.replace_speech_key("elevenlabs", "fixture-elevenlabs-" + "a" * 24)
            runtime.store.manual_price("elevenlabs", "stt", "scribe_v3_live", 220_000)
            model = SlowModel(remember=True)
            runtime.provider = model
            socket = SpeakerSocket()
            user = HOUSEHOLD if household else "dashboard-admin"
            thread = None if household else runtime.journal.create(user)["id"]
            session = VoiceSession(socket, runtime, user, household=household, thread_id=thread)
            _, Speech, _, spoken = services([])
            upload = AsyncMock(return_value=full_text)
            with (
                patch("bratan_ai.speech_providers.connect", connect),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch("bratan_ai.voice_session.transcribe", upload),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(session.run())
                try:
                    await socket.event("ready")
                    await wait_for(lambda: session.stt.available)
                    socket.speak(quiet_blocks=TENTATIVE_QUIET + 5)
                    await wait_for(lambda: any(e["commit"] for e in upstreams[0].sent))
                    if initial == "completed":
                        await wait_for(lambda: model.requests == [first_text])
                    socket.speak(voice_blocks=6, quiet_blocks=PAUSE_QUIET)
                    if replay_fails and not fallback:
                        await socket.event("error")
                    else:
                        await wait_for(lambda: full_text in model.requests)
                        assert not runtime.knowledge.view("dashboard-admin")["memories"]
                        model.release.set()
                        await socket.event("audio_end")
                finally:
                    socket.put(command="stop")
                    await call

            assert len(urls) == 2, "The whole utterance must be retried with ElevenLabs first"
            replayed = b"".join(base64.b64decode(event["audio_base_64"])
                                 for event in upstreams[1].sent)
            assert replayed.count(VOICE) == 10  # Both parts, not just the resumed speech.
            assert upload.await_count == int(replay_fails and fallback)
            assert runtime.store.usage()["unsettled"] == 0
            assert all(upstream.closed for upstream in upstreams)
            memories = runtime.knowledge.view("dashboard-admin")["memories"]
            if replay_fails and not fallback:
                assert not model.requests and not spoken and not memories
                if thread:
                    assert not runtime.journal.page(thread, user)["turns"]
                else:
                    assert not runtime.journal.list(user)
                return
            if replay_fails:
                assert upload.await_args.args[2] == replayed
            assert model.requests == ([first_text, full_text] if initial == "completed"
                                      else [full_text])
            assert spoken == ["Запомнил."]
            assert [memory["body"] for memory in memories] == [full_text]
            page = runtime.journal.page(session.thread_id, user)
            assert [turn["user_text"] for turn in page["turns"]] == [full_text]

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    lines = [r.getMessage() for r in caplog.records]
    [replay] = [line for line in lines
                if "event=stt_commit" in line and "mode=eleven_replay" in line]
    assert "reason=fresh_stream" in replay
    assert any("event=stt_restart" in line and
               f"reason={'commit_cancelled' if initial == 'pending' else 'committed'}" in line
               for line in lines)
    assert len([line for line in lines if "event=stt_provider_fallback" in line]) == int(
        replay_fails and fallback)
    if not replay_fails or fallback:
        [summary] = [line for line in lines if "event=turn_summary" in line]
        assert f"side=app-{'speaker' if household else 'dashboard'}" in summary
        assert f"stt_provider={'openai' if replay_fails else 'elevenlabs'}" in summary
        assert f"uploads={int(replay_fails)} " in summary


@pytest.mark.parametrize("commit_fails, fallback", [(False, True), (True, True), (True, False)])
def test_eleven_resumed_speech_continues_on_a_fresh_stream(
    tmp_path, caplog, commit_fails, fallback,
):
    """Resumed speech starts a fresh ElevenLabs stream at once and catches it up with the whole
    request, so the next tentative endpoint commits it like live speech instead of a replay."""
    from test_speech_providers import RealtimeSocket

    full_text = "Запомни код от гаража"

    async def scenario():
        def respond_fresh(event):
            if not event.get("commit"):
                return []
            if commit_fails:
                return [{"message_type": "transcriber_error", "error": "fixture"}]
            return [{"message_type": "committed_transcript", "text": full_text}]

        def respond_replay(event):
            if event.get("commit"):
                return [{"message_type": "committed_transcript", "text": full_text}]
            return []

        upstreams = [RealtimeSocket(lambda event: []), RealtimeSocket(respond_fresh),
                     RealtimeSocket(respond_replay)]
        for upstream in upstreams:
            upstream.events.put_nowait(json.dumps({"message_type": "session_started"}))
        urls = []

        async def connect(url, **kwargs):
            urls.append(url)
            return upstreams[len(urls) - 1]

        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1, stt_provider="elevenlabs",
                      stt_fallback="openai" if fallback else "none", languages="uk,zh")
            runtime.store.replace_speech_key("elevenlabs", "fixture-elevenlabs-" + "a" * 24)
            runtime.store.manual_price("elevenlabs", "stt", "scribe_v3_live", 220_000)
            model = SlowModel(remember=True)
            runtime.provider = model
            socket = SpeakerSocket()
            session = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            _, Speech, _, spoken = services([])
            upload = AsyncMock(return_value=full_text)
            with (
                patch("bratan_ai.speech_providers.connect", connect),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch("bratan_ai.voice_session.transcribe", upload),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(session.run())
                try:
                    await socket.event("ready")
                    await wait_for(lambda: session.stt.available)
                    first = session.stt
                    socket.speak(quiet_blocks=TENTATIVE_QUIET + 5)
                    await wait_for(lambda: any(e["commit"] for e in upstreams[0].sent))
                    socket.speak(voice_blocks=3, quiet_blocks=0)  # the user goes on
                    await wait_for(lambda: session.stt is not first and session.stt.available)
                    socket.speak(voice_blocks=3, quiet_blocks=PAUSE_QUIET)
                    await wait_for(lambda: full_text in model.requests)
                    model.release.set()
                    await socket.event("audio_end")
                finally:
                    socket.put(command="stop")
                    await call

            assert model.requests == [full_text]
            assert spoken == ["Запомнил."]
            fresh = b"".join(base64.b64decode(event["audio_base_64"])
                             for event in upstreams[1].sent)
            assert fresh.count(VOICE) == 10  # The whole request: caught up, then live.
            assert upstreams[1].sent[-1]["commit"]
            assert len(urls) == (3 if commit_fails and not fallback else 2)
            # Every stream of the call hears the home's languages before its audio.
            assert all(upstream.sent[0]["previous_text"] == "українська, 中文"
                       for upstream in upstreams[:len(urls)])
            assert upload.await_count == int(commit_fails and fallback)
            assert runtime.store.usage()["unsettled"] == 0
            assert all(upstream.closed for upstream in upstreams[:len(urls)])
            memories = runtime.knowledge.view("dashboard-admin")["memories"]
            assert [memory["body"] for memory in memories] == [full_text]

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    lines = [r.getMessage() for r in caplog.records]
    assert any("event=stt_restart" in line and "reason=commit_cancelled" in line for line in lines)
    assert any("event=stt_resume_caught_up" in line and "gen=1" in line for line in lines)
    assert any("event=tentative_endpoint" in line and "gen=2" in line and "stt=live" in line
               for line in lines)
    assert any("event=stt_commit" in line and "gen=2" in line and "mode=live" in line
               for line in lines)
    replays = [line for line in lines
               if "event=stt_commit" in line and "mode=eleven_replay" in line]
    assert len(replays) == int(commit_fails and not fallback)


@pytest.mark.parametrize(("opens", "resumes"), [(True, False), (False, False), (True, True)])
def test_eleven_request_before_the_stream_opens_waits_for_it(
        tmp_path, monkeypatch, caplog, opens, resumes):
    """A request whose endpoint comes while the session's stream is still opening is replayed
    on that stream once it opens, not on a second one, even if its speech goes on meanwhile; if
    it cannot open, the upload follows."""
    from test_speech_providers import RealtimeSocket

    for limit in ("speech_providers.ELEVEN_CONNECT_TIMEOUT", "voice_session.HEDGE",
                  "speech_providers.ELEVEN_COMMIT_TIMEOUT", "voice_session.STT_DEADLINE"):
        monkeypatch.setattr("bratan_ai." + limit, 60)  # However busy this computer is.
    text = "Включи свет на кухне"

    async def scenario():
        def respond(event):
            if event.get("commit"):
                return [{"message_type": "committed_transcript", "text": text}]
            return []

        upstream = RealtimeSocket(respond)
        upstream.events.put_nowait(json.dumps({"message_type": "session_started"}))
        urls, release = [], asyncio.Event()

        async def connect(url, **kwargs):
            urls.append(url)
            await release.wait()
            if not opens:
                raise OSError("fixture")
            return upstream

        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, stt_provider="elevenlabs")
            runtime.store.replace_speech_key("elevenlabs", "fixture-elevenlabs-" + "a" * 24)
            runtime.store.manual_price("elevenlabs", "stt", "scribe_v3_live", 220_000)
            model = SlowModel()
            runtime.provider = model
            socket = SpeakerSocket()
            session = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            _, Speech, _, spoken = services([])
            upload = AsyncMock(return_value=text)
            with (
                patch("bratan_ai.speech_providers.connect", connect),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch("bratan_ai.voice_session.transcribe", upload),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(session.run())
                try:
                    await socket.event("ready")
                    socket.speak(quiet_blocks=TENTATIVE_QUIET + 5)
                    await wait_for(lambda: logged(caplog, "tentative_endpoint"))
                    if resumes:
                        socket.speak(quiet_blocks=TENTATIVE_QUIET + 5)
                        await wait_for(lambda: logged(caplog, "tentative_endpoint", gen=2))
                    release.set()
                    socket.speak(voice_blocks=0, quiet_blocks=PAUSE_QUIET)
                    await wait_for(lambda: text in model.requests)
                    model.release.set()
                    await socket.event("audio_end")
                finally:
                    socket.put(command="stop")
                    await call

            assert model.requests == [text] and spoken == [f"Ответ на: {text}"]
            assert len(urls) == 1
            replayed = b"".join(base64.b64decode(event["audio_base_64"])
                                for event in upstream.sent if "audio_base_64" in event)
            assert replayed.count(VOICE) == (4 * (1 + resumes) if opens else 0)
            assert upload.await_count == int(not opens)
            assert runtime.store.usage()["unsettled"] == 0

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    lines = [r.getMessage() for r in caplog.records]
    assert any("event=tentative_endpoint" in line and "gen=1" in line and "stt=upload" in line
               for line in lines)
    assert any("mode=eleven_replay" in line and "reason=fresh_stream" in line for line in lines)
    assert not any("event=stt_restart" in line for line in lines)


@pytest.mark.parametrize(("heard", "told"), [
    ("en", " Language of the user's latest message: English."), ("uk", ""), (None, "")])
def test_the_agent_is_told_how_to_speak_and_which_home_language_it_heard(tmp_path, heard, told):
    """Right after the user's words, in the first round and once a tool has answered; nothing
    about a language the home did not list, or when OpenAI's upload stands in for ElevenLabs."""
    from test_speech_providers import RealtimeSocket, label

    text = "What time is it?"

    class Model:
        def __init__(self):
            self.rounds = []

        async def stream(self, items, *args, **kwargs):
            asked = next(i for i, item in enumerate(items) if item.get("content") == text)
            self.before = items[:asked]
            self.rounds.append([item["content"] for item in items[asked + 1:]
                                if item.get("role") == "developer"])
            if len(self.rounds) == 1:
                yield ModelResult([{"type": "function_call", "name": "list_reminders",
                                    "call_id": "read", "arguments": "{}"}])
            else:
                yield "Noon."
                yield ModelResult([])

    async def scenario():
        def respond(event):
            if not event["commit"]:
                return []
            if heard is None:
                return [{"message_type": "transcriber_error"}]
            return [{"message_type": "committed_transcript", "text": text}, label(heard)]

        upstream = RealtimeSocket(respond)
        upstream.events.put_nowait(json.dumps({"message_type": "session_started"}))
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, stt_provider="elevenlabs", languages="ru,en")
            runtime.store.replace_speech_key("elevenlabs", "fixture-elevenlabs-" + "a" * 24)
            runtime.store.manual_price("elevenlabs", "stt", "scribe_v3_live", 220_000)
            model = runtime.provider = Model()
            socket = SpeakerSocket()
            session = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            _, Speech, _, spoken = services([])
            connect = AsyncMock(return_value=upstream)
            with (
                patch("bratan_ai.speech_providers.connect", connect),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch("bratan_ai.voice_session.transcribe", AsyncMock(return_value=text)),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(session.run())
                try:
                    await socket.event("ready")
                    await wait_for(lambda: session.stt.available)
                    socket.speak()
                    await socket.event("audio_end")
                finally:
                    socket.put(command="stop")
                    await call
        assert "include_language_detection=true" in connect.await_args.args[0]
        assert spoken == ["Noon."] and model.rounds == [[READ_ALOUD + told]] * 2
        assert SPOKEN_REPLY in model.before  # After the words it sent reminders to a speaker.

    asyncio.run(scenario())


def test_an_upload_abandoned_by_resumed_speech_logs_what_it_heard(tmp_path, caplog):
    def logged(event):
        return [r.getMessage() for r in caplog.records if f"event={event}" in r.getMessage()]

    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime)
            model = SlowModel()
            model.release.set()
            runtime.provider = model
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, _ = services(["Включи свет"])
            first_upload = asyncio.Event()
            uploads = []

            async def upload(store, key, pcm, rate, *, model):
                uploads.append(len(pcm))
                if len(uploads) == 1:
                    await first_upload.wait()  # still running when the user goes on
                    return "Включи свет"
                return "Включи свет на кухне"

            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch("bratan_ai.voice_session.transcribe", upload),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak(quiet_blocks=TENTATIVE_QUIET + 5)
                await wait_for(lambda: model.requests == ["Включи свет"])
                socket.speak(voice_blocks=6, quiet_blocks=TENTATIVE_QUIET + 5)
                await wait_for(lambda: len(uploads) == 1)
                socket.speak(voice_blocks=6, quiet_blocks=PAUSE_QUIET)
                await socket.event("audio_end")
                assert model.requests[-1] == "Включи свет на кухне"
                assert not logged("stt_late_result")
                first_upload.set()
                await wait_for(lambda: logged("stt_late_result"))
                socket.put(command="stop")
                await call
            assert len(uploads) == 2 and uploads[0] < uploads[1]

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    [late] = logged("stt_late_result")
    assert " turn=1 " in late and "gen=2 mode=upload chars=11 ms=" in late
    [summary] = logged("turn_summary")
    assert "uploads=2 " in summary and "stt=upload" in summary


def test_memory_writes_wait_for_confirmation_and_never_run_when_abandoned(tmp_path, caplog):
    def gate_waits():
        return [r for r in caplog.records if "event=write_gate_wait" in r.getMessage()]

    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1)
            model = SlowModel(remember=True)
            model.release.set()  # the model asks to save a memory right away
            runtime.provider = model
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, _ = services(["Запомни код"])
            upload = AsyncMock(return_value="Запомни код семь три ноль девять")
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch("bratan_ai.voice_session.transcribe", upload),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak(quiet_blocks=TENTATIVE_QUIET + 5)
                await wait_for(lambda: len(gate_waits()) == 1)
                await asyncio.sleep(0.05)
                assert runtime.knowledge.view("dashboard-admin")["memories"] == []
                socket.speak(voice_blocks=6, quiet_blocks=PAUSE_QUIET)  # the sentence continues
                await socket.event("audio_end")
                socket.put(command="stop")
                await call
            memories = runtime.knowledge.view("dashboard-admin")["memories"]
            assert [memory["body"] for memory in memories] == ["Запомни код семь три ноль девять"]

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert "tool=propose_memory" in gate_waits()[0].getMessage()


def test_live_transcription_failure_falls_back_to_an_upload(tmp_path, caplog):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime)
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, _ = services(
                [], commit_error=AppError("Live transcription is unavailable.", 502))
            upload = AsyncMock(return_value="Привет")
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch("bratan_ai.voice_session.transcribe", upload),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak()
                assert (await socket.event("input"))["text"] == "Привет"
                await socket.event("audio_end")
                socket.put(command="stop")
                await call
            assert upload.await_count == 1

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert any("event=stt_fallback" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("midstream", [False, True])
def test_speech_failure_keeps_the_answer_and_reports_what_was_heard(tmp_path, caplog, midstream):
    async def fail(emit):
        if midstream:
            await emit(b"partial!")
        raise AppError("The speech service did not finish the reply.", 502)

    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1)
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, _ = services(["Привет"], speak_error=fail)
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", with_retry(Speech, [])),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak()
                await socket.event("audio_end")
                socket.put(command="stop")
                await call
            text = DEMO_REPLY
            assert socket.audio == ([b"partial!"] if midstream else [b"cd" * len(text)])
            [thread] = runtime.journal.list("dashboard-admin")
            [turn] = runtime.journal.page(thread["id"], "dashboard-admin")["turns"]
            assert turn["response"] == text and turn["status"] == "complete"

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    expected = "tts_failed_midstream" if midstream else "tts_fallback"
    assert any(f"event={expected}" in r.getMessage() for r in caplog.records)
    assert any("event=tts_connect_start" in r.getMessage() and "attempt=retry" in r.getMessage()
               for r in caplog.records) is not midstream


@pytest.mark.parametrize("speech_fails", [False, True])
def test_a_failed_turn_speaks_its_notice_in_the_language_of_the_request(tmp_path, speech_fails):
    class Provider:
        async def stream(self, items, allowed, **kwargs):
            raise AppError("The model is unavailable.", 502)
            yield

    async def fail(emit):
        raise AppError("The speech service did not finish the reply.", 502)

    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1)
            runtime.provider = Provider()
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, spoken = services(
                ["Какая завтра погода?"], speak_error=fail if speech_fails else None)
            fallback = []
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", with_retry(Speech, fallback)),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak()
                assert await socket.event("reply") == "The model is unavailable."
                await socket.event("audio_end")
                socket.put(command="stop")
                await call
        assert spoken == ["The model is unavailable."]
        assert fallback == (spoken if speech_fails else [])
        for notice in spoken + fallback:
            assert isinstance(notice, Notice) and notice.sample == "Какая завтра погода?"

    asyncio.run(scenario())


def test_a_wake_without_a_request_closes_with_no_outcome(tmp_path, caplog):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1)
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True,
                                   speaker_entity="assist_satellite.study")
            speaker.idle_seconds = 0.2
            Transcriber, Speech, transcribers, _ = services([])
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                socket.speak(voice_blocks=0, quiet_blocks=5)  # the room, nobody speaking
                assert (await socket.event("closed"))["reason"] == "idle"
                await call

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    [closed] = [r.getMessage() for r in caplog.records if "event=closed" in r.getMessage()]
    assert re.search(r"phase=listening reason=idle outcomes=none first_onset_ms=none "
                     r"speech_check_ms=\d+ speech_audio_ms=\d+ speaker=assist_satellite.study$",
                     closed)


def test_sound_without_words_keeps_the_microphone_open(tmp_path, caplog):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1)
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, spoken = services(["", "Привет"])
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak()  # a noise transcribed as nothing
                await wait_for(lambda: transcribers[0].commits == 1)
                socket.speak()  # the request that follows on the same stream
                await socket.event("audio_end")
                socket.put(command="stop")
                await call
            # "processing" closes a speaker's microphone; only the real request sent it.
            assert socket.kinds().count("processing") == 1 and "no_speech" not in socket.kinds()
            assert spoken == [DEMO_REPLY]
            [thread] = runtime.journal.list("dashboard-admin")
            page = runtime.journal.page(thread["id"], "dashboard-admin")
            assert [turn["user_text"] for turn in page["turns"]] == ["Привет"]

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    [closed] = [r.getMessage() for r in caplog.records if "event=closed" in r.getMessage()]
    assert "reason=stopped outcomes=no_speech,answered " in closed


def test_local_stop_during_a_reply_keeps_the_answer_and_resumes_listening(tmp_path):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1)
            model = SlowModel()
            runtime.provider = model
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, _ = services(["Расскажи сказку"])
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak()
                await socket.event("processing")
                socket.put(command="playback_finished")  # native stop before the reply ends
                socket.put(command="listen")
                await wait_for(lambda: speaker.phase == "listening")
                model.release.set()
                socket.put(command="stop")
                await call
            [thread] = runtime.journal.list("dashboard-admin")
            [turn] = runtime.journal.page(thread["id"], "dashboard-admin")["turns"]
            assert turn["user_text"] == "Расскажи сказку"
            assert turn["response"] == "Ответ на: Расскажи сказку"

    asyncio.run(scenario())


def test_dashboard_uses_the_same_turn_protocol_in_its_selected_thread(tmp_path):
    from bratan_ai.home import HomeAssistant
    from bratan_ai.runtime import SUPERVISOR_PEER
    from bratan_ai.web_voice import VOICE_PROTOCOL
    from test_app import HTTP

    async def scenario():
        app = create_app(tmp_path)
        user = "example-admin"
        Transcriber, Speech, transcribers, spoken = services(["Как у тебя дела?", "Привет"])
        incoming = asyncio.Queue()
        outgoing = asyncio.Queue()

        def question():
            incoming.put_nowait({"type": "websocket.receive", "bytes": VOICE * 4})
            for _ in range(10):
                incoming.put_nowait({"type": "websocket.receive", "bytes": QUIET * 10})

        def command(value):
            incoming.put_nowait({"type": "websocket.receive", "text": value})

        async def collect_until(kind):
            events = []
            async with asyncio.timeout(20):
                while True:
                    message = await outgoing.get()
                    if "bytes" in message:
                        events.append(("bytes", message["bytes"]))
                        continue
                    event = json.loads(message["text"])
                    events.append((event["type"], event["value"]))
                    if event["type"] == kind:
                        return events

        with (
            patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            patch.object(HomeAssistant, "is_admin", AsyncMock(return_value=True)),
            patch.object(HomeAssistant, "watch", AsyncMock()),
            patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
            patch("bratan_ai.speech_providers.SpeechStream", Speech),
        ):
            async with app.router.lifespan_context(app):
                runtime = app.state.runtime
                runtime.store.save_settings(daily=1_000_000, monthly=10_000_000, live_pause_ms=2000)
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
                    accepted = await asyncio.wait_for(outgoing.get(), 20)
                    assert accepted["subprotocol"] == VOICE_PROTOCOL
                    await collect_until("ready")
                    await wait_for(lambda: transcribers and transcribers[0].available)
                    timestamps = []
                    for text in ("Как у тебя дела?", "Привет"):
                        question()
                        events = await collect_until("audio_end")
                        kinds = [kind for kind, _ in events]
                        if "turn_result" not in kinds:
                            events += await collect_until("turn_result")
                            kinds = [kind for kind, _ in events]
                        turn = dict(events)["input"]
                        result = dict(events)["turn_result"]
                        assert turn["text"] == text and result["id"] == turn["id"]
                        assert turn["created"] < result["response_sent_at"]
                        order = [kinds.index(kind) for kind in
                                 ("processing", "input", "reply", "bytes", "audio_end")]
                        assert order == sorted(order)
                        # Debug frames follow their turn's words; the last comes after its reply.
                        assert "debug" in kinds[kinds.index("input"):]
                        timestamps.append((turn["created"], result["response_sent_at"]))
                        question()  # Echo before the explicit return to listening is discarded.
                        command("playback_started")
                        command("playback_finished")
                        command("listen")
                    command("stop")
                    await collect_until("closed")
                    await asyncio.wait_for(task, 20)
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

                page = runtime.journal.page(thread, user)
                texts = [turn["user_text"] for turn in page["turns"]]
                assert texts == ["Как у тебя дела?", "Привет"]
                saved = [(turn["created"], turn["response_sent_at"]) for turn in page["turns"]]
                assert saved == timestamps
                assert transcribers[0].commits == 2
                assert len(spoken) == 2

    asyncio.run(scenario())


def background(level, blocks):
    """Steady room noise: a square wave with the given RMS."""
    return pack("<2h", level, -level) * (MIC_BLOCK // 4) * blocks


def test_detector_ends_speech_over_a_steady_background():
    loud_voice = pack("<h", 4000) * (MIC_BLOCK // 2)
    detector = TurnDetector(2000, 600)
    # The old fixed floor took 300 RMS of room noise for speech and never ended the turn.
    events = detector.feed(background(300, 15) + loud_voice * 20)
    assert events == ["onset"]
    events = detector.feed(background(300, PAUSE_QUIET))
    assert events == ["tentative", "confirmed"]


def test_the_background_level_carries_over_to_the_next_turn():
    loud_voice = pack("<h", 4000) * (MIC_BLOCK // 2)
    first = TurnDetector(2000, 600)
    first.feed(background(300, 20) + loud_voice * 20 + background(300, PAUSE_QUIET))
    following = TurnDetector(2000, 600, first.levels)
    assert following.feed(background(300, 50)) == []  # the room alone does not start a turn
    # Without that history the room starts a turn until its level has been learned.
    assert TurnDetector(2000, 600).feed(background(300, 50))[0] == "onset"


def test_brief_noise_does_not_hold_a_pause_open():
    loud_voice = pack("<h", 4000) * (MIC_BLOCK // 2)
    click = pack("<h", 2000) * (MIC_BLOCK // 2)
    detector = TurnDetector(2000, 600)
    assert detector.feed(background(90, 15) + loud_voice * 20) == ["onset"]
    # A click every 200 ms used to restart the pause, so the turn never ended.
    assert detector.feed((background(90, 9) + click) * 10) == ["tentative"]
    assert detector.feed(background(90, 20)) == ["confirmed"]


def test_stop_command_matches_only_a_turn_that_says_a_stop_word():
    from bratan_ai.voice_session import stop_command

    assert stop_command([]) is None  # A home that set no stop words has none.
    command = stop_command(["стоп", "stop", "停", "hold on"])
    for text in ("Стоп.", "stop", "Stop, stop!", " стоп стоп ", "停。", "停停", "Hold on!",
                 "hold, on"):
        assert command.match(text), text
    for text in ("стопка", "Стоп, сколько градусов?", "не стоп", "", "停车", "hold"):
        assert not command.match(text), text


def test_stop_words_end_the_call_at_the_short_pause(tmp_path, caplog, monkeypatch):
    async def scenario():
        async with enforced_call(tmp_path, monkeypatch, ["Стоп."], stop_words="stop,стоп") as call:
            socket = call.socket
            socket.speak(quiet_blocks=TENTATIVE_QUIET)
            await wait_for(lambda: call.transcribers[0].commits)
            socket.speak(voice_blocks=0, quiet_blocks=2)  # the pause goes on
            assert (await socket.event("closed"))["reason"] == "stopped"
            await call.task
            assert "processing" not in socket.kinds() and not socket.audio
            assert not call.runtime.journal.list("dashboard-admin")  # nothing saved

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    # The agent never got the words, and the pause did not have to confirm the turn.
    assert not voice_lines(caplog, "agent_started") and not voice_lines(caplog, "confirmed")
    [cancelled] = voice_lines(caplog, "speculation_cancelled")
    assert cancelled.endswith(" reason=stop_command stage=transcribed")
    [summary] = voice_lines(caplog, "turn_summary")
    assert " outcome=stop_command endpoint=tentative " in summary and " speech_max=0.90 " in summary
    assert " loop_lag_ms=" in summary
    [closed] = voice_lines(caplog, "closed")
    assert " reason=stopped outcomes=stop_command " in closed


def test_stop_words_transcribed_after_the_pause_still_end_the_call(tmp_path, caplog):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1, stop_words="stop,стоп")
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, spoken = services(["Стоп."])
            transcribed = asyncio.Event()
            commit = Transcriber.commit

            async def slow_commit(self):
                await transcribed.wait()
                return await commit(self)

            Transcriber.commit = slow_commit
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak()
                await wait_for(lambda: voice_lines(caplog, "confirmed"))
                transcribed.set()
                assert (await socket.event("closed"))["reason"] == "stopped"
                await call
            assert "processing" not in socket.kinds() and not socket.audio
            assert not runtime.journal.list("dashboard-admin")  # nothing saved

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert not voice_lines(caplog, "agent_started")
    [summary] = voice_lines(caplog, "turn_summary")
    assert " outcome=stop_command endpoint=confirmed " in summary


# The user goes on before the pause ends: at once, or after a sound that the speech check does
# not take for speech until the words that follow it.
@pytest.mark.parametrize("start", [b"", NOISE * 3 + QUIET * 2], ids=["speech", "unclear_start"])
def test_speech_after_stop_words_goes_on_to_a_request(tmp_path, caplog, monkeypatch, start):
    async def scenario():
        async with enforced_call(tmp_path, monkeypatch, ["Стоп."], stop_words="stop,стоп") as call:
            socket = call.socket
            call.upload.return_value = "Стоп, сколько градусов?"
            socket.speak(quiet_blocks=TENTATIVE_QUIET)
            await wait_for(lambda: call.transcribers[0].commits)
            if start:
                socket.put(pcm=start)
            socket.speak()
            await socket.event("audio_end")
            socket.put(command="stop")
            await call.task
            assert requests(call.runtime) == ["Стоп, сколько градусов?"]

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    [cancelled] = voice_lines(caplog, "speculation_cancelled")
    assert cancelled.endswith(" reason=speech_resumed stage=transcribed")
    [summary] = voice_lines(caplog, "turn_summary")
    assert " outcome=answered " in summary


def test_the_client_hears_that_the_call_ended_before_transcription_closes(tmp_path):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1)
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, spoken = services([])
            heard = []

            async def close(self):
                heard.append(socket.kinds()[-1])  # what the client had heard by then

            Transcriber.close = close
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.put(command="stop")
                await call
            assert heard == ["closed"]

    asyncio.run(scenario())


def test_the_wake_sound_neither_starts_a_turn_nor_sets_the_background():
    chime = background(2000, 35)  # 700 ms of the speaker's own wake sound
    detector = TurnDetector(2000, 600, wake_sound_ms=700)
    assert detector.feed(chime + background(90, 50)) == []  # the room after it is quiet too
    assert detector.noise < 120  # the chime is not taken for the room's level
    # Without the window the same chime starts a turn at once.
    assert TurnDetector(2000, 600).feed(chime)[0] == "onset"


def test_the_latest_levels_are_those_that_the_turn_itself_has_heard():
    before = TurnDetector(2000, 600)
    before.feed(background(300, 100))
    detector = TurnDetector(2000, 600, before.levels, wake_sound_ms=700)
    assert detector.latest(2000) == []
    detector.feed(background(2000, 35) + background(90, 50))  # The wake sound, then the room.
    assert detector.latest(2000) == [90] * 50 and detector.latest(200) == [90] * 10


def test_a_speaker_can_tune_its_speech_detection():
    from bratan_ai.voice_session import Endpointing

    quiet_voice = background(110, 5)  # Below the default floor of 120 RMS.
    assert TurnDetector(2000, 600).feed(quiet_voice) == []
    tuned = Endpointing.from_payload({"onset_floor": 100, "quiet_floor": 80})
    assert TurnDetector(2000, 600, endpointing=tuned).feed(quiet_voice) == ["onset"]
    # Values that are missing, of the wrong type or out of range keep the defaults.
    assert Endpointing.from_payload({"onset_ratio": 0.5, "quiet_ratio": "3",
                                     "quiet_floor": True}) == Endpointing()
    assert Endpointing.from_payload(None) == Endpointing()
    assert Endpointing.from_payload({"onset_ratio": 6}).onset_ratio == 6.0


def test_speech_over_the_wake_sound_stays_in_the_recording():
    voice = pack("<2h", 4000, -4000) * (MIC_BLOCK // 4)
    detector = TurnDetector(2000, 600, wake_sound_ms=700)
    # The question starts 400 ms into the stream, while the wake sound still plays.
    events = detector.feed(background(2000, 20) + voice * 15 + voice * 20)
    assert events == ["onset"]
    assert detector.audio.count(voice) == 35  # nothing said over the wake sound is lost
    assert detector.feed(background(90, PAUSE_QUIET)) == ["tentative", "confirmed"]


def test_only_the_first_turn_waits_out_the_wake_sound(tmp_path):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1)
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True, wake_sound_ms=700)
            assert speaker.wake_sound_ms == 700
            Transcriber, Speech, transcribers, spoken = services(["Привет"])
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                for blocks in (10, 10, 10, 5):  # the wake sound alone, 700 ms
                    socket.put(pcm=background(2000, blocks))
                socket.speak()
                await socket.event("audio_end")
                assert speaker.wake_sound_ms == 0  # later turns listen from the first block
                socket.put(command="stop")
                await call
            assert spoken == [DEMO_REPLY]

    asyncio.run(scenario())


def test_live_transcription_receives_audio_only_until_the_tentative_end(tmp_path):
    """The tentative end commits the transcript; the rest of the pause is not streamed."""
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1)
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            speaker.idle_seconds = 0.2
            Transcriber, Speech, transcribers, _ = services(["Привет"])
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak()
                await socket.event("processing")
                await socket.event("audio_end")
                socket.put(command="stop")
                await socket.event("closed")
                await call
            streamed = bytes(transcribers[0].audio)
            assert transcribers[0].commits == 1
            assert VOICE * 4 in streamed
            assert len(streamed) <= len(VOICE * 4 + QUIET * TENTATIVE_QUIET)

    asyncio.run(scenario())


class LoudSpeech:
    """A speech model that hears speech wherever the audio is loud."""

    def __call__(self, chunk):
        return 0.9 if max(unpack(f"<{len(chunk) // 2}h", chunk)) > 500 else 0.1

    def reset(self):
        pass


@pytest.mark.parametrize("mode", ["shadow", "off", "enforce"])
def test_the_speech_check_logs_each_start_of_speech_and_keeps_speech(
        tmp_path, caplog, monkeypatch, mode):
    monkeypatch.setattr(speech_check, "IDLE", [LoudSpeech()])

    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            runtime.options = replace(runtime.options, turn_check_speech=mode)
            configure(runtime, save_household_voice=1)
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, _ = services(["Привет"])
            upload = AsyncMock(return_value="Привет, как дела")
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch("bratan_ai.voice_session.transcribe", upload),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak(quiet_blocks=TENTATIVE_QUIET + 5)
                await wait_for(lambda: transcribers[0].commits == 1)
                socket.speak(voice_blocks=6, quiet_blocks=PAUSE_QUIET)  # the user goes on
                await socket.event("audio_end")
                socket.put(command="stop")
                await call
            assert upload.await_count == 1
            [thread] = runtime.journal.list("dashboard-admin")
            page = runtime.journal.page(thread["id"], "dashboard-admin")
            assert [turn["user_text"] for turn in page["turns"]] == ["Привет, как дела"]

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    lines = [r.getMessage() for r in caplog.records if r.name == "uvicorn.error.voice"]
    checks = [line for line in lines if "event=speech_check" in line]
    [summary] = [line for line in lines if "event=turn_summary" in line]
    [closed] = [line for line in lines if "event=closed" in line]
    if mode == "off":
        assert checks == [] and "speech_max" not in summary and "speech_check" not in closed
        return
    onset, resumed = checks
    assert "kind=onset gen=0 " in onset and " speech=0.90/keep " in onset
    assert "kind=resume gen=1 " in resumed and " speech=0.90/keep " in resumed
    assert " speech_max=0.90 speech_ms=" in summary
    assert re.search(r" speech_check_ms=\d+ speech_audio_ms=\d+\b", closed)
    [started] = [line for line in lines if "event=speech_started" in line]
    [speech_resumed] = [line for line in lines if "event=speech_resumed" in line]
    if mode == "shadow":
        assert "action=" not in onset + resumed and "check=" not in started + speech_resumed
        assert "speech_vetoed" not in closed
        return
    # The first start of speech after a wake word is never vetoed: the wake sound can hide it.
    assert onset.endswith(" action=exempt decided_ms=0") and started.endswith(" check=exempt")
    assert resumed.endswith(" action=kept decided_ms=0")
    assert speech_resumed.endswith(" check=kept check_ms=0")
    assert closed.endswith(" speech_vetoed=0")


class VoiceOnly:
    """A speech model that hears speech in VOICE and in no other sound."""

    def __call__(self, chunk):
        return 0.9 if 1000 in unpack(f"<{len(chunk) // 2}h", chunk) else 0.1

    def reset(self):
        pass


@contextlib.asynccontextmanager
async def enforced_call(tmp_path, monkeypatch, transcripts, **settings):
    """A speaker call with the speech check enforced, ready for speech."""
    monkeypatch.setattr(speech_check, "IDLE", [VoiceOnly()])
    app = session_app(tmp_path)
    async with app.router.lifespan_context(app):
        runtime = app.state.runtime
        runtime.options = replace(runtime.options, turn_check_speech="enforce")
        configure(runtime, save_household_voice=1, **settings)
        socket = SpeakerSocket()
        speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
        Transcriber, Speech, transcribers, spoken = services(transcripts)
        upload = AsyncMock(return_value="unused")
        with (
            patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
            patch("bratan_ai.speech_providers.SpeechStream", Speech),
            patch("bratan_ai.voice_session.transcribe", upload),
            patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
        ):
            task = asyncio.create_task(speaker.run())
            await socket.event("ready")
            await wait_for(lambda: transcribers and transcribers[0].available)
            yield SimpleNamespace(runtime=runtime, socket=socket, task=task,
                                  transcribers=transcribers, upload=upload)


async def answer_and_listen(socket):
    """The reply plays, and the microphone reopens for a follow-up."""
    await socket.event("audio_end")
    socket.put(command="playback_finished")
    socket.put(command="listen")


def requests(runtime):
    [thread] = runtime.journal.list("dashboard-admin")
    page = runtime.journal.page(thread["id"], "dashboard-admin")
    return [turn["user_text"] for turn in page["turns"]]


def voice_lines(caplog, event):
    return [r.getMessage() for r in caplog.records
            if r.name == "uvicorn.error.voice" and f" event={event}" in r.getMessage()]


def test_an_enforced_check_lets_a_pause_run_on_through_noise(tmp_path, caplog, monkeypatch):
    async def scenario():
        async with enforced_call(tmp_path, monkeypatch, ["Привет"]) as call:
            call.socket.speak(quiet_blocks=TENTATIVE_QUIET + 5)
            call.socket.put(pcm=NOISE * 6)  # a knock in the pause
            # The pause ends on time: 2 s after the speech, the knock included.
            call.socket.speak(voice_blocks=0, quiet_blocks=PAUSE_QUIET - TENTATIVE_QUIET - 11)
            await call.socket.event("audio_end")
            call.socket.put(command="stop")
            await call.task
            assert call.transcribers[0].commits == 1 and call.upload.await_count == 0
            assert requests(call.runtime) == ["Привет"]

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert not voice_lines(caplog, "speech_resumed")
    assert not voice_lines(caplog, "speculation_cancelled")
    [vetoed] = voice_lines(caplog, "speech_vetoed")
    assert re.search(r" kind=resume gen=1 event_ms=\d+ speech=0.10 sound_ms=520 rms=1500 floor=0$",
                     vetoed)
    _, resume = voice_lines(caplog, "speech_check")
    assert "kind=resume gen=1 " in resume and " speech=0.10/veto " in resume
    assert resume.endswith(" action=vetoed decided_ms=520")
    [closed] = voice_lines(caplog, "closed")
    assert " outcomes=answered " in closed and closed.endswith(" speech_vetoed=1")


def test_an_enforced_check_starts_no_turn_on_noise(tmp_path, caplog, monkeypatch):
    async def scenario():
        async with enforced_call(tmp_path, monkeypatch, ["Привет", "Как дела"]) as call:
            socket = call.socket
            socket.speak()
            await answer_and_listen(socket)
            socket.speak(voice_blocks=0, quiet_blocks=20)
            socket.put(pcm=NOISE * 6)  # a clatter as the microphone reopens
            socket.speak(voice_blocks=0, quiet_blocks=PAUSE_QUIET)
            socket.speak()  # the follow-up
            await answer_and_listen(socket)
            socket.speak(voice_blocks=0, quiet_blocks=20)
            socket.put(pcm=NOISE * 6)  # a sound the call ends in
            socket.put(command="stop")
            await call.task
            # The clatter neither lit up the speaker nor reached transcription.
            assert socket.kinds().count("speech_started") == 2
            assert call.transcribers[0].commits == 2 and call.upload.await_count == 0
            assert pack("<h", 1500) not in call.transcribers[0].audio
            assert requests(call.runtime) == ["Привет", "Как дела"]

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    [vetoed] = voice_lines(caplog, "speech_vetoed")
    assert " turn=1 " in vetoed
    assert re.search(r" kind=onset gen=0 event_ms=\d+ speech=0.10 sound_ms=660 rms=1500 floor=\d+$",
                     vetoed)
    exempt, noise, follow_up, unfinished = voice_lines(caplog, "speech_check")
    assert exempt.endswith(" action=exempt decided_ms=0")
    assert " speech=0.10/veto " in noise and noise.endswith(" action=vetoed decided_ms=660")
    assert " speech=0.90/keep " in follow_up and follow_up.endswith(" action=kept decided_ms=0")
    assert unfinished.endswith(" action=unfinished decided_ms=60")
    _, started = voice_lines(caplog, "speech_started")
    assert " turn=2 " in started and started.endswith(" check=kept check_ms=0")
    [closed] = voice_lines(caplog, "closed")
    assert " outcomes=answered,answered " in closed and closed.endswith(" speech_vetoed=1")


def test_speech_that_follows_noise_in_one_sound_starts_the_turn(tmp_path, caplog, monkeypatch):
    async def scenario():
        async with enforced_call(tmp_path, monkeypatch, ["Привет", "Как дела"]) as call:
            socket = call.socket
            socket.speak()
            await answer_and_listen(socket)
            socket.put(pcm=NOISE * 10)  # a door, and the user right after it
            socket.speak()
            await socket.event("audio_end")
            socket.put(command="stop")
            await call.task
            # Transcription gets the whole sound: the turn began when speech was heard in it.
            assert NOISE + VOICE in call.transcribers[0].audio
            assert requests(call.runtime) == ["Привет", "Как дела"]

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert not voice_lines(caplog, "speech_vetoed") and not voice_lines(caplog, "stt_late_start")
    _, started = voice_lines(caplog, "speech_started")
    # Heard in the first complete 32 ms of speech, nine blocks after the noise started the sound.
    assert started.endswith(" check=kept check_ms=180")
    [closed] = voice_lines(caplog, "closed")
    assert " outcomes=answered,answered " in closed and closed.endswith(" speech_vetoed=0")


def eleven_session(runtime, **settings):
    configure(runtime, save_household_voice=1, stt_provider="elevenlabs", **settings)
    runtime.store.replace_speech_key("elevenlabs", "fixture-elevenlabs-" + "a" * 24)
    runtime.store.manual_price("elevenlabs", "stt", "scribe_v3_live", 220_000)


def inworld_session(runtime, **settings):
    configure(runtime, save_household_voice=1, tts_provider="inworld", **settings)
    runtime.store.replace_speech_key("inworld", "fixture-inworld-" + "b" * 24)
    runtime.store.manual_price("inworld", "tts", "inworld-tts-2", 20_000_000)


def connected(socket):
    async def connect(*args, **kwargs):
        return socket
    return connect


def eleven_upstream(answer_after=None, text="Привет"):
    """An ElevenLabs stream that answers commits after answer_after seconds, or never."""
    from test_speech_providers import RealtimeSocket

    def respond(event):
        if event.get("commit") and answer_after is not None:
            asyncio.get_running_loop().call_later(answer_after, upstream.events.put_nowait,
                                                  json.dumps({"message_type":
                                                              "committed_transcript",
                                                              "text": text}))
        return []

    upstream = RealtimeSocket(respond)
    upstream.events.put_nowait(json.dumps({"message_type": "session_started"}))
    return upstream


def logged(caplog, event, **fields):
    return [r.getMessage() for r in caplog.records
            if f"event={event}" in r.getMessage()
            and all(f"{key}={value}" in r.getMessage() for key, value in fields.items())]


def test_a_paused_elevenlabs_sends_requests_straight_to_the_upload_model(tmp_path, caplog):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            eleven_session(runtime)
            runtime.speech_health.block("elevenlabs", "auth_error", "You must be authenticated.")
            socket = SpeakerSocket()
            session = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            _, Speech, _, spoken = services([])
            upload = AsyncMock(return_value="Привет")
            connect = AsyncMock(side_effect=AssertionError("ElevenLabs is paused"))
            with (
                patch("bratan_ai.speech_providers.connect", connect),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch("bratan_ai.voice_session.transcribe", upload),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(session.run())
                await socket.event("ready")
                socket.speak()
                assert (await socket.event("input"))["text"] == "Привет"
                await socket.event("audio_end")
                socket.put(command="stop")
                await call
            connect.assert_not_called()
            assert upload.await_count == 1 and spoken == [DEMO_REPLY]

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert logged(caplog, "stt_provider_skipped", reason="auth_error")
    assert logged(caplog, "stt_provider_fallback", reason="blocked:auth_error")


@pytest.mark.parametrize("closed", ["before the request", "as it begins", "and opens slowly"])
def test_a_stream_that_elevenlabs_closes_for_silence_is_replaced_at_once(
        tmp_path, caplog, monkeypatch, closed):
    """It does so 15 s after the stream's latest transcript, and the request that came then went to
    the upload."""
    for name, seconds in (("IDLE", 0), ("CONNECT_TIMEOUT", 20), ("COMMIT_TIMEOUT", 20)):
        monkeypatch.setattr(f"bratan_ai.speech_providers.ELEVEN_{name}", seconds)

    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            eleven_session(runtime)
            old, new = streams = [eleven_upstream(0), eleven_upstream(0)]
            may_open, made = asyncio.Event(), []

            async def connect(url, **options):
                made.append(streams[len(made)])
                if made == streams:
                    await may_open.wait()
                return made[-1]

            socket = SpeakerSocket()
            session = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            _, Speech, _, _ = services([])
            upload = AsyncMock()
            with (
                patch("bratan_ai.speech_providers.connect", connect),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch("bratan_ai.voice_session.transcribe", upload),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(session.run())
                await socket.event("ready")
                await wait_for(lambda: session.stt.available)
                if closed != "before the request":
                    socket.speak(voice_blocks=6, quiet_blocks=0)
                    await wait_for(lambda: old.sent)
                old.events.put_nowait(None)
                await wait_for(lambda: session.stt.failure == "idle")
                socket.speak(voice_blocks=0, quiet_blocks=1)
                await wait_for(lambda: made == streams)
                if closed != "and opens slowly":
                    may_open.set()
                    await wait_for(lambda: session.stt.available)
                socket.speak(quiet_blocks=TENTATIVE_QUIET + 5)
                await wait_for(lambda: logged(caplog, "tentative_endpoint"))
                may_open.set()
                socket.speak(voice_blocks=0)
                assert (await socket.event("input"))["text"] == "Привет"
                await socket.event("audio_end")
                socket.put(command="stop")
                await call
            upload.assert_not_called()
            sent = b"".join(base64.b64decode(event["audio_base_64"]) for event in new.sent)
            assert sent.count(VOICE) == (4 if closed == "before the request" else 10)
            assert old.closed and new.closed and runtime.store.usage()["unsettled"] == 0

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert len(logged(caplog, "stt_restart", reason="idle")) == 1
    assert logged(caplog, "stt_commit", mode="eleven_replay" if closed == "and opens slowly"
                  else "live", provider="elevenlabs")


def test_a_stream_that_elevenlabs_closes_as_it_opens_is_not_replaced(tmp_path, caplog):
    """The next one would come to the same: this request goes to the upload."""
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            eleven_session(runtime)
            upstream = eleven_upstream()
            upstream.events.put_nowait(None)
            connect = AsyncMock(return_value=upstream)
            socket = SpeakerSocket()
            session = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            _, Speech, _, _ = services([])
            with (
                patch("bratan_ai.speech_providers.connect", connect),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch("bratan_ai.voice_session.transcribe", AsyncMock(return_value="Привет")),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(session.run())
                await socket.event("ready")
                await wait_for(lambda: session.stt.failure == "closed")
                socket.speak()
                assert (await socket.event("input"))["text"] == "Привет"
                await socket.event("audio_end")
                socket.put(command="stop")
                await call
            assert connect.await_count == 1

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert logged(caplog, "stt_provider_fallback", reason="closed", target="openai")


@pytest.mark.parametrize("winner", ["upload", "elevenlabs"])
def test_a_slow_elevenlabs_commit_gets_an_upload_beside_it(tmp_path, caplog, winner):
    """With HEDGE = 0.1 the upload starts 0.1 s into a 1 s commit timeout. ElevenLabs answers
    never, or at 0.3 s while the upload takes 2 s: the first transcript wins."""
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            eleven_session(runtime)
            upstream = eleven_upstream(0.3 if winner == "elevenlabs" else None,
                                       text="Привет от ElevenLabs")

            async def transcribe(*args, **kwargs):
                if winner == "elevenlabs":
                    await asyncio.sleep(2)
                return "Привет от OpenAI"

            socket = SpeakerSocket()
            session = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            _, Speech, _, _ = services([])
            upload = AsyncMock(side_effect=transcribe)
            with (
                patch("bratan_ai.speech_providers.connect", connected(upstream)),
                patch("bratan_ai.speech_providers.ELEVEN_COMMIT_TIMEOUT", 1.0),
                patch("bratan_ai.voice_session.HEDGE", 0.1),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch("bratan_ai.voice_session.transcribe", upload),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(session.run())
                await socket.event("ready")
                await wait_for(lambda: session.stt is not None and session.stt.available)
                socket.speak()
                heard = (await socket.event("input"))["text"]
                await socket.event("audio_end")
                socket.put(command="stop")
                await call
            assert heard == ("Привет от OpenAI" if winner == "upload" else "Привет от ElevenLabs")
            assert upload.await_count == 1

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert logged(caplog, "stt_hedge", provider="elevenlabs")
    if winner == "upload":
        assert logged(caplog, "stt_final", mode="upload_after_live_failure", provider="openai")
    else:
        assert logged(caplog, "stt_final", mode="live", provider="elevenlabs")


def test_a_transcription_that_never_ends_fails_at_its_deadline(tmp_path, caplog):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            eleven_session(runtime)

            async def hang(*args, **kwargs):
                await asyncio.Event().wait()

            socket = SpeakerSocket()
            session = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            _, Speech, _, spoken = services([])
            with (
                patch("bratan_ai.speech_providers.connect", connected(eleven_upstream())),
                patch("bratan_ai.speech_providers.ELEVEN_COMMIT_TIMEOUT", 1.0),
                patch("bratan_ai.voice_session.HEDGE", 0.1),
                patch("bratan_ai.voice_session.STT_DEADLINE", 0.3),
                patch("bratan_ai.voice_session.STT_DEADLINE_PER_SECOND", 0),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch("bratan_ai.voice_session.transcribe", AsyncMock(side_effect=hang)),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(session.run())
                await socket.event("ready")
                await wait_for(lambda: session.stt is not None and session.stt.available)
                socket.speak()
                assert await socket.event("error") == (
                    "The voice service could not transcribe the request.")
                socket.put(command="stop")
                await call
            assert not spoken
            # Settings shows the call: it has no chat.
            failure, = runtime.call_failures.view()["stt"]
            assert failure["reason"] == "stt_deadline" and failure["side"] == "speaker"
            assert re.match(
                r"STT: ElevenLabs live, no transcript in 0\.1 s, OpenAI upload beside it, "
                r"no transcript by its deadline at \d", failure["summary"])

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert logged(caplog, "stt_hedge") and logged(caplog, "stt_deadline", provider="elevenlabs")
    assert logged(caplog, "turn_summary", outcome="stt_failed", reason="stt_deadline")


def test_a_late_elevenlabs_transcript_beats_a_slower_upload(tmp_path, caplog):
    """Dec 22, 12:52: ElevenLabs answered 2.7 s into a commit whose timeout was 1.9 s, and the
    upload beside it took 9.2 s, so the deadline ended the call. Now the request runs on beside
    the upload, and the first transcript wins."""
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            eleven_session(runtime)
            upstream = eleven_upstream(0.6, text="Привет от ElevenLabs")

            async def transcribe(*args, **kwargs):
                await asyncio.sleep(0.9)
                return Transcript("Привет от OpenAI", 600)

            socket = SpeakerSocket()
            session = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            _, Speech, _, _ = services([])
            with (
                patch("bratan_ai.speech_providers.connect", connected(upstream)),
                patch("bratan_ai.speech_providers.ELEVEN_COMMIT_TIMEOUT", 0.2),
                patch("bratan_ai.speech_providers.ELEVEN_BACKLOG_TIMEOUT", 0),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch("bratan_ai.voice_session.transcribe", AsyncMock(side_effect=transcribe)),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(session.run())
                await socket.event("ready")
                await wait_for(lambda: session.stt is not None and session.stt.available)
                socket.speak()
                heard = (await socket.event("input"))["text"]
                await socket.event("audio_end")
                await wait_for(lambda: logged(caplog, "stt_hedge_loser"))
                socket.put(command="stop")
                await call
            assert heard == "Привет от ElevenLabs"

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert logged(caplog, "stt_hedge", provider="elevenlabs", after_ms=160)
    assert logged(caplog, "stt_hedge_result", winner="elevenlabs")
    assert logged(caplog, "stt_hedge_loser", provider="openai", outcome="discarded",
                  micro_usd=600)
    assert logged(caplog, "stt_final", mode="live", provider="elevenlabs")
    assert not logged(caplog, "stt_unavailable", reason="commit_timeout")


def slowly(socket, seconds=None):
    """A connect() that returns socket after seconds, or never."""
    async def connect(*args, **kwargs):
        if seconds is None:
            await asyncio.Event().wait()
        await asyncio.sleep(seconds)
        return socket
    return connect


def test_inworld_has_its_limit_from_the_replys_first_text(tmp_path, caplog):
    """Dec 22, 12:42: Inworld gave up 2 s into connecting, 12 s before the agent's first text,
    and OpenAI said the reply. Its limit now starts when there is text to say."""
    from test_speech_providers import inworld_socket

    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            inworld_session(runtime)
            model = SlowModel()
            runtime.provider = model
            socket = SpeakerSocket()
            session = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, spoken = services(["Привет"])
            with (
                patch("bratan_ai.speech_providers.connect", slowly(inworld_socket(), 0.4)),
                patch("bratan_ai.speech_providers.INWORLD_CONNECT_TIMEOUT", 0.2),
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(session.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak()
                await wait_for(lambda: logged(caplog, "tts_context_created"))
                model.release.set()
                await socket.event("audio_end")
                socket.put(command="stop")
                await call
            assert not spoken and socket.audio  # Inworld said it.

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert not logged(caplog, "tts_fallback") and not logged(caplog, "tts_hedge")


def silent_inworld():
    """It takes a reply's text and says nothing."""
    from test_speech_providers import RealtimeSocket

    return connected(RealtimeSocket(lambda event: [
        {"result": {"contextCreated": {}}}] if "create" in event else []))


@pytest.mark.parametrize(("connect", "event", "told"), [
    (lambda: slowly(None), "tts_hedge", "not connected 0.1 s after the first text"),
    (silent_inworld, "tts_silent", "connected in 0.0 s, silent for 0.1 s"),
], ids=["slow", "silent"])
def test_openai_says_the_reply_when_it_connects_first(tmp_path, caplog, connect, event, told):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            inworld_session(runtime)
            socket = SpeakerSocket()
            session = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, spoken = services(["Привет"])
            with (
                patch("bratan_ai.speech_providers.connect", connect()),
                patch("bratan_ai.reply_speech.TTS_HEDGE", 0.05),
                patch("bratan_ai.reply_speech.SILENCE_HEDGE", 0.05),
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(session.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak()
                await socket.event("audio_end")
                socket.put(command="stop")
                await call
            assert " ".join(spoken) == DEMO_REPLY
            thread, = runtime.journal.list(HOUSEHOLD)
            turn = runtime.journal.page(thread["id"], HOUSEHOLD)["turns"][0]["id"]
            trace = runtime.journal.trace(thread["id"], turn, HOUSEHOLD)
            timing = next(frame for frame in trace if frame["label"] == "Voice turn timing")
            return timing["data"]["summary"]

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        summary = asyncio.run(scenario())
    assert logged(caplog, event, provider="inworld", after_ms=50)
    assert logged(caplog, "tts_hedge_result", winner="openai")
    assert bool(logged(caplog, "tts_connect_cancelled", provider="inworld")) == (
        event == "tts_hedge")
    assert summary[1] == f"TTS: Inworld, {told} → OpenAI beside it, used"


def test_without_the_fallback_inworld_gives_up_after_the_first_text(tmp_path, caplog):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            inworld_session(runtime, tts_fallback="none")
            socket = SpeakerSocket()
            session = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, spoken = services(["Привет"])
            with (
                patch("bratan_ai.speech_providers.connect", slowly(None)),
                patch("bratan_ai.speech_providers.INWORLD_CONNECT_TIMEOUT", 0.2),
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(session.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak()
                assert await socket.event("error") == (
                    "The voice service could not finish the reply.")
                socket.put(command="stop")
                await call
            assert not spoken
            failure, = runtime.call_failures.view()["tts"]
            assert failure["reason"] == "no_audio"
            assert failure["summary"] == ("TTS: Inworld, not connected 0.2 s after the first "
                                          "text, given up, failed")

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert logged(caplog, "tts_connect_limit", provider="inworld", after_ms=200)
    assert logged(caplog, "tts_failed", provider="inworld")


def test_a_paused_inworld_says_replies_with_openai(tmp_path, caplog):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            inworld_session(runtime)
            runtime.speech_health.block("inworld", "not_found", "Unknown voice: Lev2 not found!")
            socket = SpeakerSocket()
            session = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, Speech, transcribers, spoken = services(["Привет"])
            connect = AsyncMock(side_effect=AssertionError("Inworld is paused"))
            with (
                patch("bratan_ai.speech_providers.connect", connect),
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(session.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak()
                await socket.event("audio_end")
                socket.put(command="stop")
                await call
            connect.assert_not_called()
            assert spoken == [DEMO_REPLY]

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert logged(caplog, "tts_provider_skipped", reason="not_found", target="openai")
    assert not logged(caplog, "tts_fallback")


@pytest.mark.parametrize("native", [False, True], ids=["manual", "native"])
def test_the_tts_fallback_connects_while_the_agent_is_still_writing(tmp_path, caplog, native):
    """Dec 22, 09:09: the OpenAI fallback connected only after the whole reply was written."""
    from test_speech_providers import refusing

    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            inworld_session(runtime, inworld_native_streaming=int(native))
            model = SlowModel()
            runtime.provider = model
            opened, retried = [], []

            class Fallback:
                def __init__(self, store, key, mark, voice="cedar", *, model, max_seconds,
                             connect_timeout):
                    self.mark = mark

                async def open(self):
                    opened.append(answered.is_set())
                    self.mark("tts_connect_start")

                async def speak(self, script, emit):
                    retried.append(script)
                    await emit(b"cd" * len(script))
                    return 2 * len(script)

                async def finish(self):
                    pass

                async def close(self):
                    pass

            answered = model.release
            socket = SpeakerSocket()
            session = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            Transcriber, _, transcribers, _ = services(["Привет"])
            with (
                patch("bratan_ai.speech_providers.connect", refusing(OSError("unreachable"))),
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Fallback),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(session.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak()
                await wait_for(lambda: opened)
                model.release.set()
                await socket.event("audio_end")
                socket.put(command="stop")
                await call
            assert opened == [False]  # Before the agent had finished.
            assert retried == ["Ответ на: Привет"]
            assert socket.audio == [b"cd" * len("Ответ на: Привет")]

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert logged(caplog, "tts_fallback", target="openai")
    assert logged(caplog, "tts_connect_start", attempt="retry", provider="openai")


def test_the_quiet_end_of_reply_audio_is_measured():
    from bratan_ai.voice_session import quiet_end_ms

    tone = pack("<2h", 6000, -6000) * 12_000  # 1 s at 24 kHz
    assert 390 <= quiet_end_ms(tone + b"\0\0" * 9_600) <= 410  # then 400 ms of silence
    assert quiet_end_ms(tone) == 0
    assert quiet_end_ms(b"") == 0


@pytest.mark.parametrize("speech_blocks", [0, 40])
def test_the_reply_left_playing_starts_no_turn(tmp_path, caplog, speech_blocks):
    """The speaker reopened its microphone with 150 ms of the reply still to play: what it hears
    then is the reply. Speech that goes on past it starts the turn."""
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            configure(runtime, save_household_voice=1)
            socket = SpeakerSocket()
            speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            speaker.idle_seconds = 0.4
            Transcriber, Speech, transcribers, spoken = services(["Привет", "Как дела?"])
            with (
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(speaker.run())
                await socket.event("ready")
                await wait_for(lambda: transcribers and transcribers[0].available)
                socket.speak()
                await socket.event("audio_end")
                socket.put(command="playback_finished")
                socket.put(command=json.dumps({"type": "reply_tail", "ms": 150}))
                socket.put(command="listen")
                await wait_for(lambda: speaker.phase == "listening")
                # The reply's last 300 ms, inside the 510 ms mask (no quiet end in the fixture).
                for _ in range((15 + speech_blocks) // 5):
                    socket.put(pcm=VOICE * 5)
                socket.speak(voice_blocks=0)
                if speech_blocks:
                    await socket.event("audio_end")
                    socket.put(command="stop")
                assert (await socket.event("closed"))["reason"] == (
                    "stopped" if speech_blocks else "idle")
                await call
            assert len(spoken) == (2 if speech_blocks else 1)

    with caplog.at_level(logging.INFO):
        asyncio.run(scenario())
    assert "event=reply_echo tail_ms=150 quiet_ms=0 mask_ms=510" in caplog.text


def test_the_trace_summary_names_each_attempt_of_each_speech_provider():
    from bratan_ai.voice_session import speech_summary

    # The call's ElevenLabs stream never connected; Inworld gave up in its TLS handshake.
    trail = [
        ("stt_provider_fallback", 0, {"source": "elevenlabs", "reason": "connect:TimeoutError",
                                      "connect_error": "TimeoutError", "connect_stage": "tls",
                                      "connect_ms": 1500}),
        ("stt_commit", 1, {"mode": "upload", "provider": "openai"}),
        ("stt_final", 1100, {"mode": "upload", "provider": "openai", "ms": 1100}),
        ("tts_connect_start", 0, {"attempt": "primary", "provider": "inworld"}),
        ("tts_connect_failed", 2081, {"attempt": "primary", "provider": "inworld",
                                      "connect_ms": 2081, "stage": "tls",
                                      "error": "TimeoutError"}),
        ("tts_fallback", 12000, {"attempt": "primary", "provider": "inworld",
                                 "error": "TimeoutError"}),
        ("tts_connect_start", 12001, {"attempt": "retry", "provider": "openai"}),
        ("tts_opened", 15006, {"attempt": "retry", "provider": "openai", "connect_ms": 3006}),
        ("tts_first_audio", 15500, {"attempt": "retry", "provider": "openai", "ms": 420}),
    ]
    assert speech_summary(trail) == [
        "STT: ElevenLabs not connected (TimeoutError in tls, 1.5 s) → OpenAI upload, "
        "transcript at 1.1 s",
        "TTS: Inworld, connect failed (TimeoutError in tls, 2.1 s) → OpenAI, connected in "
        "3.0 s, first audio in 0.4 s",
    ]
    # A live commit that failed, and the upload after it.
    assert speech_summary([
        ("stt_commit", 0, {"mode": "live", "provider": "elevenlabs"}),
        ("stt_fallback", 1860, {"reason": "AppError", "provider": "elevenlabs"}),
        ("stt_provider_fallback", 1860, {"reason": "closed"}),
        ("stt_commit", 1861, {"mode": "upload", "provider": "openai"}),
        ("stt_final", 3000, {"provider": "openai", "ms": 3000}),
    ]) == ["STT: ElevenLabs live, failed (closed) → OpenAI upload, transcript at 3.0 s"]
