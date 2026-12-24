"""One voice conversation in the home: when a second speaker's wake word takes it over."""

import asyncio
import contextlib
import json
import logging
from dataclasses import replace
from struct import pack
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from bratan_ai import satellite, speech_check
from bratan_ai.provider import ModelResult
from bratan_ai.voice_session import MIC_BLOCK
from bratan_ai.web import create_app
from test_speaker import NOISE, PAUSE_QUIET, VOICE, VoiceOnly, configure, services, wait_for
from test_wake_check import Speaker, nomination

ROOM = pack("<h", 10) * (MIC_BLOCK // 2)  # A quiet room, 40 dB below VOICE.


class Room(Speaker):
    """A paired speaker in one call after another, from its wake word on."""

    def __init__(self, pairing, name):
        super().__init__(pairing, f"assist_satellite.{name}", [])
        self.name, self.calls = name, 0

    async def send(self, message):
        if isinstance(message, str):
            await super().send(message)

    def call(self, runtime, **measured):
        """Hear the wake word: the call it begins."""
        self.satellites = runtime.satellites
        self.calls += 1
        self.sent = []
        call_id = f"{self.name[0]}{self.calls}".encode().hex().ljust(16, "0")
        self.incoming.put_nowait(nomination(f"assist_satellite.{self.name}", call_id=call_id,
                                            clip=False, **measured))
        return asyncio.create_task(runtime.satellites.handle(self, runtime))

    def hear(self, voice_blocks, quiet_blocks=0, *, noise_blocks=0):
        for block, count in ((NOISE, noise_blocks), (VOICE, voice_blocks), (ROOM, quiet_blocks)):
            for start in range(0, count, 10):
                self.incoming.put_nowait(block * min(10, count - start))

    def said(self, kind):
        return [message.get("reason") or message.get("value") for message in self.sent
                if message["type"] == kind]

    async def nominated(self):
        """The election for its wake word has begun."""
        await wait_for(lambda: self.satellites.election_task)

    async def gets(self, kind):
        await wait_for(lambda: self.said(kind))
        return self.said(kind)[0]


@contextlib.asynccontextmanager
async def home(tmp_path, monkeypatch, *transcripts, provider=None, check="enforce",
               model=VoiceOnly, handover=20, **settings):
    """The app and two paired speakers. The first has the conversation and hears the room. The
    second waits for it for `handover` seconds."""
    monkeypatch.setattr(satellite, "SAME_PHRASE_SECONDS", .4)
    monkeypatch.setattr(satellite, "HANDOVER_SECONDS", handover)
    monkeypatch.setattr(speech_check, "IDLE", [model(), model()])
    app = create_app(tmp_path, demo=True)
    async with app.router.lifespan_context(app):
        runtime = app.state.runtime
        runtime.options = replace(runtime.options, turn_check_speech=check)
        configure(runtime, save_household_voice=1)
        runtime.store.save_settings(**settings)
        runtime.satellites.enabled = True
        runtime.home.speaker_room = lambda entity: None  # The demo home has no speakers.
        if provider is not None:
            runtime.provider = provider
        first, second = (Room(runtime.satellites.pair(
            name, speaker_entity=f"assist_satellite.{name}"), name) for name in ("study", "hall"))
        Transcriber, Speech, transcribers, _ = services(list(transcripts))
        with (
            patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
            patch("bratan_ai.speech_providers.SpeechStream", Speech),
            patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
        ):
            call = first.call(runtime)
            await first.gets("ready")
            await wait_for(lambda: transcribers and transcribers[0].available)
            first.hear(0, 20)
            await asyncio.sleep(satellite.SAME_PHRASE_SECONDS)
            yield runtime, first, call, second
            for room in (first, second):
                room.incoming.put_nowait("stop")
            await asyncio.wait_for(call, 5)


def scene(tmp_path, monkeypatch, act, *transcripts, **options):
    async def scenario():
        async with home(tmp_path, monkeypatch, *transcripts, **options) as stage:
            await act(*stage)

    asyncio.run(scenario())


@pytest.mark.parametrize(("check", "noise", "word", "after"), [
    ("enforce", 0, 0, 0), ("enforce", 0, 90, 0), ("enforce", 0, 40, 100),
    ("enforce", 150, 40, 0), ("shadow", 150, 40, 0),
    ("off", 50, 40, 0),  # Any sound counts as speech, for as long as a wake word can take.
], ids=["silence", "a long wake word", "a wake word, then a request", "steps, then a wake word",
        "steps, with the check in shadow", "a few steps, without the check"])
def test_a_wake_word_takes_the_conversation_from_a_speaker_that_only_waits(
        tmp_path, monkeypatch, caplog, check, noise, word, after):
    async def act(runtime, first, first_call, second):
        first.hear(word, noise_blocks=noise)  # The phrase that the second speaker hears, too.
        await asyncio.sleep(.05)
        call = second.call(runtime)
        await second.nominated()
        first.hear(after)
        assert await first.gets("closed") == {"reason": "handed_over"}
        await second.gets("ready")
        await asyncio.wait_for(first_call, 20)
        # The first speaker's end leaves the conversation to the second.
        assert runtime.voice_slot.locked() and runtime.satellites.active.socket is second
        second.incoming.put_nowait("stop")
        await asyncio.wait_for(call, 20)
        assert not runtime.voice_slot.locked() and runtime.satellites.active is None

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        scene(tmp_path, monkeypatch, act, "Hey Example", check=check)
    lines = [record.getMessage() for record in caplog.records]
    assert any("speaker handover call=" in line for line in lines)
    assert any("event=closed phase=listening reason=handed_over" in line for line in lines)


class Broken(VoiceOnly):
    """A speech model that fails."""

    def __call__(self, chunk):
        raise RuntimeError("model failure")


@pytest.mark.parametrize(("busy", "model"), [
    ("hearing a request", VoiceOnly), ("hearing a request", Broken), ("answering it", VoiceOnly)])
def test_a_busy_speaker_keeps_the_conversation(tmp_path, monkeypatch, busy, model):
    async def act(runtime, first, first_call, second):
        first.hear(110, 0 if busy == "hearing a request" else PAUSE_QUIET)
        if busy == "answering it":
            await first.gets("audio_end")
        else:
            await wait_for(lambda: runtime.satellites.active.session.hearing() is None)
        call = second.call(runtime)
        assert await second.gets("skip") == "voice_active"
        await asyncio.wait_for(call, 20)
        assert not first.said("closed") and runtime.satellites.active.socket is first

    scene(tmp_path, monkeypatch, act, "Привет", model=model, handover=.5)


def test_a_speaker_whose_reply_ends_meanwhile_hands_the_conversation_over(tmp_path, monkeypatch):
    async def act(runtime, first, first_call, second):
        first.hear(20, PAUSE_QUIET)
        await first.gets("audio_end")
        call = second.call(runtime, clarity=10)  # The last request was louder than this word.
        await second.nominated()
        for told in ("playback_finished", "listen"):
            first.incoming.put_nowait(told)
        assert await first.gets("closed") == {"reason": "handed_over"}
        await second.gets("ready")
        second.incoming.put_nowait("stop")
        await asyncio.wait_for(call, 20)

    scene(tmp_path, monkeypatch, act, "Привет", live_pause_ms=1000)


@pytest.mark.parametrize(("clarity", "kept"), [(38, True), (39, False)])
def test_a_waiting_speaker_that_heard_the_word_clearly_better_keeps_the_conversation(
        tmp_path, monkeypatch, caplog, clarity, kept):
    """The user says the wake word again, close to the speaker that already listens."""
    async def act(runtime, first, first_call, second):
        first.hear(40)
        # With the 20 blocks of the quiet room before.
        await wait_for(lambda: len(runtime.satellites.active.session.hearing()) == 60)
        call = second.call(runtime, clarity=clarity)
        await wait_for(lambda: second.said("skip") or first.said("closed"))
        assert second.said("skip") == (["voice_active"] if kept else [])
        assert first.said("closed") == ([] if kept else [{"reason": "handed_over"}])
        if kept:
            first.hear(20, PAUSE_QUIET)  # What it hears next is the request.
            await first.gets("audio_end")
        second.incoming.put_nowait("stop")
        await asyncio.wait_for(call, 20)

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        scene(tmp_path, monkeypatch, act, "Привет", handover=.5 if kept else 20)
    [line] = [line for record in caplog.records if (line := record.getMessage()).startswith(
        ("speaker keeps", "speaker handover"))]
    first, second = "7331" + "0" * 12, "6831" + "0" * 12
    assert line == (f"speaker keeps call={first} from={second} "
                    f"clarity_db=40.0 from_clarity_db={clarity}.0" if kept else
                    f"speaker handover call={second} from={first} "
                    f"clarity_db={clarity}.0 from_clarity_db=40.0")


def test_a_call_that_began_since_the_wake_word_answers_for_itself():
    satellites = satellite.Satellites(None, enabled=True)
    ended = SimpleNamespace(call_id="ended")  # It only listened when the wake word came.
    satellites.active = SimpleNamespace(call_id="reminder", session=SimpleNamespace(
        hearing=lambda: None, hand_over=lambda: pytest.fail("a busy call keeps the conversation")))
    satellites.offer(SimpleNamespace(call_id="winner", wake=None), (ended, []))


def test_noise_at_a_waiting_speaker_does_not_keep_the_conversation(tmp_path, monkeypatch):
    async def act(runtime, first, first_call, second):
        first.hear(0, noise_blocks=60)  # Louder than any word, and no speech in it.
        await asyncio.sleep(.05)
        call = second.call(runtime, clarity=10)
        assert await first.gets("closed") == {"reason": "handed_over"}
        await second.gets("ready")
        second.incoming.put_nowait("stop")
        await asyncio.wait_for(call, 20)

    scene(tmp_path, monkeypatch, act)


def test_a_speaker_that_hangs_up_at_the_same_wake_word_frees_the_conversation(
        tmp_path, monkeypatch):
    async def act(runtime, first, first_call, second):
        first.hear(20, PAUSE_QUIET)
        await first.gets("audio_end")  # The reply plays, and a wake word stops it on the device.
        call = second.call(runtime)
        await second.nominated()
        first.incoming.put_nowait("stop")
        await second.gets("ready")
        assert not second.said("skip")
        second.incoming.put_nowait("stop")
        await asyncio.wait_for(call, 20)

    scene(tmp_path, monkeypatch, act, "Привет")


def test_an_answer_that_outlives_its_call_lets_the_next_one_begin(tmp_path, monkeypatch, caplog):
    """The user stops a slow answer and asks again: the next call listens at once, and its turn
    waits for the answer before it, so that home changes keep their order."""
    class Slow:
        def __init__(self):
            self.release = asyncio.Event()

        async def stream(self, items, *args, **kwargs):
            question = [item["content"] for item in items if item.get("role") == "user"][-1]
            if question == "Первый":
                await self.release.wait()
            yield f"Ответ на: {question}"
            yield ModelResult([])

    model = Slow()

    async def act(runtime, first, first_call, second):
        first.hear(20, PAUSE_QUIET)
        await first.gets("processing")
        first.incoming.put_nowait("stop")
        await wait_for(lambda: not runtime.voice_slot.locked())
        assert not first_call.done()  # Its answer is still being written.
        call = second.call(runtime)
        await second.gets("ready")
        await asyncio.sleep(.05)
        second.hear(20, PAUSE_QUIET)
        await second.gets("processing")
        await wait_for(lambda: any("event=waiting_for_previous_answer" in record.getMessage()
                                   for record in caplog.records))
        assert not second.said("reply")
        model.release.set()
        await second.gets("audio_end")
        second.incoming.put_nowait("stop")
        await asyncio.wait_for(call, 20)
        saved = {turn["user_text"]: turn["response"]
                 for thread in runtime.journal.list("dashboard-admin")
                 for turn in runtime.journal.page(thread["id"], "dashboard-admin")["turns"]}
        assert saved == {"Первый": "Ответ на: Первый", "Второй": "Ответ на: Второй"}

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        scene(tmp_path, monkeypatch, act, "Первый", "Второй", provider=model)
    order = [event for record in caplog.records if (event := next(
        (name for name in ("turn_saved", "turn_committed")
         if f"event={name}" in record.getMessage()), None))]
    assert order == ["turn_committed", "turn_saved", "turn_committed", "turn_saved"]


def test_the_same_phrase_from_a_slower_speaker_is_skipped_at_once(tmp_path, monkeypatch):
    async def act(runtime, first, first_call, second):
        monkeypatch.setattr(satellite, "SAME_PHRASE_SECONDS", 60)
        started = asyncio.get_running_loop().time()
        await asyncio.wait_for(second.call(runtime), 20)
        assert second.said("skip") == ["voice_active"]
        assert asyncio.get_running_loop().time() - started < satellite.ELECTION_SECONDS
        assert not first.said("closed")

    scene(tmp_path, monkeypatch, act)


def test_the_dashboards_conversation_is_never_taken(tmp_path, monkeypatch):
    async def act(runtime, first, first_call, second):
        first.incoming.put_nowait("stop")
        await asyncio.wait_for(first_call, 20)
        async with runtime.voice_slot:  # As the dashboard's voice route holds it.
            await asyncio.wait_for(second.call(runtime), 20)
        assert json.dumps(second.sent) == json.dumps(
            [{"type": "skip", "value": None, "reason": "voice_active"}])

    scene(tmp_path, monkeypatch, act)
