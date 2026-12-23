"""One voice conversation in the home: when a second speaker's wake word takes it over."""

import asyncio
import contextlib
import json
import logging
from unittest.mock import patch

import pytest
from bratan_ai import satellite
from bratan_ai.provider import ModelResult
from bratan_ai.web import create_app
from test_speaker import PAUSE_QUIET, QUIET, VOICE, configure, services, wait_for
from test_wake_check import Speaker, nomination


class Room(Speaker):
    """A paired speaker in one call after another, from its wake word on."""

    def __init__(self, pairing, name):
        super().__init__(pairing, f"assist_satellite.{name}", [])
        self.name, self.calls = name, 0

    async def send(self, message):
        if isinstance(message, str):
            await super().send(message)

    def call(self, runtime):
        """Hear the wake word: the call it begins."""
        self.calls += 1
        self.sent = []
        call_id = f"{self.name[0]}{self.calls}".encode().hex().ljust(16, "0")
        self.incoming.put_nowait(nomination(f"assist_satellite.{self.name}", call_id=call_id,
                                            clip=False))
        return asyncio.create_task(runtime.satellites.handle(self, runtime))

    def hear(self, voice_blocks, quiet_blocks=0):
        for block, count in ((VOICE, voice_blocks), (QUIET, quiet_blocks)):
            for start in range(0, count, 10):
                self.incoming.put_nowait(block * min(10, count - start))

    def said(self, kind):
        return [message.get("reason") or message.get("value") for message in self.sent
                if message["type"] == kind]

    async def gets(self, kind):
        await wait_for(lambda: self.said(kind))
        return self.said(kind)[0]


@contextlib.asynccontextmanager
async def home(tmp_path, monkeypatch, *transcripts, provider=None):
    """The app and two paired speakers. The first has the conversation and hears the room."""
    monkeypatch.setattr(satellite, "SAME_PHRASE_SECONDS", .4)
    monkeypatch.setattr(satellite, "HANDOVER_SECONDS", .5)
    app = create_app(tmp_path, demo=True)
    async with app.router.lifespan_context(app):
        runtime = app.state.runtime
        configure(runtime, save_household_voice=1)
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


def scene(tmp_path, monkeypatch, act, *transcripts, provider=None):
    async def scenario():
        async with home(tmp_path, monkeypatch, *transcripts, provider=provider) as stage:
            await act(*stage)

    asyncio.run(scenario())


@pytest.mark.parametrize("heard", [0, 40], ids=["silence", "the wake word itself"])
def test_a_wake_word_takes_the_conversation_from_a_speaker_that_only_waits(
        tmp_path, monkeypatch, caplog, heard):
    async def act(runtime, first, first_call, second):
        first.hear(heard)  # 0.8 s of the phrase that the second speaker hears as its wake word
        await asyncio.sleep(.05)
        call = second.call(runtime)
        assert await first.gets("closed") == {"reason": "handed_over"}
        await second.gets("ready")
        await asyncio.wait_for(first_call, 1)
        # The first speaker's end leaves the conversation to the second.
        assert runtime.voice_slot.locked() and runtime.satellites.active.socket is second
        second.incoming.put_nowait("stop")
        await asyncio.wait_for(call, 1)
        assert not runtime.voice_slot.locked() and runtime.satellites.active is None

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        scene(tmp_path, monkeypatch, act, "Эй Братан")
    lines = [record.getMessage() for record in caplog.records]
    assert any("speaker handover call=" in line for line in lines)
    assert any("event=closed phase=listening reason=handed_over" in line for line in lines)


@pytest.mark.parametrize("busy", ["hearing a request", "answering it"])
def test_a_busy_speaker_keeps_the_conversation(tmp_path, monkeypatch, busy):
    async def act(runtime, first, first_call, second):
        first.hear(70, 0 if busy == "hearing a request" else PAUSE_QUIET)
        if busy == "answering it":
            await first.gets("audio_end")
        else:
            await asyncio.sleep(.05)
        call = second.call(runtime)
        assert await second.gets("skip") == "voice_active"
        await asyncio.wait_for(call, 1)
        assert not first.said("closed") and runtime.satellites.active.socket is first

    scene(tmp_path, monkeypatch, act, "Привет")


def test_a_speaker_that_hangs_up_at_the_same_wake_word_frees_the_conversation(
        tmp_path, monkeypatch):
    async def act(runtime, first, first_call, second):
        first.hear(20, PAUSE_QUIET)
        await first.gets("audio_end")  # The reply plays, and a wake word stops it on the device.
        call = second.call(runtime)
        await asyncio.sleep(.1)
        first.incoming.put_nowait("stop")
        await second.gets("ready")
        assert not second.said("skip")
        second.incoming.put_nowait("stop")
        await asyncio.wait_for(call, 1)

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
        await asyncio.wait_for(call, 2)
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
        await asyncio.wait_for(second.call(runtime), 1)
        assert second.said("skip") == ["voice_active"]
        assert asyncio.get_running_loop().time() - started < satellite.ELECTION_SECONDS
        assert not first.said("closed")

    scene(tmp_path, monkeypatch, act)


def test_the_dashboards_conversation_is_never_taken(tmp_path, monkeypatch):
    async def act(runtime, first, first_call, second):
        first.incoming.put_nowait("stop")
        await asyncio.wait_for(first_call, 1)
        async with runtime.voice_slot:  # As the dashboard's voice route holds it.
            await asyncio.wait_for(second.call(runtime), 1)
        assert json.dumps(second.sent) == json.dumps(
            [{"type": "skip", "value": None, "reason": "voice_active"}])

    scene(tmp_path, monkeypatch, act)
