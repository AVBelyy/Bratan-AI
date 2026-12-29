"""The few words a speaker says while the agent looks something up (the tool's `spoken`)."""

import asyncio
import logging
from base64 import b64decode
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from bratan_ai import voice_session
from bratan_ai.errors import AppError
from bratan_ai.satellite import Satellites
from bratan_ai.tools import REGISTRY
from core_socket import Core, lamp
from test_google_maps import KEY, SEARCH, FixtureMaps
from test_home_changes import Model, Voices, change, heard, saved_turn, spoken_call
from test_home_changes import call as asks
from test_speaker import logged, wait_for

WORDS = "Looking up the news."
ANSWER = "The news is good."


def search(spoken=WORDS, *, call_id="call-1", **arguments):
    return asks("web_search", call_id, **{
        "query": "example news", "use_default_location": False, "spoken": spoken, **arguments})


class Finder(Model):
    """A model whose web searches end once `found` is set."""

    def __init__(self, *calls, answer=None, first=()):
        super().__init__(*calls, answer=answer or (lambda items, number: [ANSWER]), first=first)
        self.searches = []

    async def search_web(self, query, *, location=None):
        self.searches.append(query)
        await self.found.wait()
        return {"answer": "Good news.", "sources": []}


def said(call):
    """What each speech connection was given to say."""
    return [voice.said for voice in call.voices]


def aside(socket):
    """The words the speaker was sent ahead of a reply."""
    return [b64decode(event["value"]).decode("utf-16-le") for event in socket.events
            if event["type"] == "aside"]


async def played(call):
    """The speaker plays the reply and listens again; none of its speech is left running."""
    call.socket.put(command="playback_finished")
    call.socket.put(command="listen")
    await wait_for(lambda: call.speaker.phase == "listening")
    await asyncio.gather(call.speaker.previous_answer)
    await asyncio.sleep(0)
    assert not [task for task in asyncio.all_tasks()
                if task.get_coro().__qualname__.startswith(("Aside.", "ReplySpeech."))]
    assert all(voice.closed for voice in call.voices)


def test_a_speaker_says_what_is_looked_up_until_the_answer_is_there(tmp_path, caplog):
    async def scenario():
        model = Finder(search())
        async with spoken_call(tmp_path, Core(), model, asides=True) as call:
            call.socket.speak(quiet_blocks=40)
            # The search begins within the pause. So does the synthesis, on the connection that
            # was open for the reply.
            await wait_for(lambda: model.searches and call.voices and call.voices[0].closed)
            assert said(call) == [[WORDS], []] and model.searches == ["example news"]
            assert call.socket.kinds() == ["ready", "speech_started"]
            call.socket.speak(voice_blocks=0)  # The request is confirmed.
            await call.socket.event("aside")
            assert aside(call.socket) == [WORDS]
            assert call.socket.kinds()[2:] == ["processing", "input", "reply", "aside"]
            assert not call.socket.audio
            model.found.set()
            await call.socket.event("audio_end")
            # Another connection says the answer; the words before it are no part of it.
            assert said(call) == [[WORDS], [ANSWER]] and heard(call.socket) == ANSWER
            assert call.socket.kinds()[6:] == ["turn_result", "synthesizing", "audio_end"]
            await played(call)
            assert saved_turn(call.runtime)["response"] == ANSWER

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    [summary] = logged(caplog, "turn_summary", outcome="answered")
    timing = dict(field.split("=", 1) for field in summary.split() if "=" in field)
    # The time to the answer's first audio stays the answer's.
    assert (int(timing["confirmed_ms"]) <= int(timing["aside_sent_ms"])
            <= int(timing["tts_first_audio_ms"]) <= int(timing["ttfu_ms"]))
    assert len(logged(caplog, "aside_tts_first_audio")) == len(logged(caplog, "aside_sent")) == 1


def test_an_answer_that_is_there_when_the_pause_ends_needs_no_words(tmp_path):
    async def scenario():
        model = Finder(search())
        async with spoken_call(tmp_path, Core(), model, asides=True) as call:
            call.socket.speak(quiet_blocks=40)
            await wait_for(lambda: model.searches and call.voices and call.voices[0].closed)
            model.found.set()
            await wait_for(lambda: said(call) == [[WORDS], [ANSWER]])
            assert call.socket.kinds() == ["ready", "speech_started"]
            call.socket.speak(voice_blocks=0)
            await call.socket.event("audio_end")
            assert not aside(call.socket) and heard(call.socket) == ANSWER
            await played(call)

    asyncio.run(scenario())


@pytest.mark.parametrize("spoken", [None, "", "  ", 5, ["words"]])
def test_a_lookup_without_words_to_say_is_silent(tmp_path, spoken):
    async def scenario():
        model = Finder(search(spoken))
        async with spoken_call(tmp_path, Core(), model, asides=True) as call:
            call.socket.speak()
            await wait_for(lambda: model.searches)
            await asyncio.sleep(0.02)
            model.found.set()
            await call.socket.event("audio_end")
            assert said(call) == [[ANSWER]] and not aside(call.socket)
            await played(call)

    asyncio.run(scenario())


def test_a_client_that_cannot_wait_for_the_reply_gets_the_reply_alone(tmp_path):
    async def scenario():
        model = Finder(search())
        async with spoken_call(tmp_path, Core(), model) as call:
            call.socket.speak()
            await wait_for(lambda: model.searches)
            await asyncio.sleep(0.02)
            model.found.set()
            await call.socket.event("audio_end")
            assert said(call) == [[ANSWER]] and not aside(call.socket)
            await played(call)

    asyncio.run(scenario())


@pytest.mark.parametrize("value", [True, False, None, 1, "true"])
def test_a_speaker_tells_in_its_nomination_whether_it_can(value):
    app = SimpleNamespace()
    with patch("bratan_ai.satellite.VoiceSession") as session:
        Satellites.session(None, app, {"asides": value}, "call", "speaker")
        Satellites.session(None, app, {}, "call", "speaker")
    assert [made.kwargs["asides"] for made in session.call_args_list] == [value is True, False]


class SlowVoices(Voices):
    """Speech connections that say the end of their words only once `ready` is set."""

    def __init__(self, **options):
        super().__init__(**options)
        ready = self.ready = asyncio.Event()

        class Speech(self.Speech):
            async def speak(self, script, emit):
                self.said.append(script)
                await emit(str(script[:4]).encode("utf-16-le"))
                await ready.wait()
                await emit(str(script[4:]).encode("utf-16-le"))

        self.Speech = Speech


def test_words_that_are_not_ready_before_the_search_is_are_not_said(tmp_path):
    async def scenario():
        model, voices = Finder(search()), SlowVoices()
        async with spoken_call(tmp_path, Core(), model, asides=True, voices=voices) as call:
            call.socket.speak()
            await wait_for(lambda: model.searches)
            model.found.set()
            await wait_for(lambda: len(call.voices) == 2 and call.voices[1].said)
            assert call.voices[0].closed  # Nothing more is synthesized of them.
            voices.ready.set()
            await call.socket.event("audio_end")
            assert not aside(call.socket) and heard(call.socket) == ANSWER
            await played(call)

    asyncio.run(scenario())


def test_words_that_take_longer_than_a_few_seconds_are_not_said(tmp_path, monkeypatch):
    async def scenario(limit):
        monkeypatch.setattr(voice_session, "ASIDE_SECONDS", limit)
        model = Finder(search())
        async with spoken_call(tmp_path / str(limit), Core(), model, asides=True) as call:
            call.socket.speak()
            await wait_for(lambda: model.searches)
            await asyncio.sleep(0.02)
            model.found.set()
            await call.socket.event("audio_end")
            assert heard(call.socket) == ANSWER
            await played(call)
            return aside(call.socket)

    size = len(WORDS.encode("utf-16-le")) / 48_000
    assert asyncio.run(scenario(size)) == [WORDS]
    assert asyncio.run(scenario(size - 2 / 48_000)) == []


@pytest.mark.parametrize("fallback", [True, False], ids=["OpenAI says it", "nobody says it"])
def test_words_the_homes_own_voice_cannot_say_are_not_said(tmp_path, fallback):
    async def scenario():
        model = Finder(search())
        voices = Voices(fail=lambda number: AppError("No voice.", 502) if number == 0 or (
            number == 2 and not fallback) else None)
        async with spoken_call(tmp_path, Core(), model, asides=True, voices=voices) as call:
            call.socket.speak()
            await wait_for(lambda: model.searches and len(call.voices) == 3
                           and call.voices[2].closed)
            await asyncio.sleep(0.02)
            assert not aside(call.socket)
            model.found.set()
            await call.socket.event("audio_end")
            assert call.voices[1].said == [ANSWER] and heard(call.socket) == ANSWER
            await played(call)

    asyncio.run(scenario())


def test_a_reply_that_has_begun_needs_no_other_words(tmp_path):
    async def scenario():
        model = Finder(search(), first=["Let me look it up. "])
        async with spoken_call(tmp_path, Core(), model, asides=True) as call:
            call.socket.speak()
            await wait_for(lambda: model.searches)
            await asyncio.sleep(0.02)
            model.found.set()
            await call.socket.event("audio_end")
            assert not aside(call.socket) and len(call.voices) == 1
            assert heard(call.socket) == f"Let me look it up. {ANSWER}"
            await played(call)

    asyncio.run(scenario())


def test_a_turn_with_several_lookups_speaks_of_the_first(tmp_path):
    async def scenario():
        places = {**SEARCH, "near": "Tokyo", "max_walk_minutes": None, "spoken": WORDS}
        model = Finder(asks("search_places", **places),
                       search("And the news.", call_id="call-2"))
        model.maps, going = FixtureMaps(), asyncio.Event()

        async def request(method, body, sku, request=model.maps.call):
            await going.wait()
            return await request(method, body, sku)

        model.maps.call = request
        async with spoken_call(tmp_path, Core(), model, asides=True) as call:
            call.runtime.store.replace_maps_key(KEY)
            call.runtime.store.save_settings(maps_llm_verified=1)
            call.socket.speak()
            await call.socket.event("aside")
            assert not model.maps.requests  # Said while the first is still being answered.
            going.set()
            await wait_for(lambda: model.searches)
            await asyncio.sleep(0.02)
            model.found.set()
            await call.socket.event("audio_end")
            assert model.maps.requests and WORDS not in said(call)[1]
            assert aside(call.socket) == [WORDS] and heard(call.socket) == ANSWER
            await played(call)

    asyncio.run(scenario())


def test_a_search_after_a_home_change_speaks_too(tmp_path):
    """The round after the change asks for it: nothing of the answer has been written yet. It does
    not wait for the devices."""
    async def scenario():
        core = Core(lamp("on"))
        core.ready.clear()
        model = Finder(change(([lamp()], "turn_off", None)), answer=lambda items, number: (
            [search(call_id="call-2")] if number == 1 else [ANSWER]))
        async with spoken_call(tmp_path, core, model, asides=True) as call:
            call.socket.speak()
            await call.socket.event("aside")
            assert core.sent and model.searches
            core.ready.set()
            model.found.set()
            await call.socket.event("audio_end")
            assert aside(call.socket) == [WORDS] and heard(call.socket) == ANSWER
            await played(call)

    asyncio.run(scenario())


@pytest.mark.parametrize("enabled", [True, False], ids=["it needs a place", "it is disabled"])
def test_a_search_that_does_not_happen_is_not_spoken_of(tmp_path, enabled):
    async def scenario():
        model = Finder(search(use_default_location=True))
        async with spoken_call(tmp_path, Core(), model, asides=True) as call:
            call.runtime.knowledge.set_tool("web_search", enabled)
            call.socket.speak()
            await call.socket.event("audio_end")
            assert not model.searches and not aside(call.socket)
            assert heard(call.socket) == ANSWER
            await played(call)

    asyncio.run(scenario())


class Unanswered(Finder):
    """A model that asks for a google_answer, which comes to nothing: it is declined, as the request
    asks for `rest` too, or Google refuses."""

    def __init__(self, rest, *, answer):
        super().__init__(asks(
            "google_answer", "google", rest_of_request=rest, question="What is the news?",
            use_default_location=False, spoken=WORDS), answer=answer)
        self.google = SimpleNamespace(ready=lambda: True, begin=AsyncMock(
            side_effect=AppError("Google refused the request.", 502)))


REST = "Turn off the light."


@pytest.mark.parametrize("rest", [REST, None], ids=["declined", "Google refuses"])
def test_a_question_that_google_answer_leaves_to_web_search_is_spoken_of_at_once(tmp_path, rest):
    async def scenario():
        rest_done, voices = asyncio.Event(), SlowVoices()
        model = Unanswered(rest, answer=lambda items, number: (
            [rest_done, search("The news again.")] if number == 1 else [ANSWER]))
        async with spoken_call(tmp_path, Core(), model, asides=True, voices=voices) as call:
            call.runtime.knowledge.set_tool("google_answer", True)
            call.socket.speak()
            await wait_for(lambda: len(model.requests) == 2)
            voices.ready.set()  # The words are ready only when the call is over.
            await call.socket.event("aside")
            assert not model.searches
            rest_done.set()
            await wait_for(lambda: model.searches)
            model.found.set()
            await call.socket.event("audio_end")
            assert aside(call.socket) == [WORDS] and said(call) == [[WORDS], [ANSWER]]
            assert heard(call.socket) == ANSWER
            await played(call)

    asyncio.run(scenario())


@pytest.mark.parametrize(("rest", "web_search"), [(REST, True), (REST, False), (None, False)],
                         ids=["the agent answers at once", "declined, and no web_search",
                              "Google refuses, and no web_search"])
def test_words_about_a_search_that_does_not_follow_are_dropped(tmp_path, rest, web_search):
    async def scenario():
        begun, dropped, voices = asyncio.Event(), asyncio.Event(), SlowVoices()
        model = Unanswered(rest, answer=lambda items, number: [
            begun, ANSWER[:9], dropped, ANSWER[9:]])
        async with spoken_call(tmp_path, Core(), model, asides=True, voices=voices) as call:
            call.runtime.knowledge.set_tool("google_answer", True)
            call.runtime.knowledge.set_tool("web_search", web_search)
            call.socket.speak()
            await wait_for(lambda: len(model.requests) == 2)
            if not web_search:
                await wait_for(lambda: call.voices[0].closed)
            begun.set()
            await wait_for(lambda: call.voices[0].closed)  # At the answer's first words.
            voices.ready.set()
            dropped.set()
            await call.socket.event("audio_end")
            assert not aside(call.socket) and heard(call.socket) == ANSWER
            await played(call)

    asyncio.run(scenario())


def test_words_that_are_not_ready_when_the_answers_time_is_up_are_not_said(tmp_path):
    async def scenario():
        voices = SlowVoices()
        model = Unanswered(REST, answer=lambda items, number: [asyncio.Event()])
        async with spoken_call(tmp_path, Core(), model, asides=True, voices=voices) as call:
            call.runtime.knowledge.set_tool("google_answer", True)
            call.runtime.options = replace(call.runtime.options, answer_timeout_seconds=0.2)
            call.socket.speak()
            await wait_for(lambda: len(call.voices) == 2 and call.voices[0].closed)
            voices.ready.set()
            await call.socket.event("audio_end")
            assert not aside(call.socket) and heard(call.socket) == "The request timed out."
            await played(call)

    asyncio.run(scenario())


def test_speech_that_goes_on_takes_the_words_back(tmp_path):
    async def scenario():
        model = Finder(search(), answer=lambda items, number: (
            [search("Looking up the weather.", query="weather")] if number == 1 else [ANSWER]))
        async with spoken_call(tmp_path, Core(), model, asides=True) as call:
            call.socket.speak(quiet_blocks=40)
            await wait_for(lambda: model.searches and call.voices and call.voices[0].closed)
            call.socket.speak(voice_blocks=6)
            await call.socket.event("aside")
            assert aside(call.socket) == ["Looking up the weather."]
            assert model.searches == ["example news", "weather"]
            model.found.set()
            await call.socket.event("audio_end")
            assert heard(call.socket) == ANSWER
            await played(call)

    asyncio.run(scenario())


async def stopped(call):
    """The listener stops the reply, and the speaker listens again."""
    call.socket.put(command="playback_finished")
    call.socket.put(command="listen")
    await wait_for(lambda: call.speaker.phase == "listening")


@pytest.mark.parametrize("when", ["before the words", "after the words"])
def test_a_reply_stopped_during_the_search_is_saved_and_said_no_more(tmp_path, when):
    async def scenario():
        model, voices = Finder(search()), SlowVoices()
        if when == "after the words":
            voices.ready.set()
        async with spoken_call(tmp_path, Core(), model, asides=True, voices=voices) as call:
            call.socket.speak()
            await (call.socket.event("aside") if voices.ready.is_set()
                   else wait_for(lambda: model.searches))
            await stopped(call)
            assert all(voice.closed for voice in call.voices)  # Nothing more is synthesized.
            model.found.set()
            await asyncio.gather(call.speaker.previous_answer)
            assert not call.socket.audio and [ANSWER] not in said(call)
            assert len(aside(call.socket)) == (when == "after the words")
            assert saved_turn(call.runtime)["response"] == ANSWER

    asyncio.run(scenario())


def test_a_search_that_follows_a_stopped_reply_is_silent(tmp_path):
    async def scenario():
        core, going = Core(lamp("on")), asyncio.Event()
        model = Finder(change(([lamp()], "turn_off", None)), answer=lambda items, number: (
            [going, search(call_id="call-2")] if number == 1 else [ANSWER]))
        async with spoken_call(tmp_path, core, model, asides=True) as call:
            call.socket.speak()
            await wait_for(lambda: core.sent)
            await stopped(call)
            going.set()
            await wait_for(lambda: model.searches)
            model.found.set()
            await asyncio.gather(call.speaker.previous_answer)
            assert said(call) == [[]] and not aside(call.socket)

    asyncio.run(scenario())


@pytest.mark.parametrize("trouble", ["still connecting", "failed", "paused"])
def test_a_reply_whose_voice_is_in_trouble_keeps_its_connection(tmp_path, trouble):
    """Another connection for the words would make the reply itself wait for one again."""
    class Troubled(Voices):
        def __init__(self):
            super().__init__()
            self.connected = connected = asyncio.Event()

            class Speech(self.Speech):
                async def open(self):
                    if self.number == 0 and trouble == "still connecting":
                        await connected.wait()
                    if self.number == 0 and trouble == "failed":
                        raise AppError("No connection.", 502)

            self.Speech = Speech

    async def scenario():
        model, voices = Finder(search()), Troubled()
        async with spoken_call(tmp_path, Core(), model, asides=True, voices=voices) as call:
            if trouble == "paused":
                call.speaker.voice = SimpleNamespace(
                    provider="openai", model="example", close=AsyncMock(),
                    blocked=lambda: {"code": "refused"})
            call.socket.speak()
            await wait_for(lambda: model.searches)
            voices.connected.set()
            await asyncio.sleep(0.05)
            model.found.set()
            await call.socket.event("audio_end")
            assert not aside(call.socket) and heard(call.socket) == ANSWER
            assert len(call.voices) == (2 if trouble == "failed" else 1)
            await played(call)

    asyncio.run(scenario())


def test_a_search_that_outlasts_the_answers_time_ends_with_the_notice(tmp_path):
    async def scenario():
        model = Finder(search())
        async with spoken_call(tmp_path, Core(), model, asides=True) as call:
            call.runtime.options = replace(call.runtime.options, answer_timeout_seconds=0.2)
            call.socket.speak()
            await call.socket.event("audio_end")
            assert aside(call.socket) == [WORDS]
            assert heard(call.socket) == "The request timed out."
            await played(call)

    asyncio.run(scenario())


def test_a_place_search_speaks_and_the_weather_does_not():
    spoken = {name for name, tool in REGISTRY.items() if tool.aside}
    assert spoken == {"web_search", "search_places", "google_answer"}
    for name in spoken:
        parameters = REGISTRY[name].definition["parameters"]
        assert parameters["properties"]["spoken"]["type"] == ["string", "null"]
        assert "spoken" in parameters["required"]
