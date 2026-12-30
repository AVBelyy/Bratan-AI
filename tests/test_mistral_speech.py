"""Mistral's speech: its session, its generations, and the text that it must not get."""

import asyncio
import base64
import json
import struct
from math import ceil
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

import pytest
from bratan_ai.errors import AppError
from bratan_ai.external_costs import RATE_SOURCES
from bratan_ai.journal import HOUSEHOLD
from bratan_ai.options import Options
from bratan_ai.rates import price_row
from bratan_ai.speech_providers import (
    ProviderHealth,
    can_fallback,
    louder,
    mistral_speech,
    speech_route,
)
from bratan_ai.store import Store
from bratan_ai.voice_session import VoiceSession
from bratan_ai.web import create_app
from test_speaker import DEMO_REPLY, SpeakerSocket, configure, services, wait_for
from test_speech_providers import RealtimeSocket, http_error, refusing
from test_streaming import connected
from websockets.exceptions import ConnectionClosedError, WebSocketException
from websockets.frames import Close

PCM = bytes(range(240))
LOUD = louder(PCM)
WAV = (b"RIFF\xff\xff\xff\xffWAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 24_000, 48_000, 2, 16)
       + b"data\xff\xff\xff\xff" + PCM)
DONE = {"type": "speech.audio.done"}


def delta(audio):
    return {"type": "speech.audio.delta", "audio_data": base64.b64encode(audio).decode()}


class Connection(RealtimeSocket):
    """A connection to Mistral, which answers a ping until it dies."""

    dead = False

    async def ping(self):
        pong = asyncio.get_running_loop().create_future()
        if not self.dead:
            pong.set_result(0.02)
        return pong


def mistral(*said, flushed=None,
            settings=({"type": "session.created"}, {"type": "session.updated"})):
    """Mistral, answering a session's settings with some events, and the end of its text with
    others: by default the sound at once, as for a flush."""
    said = said or (delta(WAV), DONE)
    answers = {"session.update": settings, "input_text.end": said,
               "input_text.flush": said if flushed is None else flushed}
    return Connection(lambda event: answers.get(event["type"], ()))


def speaking(tmp_path, *, key="fixture", tariff=14_300_000, languages=(), max_seconds=10,
             **options):
    """Mistral's speech with the default settings, and the store that its receipts go to."""
    store = Store(tmp_path)
    settings = {**store.settings(), "languages": languages}
    return mistral_speech(store, key, settings, tariff=tariff, max_seconds=max_seconds,
                          **options), store


def household(tmp_path, zone="Europe/Paris"):
    """A home that chose Mistral."""
    app = SimpleNamespace(store=Store(tmp_path), options=Options(), speech_health=ProviderHealth(),
                          home=SimpleNamespace(clock_context=lambda: {"timezone": zone}))
    app.store.replace_speech_key("mistral", "fixture-mistral-" + "b" * 24)
    app.store.manual_price("mistral", "tts", "voxtral-mini-tts-3-1", 14_300_000)
    app.store.save_settings(tts_provider="mistral")
    return app


def voice_of(app):
    return speech_route("tts", app, app.store.settings())


def dialed(sockets, *made):
    """A connect() that notes the connections it makes: those in made, then ordinary ones. An
    error in made is raised."""
    made = list(made)

    async def connect(url, **options):
        sockets.append(made.pop(0) if made else mistral())
        if isinstance(sockets[-1], Exception):
            raise sockets[-1]
        return sockets[-1]

    return patch("bratan_ai.speech_providers.connect", connect)


def lines(mark):
    return [(call.args[0], call.kwargs) for call in mark.call_args_list]


def texts(socket):
    """What Mistral was given, a list for each generation."""
    generations = [[]]
    for event in socket.sent:
        if event["type"] == "input_text.append":
            generations[-1].append(event["text"])
        elif event["type"] == "input_text.flush":
            generations.append([])
    return generations


def sound(output):
    return b"".join(call.args[0] for call in output.await_args_list)


def test_mistral_gets_a_reply_as_it_is_written(tmp_path):
    async def scenario():
        mark = Mock()
        speech, store = speaking(tmp_path, languages=["la", "uk", "ru"], mark=mark)
        socket, output, connect = mistral(), AsyncMock(), Mock()

        async def opened(url, **options):
            connect(url, **options)
            return socket

        with patch("bratan_ai.speech_providers.connect", opened):
            await speech.open()
            for part in ("Свет ", "в спальне ", "выключен."):
                await speech.speak(part, output)
            assert store.usage()["unsettled"] == 1
            for _ in range(2):
                await speech.finish()
                await speech.close()
        url = urlsplit(connect.call_args.args[0])
        assert url.hostname == "api.mistral.ai"
        assert parse_qs(url.query) == {"model": ["voxtral-mini-tts-3-1"]}
        assert connect.call_args.kwargs["additional_headers"] == {"Authorization": "Bearer fixture"}
        assert socket.sent[0]["session"] == {
            "voice": "voice_3156", "expressiveness": 3, "response_format": "wav",
            "streaming_mode": "responsive"}  # The words tell the language.
        assert texts(socket) == [["Свет ", "в спальне ", "выключен."]]
        assert socket.sent[-1] == {"type": "input_text.end"} and sound(output) == LOUD
        assert store.usage()["unsettled"] == 0
        assert store.usage()["daily"] == ceil(24 * 14.3)  # It does not report the characters.
        assert "speech_estimated" in store.spending_history()["daily_breakdown"]
        events = [call.args[0] for call in mark.call_args_list]
        assert events.count("tts_context_finished") == 1 and "tts_native_cancelled" not in events

    asyncio.run(scenario())


@pytest.mark.parametrize(("parts", "language", "given"), [
    (("−", "3", " °C", "."), "uk", "−3 °C."),  # It cannot be told to speak Latin.
    (("21", ":30."), "uk", "21:30."),
    (("5", " minutes", "."), None, "5 minutes."),
    (("Your kitchen is ", "24", ".4 °C."), None, "Your kitchen is 24.4 °C."),
    (("现在", "5", "点"), None, "现在5点"),
])
def test_mistral_is_told_a_language_only_for_a_reply_without_a_word(
        tmp_path, parts, language, given):
    async def scenario():
        speech, _ = speaking(tmp_path, languages=["la", "uk", "ru"])
        socket, output = mistral(), AsyncMock()
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            for part in parts:
                await speech.speak(part, output)
                await speech.nudge()  # A pause does not send numbers off without their word.
            await speech.finish()
            await speech.close()
        told = [event["session"] for event in socket.sent if event["type"] == "session.update"]
        assert [session.get("language") for session in told] == [None, language][:len(told)]
        assert len(told) == (2 if language else 1)
        assert all(session["voice"] == "voice_3156" for session in told)
        assert "".join("".join(generation) for generation in texts(socket)) == given
        assert sound(output) == LOUD

    asyncio.run(scenario())


def test_mistral_is_louder_without_clipping():
    quiet = [0, 1, -1, 100, -100, 12_000, -12_000]
    loud = [15_000, 20_000, 26_000, 32_767]
    samples = [*quiet, *loud, *(-sample for sample in loud), -32_768]
    said = struct.unpack(f"<{len(samples)}h", louder(struct.pack(f"<{len(samples)}h", *samples)))
    assert said[:7] == (0, 2, -2, 178, -178, 21_339, -21_339)  # 5 dB more.
    peaks = said[7:11]
    assert list(peaks) == sorted(set(peaks)) and 26_000 < peaks[0] < peaks[-1] < 32_767
    assert said[11:15] == tuple(-peak for peak in peaks) and said[15] >= -32_767
    assert louder(b"") == b""


@pytest.mark.parametrize("size", [1, 7, 43, 45, 1000])
def test_mistral_sound_is_whole_however_it_is_cut(tmp_path, size):
    async def scenario():
        speech, _ = speaking(tmp_path)
        output = AsyncMock()
        pieces = [delta(WAV[start:start + size]) for start in range(0, len(WAV), size)]
        with patch("bratan_ai.speech_providers.connect", connected(mistral(*pieces, DONE))):
            await speech.open()
            await speech.speak("Готово.", output)
            await speech.finish()
            await speech.close()
        assert sound(output) == LOUD
        assert not any(len(call.args[0]) % 2 for call in output.await_args_list)

    asyncio.run(scenario())


@pytest.mark.parametrize(("parts", "given"), [
    (["Рад слышать", " 😊", " А ты?"], ["Рад слышать", " .", " А ты?"]),
    (["👍🏽 Готово."], [" Готово."]),
    (["Готово!", "🎉"], ["Готово!"]),
    (["Лампа [у окна] горит."], ["Лампа (у окна) горит."]),
    (["— ", "", "Да, +5 °C."], ["— Да, +5 °C."]),
], ids=["emoji for a full stop", "emoji before a word", "emoji at the end", "steering tag",
        "no word yet"])
def test_mistral_does_not_get_what_it_misreads(tmp_path, parts, given):
    async def scenario():
        speech, _ = speaking(tmp_path)
        socket, output = mistral(), AsyncMock()
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            for part in parts:
                await speech.speak(part, output)
            await speech.finish()
            await speech.close()
        assert texts(socket) == [given] and sound(output) == LOUD

    asyncio.run(scenario())


@pytest.mark.parametrize(("start", "rest", "given"), [
    ("Сейчас посмотрю. ", ["\n\n", "Окна закрыты."],
     [["Сейчас посмотрю. "], ["\n\nОкна закрыты."]]),
    ("Он сказал: «Да!» ", ["👍"], [["Он сказал: «Да!» "], []]),
    ("Сегодня облачно, ", ["а к вечеру снег."], [["Сегодня облачно, ", "а к вечеру снег."]]),
], ids=["a sentence", "nothing else to say", "no sentence yet"])
def test_mistral_says_a_sentence_after_which_the_writer_pauses(tmp_path, start, rest, given):
    async def scenario():
        speech, _ = speaking(tmp_path)
        speech.patience, nudge, nudged = 0.01, speech.nudge, asyncio.Event()

        async def noted():
            await nudge()
            nudged.set()

        speech.nudge = noted
        socket, output, queue = mistral(), AsyncMock(), asyncio.Queue()
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            await speech.speak(start, output)
            waiting = asyncio.create_task(speech.next_segment(queue))
            await asyncio.wait_for(nudged.wait(), 5)
            for part in rest:
                queue.put_nowait(part)
            await speech.speak(await waiting, output)
            for part in rest[1:]:
                await speech.speak(part, output)
            await speech.finish()
            await speech.close()
        assert texts(socket) == given
        assert sound(output) == LOUD * len([generation for generation in given if generation])

    asyncio.run(scenario())


def test_a_reply_ends_with_the_last_of_its_mistral_generations(tmp_path):
    async def scenario():
        speech, _ = speaking(tmp_path)
        output = AsyncMock()
        late = mistral(delta(WAV), DONE, delta(WAV), DONE, flushed=())
        with patch("bratan_ai.speech_providers.connect", connected(late)):
            await speech.open()
            await speech.speak("Сейчас посмотрю. ", output)
            await speech.nudge()
            await speech.speak("Окна закрыты.", output)
            await speech.finish()
            await speech.close()
        assert sound(output) == LOUD * 2

    asyncio.run(scenario())


def test_a_mistral_connection_lost_in_a_pause_is_told_of_by_its_reader(tmp_path):
    async def scenario():
        speech, _ = speaking(tmp_path)
        speech.patience, socket = 0.01, mistral()
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            await speech.speak("Готово. ", AsyncMock())

            async def lost(raw):
                socket.events.put_nowait(json.dumps({"type": "error", "error": {}}))
                raise ConnectionResetError(54, "gone")

            socket.send = lost
            with pytest.raises(AppError, match="Mistral rejected"):
                await asyncio.wait_for(speech.next_segment(asyncio.Queue()), 5)
            await speech.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(("said", "reason"), [
    ([DONE], "Mistral returned no audio"),
    ([delta(WAV + bytes(48_000)), DONE], "excessive audio"),
    ([{"type": "error", "error": {"message": "No capacity.", "code": 3505}}], "No capacity."),
], ids=["silence", "too long", "an error"])
def test_mistral_speech_without_usable_audio_fails(tmp_path, said, reason):
    async def scenario():
        speech, store = speaking(tmp_path, max_seconds=1)
        with patch("bratan_ai.speech_providers.connect", connected(mistral(*said))):
            await speech.open()
            await speech.speak("Готово.", AsyncMock())
            with pytest.raises(AppError, match=reason) as failed:
                await speech.finish()
            await speech.close()
        assert can_fallback(failed.value) and store.usage()["unsettled"] == 0

    asyncio.run(scenario())


@pytest.mark.parametrize(("part", "code"), [("👍", "unspeakable"), ("", None)])
def test_a_reply_without_words_is_not_sent_to_mistral(tmp_path, part, code):
    async def scenario():
        speech, store = speaking(tmp_path)
        socket, failure = mistral(), None
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            await speech.speak(part, AsyncMock())
            try:
                await speech.finish()
            except AppError as error:
                failure = error.code
            await speech.close()
        assert failure == code and len(socket.sent) == 1 and store.usage()["daily"] == 0

    asyncio.run(scenario())


def test_an_interrupted_mistral_reply_is_only_closed(tmp_path):
    async def scenario():
        speech, store = speaking(tmp_path)
        socket, output, heard = mistral(), AsyncMock(), asyncio.Event()
        output.side_effect = lambda audio: heard.set()
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            await speech.speak("Свет выключен.", output)
            socket.events.put_nowait(json.dumps(delta(WAV)))
            await asyncio.wait_for(heard.wait(), 5)
            await speech.close()
        assert [event["type"] for event in socket.sent] == ["session.update", "input_text.append"]
        assert socket.closed and store.usage()["unsettled"] == 0
        assert store.usage()["daily"] == ceil(14 * 14.3)

    asyncio.run(scenario())


def closing(reason):
    """Mistral, closing the connection when it gets the session's settings, or losing it."""
    socket = mistral()
    frame = Close(1008, reason) if reason else None
    socket.recv = AsyncMock(side_effect=ConnectionClosedError(frame, None))
    return socket


REFUSALS = [
    (lambda: connected(closing("Voice 'x' not found.")), "session", "Voice 'x' not found."),
    *((lambda status=status, body=body: refusing(http_error(status, body)), f"http_{status}",
       f"Mistral refused the connection (HTTP {status}). {told}") for status, body, told in (
        (401, b'{"detail": "Invalid API Key"}', "Invalid API Key"),
        (402, b'{"message": "The key has reached its limit.", "code": 2313}',
         "The key has reached its limit."),
        (402, b"<html>", "A spending limit is reached, or no credits are left."),
        (403, b"", "Check the model ID and what the key may use."))),
    (lambda: connected(mistral(settings=[{"type": "error", "error": {"message": "No."}}])),
     None, "No."),
]


@pytest.mark.parametrize(("connect", "code", "message"), [
    *REFUSALS,
    (lambda: connected(closing("Internal server error")), None, "Internal server error"),
    (lambda: connected(closing(None)), None, "no close frame"),
    (lambda: refusing(http_error(503)), None, "503"),
], ids=["voice", "key", "limit", "credits", "model", "settings", "its own failure", "dropped",
        "down"])
def test_mistral_refusals_at_open_pause_mistral(tmp_path, connect, code, message):
    async def scenario():
        health = ProviderHealth()
        speech, _ = speaking(tmp_path, health=health)
        with patch("bratan_ai.speech_providers.connect", connect()):
            with pytest.raises((AppError, WebSocketException)) as failed:
                await speech.open()
            await speech.close()
        assert message in str(failed.value) and can_fallback(failed.value)
        assert (health.blocked("mistral") or {}).get("code") == code

    asyncio.run(scenario())


@pytest.mark.parametrize(("options", "code", "message"), [
    ({"key": ""}, "no_key", "Add a Mistral API key"),
    ({"tariff": None}, "no_tariff", "Set a price for voxtral-mini-tts-3-1"),
])
def test_mistral_without_a_key_or_tariff_pauses_mistral(tmp_path, options, code, message):
    async def scenario():
        health = ProviderHealth()
        speech, _ = speaking(tmp_path, health=health, **options)
        with pytest.raises(AppError, match=message):
            await speech.open()
        assert health.blocked("mistral")["code"] == code

    asyncio.run(scenario())


def test_a_mistral_session_ends_its_pause(tmp_path):
    async def scenario():
        health = ProviderHealth()
        health.block("mistral", "http_402", "No credits.")
        speech, _ = speaking(tmp_path, health=health)
        with patch("bratan_ai.speech_providers.connect", connected(mistral())):
            await speech.open()
            await speech.close()
        assert health.blocked("mistral") is None

    asyncio.run(scenario())


@pytest.mark.parametrize(("connect", "reason"), [
    (lambda: connected(mistral()), None), *((connect, message) for connect, _, message in REFUSALS),
], ids=["accepted", "voice", "key", "limit", "credits", "model", "settings"])
def test_check_mistral_opens_a_session_without_text(tmp_path, connect, reason):
    async def scenario():
        with patch("bratan_ai.speech_providers.connect", connect()):
            assert await voice_of(household(tmp_path)).check() == reason

    asyncio.run(scenario())


@pytest.mark.parametrize("connect", [
    lambda: refusing(OSError("unreachable")),
    lambda: connected(closing("Internal server error")),
], ids=["network", "its own failure"])
def test_an_unreachable_mistral_check_is_an_error_not_a_refusal(tmp_path, connect):
    async def scenario():
        with patch("bratan_ai.speech_providers.connect", connect()):
            with pytest.raises(AppError, match="could not be reached"):
                await voice_of(household(tmp_path)).check()

    asyncio.run(scenario())


@pytest.mark.parametrize(("zone", "host"), [
    ("America/New_York", "api.us.mistral.ai"), ("Europe/Paris", "api.mistral.ai")])
def test_mistral_lists_the_voices_of_a_key_where_it_says_the_replies(tmp_path, zone, host):
    known = {"id": "uuid", "slug": "voice_3156", "name": "Dmitri", "languages": ["ru"]}
    voice = voice_of(household(tmp_path, zone))
    with patch("bratan_ai.speech_providers.requests.get") as get:
        get.return_value.json.side_effect = [
            {"data": [known], "next_page_token": "more"},
            {"data": [{"id": "uuid", "name": "Mine"}], "next_page_token": None}]
        assert voice.voices() == [{"id": "voice_3156", "name": "Dmitri", "languages": ["ru"]},
                                  {"id": "uuid", "name": "Mine", "languages": []}]
        assert [(call.args, call.kwargs["params"]) for call in get.call_args_list] == [
            ((f"https://{host}/v2/audio/voices",), {"page_size": 100, **page})
            for page in ({}, {"page_token": "more"})]
        get.return_value.json.side_effect = [{}]
        with pytest.raises(AppError, match="could not be loaded"):
            voice.voices()


def test_mistral_says_replies_and_reminders_of_a_home_that_chose_it(tmp_path):
    async def scenario():
        app = household(tmp_path)
        voice = voice_of(app)
        assert voice.native and voice.literal and voice.blocked() is None
        text = "The washing machine has finished. " * 40
        socket, output = mistral(), AsyncMock()
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await voice.say(text, output)
        assert texts(socket) == [[text]] and sound(output) == LOUD and socket.closed
        stream = voice.stream(Mock())
        assert stream.health is app.speech_health
        assert stream.connect_timeout > voice.open_limit  # A call opens it before the text.

    asyncio.run(scenario())


@pytest.mark.parametrize(("zone", "host"), [
    ("America/Sao_Paulo", "api.us.mistral.ai"), ("Europe/Paris", "api.mistral.ai"),
    ("UTC", "api.mistral.ai")])
def test_an_american_home_has_its_replies_made_in_the_united_states(tmp_path, zone, host):
    async def scenario():
        voice, asked = voice_of(household(tmp_path, zone)), []

        async def connect(url, **options):
            asked.append(urlsplit(url).hostname)
            return mistral()

        with patch("bratan_ai.speech_providers.connect", connect):
            assert await voice.check() is None  # Where the replies will be made.
            await voice.say("Done.", AsyncMock())
        assert asked == [host, host]

    asyncio.run(scenario())


async def reply(voice, mark=None):
    """What a call does for a reply; returns the connection that said it."""
    speech, output = voice.stream(mark or Mock()), AsyncMock()
    await speech.open()
    socket = speech.socket
    await speech.speak("Готово.", output)
    await speech.finish()
    await speech.close()
    assert sound(output) == LOUD and socket.closed
    return socket


def test_a_call_has_mistral_open_ahead_of_each_reply(tmp_path):
    async def scenario():
        voice, sockets, call, first = voice_of(household(tmp_path)), [], Mock(), Mock()
        with dialed(sockets):
            voice.prepare(call)
            for number in range(3):
                await wait_for(voice.next.ahead.done)
                assert await reply(voice, first) is sockets[number]
            await wait_for(voice.next.ahead.done)
            assert len(sockets) == 4 and not sockets[3].closed
            await voice.close()
            assert sockets[3].closed
            await voice.close()
        assert all(fields.get("ahead") for _, fields in lines(call))
        opened = [fields for event, fields in lines(first) if event == "tts_context_created"]
        assert len(opened) == 3 and all(fields["ahead"] and fields["connect_ms"] < 1000
                                        for fields in opened)

    asyncio.run(scenario())


def test_a_reply_waits_for_a_connection_that_is_still_opening(tmp_path):
    async def scenario():
        voice, sockets, mark = voice_of(household(tmp_path)), [], Mock()
        slow = mistral(settings=())
        with dialed(sockets, slow):
            voice.prepare(Mock())
            await wait_for(lambda: slow.sent)
            said = asyncio.create_task(reply(voice, mark))
            await wait_for(lambda: len(sockets) == 2)  # The next reply's.
            slow.events.put_nowait(json.dumps({"type": "session.updated"}))
            assert await said is slow
            await voice.close()
        [opened] = [fields for event, fields in lines(mark) if event == "tts_context_created"]
        assert "ahead" not in opened  # Its own opening, seen to its end.

    asyncio.run(scenario())


def dying():
    socket = mistral()
    socket.dead = True
    return socket


def ended():
    socket = mistral()
    socket.ping = AsyncMock(side_effect=ConnectionClosedError(None, None))
    return socket


@pytest.mark.parametrize("trouble", [
    lambda: OSError("unreachable"), lambda: closing("Internal server error"), dying, ended,
], ids=["no network", "its own failure", "died silently", "closed since"])
def test_a_reply_opens_another_connection_if_the_one_ahead_fails(tmp_path, trouble):
    async def scenario():
        voice, sockets, bad = voice_of(household(tmp_path)), [], trouble()
        with (dialed(sockets, bad), patch("bratan_ai.speech_providers.MISTRAL_PONG_TIMEOUT", 0.05)):
            voice.prepare(Mock())
            await wait_for(voice.next.ahead.done)
            used = await reply(voice)
            await voice.close()
        assert used is not bad and used in sockets and len(sockets) == 3
        assert all(socket.closed for socket in sockets if not isinstance(socket, Exception))

    asyncio.run(scenario())


@pytest.mark.parametrize("taken", [False, True])
def test_an_opening_that_nobody_needs_any_more_is_given_up(tmp_path, taken):
    async def scenario():
        voice, sockets = voice_of(household(tmp_path)), []
        slow = [mistral(settings=()), mistral(settings=())]
        with dialed(sockets, *slow):
            voice.prepare(Mock())
            await wait_for(lambda: slow[0].sent)
            if taken:
                speech = voice.stream(Mock())
                opening = asyncio.create_task(speech.open())
                await wait_for(lambda: slow[1].sent)
                opening.cancel()
                await asyncio.gather(opening, return_exceptions=True)
                await speech.close()
            await voice.close()
        assert len(sockets) == 1 + taken and all(socket.closed for socket in sockets)
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())


def test_a_paused_mistral_is_not_opened_ahead(tmp_path):
    async def scenario():
        app, sockets = household(tmp_path), []
        voice = voice_of(app)
        app.speech_health.block("mistral", "http_402", "No credits.")
        with dialed(sockets):
            voice.prepare(Mock())
            await asyncio.sleep(0)
            assert not sockets and voice.next is None
            app.speech_health.clear("mistral")
            await reply(voice)
            await wait_for(lambda: len(sockets) == 2)  # The next one is ahead again.
            await voice.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("priced", [True, False])
def test_a_whole_call_says_its_reply_on_a_connection_opened_before_the_request(tmp_path, priced):
    """While the price is not known, its receipt waits, and what the reply cost may tell it."""
    price = price_row("mistral", "tts", "voxtral-mini-tts-3-1", "characters", "key_spending",
                      14.3, "2026-12-29")
    source = Mock(return_value=([price], {}))

    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime, sockets = app.state.runtime, []
            runtime.store.replace_speech_key("mistral", "fixture-mistral-" + "b" * 24)
            runtime.store.save_provider_prices("mistral", [price] if priced else [], "now",
                                               metadata={} if priced else {"price_status": "Soon."})
            configure(runtime, save_household_voice=1, tts_provider="mistral")
            speaker = SpeakerSocket()
            session = VoiceSession(speaker, runtime, HOUSEHOLD, household=True)
            Transcriber, _, transcribers, _ = services(["Hello."])
            with (dialed(sockets), patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                  patch.dict(RATE_SOURCES, mistral=source),
                  patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"})):
                call = asyncio.create_task(session.run())
                await speaker.event("ready")
                await wait_for(lambda: sockets and transcribers and transcribers[0].available)
                assert len(sockets) == 1
                speaker.speak()
                await speaker.event("audio_end")
                speaker.put(command="stop")
                await call
                await asyncio.gather(*runtime.costs.readings)
            assert source.call_count == (0 if priced else 1)
            [spoken] = [row for row in runtime.store.spending_history()["metered_receipts"]
                        if row[6] == "mistral"]
            assert spoken[1] == ceil(len(DEMO_REPLY) * 14.3) and spoken[8] == "key_spending"
        assert b"".join(speaker.audio) == LOUD
        assert "".join(texts(sockets[0])[0]) == DEMO_REPLY
        assert len(sockets) == 2 and all(socket.closed for socket in sockets)

    asyncio.run(scenario())
