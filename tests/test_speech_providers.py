"""External speech transport, fallback safety and shared spending accounting."""

import asyncio
import base64
import json
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

import pytest
from bratan_ai.errors import AppError
from bratan_ai.journal import Journal
from bratan_ai.options import Options
from bratan_ai.reply_speech import ReplySpeech
from bratan_ai.speech import Notice
from bratan_ai.speech_providers import (
    BLOCK_SECONDS,
    ElevenRecognition,
    ElevenTranscriber,
    InworldNativeSpeech,
    InworldSpeech,
    ProviderHealth,
    can_fallback,
    check_eleven,
    check_inworld,
    eleven_context,
    eleven_replay,
    eleven_request_timeout,
    eleven_url,
    home_languages,
    inworld_voices,
    speech_route,
)
from bratan_ai.store import SpendingTab, Store, charged_to
from bratan_ai.streaming import LiveTranscriber
from bratan_ai.voice_session import Aside, Speculation
from test_streaming import Socket, connected
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosedOK, InvalidStatus, WebSocketException
from websockets.frames import Close
from websockets.http11 import Response


class RealtimeSocket(Socket):
    async def recv(self):
        return await self.events.get()


def eleven_socket():
    def respond(event):
        if event.get("commit"):
            return [{"message_type": "committed_transcript", "text": "Привет, hello"}]
        return [{"message_type": "partial_transcript", "text": "Привет"}]
    socket = RealtimeSocket(respond)
    socket.events.put_nowait(json.dumps({"message_type": "session_started"}))
    return socket


def test_eleven_sends_a_backlog_in_one_second_chunks(tmp_path):
    """Buffered speech (a catch-up or a replay) goes in chunks of up to 1 s; live audio still
    goes 100 ms at a time."""
    async def scenario():
        socket = eleven_socket()
        stt = ElevenTranscriber(Store(tmp_path), "fixture", lambda e, **f: None,
                                model="scribe_v3_live", tariff=220_000)
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await stt.open()
            await stt.begin()
            await stt.append(bytes(80_000))  # 2.5 s
            for _ in range(5):
                await stt.append(bytes(640))  # 20 ms blocks
            assert await stt.commit() == "Привет, hello"
            stt.settle()
            await stt.close()
        sizes = [len(base64.b64decode(event["audio_base_64"])) for event in socket.sent]
        assert sizes[:4] == [32_000, 32_000, 16_000, 3_200]
        assert socket.sent[-1]["commit"]

    asyncio.run(scenario())


@pytest.mark.parametrize("languages, context", [
    (["ru", "en"], "русский, English"), (["ru", "en", "uk"], "русский, English, українська"),
    (["pt-br", "xx", "en", "pt-pt"], "português, English"),
    (["de", "en", "es", "fr", "it"], "Deutsch, English, español, français, italiano"),
    (["de", "en", "es", "fr", "it", "pl"], ""),  # Polish would not fit.
    ([], ""), (["ru"], ""), (["en-us", "en-gb"], ""), (["ru", "xx"], ""),
])
def test_eleven_context_names_all_the_homes_languages_or_none(languages, context):
    assert eleven_context(languages) == context


@pytest.mark.parametrize("languages, names", [
    (["ru", "en"], {"ru": "Russian", "en": "English"}), ([], {}),
    (["pt-br", "xx", "zh-hant"], {"pt": "Portuguese", "zh": "Chinese"}),  # Labels have no region.
])
def test_the_agent_reads_the_english_names_of_the_homes_languages(languages, names):
    assert home_languages(languages) == names


@pytest.mark.parametrize("languages, asks", [
    (["en"], True), ({"en": "English"}, True), ([], False), ({}, False)])
def test_eleven_labels_languages_only_for_a_home_that_set_them(languages, asks):
    query = parse_qs(urlsplit(eleven_url("scribe_v3_live", languages)).query)
    assert query["multilang_mode"] == ["true"]
    for option in ("include_timestamps", "include_language_detection"):
        assert query.get(option) == (["true"] if asks else None)


def label(code):
    """ElevenLabs sends a transcript again with its words' times and its language."""
    return {"message_type": "committed_transcript_with_timestamps", "text": "Hi", "words": [],
            "language_code": code}


HEARD = {"message_type": "committed_transcript", "text": " Hi "}


@pytest.mark.parametrize("languages, answers, language, logged", [
    (["ru", "en"], [HEARD, label("en")], "English", ["en"]),
    (["ru", "en"], [HEARD, label("uk")], None, ["uk"]),  # Not spoken at home.
    (["ru", "en"], [HEARD, label(None)], None, [None]),
    (["ru", "en"], [HEARD, label(["en"])], None, [None]),
    (["ru", "en"], [label("en"), HEARD], None, [None]),  # Nobody knows whose label this is.
    (["ru", "en"], [HEARD], None, [None]),  # It is late.
    (["ru", "en"], [label("en"), {**HEARD, "text": " "}], None, []),  # No words, no language.
    ([], [HEARD, label("en")], None, []),
], ids=["home", "other", "none", "malformed", "early", "late", "wordless", "unset"])
def test_a_transcript_tells_which_home_language_was_heard(
        tmp_path, languages, answers, language, logged):
    async def scenario():
        socket = RealtimeSocket(lambda event: answers if event["commit"] else [])
        socket.events.put_nowait(json.dumps({"message_type": "session_started"}))
        [text] = [answer["text"].strip() for answer in answers
                  if answer["message_type"] == "committed_transcript"]
        marks = []
        stt = ElevenTranscriber(Store(tmp_path), "fixture", lambda e, **f: marks.append((e, f)),
                                model="scribe_v3_live", tariff=220_000,
                                languages=home_languages(languages))
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await stt.open()
            for _ in range(2):  # The second request on the stream like the first.
                await stt.begin()
                await stt.append(bytes(3200))
                transcript = await stt.commit()
                assert transcript == text and transcript.language == language
            await stt.close()
        assert [f["code"] for e, f in marks if e == "stt_language"] == logged * 2

    asyncio.run(scenario())


def test_a_late_language_label_is_not_taken_for_the_next_request(tmp_path):
    async def scenario():
        answers = [[HEARD], [HEARD, label("en")]]
        socket = RealtimeSocket(lambda event: answers.pop(0) if event["commit"] else [])
        socket.events.put_nowait(json.dumps({"message_type": "session_started"}))
        stt = ElevenTranscriber(Store(tmp_path), "fixture", lambda e, **f: None,
                                model="scribe_v3_live", tariff=220_000,
                                languages=home_languages(["ru", "en"]))
        with (patch("bratan_ai.speech_providers.connect", connected(socket)),
              patch("bratan_ai.speech_providers.ELEVEN_LABEL_TIMEOUT", 0.01)):
            await stt.open()
            await stt.begin()
            await stt.append(bytes(3200))
            assert (await stt.commit()).language is None
            socket.events.put_nowait(json.dumps(label("ru")))
        with (patch("bratan_ai.speech_providers.connect", connected(socket)),
              patch("bratan_ai.speech_providers.ELEVEN_LABEL_TIMEOUT", 20)):
            await stt.begin()
            await stt.append(bytes(3200))
            assert (await stt.commit()).language == "English"
            assert stt.available
            await stt.close()

    asyncio.run(scenario())


def test_eleven_context_goes_with_the_first_audio_only(tmp_path):
    async def scenario():
        for context in ("українська, 中文", ""):
            socket = eleven_socket()
            stt = ElevenTranscriber(Store(tmp_path), "fixture", lambda e, **f: None,
                                    model="scribe_v3_live", tariff=220_000, context=context)
            with patch("bratan_ai.speech_providers.connect", connected(socket)):
                await stt.open()
                for _ in range(2):
                    await stt.begin()
                    await stt.append(bytes(6400))
                    await stt.commit()
                    stt.settle()
                await stt.close()
            assert [event.get("previous_text") for event in socket.sent] == [
                context or None, *[None] * (len(socket.sent) - 1)]

    asyncio.run(scenario())


def test_eleven_manual_commits_usage_and_cancelled_buffer(tmp_path):
    async def scenario():
        store = Store(tmp_path)
        socket = eleven_socket()
        marks = []
        stt = ElevenTranscriber(store, "fixture", lambda e, **f: marks.append((e, f)),
                                model="scribe_v3_live", tariff=220_000)
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await stt.open()
            assert stt.available
            for _ in range(2):
                await stt.begin()
                await stt.append(bytes(6400))
                await stt.append(bytes(640))
                assert await stt.commit() == "Привет, hello"
                stt.settle()
            assert store.usage()["daily"] == 28  # 220ms, ceil(13.44μ$), twice.
            assert len([e for e, _ in marks if e == "stt_live_result"]) == 2
            assert all("text" not in f for _, f in marks)
            assert socket.sent[-1]["commit"]
            assert len(base64.b64decode(socket.sent[-1]["audio_base_64"])) == 640
            await stt.begin()
            await stt.append(bytes(3200))
            await stt.begin()  # No clear-buffer protocol: do not reuse an abandoned buffer.
            assert not stt.available
            assert stt.failure == "uncommitted_audio"
            await stt.close()

    asyncio.run(scenario())


def inworld_socket():
    def respond(event):
        context = event["contextId"]
        if "create" in event:
            return [{"result": {"contextId": context, "contextCreated": {}}}]
        if "flushContext" in event:
            return [
                {"result": {"contextId": context, "audioChunk": {
                    "audioContent": base64.b64encode(b"ab" * 240).decode(),
                    "usage": {"processedCharactersCount": 7}}}},
                {"result": {"contextId": context, "audioChunk": {
                    "audioContent": base64.b64encode(b"ab" * 240).decode(),
                    "usage": {"processedCharactersCount": 0}}}},
                {"result": {"contextId": context, "flushCompleted": {}}},
            ]
        if "closeContext" in event:
            return [{"result": {"contextId": context, "contextClosed": {}}}]
        return []
    return RealtimeSocket(respond)


def test_inworld_flushes_and_shared_thread_budget(tmp_path):
    async def scenario():
        store = Store(tmp_path)
        journal = Journal(store)
        thread = journal.create("reader")["id"]
        socket = inworld_socket()
        marks, audio = [], []
        async def emit(pcm):
            audio.append(pcm)
        speech = InworldSpeech(store, "fixture", lambda e, **f: marks.append((e, f)),
                               model="inworld-tts-2", voice="Lev", tariff=20_000_000,
                               max_seconds=10)
        async with charged_to(SpendingTab(thread)):
            with patch("bratan_ai.speech_providers.connect", connected(socket)):
                await speech.open()
                await speech.speak("Привет", emit)
                await speech.speak("Hello!", emit)
                await speech.finish()
                await speech.close()
            stt = store.reserve(billing="transcription-reserved")
            store.settle_external(stt, "elevenlabs", "scribe_v3_live", {"seconds": 1}, 62,
                                  billing="transcription-estimate")
        assert len(audio) == 4
        assert [list(e)[1] for e in socket.sent] == [
            "create", "sendText", "flushContext", "sendText", "flushContext", "closeContext",
        ]
        assert store.usage()["daily"] == store.usage()["monthly"] == 342
        assert store.usage()["unsettled"] == 0
        assert store.spending_history()["daily_breakdown"] == {
            "speech_reported": 280, "transcription_estimated": 62,
        }
        info = journal.list("reader")[0]
        assert info["spending_models"] == {
            "inworld/inworld-tts-2": 280, "elevenlabs/scribe_v3_live": 62,
        }
        store.save_settings(daily=341, monthly=100_000)
        with pytest.raises(AppError) as blocked:
            store.reserve()
        assert not can_fallback(blocked.value)
        assert store.prices()["unpriced"] == 0
    asyncio.run(scenario())


def test_external_credentials_stay_separate_and_encrypted(tmp_path):
    store = Store(tmp_path)
    # Distinct fake credentials; never print or include a real key.
    eleven = "fixture-elevenlabs-" + "a" * 24
    inworld = "fixture-inworld-" + "b" * 24
    store.replace_speech_key("elevenlabs", eleven)
    store.replace_speech_key("inworld", inworld)
    assert store.speech_key("elevenlabs") == eleven
    assert store.speech_key("inworld") == inworld
    for provider, key in (("elevenlabs", eleven), ("inworld", inworld)):
        assert store.has_speech_key(provider)
        assert key.encode() not in (tmp_path / f"{provider}.enc").read_bytes()
    store.clear_speech_key("elevenlabs")
    assert not store.has_speech_key("elevenlabs")
    assert store.speech_key("inworld") == inworld


def native_socket(*, close_tail=True):
    pcm = base64.b64encode(b"\x01\x02" * 240).decode()
    fragments = []

    def respond(event):
        context = event["contextId"]

        def result(**fields):
            return {"result": {"contextId": context, **fields}}

        if "create" in event:
            return [result(contextCreated={})]
        if "sendText" in event:
            fragments.append(event["sendText"]["text"])
            if len(fragments) == 2:
                return [result(audioChunk={"audioContent": pcm,
                                          "usage": {"processedCharactersCount": 8}}),
                        result(flushCompleted={})]
        if "closeContext" in event and close_tail:
            return [result(audioChunk={"audioContent": pcm,
                                      "usage": {"processedCharactersCount": 4}}),
                    result(flushCompleted={}), result(contextClosed={})]
        if "cancelContext" in event:
            return [result(audioChunk={"audioContent": pcm,
                                      "usage": {"processedCharactersCount": 2}}),
                    result(contextClosed={})]
        return []

    return RealtimeSocket(respond)


def test_native_streams_fragments_before_finish_and_bills_once(tmp_path):
    async def scenario():
        store = Store(tmp_path)
        socket = native_socket()
        speech = InworldNativeSpeech(store, "fixture", model="inworld-tts-2",
                                     voice="Lev", tariff=20_000_000, max_seconds=10)
        output = AsyncMock()
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            await speech.speak("Привет. ", output)
            await speech.speak("Да! ", output)
            await asyncio.sleep(0)
            assert output.await_count == 1
            assert store.usage()["unsettled"] == 1
            assert store.usage()["daily"] == 10_000
            await speech.finish()
            await speech.close()
            await speech.close()
        assert output.await_count == 2
        assert socket.sent[0]["create"]["autoModeStrategy"] == "SENTENCE_BOUNDARY"
        assert [list(e)[1] for e in socket.sent] == [
            "create", "sendText", "sendText", "closeContext"]
        assert [e["sendText"]["text"] for e in socket.sent if "sendText" in e] == [
            "Привет. ", "Да! "]
        assert store.usage()["daily"] == 12 * 20
        assert store.usage()["unsettled"] == 0
        assert store.spending_history()["daily_breakdown"] == {"speech_reported": 240}

    asyncio.run(scenario())


def test_native_cancel_after_close_discards_late_pcm_and_settles(tmp_path):
    async def scenario():
        store = Store(tmp_path)
        socket = native_socket(close_tail=False)
        output = AsyncMock()
        speech = InworldNativeSpeech(store, "fixture", model="inworld-tts-2",
                                     voice="Lev", tariff=20_000_000, max_seconds=10)
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            await speech.speak("Привет, незавершённый ответ", output)
            task = asyncio.create_task(speech.finish())
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await speech.close()
        assert [list(e)[1] for e in socket.sent] == [
            "create", "sendText", "closeContext", "cancelContext"]
        assert speech.context_closed
        output.assert_not_awaited()
        assert store.usage()["daily"] == len("Привет, незавершённый ответ") * 20
        assert store.usage()["unsettled"] == 0
        assert "speech_estimated" in store.spending_history()["daily_breakdown"]

    asyncio.run(scenario())


def test_native_grows_hold_before_transmission_and_does_not_exceed_cap(tmp_path):
    async def scenario():
        store = Store(tmp_path)
        store.save_settings(daily=10_500)
        socket = native_socket()
        speech = InworldNativeSpeech(store, "fixture", model="inworld-tts-2",
                                     voice="Lev", tariff=20_000_000, max_seconds=10)
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            await speech.speak("x" * 500, AsyncMock())
            await speech.speak("x" * 20, AsyncMock())
            assert store.usage()["unsettled"] == 1
            assert store.usage()["daily"] == 10_400
            with pytest.raises(AppError) as blocked:
                await speech.speak("x" * 10, AsyncMock())
            assert not can_fallback(blocked.value)
            assert len([e for e in socket.sent if "sendText" in e]) == 2
            await speech.close()
        assert store.usage()["daily"] == 10_400
        assert store.usage()["unsettled"] == 0

    asyncio.run(scenario())


def test_native_async_failure_wakes_waiting_consumer(tmp_path):
    async def scenario():
        store = Store(tmp_path)

        def respond(event):
            if "create" in event:
                return [{"result": {"contextCreated": {}}}]
            if "sendText" in event:
                return [{"result": {"status": {"code": 3}}}]
            return []

        socket = RealtimeSocket(respond)
        speech = InworldNativeSpeech(store, "fixture", model="inworld-tts-2",
                                     voice="Lev", tariff=20_000_000, max_seconds=10)
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            await speech.speak("Привет", AsyncMock())
            with pytest.raises(AppError):
                await asyncio.wait_for(speech.next_segment(asyncio.Queue()), 1)
            await speech.close()
        assert store.usage()["unsettled"] == 0

    asyncio.run(scenario())


def call_with(native, stream, openai, **options):
    """A call whose voice and OpenAI fallback open these streams."""
    def voice(provider, stream, native, **options):
        def opened(mark, **_):
            stream.mark = mark
            return stream

        return SimpleNamespace(**{
            "provider": provider, "model": "fixture", "native": native, "literal": native,
            "fallback": True, "open_limit": 1, "blocked": lambda: None, "stream": opened,
            **options})

    return SimpleNamespace(
        household=False, options=SimpleNamespace(reply_speech_seconds=10),
        voice=voice("inworld", stream, native, **options),
        backup_voice=voice("openai", openai, False) if options.get("fallback", True) else None)


def reply_speech(native, stream=None, fallback=None):
    """A reply's speech over open connections."""
    async def next_segment(queue):
        return await queue.get()

    stream = stream or SimpleNamespace(speak=AsyncMock(), finish=AsyncMock())
    stream.open, stream.close, stream.next_segment = AsyncMock(), AsyncMock(), next_segment
    return ReplySpeech(call_with(native, stream, fallback), Mock())


class Voiced:
    """A speech connection that opens after some seconds, or fails then."""

    def __init__(self, opens=0, error=None):
        self.opens, self.error, self.said, self.closed = opens, error, [], False

    async def open(self):
        self.mark("tts_connect_start")
        await asyncio.sleep(self.opens)
        if self.error:
            raise self.error

    async def speak(self, script, emit):
        self.said.append(script)
        await emit(b"ab")

    async def finish(self):
        pass

    async def close(self):
        self.closed = True


FAILED = AppError("failed", 502)
NOTICE = Notice("The request timed out.", "Привет")


@pytest.mark.parametrize(("parts", "stream", "said"), [
    (["Да, ", "свет ", "выключен."], {"finish": AsyncMock(side_effect=FAILED)},
     ["Да, свет выключен."]),  # Every fragment, in sentences again.
    (["Да, свет ", NOTICE], {"speak": AsyncMock(side_effect=FAILED)}, ["Да, свет", NOTICE]),
    (["Да, свет ", NOTICE], {}, [NOTICE]),  # Inworld would say it in the wrong language.
], ids=["the end fails", "the start fails", "a notice"])
def test_openai_says_what_a_native_provider_left_unsaid(parts, stream, said):
    async def scenario():
        openai = Voiced()
        speech = reply_speech(True, SimpleNamespace(
            **{"speak": AsyncMock(), "finish": AsyncMock(), **stream}), openai)
        speech.start()
        for part in parts:
            speech.add(part)
        speech.end()
        await speech.task
        assert openai.said == said and speech.voice.provider == "openai"

    asyncio.run(scenario())


@pytest.mark.parametrize(("provider", "model", "flag", "expected"), [
    ("inworld", "inworld-tts-2", True, True),
    ("inworld", "inworld-tts-2-flash", True, True),
    ("inworld", "inworld-tts-2", False, False),
    ("inworld", "unknown-model", True, False),
    ("openai", "inworld-tts-2", True, False),
])
def test_native_capability_is_provider_and_model_scoped(tmp_path, provider, model, flag, expected):
    app = SimpleNamespace(store=Store(tmp_path), options=Options(),
                          speech_health=ProviderHealth())
    app.store.save_settings(tts_provider=provider, inworld_tts_model=model,
                            inworld_native_streaming=int(flag))
    assert speech_route("tts", app, app.store.settings()).native is expected


def said_of(native, answer, **turn):
    """What the speech is given to say of a committed turn that the agent answers so."""
    async def scenario():
        spec = Speculation.__new__(Speculation)
        spec.speeches = [reply_speech(native)]
        spec.said, spec.aside = [], Aside(spec)
        spec.prepared = asyncio.Event()
        spec.answering = asyncio.Event()
        spec.mark = Mock()
        spec.turn = SimpleNamespace(**{
            "notice": False, "text": "fixture", "complete": True, "committed": True,
            "work": SimpleNamespace(answer_source="model"), **turn})
        consumed = []

        async def speak(segments, after):
            while (part := await segments.get()) is not None:
                consumed.append(part)

        spec.session = SimpleNamespace(call_id="fixture", answer=partial(answer, consumed))
        spec.speech.speak = speak
        await spec.answer()
        return consumed

    return asyncio.run(scenario())


@pytest.mark.parametrize("native", [True, False])
def test_streamed_answer_routes_filtered_text_with_or_without_chunker(native):
    async def answer(consumed, turn, on_delta, pause):
        await on_delta("Да. ")
        await asyncio.sleep(0)
        assert consumed == (["Да. "] if native else [])
        await on_delta("Свет выключен.")

    assert said_of(native, answer, result="Да. Свет выключен.") == (
        ["Да. ", "Свет ", "выключен."] if native else ["Да. Свет выключен."])


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("notice", [True, False])
def test_an_error_after_the_first_words_is_said_after_them(native, notice):
    async def answer(consumed, turn, on_delta, pause):
        await on_delta("Да. ")

    result = "It stopped."
    said = said_of(native, answer, result=result, notice=notice)
    assert said == ["Да. " if native else "Да.", " " * native + result]
    assert isinstance(said[-1], Notice) == notice


@pytest.mark.parametrize(("error", "said"), [
    (RuntimeError("private"), "The backend request failed. Check its debug trace."),
    (asyncio.CancelledError(), "It was stopped.")])
def test_an_answer_that_crashes_or_is_stopped_is_still_said(caplog, error, said):
    async def answer(consumed, turn, on_delta, pause):
        raise error

    assert said_of(False, answer, result="It was stopped.", notice=True) == [said]
    assert ("agent crashed" in caplog.text) == isinstance(error, RuntimeError)


def refusing(error):
    async def connect(*args, **kwargs):
        raise error
    return connect


def greeting(event):
    """A socket whose server first sends this event."""
    socket = RealtimeSocket()
    socket.events.put_nowait(json.dumps(event))
    return socket


def http_error(status, body=b""):
    return InvalidStatus(Response(status, "Refused", Headers(), body))


def test_provider_health_pauses_a_provider_until_it_expires_or_is_cleared():
    health = ProviderHealth()
    with patch("bratan_ai.speech_providers.time") as clock:
        clock.time.return_value = 1_000.0
        health.block("inworld", "not_found", "Unknown voice:\n  Lev2 not found!")
        assert health.blocked("inworld")["message"] == "Unknown voice: Lev2 not found!"
        assert health.blocked("elevenlabs") is None
        clock.time.return_value = 1_000.0 + BLOCK_SECONDS - 1
        assert health.view()["inworld"]["code"] == "not_found"
        clock.time.return_value = 1_000.0 + BLOCK_SECONDS
        assert health.blocked("inworld") is None and health.view() == {}
    health.block("elevenlabs", "auth_error", "You must be authenticated.")
    health.clear("elevenlabs")
    assert health.view() == {}


@pytest.mark.parametrize(("connect", "code"), [
    (lambda: refusing(http_error(401)), "http_401"),
    (lambda: refusing(http_error(402)), "http_402"),
    (lambda: connected(greeting({"message_type": "auth_error",
                                 "error": "You must be authenticated to use this endpoint."})),
     "auth_error"),
    (lambda: connected(greeting({"message_type": "invalid_request",
                                 "error": "The model_id 'scribe_v9' is invalid."})),
     "invalid_request"),
    (lambda: connected(greeting({"message_type": "rate_limited"})), None),
    (lambda: refusing(http_error(503)), None),
    (lambda: refusing(OSError("unreachable")), None),
], ids=["http_401", "http_402", "auth_error", "invalid_request", "rate_limited", "http_503",
        "network"])
def test_eleven_key_and_model_refusals_pause_elevenlabs(tmp_path, connect, code):
    """Only errors that recur on every request pause the provider; outages do not."""
    async def scenario():
        health = ProviderHealth()
        marks = []
        stt = ElevenTranscriber(Store(tmp_path), "fixture", lambda e, **f: marks.append((e, f)),
                                model="scribe_v3_live", tariff=220_000, health=health)
        with patch("bratan_ai.speech_providers.connect", connect()):
            await stt.open()
        await stt.close()
        assert not stt.available and stt.failure.startswith("connect:")
        assert (health.blocked("elevenlabs") or {}).get("code") == code
        assert all("error" not in fields or fields["error"] != fields.get("message")
                   for _, fields in marks)

    asyncio.run(scenario())


@pytest.mark.parametrize(("key", "model", "code"), [
    ("", "scribe_v3_live", "no_key"), ("fixture", "scribe_unpriced", "no_tariff"),
])
def test_eleven_without_a_key_or_tariff_pauses_elevenlabs(tmp_path, key, model, code):
    async def scenario():
        health = ProviderHealth()
        store = Store(tmp_path)
        store.manual_price("elevenlabs", "stt", "scribe_v3_live", 220_000)
        stt = ElevenTranscriber(store, key, lambda e, **f: None, model=model, health=health)
        await stt.open()
        assert not stt.available
        assert health.blocked("elevenlabs")["code"] == code

    asyncio.run(scenario())


def test_eleven_hears_while_its_price_is_still_to_be_read(tmp_path):
    async def scenario():
        store = Store(tmp_path)
        store.save_provider_prices("elevenlabs", [], "2026-12-29T15:00:00+00:00")
        stt = ElevenTranscriber(store, "fixture", lambda e, **f: None, model="scribe_new")
        with patch("bratan_ai.speech_providers.connect", connected(eleven_socket())):
            await stt.open()
        assert stt.available
        await stt.close()

    asyncio.run(scenario())


def test_eleven_session_start_clears_a_pause_and_account_errors_pause_it_again(tmp_path):
    async def scenario():
        health = ProviderHealth()
        health.block("elevenlabs", "auth_error", "You must be authenticated.")
        sockets = [eleven_socket(), eleven_socket()]
        stts = []
        for socket in sockets:
            stt = ElevenTranscriber(Store(tmp_path), "fixture", lambda e, **f: None,
                                    model="scribe_v3_live", tariff=220_000, health=health)
            with patch("bratan_ai.speech_providers.connect", connected(socket)):
                await stt.open()
            assert stt.available and health.blocked("elevenlabs") is None
            stts.append(stt)
        sockets[0].events.put_nowait(json.dumps({"message_type": "commit_throttled",
                                                 "error": "Commit too short."}))
        await asyncio.wait_for(stts[0].reader, 1)
        assert stts[0].failure == "commit_throttled" and health.blocked("elevenlabs") is None
        sockets[1].events.put_nowait(json.dumps({"message_type": "quota_exceeded",
                                                 "error": "Quota exceeded."}))
        await asyncio.wait_for(stts[1].reader, 1)
        assert health.blocked("elevenlabs")["code"] == "quota_exceeded"
        for stt in stts:
            await stt.close()

    asyncio.run(scenario())


def test_eleven_commit_waits_longer_after_a_backlog(tmp_path):
    assert eleven_request_timeout(0) == 1.5
    assert eleven_request_timeout(10) == 3.0
    assert eleven_request_timeout(10, connecting=True) == 4.5

    async def scenario():
        stt = ElevenTranscriber(Store(tmp_path), "fixture", lambda e, **f: None,
                                model="scribe_v3_live", tariff=220_000)
        with patch("bratan_ai.speech_providers.connect", connected(eleven_socket())):
            await stt.open()
            await stt.begin()
            await stt.append(bytes(640))  # Live audio adds nothing.
            assert stt.commit_timeout() == 1.5
            await stt.append(bytes(80_000))  # 2.5 s caught up at once
            assert stt.commit_timeout() == pytest.approx(1.5 + 0.15 * 2.5)
            assert await stt.commit() == "Привет, hello"
            await stt.begin()  # The next request starts without one.
            assert stt.available and stt.commit_timeout() == 1.5
            await stt.close()

    asyncio.run(scenario())


class ClosingSocket(RealtimeSocket):
    """Inworld's answer to an invalid key: the connection opens, then closes normally."""

    def __init__(self, code):
        super().__init__()
        self.code = code

    async def send(self, raw):
        raise ConnectionClosedOK(Close(self.code, ""), Close(self.code, ""), True)


def inworld_refusal(code, message):
    def respond(event):
        if "create" in event:
            return [{"result": {"status": {"code": code, "message": message}}}]
        return []
    return RealtimeSocket(respond)


@pytest.mark.parametrize("native", [False, True], ids=["manual", "native"])
@pytest.mark.parametrize(("connect", "code", "message"), [
    (lambda: connected(inworld_refusal(5, "Unknown voice: Lev2 not found!")), "not_found",
     "Unknown voice: Lev2 not found!"),
    (lambda: connected(inworld_refusal(3, "model_id: inworld-tts-9 is not supported.")),
     "invalid_argument", "model_id: inworld-tts-9 is not supported."),
    (lambda: connected(ClosingSocket(1000)), "closed", "Check the API key"),
    (lambda: connected(ClosingSocket(1001)), None, None),
    (lambda: connected(inworld_refusal(14, "Unavailable.")), None, None),
    (lambda: connected(scripted(create=[{}])), None, "did not create"),
    (lambda: connected(scripted(create=[{"contextId": "other"}])), None, "unexpected context"),
    (lambda: refusing(http_error(401)), "http_401", "HTTP 401"),
    (lambda: refusing(http_error(402)), "http_402", "no credits are left"),
    (lambda: refusing(http_error(503)), None, None),
], ids=["voice", "model", "key", "going_away", "unavailable", "no_context", "other_context",
        "refused", "no money", "down"])
def test_inworld_refusals_at_open_pause_inworld(tmp_path, native, connect, code, message):
    async def scenario():
        health = ProviderHealth()
        adapter = InworldNativeSpeech if native else InworldSpeech
        speech = adapter(Store(tmp_path), "fixture", model="inworld-tts-2", voice="Lev2",
                         tariff=20_000_000, max_seconds=10, health=health)
        with patch("bratan_ai.speech_providers.connect", connect()):
            with pytest.raises((AppError, WebSocketException)) as failed:
                await speech.open()
            await speech.close()
        assert can_fallback(failed.value)
        assert (health.blocked("inworld") or {}).get("code") == code
        if message:
            assert message in str(failed.value)

    asyncio.run(scenario())


def test_inworld_pauses_only_for_refusals_before_its_context_exists(tmp_path):
    async def scenario():
        health = ProviderHealth()
        health.block("inworld", "not_found", "Unknown voice")
        replies = iter([[], [{"result": {"status": {"code": 3, "message": "Text too long."}}}]])

        def respond(event):
            if "create" in event:
                return [{"result": {"contextId": event["contextId"], "contextCreated": {}}}]
            return next(replies) if "flushContext" in event else []

        speech = InworldSpeech(Store(tmp_path), "fixture", model="inworld-tts-2", voice="Lev",
                               tariff=20_000_000, max_seconds=10, health=health)
        with patch("bratan_ai.speech_providers.connect", connected(RealtimeSocket(respond))):
            await speech.open()
            assert health.blocked("inworld") is None  # Its context was created.
            next(replies)
            with pytest.raises(AppError):
                await speech.speak("Привет", AsyncMock())
            await speech.close()
        assert health.blocked("inworld") is None

    asyncio.run(scenario())


@pytest.mark.parametrize(("model", "code"), [("inworld-unpriced", "no_tariff"),
                                             ("inworld-tts-2", "no_key")])
def test_inworld_without_a_tariff_or_key_pauses_inworld(tmp_path, model, code):
    async def scenario():
        health = ProviderHealth()
        store = Store(tmp_path)
        store.manual_price("inworld", "tts", "inworld-tts-2", 20_000_000)
        speech = InworldSpeech(store, "" if code == "no_key" else "fixture", model=model,
                               voice="Lev", max_seconds=10, health=health)
        with pytest.raises(AppError):
            await speech.open()
        assert health.blocked("inworld")["code"] == code

    asyncio.run(scenario())


def test_inworld_says_bracketed_words_and_skips_text_it_cannot_say(tmp_path):
    """Inworld drops words in square brackets (steering tags) and returns no audio for text
    without a letter or digit (Dec 22)."""
    async def scenario():
        socket = inworld_socket()
        speech = InworldSpeech(Store(tmp_path), "fixture", model="inworld-tts-2", voice="Lev",
                               tariff=20_000_000, max_seconds=10)
        output = AsyncMock()
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            assert await speech.speak("👍", output) == 0
            assert await speech.speak("Свет [в гостиной] выключен.", output) > 0
            assert await speech.speak("…", output) == 0
            await speech.finish()
            await speech.close()
        assert [e["sendText"]["text"] for e in socket.sent if "sendText" in e] == [
            "Свет (в гостиной) выключен. "]

    asyncio.run(scenario())


@pytest.mark.parametrize("native", [False, True], ids=["manual", "native"])
def test_a_reply_inworld_cannot_say_goes_to_the_fallback(tmp_path, native):
    async def scenario():
        socket = native_socket() if native else inworld_socket()
        adapter = InworldNativeSpeech if native else InworldSpeech
        speech = adapter(Store(tmp_path), "fixture", model="inworld-tts-2", voice="Lev",
                         tariff=20_000_000, max_seconds=10)
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            await speech.speak("👍", AsyncMock())
            with pytest.raises(AppError) as unspeakable:
                await speech.finish()
            await speech.close()
        assert unspeakable.value.code == "unspeakable" and can_fallback(unspeakable.value)
        assert [list(e)[1] for e in socket.sent] == ["create"]

    asyncio.run(scenario())


def test_native_holds_a_start_it_cannot_say_until_its_first_word(tmp_path):
    async def scenario():
        socket = native_socket()
        speech = InworldNativeSpeech(Store(tmp_path), "fixture", model="inworld-tts-2",
                                     voice="Lev", tariff=20_000_000, max_seconds=10)
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            await speech.speak("— ", AsyncMock())
            assert [list(e)[1] for e in socket.sent] == ["create"]
            await speech.speak("[Да]. ", AsyncMock())
            await speech.speak("Свет выключен.", AsyncMock())
            await speech.finish()
            await speech.close()
        assert [e["sendText"]["text"] for e in socket.sent if "sendText" in e] == [
            "— (Да). ", "Свет выключен."]

    asyncio.run(scenario())


def checked(socket=None, error=None):
    """connect() used as a context manager, as the settings checks use it."""
    @asynccontextmanager
    async def connect(*args, **kwargs):
        if error is not None:
            raise error
        yield socket
    return connect


@pytest.mark.parametrize(("connect", "reason"), [
    (lambda: checked(inworld_socket()), None),
    (lambda: checked(inworld_refusal(5, "Unknown voice: Lev2 not found!")),
     "Unknown voice: Lev2 not found!"),
    (lambda: checked(ClosingSocket(1000)), "Inworld closed the connection. Check the API key."),
    (lambda: checked(error=http_error(401)), "HTTP 401"),
], ids=["accepted", "voice", "key", "http"])
def test_check_inworld_creates_a_context_without_text(connect, reason):
    async def scenario():
        with patch("bratan_ai.speech_providers.connect", connect()):
            assert await check_inworld("fixture", "inworld-tts-2", "Lev2") == reason

    asyncio.run(scenario())


@pytest.mark.parametrize(("connect", "reason"), [
    (lambda: checked(eleven_socket()), None),
    (lambda: checked(greeting({"message_type": "invalid_request",
                               "error": "The model_id 'scribe_v9' is invalid."})),
     "The model_id 'scribe_v9' is invalid."),
    (lambda: checked(error=http_error(403)), "HTTP 403"),
], ids=["accepted", "model", "http"])
def test_check_eleven_starts_a_session_without_audio(connect, reason):
    async def scenario():
        with patch("bratan_ai.speech_providers.connect", connect()):
            assert await check_eleven("fixture", "scribe_v9", ["en"]) == reason

    asyncio.run(scenario())


@pytest.mark.parametrize(("check", "connect"), [
    (lambda: check_eleven("fixture", "scribe_v3_live", []), checked(error=OSError("unreachable"))),
    (lambda: check_inworld("fixture", "inworld-tts-2", "Lev"),
     checked(error=OSError("unreachable"))),
    (lambda: check_inworld("fixture", "inworld-tts-2", "Lev"), checked(ClosingSocket(1001))),
], ids=["elevenlabs", "inworld", "inworld going away"])
def test_an_unreachable_provider_check_is_an_error_not_a_refusal(check, connect):
    async def scenario():
        with patch("bratan_ai.speech_providers.connect", connect):
            with pytest.raises(AppError, match="could not be reached"):
                await check()

    asyncio.run(scenario())


@pytest.mark.parametrize("bounded", [True, False])
def test_an_eleven_commit_beyond_its_timeout_is_used_only_without_a_ceiling(tmp_path, bounded):
    """With an upload beside it, a request has no ceiling of its own: a late transcript still
    counts. With one, the transcript that comes after it is logged as unused."""
    async def scenario():
        socket = RealtimeSocket(lambda event: [])
        socket.events.put_nowait(json.dumps({"message_type": "session_started"}))
        marks = []
        stt = ElevenTranscriber(Store(tmp_path), "fixture", lambda e, **f: marks.append((e, f)),
                                model="scribe_v3_live", tariff=220_000)
        with (patch("bratan_ai.speech_providers.connect", connected(socket)),
              patch("bratan_ai.speech_providers.ELEVEN_COMMIT_TIMEOUT", 0.05)):
            await stt.open()
            await stt.begin()
            await stt.append(bytes(3200))
            loop = asyncio.get_running_loop()
            loop.call_later(0.15, socket.events.put_nowait, json.dumps(
                {"message_type": "committed_transcript", "text": "Привет"}))
            if bounded:
                with pytest.raises(AppError):
                    await stt.commit()
                await asyncio.sleep(0.2)
                result = None
            else:
                result = await stt.commit(bounded=False)
            await stt.close()
        return result, marks

    result, marks = asyncio.run(scenario())
    late = [fields for event, fields in marks if event == "stt_late_result"]
    if bounded:
        assert result is None and late[0]["used"] is False
        assert late[0]["given_up"] == "commit_timeout" and late[0]["chars"] == 6
        assert not any(event == "stt_live_result" for event, _ in marks)
    else:
        assert result == "Привет" and not late


def eleven(store, mark=lambda event, **fields: None):
    return ElevenTranscriber(store, "fixture", mark, model="scribe_v3_live", tariff=220_000)


@pytest.mark.parametrize(("event", "failure"), [
    ('{"message_type": "committed_transcript", "text": null}', "invalid_transcript"),
    ('{"message_type": "committed_transcript", "text": "Unasked"}', "unexpected_commit"),
    ("{", "read:JSONDecodeError"), ("[]", "read:AttributeError"), (None, "closed")])
def test_an_eleven_stream_that_breaks_hears_no_more(tmp_path, event, failure):
    async def scenario():
        socket, stt = greeting({"message_type": "session_started"}), eleven(Store(tmp_path))
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await stt.open()
            await stt.begin()
            socket.events.put_nowait(event)
            await stt.reader
            await stt.append(bytes(6400))
            with pytest.raises(AppError, match="unavailable"):
                await stt.commit()
            await stt.close()
        assert stt.failure == failure and not socket.sent

    asyncio.run(scenario())


@pytest.mark.parametrize("transcriber", [
    eleven, lambda store: LiveTranscriber(store, "fixture", lambda event, **fields: None)],
    ids=["elevenlabs", "openai"])
def test_a_transcription_connection_lost_while_sending_is_unavailable(tmp_path, transcriber):
    async def scenario():
        socket, stt = greeting({"message_type": "session_started"}), transcriber(Store(tmp_path))
        with (patch("bratan_ai.speech_providers.connect", connected(socket)),
              patch("bratan_ai.streaming.connect", connected(socket))):
            await stt.open()
            await stt.begin()
            socket.send = socket.close = AsyncMock(side_effect=ConnectionResetError(54, "gone"))
            await stt.append(bytes(6400))
            assert stt.failure == "send:ConnectionResetError" and not stt.available
            await stt.append(bytes(6400))
            await stt.begin()
            socket.send.assert_awaited_once()
            await stt.close()

    asyncio.run(scenario())
    assert Store(tmp_path).usage()["unsettled"] == 0


def test_a_replay_and_the_settings_check_ask_for_the_language_too(tmp_path):
    async def scenario():
        store = Store(tmp_path)
        store.save_settings(languages="ru,en")
        store.replace_speech_key("elevenlabs", "fixture-elevenlabs-" + "a" * 24)
        store.manual_price("elevenlabs", "stt", "scribe_v3_live", 220_000)
        route = ElevenRecognition(SimpleNamespace(store=store, speech_health=ProviderHealth()),
                                  store.settings())
        socket = RealtimeSocket(lambda event: [HEARD, label("en")] if event["commit"] else [])
        socket.events.put_nowait(json.dumps({"message_type": "session_started"}))
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            transcript = await route.replay(bytes(3200), Mock(), bounded=True)
        assert transcript == "Hi" and transcript.language == "English"
        connect = Mock(side_effect=checked(eleven_socket()))
        with patch("bratan_ai.speech_providers.connect", connect):
            assert await route.check() is None
        assert "include_language_detection=true" in connect.call_args.args[0]

    asyncio.run(scenario())


def test_a_replay_needs_a_connection(tmp_path):
    with (patch("bratan_ai.speech_providers.connect", refusing(OSError("offline"))),
          pytest.raises(AppError, match="unavailable")):
        asyncio.run(eleven_replay(Store(tmp_path), "fixture", bytes(3200), Mock(),
                                  model="scribe_v3_live", tariff=220_000))


@pytest.mark.parametrize(("answer", "voices"), [
    ({"voices": [{"voiceId": "lev", "displayName": "Lev", "languages": ["ru", 7]},
                 {"voiceId": "ann"}, {"displayName": "Nobody"}, 7]},
     [{"id": "lev", "name": "Lev", "languages": ["ru"]},
      {"id": "ann", "name": "ann", "languages": []}]),
    ({}, []), ([], None)])
def test_inworld_lists_the_voices_of_a_key(answer, voices):
    with patch("bratan_ai.speech_providers.requests.get") as get:
        get.return_value.json.return_value = answer
        if voices is None:
            with pytest.raises(AppError, match="could not be loaded"):
                inworld_voices("fixture")
        else:
            assert inworld_voices("fixture") == voices


def inworld(store, native=False):
    return (InworldNativeSpeech if native else InworldSpeech)(
        store, "fixture", model="inworld-tts-2", voice="Lev", tariff=20_000_000, max_seconds=10)


def scripted(**answers):
    """Inworld, answering each kind of request with these results."""
    answers = {"create": [{"contextCreated": {}}], **answers}
    return RealtimeSocket(lambda event: [
        {"result": result} for kind in event for result in answers.get(kind, [])])


ODD = {"audioChunk": {"audioContent": base64.b64encode(b"odd").decode()}}


@pytest.mark.parametrize("native", [False, True], ids=["manual", "native"])
@pytest.mark.parametrize(("results", "reason"), [
    ([ODD], "invalid or excessive audio"),
    ([{"flushCompleted": {}}, {"contextClosed": {}}], "returned no audio")])
def test_inworld_speech_without_usable_audio_fails(tmp_path, native, results, reason):
    async def scenario():
        speech = inworld(Store(tmp_path), native)
        socket = scripted(**{"closeContext" if native else "flushContext": results})
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            with pytest.raises(AppError, match=reason):
                await speech.speak("Привет", AsyncMock())
                await speech.finish()
            await speech.close()

    asyncio.run(scenario())
    assert Store(tmp_path).usage()["unsettled"] == 0


@pytest.mark.parametrize("native", [False, True], ids=["manual", "native"])
def test_inworld_ends_a_reply_without_text_once(tmp_path, native):
    async def scenario():
        speech = inworld(Store(tmp_path), native)
        socket = scripted(closeContext=[{}, {"contextClosed": {}}])
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            for _ in range(2):
                await speech.finish()
            await speech.close()
        assert [list(event)[1] for event in socket.sent] == ["create", "closeContext"]

    asyncio.run(scenario())


def test_inworld_that_does_not_confirm_the_end_still_ends(tmp_path):
    async def scenario():
        marks = []
        speech, socket = inworld(Store(tmp_path)), scripted()
        speech.mark = lambda event, **fields: marks.append(event)
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            socket.send = socket.close = AsyncMock(side_effect=ConnectionResetError(54, "gone"))
            await speech.finish()
            await speech.close()
        assert marks[-4:] == ["tts_context_close_unconfirmed", "tts_context_finished",
                              "tts_close_failed", "tts_closed"]

    asyncio.run(scenario())


def test_a_native_context_that_closes_early_takes_no_more_text(tmp_path):
    async def scenario():
        speech, output = inworld(Store(tmp_path), native=True), AsyncMock()
        waiting = asyncio.Queue()
        waiting.put_nowait("first")
        with patch("bratan_ai.speech_providers.connect", connected(
                scripted(sendText=[{"contextClosed": {}}]))):
            await speech.open()
            assert await speech.speak("", output) == 0
            assert await speech.next_segment(waiting) == "first"
            await speech.speak("Привет", output)
            waiting.put_nowait("queued")
            assert await speech.next_segment(waiting) == "queued"
            for late in (speech.next_segment(waiting), speech.speak("Ещё", output),
                         speech.finish()):
                with pytest.raises(AppError, match="closed early"):
                    await late
            await speech.close()

    asyncio.run(scenario())


def test_a_native_reply_given_up_takes_no_more_text(tmp_path):
    async def scenario():
        speech, socket = inworld(Store(tmp_path), native=True), scripted()
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            await speech.speak("Привет", AsyncMock())
            socket.respond = lambda event: [{"result": {"contextClosed": {}}}]
            await speech.close()
            with pytest.raises(AppError, match="closed early"):
                await speech.speak("Ещё", AsyncMock())

    asyncio.run(scenario())


def test_a_native_reply_on_a_lost_connection_closes_unacknowledged(tmp_path):
    async def scenario():
        marks = {}
        speech, socket = inworld(Store(tmp_path), native=True), scripted()
        speech.mark = lambda event, **fields: marks.update({event: fields})
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech.open()
            await speech.speak("Привет", AsyncMock())
            socket.send = AsyncMock(side_effect=ConnectionResetError(54, "gone"))
            await speech.close()
        assert marks["tts_native_cancelled"]["acknowledged"] is False

    asyncio.run(scenario())


def test_inworld_says_finished_text_in_parts(tmp_path):
    async def scenario():
        app = SimpleNamespace(store=Store(tmp_path), options=Options(),
                              speech_health=ProviderHealth())
        app.store.replace_speech_key("inworld", "fixture-inworld-" + "b" * 24)
        app.store.manual_price("inworld", "tts", "inworld-tts-2", 20_000_000)
        app.store.save_settings(tts_provider="inworld", inworld_tts_model="inworld-tts-2")
        socket, output = inworld_socket(), AsyncMock()
        with patch("bratan_ai.speech_providers.connect", connected(socket)):
            await speech_route("tts", app, app.store.settings()).say(
                "The washing machine has finished. " * 40, output)
        assert len([event for event in socket.sent if "sendText" in event]) > 1
        assert output.await_count and socket.closed

    asyncio.run(scenario())


@pytest.mark.parametrize(("provider", "openai", "fallback", "winner"), [
    (Voiced(0.01), Voiced(9), True, "provider"), (Voiced(0.01), Voiced(9), False, "provider"),
    (Voiced(0.08), Voiced(9), True, "provider"), (Voiced(9), Voiced(0.12), True, "openai"),
    (Voiced(0.01, FAILED), Voiced(), True, "openai"),
    (Voiced(0.08, FAILED), Voiced(0, FAILED), True, None),
], ids=["in time", "without a fallback", "first of the two", "too slow", "refused", "neither"])
def test_the_first_connection_to_open_says_the_reply(
        monkeypatch, provider, openai, fallback, winner):
    monkeypatch.setattr("bratan_ai.reply_speech.TTS_HEDGE", 0.05)

    async def scenario():
        speech = ReplySpeech(
            call_with(False, provider, openai, fallback=fallback, open_limit=0.1), Mock())
        speech.start()
        speech.add("Готово.")
        speech.end()
        await speech.task
        assert provider.said == ["Готово."] * (winner == "provider")
        assert openai.said == ["Готово."] * (winner == "openai")
        assert bool(speech.failure) == (winner is None) and provider.closed

    asyncio.run(scenario())


def test_a_reply_without_text_waits_for_no_connection():
    async def scenario():
        provider = Voiced(9)
        speech = ReplySpeech(call_with(False, provider, None), Mock())
        speech.start()
        speech.end()
        await speech.task
        assert speech.opening.cancelled() and provider.closed and await speech.pcm.get() is None

    asyncio.run(scenario())


def test_a_reply_has_a_longest_length():
    async def scenario():
        speech = reply_speech(False)
        with pytest.raises(AppError, match="too long to play"):
            await speech.emit(bytes(10 * 48_000 + 2))
        await speech.close()

    asyncio.run(scenario())
