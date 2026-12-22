"""External speech transport, fallback safety and shared spending accounting."""

import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from bratan_ai.errors import AppError
from bratan_ai.journal import Journal
from bratan_ai.speech_providers import (
    ElevenTranscriber,
    InworldNativeSpeech,
    InworldSpeech,
    can_fallback,
    inworld_native_enabled,
)
from bratan_ai.store import SpendingTab, Store, charged_to
from bratan_ai.voice_session import Speculation
from test_streaming import Socket, connected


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


def test_native_fallback_retains_all_fragments_after_end_of_text():
    async def scenario():
        spec = Speculation.__new__(Speculation)
        spec.tts_native = True
        spec.tts_provider = "inworld"
        spec.tts_model = "inworld-tts-2"
        spec.spoken_text = []
        spec.pcm_bytes = 0
        spec.pcm = asyncio.Queue()
        spec.key = "fixture"
        spec.mark_tts = Mock()
        spec.note_synthesis_start = Mock()
        spec.session = SimpleNamespace(
            tts_openai_fallback=True, tts_model="openai-tts", reply_voice="cedar",
            app=SimpleNamespace(store=Mock()), options=SimpleNamespace(reply_speech_seconds=10))
        spec.opening = asyncio.create_task(asyncio.sleep(0))

        async def next_segment(queue):
            return await queue.get()

        spec.speech = SimpleNamespace(next_segment=next_segment, speak=AsyncMock(),
                                      finish=AsyncMock(side_effect=AppError("failed", 502)),
                                      close=AsyncMock())
        segments = asyncio.Queue()
        for part in ("Да, ", "свет ", "выключен.", None):
            segments.put_nowait(part)
        with patch("bratan_ai.voice_session.stream_reply", new_callable=AsyncMock) as fallback:
            await asyncio.wait_for(spec.speak(segments), 1)
            assert fallback.await_args.args[2] == "Да, свет выключен."
        assert spec.tts_provider == "openai"
        assert await spec.pcm.get() is None

    asyncio.run(scenario())


@pytest.mark.parametrize(("provider", "model", "flag", "expected"), [
    ("inworld", "inworld-tts-2", True, True),
    ("inworld", "inworld-tts-2-flash", True, True),
    ("inworld", "inworld-tts-2", False, False),
    ("inworld", "unknown-model", True, False),
    ("openai", "inworld-tts-2", True, False),
])
def test_native_capability_is_provider_and_model_scoped(provider, model, flag, expected):
    assert inworld_native_enabled({"tts_provider": provider, "inworld_tts_model": model,
                                   "inworld_native_streaming": flag}) is expected


@pytest.mark.parametrize(("model", "flag", "expected"), [
    ("scribe_v3_live", True, True),
    ("scribe_v3_live", False, False),
    ("scribe_v2_realtime", True, True),
    ("other-model", True, False),
])
def test_eleven_background_filter_is_optional_and_logged(tmp_path, model, flag, expected):
    async def scenario():
        store = Store(tmp_path)
        socket = eleven_socket()
        marks, urls = [], []

        async def connect(url, **kwargs):
            urls.append(url)
            return socket

        stt = ElevenTranscriber(store, "fixture", lambda e, **f: marks.append((e, f)),
                                model=model, tariff=220_000, background_filter=flag)
        with patch("bratan_ai.speech_providers.connect", connect):
            await stt.open()
            assert stt.available
            await stt.close()
        assert ("filter_background_audio=true" in urls[0]) is expected
        assert all(fields["background_filter"] is expected for _, fields in marks)

    asyncio.run(scenario())


@pytest.mark.parametrize("native", [True, False])
def test_streamed_answer_routes_filtered_text_with_or_without_chunker(native):
    async def scenario():
        spec = Speculation.__new__(Speculation)
        spec.tts_native = native
        spec.prepared = asyncio.Event()
        spec.answering = asyncio.Event()
        spec.mark = Mock()
        spec.turn = SimpleNamespace(
            notice=False, text="fixture", result="Да. Свет выключен.", complete=True,
            work=SimpleNamespace(answer_source="model"))
        consumed = []

        async def answer(turn, on_delta):
            await on_delta("Да. ")
            await asyncio.sleep(0)
            assert consumed == (["Да. "] if native else [])
            await on_delta("Свет выключен.")

        async def speak(segments):
            while (part := await segments.get()) is not None:
                consumed.append(part)

        spec.session = SimpleNamespace(answer=answer)
        spec.speak = speak
        await spec.answer()
        assert consumed == (["Да. ", "Свет ", "выключен."] if native else
                            ["Да. Свет выключен."])

    asyncio.run(scenario())
