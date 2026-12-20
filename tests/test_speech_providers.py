"""External speech transport, fallback safety and shared spending accounting."""

import asyncio
import base64
import json
from unittest.mock import patch

import pytest
from bratan_ai.errors import AppError
from bratan_ai.journal import Journal
from bratan_ai.speech_providers import ElevenTranscriber, InworldSpeech, can_fallback
from bratan_ai.store import SpendingTab, Store, charged_to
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
