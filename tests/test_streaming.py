"""Live transcription, streamed reply synthesis, reply segmentation and prompt caching."""

import asyncio
import base64
import json
from array import array
from pathlib import Path
from unittest.mock import patch

import pytest
from bratan_ai.assistant import HomeTools, reply
from bratan_ai.errors import AppError
from bratan_ai.knowledge import Knowledge
from bratan_ai.live_speech import synthesize_live_reply
from bratan_ai.provider import OpenAIProvider
from bratan_ai.store import Store
from bratan_ai.streaming import LiveTranscriber, Resampler, SentenceChunker, SpeechStream
from test_consent import Home


class Socket:
    """A Realtime WebSocket fixture: records sends and replays scripted server events."""

    def __init__(self, respond=None):
        self.sent = []
        self.events = asyncio.Queue()
        self.respond = respond
        self.closed = False

    async def send(self, raw):
        event = json.loads(raw)
        self.sent.append(event)
        if self.respond:
            for reply_event in self.respond(event):
                self.events.put_nowait(json.dumps(reply_event))

    def __aiter__(self):
        return self

    async def __anext__(self):
        raw = await self.events.get()
        if raw is None:
            raise StopAsyncIteration
        return raw

    async def close(self):
        self.closed = True
        self.events.put_nowait(None)


def connected(socket):
    async def connect(*args, **kwargs):
        return socket
    return connect


def test_live_reply_streams_with_the_saved_voice_and_settles_reported_duration(tmp_path):
    async def run():
        frame = array("h", [1200] * 480).tobytes()
        quiet = bytes(48_000)
        output = []
        log = []

        def audio(pcm):
            return {"type": "session.output_audio.delta", "delta": base64.b64encode(pcm).decode()}

        def respond(event):
            if event["type"] == "session.start":
                return [
                    {"type": "session.started"}, audio(frame),
                    {"type": "session.output_transcript.delta", "delta": "Всё в порядке."},
                    audio(quiet), audio(quiet),
                ]
            if event["type"] == "session.close":
                assert output[0] == frame
                return [{"type": "session.closed", "usage": {"seconds": 5}}]
            return []

        class LiveSocket(Socket):
            async def recv(self):
                return await anext(self)

        socket = LiveSocket(respond)

        async def connection(*args, **kwargs):
            return socket

        async def emit(packet):
            output.append(packet)
            assert all(event["type"] != "session.close" for event in socket.sent)

        timestamp = iter(range(100))
        store = Store(tmp_path)
        with (
            patch("bratan_ai.live_speech.connect", connection),
            patch("bratan_ai.live_speech.monotonic", lambda: next(timestamp)),
        ):
            await synthesize_live_reply(
                store, "fixture", "voice_fixture", "Тёплый бас-баритон.",
                "Всё в порядке.", emit, lambda event, **kwargs: log.append(event),
            )
        config = socket.sent[0]["session"]
        assert config["audio"]["output"]["voice"] == {"id": "voice_fixture"}
        assert "Тёплый бас-баритон." in config["instructions"]
        assert "<say>Всё в порядке.</say>" in config["input"][0]["content"][0]["text"]
        assert output == [frame, quiet]
        assert "tts_first_audio" in log
        assert socket.closed
        with store.connect() as db:
            usage = db.execute("SELECT micro_usd, billing, settled FROM usage").fetchone()
        assert tuple(usage) == (4167, "speech", 1)

    asyncio.run(run())


class LiveFixture(Socket):
    """A GPT-Live socket that speaks once it hears input: one voiced frame, then quiet."""

    voiced = array("h", [1200] * 480).tobytes()

    def __init__(self):
        super().__init__(self.reply)
        self.heard = False

    def reply(self, event):
        def audio(pcm):
            return {"type": "session.output_audio.delta",
                    "delta": base64.b64encode(pcm).decode()}

        if event["type"] == "session.start":
            return [{"type": "session.started"}]
        if event["type"] == "session.input_audio.append" and not self.heard:
            self.heard = True
            return [audio(self.voiced),
                    {"type": "session.output_transcript.delta", "delta": "Готово."},
                    audio(bytes(48_000))]
        if event["type"] == "session.close":
            return [{"type": "session.closed", "usage": {"seconds": 3}}]
        return []

    async def recv(self):
        return await anext(self)


@pytest.mark.parametrize("stale", [False, True])
def test_live_reply_starts_on_a_preopened_connection_with_a_silence_burst(tmp_path, stale):
    from bratan_ai.live_speech import SILENCE_BURST_FRAMES
    from websockets.exceptions import ConnectionClosedError

    async def run():
        early, fresh = LiveFixture(), LiveFixture()
        if stale:
            async def closed(raw):
                raise ConnectionClosedError(None, None)
            early.send = closed
        connections = []

        async def connect(*args, **kwargs):
            connections.append(fresh)
            return fresh

        marks, output = [], []

        async def emit(pcm):
            output.append(pcm)

        clock = iter(range(100))
        with (
            patch("bratan_ai.live_speech.connect", connect),
            patch("bratan_ai.live_speech.monotonic", lambda: next(clock)),
        ):
            await synthesize_live_reply(
                Store(tmp_path), "fixture", "voice_fixture", "Голос.", "Готово.", emit,
                lambda event, **fields: marks.append((event, fields)), socket=early, model="custom-live-model",
            )
        used = fresh if stale else early
        assert used.sent[0]["session"]["model"] == "custom-live-model"
        assert connections == ([fresh] if stale else [])  # no new connection unless stale
        assert early.closed and used.closed
        assert used.sent[0]["type"] == "session.start"
        appended = [event for event in used.sent if event["type"] == "session.input_audio.append"]
        # The burst is sent at once, before the first reply audio is handled.
        assert len(appended) >= SILENCE_BURST_FRAMES
        assert output[0] == LiveFixture.voiced
        names = [name for name, _ in marks]
        assert ("tts_preopened_stale" in names) is stale
        assert dict(marks)["tts_opened"]["preopened"] is True

    asyncio.run(run())


def test_resampler_keeps_length_and_continuity_across_chunks():
    resampler = Resampler(16_000, 24_000)
    ramp = array("h", range(0, 3200, 10)).tobytes()  # 320 samples, 20 ms
    first, second = resampler.convert(ramp[:300]), resampler.convert(ramp[300:])
    out = array("h", first + second)
    assert abs(len(out) - 480) <= 1
    assert all(b >= a for a, b in zip(out, out[1:], strict=False))  # no jump at the boundary
    assert array("h", Resampler(24_000, 48_000).convert(ramp)).tolist()[:4] == [0, 5, 10, 15]


@pytest.mark.parametrize(("deltas", "segments"), [
    (["В спальне сейчас 25", ".6 °C. ", "Влажность 40 %."],
     ["В спальне сейчас 25.6 °C.", "Влажность 40 %."]),
    (["Да. ", "На кухне выключил свет, а в спальне включил ночник."],
     ["Да. На кухне выключил свет, а в спальне включил ночник."]),
    (["Список:\n- первое\n- второе"], ["Список:\n- первое", "- второе"]),
])
def test_sentence_chunker_keeps_decimals_and_joins_short_sentences(deltas, segments):
    chunker = SentenceChunker(first=12, minimum=48)
    produced = []
    for delta in deltas:
        produced.extend(chunker.feed(delta))
    assert produced + chunker.flush() == segments


def test_sentence_chunker_splits_long_text_without_losing_words():
    chunker = SentenceChunker(limit=60)
    text = "слово " * 40
    produced = chunker.feed(text) + chunker.flush()
    assert all(len(segment) <= 60 for segment in produced)
    assert " ".join(produced).split() == text.split()


def test_live_transcriber_pairs_commits_with_their_transcripts_and_bills_streamed_audio(tmp_path):
    marks = []
    items = iter(["item_1", "item_2"])

    def respond(event):
        if event["type"] == "input_audio_buffer.commit":
            item = next(items)
            # The transcript can even arrive before a later commit is acknowledged.
            yield {"type": "input_audio_buffer.committed", "item_id": item}
            yield {"type": "conversation.item.input_audio_transcription.completed",
                   "item_id": item, "transcript": f" text of {item} "}

    async def scenario():
        store = Store(tmp_path)
        socket = Socket(respond)
        with patch("bratan_ai.streaming.connect", connected(socket)):
            transcriber = LiveTranscriber(store, "fixture", lambda e, **f: marks.append((e, f)))
            await transcriber.open()
            assert socket.sent[0]["session"]["audio"]["input"]["transcription"]["model"] == (
                "gpt-live-transcribe")
            await transcriber.begin()
            await transcriber.append(bytes(32_000))  # one second at 16 kHz
            assert await transcriber.commit() == "text of item_1"
            assert await transcriber.commit() == "text of item_2"
            appended = sum(len(base64.b64decode(e["audio"])) for e in socket.sent
                           if e["type"] == "input_audio_buffer.append")
            assert abs(appended - 48_000) <= 2  # resampled to 24 kHz
            await transcriber.close()
        usage = store.usage()
        assert usage["unsettled"] == 0
        assert usage["daily"] == 284  # $0.017 per minute for one streamed second
        assert ("stt_opened", ) == marks[0][:1]

    asyncio.run(scenario())


def test_live_transcription_favors_the_homes_languages_only_once_listed(tmp_path):
    async def opened_with(store, model="gpt-live-transcribe"):
        socket = Socket()
        with patch("bratan_ai.streaming.connect", connected(socket)):
            transcriber = LiveTranscriber(store, "fixture", lambda *a, **f: None, model=model)
            await transcriber.open()
            await transcriber.close()
        return socket.sent[0]["session"]["audio"]["input"]["transcription"]

    async def scenario():
        store = Store(tmp_path)
        neutral = await opened_with(store)
        assert "languages" not in neutral and "common here" not in neutral["prompt"]
        assert neutral["delay"] == "medium"
        store.save_settings(languages="es,zh")
        favored = await opened_with(store)
        assert favored["languages"] == ["es", "zh"]
        assert "Languages common here: es, zh." in favored["prompt"]
        # Another model may not take the parameter; its prompt still names the languages.
        other = await opened_with(store, "alternate-stt")
        assert "languages" not in other and "es, zh" in other["prompt"]

    asyncio.run(scenario())


@pytest.mark.parametrize(("reply", "reason"), [
    ({"type": "session.updated"}, None),
    ({"type": "error", "error": {"code": "invalid_value",
                                 "message": "Invalid value: 'xx'. Supported values are: 'en'."}},
     "Invalid value: 'xx'. Supported values are: 'en'."),
])
def test_check_languages_asks_openai_without_sending_audio(reply, reason):
    from bratan_ai.streaming import check_languages

    class Session:
        def __init__(self):
            self.sent = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def recv(self):
            return json.dumps({"type": "session.created"})

        async def send(self, raw):
            self.sent.append(json.loads(raw))

        async def __aiter__(self):
            yield json.dumps(reply)

    session = Session()
    with patch("bratan_ai.streaming.connect", lambda *args, **kwargs: session):
        assert asyncio.run(check_languages("fixture", ["uk", "xx"])) == reason
    [update] = session.sent
    assert update["type"] == "session.update"
    assert update["session"]["audio"]["input"]["transcription"] == {
        "model": "gpt-live-transcribe", "languages": ["uk", "xx"]}


def test_cancelled_commit_keeps_later_commits_aligned(tmp_path):
    async def scenario():
        store = Store(tmp_path)
        socket = Socket()
        with patch("bratan_ai.streaming.connect", connected(socket)):
            transcriber = LiveTranscriber(store, "fixture", lambda *a, **f: None, model="alternate-stt")
            await transcriber.open()
            settings = socket.sent[0]["session"]["audio"]["input"]["transcription"]
            assert settings["model"] == "alternate-stt"
            assert "delay" not in settings
            stale = asyncio.create_task(transcriber.commit())
            await asyncio.sleep(0)
            stale.cancel()
            await asyncio.gather(stale, return_exceptions=True)
            current = asyncio.create_task(transcriber.commit())
            await asyncio.sleep(0)
            for item, text in (("old", "abandoned"), ("new", "kept")):
                socket.events.put_nowait(json.dumps(
                    {"type": "input_audio_buffer.committed", "item_id": item}))
                socket.events.put_nowait(json.dumps(
                    {"type": "conversation.item.input_audio_transcription.completed",
                     "item_id": item, "transcript": text}))
            assert await asyncio.wait_for(current, 1) == "kept"
            await transcriber.close()

    asyncio.run(scenario())


def test_live_transcriber_failure_is_reported_and_marks_the_session_unavailable(tmp_path):
    marks = []

    async def scenario():
        socket = Socket()
        with patch("bratan_ai.streaming.connect", connected(socket)):
            transcriber = LiveTranscriber(Store(tmp_path), "fixture",
                                          lambda e, **f: marks.append((e, f)))
            await transcriber.open()
            pending = asyncio.create_task(transcriber.commit())
            await asyncio.sleep(0)
            socket.events.put_nowait(None)  # the server closes the session
            with pytest.raises(AppError):
                await asyncio.wait_for(pending, 1)
            assert not transcriber.available
            with pytest.raises(AppError):
                await transcriber.commit()

    asyncio.run(scenario())
    assert ("stt_unavailable", {"reason": "closed"}) in marks


def test_speech_stream_forwards_pcm_as_generated_and_settles_reported_usage(tmp_path):
    marks = []
    audio = [b"\x01\x00" * 10, b"\x02\x00" * 20]

    def respond(event):
        assert event["type"] == "response.create"
        assert event["response"]["conversation"] == "none"
        for chunk in audio:
            yield {"type": "response.output_audio.delta", "delta": base64.b64encode(chunk).decode()}
        yield {"type": "response.done", "response": {
            "status": "completed",
            "usage": {"input_tokens": 100, "output_tokens": 50,
                      "output_token_details": {"audio_tokens": 50}}}}

    async def scenario():
        store = Store(tmp_path)
        socket = Socket(respond)
        emitted = []

        async def emit(pcm):
            emitted.append(pcm)

        with patch("bratan_ai.streaming.connect", connected(socket)):
            stream = SpeechStream(store, "fixture", lambda e, **f: marks.append(e))
            await stream.open()
            assert await stream.speak("Пятьдесят шесть.", emit) == 60
            assert await stream.speak("Ещё одна фраза.", emit) == 60
            await stream.close()
        assert emitted == audio * 2
        usage = store.usage()
        assert usage["unsettled"] == 0
        assert usage["daily"] == 2 * ((6 * 100 + 200 * 50 + 9) // 10)

    asyncio.run(scenario())
    assert marks.count("tts_first_audio") == 1  # logged for the first segment of a reply
    assert marks.count("tts_segment_finished") == 2


def test_speech_stream_raises_when_the_service_rejects_a_segment(tmp_path):
    async def scenario():
        socket = Socket(lambda event: [{"type": "error", "error": {"code": "invalid"}}])

        async def emit(pcm):
            raise AssertionError("no audio expected")

        with patch("bratan_ai.streaming.connect", connected(socket)):
            stream = SpeechStream(Store(tmp_path), "fixture", lambda *a, **f: None)
            await stream.open()
            with pytest.raises(AppError, match="rejected"):
                await stream.speak("Привет.", emit)
        assert Store(tmp_path).usage()["unsettled"] == 0

    asyncio.run(scenario())


def test_agent_requests_cache_the_stable_prefix_explicitly(tmp_path):
    store = Store(tmp_path)
    knowledge = Knowledge(store)
    knowledge.save("Prefer metric units.", "reader", "requested")
    captured = {}

    def events(key, body):
        captured.update(body)
        yield {"type": "response.completed", "response": {
            "usage": {"input_tokens": 3000, "output_tokens": 5,
                      "input_tokens_details": {"cached_tokens": 2500, "cache_write_tokens": 0}},
            "output": []}}

    async def scenario():
        tools = HomeTools(Home(), store, "reader", knowledge=knowledge)
        provider = OpenAIProvider(store)
        with patch("bratan_ai.provider.os.getenv", return_value="fixture"), patch.object(
                provider, "_events", events):
            async for _ in reply(provider, tools, [{"role": "user", "content": "Привет"}]):
                pass

    asyncio.run(scenario())
    assert captured["prompt_cache_options"] == {"mode": "explicit"}
    marked = [item for item in captured["input"] if isinstance(item.get("content"), list)
              and any("prompt_cache_breakpoint" in part for part in item["content"])]
    assert len(marked) == 1
    assert marked[0]["content"][0]["text"].startswith("Approved shared memories")
    position = captured["input"].index(marked[0])
    later = json.dumps(captured["input"][position + 1:], ensure_ascii=False)
    assert "Привет" in later  # the conversation follows the cached prefix
    # Requests without a breakpoint keep the default caching behavior.
    plain = {}

    def plain_events(key, body):
        plain.update(body)
        yield {"type": "response.completed", "response": {"output": []}}

    async def consent_like():
        provider = OpenAIProvider(store)
        with patch("bratan_ai.provider.os.getenv", return_value="fixture"), patch.object(
                provider, "_events", plain_events):
            async for _ in provider.stream([{"role": "user", "content": "x"}]):
                pass

    asyncio.run(consent_like())
    assert "prompt_cache_options" not in plain


if __name__ == "__main__":
    pytest.main([str(Path(__file__))])


def test_an_abandoned_agent_request_is_settled_from_its_prompt_size(tmp_path):
    store = Store(tmp_path)
    started = __import__("threading").Event()
    release = __import__("threading").Event()

    def events(key, body):
        started.set()
        release.wait(2)
        yield {"type": "response.output_text.delta", "delta": "late"}

    async def scenario():
        provider = OpenAIProvider(store)
        with patch("bratan_ai.provider.os.getenv", return_value="fixture"), patch.object(
                provider, "_events", events):
            async def consume():
                async for _ in provider.stream([{"role": "user", "content": "x" * 4000}]):
                    pass
            task = asyncio.create_task(consume())
            while not started.is_set():
                await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            release.set()

    asyncio.run(scenario())
    usage = store.usage()
    assert usage["unsettled"] == 0
    assert 0 < usage["daily"] < 10_000  # not the one-cent reservation


class PooledResponse:
    status_code = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_lines(self, chunk_size):
        yield b'data: {"type": "response.output_text.delta", "delta": "hi"}'
        yield b"data: [DONE]"


def test_model_requests_retry_only_a_pooled_connection_the_server_closed(monkeypatch):
    import requests
    from bratan_ai import provider
    from urllib3.exceptions import ProtocolError

    attempts = []

    def post(url, **kwargs):
        attempts.append(kwargs["headers"]["Authorization"])
        if len(attempts) == 1:
            raise requests.ConnectionError(ProtocolError("Connection aborted.", OSError()))
        return PooledResponse()

    monkeypatch.setattr(provider.HTTP, "post", post)
    assert list(OpenAIProvider._events("key", {})) == [
        {"type": "response.output_text.delta", "delta": "hi"}]
    assert attempts == ["Bearer key", "Bearer key"]

    attempts.clear()

    def refused(url, **kwargs):
        attempts.append(url)
        raise requests.ConnectionError(OSError("refused"))

    monkeypatch.setattr(provider.HTTP, "post", refused)
    with pytest.raises(AppError, match="interrupted"):
        list(OpenAIProvider._events("key", {}))
    assert len(attempts) == 1


def test_agent_warmup_opens_an_unauthenticated_connection_once_in_a_while(monkeypatch, tmp_path):
    from bratan_ai import provider

    class Closable:
        def close(self):
            pass

    heads = []

    class Thread:
        def __init__(self, target, **kwargs):
            self.target = target

        def start(self):
            self.target()

    def head(url, **options):
        heads.append((url, options))
        return Closable()

    monkeypatch.setattr(provider.HTTP, "head", head)
    monkeypatch.setattr(provider.threading, "Thread", Thread)
    monkeypatch.setattr(provider, "pool_warmed", 0.0)
    model = OpenAIProvider(Store(tmp_path))
    model.warm()
    model.warm()
    assert len(heads) == 1
    url, options = heads[0]
    assert url == provider.RESPONSES and "headers" not in options


def test_a_failed_model_stream_is_raised_on_the_event_loop(tmp_path):
    def events(key, body):
        yield {"type": "response.output_text.delta", "delta": "Част"}
        raise AppError("The connection to OpenAI was interrupted.", 502)

    async def scenario():
        model = OpenAIProvider(Store(tmp_path))
        received = []
        with patch("bratan_ai.provider.os.getenv", return_value="fixture"), patch.object(
                model, "_events", events):
            with pytest.raises(AppError, match="interrupted"):
                async for item in model.stream([{"role": "user", "content": "x"}]):
                    received.append(item)
        assert received == ["Част"]

    asyncio.run(scenario())
