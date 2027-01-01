"""Live transcription, streamed reply synthesis, reply segmentation and prompt caching."""

import asyncio
import base64
import json
from array import array
from contextlib import nullcontext, suppress
from pathlib import Path
from threading import Event
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
import requests
from bratan_ai import prompts, provider
from bratan_ai.assistant import HomeTools, reply
from bratan_ai.diagnostics import ConnectStages
from bratan_ai.errors import AppError
from bratan_ai.knowledge import Knowledge
from bratan_ai.provider import CacheOptionsRejected, DebugFrame, EventStream, OpenAIProvider
from bratan_ai.speech import (
    NOTICE_INSTRUCTIONS,
    SPEECH_INSTRUCTIONS,
    Notice,
    SpeechStream,
    SpeechText,
    stream_reply,
)
from bratan_ai.store import DEFAULT_MODELS, Store
from bratan_ai.streaming import LiveTranscriber, Resampler, SentenceChunker
from bratan_ai.tools import TOOLS
from openai_prices import price
from test_consent import Home
from urllib3.exceptions import ProtocolError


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


def test_resampler_keeps_length_and_continuity_across_chunks():
    resampler = Resampler(16_000, 24_000)
    ramp = array("h", range(0, 3200, 10)).tobytes()  # 320 samples, 20 ms
    first, second = resampler.convert(ramp[:300]), resampler.convert(ramp[300:])
    assert resampler.convert(b"") == b""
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
    (["リビングの照明を消", "しました。寝室はまだ", "ついています。"],
     ["リビングの照明を消しました。", "寝室はまだついています。"]),
    (["बैठक की बत्ती बंद है। ", "रसोई की चालू है।"], ["बैठक की बत्ती बंद है।", "रसोई की चालू है।"]),
])
def test_sentence_chunker_keeps_decimals_and_joins_short_sentences(deltas, segments):
    written, chunker, produced = SpeechText(), SentenceChunker(first=12, minimum=48), []
    for delta in deltas:
        produced.extend(chunker.feed(written.feed(delta)))
    # What is complete is said before the reply ends.
    assert produced == segments[:len(produced)] and (produced or len(segments) == 1)
    assert produced + chunker.feed(written.flush()) + chunker.flush() == segments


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
        price(store)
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
        assert usage["daily"] == 283  # OpenAI's $0.017 per minute for one streamed second
        assert ("stt_opened", ) == marks[0][:1]
        assert [fields for event, fields in marks if event == "stt_live_result"] == [
            {"chars": 14}, {"chars": 14}]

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
    with patch("bratan_ai.speech.connect", lambda *args, **kwargs: session):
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
            transcriber = LiveTranscriber(
                store, "fixture", lambda *a, **f: None, model="alternate-stt")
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
        price(store)
        socket = Socket(respond)
        emitted = []

        async def emit(pcm):
            emitted.append(pcm)

        with patch("bratan_ai.speech.connect", connected(socket)):
            stream = SpeechStream(store, "fixture", lambda e, **f: marks.append(e))
            await stream.open()
            assert await stream.speak("Пятьдесят шесть.", emit) == 60
            assert await stream.speak("Ещё одна фраза.", emit) == 60
            await stream.close()
        assert emitted == audio * 2
        usage = store.usage()
        assert usage["unsettled"] == 0
        assert usage["daily"] == 2 * (100 * 0.6 + 50 * 20)  # text in, audio out

    asyncio.run(scenario())
    assert marks.count("tts_first_audio") == 1  # logged for the first segment of a reply
    assert marks.count("tts_segment_finished") == 2


def test_speech_stream_skips_later_segments_without_a_letter_or_digit(tmp_path):
    marks = []

    def respond(event):
        yield {"type": "response.output_audio.delta",
               "delta": base64.b64encode(b"\x01\x00" * 4).decode()}
        yield {"type": "response.done", "response": {
            "status": "completed",
            "usage": {"input_tokens": 10, "output_tokens": 5,
                      "output_token_details": {"audio_tokens": 5}}}}

    # Letters and digits of other scripts count: Chinese, Thai, Hindi, Arabic, Amharic, Burmese
    # and Arabic-Indic digits.
    words = ["你好。", "สวัสดี", "नमस्ते", "مرحبا", "ሰላም", "မင်္ဂလာပါ", "٣"]

    async def scenario():
        store = Store(tmp_path)
        price(store)
        socket = Socket(respond)

        async def emit(pcm):
            pass

        with patch("bratan_ai.speech.connect", connected(socket)):
            stream = SpeechStream(store, "fixture", lambda e, **f: marks.append(e))
            await stream.open()
            # A reply's first segment is spoken even without a word: no audio reads as a failure.
            assert await stream.speak("👍", emit) == 8
            assert await stream.speak("(;", emit) == 0
            assert await stream.speak("— **…**", emit) == 0
            for text in words:
                assert await stream.speak(text, emit) == 8
            await stream.close()
        spoken = [event["response"]["input"][0]["content"][0]["text"] for event in socket.sent]
        assert spoken == ["👍", *words]
        assert store.usage()["unsettled"] == 0

    asyncio.run(scenario())
    assert marks.count("tts_segment_skipped") == 2
    assert marks.count("tts_segment_finished") == 1 + len(words)


def test_a_notice_is_spoken_in_the_language_the_listener_spoke(tmp_path):
    sockets = []

    def respond(event):
        yield {"type": "response.output_audio.delta",
               "delta": base64.b64encode(b"\x01\x00" * 4).decode()}
        yield {"type": "response.done", "response": {
            "status": "completed",
            "usage": {"input_tokens": 10, "output_tokens": 5,
                      "output_token_details": {"audio_tokens": 5}}}}

    async def connect(*args, **kwargs):
        sockets.append(Socket(respond))
        return sockets[-1]

    async def emit(pcm):
        pass

    async def scenario():
        store = Store(tmp_path)
        price(store)
        with patch("bratan_ai.speech.connect", connect):
            await stream_reply(store, "fixture", "Готово.", emit)
            await stream_reply(store, "fixture", Notice("The request timed out.", "Включи свет"),
                               emit)

    asyncio.run(scenario())
    plain, notice = (socket.sent[0]["response"] for socket in sockets)
    assert plain["instructions"] == SPEECH_INSTRUCTIONS
    assert plain["input"][0]["content"] == [{"type": "input_text", "text": "Готово."}]
    # The listener's request is the user message; the notice is part of the instructions.
    assert notice["instructions"] == NOTICE_INSTRUCTIONS.format(notice='"The request timed out."')
    assert notice["input"][0]["content"] == [{"type": "input_text", "text": "Включи свет"}]


def test_speech_stream_raises_when_the_service_rejects_a_segment(tmp_path):
    marks = []

    async def scenario():
        socket = Socket(lambda event: [
            {"type": "session.created", "session": {"id": "sess_fixture"}},
            {"type": "response.created", "response": {"id": "resp_fixture"}},
            {"type": "error", "error": {"code": "invalid", "type": "invalid_request_error",
                                       "message": "Private reply text and secret key"}},
        ])

        async def emit(pcm):
            raise AssertionError("no audio expected")

        with patch("bratan_ai.speech.connect", connected(socket)):
            stream = SpeechStream(Store(tmp_path), "fixture", lambda e, **f: marks.append((e, f)))
            await stream.open()
            with pytest.raises(AppError, match="rejected"):
                await stream.speak("Привет.", emit)
        assert Store(tmp_path).usage()["unsettled"] == 0

    asyncio.run(scenario())
    events = dict(marks)
    assert events["tts_provider_error"]["code"] == "invalid"
    assert events["tts_provider_error"]["response_id"] == "resp_fixture"
    assert events["tts_segment_failed"]["stage"] == "wait_first_audio"
    assert events["tts_segment_failed"]["last_event"] == "error"
    assert events["tts_segment_failed"]["audio_ms"] == 0
    assert "Private reply text" not in repr(marks)


def test_speech_connection_failure_before_transport_is_distinguished(tmp_path, monkeypatch):
    marks = []

    async def dialed(self, url):
        self.observe("dns", addresses=1)
        self.observe("tcp", family=4)

    async def unavailable(*args, **kwargs):
        raise TimeoutError("private error detail")

    async def scenario():
        stream = SpeechStream(Store(tmp_path), "fixture", lambda e, **f: marks.append((e, f)))
        with patch("bratan_ai.speech.connect", unavailable), pytest.raises(TimeoutError):
            await stream.open()

    monkeypatch.setattr(ConnectStages, "dial", dialed)
    asyncio.run(scenario())
    assert [event for event, _ in marks][:3] == ["tts_connect_start", "tts_dns", "tts_tcp"]
    assert dict(marks)["tts_connect_failed"]["stage"] == "tls"
    assert dict(marks)["tts_connect_failed"]["error"] == "TimeoutError"
    assert "private error detail" not in repr(marks)


@pytest.mark.parametrize("reject", [True, False])
def test_speech_connection_logs_actual_upgrade_response_or_timeout(tmp_path, reject, monkeypatch):
    monkeypatch.undo()  # The real DNS lookup and TCP connection, to a local server.
    marks = []

    async def handle(reader, writer):
        try:
            await reader.readuntil(b"\r\n\r\n")
            if reject:
                writer.write(b"HTTP/1.1 503 Service Unavailable\r\n"
                             b"Content-Length: 0\r\nX-Request-Id: req_fixture\r\n"
                             b"X-Private: private-secret-value\r\n\r\n")
                await writer.drain()
            await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()

    async def scenario():
        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        async with server:
            host, port = server.sockets[0].getsockname()[:2]
            stream = SpeechStream(Store(tmp_path), "fixture", lambda e, **f: marks.append((e, f)))
            from websockets.exceptions import InvalidStatus
            with (
                patch("bratan_ai.speech.speech_socket", lambda model: f"ws://{host}:{port}"),
                patch("bratan_ai.speech.CONNECT_TIMEOUT", 0.25),
                pytest.raises(InvalidStatus if reject else TimeoutError),
            ):
                await stream.open()

    asyncio.run(scenario())
    events = dict(marks)
    assert [event for event, _ in marks][1:4] == ["tts_dns", "tts_tcp", "tts_transport_ready"]
    if reject:
        assert events["tts_upgrade_response"]["status"] == 503
        assert events["tts_upgrade_response"]["request_id"] == "req_fixture"
        assert "edge_id" not in events["tts_upgrade_response"]  # The server sent no such header.
        assert events["tts_connect_failed"]["stage"] == "upgrade"
    else:
        assert "tts_upgrade_response" not in events
        assert events["tts_connect_failed"]["stage"] == "upgrade"
    assert "private-secret-value" not in repr(marks)


def test_agent_requests_cache_the_stable_prefix_explicitly(tmp_path):
    store = Store(tmp_path)
    knowledge = Knowledge(store)
    knowledge.save("Prefer metric units.", "reader", "requested")
    knowledge.set_tool("request_camera", False)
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
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}), patch.object(
                provider, "_events", events):
            async for _ in reply(provider, tools, [{"role": "user", "content": "Привет"}]):
                pass

    asyncio.run(scenario())
    assert captured["prompt_cache_options"] == {"mode": "explicit"}
    assert "request_camera" not in {tool["name"] for tool in captured["tools"]}
    marked = [item for item in captured["input"] if isinstance(item.get("content"), list)
              and any("prompt_cache_breakpoint" in part for part in item["content"])]
    assert len(marked) == 1
    assert marked[0]["content"][0]["text"].startswith("Approved shared memories")
    position = captured["input"].index(marked[0])
    later = json.dumps(captured["input"][position + 1:], ensure_ascii=False)
    assert "Привет" in later  # the conversation follows the cached prefix
    # Every static rule, history analysis included, is in the cached prefix.
    assert captured["input"][1] == {"role": "developer", "content": prompts.AGENT_RULES}
    assert "analyze_history" in later  # explicit restriction, not the tool's instructions
    assert "Unavailable tools:" in later
    # Requests without a breakpoint keep the default caching behavior.
    plain = {}

    def plain_events(key, body):
        plain.update(body)
        yield {"type": "response.completed", "response": {"output": []}}

    async def consent_like():
        provider = OpenAIProvider(store)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}), patch.object(
                provider, "_events", plain_events):
            async for _ in provider.stream([{"role": "user", "content": "x"}], definitions=[]):
                pass

    asyncio.run(consent_like())
    assert "prompt_cache_options" not in plain


if __name__ == "__main__":
    pytest.main([str(Path(__file__))])


CREATED = {"type": "response.created"}
REPORTED = {"type": "response.completed", "response": {
    "model": "example-snapshot", "output": [], "usage": {
        "input_tokens": 900, "output_tokens": 7,
        "input_tokens_details": {"cached_tokens": 700, "cache_write_tokens": 80}}}}


@pytest.mark.parametrize("heard", ["all", "nothing", "the request"])
@pytest.mark.parametrize(("events", "receipt"), [
    ([CREATED, REPORTED], (900, 7, 700, 80, "example-snapshot", "text-other")),
    ([CREATED, {"type": "response.failed", "response": {"usage": None}}], None),
    ([CREATED, {"type": "error"}], None),
    ([CREATED, AppError("The connection to OpenAI was interrupted.")], None),
    ([CREATED], None),
    ([AppError("OpenAI rejected the API key.")],
     (0, 0, 0, 0, DEFAULT_MODELS["model"], "text-other"))],
    ids=["reported", "failed", "error", "interrupted", "ended early", "refused"])
def test_a_request_costs_what_openai_reports_whoever_waits_for_its_answer(
        tmp_path, events, receipt, heard):
    """Without a report, one that began costs an estimate of its prompt, not the amount held."""
    store, abandoned = Store(tmp_path), Event()

    def answer(key, body):
        assert abandoned.wait(5)
        yield from answering(*events)(key, body)

    async def scenario():
        provider = OpenAIProvider(store)
        with (patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
              patch.object(provider, "_events", answer)):
            stream = provider.stream([{"role": "user", "content": "x" * 4000}], definitions=[],
                                     debug=heard == "the request")
            if heard == "all":
                abandoned.set()
                with suppress(AppError):
                    async for _ in stream:
                        pass
            else:
                waiting = asyncio.create_task(anext(stream))
                await asyncio.sleep(0)
                if heard == "nothing":
                    waiting.cancel()
                await asyncio.gather(waiting, return_exceptions=True)
                await stream.aclose()
                assert store.usage()["unsettled"] == 1
                abandoned.set()
            async with asyncio.timeout(5):
                while store.usage()["unsettled"]:
                    await asyncio.sleep(0.002)

    asyncio.run(scenario())
    with store.connect() as db:
        [row] = map(tuple, db.execute("""SELECT input_tokens, output_tokens, cache_read_tokens,
            cache_write_tokens, model, billing FROM usage"""))
    if receipt is None:
        assert 1_000 < row[0] < 2_000
        assert row[1:] == (0, 0, 0, DEFAULT_MODELS["model"], "text-estimate")
    else:
        assert row == receipt


@pytest.mark.parametrize(("content", "cost"), [
    ("Hi", 10_000), ([{"type": "input_image", "image_url": "data:example"}], 100_000)])
def test_a_request_without_a_price_counts_as_a_cent_or_ten_with_an_image(tmp_path, content, cost):
    store = Store(tmp_path)

    async def scenario():
        provider = OpenAIProvider(store)
        with (patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
              patch.object(provider, "_events", answering(CREATED, REPORTED))):
            async for _ in provider.stream([{"role": "user", "content": content}], definitions=[]):
                pass

    asyncio.run(scenario())
    assert store.usage()["daily"] == cost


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
    attempts = []

    def post(url, **kwargs):
        attempts.append(kwargs["headers"]["Authorization"])
        if len(attempts) == 1:
            raise requests.ConnectionError(ProtocolError("Connection aborted.", OSError()))
        return PooledResponse()

    monkeypatch.setattr(provider.HTTP, "post", post)
    headers, *events = OpenAIProvider._events("key", {})
    assert headers["type"] == provider.RESPONSE_HEADERS and headers["meta"]["status"] == 200
    assert events == [{"type": "response.output_text.delta", "delta": "hi"}]
    assert attempts == ["Bearer key", "Bearer key"]

    attempts.clear()

    def refused(url, **kwargs):
        attempts.append(url)
        raise requests.ConnectionError(OSError("refused"))

    monkeypatch.setattr(provider.HTTP, "post", refused)
    with pytest.raises(AppError, match="interrupted"):
        list(OpenAIProvider._events("key", {}))
    assert len(attempts) == 1


@pytest.mark.parametrize("offline", [False, True])
def test_agent_warmup_opens_an_unauthenticated_connection_once_in_a_while(
        monkeypatch, tmp_path, offline):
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
        if offline:
            raise requests.ConnectionError("offline")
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
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}), patch.object(
                model, "_events", events):
            with pytest.raises(AppError, match="interrupted"):
                async for item in model.stream(
                    [{"role": "user", "content": "x"}], definitions=TOOLS,
                ):
                    received.append(item)
        assert received == ["Част"]

    asyncio.run(scenario())


class TimedResponse(PooledResponse):
    headers = {"openai-processing-ms": "310", "x-request-id": "req_fixture123"}
    new_connections = 1

    def iter_lines(self, chunk_size):
        yield b'data: {"type": "response.output_text.delta", "delta": "hi"}'
        yield b'data: ' + json.dumps({"type": "response.completed", "response": {
            "output": [], "usage": {
                "input_tokens": 100, "input_tokens_details": {"cached_tokens": 80},
                "output_tokens": 20, "output_tokens_details": {"reasoning_tokens": 12}}},
        }).encode()


def test_a_model_round_logs_when_each_stage_ended(tmp_path):
    """The headers (OpenAI's own time among them), the first token and the end, so a slow
    round shows whether OpenAI or the network took the time."""
    store = Store(tmp_path)
    price(store)
    marks, timings = [], []

    async def scenario():
        from bratan_ai.provider import ROUND_LOG, RoundTiming

        provider = OpenAIProvider(store)
        ROUND_LOG.set(lambda event, **fields: marks.append((event, fields)))
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}), patch(
                "bratan_ai.provider.post_responses", return_value=TimedResponse()):
            async for event in provider.stream([{"role": "user", "content": "x"}],
                                               definitions=[]):
                if isinstance(event, RoundTiming):
                    timings.append(event.data)

    asyncio.run(scenario())
    (event, fields), = marks
    assert event == "agent_round" and timings == [{**fields, "done_ms": timings[0]["done_ms"]}]
    assert fields["outcome"] == "completed" and fields["status"] == 200
    assert fields["request_id"] == "req_fixture123" and fields["server_ms"] == 310
    assert fields["new_connections"] == 1 and fields["transport"] == "http"
    assert 0 <= fields["headers_ms"] <= fields["first_token_ms"] <= fields["done_ms"]
    assert (fields["input_tokens"], fields["cached_tokens"], fields["output_tokens"],
            fields["reasoning_tokens"]) == (100, 80, 20, 12)


def test_round_timings_reach_the_trace_even_after_a_maps_lookup():
    """Timings hold no content, so the rounds whose request is kept out of the trace keep them."""
    from bratan_ai.provider import ModelResult, RoundTiming

    class Provider:
        async def stream(self, context, allowed, *, debug, definitions):
            yield RoundTiming({"headers_ms": 400, "server_ms": 300, "first_token_ms": 2100,
                               "done_ms": 7000})
            yield ModelResult([])

    class Tools:
        entities = []
        has_maps_result = True
        attachments, attachment_note = [], None
        debug_frames, change, selection = [], None, None
        home = type("Home", (), {"mcp": None})()

        def allowed(self):
            return set()

        def definitions(self):
            return []

    async def scenario():
        with patch("bratan_ai.assistant.turn_context", AsyncMock(return_value=[])):
            return [value async for kind, value in reply(Provider(), Tools(), [], debug=True)
                    if kind == "debug"]

    frames = asyncio.run(scenario())
    timing = next(frame for frame in frames if frame["label"] == "OpenAI round timing")
    assert timing["data"]["round"] == 1
    assert timing["data"]["summary"] == [
        "accepted 0.40 s (OpenAI 0.30 s), first token 2.10 s, done 7.00 s"]


HEARD = "conversation.item.input_audio_transcription."
COMMITTED = {"type": "input_audio_buffer.committed", "item_id": "item"}


@pytest.mark.parametrize(("events", "error"), [
    ([COMMITTED, {"type": HEARD + "failed", "item_id": "item"}], "transcription failed"),
    ([COMMITTED, {"type": HEARD + "completed", "item_id": "item", "transcript": "x" * 6001}],
     "invalid result"),
    ([{"type": "error", "error": {"code": "buffer_empty"}}], "rejected audio"),
    ([COMMITTED], "timed out"), ("{", "unavailable")],
    ids=["failed", "too long", "rejected", "silent", "broken"])
def test_a_live_commit_without_a_transcript_fails(tmp_path, monkeypatch, events, error):
    monkeypatch.setattr("bratan_ai.streaming.COMMIT_TIMEOUT", 0.05)

    async def scenario():
        socket = Socket(lambda event: events if event["type"].endswith("commit") else ())
        if events == "{":
            socket.respond = None
            socket.events.put_nowait(events)
        with patch("bratan_ai.streaming.connect", connected(socket)):
            live = LiveTranscriber(Store(tmp_path), "fixture", lambda *a, **f: None)
            await live.open()
            with pytest.raises(AppError, match=error):
                await live.commit()
            await live.close()

    asyncio.run(scenario())


def test_live_transcription_that_cannot_connect_is_unavailable(tmp_path):
    live = LiveTranscriber(Store(tmp_path), "fixture", lambda *a, **f: None)
    with patch("bratan_ai.streaming.connect", AsyncMock(side_effect=OSError("offline"))):
        asyncio.run(live.open())
    assert live.failure == "connect:OSError" and not live.available


@pytest.mark.parametrize(("session", "reason"), [
    (OSError("offline"), "could not be reached"), (None, "closed the connection")])
def test_a_check_without_an_answer_is_an_error_not_a_refusal(session, reason):
    from bratan_ai.speech import check_voice

    socket = MagicMock(recv=AsyncMock(), send=AsyncMock())  # Sends no event of its own.
    connect = MagicMock(side_effect=session)
    connect.return_value.__aenter__.return_value = socket
    with patch("bratan_ai.speech.connect", connect), pytest.raises(AppError, match=reason):
        asyncio.run(check_voice("fixture", "cedar"))


def spoken_audio(pcm):
    return {"type": "response.output_audio.delta", "delta": base64.b64encode(pcm).decode()}


@pytest.mark.parametrize(("event", "reason"), [
    (spoken_audio(b"odd"), "invalid audio frame"),
    (spoken_audio(bytes(48_002)), "too much audio"),
    ({"type": "response.done", "response": {"status": "failed"}}, "did not finish"),
    (None, "closed before the reply was complete")])
def test_speech_that_breaks_off_is_an_error(tmp_path, event, reason):
    marks = []

    async def scenario():
        socket = Socket()
        socket.events.put_nowait(event and json.dumps(event))
        socket.close = AsyncMock(side_effect=ConnectionResetError(54, "gone"))
        with patch("bratan_ai.speech.connect", connected(socket)):
            stream = SpeechStream(Store(tmp_path), "fixture", lambda e, **f: marks.append((e, f)),
                                  max_seconds=1)
            await stream.open()
            with pytest.raises(AppError, match=reason):
                await stream.speak("Привет.", AsyncMock())
            await stream.close()

    asyncio.run(scenario())
    assert marks[-1][0] == "tts_close_failed" and marks[-1][1]["errno"] == 54
    assert Store(tmp_path).usage()["unsettled"] == 0


CLOSED = requests.ConnectionError(ProtocolError("Connection aborted.", OSError()))
REFUSED = requests.ConnectionError(OSError("refused"))


@pytest.mark.parametrize("method", ["get", "post"])
@pytest.mark.parametrize(("failures", "answered"), [
    ([CLOSED], True), ([CLOSED, CLOSED], False), ([REFUSED], False)])
def test_a_request_is_sent_again_once_when_its_pooled_connection_was_closed(
        monkeypatch, method, failures, answered):
    send = Mock(side_effect=[*failures, PooledResponse()])
    monkeypatch.setattr(provider.HTTP, method, send)
    monkeypatch.setattr(provider.HTTP, "get_adapter", Mock(return_value=None))
    with nullcontext() if answered else pytest.raises(requests.ConnectionError):
        getattr(provider, f"{method}_openai")("https://example.org", "key")
    assert send.call_count == len(failures) + answered


def test_a_stream_is_read_to_its_end_after_the_event_loop_has_closed():
    closed, ended = Event(), Event()

    def events():
        assert closed.wait(5)
        yield {}
        ended.set()

    async def reading():
        EventStream(events())

    asyncio.run(reading())
    closed.set()
    assert ended.wait(5)


def answering(*events):
    """OpenAI's events, in place of the connection."""
    def respond(key, body):
        for event in events:
            if isinstance(event, Exception):
                raise event
            yield event
    return respond


def streamed(tmp_path, events, items=(), **options):
    """What the provider makes of these events, and the error that ended them."""
    async def scenario():
        made, provider = [], OpenAIProvider(Store(tmp_path))
        with (patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
              patch.object(provider, "_events", events)):
            try:
                async for event in provider.stream(list(items), definitions=[], **options):
                    made.append(event)
            except AppError as error:
                return made, str(error)
        return made, None
    return asyncio.run(scenario())


@pytest.mark.parametrize(("event", "error"), [
    ({"type": "response.incomplete", "response": {}}, "The response hit its output limit"),
    ({"type": "response.failed", "response": {}}, "OpenAI could not complete the response"),
    ({"type": "error"}, "OpenAI stopped the response"),
    ({"type": "response.created"}, "OpenAI ended the connection")])
def test_a_response_that_does_not_complete_is_an_error(tmp_path, event, error):
    assert streamed(tmp_path, answering(event))[1].startswith(error)


def test_a_conversation_that_outgrows_a_request_is_refused_before_it_is_sent(tmp_path):
    made, error = streamed(tmp_path, answering(), [{"role": "user", "content": "x" * 256_000}])
    assert not made and error.startswith("The conversation is too long")


def test_a_model_without_explicit_caching_answers_a_second_request(tmp_path):
    completed = {"type": "response.completed", "response": {"output": []}}

    def events(key, body):
        if "prompt_cache_options" in body:
            raise CacheOptionsRejected
        yield {"type": "response.function_call_arguments.delta"}
        yield {"type": "response.output_text.delta", "delta": "Warm \ue200unfinished"}
        yield completed

    made, error = streamed(tmp_path, events, [{"role": "developer", "content": [
        {"type": "input_text", "text": "Rules", "prompt_cache_breakpoint": {}}]}], debug=True)
    assert error is None
    assert "".join(event for event in made if isinstance(event, str)) == "Warm unfinished"
    assert [event.label for event in made if isinstance(event, DebugFrame)] == [
        "OpenAI Responses request", "OpenAI Responses request", "OpenAI Responses output"]


@pytest.mark.parametrize(("events", "billing"), [
    ([CREATED, {"type": "error"}], "text-estimate"),
    ([AppError("OpenAI rejected the API key.")], None)])
def test_a_cache_renewal_that_openai_stops_costs_at_most_its_prompt(tmp_path, events, billing):
    store = Store(tmp_path)

    async def scenario():
        provider = OpenAIProvider(store)
        with (patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
              patch.object(provider, "_events", answering(*events)), pytest.raises(AppError)):
            await provider.renew_cache({"model": "gpt-6-luna", "input": []})

    asyncio.run(scenario())
    with store.connect() as db:
        [(settled, input_tokens)] = db.execute("SELECT settled, input_tokens FROM usage")
    assert settled and bool(input_tokens) == (billing is not None)
