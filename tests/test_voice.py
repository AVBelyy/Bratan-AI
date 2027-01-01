"""Voice settings, synthesis, and the text-agent path for microphone requests."""

import asyncio
import io
import json
import threading
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
import requests
from bratan_ai.assistant import Proposal
from bratan_ai.errors import AppError
from bratan_ai.provider import DebugFrame, ModelResult
from bratan_ai.speech import transcribe
from bratan_ai.store import Store, charged_to
from bratan_ai.voice import VoiceConversation, VoiceTurn, recent
from bratan_ai.web import create_app
from openai_prices import price
from starlette.websockets import WebSocket, WebSocketState
from test_app import HTTP
from test_consent import Home
from test_protocol import FakeSocket


def browser():
    return SimpleNamespace(
        client_state=WebSocketState.CONNECTED, send_json=AsyncMock(), send_bytes=AsyncMock()
    )


async def spoken_turn(session, text):
    """One confirmed utterance in the order a voice call runs it: begin() and answer() start
    speculatively behind the write gate, commit() opens the journal turn and releases the
    gate, and finish() saves the answer."""
    async with charged_to(session.turn_spending()):
        turn = session.begin(VoiceTurn(text=text))
        answer = asyncio.create_task(session.answer(turn))
        await session.commit(turn)
        await answer
        await session.finish(turn)
    return turn


def test_voice_settings_are_validated_and_survive_restart(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            http = HTTP(app)
            assert (
                await http.post(
                    "/api/settings",
                    {
                        "live_idle_seconds": 3,
                        "live_max_seconds": 600,
                        "live_pause_ms": 4000,
                        "reply_voice": " Marin ",
                    },
                )
            )[0] == 200
            for body in [
                {"live_idle_seconds": True},
                {"live_idle_seconds": 2},
                {"live_max_seconds": 45},
                {"live_max_seconds": 3601},
                {"live_pause_ms": True},
                {"live_pause_ms": 0},
                {"live_pause_ms": 15001},
            ]:
                assert (await http.post("/api/settings", body))[0] == 400
        assert Store(tmp_path).settings()["live_idle_seconds"] == 3
        assert Store(tmp_path).settings()["live_max_seconds"] == 600
        assert Store(tmp_path).settings()["live_pause_ms"] == 4000
        assert Store(tmp_path).settings()["reply_voice"] == "marin"

    asyncio.run(scenario())


class SpeechSocket(FakeSocket):
    closed = False

    async def close(self):
        self.closed = True


def test_realtime_renderer_delivers_audio_and_settles_usage(tmp_path):
    from bratan_ai.speech import stream_reply

    async def scenario():
        store = Store(tmp_path)
        # A custom speech model is priced at what OpenAI charges for it.
        price(store, {"custom:realtime": {"text_input": 1.2, "text_output": 4.8,
                                          "audio_output": 40}})
        upstream = SpeechSocket()
        upstream.put({"type": "response.output_audio.delta", "delta": "YWJjZA=="})
        upstream.put({"type": "response.done", "response": {
            "status": "completed",
            "usage": {"input_tokens": 20, "output_tokens": 10,
                      "output_token_details": {"audio_tokens": 8}},
        }})

        async def connect(url, **_kwargs):
            assert url.endswith("?model=custom%3Arealtime")
            return upstream

        emit = AsyncMock()
        with patch("bratan_ai.speech.connect", connect):
            await stream_reply(store, "fixture", "Привет.", emit, model="custom:realtime")
        emit.assert_awaited_once_with(b"abcd")
        request = json.loads(upstream.sent[0])["response"]
        assert request["conversation"] == "none"
        assert request["audio"]["output"]["format"] == {"type": "audio/pcm", "rate": 24000}
        assert request["input"][0]["content"][0]["text"] == "Привет."
        # OpenAI's prices for the model that spoke: text in, text and audio out.
        assert store.spending_history()["daily_breakdown"] == {
            "speech_reported": round(20 * 1.2 + 2 * 4.8 + 8 * 40)}
        assert store.usage()["unsettled"] == 0
        assert upstream.closed

    asyncio.run(scenario())


def test_a_finished_reply_is_spoken_part_by_part_on_one_connection(tmp_path):
    from bratan_ai.speech import SPEECH_PART_LIMIT, speech_parts, stream_reply

    reply = " ".join(f"This is sentence number {index}." for index in range(20))
    parts = list(speech_parts(reply))
    assert len(parts) == 2

    async def scenario():
        store = Store(tmp_path)
        upstream = SpeechSocket()
        connections = []

        async def connect(*_args, **_kwargs):
            connections.append(upstream)
            return upstream

        async def send(data):
            upstream.sent.append(data)
            number = len(upstream.sent)
            # The first part runs out of tokens; its audio is kept and the next part follows.
            upstream.put({"type": "response.output_audio.delta",
                          "delta": "cGFydA==" if number == 1 else "ZnVsbA=="})
            upstream.put({"type": "response.done", "response": (
                {"status": "incomplete", "status_details": {"reason": "max_output_tokens"}}
                if number == 1 else {"status": "completed"})})

        upstream.send = send
        emit = AsyncMock()
        with patch("bratan_ai.speech.connect", connect):
            await stream_reply(store, "fixture", reply, emit)
        assert [call.args[0] for call in emit.await_args_list] == [b"part", b"full"]
        requests = [json.loads(raw)["response"] for raw in upstream.sent]
        assert [item["input"][0]["content"][0]["text"] for item in requests] == parts
        assert all(len(part) <= SPEECH_PART_LIMIT for part in parts)
        assert connections == [upstream] and upstream.closed
        assert store.usage()["unsettled"] == 0

    asyncio.run(scenario())


def test_finished_speech_keeps_inline_link_labels_and_skips_urls():
    from bratan_ai.speech import SpeechText, speech_parts

    text = "Это [Eataly](https://example.org/eataly_(cafe)) в Нью-Йорке. <https://example.org>"
    assert list(speech_parts(text)) == ["Это Eataly в Нью-Йорке."]

    spoken = SpeechText()
    parts = [spoken.feed(char) for char in "Детали на https://example.org/openings (в архиве)."]
    parts.append(spoken.flush())
    assert " ".join("".join(parts).split()) == "Детали на (в архиве)."


def test_bare_link_citations_after_a_reply_leave_nothing_to_say():
    """A web search reply ended in bare URLs: their separator was spoken as a stray sound."""
    from bratan_ai.speech import SpeechText, speech_parts
    from bratan_ai.streaming import SentenceChunker

    said = "Рядом есть **Cafe Uno** — 12 Main St и **Cafe Due** — 40 Main St."
    reply = (f"{said} (https://example.org/places/cafe-uno?utm_source=openai; "
             "https://example.net/2025/11/13/coffee-spots?utm_source=openai)")
    assert list(speech_parts(reply)) == [said]
    for size in (1, 7, 40):  # the voice call speaks the reply as the agent streams it
        spoken, chunker, segments = SpeechText(), SentenceChunker(), []
        for start in range(0, len(reply), size):
            segments += chunker.feed(spoken.feed(reply[start:start + size]))
        segments += chunker.feed(spoken.flush()) + chunker.flush()
        assert segments == [said]


@pytest.mark.parametrize("sources", [
    " (https://example.org/a, https://example.org/b)",
    " (<https://example.org/a>; <https://example.org/b>)",
    " ([Example](https://example.org/a); https://example.org/b?x=1;y=2)",
    " (https://en.wikipedia.org/wiki/Coffee_(drink))",
    " (https://example.org/a — https://example.org/b)",
    " ([Example](https://example.org/a) · [Other one](https://example.org/b_(c)))",
    " (https://example.org/a https://example.org/b)",
    " (Источник: [Example](https://example.org/a))",
    " (Sources consulted: https://example.org/a; [Example](https://example.org/b))",
])
def test_sources_in_brackets_stay_out_of_speech(sources):
    from bratan_ai.speech import SpeechText, speech_text

    for text, said in ((f"Кафе открыто до восьми.{sources}", "Кафе открыто до восьми."),
                       (f"Кафе (у парка){sources} открыто.", "Кафе (у парка) открыто.")):
        assert speech_text(text) == said
        spoken = SpeechText()  # A voice call has the reply letter by letter.
        parts = [spoken.feed(char) for char in text]
        assert "".join([*parts, spoken.flush()]).split() == said.split()


@pytest.mark.parametrize(("text", "said"), [
    ("(подробнее в [архиве](https://example.org/a))", "(подробнее в архиве)"),
    ("(с 9:00, [вход](https://example.org/a) свободный)", "(с 9:00, вход свободный)"),
    ("(билет 20 $: [касса](https://example.org/a))", "(билет 20 $: касса)"),
    ("(адрес: Main St, [карта](https://example.org/a))", "(адрес: Main St, карта)"),
    ("([касса](https://example.org/a) и [вход](https://example.org/b))", "(касса и вход)"),
])
def test_brackets_with_words_of_their_own_are_spoken(text, said):
    from bratan_ai.speech import speech_text

    assert speech_text(text) == said


def test_long_speech_keeps_all_sentences_after_the_former_limit():
    from bratan_ai.speech import SPEECH_PART_LIMIT, speech_parts

    text = " ".join(f"This is sentence number {index}." for index in range(80))
    parts = list(speech_parts(text))
    assert all(len(part) <= SPEECH_PART_LIMIT and part.endswith(".") for part in parts)
    assert " ".join(parts) == text


@pytest.mark.parametrize(("detected", "text"), [
    ([{"code": "ru"}], "Как дела?"),
    ([{"code": "ru"}, {"code": "en"}], "Включи floor lamp."),
    ([{"code": "uk"}], "Як у тебе справи?"),
    ([{"code": "cmn"}], "你好，你今天好吗？"),
    ([{"code": "sr"}], "Како си?"),
    ([], "Hello."),
])
def test_transcription_preserves_languages_and_pcm_with_a_soft_prior(tmp_path, detected, text):
    from bratan_ai.speech import _transcribe

    store = Store(tmp_path)
    pcm = b"\x13\x07" * 16000
    response = MagicMock(status_code=200)
    response.__enter__.return_value = response
    response.json.return_value = {"text": text, "languages": detected}
    with patch("bratan_ai.speech.post_openai", return_value=response) as post:
        client = Mock(post=post)
        # Until the home lists its languages, recognition favors none.
        assert _transcribe(store, "fixture", pcm, 16000, "gpt-transcribe") == text
        neutral = client.post.call_args.kwargs["data"]
        assert "languages[]" not in neutral and "common here" not in neutral["prompt"]
        assert "original language and script" in neutral["prompt"]
        store.save_settings(languages="uk,zh")
        assert _transcribe(store, "fixture", pcm, 16000, "gpt-transcribe") == text
        assert _transcribe(store, "fixture", pcm, 16000, "different-transcriber") == text
        alternate = client.post.call_args.kwargs["data"]
        assert alternate["model"] == "different-transcriber"
        assert "languages[]" not in alternate
    request = client.post.call_args_list[1].kwargs
    assert request["data"]["languages[]"] == ["uk", "zh"]
    assert "language" not in request["data"]
    assert "Languages common here: uk, zh." in request["data"]["prompt"]
    assert "only when the audio is ambiguous" in request["data"]["prompt"]
    with wave.open(io.BytesIO(request["files"]["file"][1])) as recording:
        assert recording.getframerate() == 16000
        assert recording.readframes(16000) == pcm
    assert store.usage()["unsettled"] == 0


def test_bare_yes_uses_prior_clarification_and_original_full_request(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            questions = []

            class ConfirmMemory:
                async def stream(self, items, *args, **kwargs):
                    if any(i.get("type") == "function_call_output" for i in items):
                        yield "Saved."
                        yield ModelResult([])
                        return
                    question = [i["content"] for i in items if i.get("role") == "user"][-1]
                    questions.append(question)
                    if len(questions) == 1:
                        yield "Should I remember the office sensor as your default?"
                        yield ModelResult([])
                    else:
                        assert question == "Да"
                        assert any(
                            "remember my default sensor" in str(i.get("content"))
                            for i in items[:-1]
                        )
                        assert any("Should I remember" in str(i.get("content")) for i in items)
                        yield ModelResult(
                            [
                                {
                                    "type": "function_call",
                                    "name": "propose_memory",
                                    "call_id": "yes",
                                    "arguments": json.dumps(
                                        {"text": "Default sensor is in the office."}
                                    ),
                                }
                            ]
                        )

            runtime.home, runtime.provider = Home(), ConfirmMemory()
            thread = runtime.journal.create("reader")["id"]
            session = VoiceConversation(browser(), runtime, "reader", thread_id=thread)
            await spoken_turn(session, "Please remember my default sensor is in the office.")
            await spoken_turn(session, "Да")
            assert len(runtime.knowledge.view("reader")["memories"]) == 1
            assert runtime.journal.page(thread, "reader")["turns"][-1]["response"] == "Saved."

    asyncio.run(scenario())


def test_backend_exception_reports_terminal_result_and_next_turn_keeps_request(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime

            class FailingModel:
                async def stream(self, *args, **kwargs):
                    raise RuntimeError("fixture failure")
                    yield ModelResult([])

            runtime.home, runtime.provider = Home(), FailingModel()
            thread = runtime.journal.create("reader")["id"]
            session = VoiceConversation(browser(), runtime, "reader", thread_id=thread)
            await spoken_turn(session, "Remember the default sensor")
            result = next(
                c.args[0]["value"]
                for c in session.browser.send_json.call_args_list
                if c.args[0]["type"] == "turn_result"
            )
            assert result["status"] == "interrupted"
            assert "failed" in result["text"]
            _, context = runtime.journal.start(thread, "reader", "text", "What happened?", "two")
            assert any(i.get("content") == "Remember the default sensor" for i in context)
            assert any("failed" in str(i.get("content")) for i in context)

    asyncio.run(scenario())


def test_an_answer_outlives_the_page_that_asked_for_it(tmp_path):
    """Starlette refuses every send after the one that found the connection closed."""
    async def closed(message):
        raise OSError

    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            page = WebSocket({"type": "websocket"}, None, closed)
            page.client_state = page.application_state = WebSocketState.CONNECTED
            thread = runtime.journal.create("reader")["id"]
            session = VoiceConversation(page, runtime, "reader", thread_id=thread, debug=True)
            await spoken_turn(session, "How are you?")
            [turn] = runtime.journal.page(thread, "reader")["turns"]
            assert turn["status"] == "complete" and "failed" not in turn["response"]

    asyncio.run(scenario())


def test_home_changes_and_the_reply_do_not_wait_for_a_turns_traces(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            thread = runtime.journal.create("reader")["id"]
            session = VoiceConversation(browser(), runtime, "reader", thread_id=thread)
            turn = session.begin(VoiceTurn(text="Turn on the light"))
            save, disk = runtime.journal.append_traces, threading.Event()

            def slow_disk(*args):
                assert disk.wait(5)
                save(*args)

            with patch.object(runtime.journal, "append_traces", slow_disk):
                await session.capture(turn, {"label": "first"})
                await session.capture(turn, {"label": "second"})
                made = [created for created, _ in turn.frames]
                async with asyncio.timeout(1):
                    await session.commit(turn)
                assert turn.gate.is_set()
                await session.capture(turn, {"label": "third"})
                disk.set()
                await session.frames_saved(turn)
            # A dashboard that does not show traces gets the words alone.
            assert [sent.args[0]["type"] for sent in session.browser.send_json.mock_calls] == [
                "input"]
            with runtime.store.connect() as db:
                rows = db.execute("SELECT created, payload FROM trace_event WHERE turn_id=? "
                                  "ORDER BY id", (turn.turn_id,)).fetchall()
            assert [json.loads(row["payload"])["label"] for row in rows] == [
                "first", "second", "third"]
            # A frame keeps the time it was made, not the time the turn was confirmed.
            assert [row["created"] for row in rows[:2]] == made

    asyncio.run(scenario())


def test_a_slow_dashboard_gets_the_words_first_and_then_every_frame_in_order(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            sent, ready = [], asyncio.Event()

            async def send(message):
                sent.append(message)
                await ready.wait()

            page = browser()
            page.send_json = send
            thread = runtime.journal.create("reader")["id"]
            session = VoiceConversation(page, runtime, "reader", thread_id=thread, debug=True)
            turn = session.begin(VoiceTurn(text="Turn on the light"))
            await session.capture(turn, {"label": "early"})
            [(made, _)] = turn.frames
            commit = asyncio.create_task(session.commit(turn))
            await asyncio.sleep(0)
            later = asyncio.create_task(session.capture(turn, {"label": "later"}))
            await asyncio.sleep(0)
            assert [message["type"] for message in sent] == ["input"]
            ready.set()
            await asyncio.gather(commit, later)
            assert [message["value"].get("label") for message in sent] == [None, "early", "later"]
            assert sent[1]["value"]["created"] == made
            await session.frames_saved(turn)

    asyncio.run(scenario())


def test_reply_voice_is_checked_with_openai_when_it_changes(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            app.state.runtime.demo = False  # the demo skips the OpenAI check
            http = HTTP(app)
            checks = []

            async def check_voice(key, voice, *, model):
                checks.append((voice, model))
                if voice != "marin":
                    return "Invalid value: 'onyx'. Supported values are: 'marin' and 'cedar'."
                return None

            with (
                patch("bratan_ai.web_settings.check_voice", check_voice),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                status, content = await http.post("/api/settings", {"reply_voice": "onyx"})
                assert status == 400
                assert "Supported values are: 'marin' and 'cedar'" in json.loads(content)["error"]
                assert (await http.post("/api/settings", {"reply_voice": " Marin "}))[0] == 200
                assert (await http.post("/api/settings", {"tts_model": "other-realtime"}))[0] == 200
                assert (await http.post("/api/settings", {"live_pause_ms": 2000}))[0] == 200
                assert (await http.post("/api/settings", {"reply_voice": "two words"}))[0] == 400
            assert checks == [
                ("onyx", "gpt-realtime-2.1-mini"), ("marin", "gpt-realtime-2.1-mini"),
                ("marin", "other-realtime"),
            ]
        assert Store(tmp_path).settings()["reply_voice"] == "marin"

    asyncio.run(scenario())


def test_languages_are_checked_with_openai_and_stop_words_are_kept_as_written(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            app.state.runtime.demo = False  # the demo skips the OpenAI check
            http = HTTP(app)
            checks = []

            async def check_languages(key, languages):
                checks.append(languages)
                unknown = [code for code in languages if code not in ("en", "es", "uk", "zh")]
                return f"Invalid value: '{unknown[0]}'." if unknown else None

            with (
                patch("bratan_ai.web_settings.check_languages", check_languages),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                _, content = await http.request("/api/status")
                saved = json.loads(content)["settings"]
                # Nothing is assumed about a new home's languages or words.
                assert (saved["languages"], saved["stop_words"]) == ([], [])
                status, content = await http.post("/api/settings", {"languages": "uk, xx"})
                assert status == 400 and "Invalid value: 'xx'." in json.loads(content)["error"]
                assert (await http.post("/api/settings", {"languages": " UK; zh  uk"}))[0] == 200
                # Unchanged languages are not checked again.
                assert (await http.post("/api/settings", {"languages": "uk,zh",
                                                          "live_pause_ms": 2000}))[0] == 200
                assert (await http.post("/api/settings", {"languages": "Ukrainian"}))[0] == 400
                assert (await http.post("/api/settings",
                                        {"stop_words": " Стоп, stop ,стоп, 停 "}))[0] == 200
                for words in ("!!!", "w" * 41, ",".join(f"w{n}" for n in range(11)), 7):
                    assert (await http.post("/api/settings", {"stop_words": words}))[0] == 400
            assert checks == [["uk", "xx"], ["uk", "zh"]]
            settings = Store(tmp_path).settings()
            assert settings["languages"] == ["uk", "zh"]
            assert settings["stop_words"] == ["Стоп", "stop", "停"]
            assert (await http.post("/api/settings", {"languages": "", "stop_words": ""}))[0] == 200
            assert Store(tmp_path).settings()["languages"] == []

    asyncio.run(scenario())


@pytest.mark.parametrize(("reply", "reason"), [
    ({"type": "session.updated"}, None),
    ({"type": "error", "error": {"code": "invalid_value", "message": "Invalid value: 'onyx'."}},
     "Invalid value: 'onyx'."),
])
def test_check_voice_asks_openai_without_requesting_audio(reply, reason):
    from bratan_ai.speech import check_voice

    class Socket:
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

    socket = Socket()
    with patch("bratan_ai.speech.connect", lambda *args, **kwargs: socket):
        assert asyncio.run(check_voice("fixture", "onyx")) == reason
    assert [event["type"] for event in socket.sent] == ["session.update"]
    assert socket.sent[0]["session"]["audio"]["output"]["voice"] == "onyx"


def test_an_unsaved_call_forgets_its_oldest_exchange_first():
    said = [{"role": role, "content": str(number) * 9_000}
            for number, role in enumerate(["user", "assistant"] * 2)]
    assert recent(said) == said[2:] and recent(said[:2]) == said[:2]


@pytest.mark.parametrize(("case", "status", "said"), [
    ("silent", "complete", "No answer was returned. Please try again."),
    ("unclear", "complete", "Which one?"),
    ("deleted before", "interrupted", "This conversation is unavailable."),
    ("deleted during", "interrupted", "This conversation was deleted during the request."),
    ("uncounted", "complete", "Done."),
])
def test_what_a_spoken_turn_reports_when_something_goes_wrong(
        tmp_path, case, status, said):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            thread = runtime.journal.create("reader")["id"]
            session = VoiceConversation(browser(), runtime, "reader", thread_id=thread, debug=True)

            class Model:
                async def stream(self, *_, **__):
                    if case == "unclear":
                        turn.tools.clarification = {"question": said}
                    elif case == "deleted during":
                        turn.tools.proposal = Proposal(Home().power, "on", "reader", 0)
                        runtime.journal.edit(thread, "reader", "delete")
                    yield DebugFrame("OpenAI Responses output", [])
                    if case != "silent":
                        yield said
                    yield ModelResult([])

            runtime.home, runtime.provider = Home(), Model()
            if case == "deleted before":
                runtime.journal.edit(thread, "reader", "delete")
            elif case == "uncounted":
                runtime.store.assign = Mock(side_effect=[None, AppError("Not available.", 503)])
            turn = session.begin(VoiceTurn(text="Turn it on"))
            async with charged_to(session.turn_spending()):
                for _ in range(2):  # Only the first counts.
                    await session.commit(turn)
            await session.answer(turn)
            await session.finish(turn)
            await session.frames_saved(turn)
            [result] = [call.args[0]["value"] for call in session.browser.send_json.call_args_list
                        if call.args[0]["type"] == "turn_result"]
            assert (result["status"], result["text"]) == (status, said)
            if case == "unclear":
                assert runtime.journal.latest_home_clarification(thread, "reader")

    asyncio.run(scenario())


def uploaded(status, body):
    response = requests.Response()
    response.status_code, response._content = status, json.dumps(body).encode()
    response._content_consumed = True
    return response


@pytest.mark.parametrize(("response", "heard", "cost", "why"), [
    (uploaded(200, {"text": " Hi ", "usage": {"type": "duration", "seconds": 2}}), "Hi", 150, []),
    (uploaded(200, {"text": None}), "returned an invalid result", 75, ["bad_answer"]),
    (uploaded(401, {}), "could not transcribe", 0, ["error status=401"]),
    (requests.ConnectionError("offline"), "could not transcribe", 75,
     ["connection error=ConnectionError"])])
def test_an_upload_costs_what_openai_reports_and_nothing_when_refused(
        tmp_path, caplog, response, heard, cost, why):
    store = Store(tmp_path)
    price(store)
    with patch("bratan_ai.speech.post_openai", side_effect=[response]):
        upload = transcribe(store, "fixture", bytes(32_000), 16_000)  # One second.
        if heard == "Hi":
            assert asyncio.run(upload) == heard
        else:
            with pytest.raises(AppError, match=heard):
                asyncio.run(upload)
    assert store.usage()["daily"] == cost and store.usage()["unsettled"] == 0
    assert [record.getMessage() for record in caplog.records] == [
        "provider event=failed provider=openai component=stt model=gpt-transcribe reason=" + reason
        for reason in why]
