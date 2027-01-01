"""The agent's requests over a standing WebSocket to OpenAI, or over HTTP when it cannot serve."""

import asyncio
import json
import logging
import sqlite3
from contextlib import asynccontextmanager, closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread

import pytest
from bratan_ai import model_socket
from bratan_ai.assistant import HomeTools, reply
from bratan_ai.errors import AppError
from bratan_ai.provider import (
    RESPONSES,
    ROUND_LOG,
    CacheOptionsRejected,
    ModelResult,
    OpenAIProvider,
    RoundTiming,
)
from bratan_ai.store import SPENDING, SpendingTab, Store, charged_to
from openai_prices import price
from test_consent import Home
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

USAGE = {"input_tokens": 1000, "output_tokens": 10,
         "input_tokens_details": {"cached_tokens": 900, "cache_write_tokens": 0}}
KEY, OTHER_KEY = "sk-example-" + "0" * 20, "sk-example-" + "1" * 20
TOOLS = [{"type": "function", "name": "read_home", "parameters": {"type": "object"}}]


def message(text):
    return {"type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": text}]}


def said(text, usage=USAGE):
    """The events of a response that says the text."""
    return [{"type": "response.output_text.delta", "delta": text},
            {"type": "response.completed", "response": {"output": [message(text)],
                                                        "usage": usage}}]


class OpenAI:
    """OpenAI's side. Over the connection it keeps the latest response of each lane, with the
    items before it, and nothing after the connection closes (WebSocket guide, December 2026)."""

    def __init__(self):
        self.connections, self.sockets, self.keys = [], [], []  # One entry for each connection.
        self.context = []  # All that the model is given for each answer over the connection.
        self.posted = []  # The requests over HTTP.
        self.marks = True  # Whether the model knows cache marks.
        self.starts = asyncio.Event()
        self.starts.set()
        self.numbers = iter(range(1, 1000))

    async def answer(self, request, socket):
        """The events of an answer over the connection; a test puts its own in place."""
        for event in said("Hi."):
            yield event

    def http(self, key, body):
        self.posted.append(body)
        if not self.marks and "prompt_cache_options" in body:
            raise CacheOptionsRejected
        yield from said("Hi over HTTP.")

    async def handle(self, socket):
        self.connections.append([])
        self.sockets.append(socket)
        self.keys.append(socket.request.headers["Authorization"])
        held, received, lanes = {}, self.connections[-1], {}

        async def respond(request, before):
            lane = request["stream_id"]
            identity = f"resp_{next(self.numbers)}"

            async def tell(event):
                await socket.send(json.dumps({**event, "stream_id": lane}))

            async with before:  # A lane answers its requests in order.
                if not self.marks and "prompt_cache_options" in request:
                    await tell({"type": "error", "status": 400, "error": {
                        "code": "invalid_parameter", "param": "prompt_cache_options"}})
                    return
                if request.get("generate") is False:
                    await self.starts.wait()
                previous = request.get("previous_response_id")
                known = next((items for known, items in held.values() if known == previous), None)
                if previous and known is None:
                    await tell({"type": "error", "status": 400, "error": {
                        "code": "previous_response_not_found", "param": "previous_response_id"}})
                    return
                items = [*(known or []), *request["input"]]
                await tell({"type": "response.created", "response": {"id": identity}})
                await tell({"type": "response.in_progress", "response": {"id": identity}})
                if request.get("generate") is False:
                    held[lane] = identity, items
                    await tell({"type": "response.completed", "response": {
                        "id": identity, "output": [], "usage": USAGE}})
                    return
                self.context.append({**request, "input": items})
                async for event in self.answer(request, socket):
                    if event["type"] == "response.completed":
                        held[lane] = identity, [*items, *event["response"]["output"]]
                        event["response"]["id"] = identity
                    await tell(event)

        answers = []
        try:
            async for raw in socket:
                request = json.loads(raw)
                received.append(request)
                lock = lanes.setdefault(request["stream_id"], asyncio.Lock())
                assert len(lanes) <= 32
                answers.append(asyncio.create_task(respond(request, lock)))
        except ConnectionClosed:
            pass
        finally:
            for answer in answers:
                answer.cancel()
            await asyncio.gather(*answers, return_exceptions=True)

    def asked(self, number=-1):
        """The requests for answers that a connection got; the others gave it a start."""
        return [r for r in self.connections[number] if r.get("generate") is not False]

    def given(self, number=-1):
        return [r for r in self.connections[number] if r.get("generate") is False]


@asynccontextmanager
async def model(tmp_path, monkeypatch):
    """A provider whose connection leads to a server like OpenAI's: (provider, server)."""
    openai = OpenAI()
    store = Store(tmp_path)
    price(store)
    store.replace_key(KEY)
    provider = OpenAIProvider(store)
    monkeypatch.setattr(provider, "_events", openai.http)
    monkeypatch.setattr(model_socket, "connect", connect)
    monkeypatch.setattr("bratan_ai.provider.OPENAI.open", lambda address: None)
    async with serve(openai.handle, "127.0.0.1", 0, close_timeout=0.2) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(model_socket, "SOCKET", f"ws://127.0.0.1:{port}")
        try:
            yield provider, openai
        finally:
            await provider.close()


def items(question="How warm is it?", catalog="example catalog"):
    return [{"role": "developer", "content": [{
                "type": "input_text", "text": catalog,
                "prompt_cache_breakpoint": {"mode": "explicit"}}]},
            {"role": "developer", "content": "It is noon."},
            {"role": "user", "content": question}]


class Answer:
    """What one request gave: its words, its output and its timing line."""

    def __init__(self):
        self.words, self.output, self.timing = [], None, None


async def ask(provider, *args, definitions=TOOLS, **kwargs):
    answer = Answer()
    async for event in provider.stream(items(*args, **kwargs), definitions=definitions):
        if isinstance(event, str):
            answer.words.append(event)
        elif isinstance(event, ModelResult):
            answer.output = event.output
        elif isinstance(event, RoundTiming):
            answer.timing = event.data
    return answer


async def until(condition):
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.002)


async def connected(provider):
    await until(lambda: provider.socket.outbox is not None)


async def ready(provider):
    """The connection holds the latest request's start."""
    await until(lambda: provider.socket.root is not None)


def receipts(provider):
    with closing(sqlite3.connect(provider.store.path)) as db, db:
        return db.execute("SELECT input_tokens, output_tokens, billing, settled, thread_id "
                          "FROM usage ORDER BY id").fetchall()


CHARGED = (1000, 10, "", 1, None)


def estimated(receipt):
    """OpenAI took the request but never said what it used: its whole prompt counts."""
    return receipt[1:4] == (0, "text-estimate", 1) and 50 < receipt[0] < 1000


def test_a_request_gives_only_what_follows_the_start(tmp_path, monkeypatch):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            first = await ask(provider)
            assert first.words == ["Hi over HTTP."] and first.timing["transport"] is None
            await ready(provider)
            second = await ask(provider, "And how humid?")
            assert second.words == ["Hi."] and second.output == [message("Hi.")]
            [body], [request] = openai.posted, openai.asked()
            assert request["input"] == items("And how humid?")[1:] and "stream" not in request
            assert openai.keys == [f"Bearer {KEY}"]
            # The model is given exactly what it would have been given over HTTP.
            transport = {"type", "stream", "stream_id", "previous_response_id"}
            [given] = openai.context
            assert ({name: value for name, value in given.items() if name not in transport}
                    == {**{name: value for name, value in body.items() if name not in transport},
                        "input": [body["input"][0], *items("And how humid?")]})
            timing = second.timing
            assert timing["transport"] == "websocket" and timing["outcome"] == "completed"
            assert timing["request_id"].startswith("resp_") and timing["input_tokens"] == 1000
            assert 0 <= timing["headers_ms"] <= timing["first_token_ms"] <= timing["done_ms"]
            # The start costs nothing, and the answer what OpenAI reported.
            assert [row[:4] for row in receipts(provider)] == [CHARGED[:4]] * 2

    asyncio.run(scenario())


def test_speech_opens_the_connection_with_the_start_of_the_latest_request(
        tmp_path, monkeypatch, caplog):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            monkeypatch.setattr("bratan_ai.provider.OPENAI.open", (opened := []).append)
            provider.warm()  # No request is known yet: only the connections open.
            assert opened == [RESPONSES]
            await connected(provider)
            assert (await ask(provider)).words == ["Hi."]
            await ready(provider)
            assert len(openai.connections) == len(openai.given()) == 1
            # It closes after some quiet minutes, which are no silence on an answer,
            with monkeypatch.context() as patched:
                patched.setattr(model_socket, "QUIET_SECONDS", 0)
                patched.setattr(model_socket, "EVENT_SECONDS", 0)
                await until(provider.socket.task.done)
            # and opens again when someone speaks, before there is a request.
            provider.warm()
            await ready(provider)
            assert openai.given(0) == openai.given(1) and not openai.asked()
            assert (await ask(provider)).words == ["Hi."]
            assert not openai.posted and len(openai.connections) == 2

    monkeypatch.setattr(model_socket, "CHECK_SECONDS", 0.01)
    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    assert caplog.text.count("socket_opened") == 2 == caplog.text.count("socket_ready")
    assert caplog.text.count("socket_closed") == 1 and "socket_failed" not in caplog.text


def test_a_request_with_another_start_goes_whole_once(tmp_path, monkeypatch):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            provider.warm()
            await connected(provider)
            more = [*TOOLS, {**TOOLS[0], "name": "control_home"}]
            changes = [dict(), dict(catalog="another catalog"), dict(definitions=more),
                       dict(definitions=more)]
            for number, change in enumerate(changes, 1):
                if number == len(changes):
                    provider.store.save_settings(model="gpt-example")
                assert (await ask(provider, **change)).words == ["Hi."]
                await ready(provider)
                assert (await ask(provider, **change)).words == ["Hi."]
                # OpenAI got it whole, then its start, and what follows that with the next one.
                whole, start, rest = openai.connections[0][-3:]
                assert "previous_response_id" not in whole and rest["previous_response_id"]
                assert start["generate"] is False
                assert whole["input"] == [*start["input"], *rest["input"]]
                assert len(openai.given()) == number
                # Either way the model is given the same.
                assert openai.context[-1]["input"] == openai.context[-2]["input"]
            assert openai.context[-1]["model"] == "gpt-example"
            assert openai.context[2]["input"][1]["content"][0]["text"] == "another catalog"
            assert len(openai.connections) == 1 and not openai.posted

    asyncio.run(scenario())


def test_a_start_that_changes_again_on_its_way_is_not_mistaken_for_the_next(
        tmp_path, monkeypatch):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            openai.starts.clear()
            await ask(provider, catalog="first")
            await until(lambda: openai.connections and openai.given())
            await ask(provider, catalog="second")
            await until(lambda: len(openai.given()) == 2)
            told = []
            take = provider.socket.take

            def noted(event):
                take(event)
                told.append((event["type"], provider.socket.root))

            monkeypatch.setattr(provider.socket, "take", noted)
            openai.starts.set()
            await ready(provider)
            ends = [root for kind, root in told if kind == "response.completed"]
            assert ends[0] is None and ends[1] is not None
            assert (await ask(provider, catalog="second")).words == ["Hi."]
            assert openai.context[0]["input"][1]["content"][0]["text"] == "second"

    asyncio.run(scenario())


def test_the_app_may_reuse_and_change_what_it_sent(tmp_path, monkeypatch):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            provider.warm()
            await connected(provider)
            context, definitions = items(), [dict(TOOLS[0])]

            async def given():
                async for _ in provider.stream(context, definitions=definitions):
                    pass
                await ready(provider)
                [*_, asked] = openai.context
                assert "previous_response_id" not in asked  # It had another start.
                return asked["input"][1]["content"][0]["text"], asked["tools"][0]["name"]

            assert await given() == ("example catalog", "read_home")
            context[0]["content"][0]["text"] = "a changed catalog"
            assert await given() == ("a changed catalog", "read_home")
            definitions[0]["name"] = "another_tool"
            assert await given() == ("a changed catalog", "another_tool")

    asyncio.run(scenario())


def test_a_request_without_a_start_goes_whole_and_gives_none(tmp_path, monkeypatch):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            await ask(provider)
            await ready(provider)
            words = [event async for event in provider.stream(items()[-1:], definitions=[])
                     if isinstance(event, str)]
            assert words == ["Hi."] and len(openai.given()) == 1
            [asked] = openai.asked()
            assert asked["input"][1:] == items()[-1:] and "previous_response_id" not in asked
            assert (await ask(provider)).words == ["Hi."]  # The one that it holds still counts.
            assert openai.asked()[-1]["previous_response_id"]

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["image", "cache renewal"])
def test_other_requests_go_over_http(tmp_path, monkeypatch, kind):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            await ask(provider)
            await ready(provider)
            if kind == "cache renewal":
                await provider.renew_cache(openai.posted[0])
            else:
                async for _ in provider.stream([*items(), {"role": "user", "content": [
                        {"type": "input_image", "image_url": "data:example"}]}], definitions=TOOLS):
                    pass
            assert len(openai.posted) == 2 and not openai.asked()
            assert (await ask(provider)).words == ["Hi."]

    asyncio.run(scenario())


def test_maps_results_stay_out_of_the_connections_memory(tmp_path, monkeypatch):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            provider.store.save_settings(maps_llm_verified=1)
            await ask(provider)
            await ready(provider)
            looked_up = [*items(), {"type": "function_call", "call_id": "call-1",
                                    "name": "search_places", "arguments": "{}"},
                         {"type": "function_call_output", "call_id": "call-1",
                          "output": json.dumps({"data": {"places": ["Example Cafe"]}})}]
            async for _ in provider.stream(looked_up, definitions=TOOLS):
                pass
            assert "Example Cafe" in json.dumps(openai.posted[1])
            assert "Example Cafe" not in json.dumps(openai.connections)

    asyncio.run(scenario())


FAILED = {"type": "response.failed", "response": {"error": {"code": "server_error"}}}


@pytest.mark.parametrize(("trouble", "reason"), [
    ("the start is gone", "previous_response_not_found"), ("an error", "rate_limit_exceeded"),
    ("a failed response", "server_error"), ("closed", "closed"), ("silent", "timeout")])
def test_a_request_without_an_answer_goes_over_http(tmp_path, monkeypatch, caplog, trouble,
                                                    reason):
    marks = []

    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            async def answer(request, socket):
                if trouble == "an error":
                    yield {"type": "error", "status": 429,
                           "error": {"code": "rate_limit_exceeded"}}
                elif trouble == "a failed response":
                    yield FAILED
                elif trouble == "closed":
                    await socket.close(1012)
                else:
                    await asyncio.Event().wait()

            openai.answer = answer
            await ask(provider)
            await ready(provider)
            take = provider.socket.take
            if trouble == "the start is gone":
                provider.socket.root = "resp_0"
            if trouble == "silent":
                monkeypatch.setattr(model_socket, "ACCEPT_SECONDS", 0.05)
                monkeypatch.setattr(model_socket, "EVENT_SECONDS", 0.1)
                monkeypatch.setattr(provider.socket, "take", lambda event: None)
            ROUND_LOG.set(lambda event, **fields: marks.append((event, fields)))
            async with asyncio.timeout(1):
                answered = await ask(provider)
            assert answered.words == ["Hi over HTTP."] and len(openai.posted) == 2
            assert answered.output == [message("Hi over HTTP.")]
            first, unanswered, again = receipts(provider)
            assert first == again == CHARGED
            assert {"the start is gone": unanswered[:4] == (0, 0, "", 1),  # OpenAI refused it.
                    "silent": unanswered[3] == 0}.get(trouble, estimated(unanswered))
            # For a while no request tries again, nor does a new connection open.
            provider.warm()
            assert (await ask(provider)).words == ["Hi over HTTP."]
            assert len(openai.connections) == 1
            await until(provider.socket.task.done)
            assert provider.store.usage()["unsettled"] == 0
            monkeypatch.setattr(provider.socket, "retry_at", 0.0)
            monkeypatch.setattr(provider.socket, "take", take)
            openai.answer = OpenAI.answer.__get__(openai)
            provider.warm()
            await ready(provider)
            assert (await ask(provider)).words == ["Hi."] and len(openai.connections) == 2

    monkeypatch.setattr(model_socket, "CHECK_SECONDS", 0.02)
    asyncio.run(scenario())
    assert marks[0] == ("agent_rerouted", {"reason": reason})


def test_a_request_that_gets_two_answers_is_paid_for_twice(tmp_path, monkeypatch):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, _):
            await ask(provider)
            await ready(provider)
            late, take = [], provider.socket.take
            monkeypatch.setattr(model_socket, "ACCEPT_SECONDS", 0.05)
            monkeypatch.setattr(provider.socket, "take", late.append)
            async with charged_to(SpendingTab("thread-1")):
                assert (await ask(provider)).words == ["Hi over HTTP."]
            await until(lambda: late and late[-1]["type"] == "response.completed")
            for event in late:
                take(event)
            assert receipts(provider) == [CHARGED, *[(*CHARGED[:4], "thread-1")] * 2]

    asyncio.run(scenario())


@pytest.mark.parametrize("trouble", ["an error", "a failed response", "closed", "silent"])
def test_an_answer_that_breaks_off_is_not_asked_for_again(tmp_path, monkeypatch, trouble):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            async def answer(request, socket):
                yield {"type": "response.output_text.delta", "delta": "It is "}
                if trouble == "an error":
                    yield {"type": "error", "error": {"code": "server_error"}}
                elif trouble == "a failed response":
                    yield FAILED
                elif trouble == "closed":
                    await socket.close(1012)
                else:
                    await asyncio.sleep(0.3)

            openai.answer = answer
            await ask(provider)
            await ready(provider)
            monkeypatch.setattr(model_socket, "EVENT_SECONDS", 0.05)
            words = []
            with pytest.raises(AppError):
                async for event in provider.stream(items(), definitions=TOOLS):
                    if isinstance(event, str):
                        words.append(event)
            assert words == ["It is "] and len(openai.posted) == 1
            assert (await ask(provider)).words == ["Hi over HTTP."]
            await provider.close()
            first, broken, last = receipts(provider)
            assert first == last == CHARGED and estimated(broken)

    asyncio.run(scenario())


def test_an_accepted_request_may_take_its_time(tmp_path, monkeypatch):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            async def answer(request, socket):
                await asyncio.sleep(0.1)
                for event in said("Hi."):
                    yield event

            openai.answer = answer
            monkeypatch.setattr(model_socket, "ACCEPT_SECONDS", 0.05)
            await ask(provider)
            await ready(provider)
            assert (await ask(provider)).words == ["Hi."]

    asyncio.run(scenario())


def test_requests_at_once_have_their_own_answers(tmp_path, monkeypatch):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            gate = asyncio.Event()

            async def answer(request, socket):
                question = request["input"][-1]["content"]
                yield {"type": "response.output_text.delta", "delta": question}
                await gate.wait()
                for event in said(" is fine."):
                    yield event

            openai.answer = answer
            await ask(provider)
            await ready(provider)
            asking = [asyncio.create_task(ask(provider, f"Room {number}"))
                      for number in range(8)]
            await until(lambda: len(openai.context) == len(asking))
            # One more than the connection has lanes does not wait for one, but gives its start.
            cellar = await ask(provider, "The cellar", catalog="another catalog")
            assert cellar.words == ["Hi over HTTP."]
            await ready(provider)
            gate.set()
            answers = await asyncio.gather(*asking)
            assert [answer.words for answer in answers] == [
                [f"Room {number}", " is fine."] for number in range(len(asking))]
            assert (await ask(provider, "The attic")).words == ["The attic", " is fine."]
            assert len(openai.posted) == 2 and len(openai.connections) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("ends", ["finishes", "had finished", "the connection closes"])
def test_an_abandoned_answer_costs_what_openai_reports(tmp_path, monkeypatch, ends):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            gate = asyncio.Event()

            async def answer(request, socket):
                yield {"type": "response.output_text.delta", "delta": "It is "}
                if ends != "had finished":
                    await gate.wait()
                for event in said("warm.", {**USAGE, "output_tokens": 77}):
                    yield event

            openai.answer = answer
            await ask(provider)
            await ready(provider)
            async with charged_to(SpendingTab("thread-1")):
                stream = provider.stream(items(), definitions=TOOLS)
                assert await anext(stream) == "It is "
                if ends == "had finished":
                    await until(lambda: not provider.socket.lanes)
                await stream.aclose()
            if ends == "finishes":
                assert receipts(provider)[1][3] == 0  # What it costs is still open.
                # Meanwhile the next request has a lane of its own.
                assert len(provider.socket.lanes) == 1
                gate.set()
                await until(lambda: not provider.socket.lanes)
            elif ends == "the connection closes":
                await provider.close()
            _, abandoned = receipts(provider)
            if ends == "the connection closes":
                assert estimated(abandoned) and abandoned[4] == "thread-1"
            else:
                assert abandoned == (1000, 77, "", 1, "thread-1")
            assert provider.store.usage()["unsettled"] == 0 and len(openai.posted) == 1

    asyncio.run(scenario())


def test_an_old_connection_ends_after_the_requests_under_way(tmp_path, monkeypatch):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            gate = asyncio.Event()

            async def answer(request, socket):
                yield {"type": "response.output_text.delta", "delta": "It is "}
                await gate.wait()
                for event in said("warm."):
                    yield event

            openai.answer = answer
            monkeypatch.setattr(model_socket, "CHECK_SECONDS", 0.01)
            await ask(provider)
            await ready(provider)
            asking = asyncio.create_task(ask(provider))
            await until(lambda: openai.context)
            provider.socket.until = 0.0
            await asyncio.sleep(0.05)
            assert not provider.socket.task.done()
            assert (await ask(provider)).words == ["Hi over HTTP."]
            gate.set()
            assert (await asking).words == ["It is ", "warm."]
            await until(provider.socket.task.done)
            provider.warm()  # The next one opens at once.
            await ready(provider)
            assert (await ask(provider)).words == ["It is ", "warm."]
            assert len(openai.connections) == 2

    asyncio.run(scenario())


def test_a_request_does_not_wait_for_a_connection_that_closes(tmp_path, monkeypatch):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            await ask(provider)
            await ready(provider)
            openai.sockets[0].transport.pause_reading()  # The server does not answer the close.
            monkeypatch.setattr(model_socket, "QUIET_SECONDS", 0)
            await until(lambda: not provider.socket.until)
            assert not provider.socket.task.done()
            async with asyncio.timeout(0.5):
                assert (await ask(provider)).words == ["Hi over HTTP."]

    monkeypatch.setattr(model_socket, "CHECK_SECONDS", 0.01)
    asyncio.run(scenario())


def test_a_connection_that_ended_before_it_held_the_start_does_not_spoil_the_next(
        tmp_path, monkeypatch):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            openai.starts.clear()
            await ask(provider)
            await until(lambda: openai.connections and openai.given())
            await openai.sockets[0].close(1012)
            await until(provider.socket.task.done)
            await ask(provider, catalog="another catalog")  # It changes while there is none.
            openai.starts.set()
            provider.socket.retry_at = 0.0
            provider.warm()
            await ready(provider)
            assert (await ask(provider, catalog="another catalog")).words == ["Hi."]

    asyncio.run(scenario())


def test_the_connection_belongs_to_no_conversation(tmp_path, monkeypatch):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, _):
            async with charged_to(SpendingTab("thread-1")):
                provider.warm()
            assert provider.socket.task.get_context().get(SPENDING) is None

    asyncio.run(scenario())


def test_what_openai_says_of_the_connection_ends_it(tmp_path, monkeypatch, caplog):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            await ask(provider)
            await ready(provider)
            await openai.sockets[0].send(json.dumps({"type": "error", "status": 400, "error": {
                "code": "websocket_connection_limit_reached", "message": "Private text."}}))
            await until(provider.socket.task.done)
            assert (await ask(provider)).words == ["Hi over HTTP."]

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    assert "error=ConnectionError code=websocket_connection_limit_reached" in caplog.text
    assert "Private text" not in caplog.text and KEY not in caplog.text


def test_a_start_that_openai_refuses_ends_the_connection(tmp_path, monkeypatch, caplog):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            respond = openai.handle

            async def refuse(socket):
                await socket.recv()
                await socket.send(json.dumps({
                    "type": "error", "status": 404, "stream_id": model_socket.START,
                    "error": {"code": "model_not_found", "message": "No such model."}}))
                await socket.wait_closed()

            openai.handle = refuse
            async with serve(refuse, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                monkeypatch.setattr(model_socket, "SOCKET", f"ws://127.0.0.1:{port}")
                await ask(provider)
                await until(provider.socket.task.done)
                assert (await ask(provider)).words == ["Hi over HTTP."]
            assert respond

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    assert "code=model_not_found" in caplog.text


def test_a_refused_start_does_not_break_the_answer_under_way(tmp_path, monkeypatch, caplog):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            refused = asyncio.Event()

            async def answer(request, socket):
                yield {"type": "response.output_text.delta", "delta": "It is "}
                await socket.send(json.dumps({
                    "type": "error", "stream_id": model_socket.START,
                    "error": {"code": "server_error", "message": "Private text."}}))
                await refused.wait()
                for event in said("warm."):
                    yield event

            openai.answer = answer
            openai.starts.clear()
            provider.warm()
            await connected(provider)
            asking = asyncio.create_task(ask(provider))
            await until(lambda: not provider.socket.until)
            assert (await ask(provider)).words == ["Hi over HTTP."]  # The next one does not try.
            refused.set()
            assert (await asking).words == ["It is ", "warm."]
            await until(provider.socket.task.done)
            assert len(openai.given()) == 1  # Nor did it give its start to be kept for a moment.

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    assert "event=start_refused code=server_error" in caplog.text
    assert "Private text" not in caplog.text and "socket_failed" not in caplog.text


def test_a_model_that_knows_no_cache_marks_gets_its_requests_whole(tmp_path, monkeypatch):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            openai.marks = False
            provider.warm()
            await connected(provider)
            assert (await ask(provider)).words == ["Hi over HTTP."]
            assert ["prompt_cache_options" in body for body in openai.posted] == [True, False]
            await until(provider.socket.task.done)
            provider.socket.retry_at = 0.0
            provider.warm()
            await connected(provider)
            for _ in range(2):
                assert (await ask(provider)).words == ["Hi."]
            # It refused the start of the first request, so the next connection did not give it.
            assert len(openai.given(0)) == 1 and not openai.given(1)
            assert len(openai.asked(1)) == len(openai.posted) == 2

    asyncio.run(scenario())


def test_a_new_api_key_is_not_used_on_the_old_ones_connection(tmp_path, monkeypatch):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            monkeypatch.setattr(model_socket, "CHECK_SECONDS", 0.01)
            monkeypatch.setattr(model_socket, "RETRY_SECONDS", 0)
            await ask(provider)
            await ready(provider)
            provider.store.replace_key(OTHER_KEY)
            assert (await ask(provider)).words == ["Hi over HTTP."]
            await until(provider.socket.task.done)
            provider.warm()
            await ready(provider)
            assert (await ask(provider)).words == ["Hi."]
            assert openai.keys == [f"Bearer {KEY}", f"Bearer {OTHER_KEY}"]

    asyncio.run(scenario())


def test_a_refused_connection_is_tried_again_after_a_while(tmp_path, monkeypatch, caplog):
    tries = []

    def refuse(*args, **kwargs):
        tries.append(kwargs["additional_headers"])
        raise OSError("Connection refused.")

    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            monkeypatch.setattr(model_socket, "connect", refuse)
            for _ in range(3):
                assert (await ask(provider)).words == ["Hi over HTTP."]
                provider.warm()
            assert len(tries) == 1
            monkeypatch.setattr(model_socket, "connect", connect)
            provider.socket.retry_at = 0.0
            provider.warm()
            await ready(provider)
            assert (await ask(provider)).words == ["Hi."]

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    assert caplog.text.count("socket_failed") == 1 and "error=OSError" in caplog.text


def test_no_connection_opens_without_a_key(tmp_path, monkeypatch):
    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, _):
            provider.store.clear_key()
            provider.warm()
            assert provider.socket.task is None

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    asyncio.run(scenario())


def test_a_turn_with_a_tool_call_uses_the_connection_for_each_round(tmp_path, monkeypatch):
    """The turn's own items follow the start in every round, with OpenAI's reasoning among them."""
    call = [{"type": "reasoning", "id": "rs_1", "encrypted_content": "example", "summary": []},
            {"type": "function_call", "id": "fc_1", "call_id": "call-1", "name": "read_home",
             "arguments": json.dumps({"target": "unknown", "offset": None})}]

    async def scenario():
        async with model(tmp_path, monkeypatch) as (provider, openai):
            async def answer(request, socket):
                if request["input"][-1]["type"] == "function_call_output":
                    for event in said("All is well."):
                        yield event
                else:
                    yield {"type": "response.completed", "response": {"output": call,
                                                                      "usage": USAGE}}

            openai.answer = answer

            async def turn():
                tools = HomeTools(Home(), provider.store, "reader")
                return "".join([value async for kind, value in reply(
                    provider, tools, [{"type": "message", "role": "user", "content": "Hello"}])
                    if kind == "delta"])

            assert await turn() == "Hi over HTTP."
            await ready(provider)
            assert await turn() == "All is well."
            first, second = openai.asked()
            assert len(openai.posted) == len(openai.given()) == 1
            assert first["previous_response_id"] == second["previous_response_id"]
            assert second["input"][:-3] == first["input"] and second["input"][-3:-1] == call
            assert second["input"][-1]["call_id"] == "call-1"

    asyncio.run(scenario())


def test_the_app_closes_the_connection_when_it_stops(tmp_path, monkeypatch):
    from bratan_ai.web import create_app

    closed = []

    async def close(self):
        closed.append(self)

    async def nothing(self):
        pass

    async def scenario():
        app = create_app(tmp_path, token="example")
        async with app.router.lifespan_context(app):
            provider = app.state.runtime.provider
            assert not closed
        assert closed == [provider.socket]

    monkeypatch.setattr(model_socket.ModelSocket, "close", close)
    monkeypatch.setattr("bratan_ai.home.HomeAssistant.watch", nothing)
    asyncio.run(scenario())


def test_events_over_http_are_read_as_they_come(monkeypatch):
    """A chunk size larger than any event does not hold back the ones before it."""
    from bratan_ai import provider

    go = Event()
    large = {"type": "response.created", "response": {"tools": "x" * 200_000}}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def chunk(self, data):
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            first = f"event: response.created\ndata: {json.dumps(large)}\n\n".encode()
            self.chunk(first[:100_000])
            self.chunk(first[100_000:])
            assert go.wait(5)  # The client has read the first event before the next is sent.
            go.clear()
            self.chunk(b'data: {"type": "a"}\n\ndata: {"ty')
            assert go.wait(5)
            self.chunk(b'pe": "b"}\n\ndata: [DONE]\n\n')
            self.chunk(b"")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(provider, "RESPONSES", f"http://127.0.0.1:{server.server_port}/")
    try:
        events = OpenAIProvider._events("example", {})
        assert next(events)["type"] == provider.RESPONSE_HEADERS
        assert next(events) == large
        go.set()
        assert next(events) == {"type": "a"}
        go.set()
        assert list(events) == [{"type": "b"}]
    finally:
        server.shutdown()
        server.server_close()
