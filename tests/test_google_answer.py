"""Replies that Google writes: what it is asked, what the user gets and pays, and what neither the
model, the log nor the trace may see."""

import asyncio
import copy
import json
import logging
import threading
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import requests
from bratan_ai.assistant import HomeTools
from bratan_ai.demo import DemoHome
from bratan_ai.errors import AppError
from bratan_ai.external_costs import RATE_SOURCES
from bratan_ai.google_answer import (
    GoogleAnswers,
    answered_question,
    check_access,
    parted,
    request_body,
    withheld,
)
from bratan_ai.journal import HOUSEHOLD, Journal
from bratan_ai.knowledge import Knowledge
from bratan_ai.provider import OpenAIProvider
from bratan_ai.rates import price_row
from bratan_ai.search_location import SearchLocation
from bratan_ai.speech import speech_text
from bratan_ai.store import SpendingTab, Store, charged_to
from bratan_ai.tools import REGISTRY
from bratan_ai.units import Units
from bratan_ai.voice import VoiceConversation
from core_socket import Core
from openai_prices import price
from test_app import HTTP
from test_home_changes import Model, answered, call, heard, saved_turn, spoken_call
from test_speaker import logged, session_app, wait_for
from test_speech_settings import scenario as with_settings
from test_voice import spoken_turn

KEY = "AQ.fixture-" + "k" * 40
MODEL = "gemini-3.8-flash"
QUESTION = "Кто выиграл матч?"
ANSWER = "Выиграла сборная гостей, три — один."
USAGE = {"promptTokenCount": 228, "candidatesTokenCount": 40, "thoughtsTokenCount": 16,
         "toolUsePromptTokenCount": 9_000}  # What the search returned is free.
COST = round(228 * 0.75 + 56 * 3.75)  # Micro-USD: thinking is output.
SECRETS = (ANSWER, "Выиграла", "secret query", "example.org")


def part(text="", *, finish=None, usage=None, **found):
    """One event of Google's stream."""
    return {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]},
                            **({"finishReason": finish} if finish else {}),
                            **({"groundingMetadata": found} if found else {})}],
            **({"usageMetadata": usage} if usage else {})}


def page(title, url):
    return {"web": {"title": title, "uri": url}}


FOUND = {"webSearchQueries": ["secret query"],
         "groundingChunks": [page("example.org", "https://example.org/match")]}
REPLY = [part(ANSWER[:8], usage={"promptTokenCount": 228}), part(ANSWER[8:]),
         part(finish="STOP", usage=USAGE, **FOUND)]
SOURCES = " ([example.org](https://example.org/match))"


class Google:
    """Google's side: one reply for each request. A reply is a status, an error, or what comes on
    the stream: events, bytes, errors, and threading events to wait for."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def answer(self, session, url, **options):
        self.requests.append(SimpleNamespace(url=url, trust_env=session.trust_env, **options))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        response = copy.copy(self)
        response.steps, response.status_code = (
            ([], reply) if isinstance(reply, int) else (reply, 200))
        return response

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    def iter_lines(self, chunk_size):
        for step in self.steps:
            if isinstance(step, threading.Event):
                assert step.wait(20)
            elif isinstance(step, Exception):
                raise step
            else:
                yield step if isinstance(step, bytes) else b"data: " + json.dumps(step).encode()
                yield b""


@pytest.fixture
def google(monkeypatch):
    side = Google()

    def post(session, url, **options):
        return side.answer(session, url, **options)

    monkeypatch.setattr(requests.Session, "post", post)
    return side


def paid(tmp_path):
    """A store with a key and Google's prices."""
    store = Store(tmp_path)
    store.replace_speech_key("gemini", KEY)
    prices(store)
    return store


def listed(input=0.75, output=3.75):
    """Google's prices of the model, in micro-USD per token."""
    return [price_row("gemini", "google_answer", MODEL, kind, "price_list", amount, "2026-12-24")
            for kind, amount in (("input", input), ("output", output))]


def prices(store, *amounts):
    return store.save_provider_prices("gemini", listed(*amounts))


async def begun(store, question=QUESTION, **options):
    return await GoogleAnswers(store).begin(question, now=datetime.now(UTC), units=Units("°C"),
                                            **options)


async def said(answer):
    return [words async for words in answer.stream()]


def settled(store):
    with store.connect() as db:
        return [dict(row) for row in db.execute("SELECT * FROM usage WHERE settled=1")]


# What Google is asked.

@pytest.mark.parametrize(("units", "location", "told", "place"), [
    (Units("°C"), None, "Use °C for temperatures and metric units", None),
    (Units("°F", "us"), None, "Use °F for temperatures and US customary units", None),
    (Units("°C"), SearchLocation({"city": "Lyon"}, landmark="Place Bellecour"),
     "The user is in Place Bellecour, Lyon. Use this place", None),
    (Units("°C"), SearchLocation({}, coordinates=(45.7, 4.8)), "metric units",
     {"retrievalConfig": {"latLng": {"latitude": 45.7, "longitude": 4.8}}})])
def test_google_is_told_the_time_the_units_and_the_place_that_a_question_depends_on(
        units, location, told, place):
    body = request_body(QUESTION, datetime(2026, 12, 24, 18, 5, 7, tzinfo=UTC), units, location)
    assert body["contents"] == [{"role": "user", "parts": [{"text": QUESTION}]}]
    assert body["tools"] == [{"googleSearch": {}}]
    assert body.get("toolConfig") == place
    [system] = body["systemInstruction"]["parts"]
    assert told in system["text"]
    assert "The current time is Thursday, 2026-12-24T18:05+00:00." in system["text"]
    assert ("The user is in" in system["text"]) is bool(location and location.user_location)
    assert "45.7" not in system["text"]


def test_google_gets_its_last_five_answers_in_a_conversation_back():
    messages = [message for number in range(7) for message in (
        {"role": "user", "content": f"Q{number}"}, withheld(f"q{number}", f"a{number}"))]
    said, earlier = parted([*messages, {"role": "user", "content": "And then?"}])
    assert [message["role"] for message in said] == ["user", "developer"] * 7 + ["user"]
    assert all(set(message) == {"role", "content"} for message in said)  # What OpenAI takes.
    body = request_body("last", datetime.now(UTC), Units("°C"), earlier=earlier)
    assert [(turn["role"], turn["parts"]) for turn in body["contents"]] == [
        *(turn for number in range(2, 7) for turn in (("user", [{"text": f"q{number}"}]),
                                                      ("model", [{"text": f"a{number}"}]))),
        ("user", [{"text": "last"}])]


def test_a_request_names_the_model_in_its_address_and_the_key_only_in_a_header(tmp_path, google):
    google.replies = [REPLY]
    store = paid(tmp_path)
    store.save_settings(google_answer_model="models/../x")

    async def scenario():
        return await said(await begun(store))

    assert "".join(asyncio.run(scenario())) == ANSWER + SOURCES
    [request] = google.requests
    assert request.url == ("https://aiplatform.googleapis.com/v1/publishers/google/models/"
                           "models%2F..%2Fx:streamGenerateContent?alt=sse")
    assert request.headers == {"x-goog-api-key": KEY}
    assert request.allow_redirects is request.trust_env is False


# What the user gets.

def test_the_words_come_as_google_writes_them_then_its_sources(tmp_path, google):
    rest = threading.Event()
    google.replies = [[part("", usage={"promptTokenCount": 228}), REPLY[0], rest, *REPLY[1:]]]

    async def scenario():
        answer = await begun(paid(tmp_path))
        assert answer.view() | {"first_text_ms": 0, "done_ms": 0} == {
            "outcome": "pending", "model": MODEL, "first_text_ms": 0, "done_ms": 0, "searches": 0,
            "sources": 0, "input_tokens": 228, "output_tokens": 0}
        words = answer.stream()
        assert await anext(words) == ANSWER[:8]
        rest.set()
        assert [text async for text in words] == [ANSWER[8:], SOURCES]
        view = answer.view()
        assert 0 <= view["first_text_ms"] <= view["done_ms"]
        assert view | {"first_text_ms": 0, "done_ms": 0} == {
            "outcome": "complete", "model": MODEL, "first_text_ms": 0, "done_ms": 0, "searches": 1,
            "sources": 1, "input_tokens": 228, "output_tokens": 56}
        assert not any(secret in str(view) for secret in SECRETS)

    asyncio.run(scenario())
    assert speech_text(ANSWER + SOURCES) == ANSWER  # A speaker leaves the sources out.


ONE, TWO = page("one.example", "https://one.example/"), page("two.example", "https://two.example/")


@pytest.mark.parametrize(("chunks", "supports", "links"), [
    ([ONE, TWO], [], "[one.example](https://one.example/), [two.example](https://two.example/)"),
    ([ONE, TWO], [{"groundingChunkIndices": [1]}, {}], "[two.example](https://two.example/)"),
    ([ONE, ONE], [], "[one.example](https://one.example/)"),
    ([page(" [One]\n two ", "https://one.example/")], [], "[One two](https://one.example/)"),
    ([page(str(number), f"https://{number}.example/") for number in range(9)], [],
     ", ".join(f"[{number}](https://{number}.example/)" for number in range(5))),
    # No link that could not be opened or would break the text.
    ([page("one", "http://one.example/"), page(None, "https://one.example/"), {},
      page("one", "https://one.example/(a"), page("[]", "https://one.example/")], [], ""),
    ([], [], "")])
def test_the_sources_are_the_pages_that_google_used(tmp_path, google, chunks, supports, links):
    google.replies = [[part(ANSWER), part(finish="STOP", usage=USAGE, groundingChunks=chunks,
                                          groundingSupports=supports)]]

    async def scenario():
        return await said(await begun(paid(tmp_path)))

    words = asyncio.run(scenario())
    assert words == [ANSWER, *([f" ({links})"] if links else [])]
    # Google gets its words back without the links.
    assert parted([withheld(QUESTION, "".join(words))])[1] == [(QUESTION, ANSWER)]


THOUGHT = {"candidates": [{"content": {"parts": [{"text": "Hmm.", "thought": True}]}}]}


@pytest.mark.parametrize(("reply", "code", "message", "cost"), [
    (401, "provider_error", "Google rejected the API key.", 0),
    (503, "provider_error", "Google answered with HTTP 503.", 0),
    (requests.ConnectionError("no route"), "provider_error", "interrupted", 0),
    ([requests.ConnectionError("reset")], "provider_error", "interrupted", None),
    ([b"data: {"], "provider_error", "interrupted", None),
    ([THOUGHT, part(finish="SAFETY", usage=USAGE)], "no_answer", "no answer", COST),
    ([{"promptFeedback": {"blockReason": "OTHER"}}], "no_answer", "no answer", None)])
def test_without_a_first_word_there_is_no_answer(tmp_path, google, reply, code, message, cost):
    """Google counts the tokens at the end. Without that, one that began costs its question."""
    google.replies, store = [reply], paid(tmp_path)

    async def scenario():
        with pytest.raises(AppError, match=message) as raised:
            await begun(store)
        await wait_for(lambda: settled(store))
        return raised.value.code

    assert asyncio.run(scenario()) == code
    [receipt] = settled(store)
    if cost is None:
        asked = json.dumps(google.requests[0].json, ensure_ascii=False)
        cost = round(len(asked.encode()) // 4 * 0.75)
        assert cost > 100
    assert receipt["micro_usd"] == cost


def test_google_gets_only_so_long_to_begin_and_is_paid_for_what_comes_later(tmp_path, google):
    late, store = threading.Event(), paid(tmp_path)
    store.save_settings(google_answer_seconds=0)
    google.replies = [[late, *REPLY]]

    async def scenario():
        with pytest.raises(AppError, match="did not answer in time") as raised:
            await begun(store)
        assert raised.value.code == "timeout" and not settled(store)
        late.set()
        await wait_for(lambda: settled(store))

    asyncio.run(scenario())
    assert settled(store)[0]["micro_usd"] == COST


@pytest.mark.parametrize(("end", "message", "outcome"), [
    ([part(finish="MAX_TOKENS", usage=USAGE)], "did not finish", "MAX_TOKENS"),
    ([part("", usage=USAGE)], "did not finish", "pending"),
    ([part("", usage=USAGE), requests.ConnectionError("reset")], "interrupted", "pending")])
def test_an_answer_that_breaks_off_is_an_error_after_its_words(
        tmp_path, google, end, message, outcome):
    google.replies, store = [[part(ANSWER), *end]], paid(tmp_path)

    async def scenario():
        answer, heard = await begun(store), []
        with pytest.raises(AppError, match=message):
            async for words in answer.stream():
                heard.append(words)
        assert heard == [ANSWER]
        assert answer.view()["outcome"] == outcome

    asyncio.run(scenario())
    assert settled(store)[0]["micro_usd"] == COST


@pytest.mark.parametrize(("reply", "refusal"), [
    (200, None), (400, "rejected the request"), (401, "rejected the API key"),
    (403, "does not let this key use Gemini"), (404, "no model gemini-9 for this key"),
    (429, "request or spending limit"), (500, "HTTP 500"),
    (requests.Timeout("slow"), "could not be reached")])
def test_a_key_and_a_model_are_checked_for_free(google, reply, refusal):
    google.replies = [reply]
    if refusal is None:
        check_access(KEY, "gemini-9")
    else:
        with pytest.raises(AppError, match=refusal) as raised:
            check_access(KEY, "gemini-9")
        assert KEY not in str(raised.value)
    [request] = google.requests
    assert request.url.endswith("/models/gemini-9:countTokens")  # Counting costs nothing.
    assert request.json == {"contents": [{"role": "user", "parts": [{"text": "Hello"}]}]}


# How the model hands a request over.

def asks(call_id="google", question=QUESTION, **arguments):
    return call("google_answer", call_id, **{
        "rest_of_request": None, "question": question, "use_default_location": False,
        "spoken": None, **arguments})


class Luna(Model):
    """A model that can also search with OpenAI."""

    def __init__(self, store, *calls, **options):
        super().__init__(*calls, **options)
        self.google = GoogleAnswers(store)
        self.search_web = AsyncMock(return_value={"answer": "Public.", "sources": []})


def home_tools(store, **options):
    """The tools of a turn, with Google's answers turned on."""
    knowledge = Knowledge(store)
    knowledge.set_tool("google_answer", True)
    return HomeTools(DemoHome(), store, HOUSEHOLD, request_text="request", knowledge=knowledge,
                     **options)


def results(frames):
    """What each call came to, by its id."""
    [rows] = [frame["data"] for frame in frames if frame["label"] == "Home Assistant tool results"]
    return {row["call_id"]: json.loads(row["output"]) for row in rows}


def test_googles_text_is_the_whole_reply_and_no_other_call_runs(tmp_path, google, caplog):
    google.replies = [REPLY]
    store = paid(tmp_path)
    model = Luna(store, call("read_home", "read", targets=None, room=None, entity_type=None),
                 asks(), asks("again", "Другой вопрос?"),
                 call("web_search", "search", query="news", use_default_location=False))
    tools = home_tools(store)
    with caplog.at_level(logging.INFO, "uvicorn.error"):
        text, frames = asyncio.run(answered(model, tools, debug=True))
    assert text == ANSWER + SOURCES
    assert len(model.requests) == len(google.requests) == 1  # The model writes nothing after it.
    model.search_web.assert_not_awaited()
    ignored = {"error": "Not run. Call it again if the request still needs it: nothing runs "
                        "beside google_answer"}
    assert results(frames) == {"read": ignored, "google": {"status": "answered"},
                               "again": ignored, "search": ignored}
    assert [item["source"] for item in tools.observations] == ["google_answer"]
    # The log and the trace tell what was asked, how long it took and what it cost, no more.
    assert frames[-1]["label"] == "Google answer timing"
    assert QUESTION in str(frames)
    assert logged(caplog, "google_answer", outcome="complete", searches=1, output_tokens=56)
    assert not any(secret in str(frames) + caplog.text for secret in SECRETS)


def test_words_that_the_model_wrote_first_stay_apart(tmp_path, google):
    google.replies = [REPLY]
    store = paid(tmp_path)
    text, _ = asyncio.run(answered(Luna(store, "Секунду.", asks()), home_tools(store)))
    assert text == "Секунду.\n\n" + ANSWER + SOURCES


@pytest.mark.parametrize(("web_search", "late", "reason", "error", "instruction"), [
    (True, False, "provider_error", "Google answered with HTTP 503.",
     "Use web_search for this question."),
    (False, False, "provider_error", "Google answered with HTTP 503.",
     "For this question, only tell the user that search is unavailable right now."),
    (True, True, "timeout", "Google did not answer in time.",  # No wait for a second search.
     "For this question, only tell the user that search is unavailable right now.")])
def test_a_question_that_google_does_not_answer_goes_back_to_the_model(
        tmp_path, google, web_search, late, reason, error, instruction):
    google.replies, store = [REPLY if late else 503], paid(tmp_path)
    store.save_settings(google_answer_seconds=0 if late else 10)
    model = Luna(store, asks(), call("read_home", "read", targets=None, room=None,
                                     entity_type=None), answer=lambda items, number: ["Понял."])
    tools = home_tools(store)
    tools.knowledge.set_tool("web_search", web_search)
    text, _ = asyncio.run(answered(model, tools))
    assert text == "Понял."
    [_, second] = model.requests
    assert ("web_search" in second.allowed) is (web_search and not late)
    assert "google_answer" not in second.allowed
    assert "read_home" in second.allowed  # What it asked for beside the question can still be done.
    failed, ignored = [json.loads(item["output"]) for item in second.items[-2:]]
    assert failed == {"status": "search_failed", "reason": reason, "error": error,
                      "instruction": instruction}
    assert "Not run" in ignored["error"]
    assert tools.observations == []


@pytest.mark.parametrize(("web_search", "instruction"), [
    (True, "With the other tools, first do whatever does not depend on this question, then use "
           "web_search for it."),
    (False, "Do the rest of the request with the other tools, and ask the user to put this "
            "question separately.")])
def test_google_does_not_reply_to_a_request_for_more_than_an_answer(
        tmp_path, google, web_search, instruction):
    store = paid(tmp_path)
    light = call("control_home", "light", changes=[])
    model = Luna(store, asks(rest_of_request="Turn off the light."), light,
                 answer=lambda items, number: ["Гости, а свет выключен."])
    tools = home_tools(store)
    tools.knowledge.set_tool("web_search", web_search)
    text, _ = asyncio.run(answered(model, tools))
    assert text == "Гости, а свет выключен."
    [_, second] = model.requests
    refused, light = [json.loads(item["output"]) for item in second.items[-2:]]
    assert refused == {
        "error": "Not run: google_answer can only be the whole reply. " + instruction}
    assert light["error"].startswith("Not run. Call it again")
    assert "google_answer" not in second.allowed and "control_home" in second.allowed
    assert ("web_search" in second.allowed) is web_search
    assert tools.observations == [] and not google.requests


def test_asking_google_twice_in_a_turn_does_not_keep_other_calls_from_running(tmp_path, google):
    google.replies = [503]
    store = paid(tmp_path)
    model = Luna(store, asks(), answer=lambda items, number: [
        asks("again"), call("web_search", "search", query="score", use_default_location=False,
                            spoken=None)] if number == 1 else ["Гости."])
    text, _ = asyncio.run(answered(model, home_tools(store)))
    assert text == "Гости." and len(google.requests) == 1
    assert [json.loads(item["output"]) for item in model.requests[-1].items[-2:]] == [
        {"error": "This tool is disabled for the current turn."},
        {"answer": "Public.", "sources": []}]


def test_an_answer_that_google_breaks_off_ends_the_reply(tmp_path, google, caplog):
    google.replies = [[part(ANSWER), part(finish="MAX_TOKENS", usage=USAGE)]]
    store = paid(tmp_path)
    tools = home_tools(store)
    with caplog.at_level(logging.INFO, "uvicorn.error"), \
            pytest.raises(AppError, match="did not finish"):
        asyncio.run(answered(Luna(store, asks()), tools))
    assert logged(caplog, "google_answer", outcome="MAX_TOKENS")
    assert answered_question(tools.observations) == QUESTION


@pytest.mark.parametrize("unattended", [False, True])
def test_google_does_not_answer_for_a_promise(tmp_path, google, unattended):
    store = paid(tmp_path)
    tools = home_tools(store, unattended=unattended)
    tools.google = Luna(store).google
    assert ("google_answer" in tools.allowed()) == (not unattended)
    assert "google_answer" in {tool["name"] for tool in tools.definitions()}


@pytest.mark.parametrize("earlier", ["a change", "a web result", "a Maps result", "an attempt"])
def test_google_is_not_offered_once_the_reply_has_something_else_to_tell(
        tmp_path, google, earlier):
    google.replies = [503]
    store = paid(tmp_path)

    async def scenario():
        tools = home_tools(store, allow_memory=True, thread_id="thread")
        model = Luna(store)
        tools.google, tools.search = model.google, model.search_web
        assert "google_answer" in tools.allowed()
        if earlier == "a change":
            await tools.run("propose_memory", {"text": "Tea at five."})
        elif earlier == "a web result":
            await tools.run("web_search", {"query": "news"})
        elif earlier == "a Maps result":
            tools.has_maps_result = True
        else:
            await tools.run("google_answer", {"question": QUESTION})
        assert "google_answer" not in tools.allowed()
        assert await tools.run("google_answer", {"question": QUESTION}) == {
            "error": "This tool is disabled for the current turn."}
        # It stays listed, so that the prompt cache goes on.
        assert "google_answer" in {tool["name"] for tool in tools.definitions()}

    asyncio.run(scenario())


@pytest.mark.parametrize("arguments", [
    {}, {"question": 5}, {"question": " "}, {"question": "?!"}, {"question": "а" * 1001},
    {"question": QUESTION, "use_default_location": "yes"}])
def test_a_question_must_be_one(tmp_path, google, arguments):
    async def scenario():
        tools = home_tools(paid(tmp_path))
        tools.google = GoogleAnswers(tools.store)
        with pytest.raises(AppError, match="Choose a short public search query"):
            await tools.run("google_answer", arguments)
        assert "google_answer" in tools.allowed()  # The model may ask again.

    asyncio.run(scenario())
    assert not google.requests


def test_a_local_question_goes_out_with_the_default_place_or_not_at_all(tmp_path, google):
    google.replies = [REPLY]
    store = paid(tmp_path)

    async def scenario():
        for place in ({}, {"web_search_location": "manual", "web_search_city": "Lyon"}):
            store.save_settings(**place)
            tools = home_tools(store)
            tools.google = GoogleAnswers(store)
            yield await tools.run("google_answer", {
                "question": "Что открыто рядом?", "use_default_location": True}), tools

    async def outcomes():
        return [outcome async for outcome in scenario()]

    (nowhere, _), (somewhere, tools) = asyncio.run(outcomes())
    assert nowhere["status"] == "needs_public_location"
    assert somewhere == {"status": "answered"}
    [request] = google.requests
    assert "The user is in Lyon." in request.json["systemInstruction"]["parts"][0]["text"]
    [frame] = tools.debug_frames
    assert frame["label"] == "Public web search input"
    assert frame["data"]["location"]["city"] == "Lyon"


# When it is offered.

class Recorder(OpenAIProvider):
    """Keeps the request bodies that would go to OpenAI."""

    def __init__(self, store):
        super().__init__(store)
        self.bodies = []

    def _events(self, key, body):
        self.bodies.append(body)
        yield {"type": "response.completed", "response": {"output": [], "usage": {
            "input_tokens": 1, "output_tokens": 1}}}


def request_of_a_turn(tmp_path, monkeypatch, *, key=True, **tools_on):
    """The body of a turn's first request."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    store = paid(tmp_path)
    if not key:
        store.clear_speech_key("gemini")
    home, knowledge = DemoHome(), Knowledge(store)
    home.clock_context = lambda: {"now": "2028-01-01T00:00:00+00:00", "timezone": "UTC"}
    for name, enabled in tools_on.items():
        knowledge.set_tool(name, enabled)
    model = Recorder(store)
    asyncio.run(answered(model, HomeTools(home, store, HOUSEHOLD, request_text="request",
                                          knowledge=knowledge)))
    [body] = model.bodies
    return body


def offered(body):
    return [tool["name"] for tool in body["tools"]]


def test_until_it_is_turned_on_requests_are_what_they_were(tmp_path, monkeypatch):
    before = request_of_a_turn(tmp_path / "none", monkeypatch, key=False)
    assert "google_answer" not in json.dumps(before)
    assert not REGISTRY["google_answer"].on
    for name, options in (("key", {}), ("tool", {"key": False, "google_answer": True}),
                          ("off", {"google_answer": False})):
        assert request_of_a_turn(tmp_path / name, monkeypatch, **options) == before
    on = request_of_a_turn(tmp_path / "on", monkeypatch, google_answer=True)
    assert offered(on) == [*offered(before), "google_answer"]
    assert on["input"] == before["input"]


def test_web_search_turned_off_does_not_keep_google_from_searching(tmp_path, monkeypatch):
    def noted(body):
        return "web_search" in next(item["content"] for item in body["input"]
                                    if str(item["content"]).startswith("Unavailable tools: "))

    assert noted(request_of_a_turn(tmp_path / "off", monkeypatch, web_search=False))
    assert not noted(request_of_a_turn(
        tmp_path / "on", monkeypatch, web_search=False, google_answer=True))


@pytest.mark.parametrize(("on", "named"), [
    (False, "use web_search for"), (True, "use google_answer or web_search for")])
def test_beside_google_maps_the_model_is_told_what_answers_the_rest(
        tmp_path, monkeypatch, on, named):
    monkeypatch.setattr(Store, "has_maps_key", lambda store: True)
    Store(tmp_path).save_settings(maps_llm_verified=1)
    [note] = [item["content"] for item in request_of_a_turn(
        tmp_path, monkeypatch, google_answer=on)["input"]
        if str(item["content"]).startswith("Use search_places")]
    assert f"{named} other public facts" in note


# Conversations, and what they cost.

def test_a_chat_keeps_the_answer_and_its_cost_but_does_not_tell_the_model(tmp_path, google):
    google.replies = [REPLY]

    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime, http = app.state.runtime, HTTP(app)
            runtime.store.replace_speech_key("gemini", KEY)
            assert (await http.post("/api/tools", {
                "name": "google_answer", "enabled": True}))[0] == 204
            model = runtime.provider = Luna(runtime.store, asks(), answer=lambda *_: ["Да."])
            _, raw = await http.post("/api/threads", {})
            thread = json.loads(raw)["id"]

            async def ask(text):
                status, raw = await http.post("/api/chat", {
                    "thread_id": thread, "request_id": text, "text": text})
                assert status == 200 and b'"type": "done"' in raw
                return json.loads((await http.request("/api/threads/" + thread))[1])

            page = await ask("Кто выиграл?")
            [turn] = page["turns"]
            assert turn["response"] == ANSWER + SOURCES
            # Without a price the hold counts, and the receipt waits for one.
            assert page["thread"]["spending"] == {"google_answer_unpriced": 10_000}
            assert prices(runtime.store) == 1
            page = await ask("А кто забил?")
            assert page["thread"]["spending"] == {"google_answer_reported": COST}
            assert page["thread"]["spending_models"] == {"gemini/" + MODEL: COST}
            usage = runtime.store.spending_history()
            assert usage["monthly_breakdown"] == {"google_answer_reported": COST}
            [receipt] = usage["metered_receipts"]
            assert receipt[1:] == (COST, 228, 56, "google_answer_reported", MODEL, "gemini",
                                   "google_answer", "price_list")
            with runtime.store.connect() as db:
                assert [tuple(row) for row in db.execute(
                    "SELECT thread_id, turn_id FROM usage")] == [(thread, turn["id"])]

            context = model.requests[1].items
            asked = context.index({"role": "user", "content": "Кто выиграл?"})
            note = {"role": "developer", "content": withheld(QUESTION, ANSWER)["content"]}
            assert context[asked + 1:] == [note, {"role": "user", "content": "А кто забил?"}]
            assert f'It was asked: "{QUESTION}" Google remembers its answer' in note["content"]
            owner = page["thread"]["owner"]
            recalled = runtime.journal.recall(thread, owner)
            trace = runtime.journal.trace(thread, turn["id"], owner)
            assert not any(secret in str((context, recalled, trace)) for secret in SECRETS)

    asyncio.run(scenario())


@pytest.mark.parametrize("saved", [True, False])
@pytest.mark.parametrize("whole", [True, False])
def test_a_follow_up_goes_to_google_with_its_earlier_answers(tmp_path, google, saved, whole):
    google.replies = [REPLY if whole else
                      [part(ANSWER), part(finish="MAX_TOKENS", usage=USAGE)], REPLY]

    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            runtime.store.replace_speech_key("gemini", KEY)
            prices(runtime.store)
            runtime.knowledge.set_tool("google_answer", True)
            runtime.store.save_settings(save_household_voice=int(saved))
            model = runtime.provider = Luna(runtime.store, asks(), answer=lambda *_: [
                asks(question="Кто забил голы в том матче?")])
            browser = SimpleNamespace(client_state=None, send_json=AsyncMock())
            session = VoiceConversation(browser, runtime, HOUSEHOLD, household=True)
            first = await spoken_turn(session, "Кто выиграл?")
            assert first.complete is whole and (first.result == ANSWER + SOURCES) is whole
            second = await spoken_turn(session, "А кто забил?")
            assert second.complete
            # Google sees what it said, if it came to its end. The model only knows of it.
            assert [turn["parts"][0]["text"] for turn in google.requests[1].json["contents"]] == [
                *([QUESTION, ANSWER] if whole else []), "Кто забил голы в том матче?"]
            context = model.requests[1].items
            note = withheld(QUESTION, ANSWER if whole else None)
            assert ("Google remembers" in note["content"]) is whole
            assert {"role": "developer", "content": note["content"]} in context
            assert not any(secret in str(context) for secret in SECRETS)
            await wait_for(lambda: len(settled(runtime.store)) == 2)
            for receipt, turn in zip(settled(runtime.store), (first, second), strict=True):
                assert receipt["micro_usd"] == COST and receipt["turn_id"] == turn.turn_id
                assert (turn.turn_id is not None) is saved

    asyncio.run(scenario())


def set_up(model, runtime):
    """Google answers for a home whose model is `model`."""
    model.google.store = runtime.store
    runtime.store.replace_speech_key("gemini", KEY)
    prices(runtime.store)
    runtime.knowledge.set_tool("google_answer", True)


@pytest.mark.parametrize("within", [True, False], ids=["within the pause", "after the pause"])
def test_a_speaker_says_what_is_asked_until_google_answers(tmp_path, google, within):
    found = threading.Event()
    google.replies = [[found, *REPLY]]

    async def scenario():
        model = Luna(None, asks(spoken="Ищу счёт матча."))
        async with spoken_call(tmp_path, Core(), model, asides=True) as call:
            set_up(model, call.runtime)
            call.socket.speak(quiet_blocks=40)
            await wait_for(lambda: google.requests and call.voices and call.voices[0].closed)
            if within:
                found.set()
                await wait_for(lambda: "".join(call.voices[-1].said) == ANSWER)
            assert call.socket.kinds() == ["ready", "speech_started"]  # Not a word so far.
            call.socket.speak(voice_blocks=0)
            if not within:
                await call.socket.event("aside")
                found.set()
            await call.socket.event("audio_end")
            assert ("aside" in call.socket.kinds()) is not within
            assert call.voices[0].said == ["Ищу счёт матча."] and heard(call.socket) == ANSWER
            assert saved_turn(call.runtime)["response"] == ANSWER + SOURCES

    asyncio.run(scenario())


@pytest.mark.parametrize("begun", [False, True], ids=["no word yet", "its first words"])
def test_a_request_that_goes_on_is_asked_again_and_the_turn_pays_for_both(
        tmp_path, google, begun, caplog):
    """The first question left in a pause that was not the end. Google answers it all the same."""
    rest = threading.Event()
    google.replies = [[*REPLY[:begun], rest, *REPLY[begun:]],
                      [part("Матч завтра."), part(finish="STOP", usage=USAGE)]]

    async def scenario():
        model = Luna(None, asks(), answer=lambda *_: [asks(question="Когда матч?")])
        async with spoken_call(tmp_path, Core(), model) as call:
            set_up(model, call.runtime)
            call.socket.speak(quiet_blocks=40)
            await wait_for(lambda: google.requests
                           and ("agent_first_text" in call.speaker.timeline) is begun)
            call.socket.speak(voice_blocks=6)
            await call.socket.event("audio_end")
            assert heard(call.socket) == "Матч завтра."
            assert [[turn["parts"][0]["text"] for turn in request.json["contents"]]
                    for request in google.requests] == [[QUESTION], ["Когда матч?"]]
            rest.set()
            await wait_for(lambda: len(settled(call.runtime.store)) == 2)
            turn = saved_turn(call.runtime)
            assert turn["response"] == "Матч завтра."
            assert [(row["turn_id"], row["micro_usd"])
                    for row in settled(call.runtime.store)] == [(turn["id"], COST)] * 2

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    outcomes = [line.split("outcome=")[1].split()[0]
                for line in logged(caplog, "agent_tool", name="google_answer")]
    assert outcomes == ["answered" if begun else "cancelled", "answered"]


def test_an_answer_that_nobody_waits_for_is_paid_for_all_the_same(tmp_path, google):
    rest, store = threading.Event(), paid(tmp_path)
    google.replies = [[REPLY[0], rest, *REPLY[1:]]]
    journal = Journal(store)
    thread = journal.create(HOUSEHOLD)["id"]

    async def scenario():
        async with charged_to(SpendingTab(thread)):
            words = (await begun(store)).stream()
            assert await anext(words) == ANSWER[:8]
            await words.aclose()  # The user speaks over the reply.
        assert journal.list(HOUSEHOLD)[0]["spending"] == {"google_answer_reserved": 10_000}
        rest.set()
        await wait_for(lambda: settled(store))

    asyncio.run(scenario())
    [row] = journal.list(HOUSEHOLD)
    assert row["spending"] == {"google_answer_reported": COST}


def test_new_prices_leave_what_was_paid_alone(tmp_path, google):
    google.replies, store = [REPLY, REPLY], paid(tmp_path)

    async def scenario():
        for input, output in ((0.75, 3.75), (1.5, 7.5)):
            prices(store, input, output)
            await said(await begun(store))

    asyncio.run(scenario())
    assert [row["micro_usd"] for row in settled(store)] == [COST, round(228 * 1.5 + 56 * 7.5)]


def test_a_spending_cap_keeps_google_from_being_asked(tmp_path, google):
    store = paid(tmp_path)
    store.save_settings(daily=5_000)
    price(store)
    with pytest.raises(AppError, match="spending cap") as raised:
        asyncio.run(begun(store))
    assert raised.value.code == "spending_cap" and not google.requests


# Settings.

def test_a_model_is_saved_only_if_google_offers_it_to_the_key(tmp_path, google):
    async def test(http, runtime):
        async def choose(model, **others):
            status, body = await http.post("/api/settings",
                                           {"google_answer_model": model, **others})
            return status, json.loads(body).get("error")

        RATE_SOURCES["gemini"] = read = Mock(return_value=(listed(), {}))
        assert await choose("gemini-3.5-flash-lite") == (200, None)
        assert not google.requests and not read.called  # Without a key, nothing to ask yet.
        runtime.store.replace_speech_key("gemini", KEY)
        google.replies = [404, 200]
        assert await choose("gemini-9") == (400, "Google has no model gemini-9 for this key.")
        assert runtime.store.settings()["google_answer_model"] == "gemini-3.5-flash-lite"
        assert await choose(MODEL) == await choose(MODEL, effort="low") == (200, None)
        assert runtime.store.settings()["google_answer_model"] == MODEL
        assert [request.headers for request in google.requests] == [{"x-goog-api-key": KEY}] * 2
        assert read.call_count == 1  # The new model's prices, at once.

    with_settings(tmp_path, test)


def test_the_demo_does_not_ask_google(tmp_path, google):
    async def test(http, runtime):
        RATE_SOURCES["gemini"] = read = Mock()
        runtime.store.replace_speech_key("gemini", KEY)
        assert (await http.post("/api/settings", {"google_answer_model": "gemini-9"}))[0] == 200
        assert not read.called

    with_settings(tmp_path, test, demo=True)
    assert not google.requests


def test_a_key_that_works_is_saved_and_its_prices_are_read_at_once(tmp_path, google):
    read = Mock(return_value=(listed(), {"observed_models": 1}))

    async def test(http, runtime):
        async def save(key):
            status, body = await http.post("/api/speech-key/gemini", {"key": key})
            return status, json.loads(body)

        RATE_SOURCES["gemini"] = read  # with_settings puts the real one back.
        google.replies = [401, 200]
        assert (await save("short"))[0] == 400 and not google.requests
        assert await save(KEY) == (400, {"error": "Google rejected the API key."})
        assert not runtime.store.has_speech_key("gemini") and not read.called
        assert await save(f" {KEY} ") == (200, {"has_key": True})
        assert runtime.store.speech_key("gemini") == KEY
        assert google.requests[-1].url.endswith(f"/{MODEL}:countTokens")
        assert len(runtime.store.rate_rows("gemini", "google_answer", MODEL)) == 2
        maps = {"key": "maps-key-" + "m" * 30}  # The key that reads them.
        assert (await http.post("/api/maps-key", maps))[0] == 200 and read.call_count == 2

    with_settings(tmp_path, test)


def test_each_token_price_can_be_entered_and_taken_back(tmp_path):
    async def test(http, runtime):
        async def change(**body):
            status, reply = await http.post("/api/provider-prices/gemini", {
                "component": "google_answer", "model": MODEL, **body})
            return status, json.loads(reply).get("error")

        def rates():
            return {row["kind"]: (row["micro_usd"], row["source"]) for row in
                    runtime.store.rate_rows("gemini", "google_answer", MODEL)}

        assert await change(kind="output", amount="7.50") == (200, None)
        assert await change(kind="output", clear=True) == (
            400, f"There is no automatic rate for {MODEL} yet: keep this tariff.")
        prices(runtime.store)
        assert rates() == {"input": (0.75, "price_list"), "output": (7.5, "manual")}
        assert await change(amount="0.80") == (200, None)  # The first meter, if none is named.
        assert rates()["input"] == (0.8, "manual")
        for kind in ("input", "output"):
            assert await change(kind=kind, clear=True) == (200, None)
        assert rates() == {"input": (0.75, "price_list"), "output": (3.75, "price_list")}
        assert await change(kind="output", amount="free") == (
            400, "Enter the Google Gemini USD per 1M output tokens.")
        assert await change(kind="seconds", amount="1") == (400, "Unknown provider meter.")

    with_settings(tmp_path, test)


def test_the_tools_page_shows_which_tools_are_on(tmp_path):
    async def test(http, runtime):
        async def on():
            _, body = await http.get("/api/knowledge")
            return {tool["name"] for tool in json.loads(body)["tools"] if tool["enabled"]}

        assert await on() == set(REGISTRY) - {"google_answer"}
        for name, enabled in (("google_answer", True), ("web_search", False)):
            assert (await http.post("/api/tools", {"name": name, "enabled": enabled}))[0] == 204
        assert await on() == set(REGISTRY) - {"web_search"}

    with_settings(tmp_path, test)
