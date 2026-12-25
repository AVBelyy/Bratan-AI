"""Public context isolation and the separate hosted-search fee through the normal chat route."""

import asyncio
import json
import logging
import re
from datetime import datetime
from threading import Event
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest
import requests
from bratan_ai.assistant import HomeTools
from bratan_ai.assistant import reply as agent_reply
from bratan_ai.costs import prices_from
from bratan_ai.demo import DemoHome, DemoProvider
from bratan_ai.errors import AppError
from bratan_ai.home import HomeAssistant
from bratan_ai.journal import HOUSEHOLD, Journal
from bratan_ai.provider import ModelResult, OpenAIProvider
from bratan_ai.search_location import SearchLocation, reverse_geocode
from bratan_ai.store import Store
from bratan_ai.voice import VoiceConversation
from bratan_ai.web_search import public_result
from openai_prices import price
from test_app import HTTP
from test_speaker import session_app
from test_voice import spoken_turn

RESULT = {
    "type": "message", "content": [{"type": "output_text", "text": "Example public result.",
                                    "annotations": [{"type": "url_citation", "title": "Source",
                                                     "url": "https://example.org/release"}]}],
}


class SearchModel(OpenAIProvider):
    def __init__(self, store):
        super().__init__(store)
        self.requests = []

    async def stream(self, items, allowed=None, *, definitions, debug=False):
        if not any(item.get("type") == "function_call_output" for item in items):
            assert "Private household marker" in str(items)
            if "web_search" in allowed:
                yield DemoProvider.call("web_search", {"query": "Any public releases today?",
                                                        "use_default_location": False})
                return
        else:
            assert "control_home" not in allowed
            assert "create_reminder" not in allowed
            assert "https://example.org/release" in str(items)
        yield "Response."
        yield ModelResult([])

    def _events(self, key, body):
        self.requests.append(body)
        search_action = {"type": "web_search_call", "id": "ws_1", "action": {"type": "search"}}
        yield {"type": "response.output_item.done", "item": search_action}
        yield {"type": "response.completed", "response": {
            "output": [search_action, RESULT],
            "usage": {"input_tokens": 1000, "output_tokens": 10},
            # There may be more billed requests than visible output items.
            "tool_usage": {"web_search": {"num_requests": 2}},
        }}


@pytest.mark.parametrize("posted_quantity", [True, False])
def test_search_isolated_costs_thread_and_usage_and_respects_settings(
    tmp_path, monkeypatch, posted_quantity,
):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            model = runtime.provider = SearchModel(runtime.store)
            price(runtime.store)
            runtime.knowledge.save("Private household marker", "household", "requested")
            client = HTTP(app)
            _, raw = await client.post("/api/threads", {})
            thread = json.loads(raw)["id"]
            _, raw = await client.request("/api/knowledge")
            assert any(row["name"] == "web_search" for row in json.loads(raw)["tools"])
            status, raw = await client.request("/api/status")
            assert status == 200
            assert json.loads(raw)["settings"]["web_search_max_output_tokens"] == 2_000
            monkeypatch.setattr(runtime.home.search_location, "resolve", AsyncMock())
            status, raw = await client.post("/api/settings", {
                "web_search_max_output_tokens": 2_500, "max_output_tokens": 700, "effort": "medium",
            })
            assert status == 200
            assert json.loads(raw)["settings"]["web_search_max_output_tokens"] == 2_500
            runtime.home.search_location.resolve.assert_not_awaited()

            async def ask(request_id):
                status, raw = await client.post("/api/chat", {
                    "thread_id": thread, "request_id": request_id,
                    "text": "Any public releases today? My thermostat says 17.325 °C.",
                })
                assert status == 200 and b'"type": "done"' in raw

            await ask("first")
            [request] = model.requests
            assert request["input"] == "Any public releases today?"
            assert request["tools"] == [{"type": "web_search"}]
            assert request["max_output_tokens"] == 2_500
            assert request["reasoning"] == {"effort": "medium"}
            assert "previous_response_id" not in request
            assert "Private household marker" not in str(request)
            assert "17.325" not in str(request)
            _, raw = await client.request("/api/threads/" + thread)
            page = json.loads(raw)
            assert page["thread"]["spending"] == {
                "text_reported": 105, "web_search_unpriced": 20_000,
            }

            fee = {"line_item": "web search tool calls", "amount": {"value": 0.04}}
            day = "2026-12-17"
            if posted_quantity:
                fee.update(quantity_unit="tokens", quantity=4.0, token_type=None)
            counts = None if posted_quantity else {day: 4}
            rates = prices_from([(day, fee)], counts)
            assert runtime.store.save_prices(rates, "now") == 1
            _, raw = await client.request("/api/threads/" + thread)
            page = json.loads(raw)
            expected = {"text_reported": 105, "web_search_reported": 20_000}
            assert page["thread"]["spending"] == expected
            assert runtime.store.spending_history()["monthly_breakdown"] == expected
            with runtime.store.connect() as db:
                charged = {tuple(row) for row in db.execute("SELECT thread_id, turn_id FROM usage")}
                assert charged == {(thread, page["turns"][0]["id"])}
            status, _ = await client.post("/api/tools", {"name": "web_search", "enabled": False})
            assert status == 204
            await ask("second")
            assert len(model.requests) == 1

    asyncio.run(scenario())


def test_search_waits_for_voice_commit_without_consent_evaluation(tmp_path):
    async def scenario():
        tools = HomeTools(DemoHome(), Store(tmp_path), "household",
                          request_text="Какая погода в Нью-Йорке?")
        tools.search = AsyncMock(return_value={"answer": "Public answer"})
        tools.consent = AsyncMock()
        definition = next(d for d in tools.definitions() if d["name"] == "web_search")
        assert set(definition["parameters"]["properties"]) == set(
            definition["parameters"]["required"]) == {"query", "use_default_location", "spoken"}
        tools.write_gate = asyncio.Event()
        task = asyncio.create_task(tools.run("web_search", {
            "query": "weather in New York", "use_default_location": False,
        }))
        await asyncio.sleep(0)
        assert not task.done()
        tools.search.assert_not_awaited()
        tools.write_gate.set()
        assert await task == {"answer": "Public answer"}
        tools.search.assert_awaited_once_with("weather in New York", location=None)
        tools.consent.evaluate.assert_not_awaited()
        assert "web_search" not in tools.allowed() and "control_home" not in tools.allowed()

    asyncio.run(scenario())


def test_explicitly_authorized_private_search_uses_same_path(tmp_path):
    async def scenario():
        tools = HomeTools(DemoHome(), Store(tmp_path), "household", request_text=(
            "You may send the household reading of 17.325 C to a web search."
        ))
        # The search is a local stub. The caller sees no extra authorization parameter
        # and the model alone is responsible for obeying the current-user privacy instruction.
        tools.search = AsyncMock(return_value={"answer": "Comparison"})
        tools.consent = AsyncMock()
        query = "Compare an indoor temperature of 17.325 C with public guidelines"
        assert await tools.run("web_search", {"query": query, "use_default_location": False}) == {
            "answer": "Comparison",
        }
        tools.consent.evaluate.assert_not_awaited()
        tools.search.assert_awaited_once_with(query, location=None)

    asyncio.run(scenario())


def test_no_partial_reservation_when_budget_blocks_search(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    store = Store(tmp_path)
    store.save_settings(daily=20_000)
    with pytest.raises(AppError, match="spending cap"):
        asyncio.run(OpenAIProvider(store).search_web("Any public releases today?"))
    assert store.spending_history()["receipts"] == []


def test_interrupted_answer_still_settles_hosted_search_usage(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    store = Store(tmp_path)
    price(store, {"web_search": {"calls": 13_000}})
    started, release = Event(), Event()

    class DelayedSearch(SearchModel):
        def _events(self, key, body):
            started.set()
            assert release.wait(5)
            yield from super()._events(key, body)

    async def scenario():
        task = asyncio.create_task(DelayedSearch(store).search_web("public facts"))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()

    asyncio.run(scenario())  # asyncio.run joins the worker after the cancelled caller exits.
    assert store.spending_history()["monthly_breakdown"]["web_search_reported"] == 26_000


def test_weather_feed_can_return_retrieved_data_without_a_citation_url():
    action = {"type": "web_search_call", "id": "weather", "action": {"type": "search"}}
    answer = {"type": "message", "content": [{"type": "output_text", "text": "5 °C"}]}
    assert public_result([action, answer]) == {"answer": "5 °C", "sources": []}
    with pytest.raises(AppError, match="from retrieval"):
        public_result([answer])


def test_location_modes_through_settings_and_chat(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    point = (44.980183, -93.270461)
    geocodes = []

    def geocode(*position):
        geocodes.append(position)
        if position != (44.98, -93.27):
            return {}
        return {"city": "Minneapolis", "region": "Minnesota", "country": "US",
                "neighborhood": "Downtown West", "landmark": "Nicollet Mall"}

    monkeypatch.setattr("bratan_ai.search_location.reverse_geocode", geocode)

    class LocalSearchModel(SearchModel):
        async def stream(self, items, allowed=None, *, definitions, debug=False):
            if "web_search" in allowed:
                user = next(item for item in reversed(items) if item.get("role") == "user")
                query = user["content"]
                yield DemoProvider.call("web_search", {
                    "query": query,
                    "use_default_location": query.endswith("?"),
                })
            else:
                yield "Response."
                yield ModelResult([])

    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            runtime.home.home_coordinates = lambda: point
            model = runtime.provider = LocalSearchModel(runtime.store)
            client = HTTP(app)

            async def ask(query):
                _, raw = await client.post("/api/threads", {})
                thread = json.loads(raw)["id"]
                status, raw = await client.post("/api/chat", {
                    "thread_id": thread, "request_id": "ask", "text": query,
                })
                assert status == 200 and b'"type": "done"' in raw

            await ask("How's the weather outside?")
            assert not model.requests and not geocodes

            status, raw = await client.post("/api/settings", {"web_search_location": "home"})
            assert status == 200
            assert json.loads(raw)["web_search_location"]["city"] == "Minneapolis"
            assert str(point[0]) not in raw.decode()
            assert geocodes == [(44.98, -93.27)]

            await ask("Find a café within 10 minutes on foot?")
            [request] = model.requests
            assert request["input"] == "Find a café within 10 minutes on foot?"
            assert request["tools"][0]["user_location"] == {
                "type": "approximate", "city": "Minneapolis", "region": "Minnesota",
                "country": "US",
            }
            assert "Downtown West" in request["instructions"]
            assert request["reasoning"] == {"effort": "low"}
            assert request["max_output_tokens"] == 2_000
            assert all(str(value) in request["instructions"] for value in point)
            assert "Never infer walking times" in request["instructions"]

            # Opening a fresh Store/Home wrapper after saving reads the persisted cache.
            reopened = Store(tmp_path)
            home = DemoHome()
            home.home_coordinates = lambda: point
            assert (await home.search_location.resolve(reopened)).landmark == "Nicollet Mall"
            assert len(geocodes) == 1

            await ask("Find the weather in Boston.")
            assert model.requests[-1]["tools"] == [{"type": "web_search"}]
            assert "Minneapolis" not in str(model.requests[-1])

            status, _ = await client.post("/api/settings", {"web_search_location": "manual"})
            assert status == 400
            status, _ = await client.post("/api/settings", {
                "web_search_location": "manual", "web_search_city": "Lyon",
                "web_search_country": "fr", "web_search_landmark": "Place Bellecour",
            })
            assert status == 200
            await ask("Any bakeries near me?")
            request = model.requests[-1]
            assert request["tools"][0]["user_location"] == {
                "type": "approximate", "city": "Lyon", "country": "FR",
            }
            assert "Place Bellecour" in request["instructions"]
            assert str(point[0]) not in str(request)

            runtime.home.home_coordinates = lambda: (48.1234, 11.5678)
            status, _ = await client.post("/api/settings", {
                "web_search_location": "home", "web_search_home_landmark": "Public square",
                "web_search_home_city": "Munich", "web_search_home_region": "Bavaria",
            })
            assert status == 200 and geocodes[-1] == (48.123, 11.568)
            await ask("Any bakeries near me?")
            assert "Public square" in model.requests[-1]["instructions"]
            assert model.requests[-1]["tools"][0]["user_location"]["city"] == "Munich"
            assert "Lyon" not in str(model.requests[-1])

    asyncio.run(scenario())


def test_home_zone_position_takes_priority_over_core_config():
    home = HomeAssistant("token")
    home._config = {"latitude": 45.1, "longitude": 13.1, "country": "hr"}
    home._states = {"zone.home": {"attributes": {"latitude": 45.2, "longitude": 13.2}}}
    assert home.home_coordinates() == (45.2, 13.2)
    assert home.home_country() == "HR"
    home._states.clear()
    assert home.home_coordinates() == (45.1, 13.1)


def test_home_location_adds_the_home_country_and_time_zone(tmp_path):
    home = HomeAssistant("token")
    home._config = {"time_zone": "America/Chicago", "country": "us"}
    home._states = {"zone.home": {"attributes": {"latitude": 44.980183, "longitude": -93.270461}}}
    store = Store(tmp_path)
    store.save_settings(web_search_location="home", web_search_home_landmark="Public square")
    store.save_search_geocode((44.98, -93.27), {"city": "Minneapolis", "landmark": "Nicollet Mall"})
    location = home.search_location.cached(store)
    assert location.coordinates == (44.980183, -93.270461)
    # The preview shown in Settings has the area, not the coordinates.
    assert location.preview() == {
        "city": "Minneapolis", "country": "US", "timezone": "America/Chicago",
        "neighborhood": "", "landmark": "Public square", "has_coordinates": True,
    }


class PhotonReply:
    def __init__(self, status, payload):
        self.status_code, self.payload = status, payload

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


def test_reverse_geocode_keeps_only_public_area_labels(monkeypatch):
    replies, requested = [], []

    def get(url, **options):
        requested.append(options)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr("bratan_ai.search_location.requests.get", get)
    street = {"properties": {
        "name": "Nicollet Mall", "housenumber": "800", "postcode": "55402", "district": "Central",
        "city": "Minneapolis", "state": "Minnesota", "country": "United States",
        "countrycode": "us", "county": "Hennepin", "osm_id": 1,
    }}
    replies.append(PhotonReply(200, {"features": [street]}))
    assert reverse_geocode(44.98, -93.27) == {
        "city": "Minneapolis", "region": "Minnesota", "country": "US",
        "neighborhood": "Central", "landmark": "Nicollet Mall",
    }
    [options] = requested
    assert options["params"] == {"lat": 44.98, "lon": -93.27, "layer": "street", "limit": 1,
                                 "lang": "en"}
    assert options["allow_redirects"] is False and options["timeout"] == (2, 3)

    odd = {"properties": {"name": "x" * 121, "locality": "Old\nTown", "city": 7,
                          "state": " ", "countrycode": "USA"}}
    replies.append(PhotonReply(200, {"features": [odd]}))
    assert reverse_geocode(44.98, -93.27) == {}
    for reply in (PhotonReply(503, {}), PhotonReply(200, {"features": []}),
                  PhotonReply(200, ValueError("not JSON")),
                  PhotonReply(200, {"features": [{"properties": None}]}),
                  requests.ConnectionError("offline")):
        replies.append(reply)
        assert reverse_geocode(44.98, -93.27) == {}


def test_failed_home_lookup_uses_fallbacks_and_retries_after_five_minutes(tmp_path, monkeypatch):
    store = Store(tmp_path)
    store.save_settings(web_search_location="home", web_search_home_city="Fallback City")
    home = DemoHome()
    home.home_coordinates = lambda: (44.980183, -93.270461)
    clock = [1000.0]
    monkeypatch.setattr("bratan_ai.search_location.monotonic", lambda: clock[0])
    places, lookups = [{}, {"city": "Minneapolis", "country": "US"}], []

    def geocode(*position):
        lookups.append(position)
        return places.pop(0)

    monkeypatch.setattr("bratan_ai.search_location.reverse_geocode", geocode)

    async def scenario():
        location = await home.search_location.resolve(store)
        assert location.user_location == {"city": "Fallback City"}
        assert location.coordinates == (44.980183, -93.270461)
        await home.search_location.resolve(store)
        assert lookups == [(44.98, -93.27)]
        clock[0] += 301
        location = await home.search_location.resolve(store)
        assert location.user_location == {"city": "Minneapolis", "country": "US"}
        await home.search_location.resolve(Store(tmp_path))  # Saved for the next start too.
        assert len(lookups) == 2

    asyncio.run(scenario())


def test_local_search_without_a_location_asks_for_a_place(tmp_path):
    async def scenario():
        store = Store(tmp_path)
        # Off sends no location; the demo home has no Home zone to send.
        for mode in ("off", "home"):
            store.save_settings(web_search_location=mode)
            tools = HomeTools(DemoHome(), store, "household", request_text="Weather near me?")
            tools.search = AsyncMock()
            arguments = {"query": "Weather near me?",
                         "use_default_location": True}
            result = await tools.run("web_search", arguments)
            assert result["status"] == "needs_public_location"
            tools.search.assert_not_awaited()
            assert "web_search" not in tools.allowed()
        tools = HomeTools(DemoHome(), store, "household", request_text="Weather near me?")
        tools.search = AsyncMock()
        with pytest.raises(AppError):
            await tools.run("web_search", {**arguments, "use_default_location": "yes"})

    asyncio.run(scenario())


def test_location_settings_check_their_values(tmp_path):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            client = HTTP(app)
            for body in ({"web_search_location": "elsewhere"}, {"web_search_country": "F1"},
                         {"web_search_country": "USA"}, {"web_search_city": "x" * 121},
                         {"web_search_landmark": "Place\nBellecour"},
                         {"web_search_location": "manual", "web_search_region": "Rhône"}):
                status, _ = await client.post("/api/settings", body)
                assert status == 400, body
            status, raw = await client.post("/api/settings", {
                "web_search_location": "manual", "web_search_landmark": "  Place Bellecour  ",
            })
            assert status == 200
            page = json.loads(raw)
            assert page["settings"]["web_search_landmark"] == "Place Bellecour"
            assert page["web_search_location"] == {
                "neighborhood": "", "landmark": "Place Bellecour", "has_coordinates": False,
            }
            status, raw = await client.post("/api/settings", {"web_search_location": "off"})
            assert status == 200 and json.loads(raw)["web_search_location"] is None

    asyncio.run(scenario())


def test_landmark_without_an_area_stays_out_of_the_approximate_location(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    store = Store(tmp_path)
    store.save_settings(effort="default")
    model = SearchModel(store)
    location = SearchLocation({}, landmark="Place Bellecour")
    assert asyncio.run(model.search_web("Any bakeries near me?", location=location))["sources"]
    [request] = model.requests
    assert request["tools"] == [{"type": "web_search"}]
    assert "reasoning" not in request
    assert request["instructions"].endswith(
        'Default search location: {"landmark": "Place Bellecour"}')
    # Without a Home zone time zone, the search is told the time in UTC.
    assert re.search(r"The current time is \w+, \d{4}-\d\d-\d\dT\d\d:\d\d\+00:00\.",
                     request["instructions"])


def test_search_is_told_the_local_time_of_the_home_zone(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    model = SearchModel(Store(tmp_path))
    location = SearchLocation({"city": "New York", "timezone": "America/New_York"},
                              coordinates=(40.7, -74.0))
    asyncio.run(model.search_web("Which cafés are open now?", location=location))
    [request] = model.requests
    now = datetime.now(ZoneInfo("America/New_York"))
    assert f"The current time is {now:%A}, {now:%Y-%m-%d}T" in request["instructions"]
    assert now.isoformat()[-6:] + "." in request["instructions"]


def test_incomplete_search_reports_why_and_charges_usage(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    query = "Any public releases today?"

    class Incomplete(SearchModel):
        async def stream(self, items, allowed=None, *, definitions, debug=False):
            if "web_search" in allowed:
                yield DemoProvider.call("web_search", {
                    "query": query, "use_default_location": False,
                })
                return
            [result] = [item for item in items if item.get("type") == "function_call_output"]
            assert json.loads(result["output"]) == {
                "status": "search_failed", "reason": "max_output_tokens",
                "error": "OpenAI did not complete the web search.",
            }
            yield "I couldn't verify that online."
            yield ModelResult([])

        def _events(self, key, body):
            self.requests.append(body)
            yield {"type": "response.incomplete", "response": {
                "output": [], "incomplete_details": {"reason": "max_output_tokens"},
                "usage": {"input_tokens": 100, "output_tokens": 2000},
                "tool_usage": {"web_search": {"num_requests": 1}},
            }}

    store = Store(tmp_path)
    price(store)
    tools = HomeTools(DemoHome(), store, "household", request_text=query)
    model = Incomplete(store)
    tools.search = model.search_web

    async def scenario():
        messages = [{"role": "user", "content": query}]
        return [event async for event in agent_reply(model, tools, messages)]

    with caplog.at_level(logging.INFO, logger="uvicorn.error.web_search"):
        assert asyncio.run(scenario()) == [("delta", "I couldn't verify that online.")]
    assert "Hosted web search response.incomplete (max_output_tokens)" in caplog.text
    assert len(model.requests) == 1 and not tools.has_web_result
    breakdown = store.spending_history()["monthly_breakdown"]
    assert breakdown["text_reported"] > 0 and breakdown["web_search_unpriced"] == 10_000


def test_query_may_rephrase_translate_and_keep_search_budget(tmp_path):
    request = "Какие кофейни сейчас ещё работают в пяти минутах ходьбы от меня?"

    async def scenario():
        tools = HomeTools(DemoHome(), Store(tmp_path), "household", request_text=request)
        tools.search = AsyncMock(return_value={"answer": "Public answer"})
        for query in ("", "?!", "x" * 401):
            with pytest.raises(AppError, match="short public search query"):
                await tools.run("web_search", {"query": query, "use_default_location": False})
        tools.search.assert_not_awaited()
        query = "Coffee shops open now within a 5-minute walk"
        result = await tools.run("web_search", {"query": query,
                                                "use_default_location": False})
        assert result == {"answer": "Public answer"}
        tools.search.assert_awaited_once_with(query, location=None)
        assert "web_search" not in tools.allowed()
        await tools.run("web_search", {
            "query": "Another public query", "use_default_location": False,
        })
        tools.search.assert_awaited_once()

    asyncio.run(scenario())


# A brand misheard by speech recognition, then corrected (a real speaker conversation, reworded).
MISHEARD = "Какие магазины Rewe есть около вокзала?"
NOT_FOUND = "Магазинов REWE рядом с вокзалом не нашёл."
CORRECTION = "Ты меня не так услышал, я сказал Levi's."
JOINED = "Levi's clothing stores near the railway station"


def test_saved_follow_up_may_search_with_rephrased_context(tmp_path):
    store = Store(tmp_path)
    journal = Journal(store)
    thread = journal.create(HOUSEHOLD)["id"]
    for request_id, (text, answer) in enumerate([
        (MISHEARD, NOT_FOUND), (CORRECTION, "Levi's около вокзала?"),
    ]):
        turn, _ = journal.start(thread, HOUSEHOLD, "voice", text, str(request_id))
        journal.finish(turn, answer, completed=True)
    confirmation = "Да, всё верно."
    _, context = journal.start(thread, HOUSEHOLD, "voice", confirmation, "current")

    async def scenario():
        tools = HomeTools(DemoHome(), store, HOUSEHOLD, request_text=confirmation,
                          journal=journal, thread_id=thread)
        model = CorrectedSearch()
        events = [event async for event in agent_reply(model, tools, context)]
        assert events and model.searched == [JOINED]

    asyncio.run(scenario())


class CorrectedSearch:
    """Restates the public topic and correction as a new search query in one call."""

    def __init__(self):
        self.searched = []

    async def stream(self, items, allowed=None, *, definitions, debug=False):
        outputs = [item for item in items if item.get("type") == "function_call_output"]
        if any(item.get("content") == CORRECTION for item in items) and not outputs:
            query = JOINED
            yield ModelResult([{
                "type": "function_call", "name": "web_search", "call_id": f"search{len(outputs)}",
                "arguments": json.dumps({"query": query,
                                         "use_default_location": False}),
            }])
            return
        yield NOT_FOUND
        yield ModelResult([])

    async def search_web(self, query, *, location=None):
        self.searched.append(query)
        return {"answer": "Public answer", "sources": []}


def test_unsaved_chats_and_calls_search_with_rephrased_context(tmp_path):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            runtime.provider = model = CorrectedSearch()
            history = [{"role": "user", "content": MISHEARD},
                       {"role": "assistant", "content": NOT_FOUND}]
            await HTTP(app).ask(CORRECTION, history)
            assert model.searched == [JOINED]

            runtime.provider = model = CorrectedSearch()
            session = VoiceConversation(None, runtime, "reader")
            await spoken_turn(session, MISHEARD)
            await spoken_turn(session, CORRECTION)
            assert model.searched == [JOINED]
            with runtime.store.connect() as db:
                assert db.execute("SELECT COUNT(*) FROM turn").fetchone()[0] == 0

    asyncio.run(scenario())


def test_web_search_allows_respelled_brand_and_numbers(tmp_path):
    request = "Есть ли севернее сорок седьмой улицы магазины Левис, Левис?"
    query = "Levi's stores north of 47th Street"

    async def scenario():
        tools = HomeTools(DemoHome(), Store(tmp_path), "household", request_text=request)
        tools.search = AsyncMock(return_value={"answer": "Public answer"})
        assert await tools.run("web_search", {
            "query": query,
            "use_default_location": False}) == {"answer": "Public answer"}
        tools.search.assert_awaited_once_with(query, location=None)

    asyncio.run(scenario())


def test_only_the_answer_and_its_web_sources_are_returned():
    source = {"type": "url_citation", "url": "https://example.org/a"}
    result = public_result([{"type": "reasoning"}, {"type": "message", "content": [
        {"type": "refusal", "refusal": "No."},
        {"type": "output_text", "text": "Yes.", "annotations": [
            {"type": "file_citation"}, {**source, "url": "https://[broken"},
            {**source, "url": "ftp://example.org/b"}, source]}]}])
    assert result["answer"] == "Yes."
    assert [item["url"] for item in result["sources"]] == ["https://example.org/a"]


def searching(event, action):
    return {"type": f"response.output_item.{event}", "item": {
        "type": "web_search_call", "id": "ws_1", "action": {"type": action}}}


CREATED, STOPPED = {"type": "response.created"}, {"type": "error"}


@pytest.mark.parametrize(("events", "searches"), [
    ([], None), ([STOPPED], None), ([CREATED, STOPPED], 0), ([CREATED], 0),
    ([CREATED, searching("added", "search")], 1),
    ([CREATED, searching("added", "search"), searching("done", "search"), STOPPED], 1),
    ([CREATED, searching("done", "open_page"), STOPPED], 0)])
def test_a_search_that_breaks_off_costs_what_was_seen_of_it(
        tmp_path, monkeypatch, events, searches):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    store, bodies = Store(tmp_path), []
    price(store, {"web_search": {"calls": 10_000}, "gpt-6-luna": {"input": 1, "output": 1}})
    model = OpenAIProvider(store)

    def answer(key, body):
        bodies.append(body)
        yield from events

    model._events = answer
    with pytest.raises(AppError, match="ended the web search before completing it"):
        asyncio.run(model.search_web("Four"))
    prompt = len(json.dumps(bodies[0], ensure_ascii=False).encode()) // 4
    assert store.usage()["daily"] == (
        0 if searches is None else 10_000 * searches + prompt) and prompt > 100
