"""Public context isolation and the separate hosted-search fee through the normal chat route."""

import asyncio
import json
from threading import Event
from unittest.mock import AsyncMock

import pytest
from bratan_ai.assistant import HomeTools
from bratan_ai.costs import prices_from
from bratan_ai.demo import DemoHome, DemoProvider
from bratan_ai.errors import AppError
from bratan_ai.home import HomeAssistant
from bratan_ai.provider import ModelResult, OpenAIProvider
from bratan_ai.store import Store
from bratan_ai.web_search import public_result
from openai_prices import price
from test_app import HTTP
from test_speaker import session_app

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
                                                        "share_home_data": False})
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


def test_search_waits_for_voice_commit_and_rejects_ungrounded_data(tmp_path):
    async def scenario():
        tools = HomeTools(DemoHome(), Store(tmp_path), "household",
                          request_text="Check public weather in New York")
        tools.search = AsyncMock(return_value={"answer": "Public answer"})
        tools.consent = AsyncMock()
        tools.consent.evaluate.return_value = None, {"approved": False}
        tools.consent.traces = []
        tools.write_gate = asyncio.Event()
        task = asyncio.create_task(tools.run("web_search", {"query": "weather in New York",
                                                            "share_home_data": False}))
        await asyncio.sleep(0)
        assert not task.done()
        tools.search.assert_not_awaited()
        tools.write_gate.set()
        assert await task == {"answer": "Public answer"}
        tools.search.assert_awaited_once_with("weather in New York")
        assert "web_search" not in tools.allowed() and "control_home" not in tools.allowed()

        tools.search_attempted = tools.has_web_result = False
        ungrounded = {"query": "weather compared with a household reading of 17.325 C"}
        result = await tools.run("web_search", {**ungrounded, "share_home_data": False})
        assert result["status"] == "needs_public_query"
        result = await tools.run("web_search", {**ungrounded, "share_home_data": True})
        assert result["status"] == "not_authorized"
        tools.search.assert_awaited_once()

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
                    "query": query, "share_home_data": False,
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
