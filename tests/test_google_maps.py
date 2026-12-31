"""Maps contracts, privacy, metering, timezone resolution and shared agent permissions."""

import asyncio
import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
import requests
from bratan_ai import google_maps
from bratan_ai.assistant import HomeTools, reply
from bratan_ai.demo import DemoHome, DemoProvider
from bratan_ai.errors import AppError
from bratan_ai.google_maps import GoogleMaps, MapsTurn, validate_places, validate_weather
from bratan_ai.journal import Journal
from bratan_ai.knowledge import Knowledge
from bratan_ai.provider import DebugFrame, ModelResult
from bratan_ai.search_location import SearchLocation
from bratan_ai.store import Store
from bratan_ai.units import Units
from test_app import HTTP
from test_speaker import session_app

KEY = "fixture-not-a-real-google-key"
ESSENTIALS = "Maps Grounding Essentials"
PRO = "Maps Grounding Pro"
SOURCE = {"title": "Google Maps", "url": "https://maps.google.com/example"}
HOME_FIXTURE = SearchLocation(
    {"timezone": "America/New_York", "country": "US"}, coordinates=(40.0, -73.0)
)
SEARCH = {
    "query": "coffee",
    "near": "$home",
    "limit": None,
    "extended_details": False,
    "max_walk_minutes": 10,
}


def fixture_places():
    return {
        "summary": "PRIVATE_MAPS_RESULT [0] [1] [2]",
        "contentToken": "hidden",
        "places": [
            {
                "id": str(i),
                "attribution": SOURCE,
                "googleMapsLinks": {"placeUrl": SOURCE["url"]},
                "location": {"latitude": 40, "longitude": -73},
            }
            for i in range(3)
        ],
    }


class FixtureMaps:
    def __init__(self):
        self.requests = []

    async def call(self, method, body, sku):
        self.requests.append((method, body, sku))
        await asyncio.sleep(0)
        if method == "searchText":
            return fixture_places()
        if method == "computeRoutes":
            val = body["destination"]["placeId"]
            if val == "2":
                raise AppError("Route unavailable", 502)
            return {
                "routes": [
                    {
                        "duration": "600s" if val == "0" else "600.1s",
                        "distanceMeters": 800,
                        "attribution": SOURCE,
                        "retrievalToken": "hidden",
                    }
                ]
            }
        if method == "lookupWeather":
            if "date" in body and body.get("hour") is None:
                weather = {
                    "date": body["date"],
                    "maxTemperature": {"degrees": 7, "unit": "CELSIUS"},
                }
            else:
                weather = {
                    "dateTime": "2026-12-22T00:00:00Z",
                    "temperature": {"degrees": 0, "unit": "CELSIUS"},
                    "relativeHumidity": 0,
                    "precipitation": {"probability": {"percent": 0}},
                }
            return {"weather": {**weather, "attribution": SOURCE}, "timeZone": "Asia/Tokyo"}
        raise AssertionError(method)


def test_places_strict_walking_limit_preserves_summary_order_and_sources():
    async def scenario():
        client = FixtureMaps()
        turn = MapsTurn(client)
        value = await turn.places(validate_places(SEARCH), HOME_FIXTURE)
        assert value["status"] == "partial"
        assert value["data"]["summary"] == fixture_places()["summary"]
        assert [p["index"] for p in value["data"]["places"]] == [0, 1, 2]
        assert [p["reachability"]["status"] for p in value["data"]["places"]] == [
            "within_limit",
            "outside_limit",
            "unverified",
        ]
        assert value["data"]["places"][1]["reachability"]["duration_s"] == 600.1
        assert client.requests[0] == (
            "searchText",
            {
                "textQuery": "coffee",
                "pageSize": 5,
                "includeExtendedDetails": False,
                "locationBias": {"circle": {"center": {"latitude": 40.0, "longitude": -73.0}}},
                "regionCode": "US",
            },
            ESSENTIALS,
        )
        assert len(client.requests) == 4
        assert "retrievalToken" not in str(value) and "contentToken" not in str(value)
        assert "latitude" not in str(value) and "placeId" not in str(value)
        assert all(req[2] == ESSENTIALS for req in client.requests)
        client.requests.clear()
        value = await MapsTurn(client).places(
            validate_places({**SEARCH, "limit": 8}), HOME_FIXTURE
        )
        assert client.requests[0][2] == PRO
        assert len(client.requests) == 4 and value["status"] == "partial"

    asyncio.run(scenario())


def test_public_location_and_query_validations():
    assert validate_places({**SEARCH, "query": "Cafés ouverts", "near": "Tour Eiffel"}) == (
        "Cafés ouverts", "Tour Eiffel", 5, False, 10,
    )
    assert validate_weather({"location": "Tokyo", "times": [{"day": 0, "hour": None}]}) == (
        "Tokyo", [(0, None)],
    )
    for query in (None, "", "?!", "x" * 401):
        with pytest.raises(AppError, match="short public"):
            validate_places({**SEARCH, "query": query})
    with pytest.raises(AppError, match="coordinates|origin"):
        validate_places({**SEARCH, "near": None})
    with pytest.raises(AppError, match="between"):
        validate_places({**SEARCH, "limit": 11})
    with pytest.raises(AppError, match="short public"):
        validate_weather({"location": "  ", "times": [{"day": 0, "hour": None}]})
    with pytest.raises(AppError, match="requires a date"):
        validate_weather({"location": "$home", "times": [{"day": None, "hour": 3}]})
    with pytest.raises(AppError, match="valid calendar"):
        validate_weather({"location": "$home", "times": [{"day": "2026-02-30", "hour": 3}]})


def test_weather_uses_destination_local_date_and_reuses_current_lookup(monkeypatch):
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 21, 20, tzinfo=UTC).astimezone(tz)

    monkeypatch.setattr(google_maps, "datetime", FixedDateTime)

    async def scenario():
        client = FixtureMaps()
        args = validate_weather(
            {
                "location": "Tokyo",
                "times": [
                    {"day": None, "hour": None},
                    {"day": 0, "hour": None},
                    {"day": 1, "hour": 0},
                    {"day": 0, "hour": None},
                ],
            },
        )
        data = await MapsTurn(client).weather(args, None)
        assert data["status"] == "ok" and data["data"]["timezone"] == "Asia/Tokyo"
        assert len(client.requests) == 3  # one current/time-zone lookup, reused; two forecasts
        assert "date" not in client.requests[0][1]
        assert client.requests[1][1]["date"] == {"year": 2026, "month": 12, "day": 22}
        assert client.requests[2][1]["hour"] == 0
        assert client.requests[2][1]["date"]["day"] == 23
        assert all(body["capabilities"] == ["WEATHER"] for _, body, _ in client.requests)
        now = data["data"]["results"][0]["weather"]
        assert now["temperature_c"] == 0 and now["humidity_pct"] == 0
        assert now["time"] == "2026-12-22T09:00:00+09:00"
        assert now["source"] == SOURCE
        client.requests.clear()
        await MapsTurn(client).weather(("$home", [(0, None)]), HOME_FIXTURE)
        assert len(client.requests) == 1  # no remote timezone preflight for configured home

    asyncio.run(scenario())


def test_maps_availability_privacy_and_no_observations(tmp_path, monkeypatch):
    async def scenario():
        store, home = Store(tmp_path), DemoHome()
        knowledge = Knowledge(store)
        tools = HomeTools(
            home, store, "household", knowledge=knowledge, request_text="coffee near me"
        )
        fixture = FixtureMaps()
        tools.maps = MapsTurn(fixture)
        assert not google_maps.MAPS_NAMES & {d["name"] for d in tools.definitions()}
        store.replace_maps_key(KEY)
        assert not google_maps.MAPS_NAMES & tools.available()  # verification is independent of key
        store.save_settings(maps_llm_verified=1)
        assert google_maps.MAPS_NAMES <= tools.available()
        knowledge.set_tool("lookup_weather", False)
        assert "lookup_weather" not in tools.allowed()
        assert "lookup_weather" not in {d["name"] for d in tools.definitions()}
        result = await tools.run("search_places", SEARCH)
        assert result["status"] == "needs_location" and not fixture.requests
        monkeypatch.setattr(tools, "maps_home_location", AsyncMock(return_value=HOME_FIXTURE))
        assert (await tools.run("search_places", SEARCH))["status"] == "partial"
        assert not tools.observations and "search_places" not in tools.allowed()
        assert "control_home" not in tools.allowed()
        store.clear_maps_key()
        assert not google_maps.MAPS_NAMES & {d["name"] for d in tools.definitions()}

    asyncio.run(scenario())


def test_google_maps_transport_receipts_and_errors(tmp_path, monkeypatch):
    store = Store(tmp_path)
    store.replace_maps_key(KEY)
    response = Mock(status_code=200)
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.iter_content.return_value = [json.dumps(fixture_places()).encode()]
    transport = Mock()
    transport.post.return_value = response
    monkeypatch.setattr(google_maps.HTTP, "session", transport, raising=False)
    client = GoogleMaps(store)
    body = {"textQuery": "coffee"}
    assert client._post("searchText", body, ESSENTIALS) == fixture_places()
    assert transport.post.call_args.args == ("https://mapstools.googleapis.com/v1:searchText",)
    assert transport.post.call_args.kwargs["headers"] == {"X-Goog-Api-Key": KEY}
    assert transport.post.call_args.kwargs["allow_redirects"] is False
    transport.post.side_effect = requests.Timeout("possibly private details")
    with pytest.raises(AppError, match="timed out") as error:
        client._post("lookupWeather", {}, ESSENTIALS)
    assert "possibly private" not in str(error.value)
    assert store.maps_usage() == {ESSENTIALS: 2}
    with store.connect() as db:
        assert "PRIVATE_MAPS_RESULT" not in str([*map(dict, db.execute("SELECT * FROM usage"))])


def test_maps_requests_are_counted_for_the_month_without_a_cost(tmp_path):
    store = Store(tmp_path)
    store.count_maps_call(PRO)
    with store.connect() as db:
        db.execute("UPDATE usage SET created='2026-01-01T00:00:00+00:00'")
    for sku in (ESSENTIALS, PRO, ESSENTIALS):
        store.count_maps_call(sku)
    assert store.maps_usage() == {ESSENTIALS: 2, PRO: 1}
    usage = store.usage()
    assert usage["monthly"] == usage["unsettled"] == store.prices()["unpriced"] == 0
    assert Store._maps_month(datetime(2026, 12, 1, 7, tzinfo=UTC)) == "2026-11-01T07:00:00+00:00"


def test_maps_key_endpoint_no_plaintext_and_model_change_resets_verification(tmp_path):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            client = HTTP(app)
            status, _ = await client.post("/api/maps-key", {"key": KEY})
            assert status == 403  # demo refuses credentials
            app.state.runtime.demo = False  # test production handler without external HA
            status, raw = await client.post("/api/maps-key", {"key": KEY})
            assert status == 200 and json.loads(raw)["has_key"]
            status, raw = await client.request("/api/status")
            assert status == 200 and KEY not in raw.decode()
            assert json.loads(raw)["has_maps_key"]
            store = app.state.runtime.store
            assert store.maps_key() == KEY and store.maps_vault.exists()
            status, raw = await client.post("/api/settings", {"maps_llm_verified": True})
            assert status == 200 and json.loads(raw)["settings"]["maps_llm_verified"]
            status, raw = await client.post("/api/settings", {"model": "other-model"})
            assert status == 200 and not json.loads(raw)["settings"]["maps_llm_verified"]
            status, raw = await client.post("/api/maps-key", {"clear": True})
            assert status == 200 and not json.loads(raw)["has_key"]

    asyncio.run(scenario())


def test_maps_tool_result_never_enters_journal_or_debug_trace(tmp_path):
    class Model:
        maps = FixtureMaps()

        async def stream(self, context, allowed, *, definitions, debug=False):
            if not any(item.get("type") == "function_call_output" for item in context):
                assert "search_places" in allowed
                yield DemoProvider.call(
                    "search_places", {**SEARCH, "near": "Tokyo", "max_walk_minutes": None}
                )
                return
            assert "PRIVATE_MAPS_RESULT" in str(context) and not debug
            assert "control_home" not in allowed
            if debug:
                yield DebugFrame("Should never be saved", context)
            yield "Google Maps: coffee [source](https://maps.google.com/example)"
            yield ModelResult([])

    async def scenario():
        store = Store(tmp_path)
        store.replace_maps_key(KEY)
        store.save_settings(maps_llm_verified=1)
        journal = Journal(store)
        thread = journal.create("household")["id"]
        turn, messages = journal.start(thread, "household", "text", "coffee near Tokyo", "test")
        tools = HomeTools(DemoHome(), store, "household", request_text="coffee near Tokyo")
        events = [
            event
            async for event in reply(
                Model(), tools, messages, debug=True
            )
        ]
        assert "PRIVATE_MAPS_RESULT" not in str(events) and not tools.observations
        assert "omitted Google Maps data" in str(events)
        assert "https://maps.google.com/example" in str(events)
        for kind, event in events:
            if kind == "debug":
                journal.append_trace(turn, event)
        saved = journal.trace(thread, turn, "household")
        assert "PRIVATE_MAPS_RESULT" not in str(saved)
        assert SOURCE["url"] not in str(saved)
        assert "contentToken" not in str(saved) and "retrievalToken" not in str(saved)
        frame = next(f for f in saved if f["label"] == "Home Assistant tool results")
        projection = json.loads(frame["data"][0]["output"])
        assert projection["status"] == "ok" and projection["error"] is None
        assert projection["data"]["place_count"] == 3
        assert projection["data"]["summary_present"] is True

    asyncio.run(scenario())


def test_web_search_after_maps_does_not_persist_maps_derived_query_or_reply(tmp_path):
    class Model:
        maps = FixtureMaps()

        async def stream(self, context, allowed, *, definitions, debug=False):
            outputs = [item for item in context if item.get("type") == "function_call_output"]
            if not outputs:
                yield DemoProvider.call(
                    "search_places", {**SEARCH, "near": "Tokyo", "max_walk_minutes": None}
                )
            elif len(outputs) == 1:
                assert not debug and "web_search" in allowed
                # Simulate a model disobeying the instruction not to forward raw Maps content.
                # The hosted search below is a local stub, never an external provider call.
                yield DemoProvider.call("web_search", {
                    "query": "PRIVATE_MAPS_RESULT",
                    "use_default_location": False,
                })
            else:
                assert "PRIVATE_MAPS_RESULT" in str(context) and not debug
                yield "A public answer."
                yield ModelResult([])

        async def search_web(self, query, *, location=None):
            assert query == "PRIVATE_MAPS_RESULT"
            return {"answer": query, "sources": []}

    async def scenario():
        store = Store(tmp_path)
        store.replace_maps_key(KEY)
        store.save_settings(maps_llm_verified=1)
        tools = HomeTools(DemoHome(), store, "household", request_text="Coffee near Tokyo")
        events = [event async for event in reply(
            Model(), tools, [{"role": "user", "content": "Coffee near Tokyo"}], debug=True
        )]
        assert "PRIVATE_MAPS_RESULT" not in str(events)
        assert "omitted after Google Maps lookup" in str(events)
        assert not tools.observations

    asyncio.run(scenario())


def test_maps_paraphrase_passes_on_first_attempt_preserving_diagnostics(tmp_path, monkeypatch):
    async def scenario():
        user = ("А какие есть кофейни сейчас в радиусе пяти минут ходьбы от меня, "
                "которые еще работают?")
        store = Store(tmp_path)
        store.replace_maps_key(KEY)
        store.save_settings(maps_llm_verified=1)
        tools = HomeTools(DemoHome(), store, "household", request_text=user)
        fixture = FixtureMaps()
        tools.maps = MapsTurn(fixture)
        monkeypatch.setattr(tools, "maps_home_location", AsyncMock(return_value=HOME_FIXTURE))
        query = "ближайшие кофейни открытые сейчас"
        value = await tools.run("search_places", {
            **SEARCH, "query": query, "max_walk_minutes": 5,
        })
        assert value["status"] == "partial"
        assert fixture.requests[0][1]["textQuery"] == query
        assert len(fixture.requests) == 4
        assert tools.debug_frames[-1]["data"]["attempted_requests"] == 4
        assert tools.has_maps_result and "search_places" not in tools.allowed()
        projected = google_maps.trace_result("search_places", value)
        assert projected["data"]["walking_checks"] == {
            "within_limit": 0, "outside_limit": 2, "unverified": 1,
        }
        assert "duration_s" not in str(projected) and "PRIVATE_MAPS_RESULT" not in str(projected)

    asyncio.run(scenario())


def test_weather_allows_translated_explicit_anchor(tmp_path):
    async def scenario():
        store = Store(tmp_path)
        store.replace_maps_key(KEY)
        store.save_settings(maps_llm_verified=1)
        tools = HomeTools(DemoHome(), store, "household", request_text="Какая погода в Токио?")
        fixture = FixtureMaps()
        tools.maps = MapsTurn(fixture)
        value = await tools.run("lookup_weather", {
            "location": "Tokyo", "times": [{"day": None, "hour": None}],
        })
        assert value["status"] == "ok"
        assert len(fixture.requests) == 1
        assert fixture.requests[0][1]["location"] == {"address": "Tokyo"}

    asyncio.run(scenario())


def test_maps_trace_empty_and_weather_partial_diagnostics():
    empty = google_maps.result("no_results", {"places": [], "summary": "", "warnings": []})
    assert google_maps.trace_result("search_places", empty)["data"]["place_count"] == 0
    weather = google_maps.result("partial", {"timezone": "Asia/Tokyo", "results": [
        {"requested": {"day": 0, "hour": 1}, "error": None,
         "weather": {"temperature_c": 42, "source": SOURCE}},
        {"requested": {"day": 1, "hour": 2}, "error": "Google Maps timed out."},
    ]})
    trace = google_maps.trace_result("lookup_weather", weather)
    assert trace["data"] == {
        "lookup_count": 2, "successful_count": 1, "timezone_resolved": True,
        "failed_lookups": [weather["data"]["results"][1]],
    }
    assert "Asia/Tokyo" not in str(trace) and SOURCE["url"] not in str(trace)
    assert "temperature_c" not in str(trace)
    # The generic dispatcher can reject a disabled, malformed or over-limit call before Maps.
    assert google_maps.trace_result("search_places", {"error": "Invalid tool arguments."})[
        "error"] == "Invalid tool arguments."


def test_maps_worker_cancellation_does_not_release_slot_early(tmp_path, monkeypatch):
    import threading

    async def scenario():
        client = GoogleMaps(Store(tmp_path))
        client.slots = asyncio.Semaphore(1)
        started, release = threading.Event(), threading.Event()
        dispatched = []

        def worker(method, body, sku):
            dispatched.append(method)
            if method == "searchText":
                started.set()
                assert release.wait(2)
            return {}

        monkeypatch.setattr(client, "_post", worker)
        first = asyncio.create_task(client.call("searchText", {}))
        assert await asyncio.to_thread(started.wait, 2)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.create_task(client.call("lookupWeather", {}))
        try:
            await asyncio.sleep(0.01)
            assert dispatched == ["searchText"] and not second.done()
        finally:
            release.set()
        assert await asyncio.wait_for(second, 2) == {}
        assert dispatched == ["searchText", "lookupWeather"]

    asyncio.run(scenario())


def test_maps_result_requires_verified_llm_and_explicit_prefix_no_retry(tmp_path, monkeypatch):
    from bratan_ai.provider import CacheOptionsRejected, OpenAIProvider

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    store = Store(tmp_path)
    provider = OpenAIProvider(store)
    calls = [
        {"type": "function_call", "name": "search_places", "call_id": "a", "arguments": "{}"},
        {
            "type": "function_call_output",
            "call_id": "a",
            "output": json.dumps({"data": {"summary": "fixture"}}),
        },
    ]
    prefix = [
        {
            "role": "developer",
            "content": [
                {
                    "type": "input_text",
                    "text": "stable prefix",
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                }
            ],
        }
    ]
    sent = []

    def rejected(key, body):
        sent.append(body)
        raise CacheOptionsRejected
        yield  # pragma: no cover - make a generator without sending any events

    monkeypatch.setattr(provider, "_events", rejected)

    async def run(items):
        return [event async for event in provider.stream(items, definitions=[], debug=True)]

    with pytest.raises(AppError, match="verified LLM"):
        asyncio.run(run([*prefix, *calls]))
    store.save_settings(maps_llm_verified=1)
    with pytest.raises(AppError, match="explicit prefix"):
        asyncio.run(run(calls))
    assert not sent
    with pytest.raises(AppError, match="does not support explicit"):
        asyncio.run(run([*prefix, *calls]))
    assert len(sent) == 1 and sent[0]["prompt_cache_options"] == {"mode": "explicit"}
    assert store.usage()["unsettled"] == 0


@pytest.mark.parametrize("times", [
    [], [{"day": None}], [{"day": 1.5, "hour": None}], [{"day": "soon", "hour": None}]])
def test_weather_needs_clear_times(times):
    with pytest.raises(AppError):
        validate_weather({"location": "Tokyo", "times": times})


def test_every_weather_fact_is_told_in_local_time():
    zone = google_maps.timezone("Asia/Tokyo")
    value = google_maps.weather_value({
        "date": {"year": 2026}, "weatherCondition": {"type": "CLOUDY"},
        "precipitation": {"probability": {"type": "SNOW"}},
        "wind": {"direction": {"degrees": 90}},
        "sunEvents": {"sunriseTime": "2026-12-21T21:47:00Z", "sunsetTime": "later"},
        "moonEvents": {"moonPhase": "FULL_MOON", "moonriseTimes": ["2026-12-22T07:00:00Z", "no"]},
        "attribution": {"title": "Google Maps", "url": "https://[broken"}}, zone, Units())
    assert value.pop("source") is None  # Its address cannot be opened.
    assert value == {
        "condition": "CLOUDY", "precipitation_type": "SNOW", "wind_direction_deg": 90,
        "sunrise": "2026-12-22T06:47:00+09:00", "moon_phase": "FULL_MOON",
        "moonrise": ["2026-12-22T16:00:00+09:00"]}
    with pytest.raises(AppError, match="no weather measurements"):
        google_maps.weather_value({}, zone, Units())
    assert google_maps.timezone("Mars/Olympus") is None
    assert google_maps.local_time("2026-12-22T00:00:00", zone) is None


@pytest.mark.parametrize(("answer", "refusal"), [
    ({"status": 429, "body": b"{}"}, "reached a request quota"),
    ({"status": 500, "body": b"{}"}, "could not complete the request"),
    ({"body": b"[" + b" " * google_maps.MAX_RESPONSE_BYTES}, "too much data"),
    ({"body": b"[]"}, "connection or response failed"),
    ({"error": requests.ConnectionError("private")}, "connection or response failed"),
    (None, "Add a Google Maps API key")])
def test_a_failed_maps_request_says_why_and_is_counted(tmp_path, monkeypatch, answer, refusal):
    store = Store(tmp_path)
    if answer is not None:
        store.replace_maps_key(KEY)
    answer = answer or {}
    response = MagicMock(status_code=answer.get("status", 200))
    response.__enter__.return_value, response.content = response, answer.get("body", b"")
    response.iter_content.return_value = [response.content]
    session = Mock(post=Mock(return_value=response, side_effect=answer.get("error")))
    monkeypatch.delattr(google_maps.HTTP, "session", raising=False)
    monkeypatch.setattr(google_maps.requests, "Session", lambda: session)
    with pytest.raises(AppError, match=refusal) as refused:
        GoogleMaps(store)._post("searchText", {}, ESSENTIALS)
    monkeypatch.delattr(google_maps.HTTP, "session", raising=False)
    assert "private" not in str(refused.value)
    assert store.maps_usage().get(ESSENTIALS, 0) == bool(answer)


LANDMARK = SearchLocation({"city": "Example City", "country": "US"}, landmark="Example Museum")
CITY = SearchLocation({"city": "Example City"})


@pytest.mark.parametrize(("location", "answer", "refusal"), [
    (None, {}, "Ask for a public city"), (CITY, {}, "needs a public landmark"),
    (LANDMARK, {"places": {}}, "invalid place search"),
    (LANDMARK, {"places": [{}] * 11}, "too much place data")])
def test_a_walk_needs_a_known_start_and_a_readable_answer(location, answer, refusal):
    turn = MapsTurn(Mock(call=AsyncMock(return_value=answer)))
    with pytest.raises(AppError, match=refusal):
        asyncio.run(turn.places(validate_places(SEARCH), location))


def test_a_walk_from_a_landmark_says_where_it_starts():
    client = Mock(call=AsyncMock(return_value={"places": [{"id": ""}]}))
    value = asyncio.run(MapsTurn(client).places(validate_places(SEARCH), LANDMARK))
    assert value["data"]["places"][0]["reachability"]["status"] == "unverified"
    assert any("configured public landmark" in warning for warning in value["data"]["warnings"])
    [(_, request, _)] = [call.args for call in client.call.await_args_list]
    assert request["textQuery"] == "coffee near Example Museum, Example City, US"


def test_weather_that_cannot_be_looked_up_says_why():
    async def lookup(answers, times):
        client = Mock(call=AsyncMock(side_effect=answers))
        return await MapsTurn(client).weather(
            validate_weather({"location": "Tokyo", "times": times}), None)

    with pytest.raises(AppError, match="did not resolve the location timezone"):
        asyncio.run(lookup([{}], [{"day": 1, "hour": None}]))
    late = asyncio.run(lookup([TimeoutError()], [{"day": None, "hour": None}]))
    assert late["status"] == "provider_error"
    assert "time limit" in late["data"]["results"][0]["error"]


def test_a_turn_looks_up_all_that_its_tools_accept():
    async def answer(method, body, sku):
        return {"places": [{"id": str(index)} for index in range(10)],
                "routes": [{"duration": "60s"}],
                "weather": {"temperature": {"degrees": 1}}, "timeZone": "Asia/Tokyo"}

    async def scenario():
        turn = MapsTurn(Mock(call=AsyncMock(side_effect=answer)))
        places = await turn.places(validate_places({**SEARCH, "limit": 10}), HOME_FIXTURE)
        weather = await turn.weather(validate_weather({"location": "Tokyo", "times": [
            {"day": 0, "hour": hour} for hour in range(24)]}), None)
        assert places["status"] == weather["status"] == "ok"
        assert turn.calls == 11 + 25  # A search and ten walks; the time zone and 24 hours.

    asyncio.run(scenario())


def test_a_maps_tool_answers_with_its_refusal(tmp_path):
    async def scenario():
        home = DemoHome()
        home.refresh = AsyncMock(side_effect=AppError("Offline.", 503))
        tools = HomeTools(home, Store(tmp_path), "reader")
        tools.maps = MapsTurn(FixtureMaps())
        assert (await tools.search_places({"query": ""}))["status"] == "invalid_request"
        disabled = await tools.search_places({**SEARCH, "near": "Tokyo", "max_walk_minutes": None})
        assert disabled["status"] == "not_authorized"
        tools.store.save_settings(web_search_location="home")
        assert (await tools.search_places(SEARCH))["status"] == "needs_location"
        home.refresh.assert_awaited_once()

    asyncio.run(scenario())
