"""TypeSafe's side of the prompt selection: requests, their cost, and what a failure leads to."""

import asyncio
import json
import threading
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import requests
from bratan_ai import typesafe
from bratan_ai.errors import AppError
from bratan_ai.external_costs import RATE_SOURCES, fetch_typesafe
from bratan_ai.rates import price_row
from bratan_ai.speech_providers import ProviderHealth
from bratan_ai.store import Store
from bratan_ai.typesafe import Jev
from test_speaker import wait_for
from test_speech_settings import scenario
from urllib3.exceptions import ProtocolError

KEY = "fixture-typesafe-" + "t" * 24
MODEL = "jev-1.16.0"
STATE = {"message": "Lights off"}
QUESTIONS = {"a0": {"type": "noul", "instructions": "Is it about a lamp?"}, "b0": {
    "type": "choice", "instructions": "Which one is it?", "criteria": {"Desk": None, "Hall": ""}}}
LIKELY = {"a0": .9, "b0": {"Desk": .7, "Hall": .3}}
CHOSEN = {"selection_provider": "typesafe"}


def reply(status=200, body=None, **headers):
    return SimpleNamespace(status_code=status, headers={
        name.replace("_", "-"): value for name, value in headers.items()},
        json=Mock(side_effect=ValueError) if body is None else lambda: body, close=lambda: None)


def answers(tokens=100, **likely):
    likely = likely or LIKELY
    return reply(body={"model": MODEL, "usage": {"input_tokens": tokens}, "answers": {
        name: {"type": "choice", "probabilities": how} if isinstance(how, dict) else {
            "type": "noul", "noul": how} for name, how in likely.items()}})


class Side:
    """TypeSafe's side: one reply for each request, or an error, or something to wait for first."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def answer(self, session, method, url, **options):
        self.requests.append(SimpleNamespace(
            method=method, url=url, trust_env=session.trust_env, **options))
        step = self.replies.pop(0)
        if isinstance(step, threading.Event):
            assert step.wait(20)
            step = self.replies.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


@pytest.fixture
def side(monkeypatch):
    side = Side()

    def request(session, method, url, **options):
        return side.answer(session, method, url, **options)

    monkeypatch.setattr(requests.Session, "request", request)
    return side


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(typesafe, "monotonic", lambda: clock.now)
    return clock


@pytest.fixture
def jev(tmp_path):
    store = Store(tmp_path)
    store.replace_speech_key("typesafe", KEY)
    store.save_settings(**CHOSEN)
    store.save_provider_prices("typesafe", [price_row(
        "typesafe", "selection", MODEL, "input", "openrouter", .042, "2026-12-30")])
    return Jev(store, ProviderHealth())


def asked(jev):
    return asyncio.run(jev.ask(STATE, QUESTIONS))


def fails(jev, code):
    with pytest.raises(AppError) as failure:
        asked(jev)
    assert failure.value.code == code
    return str(failure.value)


def receipts(store):
    with store.connect() as db:
        return [dict(row) for row in db.execute("SELECT * FROM usage ORDER BY id")]


def test_a_request_tells_the_key_only_in_a_header_and_is_paid_by_its_tokens(jev, side):
    side.replies = [answers(5000), answers()]
    likely, facts = asked(jev)
    assert likely == LIKELY
    assert (facts["model"], facts["questions"], facts["tokens"]) == (MODEL, 2, 5000)
    [sent] = side.requests
    assert (sent.method, sent.url) == ("POST", "https://api.typesafe.ai/v1/systemone")
    assert json.loads(sent.data) == {"model": MODEL, "state": STATE, "questions": QUESTIONS}
    assert sent.headers["Authorization"] == f"Bearer {KEY}" and KEY not in sent.url
    assert not sent.trust_env and not sent.allow_redirects and sent.timeout == (.7, .7)
    [receipt] = receipts(jev.store)
    assert (receipt["billing"], receipt["provider"], receipt["model"]) == (
        "selection", "typesafe", MODEL)
    assert receipt["settled"] and receipt["input_tokens"] == 5000
    assert receipt["micro_usd"] == 210
    assert jev.store.spending_history()["monthly_breakdown"] == {"selection_reported": 210}
    jev.store.save_settings(jev_server="us")
    asked(jev)
    assert side.requests[-1].url == "https://api.us.typesafe.ai/v1/systemone"


@pytest.mark.parametrize(("answer", "code", "words"), [
    (reply(503), "http_503", "TypeSafe answered jev-1.16.0 with HTTP 503."),
    (reply(529, {}), "http_529", "TypeSafe is overloaded."),
    (reply(429, {}), "http_429", "TypeSafe reached a rate limit."),
    (reply(body={"answers": {}}), "answer", "TypeSafe's answer cannot be read."),
    (answers(a0=.5), "answer", "TypeSafe's answer cannot be read."),
    (answers(a0=.5, b0={"Desk": 1}), "answer", "TypeSafe's answer cannot be read."),
    (requests.ReadTimeout(), "connection", "The connection to TypeSafe was interrupted.")])
def test_after_two_failures_in_a_row_turns_do_without_it_for_a_while(
        jev, side, clock, caplog, answer, code, words):
    side.replies = [answer, answers(), answer, answer, answer, answers()]
    assert fails(jev, code) == words
    assert jev.ready()  # One may be chance.
    asked(jev)
    fails(jev, code)
    assert jev.ready()
    fails(jev, code)
    assert not jev.ready() and jev.trouble() == words
    assert f"provider event=paused provider=typesafe code={code} seconds=30" in caplog.text
    clock.now += 31
    assert jev.ready()
    fails(jev, code)
    clock.now += 31  # The next pause is twice as long.
    assert not jev.ready()
    clock.now += 30
    asked(jev)
    assert (jev.failures, jev.health.view()) == (0, {})
    assert all(receipt["settled"] for receipt in receipts(jev.store))


def test_an_answer_that_comes_too_late_is_paid_for_all_the_same(jev, side):
    late = threading.Event()
    jev.store.save_settings(jev_ms=200)
    side.replies = [late, answers(700)]
    assert fails_while(jev, late) == "TypeSafe did not answer in time."
    assert jev.failures == 1


def fails_while(jev, late):
    """What ask() says of an answer that comes only after it."""
    async def run():
        with pytest.raises(AppError) as failure:
            await jev.ask(STATE, QUESTIONS)
        assert failure.value.code == "timeout" and not receipts(jev.store)[0]["settled"]
        late.set()
        await wait_for(lambda: receipts(jev.store)[0]["settled"])
        assert receipts(jev.store)[0]["input_tokens"] == 700
        return str(failure.value)

    return asyncio.run(run())


def test_it_waits_as_long_as_typesafe_says(jev, side, clock, caplog):
    side.replies = [reply(429, {}, retry_after="5"), reply(429, {}, retry_after="soon")]
    fails(jev, "http_429")
    assert not jev.ready() and jev.failures == 0
    assert jev.trouble() == "TypeSafe reached a rate limit."
    assert "provider event=paused provider=typesafe code=http_429 seconds=5" in caplog.text
    clock.now += 6
    assert jev.ready()
    fails(jev, "http_429")
    assert jev.ready() and jev.failures == 1
    side.replies = [reply(429, {}, retry_after="7")]  # To a check of new settings.
    with pytest.raises(AppError, match="reached a rate limit"):
        asyncio.run(jev.check(jev.store.settings(), "fixture"))
    assert jev.trouble() == "TypeSafe reached a rate limit."


@pytest.mark.parametrize(("status", "body", "words"), [
    (401, {}, "TypeSafe rejected the API key."),
    (402, {}, "TypeSafe has no credits left."),
    (403, {}, "TypeSafe does not let this key use Jev."),
    (400, {"detail": {"error_type": "api_usage_error", "message": "Unknown\n model: jev-9"}},
     "TypeSafe answered jev-1.16.0 with HTTP 400. Unknown model: jev-9"),
    (400, {"detail": "Not JSON."}, "TypeSafe answered jev-1.16.0 with HTTP 400. Not JSON."),
    (422, {"detail": [{"type": "missing", "loc": ["body", "state"], "msg": "Field required"}]},
     "TypeSafe answered jev-1.16.0 with HTTP 422. Field required"),
    (422, {"detail": []}, "TypeSafe answered jev-1.16.0 with HTTP 422."),
    (413, None, "TypeSafe answered jev-1.16.0 with HTTP 413.")])
def test_what_every_request_would_meet_is_shown_in_settings(jev, side, status, body, words):
    side.replies = [reply(status, body)]
    assert fails(jev, f"http_{status}") == words
    assert jev.health.view()["typesafe"]["message"] == words == jev.trouble()
    assert not jev.ready()
    jev.health.clear("typesafe")
    assert jev.ready()
    bare = Jev(jev.store)  # Nobody shows it there.
    side.replies = [reply(status, body)]
    fails(bare, f"http_{status}")


def test_a_spending_cap_is_not_its_failure(jev, side):
    with patch.object(Store, "reserve", side_effect=AppError("Cap.", 402, code="spending_cap")):
        for _ in range(3):
            fails(jev, "spending_cap")
    assert jev.ready() and not side.requests


def test_a_connection_that_the_server_closed_is_opened_again(jev, side):
    gone = requests.ConnectionError(ProtocolError("Connection aborted."))
    side.replies = [gone, answers(), gone, gone, requests.ConnectionError("No route."),
                    requests.ConnectionError()]
    asked(jev)
    assert len(side.requests) == 2
    for sent in (4, 5, 6):  # Once is enough, and nothing else is worth another try.
        fails(jev, "connection")
        assert len(side.requests) == sent


def test_an_idle_connection_is_not_used_again(jev, side, clock):
    side.replies = [answers(), answers(), answers()]
    with patch.object(requests.Session, "close") as close:
        for seconds, closed in ((0, 1), (40, 1), (51, 2)):
            clock.now += seconds
            asked(jev)
            assert close.call_count == closed


def test_the_connection_is_opened_before_a_request_needs_it(jev, side, clock):
    async def warmed(count):
        await wait_for(lambda: len(side.requests) == count)

    side.replies = [requests.ConnectionError("No route."), reply(405), answers()]
    for seconds, count in ((0, 1), (5, 1), (20, 2)):
        clock.now += seconds
        jev.warm()
        asyncio.run(warmed(count))
    assert {(sent.method, sent.url) for sent in side.requests} == {
        ("HEAD", "https://api.typesafe.ai/v1/models")}
    assert not any(KEY in str(vars(sent)) for sent in side.requests)
    clock.now += 21
    asked(jev)
    jev.warm()  # The request has just used it.
    jev.store.save_settings(selection_provider="none")
    clock.now += 100
    jev.warm()
    assert len(side.requests) == 3


@pytest.mark.parametrize(("server", "price"), [("general", .021), ("us", .0231)])
def test_prices_come_from_openrouters_list(jev, server, price):
    listed = reply(body={"data": {"endpoints": [
        {"provider_name": "Another", "pricing": {"prompt": "0.000000001"}},
        {"provider_name": "TypeSafe", "pricing": {"prompt": "0.000000021"}}]}})
    jev.store.save_settings(jev_server=server)
    with patch("bratan_ai.external_costs.requests.get", return_value=listed) as get:
        [row], facts = fetch_typesafe(jev.store, datetime(2026, 12, 30, tzinfo=UTC))
    assert get.call_args.args == (
        "https://openrouter.ai/api/v1/models/typesafe/jev-1.16/endpoints",)
    assert (row["provider"], row["component"], row["model"], row["kind"]) == (
        "typesafe", "selection", MODEL, "input")
    assert row["micro_usd"] == pytest.approx(price) and facts == {"observed_models": 1}


# Settings.

def saves(tmp_path, side, test, *, key=True, demo=False):
    """Run test(http, runtime, prices) against an app that may have a key, but does not use it."""
    def read(store, now, timezone):
        return [price_row("typesafe", "selection", store.settings()["jev_model"], "input",
                          "openrouter", .021, "2026-12-30")], {}

    async def run(http, runtime):
        if key:
            runtime.store.replace_speech_key("typesafe", KEY)
        prices = Mock(side_effect=read)
        with (patch.dict(RATE_SOURCES, typesafe=prices),
              patch.object(runtime.home, "refresh", AsyncMock())):
            await test(http, runtime, prices)

    scenario(tmp_path, run, demo=demo)


def shown(body):
    return json.loads(body)


def test_nobody_selects_the_prompt_until_someone_is_chosen(tmp_path, side):
    async def test(http, runtime, prices):
        status, body = await http.get("/api/status")
        assert status == 200 and shown(body)["settings"]["selection_provider"] == "none"
        route = shown(body)["model_registry"]["routes"]["selection"]
        assert route["optional"] and not route.get("fallback")
        assert [field["key"] for field in route["adapters"]["typesafe"]["fields"]] == [
            "jev_model", "jev_server", "jev_ms", "jev_google"]
        assert not runtime.provider.jev.ready() and not side.requests

    saves(tmp_path, side, test)


def test_it_is_chosen_only_with_a_key(tmp_path, side):
    async def test(http, runtime, prices):
        status, body = await http.post("/api/settings", CHOSEN)
        assert status == 400
        assert shown(body)["error"] == (
            "Add the TypeSafe API key before selecting this provider.")
        assert runtime.store.settings()["selection_provider"] == "none"

    saves(tmp_path, side, test, key=False)


@pytest.mark.parametrize("change", [
    CHOSEN, {**CHOSEN, "jev_model": "jev-2"}, {**CHOSEN, "jev_server": "us"}])
def test_a_choice_that_typesafe_refuses_is_not_saved(tmp_path, side, change):
    async def test(http, runtime, prices):
        before = runtime.store.settings()
        side.replies = [reply(400, {"detail": {"message": "Unknown model."}})]
        status, body = await http.post("/api/settings", change)
        assert status == 502 and "HTTP 400. Unknown model." in shown(body)["error"]
        assert runtime.store.settings() == before
        # What is in use goes on: only a request of a turn tells that it does not work.
        assert runtime.speech_health.view() == {}
        side.replies = [answers(greeting0=.99)]
        assert (await http.post("/api/settings", change))[0] == 200
        assert runtime.provider.jev.ready()
        assert (await http.post("/api/settings", {**change, "jev_ms": 500}))[0] == 200
        assert len(side.requests) == 2  # Nothing that TypeSafe has to know of has changed.

    saves(tmp_path, side, test)


def test_a_new_server_or_model_is_priced_at_once(tmp_path, side):
    async def test(http, runtime, prices):
        side.replies = [answers(greeting0=.99) for _ in range(3)]
        for change, readings in ((CHOSEN, 0), ({"jev_server": "us"}, 1),
                                 ({"jev_model": "jev-2.0.1"}, 2), ({"jev_ms": 900}, 2)):
            assert (await http.post("/api/settings", change))[0] == 200
            assert prices.call_count == readings

    saves(tmp_path, side, test)


def test_a_change_that_may_cure_it_has_it_tried_again(tmp_path, side):
    async def test(http, runtime, prices):
        side.replies = [answers(greeting0=.99) for _ in range(3)]
        assert (await http.post("/api/settings", CHOSEN))[0] == 200
        jev = runtime.provider.jev

        def broken():
            runtime.speech_health.block("typesafe", "http_401", "Rejected.")
            jev.failures, jev.paused = 3, 1e12

        broken()
        assert (await http.post("/api/settings", {"jev_ms": 900}))[0] == 200
        assert not jev.ready()
        assert (await http.post("/api/settings", {"jev_model": "jev-2"}))[0] == 200
        assert jev.ready() and jev.failures == 0
        broken()
        assert (await http.post("/api/speech-key/typesafe", {"key": KEY + "2"}))[0] == 200
        assert jev.ready() and runtime.store.speech_key("typesafe") == KEY + "2"

    saves(tmp_path, side, test)


def test_a_key_that_typesafe_refuses_is_not_saved(tmp_path, side):
    async def test(http, runtime, prices):
        side.replies = [reply(401, {})]
        status, body = await http.post("/api/speech-key/typesafe", {"key": KEY + "2"})
        assert status == 502 and shown(body)["error"] == "TypeSafe rejected the API key."
        assert runtime.store.speech_key("typesafe") == KEY and runtime.speech_health.view() == {}
        assert not prices.called

    saves(tmp_path, side, test)


def test_a_price_can_be_entered_to_a_hundredth_of_a_cent(tmp_path, side):
    async def test(http, runtime, prices):
        status, _ = await http.post("/api/provider-prices/typesafe", {
            "component": "selection", "kind": "input", "model": MODEL, "amount": "0.0231"})
        assert status == 200
        assert runtime.store.speech_tariff("typesafe", "selection", MODEL)[
            "micro_usd"] == pytest.approx(.0231)
        status, _ = await http.post("/api/provider-prices/typesafe", {
            "component": "selection", "kind": "input", "model": MODEL, "amount": "0.02311"})
        assert status == 400

    saves(tmp_path, side, test)


def test_the_demo_asks_nobody(tmp_path, side):
    async def test(http, runtime, prices):
        assert (await http.post("/api/settings", CHOSEN))[0] == 200
        assert not side.requests and not hasattr(runtime.provider, "jev")

    saves(tmp_path, side, test, demo=True)
