"""The agent's cached prompt: when it is renewed, what that saves, and what Auto makes of it."""

import asyncio
import json
import selectors
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest
from bratan_ai import prompt_cache
from bratan_ai.assistant import HomeTools, reply
from bratan_ai.errors import AppError
from bratan_ai.model_registry import model_registry
from bratan_ai.prompt_cache import KEEP_MINUTES, CacheKeeper, estimate, renewal_body, savings
from bratan_ai.provider import OpenAIProvider
from bratan_ai.settings import SETTINGS, bounds
from bratan_ai.store import SPENDING, SpendingTab, Store, charged_to
from bratan_ai.web import create_app
from openai_prices import PRICES, price
from test_app import HTTP
from test_consent import Home

USAGE = {"input_tokens": 3000, "output_tokens": 5,
         "input_tokens_details": {"cached_tokens": 2900, "cache_write_tokens": 0}}
PREFIX = [{"role": "system", "content": "rules"},
          {"role": "developer", "content": [{"type": "input_text", "text": "catalog",
                                             "prompt_cache_breakpoint": {"mode": "explicit"}}]}]
DAY = 24 * 60


def request(text="private question"):
    return {"model": "m", "input": [*PREFIX, {"role": "user", "content": text}],
            "tools": [{"name": "t"}], "tool_choice": "none", "max_output_tokens": 800,
            "prompt_cache_key": "k", "prompt_cache_options": {"mode": "explicit"},
            "reasoning": {"effort": "low"}, "stream": True}


def test_renewal_repeats_the_cached_prefix_and_asks_for_almost_nothing():
    body = request()
    renewal = renewal_body(body)
    assert renewal["input"] == [*PREFIX, {"role": "user", "content": "."}]
    assert "private question" not in json.dumps(renewal)
    assert renewal["tool_choice"] == "auto" and renewal["max_output_tokens"] == 16
    same = ("model", "tools", "prompt_cache_key", "prompt_cache_options", "reasoning", "stream")
    assert {key: renewal[key] for key in same} == {key: body[key] for key in same}
    implicit = {key: value for key, value in body.items() if key != "prompt_cache_options"}
    assert renewal_body(implicit) is None


class Skipping(selectors.DefaultSelector):
    now = 0.0

    def select(self, timeout=None):
        self.now += timeout or 0
        return super().select(0)


class Clock(asyncio.SelectorEventLoop):
    """An event loop on which waiting takes no time."""

    def __init__(self):
        self.skipping = Skipping()
        super().__init__(self.skipping)

    def time(self):
        return self.skipping.now


@pytest.fixture
def keep(monkeypatch):
    """Tells which minutes a keeper renews the cache in, on a clock that skips every wait.
    requests are (minute, body). minutes(body) takes a second, renew(body) as many as it takes."""
    async def in_a_thread(function, *arguments):
        await asyncio.sleep(1)
        return function(*arguments)

    monkeypatch.setattr(prompt_cache, "monotonic", lambda: asyncio.get_running_loop().time())
    monkeypatch.setattr(asyncio, "to_thread", in_a_thread)

    def run(minutes, *requests, renew=lambda body: None, takes=1, until=3 * DAY):
        renewed = []

        async def send(body):
            renewed.append(round(asyncio.get_running_loop().time() / 60))
            await asyncio.sleep(takes)
            renew(body)

        async def scenario():
            keeper = CacheKeeper(send, minutes)
            for at, body in requests:
                await asyncio.sleep(at * 60 - asyncio.get_running_loop().time())
                keeper.note(body)
            await asyncio.sleep(until * 60)
            keeper.close()
            await asyncio.sleep(DAY * 60)

        asyncio.run(scenario(), loop_factory=Clock)
        return renewed
    return run


@pytest.mark.parametrize(("minutes", "count"), [
    (30, 0), (60, 1), (180, 6), (360, 13), (720, 28), (1440, 57)])
def test_a_cache_is_renewed_every_25_minutes_for_the_time_chosen(keep, minutes, count):
    assert prompt_cache.renewals(minutes) == count
    renewed = keep(lambda body: minutes, (0, request()))
    assert len(renewed) == count
    # The two seconds of each renewal add up.
    assert all(0 <= at - 25 * number <= 2 for number, at in enumerate(renewed, 1))


@pytest.mark.parametrize(("later", "renewed"), [
    ((20, request()), [45]), ((40, request()), [25, 65]),
    ((25 + 0.5 / 60, request()), [50]),  # It comes while the keeper asks how long to keep it.
    ((25 + 1.5 / 60, request()), [25, 50]),  # It comes during the renewal.
    ((20, {"input": []}), [25])],  # One without the agent's prompt, such as a consent check.
    ids=["before", "after", "during the question", "during the renewal", "another prompt"])
def test_a_request_puts_the_renewals_off(keep, later, renewed):
    assert keep(lambda body: 60, (0, request()), later) == renewed


def test_a_request_during_a_slow_renewal_counts_from_its_own_end(keep):
    assert keep(lambda body: 60, (0, request()), (25.5, request()), takes=180) == [25, 51]


@pytest.mark.parametrize("fails", ["minutes", "renew"])
def test_a_failed_renewal_is_tried_again_until_the_cache_expires(keep, caplog, fails):
    def run(failures):
        failures = iter(failures)

        def fail(body):
            for error in failures:
                raise error
            return 60

        does = {"minutes": lambda body: 60, "renew": lambda body: None, fails: fail}
        return keep(does["minutes"], (0, request()), renew=does["renew"])

    asked = fails == "minutes"  # Then nothing was sent.
    assert run([RuntimeError("provider down")] * 2) == ([27] if asked else [25, 26, 27])
    assert caplog.text.count("prompt cache renewal failed: provider down") == 2
    assert run([RuntimeError("still down")] * 99) == ([] if asked else [25, 26, 27, 28, 29])
    assert caplog.text.count("still down") == 5


def test_a_closed_keeper_renews_nothing(keep):
    assert keep(lambda body: 60, (0, request()), until=20) == []


def answer(body):
    yield {"type": "response.completed", "response": {"model": "gpt-6-luna", "usage": USAGE,
           "output": [{"type": "message", "role": "assistant",
                       "content": [{"type": "output_text", "text": "Hi."}]}]}}


def test_a_renewal_is_charged_to_no_conversation_and_shown_apart(tmp_path, monkeypatch):
    store, sent = Store(tmp_path), []
    store.save_settings(prompt_cache_minutes=1440)
    price(store)
    # The renewal is due at once.
    monkeypatch.setattr(prompt_cache, "MARGIN_SECONDS", prompt_cache.CACHE_SECONDS)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")

    async def scenario():
        provider, renewed = OpenAIProvider(store), asyncio.Event()
        renew = provider.cache.renew

        async def once(body):
            assert SPENDING.get() is None
            await renew(body)
            provider.cache.body = None  # One is enough here.
            renewed.set()

        def events(key, body):
            sent.append(body)
            return answer(body)

        with (patch.object(provider, "_events", events),
              patch.object(provider.cache, "renew", once)):
            async with charged_to(SpendingTab("thread-1", 7)):
                async for _ in reply(provider, HomeTools(Home(), store, "reader"),
                                     [{"role": "user", "content": "Hello"}]):
                    pass
            async with asyncio.timeout(5):
                await renewed.wait()
        await provider.close()
        assert provider.cache.timer.cancelled()

    asyncio.run(scenario())
    asked, renewal = sent
    assert renewal["input"][-1] == {"role": "user", "content": "."}
    assert renewal["input"][:-1] == asked["input"][:len(renewal["input"]) - 1]
    with store.connect() as db:
        rows = [tuple(row) for row in db.execute("""SELECT thread_id, turn_id, component, billing,
            settled, cache_read_tokens, micro_usd > 0 FROM usage ORDER BY id""")]
    assert rows == [("thread-1", 7, "llm", "", 1, 2900, 1),
                    (None, None, "prompt_cache", "", 1, 2900, 1)]


def test_a_renewal_without_a_report_stays_a_renewal(tmp_path, monkeypatch):
    """Its cost is an estimate then, but it is not a request of the agent."""
    store = Store(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")

    async def scenario():
        provider = OpenAIProvider(store)
        with patch.object(provider, "_events", lambda key, body: iter([
                {"type": "response.created"}, {"type": "error"}])):
            with pytest.raises(AppError):
                await provider.renew_cache(renewal_body(request()))
        await provider.close()

    asyncio.run(scenario())
    with store.connect() as db:
        assert [tuple(row) for row in db.execute("SELECT component, billing FROM usage")] == [
            ("prompt_cache", "text-estimate")]


def test_only_a_prompt_that_the_next_request_repeats_is_kept(tmp_path):
    store = Store(tmp_path)
    provider, settings = OpenAIProvider(store), store.settings()
    body = {"model": settings["model"],
            "input": [{"role": "system", "content": settings["text_prompt"]}]}
    assert provider.cache_minutes(body) == 30  # Auto knows nothing yet.
    store.save_settings(prompt_cache_minutes=360)
    assert provider.cache_minutes(body) == 360
    with patch("bratan_ai.provider.estimate", lambda store: {"auto": 180}):
        store.save_settings(prompt_cache_minutes=0)
        assert provider.cache_minutes(body) == 180
    store.save_settings(prompt_cache_minutes=360, text_prompt="Speak like a pirate.")
    assert provider.cache_minutes(body) == 0
    store.save_settings(text_prompt=settings["text_prompt"], model="another-model")
    assert provider.cache_minutes(body) == 0


@pytest.mark.parametrize(("pauses", "saved"), [
    ([], (0, 0, 0, 0, 0, 0)),
    # One write is 100 and one renewal 1. A pause under 30 minutes finds the cache alive anyway.
    ([(29, True)], (0, -1, -1, -1, -1, -1)),
    ([(40, True)], (0, 99, 99, 99, 99, 99)),
    ([(40, False)], (0, -1, -1, -1, -1, -1)),  # The next request had another prompt.
    ([(120, True)], (0, -1, 96, 96, 96, 96)),
    ([(5 * 60, True), (40, True)], (0, 98, 93, 187, 187, 187)),
    ([(3 * DAY, True)], (0, -1, -6, -13, -28, -57)),
    # Six renewals keep it for exactly three hours.
    ([(180, True)], (0, -1, -6, 93, 93, 93)), ([(179, True)], (0, -1, 94, 93, 93, 93))])
def test_what_would_have_been_saved(pauses, saved):
    pauses = [(minutes * 60, same) for minutes, same in pauses]
    assert tuple(savings(pauses, 100, 1).values()) == saved


def history(store, *pauses, tokens=20_000, component="llm", billing=""):
    """The receipts of requests with these pauses between them, in minutes, up to now. A pair
    also tells the size of the prompt after the pause."""
    rows, at = [], datetime.now(UTC)
    sizes = [tokens]
    for pause in pauses:
        sizes.append(pause[1] if isinstance(pause, tuple) else sizes[-1])
    for size, pause in zip(reversed(sizes), (*reversed(pauses), 0), strict=True):
        rows.append((at.isoformat(), component, billing, size))
        at -= timedelta(minutes=pause[0] if isinstance(pause, tuple) else pause)
    with store.connect() as db:
        db.executemany("""INSERT INTO usage (created, micro_usd, settled, component, billing,
            cache_read_tokens, cache_write_tokens) VALUES (?, 1, 1, ?, ?, 0, ?)""", rows)


def monthly(amounts, days):
    return {minutes: round(amount * 30 / days)
            for minutes, amount in zip(KEEP_MINUTES, amounts, strict=True)}


def test_the_estimate_waits_for_enough_pauses_and_for_prices(tmp_path):
    store = Store(tmp_path)
    unknown = {"days": 14, "monthly": None, "auto": 30}
    assert estimate(store) == {**unknown, "needs": 30}
    # Requests less than 30 minutes apart find the cache alive, whatever Auto does.
    history(store, *[120, 27, 1] * 29)
    assert estimate(store) == {**unknown, "needs": 1}
    history(store, 60)  # It splits the last pause of two hours in two.
    assert estimate(store) == {**unknown, "needs": 0}
    price(store)
    assert estimate(store)["monthly"]


@pytest.mark.parametrize(("pauses", "auto"), [
    ([120] * 30, 180), ([50] * 30, 60), ([25 * 60] * 9 + [40] * 21, 60),
    # Longer times save a little more here, but not by enough.
    ([50] * 30 + [120] * 4, 60),
    ([10 * 60] * 30, 30), ([(120, 19_000), (120, 20_000)] * 15, 30)],
    ids=["two hours", "under an hour", "days between", "nearly the most", "nights", "changes"])
def test_auto_takes_the_shortest_time_that_saves_nearly_the_most(tmp_path, pauses, auto):
    store = Store(tmp_path)
    price(store)
    history(store, *pauses)
    result = estimate(store)
    assert (result["needs"], result["auto"]) == (0, auto)
    assert result["monthly"][30] == 0 and result["monthly"][auto] == max(
        0, result["monthly"][auto])


def test_the_estimate_uses_todays_prices_and_prompt_for_a_month(tmp_path):
    store = Store(tmp_path)
    price(store)
    history(store, *[120] * 30, 5)  # Two and a half days; the last request is a minute's round.
    luna = PRICES["gpt-6-luna"]
    saved = 20_000 * (luna["input_cache_write_30m"] - luna["input_cached"])
    renewal = 20_000 * luna["input_cached"] + 16 * luna["output"]
    best = 30 * (saved - 4 * renewal)
    result = estimate(store)["monthly"]
    expected = monthly((0, -30 * renewal, best, best, best, best), (30 * 120 + 5) / DAY)
    assert result == pytest.approx(expected, rel=1e-3)


def test_only_the_agents_requests_of_two_weeks_count(tmp_path):
    store = Store(tmp_path)
    history(store, 30, (12 * DAY, 21_000))
    first = store.prompt_pauses(14, 25 * 60)
    assert [(round(seconds / 60), same) for seconds, same in first[0]] == [
        (30, True), (12 * DAY, False)]
    assert (round(first[1], 1), first[2]) == (12.0, 21_000)
    history(store, 6 * DAY, component="prompt_cache", tokens=5)
    history(store, 5 * DAY, billing="text-other", tokens=5)
    history(store, 40, 3 * DAY, component="stt", tokens=5)
    history(store, 40, tokens=0)
    again = store.prompt_pauses(14, 25 * 60)
    assert (len(again[0]), again[2]) == (2, 21_000)
    assert len(store.prompt_pauses(11, 25 * 60)[0]) == 0


def test_the_setting_is_one_of_a_few_times():
    setting = SETTINGS["prompt_cache_minutes"]
    assert setting.default == prompt_cache.AUTO == 0
    fields = model_registry()["routes"]["llm"]["adapters"]["openai"]["fields"]
    field = next(field for field in fields if field["key"] == "prompt_cache_minutes")
    assert field["choices"] == (0, *KEEP_MINUTES)
    assert "prompt_cache_minutes" not in bounds()
    assert all(setting.check(minutes) == minutes for minutes in field["choices"])
    for wrong in (45, -30, 1441, "60", 60.0, True, None):
        with pytest.raises(AppError):
            setting.check(wrong)


@pytest.mark.parametrize(("saved", "minutes"), [
    ("0", 0), ("30", 30), ("35", 60), ("60", 60), ("120", 180), ("720", 720), ("1500", 1440)])
def test_a_time_saved_when_any_was_allowed_becomes_the_next_choice(saved, minutes):
    assert SETTINGS["prompt_cache_minutes"].load(saved) == minutes


def test_the_dashboard_gets_the_estimate(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            _, body = await HTTP(app).request("/api/status")
        return json.loads(body)

    status = asyncio.run(scenario())
    assert status["cache_savings"] == {"days": 14, "needs": 30, "monthly": None, "auto": 30}
    assert status["settings"]["prompt_cache_minutes"] == 0
