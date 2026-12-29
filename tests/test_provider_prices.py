import asyncio
import json
import sqlite3
from datetime import UTC, datetime
from itertools import count
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from bratan_ai.costs import Costs
from bratan_ai.demo import DemoHome
from bratan_ai.errors import AppError
from bratan_ai.external_costs import (
    RATE_SOURCES,
    RateError,
    eleven_rates,
    fetch_eleven,
    fetch_gemini,
    fetch_mistral,
    listed_price,
    price_from_cents,
)
from bratan_ai.rates import component_for, price_row
from bratan_ai.store import Store
from test_speaker import wait_for

NOW = datetime(2026, 12, 19, tzinfo=UTC)


def test_eleven_analytics_requires_dollar_and_duration_units():
    data = {
        "columns": ["product_type", "model", "timestamp", "total_cost", "total_minutes"],
        "column_units": ["", "", "", "usd", "min"],
        "rows": [
            ["STT", "scribe_v3_live", "2026-12-18", .22, 60],
            ["STT", "scribe_v3_live", "2026-12-17", .11, 30],
            ["STT", "scribe_v3_live", "2026-12-16", 0, 100],
            ["TTS", "scribe_v3_live", "2026-12-18", 80, 60],
        ],
    }
    [price] = eleven_rates(data, NOW)
    assert price["micro_usd"] * 3600 / 1e6 == pytest.approx(.22)
    data["column_units"][3] = "credits"
    with pytest.raises(RateError):
        eleven_rates(data, NOW)


def test_model_tariffs_are_independent_and_manual_is_plan_scoped(tmp_path):
    store = Store(tmp_path)
    assert store.speech_tariff("inworld", "tts", "inworld-tts-2") is None
    store.manual_price("inworld", "tts", "inworld-tts-2", 20_000_000)
    first = store.speech_tariff("inworld", "tts", "inworld-tts-2")
    assert first["micro_usd"] == 20
    assert store.speech_tariff("inworld", "tts", "inworld-tts-2-flash") is None
    assert store.speech_tariff("inworld", "tts", "inworld-tts-2", plan="creator") is None
    store.save_settings(inworld_plan="creator")
    store.manual_price("inworld", "tts", "inworld-tts-2", 16_000_000)
    assert store.speech_tariff("inworld", "tts", "inworld-tts-2")["micro_usd"] == 16
    assert store.speech_tariff("inworld", "tts", "inworld-tts-2", plan="on_demand") == first
    assert store.rate_rows("openai", "tts", "inworld-tts-2") == []


def test_manual_override_and_immutable_settled_receipts(tmp_path):
    store = Store(tmp_path)
    price = price_row("elevenlabs", "stt", "scribe", "seconds", "eleven_usage", 61, "2026-12-19")
    store.save_provider_prices("elevenlabs", [price], NOW.isoformat())
    snapshot = store.speech_tariff("elevenlabs", "stt", "scribe")
    receipt = store.reserve(billing="transcription-reserved", provider="elevenlabs",
                            model="scribe", component="stt")
    store.settle_external(receipt, "elevenlabs", "scribe", {"seconds": 2}, 122,
                          billing="transcription", snapshot=snapshot)
    store.manual_price("elevenlabs", "stt", "scribe", 360_000)
    assert store.speech_tariff("elevenlabs", "stt", "scribe")["micro_usd"] == 100
    store.save_provider_prices("elevenlabs", [{**price, "micro_usd": 70}], NOW.isoformat())
    assert store.speech_tariff("elevenlabs", "stt", "scribe")["micro_usd"] == 100
    store.manual_price("elevenlabs", "stt", "scribe")
    assert store.speech_tariff("elevenlabs", "stt", "scribe")["micro_usd"] == 70
    [receipt] = store.spending_history()["metered_receipts"]
    assert (receipt[1], receipt[6], receipt[8]) == (122, "elevenlabs", "eleven_usage")


ANALYTICS = {
    "columns": ["product_type", "model", "timestamp", "total_cost", "total_minutes"],
    "column_units": ["", "", "", "usd", "min"],
    "rows": [["STT", "scribe_v3_live", "2026-12-18", .22, 60]],
}


def answers(*pairs):
    """Responses with these statuses and bodies, one after another."""
    return Mock(side_effect=[SimpleNamespace(status_code=status, json=lambda body=body: body)
                             for status, body in pairs])


@pytest.mark.parametrize("change", [{"columns": ["model"]}, {
    "columns": ["model"] * 5}])
def test_ambiguous_analytics_columns_price_nothing(change):
    with pytest.raises(RateError, match="ambiguous"):
        eleven_rates({**ANALYTICS, **change}, NOW)


@pytest.mark.parametrize(("post", "get", "metadata"), [
    ([(200, ANALYTICS)], [(200, [1, 2]), (200, {"tier": "creator", "currency": "usd"})],
     {"model_count": 2, "plan": "creator", "currency": "usd", "observed_models": 1}),
    # A workspace billed by cost has the other endpoint; the account's details are optional.
    ([(422, {}), (200, ANALYTICS)], [(401, {}), (200, None)],
     {"models_status": "Could not read models; check models_read access.",
      "subscription_status": "Could not read subscription; check user_read access.",
      "observed_models": 1}),
])
def test_elevenlabs_prices_come_from_its_analytics(tmp_path, post, get, metadata):
    store = Store(tmp_path)
    store.replace_speech_key("elevenlabs", "x" * 40)
    with patch("bratan_ai.external_costs.requests.post", answers(*post)) as asked, \
            patch("bratan_ai.external_costs.requests.get", answers(*get)):
        prices, found = fetch_eleven(store, NOW)
    assert asked.call_args.kwargs["headers"] == {"xi-api-key": "x" * 40}
    assert [round(price["micro_usd"] * 3600 / 1e6, 2) for price in prices] == [.22]
    assert found == metadata


# Google's price API, as it answered in December 2026.

MAPS_KEY = "maps-key-" + "m" * 30
OTHERS = ["Gemini 3.8 Flash " + name for name in (
    "Regional Text Input - Predictions", "Cyber Global Text Input - Online Predictions",
    "Global Text Input Priority - Predictions", "Global Text Input - Batch Predictions",
    "Global Text Input Caching", "Global Audio Input - Predictions",
)] + ["CodeMender Gemini 3.8 Flash Global Text Input - Predictions",
      "Gemini 3.5 Flash Lite Tuned Global Text Output - Predictions"]


def google_price_api(listed, status=200, tokens=1_000_000):
    """Two pages of entries, with an entry's name as its ID, and the prices of those listed."""
    first, *rest = listed
    pages = {token: {"skuGroupSkus": [{"displayName": name, "skuId": name}
                                      for name in (*OTHERS, *names, *OTHERS)], **more}
             for token, names, more in ((None, rest, {"nextPageToken": "second"}),
                                        ("second", [first], {}))}

    def get(url, *, params, **_):
        path = url.removeprefix("https://cloudbilling.googleapis.com/v1beta/")
        body = pages[params["pageToken"]] if path.startswith("skuGroups/") else {"rate": {
            "unitInfo": {"unit": "count", "unitQuantity": {"value": str(tokens)}},
            "tiers": [{"startAmount": {"value": "0"}, "listPrice": {
                "currencyCode": params["currencyCode"],
                **listed[path.removeprefix("skus/").removesuffix("/price")]}}]}}
        return SimpleNamespace(status_code=status, json=lambda: body)

    return Mock(side_effect=get)


def google_store(directory, model="gemini-3.8-flash", maps_key=MAPS_KEY):
    store = Store(directory)
    store.replace_speech_key("gemini", "gemini-key-" + "g" * 30)
    if maps_key:
        store.replace_maps_key(maps_key)
    store.save_settings(google_answer_model=model)
    return store


@pytest.mark.parametrize(("model", "names", "tokens", "input", "output"), [
    ("gemini-3.8-flash", "Gemini 3.8 Flash Global Text {} - Predictions", 1_000_000,
     ({"units": "1", "nanos": 500_000_000}, 1.5), ({"units": "7", "nanos": 500_000_000}, 7.5)),
    ("gemini-3.5-flash-lite", "Gemini 3.5 Flash Lite Global Text {} - Predictions", 1_000_000,
     ({"nanos": 300_000_000}, .3), ({"units": "2", "nanos": 500_000_000}, 2.5)),
    ("gemini-4-neon", "Gemini 4 Neon Global Text {} - Online Predictions", 1_000,
     ({"nanos": 3_000_000}, 3), ({"units": "1"}, 1000))])
def test_google_tells_the_maps_key_what_the_model_in_use_costs(
        tmp_path, model, names, tokens, input, output):
    api = google_price_api({names.format("Input"): input[0], names.format("Output"): output[0]},
                           tokens=tokens)
    with patch("bratan_ai.external_costs.requests.get", api):
        prices, metadata = fetch_gemini(google_store(tmp_path, model), NOW)
    assert {row["kind"]: (row["micro_usd"], row["model"], row["source"], row["observed"])
            for row in prices} == {
        kind: (pytest.approx(amount), model, "price_list", "2026-12-19")
        for kind, amount in (("input", input[1]), ("output", output[1]))}
    assert metadata == {"observed_models": 1}
    assert api.call_count == 4  # Two pages and two prices.
    for call in api.call_args_list:
        assert call.kwargs["headers"] == {"x-goog-api-key": MAPS_KEY}
        assert "key" not in call.args[0] + str(call.kwargs["params"])


@pytest.mark.parametrize(("store", "status", "error", "requests"), [
    ({"maps_key": None}, 200, "need a Google Maps key that allows the Cloud Billing API", 0),
    ({}, 403, "need a Google Maps key that allows the Cloud Billing API", 1),
    ({}, 503, "Google's price API returned HTTP 503", 1),
    ({"model": "gemini-9"}, 200, "Google lists no prices for gemini-9: enter them", 2),
    ({}, 200, "Google lists no prices for gemini-3.8-flash", 2)])  # Only that of its input.
def test_without_googles_prices_the_page_says_why(tmp_path, store, status, error, requests):
    api = google_price_api({"Gemini 3.8 Flash Global Text Input - Predictions": {}}, status)
    with patch("bratan_ai.external_costs.requests.get", api), \
            pytest.raises(RateError, match=error):
        fetch_gemini(google_store(tmp_path, **store), NOW)
    assert api.call_count == requests


VOXTRAL = "voxtral-mini-tts-3-1"


def spending(used, *, key="key-1", currency="USD", resets="2027-01-01T00:00:00Z", more=()):
    """What Mistral tells of a key with a spending limit."""
    limit = {"id": "limit-1", "currency": currency, "used": used, "resets_at": resets,
             "products": ["api", "vibe_and_studio"]}
    return {"api_keys": [{"api_key_id": key, "limits": [*more, limit]}]}


def mistral_store(directory):
    store = Store(directory)
    store.replace_speech_key("mistral", "fixture-mistral-" + "b" * 24)
    return store


def say(store, characters, model=VOXTRAL):
    """A reply's receipt, priced if its price is known."""
    tariff = store.speech_tariff("mistral", "tts", model)
    receipt = store.reserve(billing="speech-reserved", provider="mistral", model=model)
    store.settle_external(receipt, "mistral", model, {"characters": characters},
                          tariff and round(tariff["micro_usd"] * characters),
                          billing="speech-estimate", snapshot=tariff)


def listing(*prices):
    """What OpenRouter lists of a model that others may serve too."""
    return {"data": {"endpoints": [
        {"provider_name": "Another", "pricing": {"prompt": "0.000001"}},
        *({"provider_name": "Mistral", "pricing": {"prompt": price}} for price in prices)]}}


class MistralHome:
    """A home that says replies with Mistral, Mistral's word on what its key has spent, and
    OpenRouter's on the price: None when it does not answer. It may not know some models."""

    def __init__(self, directory, cents, *, listed=None, zone="Europe/Paris"):
        self.store, self.cents, self.limit = mistral_store(directory), cents, {}
        self.listed, self.spending, self.unknown = listed, 200, set()
        home = DemoHome()
        home.clock_context = lambda: {"timezone": zone}
        self.costs = Costs(self.store, home)

    def told(self, url, *, timeout, allow_redirects, headers=None):
        assert timeout and not allow_redirects
        if url.startswith("https://openrouter.ai/"):
            model = url.split("/")[-2]
            assert headers is None and url.endswith(f"/mistralai/{model}/endpoints")
            assert model in {self.store.settings()["mistral_tts_model"],
                             *self.store.waiting_models("mistral")} - self.asked
            self.asked.add(model)
            status, told = (404, {}) if model in self.unknown else (
                (200, listing(self.listed)) if self.listed else (503, {}))
        else:
            assert headers == {"Authorization": "Bearer fixture-mistral-" + "b" * 24}
            status, told = self.spending, spending(round(self.cents) / 100, **self.limit)
        return SimpleNamespace(status_code=status, json=lambda: told)

    def read(self):
        self.asked = set()  # Once for each model.
        with patch("bratan_ai.external_costs.requests.get", self.told):
            asyncio.run(self.costs.refresh_provider("mistral"))
        return self.store.provider_prices()["mistral"]

    def reply(self, characters, rate=13):
        say(self.store, characters)
        self.cents += characters * rate / 10_000
        return self.read()

    @property
    def price(self):
        tariff = self.store.speech_tariff("mistral", "tts", VOXTRAL)
        return tariff and tariff["micro_usd"]

    @property
    def source(self):
        [price] = self.store.rate_rows("mistral", "tts", VOXTRAL)
        return price["source"]


def test_mistrals_price_is_what_its_key_spent_on_the_characters_it_got(tmp_path):
    home = MistralHome(tmp_path, 41.37)  # The key was in use before.
    shown = home.read()
    sizes = (40 + number * 37 % 90 for number in count())
    for replies in range(1, 40):
        assert shown["awaited"] and "after about 20 replies" in shown["metadata"]["price_status"]
        shown = home.reply(next(sizes))
        if home.price:
            break
        # Each reply holds a cent until then, and none waits for OpenAI.
        assert home.store.usage()["daily"] == replies * 10_000
        assert home.store.prices()["unpriced"] == 0
    assert replies > 10 and home.price == pytest.approx(13, rel=.1)
    assert set(home.store.spending_history()["daily_breakdown"]) == {"speech_estimated"}

    while status := shown["metadata"]["price_status"]:
        assert "approximate until about 50 replies" in status and replies < 100
        replies, shown = replies + 1, home.reply(next(sizes))
    assert replies > 30 and home.price == pytest.approx(13, rel=.03)

    # Next month's spending begins at nothing. The price stays until a better one is known.
    home.limit, home.cents, known = {"resets": "2027-02-01T00:00:00Z"}, 0, home.price
    for _ in range(200):
        assert not home.reply(next(sizes), rate=26)["metadata"]["price_status"]
        assert home.price == known or home.price == pytest.approx(26, rel=.03)
    assert home.price == pytest.approx(26, rel=.01)
    assert home.read()["metadata"]["check_status"] == "OpenRouter's list price could not be read."


@pytest.mark.parametrize(("readings", "prices"), [
    ([(3, 0), (3, 500)], []),  # The spending did not go up.
    ([(3, 0), (4, 500)], []),  # It did, by an unknown part of a cent.
    ([(3, 0), (4, 500), (5, 1200)], []),  # A cent bought 250 to 1200 characters.
    ([(3, 0), (4, 400), (4, 1100), (5, 1200)], []),  # 700 to 1200.
    ([(3, 0), (4, 100), (5, 750), (5, 800), (6, 840)], [2e4 / 770]),  # Two cents: 700 to 840.
    ([(3, 0), (4, 100), (5, 750), (5, 800), (6, 840), (7, 1640)], [2e4 / 770]),  # Not better.
    # Less exact than the first, but good enough, and from more replies.
    ([(3, 0), (4, 2), (4, 768), (5, 770), (23, 15000), (24, 15400)], [1e4 / 768, 2e5 / 15199]),
    ([(3, 0), (4, 100), (4, 100), (9, 100)], []),  # Someone else's spending.
    ([(3, 0), (4, 0), (5, 0)], []),  # The same, before the first reply.
])
def test_a_price_is_known_once_whole_cents_tell_it_well_enough(readings, prices):
    (spent, characters), *readings = readings
    seen = {"spent": spent / 100, "characters": characters, "error": .1}
    found = [price_from_cents(seen, spent / 100, characters) for spent, characters in readings]
    assert [price for price in found if price is not None] == pytest.approx(prices)


@pytest.mark.parametrize(("limit", "model", "cents", "anew"), [
    ({}, VOXTRAL, 50, False), ({"key": "key-2"}, VOXTRAL, 50, True), ({}, "voxtral-4", 50, True),
    ({"resets": "2027-02-01T00:00:00Z"}, VOXTRAL, 50, True), ({}, VOXTRAL, 49, True)])
def test_another_key_month_or_model_is_counted_anew(tmp_path, limit, model, cents, anew):
    home = MistralHome(tmp_path, 50)
    before = home.read()["metadata"]
    home.limit, home.cents = limit, cents
    home.store.save_settings(mistral_tts_model=model)
    assert (home.read()["metadata"]["since"] != before["since"]) is anew


def test_a_meter_adds_up_a_models_receipts_from_a_moment_on(tmp_path):
    store = mistral_store(tmp_path)
    say(store, 500)
    since = datetime.now(UTC).isoformat()
    for characters in (40, 2):
        say(store, characters)
    store.reserve(billing="speech-reserved", provider="mistral", model=VOXTRAL)  # Still speaking.
    assert store.metered("mistral", VOXTRAL, "characters", since) == 42


@pytest.mark.parametrize("resets", ["2027-01-01T00:00:00Z", None])
def test_the_api_limit_that_counts_the_longest_tells_the_spending(tmp_path, resets):
    day = {"id": "day", "currency": "USD", "used": .01, "resets_at": "2026-12-20T00:00:00Z",
           "products": ["api"]}
    told = spending(.5, resets=resets, more=[
        day, {**day, "resets_at": None, "products": ["vibe_and_studio"]}])
    with patch("bratan_ai.external_costs.requests.get", answers((503, {}), (200, told))):
        assert fetch_mistral(mistral_store(tmp_path), NOW, "UTC")[1]["spent"] == .5


@pytest.mark.parametrize(("answer", "error"), [
    ((200, {"api_keys": []}), "only if the key has a spending limit"),
    ((200, spending(1, currency="EUR")), "bills this key in EUR"),
    ((401, {}), "Mistral's spending API returned HTTP 401"),
])
def test_without_mistrals_spending_the_page_says_why(tmp_path, answer, error):
    store = mistral_store(tmp_path)
    with patch("bratan_ai.external_costs.requests.get", answers((503, {}), answer)):
        asyncio.run(Costs(store, DemoHome()).refresh_provider("mistral"))
    shown = store.provider_prices()["mistral"]
    assert error in shown["error"] and not shown["awaited"]


def test_receipts_go_on_waiting_when_a_reading_fails_but_not_with_a_new_key(tmp_path):
    store = mistral_store(tmp_path)
    with patch("bratan_ai.external_costs.requests.get", answers(
            (503, {}), (200, spending(.5)), (503, {}), (503, {}))):
        for error in (None, "HTTP 503"):
            asyncio.run(Costs(store, DemoHome()).refresh_provider("mistral"))
            shown = store.provider_prices()["mistral"]
            assert shown["awaited"] and (error or "") in (shown["error"] or "")
    store.replace_speech_key("mistral", "fixture-mistral-" + "c" * 24)
    assert not store.awaits_price("mistral")
    store.clear_speech_key("mistral")  # Its error goes with it.
    assert store.provider_prices()["mistral"]["error"] is None


def test_replies_of_a_model_that_was_left_get_its_price_once_it_is_known(tmp_path, caplog):
    home = MistralHome(tmp_path, 50, listed="0.000013", zone="America/Chicago")
    home.unknown = {"voxtral-4"}
    home.store.save_settings(mistral_tts_model="voxtral-4")
    home.read()
    assert "lists no price of Mistral's for voxtral-4" in caplog.text
    say(home.store, 1000, "voxtral-4")
    home.store.save_settings(mistral_tts_model=VOXTRAL)
    for _ in range(2):
        shown = home.read()
        assert home.price == pytest.approx(14.3) and not shown["error"]
        assert shown["metadata"]["check_status"] == (
            "Earlier replies wait for a price. "
            "OpenRouter lists no price of Mistral's for voxtral-4.")
        assert home.store.waiting_models("mistral") == {"voxtral-4"}
    home.unknown, home.listed = set(), None  # That matters more.
    assert "OpenRouter's list price could not" in home.read()["metadata"]["check_status"]
    home.listed = "0.000013"
    assert not home.read()["metadata"]["check_status"]
    assert not home.store.waiting("mistral")
    [receipt] = home.store.spending_history()["metered_receipts"]
    assert (receipt[1], receipt[8]) == (14_300, "openrouter")


def test_answers_of_a_google_model_that_was_left_get_its_prices_too(tmp_path):
    store = google_store(tmp_path)
    for model in ("gemini-4-neon", "gemini-4-argon"):
        store.settle_usage(store.reserve(billing="google-answer", provider="gemini"), model,
                           {"input": 100, "output": 10}, provider="gemini")
    with patch("bratan_ai.external_costs.requests.get", google_price_api({
            f"Gemini {name} Global Text {kind} - Predictions": {"units": units}
            for name, units in (("3.8 Flash", "1"), ("4 Neon", "2"), ("5 Xenon", "3"))
            for kind in ("Input", "Output")})):
        prices, _ = fetch_gemini(store, NOW)
    assert {(row["model"], row["kind"], row["micro_usd"]) for row in prices} == {
        (model, kind, price) for model, price in (("gemini-3.8-flash", 1), ("gemini-4-neon", 2))
        for kind in ("input", "output")}


@pytest.mark.parametrize(("known", "characters", "cost", "source"), [
    (True, 100, 1300, "openrouter"), (False, 100, 10_000, None), (False, 0, 0, "no_usage")])
def test_a_reply_that_began_without_a_price_takes_one_known_by_its_end(
        tmp_path, known, characters, cost, source):
    store = mistral_store(tmp_path)
    receipt = store.reserve(billing="speech-reserved", provider="mistral", model=VOXTRAL)
    if known:
        store.save_provider_prices("mistral", [price_row(
            "mistral", "tts", VOXTRAL, "characters", "openrouter", 13, "2026-12-29")])
    store.settle_external(receipt, "mistral", VOXTRAL, {"characters": characters}, None,
                          billing="speech-estimate")
    with store.connect() as db:
        [(settled, by, rates)] = db.execute(
            "SELECT micro_usd, price_source, rate_snapshot FROM usage")
    assert (settled, by) == (cost, source)
    assert (rates and json.loads(rates)["characters"]["micro_usd"]) == (13 if known else None)
    assert bool(store.waiting("mistral")) is (source is None)


@pytest.mark.parametrize(("provider", "known", "status", "reads"), [
    ("mistral", True, "", 0), ("mistral", True, "Approximate.", 1), ("mistral", False, "", 1),
    ("inworld", False, "", 0), ("openai", False, "", 0)])
def test_a_reply_asks_for_its_price_until_that_is_known_well(
        tmp_path, provider, known, status, reads):
    async def scenario():
        costs = Costs(mistral_store(tmp_path), DemoHome())
        costs.store.save_provider_prices("mistral", [price_row(
            "mistral", "tts", VOXTRAL, "characters", "openrouter", 13, "2026-12-29")] * known,
            "now", metadata={"price_status": status})
        costs.refresh_provider = AsyncMock()
        costs.spoken(SimpleNamespace(provider=provider, model=VOXTRAL))
        await asyncio.gather(*costs.readings)
        assert costs.refresh_provider.await_count == reads

    asyncio.run(scenario())


def test_nothing_that_goes_wrong_with_one_provider_ends_the_hourly_reading(tmp_path, caplog):
    async def scenario():
        store = mistral_store(tmp_path)
        store.replace_speech_key("elevenlabs", "x" * 40)
        store.replace_speech_key("gemini", "gemini-key-" + "g" * 30)
        read = Mock(return_value=([], {}))
        with patch("bratan_ai.costs.REFRESH_SECONDS", 0), patch.dict(
                RATE_SOURCES, mistral=read, elevenlabs=Mock(side_effect=IndexError),
                gemini=Mock(side_effect=sqlite3.OperationalError("The disk is full."))):
            running = asyncio.create_task(Costs(store, DemoHome()).run())
            await wait_for(lambda: read.call_count > 2)
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await running
        assert "elevenlabs prices not refreshed: IndexError" in caplog.text
        assert "gemini prices not refreshed\nTraceback" in caplog.text
        assert "OperationalError: The disk is full." in caplog.text
        assert "could not be read" in store.provider_prices()["elevenlabs"]["error"]

    asyncio.run(scenario())


def test_a_price_that_is_read_replaces_only_one_read_for_the_same_use(tmp_path):
    store = Store(tmp_path)

    def save(source, price, *uses):
        by_provider = {}
        for provider, component, model, kind, scope in uses:
            by_provider.setdefault(provider, []).append(price_row(
                provider, component, model, kind, source, price, "2026-12-29", scope=scope))
        for provider, prices in by_provider.items():
            store.save_provider_prices(provider, prices)

    use = ("gemini", "google_answer", "neon", "input", "")
    others = [(*use[:place], other, *use[place + 1:]) for place, other in enumerate(
        ("mistral", "tts", "argon", "output", "plan"))]
    save("list", 1, use, *others)
    save("manual", 2, use)
    save("spending", 3, use)
    kept = {(*(row[name] for name in ("provider", "component", "model", "kind", "scope")),
             row["source"]): row["micro_usd"]
            for provider in store.provider_prices().values() for row in provider["prices"]}
    assert kept == {(*use, "manual"): 2, (*use, "spending"): 3,
                    **{(*other, "list"): 1 for other in others}}


@pytest.mark.parametrize(("zone", "price"), [("Europe/Paris", 13), ("America/Chicago", 14.3)])
def test_mistrals_list_price_is_known_before_the_first_reply(tmp_path, zone, price):
    home = MistralHome(tmp_path, 50, listed="0.000013", zone=zone)
    say(home.store, 1000)  # It waited for a price.
    shown = home.read()
    assert home.price == pytest.approx(price) and home.source == "openrouter"
    assert not shown["error"] and not shown["metadata"]["price_status"]
    assert not shown["metadata"]["check_status"]
    assert home.store.usage()["daily"] == pytest.approx(price * 1000)


@pytest.mark.parametrize(("status", "body", "price"), [
    (200, listing("0.0000143", "0.000013"), 13), (200, listing(), None), (200, listing("0"), None),
    (404, {"error": {"message": "Model not found"}}, None)])
def test_mistrals_list_price_is_that_of_its_general_address(status, body, price):
    with patch("bratan_ai.external_costs.requests.get", answers((status, body))):
        if price:
            assert listed_price(VOXTRAL) == pytest.approx(price)
        else:
            with pytest.raises(RateError, match="lists no price of Mistral's for " + VOXTRAL):
                listed_price(VOXTRAL)


def test_the_log_says_that_openrouter_does_not_answer_and_its_last_price_counts(tmp_path, caplog):
    home = MistralHome(tmp_path, 50)
    assert "read." in home.read()["metadata"]["check_status"] and home.price is None
    assert "could not be read. OpenRouter returned HTTP 503." in caplog.text
    home.listed = "0.000013"
    assert not home.read()["metadata"]["check_status"]
    home.listed = None
    caplog.clear()
    assert "the last one counts" in home.read()["metadata"]["check_status"]
    assert home.price == pytest.approx(13) and home.source == "openrouter"
    [warning] = caplog.records
    assert warning.levelname == "WARNING" and "OpenRouter returned HTTP 503" in warning.message
    for _ in range(100):  # However long that lasts, the spending only checks it.
        home.reply(80)
    assert home.price == pytest.approx(13, abs=1e-9) and home.source == "openrouter"
    home.store.save_settings(mistral_tts_model="voxtral-4")  # It was not the price of this one.
    assert "after about 20 replies" in home.read()["metadata"]["price_status"]
    assert not home.store.rate_rows("mistral", "tts", "voxtral-4")
    home.store.save_settings(mistral_tts_model=VOXTRAL)  # Its price is still known.
    assert "the last one counts" in home.read()["metadata"]["check_status"]
    assert home.price == pytest.approx(13)


def test_a_list_price_counts_unchecked_when_the_spending_is_not_told(tmp_path, caplog):
    home = MistralHome(tmp_path, 50, listed="0.000013")
    home.spending = 401
    shown = home.read()
    assert home.price == pytest.approx(13) and not shown["error"]
    assert "not checked against the key's spending. Mistral's spending API returned HTTP 401" in (
        shown["metadata"]["check_status"])
    assert "not checked" in caplog.text


def test_the_keys_spending_disproves_a_wrong_list_price_until_it_changes(tmp_path, caplog):
    home = MistralHome(tmp_path, 50, listed="0.000013")
    home.read()
    for _ in range(100):
        home.reply(80)
    assert home.source == "openrouter" and not caplog.records  # It is right.
    home.listed = "0.00001"
    for _ in range(100):
        shown = home.reply(80)
    assert home.source == "key_spending" and home.price == pytest.approx(13, rel=.03)
    assert "lists $10.00, but the key was charged $1" in shown["metadata"]["check_status"]
    assert "the key was charged" in caplog.text
    # That says nothing of another model, though it is listed at the same price.
    home.store.save_settings(mistral_tts_model="voxtral-4")
    home.read()
    [other] = home.store.rate_rows("mistral", "tts", "voxtral-4")
    assert other["source"] == "openrouter" and other["micro_usd"] == pytest.approx(10)
    home.store.save_settings(mistral_tts_model=VOXTRAL)
    # Next month it is still wrong, and once it changes it counts again.
    home.limit, home.cents = {"resets": "2027-02-01T00:00:00Z"}, 0
    home.read()
    assert home.source == "key_spending"
    home.listed = "0.000013"
    assert not home.read()["metadata"]["check_status"] and home.source == "openrouter"
    # A list price that the spending confirms after all counts too.
    home.listed = "0.00001"
    for _ in range(100):
        home.reply(80)
    assert home.source == "key_spending"
    home.limit = {"resets": "2027-03-01T00:00:00Z"}
    for _ in range(100):
        home.reply(80, rate=10)
    assert home.source == "openrouter" and home.price == pytest.approx(10)


def test_a_price_that_changes_within_a_month_is_not_taken_for_a_wrong_one(tmp_path, caplog):
    home = MistralHome(tmp_path, 50, listed="0.000013")
    home.read()
    for listed, rate in (("0.000013", 13), ("0.00002", 20)):
        home.listed = listed
        home.read()
        for _ in range(100):  # What the key spent before the change does not count after it.
            home.reply(80, rate=rate)
            assert home.source == "openrouter" and home.price == pytest.approx(rate)
    assert not caplog.records


def test_a_price_waits_for_the_homes_place(tmp_path):
    home = MistralHome(tmp_path, 50, listed="0.000013")
    home.costs.home.refresh = AsyncMock(side_effect=AppError("Home Assistant is unavailable."))
    assert home.read()["error"] == "Home Assistant is unavailable." and home.price is None


@pytest.mark.parametrize(("read", "error"), [
    (Mock(return_value=([price_row("elevenlabs", "stt", "scribe", "seconds", "eleven_usage", 61,
                                   "2026-12-19")], {"plan": "creator"})), None),
    (Mock(side_effect=RateError("ElevenLabs analytics returned HTTP 401.")),
     "ElevenLabs analytics returned HTTP 401."),
    *((Mock(side_effect=error), "Price data could not be read; cached rates kept.")
      for error in (ValueError, ZeroDivisionError, TimeoutError)),
])
def test_a_refresh_saves_the_prices_or_why_there_are_none(tmp_path, read, error):
    store = Store(tmp_path)
    store.replace_speech_key("elevenlabs", "x" * 40)
    with patch.dict(RATE_SOURCES, elevenlabs=read):
        asyncio.run(Costs(store, DemoHome()).refresh_provider("elevenlabs"))
    with store.connect() as db:
        saved = dict(db.execute("SELECT name, value FROM setting"))
    assert (saved.get("price_error.elevenlabs") or None) == error
    assert (store.speech_tariff("elevenlabs", "stt", "scribe") is not None) == (error is None)


def test_an_invalid_price_is_never_saved(tmp_path):
    with pytest.raises(ValueError, match="Invalid unit price"):
        price_row("elevenlabs", "stt", "scribe", "seconds", "eleven_usage", -1, "2026-12-19")
    price = price_row("elevenlabs", "stt", "scribe", "seconds", "eleven_usage", 61, "2026-12-19")
    with pytest.raises(ValueError, match="Invalid provider prices"):
        Store(tmp_path).save_provider_prices("inworld", [price])


@pytest.mark.parametrize(("billing", "component"), [
    ("web-search", "web_search"), ("google-answer", "google_answer"),
    ("transcription-reserved", "stt"),
    ("speech", "tts"), ("voice-reserved", "audio_llm"), (None, "llm")])
def test_each_kind_of_bill_belongs_to_a_component(billing, component):
    assert component_for(billing) == component
