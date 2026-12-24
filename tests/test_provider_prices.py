import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from bratan_ai.costs import Costs
from bratan_ai.external_costs import (
    RATE_SOURCES,
    RateError,
    eleven_rates,
    fetch_eleven,
    fetch_gemini,
)
from bratan_ai.rates import component_for, price_row
from bratan_ai.store import Store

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


@pytest.mark.parametrize(("read", "error"), [
    (Mock(return_value=([price_row("elevenlabs", "stt", "scribe", "seconds", "eleven_usage", 61,
                                   "2026-12-19")], {"plan": "creator"})), None),
    (Mock(side_effect=RateError("ElevenLabs analytics returned HTTP 401.")),
     "ElevenLabs analytics returned HTTP 401."),
    (Mock(side_effect=ValueError), "Price data could not be read; cached rates kept."),
])
def test_a_refresh_saves_the_prices_or_why_there_are_none(tmp_path, read, error):
    store = Store(tmp_path)
    store.replace_speech_key("elevenlabs", "x" * 40)
    with patch.dict(RATE_SOURCES, elevenlabs=read):
        asyncio.run(Costs(store).refresh_provider("elevenlabs"))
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
    ("google-maps", "maps"), ("web-search", "web_search"), ("google-answer", "google_answer"),
    ("transcription-reserved", "stt"),
    ("speech", "tts"), ("voice-reserved", "audio_llm"), (None, "llm")])
def test_each_kind_of_bill_belongs_to_a_component(billing, component):
    assert component_for(billing) == component
