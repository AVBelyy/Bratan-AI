import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from bratan_ai.costs import Costs
from bratan_ai.external_costs import RATE_SOURCES, RateError, eleven_rates, fetch_eleven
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
    with patch("bratan_ai.external_costs.requests.post", answers(*post)), \
            patch("bratan_ai.external_costs.requests.get", answers(*get)):
        prices, found = fetch_eleven("key", NOW)
    assert [round(price["micro_usd"] * 3600 / 1e6, 2) for price in prices] == [.22]
    assert found == metadata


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
    ("google-maps", "maps"), ("web-search", "web_search"), ("transcription-reserved", "stt"),
    ("speech", "tts"), ("voice-reserved", "audio_llm"), (None, "llm")])
def test_each_kind_of_bill_belongs_to_a_component(billing, component):
    assert component_for(billing) == component
