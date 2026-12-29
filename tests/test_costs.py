"""Every price comes from what OpenAI charged: its Costs API, read with an Admin key."""

import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from unittest.mock import Mock, patch

import pytest
import requests
from bratan_ai import costs, schema
from bratan_ai.costs import Costs, CostsError, fetch_costs, openai_message, prices_from
from bratan_ai.errors import AppError
from bratan_ai.speech import speech_usage, transcription_usage
from bratan_ai.store import Store, price_kinds
from bratan_ai.streaming import LiveTranscriber
from openai_prices import price
from test_app import HTTP
from test_speaker import session_app
from test_streaming import Socket, connected

ADMIN_KEY = "sk-admin-" + "x" * 40


def charge(line_item, model, token_type, quantity, usd, unit="tokens", window="unlabeled"):
    """One result of the Costs API grouped by line item, as OpenAI reports it."""
    return {"object": "organization.costs.result", "amount": {"currency": "usd", "value": usd},
            "line_item": line_item, "model": model, "token_type": token_type,
            "quantity": quantity, "quantity_unit": unit, "completion_window": window,
            "project_id": None, "api_key_id": None}


DAY = [
    charge("gpt-6-luna, input", "gpt-6-luna", "input", 1_987_219, 0.1987219),
    charge("gpt-6-luna, cached input", "gpt-6-luna", "input_cached", 4_667_152, 0.04667152),
    charge("gpt-6-luna, cache writes", "gpt-6-luna", "input_cache_write_30m", 74_341, 0.009292625),
    charge("gpt-6-luna, cache writes - 12hr", "gpt-6-luna", "input_cache_write_12h", 0, 0),
    charge("gpt-6-luna, output", "gpt-6-luna", "output", 159_545, 0.0797725),
    charge("gpt-realtime-2.1-mini audio, output", "gpt-realtime-2.1-mini", "output",
           52_307, 1.04614),
    charge("gpt-realtime-2.1-mini text, cached input", "gpt-realtime-2.1-mini", "input_cached",
           76_928, 0.00461568),
    charge("gpt-live-transcribe", "gpt-live-transcribe", None, 2_320, 0.6573333,
           "duration_seconds"),
    charge("gpt-transcribe", "gpt-transcribe", None, 48.1, 0.21645, "duration_minutes"),
    charge("tts", "tts-1", None, 162, 0.00243, "characters"),
    # Neither a flex window nor images price anything Bratan uses.
    charge("gpt-6-luna, input", "gpt-6-luna", "input", 1_000, 0.00005, window="2h"),
    charge("Image models", None, None, 3, 0.12, "images"),
    {**charge("gpt-6-luna, output", "gpt-6-luna", "output", 10, 1),
     "amount": {"currency": "eur", "value": 1}},
]


def by_kind(prices):
    return {(price["model"], price["kind"]): price["micro_usd"] for price in prices}


def test_a_price_is_what_openai_charged_divided_by_what_it_billed():
    prices = prices_from([("2026-12-14", result) for result in DAY])
    assert by_kind(prices) == pytest.approx({
        ("gpt-6-luna", "input"): 0.1, ("gpt-6-luna", "input_cached"): 0.01,
        ("gpt-6-luna", "input_cache_write_30m"): 0.125, ("gpt-6-luna", "output"): 0.5,
        # A model that bills audio apart from text has a price for each.
        ("gpt-realtime-2.1-mini", "audio_output"): 20,
        ("gpt-realtime-2.1-mini", "text_input_cached"): 0.06,
        # Audio billed by duration is priced per second, whatever unit OpenAI used.
        ("gpt-live-transcribe", "seconds"): 17_000 / 60, ("gpt-transcribe", "seconds"): 75,
        ("tts-1", "characters"): 15,
    })
    [cached] = [price for price in prices
                if price["kind"] == "input_cached" and "luna" in price["model"]]
    assert (cached["line_item"], cached["observed"]) == ("gpt-6-luna, cached input", "2026-12-14")


def test_a_price_follows_the_latest_week_openai_billed():
    older = [("2026-12-01", charge("gpt-6-luna, input", "gpt-6-luna", "input", 1_000_000, 0.20))]
    billed = (10, 3_000, 70_000, 1, 200, 5_000_000, 9)
    week = [(f"2026-12-{day:02}",
             charge("gpt-6-luna, input", "gpt-6-luna", "input", tokens, tokens / 1e7))
            for day, tokens in zip(range(8, 15), billed, strict=True)]
    [latest] = prices_from(older + week)
    assert latest["micro_usd"] == pytest.approx(0.1)
    assert latest["observed"] == "2026-12-14"



def test_settings_show_the_prices_of_the_models_bratan_uses(tmp_path):
    store = Store(tmp_path)
    price(store, {
        "gpt-6-luna": {"input": 0.1, "output": 0.5},
        "gpt-voice-2026-11-01": {"audio_output": 20},
        "gpt-6.2-sol": {"input": 2, "output": 10},
    })
    store.save_settings(tts_model="gpt-voice", upload_stt_model="gpt-x-transcribe")
    view = store.prices()
    models = {entry["setting"]: entry for entry in view["models"]}
    assert list(models) == ["model", "live_stt_model", "upload_stt_model", "tts_model"]
    assert [(row["model"], row["kind"]) for row in models["model"]["prices"]] == [
        ("gpt-6-luna", "input"), ("gpt-6-luna", "output")]
    # An alias is priced as its latest billed snapshot.
    assert models["tts_model"]["billed_as"] == "gpt-voice-2026-11-01"
    assert [row["kind"] for row in models["tts_model"]["prices"]] == ["audio_output"]
    # A model OpenAI has not billed has no price yet.
    assert models["upload_stt_model"] == {"setting": "upload_stt_model",
                                          "model": "gpt-x-transcribe", "billed_as": None,
                                          "prices": []}
    # Models Bratan does not use keep their prices, for a later switch to them.
    assert "gpt-6.2-sol" in {row["model"] for row in view["prices"]}

def test_a_call_is_priced_by_model_kind_and_modality(tmp_path):
    store = Store(tmp_path)
    price(store, {
        "gpt-6-luna": {"input": 0.1, "input_cached": 0.01, "input_cache_write_30m": 0.125,
                       "output": 0.5},
        "gpt-x-2026-12-01": {"output": 2},
        "gpt-voice": {"audio_output": 20, "output": 3},
        "gpt-transcribe": {"seconds": 75},
    })
    assert store.cost("gpt-6-luna", {"input": 1_000, "input_cached": 10_000,
                                     "input_cache_write": 100, "output": 10}) == 218
    # A model that bills no modality apart prices "text_input" as input.
    assert store.cost("gpt-6-luna", {"text_input": 10}) == 1
    # A dated snapshot prices its alias, and the alias its snapshot.
    assert store.cost("gpt-x", {"output": 10}) == 20
    assert store.cost("gpt-voice", {"audio_output": 10, "text_output": 10}) == 230
    # A transcription OpenAI reported in tokens is priced by duration when it bills duration.
    reported = [{"audio_input": 50, "text_output": 5}, {"seconds": 3}]
    assert store.cost("gpt-transcribe", reported) == 225
    assert store.cost("gpt-unknown", {"input": 5}) is None
    assert store.cost("gpt-unknown", {}) == store.cost("gpt-unknown", []) == 0
    assert price_kinds("input_cache_write")[:4] == [
        "input_cache_write", "text_input_cache_write", "input_cache_write_30m",
        "text_input_cache_write_30m"]


def test_a_call_waits_for_openai_to_price_its_model_and_keeps_that_price(tmp_path):
    store = Store(tmp_path)
    receipt = store.reserve()
    store.settle(receipt, 1_000, 10, 0, 0, "gpt-6-luna")
    # Until OpenAI prices the model, the call holds its cent toward the caps.
    assert store.usage()["daily"] == 10_000
    assert store.spending_history()["daily_breakdown"] == {"unpriced": 10_000}
    assert store.prices()["unpriced"] == 1
    assert price(store) == 1
    assert store.spending_history()["daily_breakdown"] == {"text_reported": 105}
    assert store.prices()["unpriced"] == 0
    # A later price does not change what the call cost.
    price(store, {"gpt-6-luna": {"input": 5, "output": 5}}, observed="2026-12-20")
    assert store.usage()["daily"] == 105


def test_receipts_from_before_openai_prices_keep_their_built_in_cost(tmp_path):
    with closing(sqlite3.connect(tmp_path / "bratan.sqlite3")) as db, db:
        for step in schema.MIGRATIONS[:3]:
            step(db)
        db.execute("PRAGMA user_version = 3")
        db.execute("INSERT INTO usage (created, micro_usd, settled) VALUES (?, 4000, 1)",
                   ("2026-12-13T10:00:00+00:00",))
        db.execute("INSERT INTO usage (created, micro_usd, settled, billing) VALUES (?, 300, 0, "
                   "'speech-reserved')", ("2026-12-13T10:00:01+00:00",))
    store = Store(tmp_path)
    with store.connect() as db:
        rows = db.execute("SELECT micro_usd, price_source FROM usage ORDER BY id").fetchall()
    assert [tuple(row) for row in rows] == [(4000, "builtin"), (300, None)]
    assert store.prices()["unpriced"] == 0


def test_prices_are_refreshed_from_openai_and_kept_when_it_fails(tmp_path, monkeypatch):
    store = Store(tmp_path)
    refresher = Costs(store, None)
    reads = []

    def read(key, start):
        reads.append((key, start))
        return [("2026-12-14", result) for result in DAY]

    monkeypatch.delenv("OPENAI_ADMIN_KEY", raising=False)
    with patch("bratan_ai.costs.fetch_costs", read):
        asyncio.run(refresher.refresh())
        assert reads == []  # No Admin key, no request.
        store.replace_admin_key(ADMIN_KEY)
        waiting = store.reserve()
        store.settle(waiting, 1_000, 10, 0, 0, "gpt-6-luna")
        asyncio.run(refresher.refresh())
    [(key, start)] = reads
    assert key == ADMIN_KEY and start.hour == 0 and (start.tzinfo is not None)
    status = store.prices()
    assert status["error"] is None and status["synced"] and status["unpriced"] == 0
    assert ("gpt-6-luna", "output") in {(row["model"], row["kind"]) for row in status["prices"]}

    def refuse(key, start):
        raise CostsError("OpenAI's Costs API answered 403: Missing scopes: api.usage.read.")

    with patch("bratan_ai.costs.fetch_costs", refuse):
        asyncio.run(refresher.refresh())
    status = store.prices()
    assert status["error"] == "OpenAI's Costs API answered 403: Missing scopes: api.usage.read."
    assert len(status["prices"]) == 9  # The last prices stay in use.

    def unreachable(key, start):
        raise requests.ConnectionError("offline")

    with patch("bratan_ai.costs.fetch_costs", unreachable):
        asyncio.run(refresher.refresh())
    assert store.prices()["error"] == "OpenAI's Costs API could not be read."


class Page:
    def __init__(self, body, status=200, reason="OK"):
        self.body, self.status_code, self.reason = body, status, reason

    def json(self):
        return self.body


def test_costs_are_read_page_by_page_and_errors_never_show_the_key():
    calls = []
    first, second = (int(datetime(2026, 12, day, tzinfo=UTC).timestamp()) for day in (1, 2))
    pages = iter([
        Page({"data": [{"start_time": first, "results": [DAY[0]]}],
              "has_more": True, "next_page": "page_2"}),
        Page({"data": [{"start_time": second, "results": [DAY[1]]}],
              "has_more": False, "next_page": None}),
    ])

    def get(url, key, **options):
        calls.append((url, key, options["params"]))
        return next(pages)

    with patch("bratan_ai.costs.get_openai", get):
        charges = fetch_costs(ADMIN_KEY, datetime(2026, 12, 1, tzinfo=UTC))
    assert [day for day, _ in charges] == ["2026-12-01", "2026-12-02"]
    assert calls[0][0] == costs.COSTS and calls[0][1] == ADMIN_KEY
    assert calls[0][2]["group_by"] == ["line_item", "completion_window"]
    assert "page" not in calls[0][2] and calls[1][2]["page"] == "page_2"

    refused = Page({"error": {"message": "Incorrect API key provided: sk-admin-abc*****wxyz."}},
                   401, "Unauthorized")
    assert openai_message(refused) == (
        "OpenAI's Costs API answered 401: Incorrect API key provided: the key.")
    with patch("bratan_ai.costs.get_openai", lambda *args, **kwargs: refused), \
            pytest.raises(CostsError, match="401"):
        fetch_costs(ADMIN_KEY, datetime(2026, 12, 1, tzinfo=UTC))


def test_the_admin_key_is_saved_only_once_it_reads_openai_charges(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_ADMIN_KEY", raising=False)

    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            client = HTTP(app)
            assert (await client.post("/api/admin-key", {"key": ADMIN_KEY}))[0] == 403  # Demo.
            runtime.demo = False
            checked = []

            def check(key):
                checked.append(key)
                if key.endswith("bad"):
                    raise CostsError(
                        "OpenAI's Costs API answered 403: Missing scopes: api.usage.read.")

            def fetch(key, start):
                return [("2026-12-14", DAY[0])]

            with patch("bratan_ai.web_settings.check_key", check), \
                    patch("bratan_ai.costs.fetch_costs", fetch):
                status, raw = await client.post("/api/admin-key", {"key": "sk-proj-" + "x" * 40})
                assert status == 400 and json.loads(raw)["error"] == "Enter an OpenAI Admin key."
                assert checked == []  # Not sent to OpenAI.
                status, raw = await client.post("/api/admin-key", {"key": ADMIN_KEY[:-3] + "bad"})
                assert status == 400 and "api.usage.read" in json.loads(raw)["error"]
                assert not runtime.store.admin_vault.exists()
                status, raw = await client.post("/api/admin-key", {"key": f" {ADMIN_KEY} "})
                assert status == 200
                result = json.loads(raw)
                assert result["admin_key"] is True and result["error"] is None
                assert [(row["model"], row["kind"]) for row in result["prices"]] == [
                    ("gpt-6-luna", "input")]
            assert runtime.store.read_admin_key() == ADMIN_KEY
            assert ADMIN_KEY.encode() not in runtime.store.admin_vault.envelope.read_bytes()
            # The overview says where prices come from.
            _, raw = await client.request("/api/status")
            assert json.loads(raw)["costs"]["admin_key"] is True
            status, raw = await client.post("/api/admin-key", {"clear": True})
            assert status == 200 and json.loads(raw)["admin_key"] is False
            assert not runtime.store.admin_vault.exists()
            assert runtime.store.read_key() == ""  # The API key is another credential.

    asyncio.run(scenario())


def test_openai_usage_reports_become_quantities_by_kind():
    assert speech_usage({
        "input_tokens": 120, "output_tokens": 60,
        "input_token_details": {"text_tokens": 120, "audio_tokens": 0, "cached_tokens": 64,
                                "cached_tokens_details": {"text_tokens": 64, "audio_tokens": 0}},
        "output_token_details": {"text_tokens": 12, "audio_tokens": 48},
    }) == {"text_input": 56, "text_input_cached": 64, "audio_input": 0, "audio_input_cached": 0,
           "text_output": 12, "audio_output": 48}
    assert speech_usage({"input_tokens": 100, "output_tokens": 50}) == {
        "text_input": 100, "text_input_cached": 0, "audio_input": 0, "audio_input_cached": 0,
        "text_output": 0, "audio_output": 50}
    assert speech_usage({"input_tokens": -1, "output_tokens": 5}) is None
    assert transcription_usage({"type": "duration", "seconds": 2.5}) == {"seconds": 2.5}
    assert transcription_usage({
        "type": "tokens", "input_tokens": 30, "output_tokens": 7,
        "input_token_details": {"audio_tokens": 25, "text_tokens": 5},
    }) == {"audio_input": 25, "text_input": 5, "text_output": 7}
    assert transcription_usage({"type": "tokens", "input_tokens": 30, "output_tokens": 7}) == {
        "audio_input": 30, "text_input": 0, "text_output": 7}
    assert transcription_usage({"type": "tokens", "input_tokens": 30}) is None
    assert transcription_usage({"type": "duration", "seconds": True}) is None
    assert transcription_usage(None) is None


def test_live_transcription_is_priced_from_openai_report_when_it_sends_one(tmp_path):
    def respond(event):
        if event["type"] == "input_audio_buffer.commit":
            yield {"type": "input_audio_buffer.committed", "item_id": "item_1"}
            yield {"type": "conversation.item.input_audio_transcription.completed",
                   "item_id": "item_1", "transcript": "text",
                   "usage": {"type": "duration", "seconds": 2}}

    async def scenario():
        store = Store(tmp_path)
        price(store)
        socket = Socket(respond)
        with patch("bratan_ai.streaming.connect", connected(socket)):
            transcriber = LiveTranscriber(store, "fixture", lambda *args, **kwargs: None)
            await transcriber.open()
            await transcriber.begin()
            await transcriber.append(bytes(32_000))  # one second streamed
            assert await transcriber.commit() == "text"
            await transcriber.close()
        # OpenAI reported two seconds; its report counts, not Bratan's measurement.
        assert store.usage()["daily"] == round(2 * 17_000 / 60)
        assert store.spending_history()["daily_breakdown"] == {"transcription_reported": 567}

    asyncio.run(scenario())


class Unreadable(Page):
    def json(self):
        raise ValueError("no JSON")


@pytest.mark.parametrize("page", [Unreadable(None, 502, "Bad Gateway"),
                                  Page(["no", "object"], 502, "Bad Gateway")])
def test_an_error_page_that_is_no_json_object_shows_its_status(page):
    assert openai_message(page) == "OpenAI's Costs API answered 502: Bad Gateway"


def test_prices_with_no_end_of_pages_are_not_read_forever():
    endless = Page({"data": [], "has_more": True, "next_page": "again"})
    with patch("bratan_ai.costs.get_openai", lambda *args, **kwargs: endless), \
            pytest.raises(CostsError, match="more pages than expected"):
        costs.check_key(ADMIN_KEY)


def test_searches_are_counted_by_day():
    day = 1_796_000_000 // 86_400 * 86_400
    page = Page({"data": [{"start_time": day, "results": [
        {"num_requests": 3}, {"num_requests": 2}, {"num_requests": None}]}]})
    with patch("bratan_ai.costs.get_openai", lambda *args, **kwargs: page):
        assert costs.fetch_search_counts(ADMIN_KEY, datetime.fromtimestamp(day, UTC)) == {
            datetime.fromtimestamp(day, UTC).date().isoformat(): 5}


def test_a_charge_for_an_unknown_kind_of_token_prices_nothing():
    unknown = charge("gpt-6-luna, dreams", "gpt-6-luna", "dreams", 10, 1)
    assert prices_from([("2026-12-14", unknown)]) == []


@pytest.mark.parametrize(("counts", "result", "error"), [
    ({"2026-12-14": 4}, {"calls"}, None),
    (requests.ConnectionError("offline"), set(), None),
    ({"2026-12-14": "four"}, set(), "OpenAI returned invalid price data; cached rates kept."),
])
def test_a_search_fee_without_a_count_takes_it_from_the_usage_api(tmp_path, counts, result, error):
    store = Store(tmp_path)
    store.replace_admin_key(ADMIN_KEY)
    fee = {"line_item": "web search tool calls", "amount": {"value": 0.04}}
    read = Mock(side_effect=counts) if isinstance(counts, Exception) else Mock(return_value=counts)
    with patch("bratan_ai.costs.fetch_costs", lambda key, start: [("2026-12-14", fee)]), \
            patch("bratan_ai.costs.fetch_search_counts", read):
        asyncio.run(Costs(store, None).refresh())
    status = store.prices()
    assert {row["kind"] for row in status["prices"]} == result and status["error"] == error


def test_a_hold_grows_only_while_its_call_is_open(tmp_path):
    store = Store(tmp_path)
    receipt = store.reserve(1_000)
    for amount in (5_000, 2_000):  # A smaller hold does not shrink it.
        store.grow_reservation(receipt, amount)
        assert store.usage()["daily"] == 5_000
    with pytest.raises(AppError, match="no longer available"):
        store.grow_reservation(receipt + 1, 6_000)


def test_nothing_measured_and_nothing_asked_has_no_price(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    store = Store(tmp_path)
    price(store)
    assert store.rate_rows("openai", "text", "") == []
    assert store.quote("openai", "text", "gpt-6-luna", {"input": 100, "output": 0})[0] == 10
    assert store.settle_usage(7, "gpt-6-luna", {"input": 100}) is None
    with pytest.raises(AppError, match="Add an OpenAI API key"):
        store.require_key()
