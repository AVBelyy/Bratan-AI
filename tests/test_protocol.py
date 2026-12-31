import asyncio
import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from bratan_ai.errors import AppError
from bratan_ai.provider import CacheOptionsRejected, OpenAIProvider
from bratan_ai.runtime import VoiceTickets
from bratan_ai.store import DEFAULT_MODELS, Store
from bratan_ai.tools import TOOLS
from openai_prices import price


def settle_legacy_voice(store, receipt, seconds):
    """A row settled by the retired GPT-Live voice, as older databases still hold them."""
    with store.connect() as db:
        db.execute("UPDATE usage SET micro_usd=?, voice_seconds=?, settled=1, billing='voice', "
                   "price_source='builtin' WHERE id=?",
                   ((50_000 * seconds + 59) // 60, seconds, receipt))


class StoreTests(unittest.TestCase):
    def test_spending_history_preserves_exact_receipts_and_utc_caps(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory))
            price(store)
            store.save_settings(daily=500_000, monthly=2_500_000)
            with patch("bratan_ai.store.datetime", wraps=datetime) as clock:
                def reserve_at(when, cost):
                    clock.now.return_value = datetime.fromisoformat(when)
                    return store.reserve(cost)

                reserve_at("2028-01-31T23:59:59+00:00", 14_000)
                reserve_at("2028-02-01T00:00:00+00:00", 30_000)
                speech = reserve_at("2028-02-28T23:59:59+00:00", 10_000)
                store.settle_speech(speech, "gpt-realtime-2.1-mini", {"audio_output": 500},
                                    estimated=True)
                reserve_at("2028-02-29T00:00:00+00:00", 9_000)
                voice = reserve_at("2028-02-29T00:00:50+00:00", 50_000)
                settle_legacy_voice(store, voice, 12)
                text = reserve_at("2028-02-29T00:01:10.123456+00:00", 2_000)
                store.settle(text, 120, 30, 0, 0)
                clock.now.return_value = datetime(2028, 2, 29, 6, tzinfo=UTC)
                history = store.spending_history()
                totals = store.usage()

                self.assertEqual(history["as_of"], "2028-02-29T06:00:00+00:00")
                self.assertEqual(history["daily"], {
                    "start": "2028-02-29T00:00:00+00:00", "end": "2028-03-01T00:00:00+00:00",
                    "limit": 500_000,
                })
                self.assertEqual(history["monthly"], {
                    "start": "2028-02-01T00:00:00+00:00", "end": "2028-03-01T00:00:00+00:00",
                    "limit": 2_500_000,
                })
                self.assertEqual(history["receipts"], [
                    ("2028-02-01T00:00:00+00:00", 30_000, None, None, "text_reserved", None),
                    ("2028-02-28T23:59:59+00:00", 10_000, None, None, "speech_estimated",
                     "gpt-realtime-2.1-mini"),
                    ("2028-02-29T00:00:00+00:00", 9_000, None, None, "text_reserved", None),
                    ("2028-02-29T00:00:50+00:00", 10_000, None, None, "live_reported", None),
                    ("2028-02-29T00:01:10.123456+00:00", 27, 120, 30, "text_reported",
                     DEFAULT_MODELS["model"]),
                ])
                self.assertEqual(history["daily_breakdown"], {
                    "live_reported": 10_000, "text_reported": 27, "text_reserved": 9_000,
                })
                self.assertEqual(history["monthly_breakdown"], {
                    "live_reported": 10_000, "speech_estimated": 10_000,
                    "text_reported": 27, "text_reserved": 39_000,
                })
                self.assertEqual(totals["daily"], 19_027)
                self.assertEqual(totals["monthly"], 59_027)

                clock.now.return_value = datetime(2028, 3, 1, tzinfo=UTC)
                reset = store.spending_history()
                self.assertEqual(reset["receipts"], [])
                self.assertEqual(reset["daily_breakdown"], {})
                self.assertEqual(reset["monthly_breakdown"], {})

    def test_reservation_applies_to_voice_and_responses(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Store(Path(directory))
            price(db)
            db.save_settings(daily=57_000, monthly=57_000)
            voice = db.reserve(55_000)
            with self.assertRaises(AppError):
                db.reserve()
            self.assertEqual(db.usage()["unsettled"], 1)
            settle_legacy_voice(db, voice, 12)
            request = db.reserve()
            db.settle(request, 800, 200)
            usage = db.usage()
            self.assertEqual(usage["unsettled"], 0)
            self.assertEqual(usage["daily"], 10_000 + 800 * 0.1 + 200 * 0.5)
            self.assertEqual(usage["trends"]["1"]["voice"], 12)

    def test_voice_ticket_is_user_bound_and_single_use(self):
        tickets = VoiceTickets()
        token = tickets.issue("example-admin", "example-thread", debug=True)
        self.assertIsNone(tickets.consume(token, "other-admin"))
        ticket = tickets.consume(token, "example-admin")
        self.assertEqual(ticket.thread_id, "example-thread")
        self.assertTrue(ticket.debug)
        self.assertIsNone(tickets.consume(token, "example-admin"))


class FakeSocket:
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.sent = []

    def put(self, event):
        self.incoming.put_nowait(json.dumps(event))

    async def send(self, data):
        self.sent.append(data)

    async def recv(self):
        return await self.incoming.get()

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.recv()


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_responses_stream_billing_and_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Store(Path(directory))
            provider = OpenAIProvider(db)
            captured = {}

            def fixture(key, body):
                captured.update(body)
                yield {"type": "response.output_text.delta", "delta": "Hello"}
                yield {"type": "response.completed", "response": {
                    "usage": {"input_tokens": 200, "output_tokens": 5},
                    "output": [],
                }}

            with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}), patch.object(
                provider, "_events", fixture,
            ):
                events = [event async for event in provider.stream(
                    [{"role": "user", "content": "Hi"}], definitions=TOOLS,
                )]
            self.assertEqual(events[0], "Hello")
            self.assertEqual(captured["model"], DEFAULT_MODELS["model"])
            self.assertFalse(captured["store"])
            self.assertEqual(captured["reasoning"], {"effort": "low"})
            self.assertEqual(captured["max_output_tokens"], 800)  # The reply limit setting.
            self.assertEqual(db.usage()["input"], 200)

    async def test_custom_text_model_uses_provider_default_and_standard_input(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Store(Path(directory))
            db.save_settings(model="ft:example:team::id", effort="default")
            provider = OpenAIProvider(db)
            sent = []
            part = {"type": "input_text", "text": "Home details",
                    "prompt_cache_breakpoint": {"mode": "explicit"}}

            def fixture(key, body):
                sent.append(body)
                if "prompt_cache_options" in body:
                    raise CacheOptionsRejected
                yield {"type": "response.completed", "response": {
                    "usage": {"input_tokens": 200, "output_tokens": 5}, "output": [],
                }}

            with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}), patch.object(
                provider, "_events", fixture,
            ):
                for _ in range(2):
                    async for _ in provider.stream(
                        [{"role": "developer", "content": [part]}], definitions=TOOLS,
                    ):
                        pass
            # The model rejected explicit caching once; the same context followed without it.
            self.assertEqual(len(sent), 3)
            self.assertIn("prompt_cache_options", sent[0])
            for captured in sent[1:]:
                self.assertEqual(captured["model"], "ft:example:team::id")
                self.assertNotIn("reasoning", captured)
                self.assertNotIn("prompt_cache_options", captured)
                self.assertNotIn("prompt_cache_breakpoint", captured["input"][1]["content"][0])
            self.assertIn("prompt_cache_breakpoint", part)
            self.assertEqual(db.usage()["unsettled"], 0)
            self.assertEqual(db.usage()["input"], 400)

    def test_only_a_rejected_cache_option_counts_as_unsupported_caching(self):
        class Response:
            content = None

            def __init__(self, status, payload):
                self.status_code, self.payload = status, payload

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def json(self):
                if self.payload is None:
                    raise ValueError("not JSON")
                return self.payload

        body = {"prompt_cache_options": {"mode": "explicit"}}
        rejected = {"error": {"param": "prompt_cache_options", "message": "not supported"}}
        for response, error in (
            (Response(400, rejected), CacheOptionsRejected),
            (Response(400, {"error": {"param": "input"}}), AppError),
            (Response(400, None), AppError),
            (Response(400, ["unexpected"]), AppError),
        ):
            with patch("bratan_ai.provider.post_responses", return_value=response), \
                    self.assertRaises(error):
                list(OpenAIProvider._events("fixture", body))
        with patch("bratan_ai.provider.post_responses", return_value=Response(400, rejected)), \
                self.assertRaises(AppError):
            list(OpenAIProvider._events("fixture", {}))

    async def test_a_round_lists_every_tool_and_allows_only_its_own(self):
        with tempfile.TemporaryDirectory() as directory:
            provider = OpenAIProvider(Store(Path(directory)))
            sent = []

            def fixture(key, body):
                sent.append(body)
                yield {"type": "response.completed", "response": {
                    "usage": {"input_tokens": 10, "output_tokens": 1}, "output": [],
                }}

            with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}), patch.object(
                provider, "_events", fixture,
            ):
                for allowed in (None, {tool["name"] for tool in TOOLS}, {"read_home", "unknown"},
                                set()):
                    async for _ in provider.stream([], allowed, definitions=TOOLS):
                        pass
                async for _ in provider.stream([], definitions=TOOLS, forced="read_home"):
                    pass
            self.assertTrue(all(body["tools"] == TOOLS for body in sent))
            self.assertEqual([body["tool_choice"] for body in sent[:2]], ["auto", "auto"])
            self.assertEqual(sent[2]["tool_choice"], {
                "type": "allowed_tools", "mode": "auto",
                "tools": [{"type": "function", "name": "read_home"}],
            })
            self.assertEqual(sent[3]["tool_choice"], "none")
            self.assertEqual(sent[4]["tool_choice"], {"type": "function", "name": "read_home"})

