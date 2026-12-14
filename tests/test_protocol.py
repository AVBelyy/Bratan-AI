import asyncio
import json
import tempfile
import unittest
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch


from bratan_ai.errors import AppError
from bratan_ai.home import HomeAssistant
from bratan_ai.provider import TOOLS, CacheOptionsRejected, OpenAIProvider
from bratan_ai.store import DEFAULT_MODELS, Store
from bratan_ai.web import VoiceTickets


class StoreTests(unittest.TestCase):
    def test_spending_history_preserves_exact_receipts_and_utc_caps(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory))
            store.save_settings("", 500_000, 2_500_000)
            with patch("bratan_ai.store.datetime", wraps=datetime) as clock:
                def reserve_at(when, cost):
                    clock.now.return_value = datetime.fromisoformat(when)
                    return store.reserve(cost)

                reserve_at("2028-01-31T23:59:59+00:00", 14_000)
                reserve_at("2028-02-01T00:00:00+00:00", 30_000)
                speech = reserve_at("2028-02-28T23:59:59+00:00", 10_000)
                store.settle_speech(speech, 10_000, estimated=True)
                reserve_at("2028-02-29T00:00:00+00:00", 9_000)
                voice = reserve_at("2028-02-29T00:00:50+00:00", 50_000)
                store.settle_voice(voice, 12)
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
                    ("2028-02-01T00:00:00+00:00", 30_000, None, None),
                    ("2028-02-28T23:59:59+00:00", 10_000, None, None),
                    ("2028-02-29T00:00:00+00:00", 9_000, None, None),
                    ("2028-02-29T00:00:50+00:00", 10_000, None, None),
                    ("2028-02-29T00:01:10.123456+00:00", 27, 120, 30),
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
            db.save_settings("", 57_000, 57_000)
            voice = db.reserve(55_000)
            with self.assertRaises(AppError):
                db.reserve()
            self.assertEqual(db.usage()["unsettled"], 1)
            db.settle_voice(voice, 12)
            request = db.reserve()
            db.settle(request, 800, 200)
            usage = db.usage()
            self.assertEqual(usage["unsettled"], 0)
            self.assertEqual(usage["daily"], 10_200)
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

            with patch("bratan_ai.provider.os.getenv", return_value="fixture"), patch.object(
                provider, "_events", fixture,
            ):
                events = [event async for event in provider.stream(
                    [{"role": "user", "content": "Hi"}],
                )]
            self.assertEqual(events[0], "Hello")
            self.assertEqual(captured["model"], DEFAULT_MODELS["model"])
            self.assertFalse(captured["store"])
            self.assertEqual(captured["reasoning"], {"effort": "low"})
            self.assertEqual(db.usage()["input"], 200)

    async def test_custom_text_model_uses_provider_default_and_standard_input(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Store(Path(directory))
            db.save_settings(model="ft:example:team::id", effort="default")
            provider = OpenAIProvider(db)
            sent = []
            part = {"type": "input_text", "text": "Home details", "prompt_cache_breakpoint": {"mode": "explicit"}}

            def fixture(key, body):
                sent.append(body)
                if "prompt_cache_options" in body:
                    raise CacheOptionsRejected
                yield {"type": "response.completed", "response": {
                    "usage": {"input_tokens": 200, "output_tokens": 5}, "output": [],
                }}

            with patch("bratan_ai.provider.os.getenv", return_value="fixture"), patch.object(
                provider, "_events", fixture,
            ):
                for _ in range(2):
                    async for _ in provider.stream([{"role": "developer", "content": [part]}]):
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

            with patch("bratan_ai.provider.os.getenv", return_value="fixture"), patch.object(
                provider, "_events", fixture,
            ):
                for allowed in (None, {tool["name"] for tool in TOOLS}, {"read_home", "unknown"},
                                set()):
                    async for _ in provider.stream([], allowed):
                        pass
            self.assertTrue(all(body["tools"] == TOOLS for body in sent))
            self.assertEqual([body["tool_choice"] for body in sent[:2]], ["auto", "auto"])
            self.assertEqual(sent[2]["tool_choice"], {
                "type": "allowed_tools", "mode": "auto",
                "tools": [{"type": "function", "name": "read_home"}],
            })
            self.assertEqual(sent[3]["tool_choice"], "none")

    async def test_assist_stt_uses_pcm_frames_and_explicit_pipeline(self):
        ws = FakeSocket()
        ws.put({"id": 3, "type": "event", "event": {
            "type": "run-start", "data": {"runner_data": {"stt_binary_handler_id": 1}},
        }})
        ws.put({"id": 3, "type": "event", "event": {
            "type": "stt-end", "data": {"stt_output": {"text": "Привет"}},
        }})
        home = HomeAssistant("fixture")

        @asynccontextmanager
        async def socket(**options):
            yield ws

        async def pipelines(ws=None):
            return [{"id": "example-pipeline"}]

        with patch.object(home, "socket", socket), patch.object(home, "local_pipelines", pipelines):
            heard = await home.speech("example-pipeline", "stt", b"\0\0")

        command = json.loads(ws.sent[0])
        self.assertEqual(command["start_stage"], "stt")
        self.assertEqual(command["end_stage"], "stt")
        self.assertEqual(command["pipeline"], "example-pipeline")
        self.assertEqual(ws.sent[1:], [b"\1\0\0", b"\1"])
        self.assertEqual(heard, "Привет")
