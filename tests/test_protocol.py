import asyncio
import base64
import json
import tempfile
import unittest
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from starlette.websockets import WebSocketState

from bratan_ai.errors import AppError
from bratan_ai.home import HomeAssistant
from bratan_ai.live import LiveSession, LiveTickets
from bratan_ai.provider import MODEL, OpenAIProvider
from bratan_ai.store import Store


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
                reserve_at("2028-02-28T23:59:59+00:00", 10_000)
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
                self.assertEqual(totals["daily"], 19_027)
                self.assertEqual(totals["monthly"], 59_027)

                clock.now.return_value = datetime(2028, 3, 1, tzinfo=UTC)
                reset = store.spending_history()
                self.assertEqual(reset["receipts"], [])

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

    def test_live_ticket_is_user_bound_and_single_use(self):
        tickets = LiveTickets()
        token = tickets.issue("example-admin", "gpt-live-1.1")
        self.assertIsNone(tickets.consume(token, "other-admin"))
        self.assertEqual(tickets.consume(token, "example-admin").model, "gpt-live-1.1")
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
                    [{"role": "user", "content": "Hi"}], deep=True,
                )]
            self.assertEqual(events[0], "Hello")
            self.assertEqual(captured["model"], MODEL)
            self.assertFalse(captured["store"])
            self.assertEqual(captured["reasoning"], {"effort": "high"})
            self.assertEqual(db.usage()["input"], 200)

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

    async def test_live_full_duplex_forwards_pcm_and_finalizes_usage(self):
        upstream = FakeSocket()
        upstream.put({"type": "session.started"})
        upstream.put({"type": "session.output_audio.delta", "delta": "eHg="})
        browser = SimpleNamespace(client_state=WebSocketState.CONNECTED)
        server_messages = []
        playback = []
        microphone = iter([{"type": "websocket.receive", "bytes": b"ab"},
                           {"type": "websocket.receive", "text": "stop"}])

        async def send_json(value):
            server_messages.append(value)

        async def send_bytes(value):
            playback.append(value)

        async def receive():
            event = next(microphone)
            if "text" in event:
                while not playback:
                    await asyncio.sleep(0)
                upstream.put({"type": "session.closed", "usage": {"seconds": 3}})
            return event

        browser.send_json = send_json
        browser.send_bytes = send_bytes
        browser.receive = receive

        @asynccontextmanager
        async def fake_connect(*args, **kwargs):
            yield upstream

        with patch("bratan_ai.live.connect", fake_connect):
            seconds = await LiveSession(browser, None, "fixture").run("gpt-live-1.1", "fixture")
        self.assertEqual(seconds, 3)
        commands = [json.loads(command) for command in upstream.sent]
        self.assertEqual(commands[0]["session"]["model"], "gpt-live-1.1")
        self.assertFalse(commands[0]["session"]["store"])
        self.assertEqual(commands[0]["session"]["audio"], {
            "format": {"type": "audio/pcm", "rate": 24000},
            "output": {"voice": "cedar"},
        })
        self.assertIn({"type": "session.input_audio.append",
                       "audio": base64.b64encode(b"ab").decode()}, commands)
        self.assertEqual(playback, [b"xx"])
        self.assertEqual(server_messages[0]["type"], "ready")
