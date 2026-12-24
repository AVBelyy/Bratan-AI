import asyncio
import json
import re
import tempfile
import unittest
from pathlib import Path

from bratan_ai.web import SUPERVISOR_PEER, create_app


class HTTP:
    """Drive the ASGI app in-process, without a real network port."""

    def __init__(self, app, address="127.0.0.1"):
        self.app = app
        self.address = address

    async def request(self, path, payload=None, headers=(), *, body=None, query=b""):
        if payload is not None:
            body = json.dumps(payload).encode()
            headers = (*headers, (b"content-type", b"application/json"))
        method = "POST" if body is not None else "GET"
        queue = asyncio.Queue()
        queue.put_nowait({"type": "http.request", "body": body or b"", "more_body": False})
        events = []

        async def send(event):
            events.append(event)

        await self.app({
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1", "method": method, "scheme": "http", "path": path,
            "query_string": query, "root_path": "", "headers": list(headers),
            "client": (self.address, 12345), "server": ("testserver", 80),
        }, queue.get, send)
        self.headers = dict(events[0]["headers"])
        return events[0]["status"], b"".join(event["body"] for event in events[1:])

    async def post(self, path, payload):
        return await self.request(path, payload, ((b"x-bratan-request", b"1"),))

    async def ask(self, message, history=()):
        status, body = await self.post("/api/chat", {
            "messages": [*history, {"role": "user", "content": message}],
        })
        assert status == 200, body
        return [json.loads(line) for line in body.splitlines()]


class DemoTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.app = create_app(Path(self.directory), demo=True)
        await self.enterAsyncContext(self.app.router.lifespan_context(self.app))
        self.http = HTTP(self.app)

    async def test_dashboard_and_streaming_sensor_read(self):
        status, html = await self.http.request("/")
        self.assertEqual(status, 200)
        self.assertIn("Братан AI", html.decode())
        self.assertIn(b"static/voice.js", html)
        events = await self.http.ask("What is the temperature?")
        self.assertEqual([event["type"] for event in events], ["delta", "delta", "done"])
        self.assertIn("22.5 °C", "".join(event["value"] for event in events[:-1]))

    async def test_debug_frames_are_saved_and_stream_with_their_time_when_asked_for(self):
        _, raw = await self.http.post("/api/threads", {})
        thread = "/api/threads/" + json.loads(raw)["id"]
        for debug in (True, False):
            _, raw = await self.http.post("/api/chat", {
                "thread_id": thread.rpartition("/")[2], "request_id": f"debug-{debug}",
                "text": "What is the temperature?", "debug": debug,
            })
            events = [json.loads(line) for line in raw.splitlines()]
            shown = [event["value"] for event in events if event["type"] == "debug"]
            _, saved = await self.http.request(f"{thread}/trace/{events[-1]['value']['turn_id']}")
            saved = json.loads(saved)
            self.assertIn("Home Assistant tool results", [frame["label"] for frame in saved])
            self.assertEqual([frame["label"] for frame in shown],
                             [frame["label"] for frame in saved] if debug else [])
            self.assertTrue(all(frame["created"] for frame in shown))

    async def test_assets_carry_their_version_and_a_versioned_asset_is_kept(self):
        _, html = await self.http.request("/")
        self.assertEqual(self.http.headers[b"cache-control"], b"no-store")
        version = re.search(rb'"static/app\.js\?v=([0-9a-f]{16})"', html)[1]
        status, _ = await self.http.request("/static/app.js", query=b"v=" + version)
        self.assertEqual(status, 200)
        self.assertEqual(
            self.http.headers[b"cache-control"], b"private, max-age=31536000, immutable")
        # A stale or missing version is checked for changes on each use.
        for query in (b"v=0123456789abcdef", b""):
            await self.http.request("/static/app.js", query=query)
            self.assertEqual(self.http.headers[b"cache-control"], b"no-cache")
        etag = self.http.headers[b"etag"]
        status, _ = await self.http.request("/static/app.js", headers=((b"if-none-match", etag),))
        self.assertEqual((status, self.http.headers[b"cache-control"]), (304, b"no-cache"))
        await self.http.request("/static/missing.js", query=b"v=" + version)
        self.assertEqual(self.http.headers[b"cache-control"], b"no-store")
        await self.http.request("/api/threads")
        self.assertEqual(self.http.headers[b"cache-control"], b"no-store")

    async def test_control_requires_confirmation_and_cannot_replay(self):
        events = await self.http.ask("Turn on the lamp")
        proposal = next(event["value"] for event in events if event["type"] == "review")
        self.assertEqual(self.app.state.runtime.home.lamp.state, "off")
        body = {"id": proposal["id"], "confirm": True}
        status, result = await self.http.post("/api/review", body)
        self.assertEqual(status, 200)
        change = json.loads(result)["changes"][0]
        self.assertEqual((change["outcome"], change["state"]), ("verified", "on"))
        self.assertEqual(self.app.state.runtime.home.lamp.state, "on")
        status, _ = await self.http.post("/api/review", body)
        self.assertEqual(status, 404)

    async def test_permission_is_rechecked_after_proposal(self):
        events = await self.http.ask("Turn on the lamp")
        proposal = next(event["value"] for event in events if event["type"] == "review")
        self.assertEqual((await self.http.post("/api/control-permissions", {
            "domain": "light", "area": "", "mode": "block",
        }))[0], 204)
        status, _ = await self.http.post("/api/review", {"id": proposal["id"], "confirm": True})
        self.assertEqual(status, 403)
        self.assertEqual(self.app.state.runtime.home.lamp.state, "off")

    async def test_local_speech_endpoints_are_gone(self):
        for path in ("/api/transcribe", "/api/speak", "/api/pipelines", "/api/grant"):
            self.assertEqual((await self.http.post(path, {}))[0], 404, path)

    async def test_free_form_model_settings_are_saved_independently(self):
        _, body = await self.http.request("/api/status")
        self.assertEqual(json.loads(body)["settings"]["model"], "gpt-6-luna")
        models = {
            "model": "ft:gpt-example:team::abc",
            "live_stt_model": "live-recognizer-test",
            "upload_stt_model": "upload-recognizer-test",
            "tts_model": "realtime-speaker-test",
        }
        status, _ = await self.http.post("/api/settings", {**models, "effort": "default"})
        self.assertEqual(status, 200)
        status, _ = await self.http.post("/api/settings", {"live_idle_seconds": 5})
        self.assertEqual(status, 200)
        status, _ = await self.http.post("/api/settings", {"tts_model": "two words", "daily": "0"})
        self.assertEqual(status, 400)
        _, body = await self.http.request("/api/status")
        saved = json.loads(body)["settings"]
        self.assertEqual({name: saved[name] for name in models}, models)
        self.assertEqual(saved["effort"], "default")
        self.assertEqual(saved["live_idle_seconds"], 5)
        self.assertGreater(saved["daily"], 0)

    async def test_memory_is_editable_and_persists_across_app_restart(self):
        self.assertEqual((await self.http.post("/api/memory", {"text": "Room reading"}))[0], 204)
        _, raw = await self.http.request("/api/knowledge")
        entry = json.loads(raw)["memories"][0]
        self.assertEqual(entry["owner"], "household")
        self.assertEqual((await self.http.post("/api/memory", {
            "id": entry["id"], "operation": "edit", "text": "Indoor reading",
        }))[0], 204)
        second = create_app(Path(self.directory), demo=True)
        async with second.router.lifespan_context(second):
            status, content = await HTTP(second).request("/api/knowledge")
        self.assertEqual(status, 200)
        self.assertEqual([row["body"] for row in json.loads(content)["memories"]],
                         ["Indoor reading"])
        for path in ("/api/alias", "/api/skills", "/api/camera"):
            self.assertEqual((await self.http.post(path, {}))[0], 404)
        self.assertEqual((await self.http.post("/api/tools", {
            "name": "read_home", "enabled": False,
        }))[0], 204)
        self.assertFalse(self.app.state.runtime.knowledge.enabled("read_home"))

    async def test_settings_and_key_guard(self):
        status, _ = await self.http.request("/api/settings", {"daily": "0", "monthly": "0"})
        self.assertEqual(status, 403)
        status, content = await self.http.post(
            "/api/settings", {"daily": "0", "monthly": "10"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(content)["settings"]["daily"], 0)
        # Caps up to $10,000 are accepted, and the dashboard is told so.
        status, content = await self.http.post("/api/settings", {"monthly": "10000"})
        self.assertEqual(json.loads(content)["settings"]["monthly"], 10_000_000_000)
        self.assertEqual(json.loads(content)["limits"]["daily"]["max"], 10_000_000_000)
        self.assertEqual((await self.http.post("/api/settings", {"monthly": "10000.01"}))[0], 400)
        for value in (99, 16_001, "800", True):
            status, _ = await self.http.post("/api/settings", {"max_output_tokens": value})
            self.assertEqual(status, 400)
        _, content = await self.http.post("/api/settings", {"max_output_tokens": 1200})
        self.assertEqual(json.loads(content)["settings"]["max_output_tokens"], 1200)
        self.assertEqual((await self.http.post("/api/key", {"clear": True}))[0], 403)
        self.assertEqual((await self.http.post("/api/voice-ticket", {}))[0], 400)

    async def test_a_spending_cap_reaches_the_client_as_its_own_kind(self):
        runtime = self.app.state.runtime
        runtime.store.save_settings(daily=0)

        class Capped:
            async def stream(self, items, allowed=None, *, definitions, debug=False):
                runtime.store.reserve()
                yield "unreachable"

        runtime.provider = Capped()
        events = await self.http.ask("Turn on the lamp.")
        self.assertEqual(events[-1], {"type": "error", "code": "spending_cap",
                                      "value": "The daily spending cap was reached."})

    async def test_usage_endpoint_returns_spending_series_with_configured_caps(self):
        store = self.app.state.runtime.store
        store.save_settings(daily=10_000, monthly=100_000)
        store.reserve(3_000)
        store.save_settings(daily=0, monthly=100_000)

        status, data = await self.http.request("/api/usage")
        self.assertEqual(status, 200)
        result = json.loads(data)
        self.assertEqual(set(result), {
            "as_of", "daily", "monthly", "receipts", "daily_breakdown", "monthly_breakdown",
            "costs", "metered_receipts",
        })
        self.assertEqual(result["daily_breakdown"], {"text_reserved": 3_000})
        self.assertEqual(result["monthly_breakdown"], {"text_reserved": 3_000})
        self.assertEqual(result["daily"]["limit"], 0)
        self.assertEqual(result["monthly"]["limit"], 100_000)
        self.assertEqual(len(result["receipts"]), 1)
        self.assertEqual(result["receipts"][0][1:], [3_000, None, None, "text_reserved", None])


class GuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_ingress_checks_peer_user_and_admin(self):
        with tempfile.TemporaryDirectory() as directory:
            app = create_app(Path(directory), "fixture")
            async with app.router.lifespan_context(app):
                async def is_admin(user):
                    return user == "fixture-admin"

                app.state.runtime.home.is_admin = is_admin
                self.assertEqual((await HTTP(app).request("/api/status", headers=(
                    (b"x-remote-user-id", b"fixture-admin"),
                )))[0], 403)

                ingress = HTTP(app, SUPERVISOR_PEER)
                # The Supervisor's watchdog has no user and learns only that the app answers.
                self.assertEqual(await ingress.request("/health"), (204, b""))
                self.assertEqual((await HTTP(app).request("/health"))[0], 403)
                self.assertEqual((await ingress.request("/api/status"))[0], 403)
                self.assertEqual((await ingress.request("/api/status", headers=(
                    (b"x-remote-user-id", b"fixture-guest"),
                )))[0], 403)
                self.assertEqual((await ingress.request("/api/status", headers=(
                    (b"x-remote-user-id", b"fixture-admin"),
                )))[0], 200)
                self.assertEqual((await ingress.request("/api/voice-ticket", {}, headers=(
                    (b"x-remote-user-id", b"fixture-admin"),
                    (b"x-bratan-request", b"1"),
                    (b"sec-fetch-site", b"cross-site"),
                )))[0], 403)
