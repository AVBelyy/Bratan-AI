"""Regression tests for installation data, restart recovery and voice admission."""

import asyncio
import json
import tempfile
import tomllib
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from bratan_ai.errors import AppError
from bratan_ai.home import HomeAssistant
from bratan_ai.inventory import Inventory
from bratan_ai.journal import HOUSEHOLD, Journal
from bratan_ai.knowledge import Knowledge
from bratan_ai.satellite import SUBPROTOCOL, Satellites
from bratan_ai.store import Store
from bratan_ai.web import create_app
from test_app import HTTP


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory)
        self.store = Store(self.path)

    async def test_startup_inventory_and_ui_edits_survive_restart(self):
        app = create_app(self.path, demo=True)
        async with app.router.lifespan_context(app):
            client = HTTP(app)
            status, raw = await client.request("/api/inventory")
            self.assertEqual(status, 200)
            self.assertEqual(len(json.loads(raw)["discovered"]), 2)
            self.assertEqual((await client.post("/api/inventory", {
                "identity": "demo-1", "label": "Lab thermometer", "area": "Lab",
                "note": "Use when asked for ambient temperature.",
            }))[0], 204)
        app = create_app(self.path, demo=True)
        async with app.router.lifespan_context(app):
            _, raw = await HTTP(app).request("/api/inventory")
            self.assertEqual(json.loads(raw)["overrides"][0]["area"], "Lab")
        snapshot = self.path / "inventory.toml"
        self.assertEqual(snapshot.stat().st_mode & 0o777, 0o600)
        data = tomllib.loads(snapshot.read_text())
        self.assertEqual(data["discovered_count"], 2)
        self.assertNotIn("state", data["discovered"][0])

    async def test_registry_refresh_moves_renames_and_removes_entities(self):
        inventory = Inventory(self.store)
        home = HomeAssistant("fixture", inventory)
        original = "sensor.example_temperature"
        replacement = ".".join(("sensor", "example_renamed"))
        states = [{"entity_id": original, "state": "20",
                   "attributes": {"friendly_name": "Fixture"}}]
        registry = [{"entity_id": original, "id": "entity-id", "device_id": "device-id"}]
        devices = [{"id": "device-id", "area_id": "first"}]
        areas = [{"area_id": "first", "name": "First"}, {"area_id": "second", "name": "Second"}]

        @asynccontextmanager
        async def socket():
            yield None

        async def call(_, number, __, **___):
            return [states, registry, devices, areas, {}, {"time_zone": "UTC"}, {}][number - 1]

        home.socket, home.call = socket, call
        await home.refresh()
        inventory.set_override("entity-id", {"label": "Preferred reading"})
        states[0]["entity_id"] = registry[0]["entity_id"] = replacement
        devices[0]["area_id"] = "second"
        await home.refresh(force=True)
        view = inventory.view()
        self.assertEqual(view["discovered"][0]["area"], "Second")
        self.assertEqual(view["discovered"][0]["entity_id"], replacement)
        self.assertEqual((await home.catalog())[0].name, "Preferred reading")
        states.clear()
        registry.clear()
        await home.refresh(force=True)
        self.assertFalse(inventory.view()["discovered"])
        self.assertEqual(inventory.overrides()["entity-id"]["label"], "Preferred reading")
        home.apply_state_event({"entity_id": original, "new_state": {
            "entity_id": original, "state": "19", "last_updated": "a", "attributes": {},
        }})
        self.assertIsNotNone(home._inventory_write)
        home._inventory_write.cancel()
        home.publish_inventory()
        self.assertEqual(inventory.view()["discovered"][0]["entity_id"], original)
        self.assertNotIn("state", tomllib.loads(
            (self.path / "inventory.toml").read_text()
        )["discovered"][0])
        home.stop()

    async def test_threads_survive_restart_and_private_context_stays_scoped(self):
        app = create_app(self.path, demo=True)
        async with app.router.lifespan_context(app):
            client = HTTP(app)
            _, body = await client.post("/api/threads", {})
            identifier = json.loads(body)["id"]
            body = {"thread_id": identifier, "text": "What is the temperature?",
                    "request_id": "first"}
            status, response = await client.post("/api/chat", body)
            self.assertEqual(status, 200)
            self.assertIn("22.5 °C", response.decode())
            events = [json.loads(line) for line in response.splitlines()]
            timestamps = [event for event in events if "response_sent_at" in event]
            self.assertEqual(len(timestamps), 1)
            first_delta = next(event for event in events if event["type"] == "delta")
            self.assertEqual(timestamps[0], first_delta)
            self.assertLess(timestamps[0]["created"], timestamps[0]["response_sent_at"])
            _, duplicate = await client.post("/api/chat", body)
            self.assertEqual(json.loads(duplicate)["type"], "error")
            room = app.state.runtime.journal.create(HOUSEHOLD)
            self.assertNotEqual(room["id"], identifier)
        app = create_app(self.path, demo=True)
        async with app.router.lifespan_context(app):
            status, body = await HTTP(app).request("/api/threads/" + identifier)
            self.assertEqual(status, 200)
            turn, = json.loads(body)["turns"]
            self.assertEqual(turn["created"], timestamps[0]["created"])
            self.assertEqual(turn["response_sent_at"], timestamps[0]["response_sent_at"])
            journal = app.state.runtime.journal
            with self.assertRaises(AppError):
                journal.page(identifier, HOUSEHOLD)
            self.assertEqual([row["id"] for row in journal.list(HOUSEHOLD)], [room["id"]])

    async def test_memory_is_shared_across_text_live_and_speakers(self):
        knowledge = Knowledge(self.store)
        personal = knowledge.save("I prefer concise replies.", "reader", "requested")
        knowledge.save(
            "Office temperature comes from the wall thermometer.", HOUSEHOLD, "requested")
        context = knowledge.for_turn("office temperature", "reader")
        self.assertEqual(len(context["memories"]), 2)
        self.assertEqual(knowledge.for_turn("office temperature", HOUSEHOLD), context)
        self.assertEqual(knowledge.for_turn("anything", "other"), context)
        memories = knowledge.for_turn("What time is it?", "reader")["memories"]
        self.assertIn("I prefer concise replies.", [m["text"] for m in memories])
        knowledge.update(personal, "reader", "edit", "I prefer replies in Spanish.")
        self.assertTrue(knowledge.for_turn("hello", "reader")["memories"])
        knowledge.update(personal, "other", "forget")
        self.assertEqual(len(knowledge.for_turn("hello", HOUSEHOLD)["memories"]), 1)

    async def test_satellite_election_is_household_wide_and_tokens_are_revocable(self):
        satellites = Satellites(self.store, enabled=True)
        one, two = satellites.pair("First speaker"), satellites.pair("Second speaker")
        self.assertEqual(satellites.authenticate("Bearer " + one["token"])["id"], one["id"])
        self.assertNotIn(one["token"].encode(), self.store.path.read_bytes())
        results = await asyncio.gather(
            satellites.elect(one["id"], 600), satellites.elect(two["id"], 900))
        self.assertEqual(results, [False, True])
        with self.assertLogs("uvicorn.error.voice", "INFO") as logs:
            self.assertFalse(await satellites.elect(one["id"], 1000))
        # A late wake says how long the winner's call has run: an echo comes within moments.
        self.assertRegex(logs.output[0], r"reason=voice_active active_ms=\d+$")
        await satellites.revoke(two["id"])
        self.assertIsNone(satellites.authenticate("Bearer " + two["token"]))

    async def test_each_ha_speaker_has_its_own_token_and_first_arrival_breaks_ties(self):
        satellites = Satellites(self.store, enabled=True)
        first, second = sorted(
            [satellites.pair(name, speaker_entity=f"assist_satellite.{name}")
             for name in ("bedroom", "study")],
            key=lambda pairing: pairing["id"], reverse=True,
        )
        first_entity = satellites.authenticate("Bearer " + first["token"])["speaker_entity"]
        second_entity = satellites.authenticate("Bearer " + second["token"])["speaker_entity"]
        with self.assertRaises(AppError):
            satellites.pair("Duplicate", speaker_entity=first_entity)

        def sock(pairing, entity):
            return SimpleNamespace(
                request=SimpleNamespace(path="/audio", headers={
                    "Authorization": "Bearer " + pairing["token"],
                }),
                subprotocol=SUBPROTOCOL,
                recv=AsyncMock(return_value=json.dumps({
                    "type": "wake", "confidence": 500, "speaker_entity": entity,
                })),
                close=AsyncMock(), send=AsyncMock(),
            )

        app = SimpleNamespace(voice_slot=asyncio.Lock())
        mismatch = sock(first, second_entity)
        await satellites.handle(mismatch, app)
        self.assertEqual(mismatch.close.await_args.kwargs["code"], 1008)
        first_socket, second_socket = sock(first, first_entity), sock(second, second_entity)
        with (
            patch("bratan_ai.satellite.VoiceSession") as voice,
            self.assertLogs("uvicorn.error.voice", "INFO") as logs,
        ):
            voice.return_value.run = AsyncMock()
            winner = asyncio.create_task(satellites.handle(first_socket, app))
            await asyncio.sleep(0)
            await asyncio.gather(winner, satellites.handle(second_socket, app))
            voice.assert_called_once()
            self.assertIs(voice.call_args.args[0].socket, first_socket)
            self.assertEqual(voice.call_args.kwargs["speaker_entity"], first_entity)
            self.assertEqual(voice.call_args.args[2], HOUSEHOLD)
        self.assertEqual(json.loads(second_socket.send.await_args.args[0])["type"], "skip")
        [election] = [line for line in logs.output if "speaker election" in line]
        self.assertIn("reason=first_arrival", election)
        self.assertGreaterEqual(int(election.split("decided_ms=")[1].split()[0]), 220)

    async def test_dashboard_pairs_only_a_discovered_ha_speaker(self):
        app = create_app(self.path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            runtime.satellites.enabled = True
            speaker = {"entity_id": "assist_satellite.bedroom", "name": "Voice PE",
                       "room": "Bedroom"}
            runtime.home.voice_speakers = AsyncMock(return_value=[speaker])
            client = HTTP(app)
            status, body = await client.request("/api/satellites")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["speakers"], [speaker])
            self.assertEqual((await client.post("/api/satellites", {
                "speaker_entity": "assist_satellite.unknown",
            }))[0], 404)
            choice = {"speaker_entity": speaker["entity_id"]}
            status, body = await client.post("/api/satellites", choice)
            self.assertEqual(status, 201)
            created = json.loads(body)
            status, listed = await client.request("/api/satellites")
            self.assertEqual(status, 200)
            self.assertNotIn(created["token"].encode(), listed)
            self.assertEqual(json.loads(listed)["paired"][0]["speaker_entity"],
                             choice["speaker_entity"])
            self.assertEqual((await client.post("/api/satellites", choice))[0], 409)
            revoked = await client.post("/api/satellites", {"revoke": created["id"]})
            self.assertEqual(revoked[0], 204)

    async def test_removed_manual_camera_endpoint_cannot_capture_frames(self):
        app = create_app(self.path, token="supervisor")
        from bratan_ai.web import SUPERVISOR_PEER

        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            runtime.home.is_admin = AsyncMock(return_value=True)
            runtime.home.snapshot = AsyncMock()
            request = HTTP(app, SUPERVISOR_PEER)
            headers = ((b"x-bratan-request", b"1"), (b"x-remote-user-id", b"fixture-admin"))
            status, _ = await request.request("/api/camera", {
                "identity": "camera-id", "question": "Describe the frame",
            }, headers)
            self.assertEqual(status, 404)
            runtime.home.snapshot.assert_not_awaited()

    async def test_review_interrupted_during_dispatch_cannot_replay(self):
        from bratan_ai.assistant import Proposal
        from bratan_ai.entities import Entity

        journal = Journal(self.store)
        entity = Entity("light.example_lamp", "fixture", "Fixture", "off")
        approval = journal.add_review(Proposal(entity, "on", "admin", 0), None)["id"]
        journal.claim_review(approval, "admin", True)
        reopened = Journal(self.store)
        with self.assertRaises(AppError):
            reopened.claim_review(approval, "admin", True)


def test_vault_encrypts_authenticates_and_migrates(tmp_path):
    import pytest

    pytest.importorskip("cryptography")
    original = "sk-" + "fixture" * 6
    (tmp_path / "openai.key").write_text(original)  # How the first releases kept it.
    store = Store(tmp_path)
    assert store.read_key() == original
    assert not (tmp_path / "openai.key").exists()
    assert original.encode() not in store.vault.envelope.read_bytes()
    assert store.vault.master.stat().st_mode & 0o777 == 0o600
    assert store.vault.envelope.stat().st_mode & 0o777 == 0o600
    assert Store(tmp_path).read_key() == original
    tampered = bytearray(store.vault.envelope.read_bytes())
    tampered[-1] ^= 1
    store.vault.envelope.write_bytes(tampered)
    with pytest.raises(AppError):
        store.read_key()
    store.clear_key()
    assert store.read_key() == ""
