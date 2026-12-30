"""Choosing an external speech model, voice or tariff, and the pause after a refused one."""

import asyncio
import json
from unittest.mock import AsyncMock, Mock, patch

import pytest
from bratan_ai.costs import Costs
from bratan_ai.external_costs import RATE_SOURCES, RateError
from bratan_ai.rates import price_row
from bratan_ai.runtime import SUPERVISOR_PEER
from bratan_ai.web import create_app
from test_app import HTTP

ADMIN = ((b"x-remote-user-id", b"fixture-admin"), (b"x-bratan-request", b"1"))


class Admin(HTTP):
    async def post(self, path, payload):
        return await self.request(path, payload, ADMIN)

    async def get(self, path):
        return await self.request(path, headers=ADMIN[:1])


def scenario(tmp_path, test, *, demo=False):
    """Run test(http, runtime) against an app whose only user is an administrator."""
    async def run():
        app = create_app(tmp_path, demo=True) if demo else create_app(tmp_path, "fixture")
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime

            async def is_admin(user):
                return user == "fixture-admin"

            runtime.home.is_admin = is_admin
            runtime.store.replace_speech_key("inworld", "fixture-inworld-" + "b" * 24)
            runtime.store.replace_speech_key("elevenlabs", "fixture-elevenlabs-" + "a" * 24)
            await test(Admin(app, SUPERVISOR_PEER) if not demo else Admin(app), runtime)

    # Prices are read only when a request asks for it, and there are none.
    unread = Mock(side_effect=RateError("Tests read no prices."))
    with (patch.dict(RATE_SOURCES, dict.fromkeys(RATE_SOURCES, unread)),
          patch.object(Costs, "run", AsyncMock())):
        asyncio.run(run())


FLASH = {"tts_provider": "inworld", "inworld_tts_model": "inworld-tts-2-flash"}
both_roles = pytest.mark.parametrize("role", ["tts_provider", "tts_fallback"])


@both_roles
def test_a_model_without_a_tariff_cannot_be_selected(tmp_path, role):
    """Dec 22, 09:09: inworld-tts-2-flash was saved without a tariff, and every reply went to
    the OpenAI fallback."""
    flash = {role: "inworld", "inworld_tts_model": "inworld-tts-2-flash"}

    async def test(http, runtime):
        check = AsyncMock(return_value=None)
        with patch("bratan_ai.speech_providers.check_inworld", check):
            status, body = await http.post("/api/settings", flash)
            assert status == 400
            assert json.loads(body)["error"] == (
                "Set a tariff for inworld-tts-2-flash in this card before selecting it.")
            check.assert_not_called()
            assert runtime.store.settings()[role] == "openai"

            runtime.store.manual_price("inworld", "tts", "inworld-tts-2-flash", 15_000_000)
            assert (await http.post("/api/settings", flash))[0] == 200
        check.assert_awaited_once_with("fixture-inworld-" + "b" * 24, "inworld-tts-2-flash", "Lev")
        assert runtime.store.settings()["inworld_tts_model"] == "inworld-tts-2-flash"

    scenario(tmp_path, test)


@pytest.mark.parametrize("read", [True, False])
def test_a_model_whose_price_is_still_to_be_read_can_be_selected(tmp_path, read):
    async def test(http, runtime):
        source = Mock(return_value=([], {})) if read else Mock(side_effect=RateError("No limit."))
        with (patch.dict(RATE_SOURCES, mistral=source), patch.object(runtime.home, "refresh"),
              patch("bratan_ai.speech_providers.MistralVoice.check", AsyncMock(return_value=None))):
            await http.post("/api/speech-key/mistral", {"key": "fixture-mistral-" + "c" * 24})
            status, body = await http.post("/api/settings", {"tts_provider": "mistral"})
        assert status == (200 if read else 400)
        if not read:
            assert json.loads(body)["error"].startswith("Set a tariff for voxtral-mini-tts-3-1")

    scenario(tmp_path, test)


def test_a_new_mistral_model_is_priced_at_once(tmp_path):
    """Its first replies do not wait for the hourly reading."""
    def read(store, now, timezone):
        return [price_row("mistral", "tts", store.settings()["mistral_tts_model"], "characters",
                          "openrouter", 14.3, "2026-12-29")], {}

    async def test(http, runtime):
        eleven, mistral = RATE_SOURCES["elevenlabs"], Mock(side_effect=read)
        runtime.store.replace_speech_key("mistral", "fixture-mistral-" + "b" * 24)
        with patch.dict(RATE_SOURCES, mistral=mistral), patch.object(runtime.home, "refresh"):
            status, body = await http.post("/api/settings", {"mistral_tts_model": "voxtral-4"})
            shown = json.loads(body)["costs"]["providers"]["mistral"]["prices"]
            assert status == 200 and [row["model"] for row in shown] == ["voxtral-4"]
            # Neither another setting nor a provider that tells every model's price is read.
            for change in ({"mistral_tts_model": "voxtral-4", "mistral_expressiveness": 2},
                           {"eleven_stt_model": "scribe_v9"}):
                assert (await http.post("/api/settings", change))[0] == 200
        assert mistral.call_count == 1 and not eleven.called

    scenario(tmp_path, test)


@pytest.mark.parametrize(("saved", "change", "check", "reason"), [
    ({"tts_provider": "inworld"}, {"inworld_voice": "Lev2"}, "check_inworld",
     "Unknown voice: Lev2 not found!"),
    ({"tts_fallback": "inworld"}, {"inworld_voice": "Lev2"}, "check_inworld",
     "Unknown voice: Lev2 not found!"),
    ({}, {"tts_fallback": "inworld"}, "check_inworld", "Inworld status 7."),
    ({}, {"stt_provider": "elevenlabs", "eleven_stt_model": "scribe_v9"}, "check_eleven",
     "The model_id 'scribe_v9' is invalid."),
], ids=["inworld_voice", "the fallback's voice", "a new fallback", "eleven_model"])
def test_a_refused_model_or_voice_is_not_saved(tmp_path, saved, change, check, reason):
    async def test(http, runtime):
        runtime.store.manual_price("inworld", "tts", "inworld-tts-2", 20_000_000)
        runtime.store.manual_price("elevenlabs", "stt", "scribe_v9", 220_000)
        runtime.store.save_settings(**saved)
        before = runtime.store.settings()
        with patch(f"bratan_ai.speech_providers.{check}", AsyncMock(return_value=reason)):
            status, body = await http.post("/api/settings", change)
        assert status == 400
        provider = "Inworld" if check == "check_inworld" else "ElevenLabs"
        assert json.loads(body)["error"] == f"{provider} refused these settings: {reason}"
        assert runtime.store.settings() == before

    scenario(tmp_path, test)


@both_roles
def test_unchanged_speech_settings_and_a_plan_change_are_not_checked(tmp_path, role):
    """Tariffs are entered for the plan in use, so a plan change is never refused."""
    async def test(http, runtime):
        runtime.store.manual_price("inworld", "tts", "inworld-tts-2", 20_000_000)
        runtime.store.save_settings(**{role: "inworld"})
        runtime.speech_health.block("inworld", "no_tariff", "Set a price.")
        with (
            patch("bratan_ai.speech_providers.check_inworld", AsyncMock()) as check,
            patch("bratan_ai.speech_providers.check_eleven", AsyncMock()) as eleven,
        ):
            assert (await http.post("/api/settings", {role: "inworld",
                                                      "inworld_native_streaming": True,
                                                      "live_pause_ms": 1800}))[0] == 200
            assert runtime.speech_health.blocked("inworld") is not None
            assert (await http.post("/api/settings", {"inworld_plan": "creator"}))[0] == 200
        check.assert_not_called()
        eleven.assert_not_called()
        assert runtime.speech_health.blocked("inworld") is None  # A new plan gets a new try.

    scenario(tmp_path, test)


def test_an_older_dashboard_may_send_the_tariff_with_its_model(tmp_path):
    async def test(http, runtime):
        with patch("bratan_ai.speech_providers.check_inworld", AsyncMock(return_value=None)):
            assert (await http.post("/api/settings",
                                    {**FLASH, "inworld_tts_rate": "15.00"}))[0] == 200
        tariff = runtime.store.speech_tariff("inworld", "tts", "inworld-tts-2-flash")
        assert tariff["source"] == "manual" and tariff["micro_usd"] == 15

    scenario(tmp_path, test)


@both_roles
def test_new_settings_keys_and_tariffs_end_a_pause(tmp_path, role):
    async def test(http, runtime):
        runtime.store.manual_price("inworld", "tts", "inworld-tts-2", 20_000_000)
        runtime.store.save_settings(**{role: "inworld"})
        health = runtime.speech_health

        health.block("inworld", "not_found", "Unknown voice: Lev2 not found!")
        status, body = await http.get("/api/status")
        assert json.loads(body)["speech_health"]["inworld"]["message"] == (
            "Unknown voice: Lev2 not found!")
        with patch("bratan_ai.speech_providers.check_inworld", AsyncMock(return_value=None)):
            assert (await http.post("/api/settings", {"inworld_voice": "Dmitry"}))[0] == 200
        assert health.blocked("inworld") is None

        health.block("inworld", "closed", "Check the API key.")
        assert (await http.post("/api/speech-key/inworld",
                                {"key": "fixture-inworld-" + "c" * 24}))[0] == 200
        assert health.blocked("inworld") is None

        health.block("inworld", "no_tariff", "Set a price.")
        assert (await http.post("/api/provider-prices/inworld", {
            "component": "tts", "model": "inworld-tts-2", "amount": "15.00"}))[0] == 200
        assert health.blocked("inworld") is None

    scenario(tmp_path, test)


def test_the_only_tariff_of_the_selected_model_cannot_be_cleared(tmp_path):
    async def test(http, runtime):
        runtime.store.manual_price("elevenlabs", "stt", "scribe_v3_live", 220_000)
        runtime.store.manual_price("elevenlabs", "stt", "scribe_v2_realtime", 280_000)
        runtime.store.save_settings(stt_provider="elevenlabs")
        clear = {"component": "stt", "clear": True}
        status, body = await http.post("/api/provider-prices/elevenlabs",
                                       {**clear, "model": "scribe_v3_live"})
        assert status == 400
        assert json.loads(body)["error"] == (
            "There is no automatic rate for scribe_v3_live yet: keep this tariff.")
        assert (await http.post("/api/provider-prices/elevenlabs",
                                {**clear, "model": "scribe_v2_realtime"}))[0] == 200
        assert runtime.store.speech_tariff("elevenlabs", "stt", "scribe_v2_realtime") is None
        # An automatic rate waits under the tariff.
        runtime.store.save_provider_prices("elevenlabs", [price_row(
            "elevenlabs", "stt", "scribe_v3_live", "seconds", "eleven_usage", 61, "2026-12-19")])
        assert (await http.post("/api/provider-prices/elevenlabs",
                                {**clear, "model": "scribe_v3_live"}))[0] == 200
        tariff = runtime.store.speech_tariff("elevenlabs", "stt", "scribe_v3_live")
        assert tariff["source"] == "eleven_usage"

    scenario(tmp_path, test)


def test_a_provider_and_its_fallback_change_places_without_a_check(tmp_path):
    """Both were in use, so both have a key, a tariff and a voice. Calls try a paused one again."""
    async def test(http, runtime):
        runtime.store.replace_speech_key("mistral", "fixture-mistral-" + "c" * 24)
        runtime.store.manual_price("mistral", "tts", "voxtral-mini-tts-3-1", 14_300_000)
        runtime.store.manual_price("inworld", "tts", "inworld-tts-2", 20_000_000)
        runtime.store.save_settings(tts_provider="mistral", tts_fallback="inworld")
        for provider in ("inworld", "mistral", "elevenlabs"):
            runtime.speech_health.block(provider, "closed", "Check the API key.")
        with (patch("bratan_ai.speech_providers.check_inworld", AsyncMock()) as inworld,
              patch("bratan_ai.speech_providers.MistralVoice.check", AsyncMock()) as mistral):
            status, body = await http.post(
                "/api/settings", {"tts_provider": "inworld", "tts_fallback": "mistral"})
        assert status == 200 and not inworld.called and not mistral.called
        assert list(json.loads(body)["speech_health"]) == ["elevenlabs"]
        # The fallback's tariff is in use too.
        status, body = await http.post("/api/provider-prices/mistral", {
            "component": "tts", "model": "voxtral-mini-tts-3-1", "clear": True})
        assert status == 400 and json.loads(body)["error"] == (
            "There is no automatic rate for voxtral-mini-tts-3-1 yet: keep this tariff.")

    scenario(tmp_path, test)


def test_voices_are_listed_by_name_with_the_homes_languages_first(tmp_path):
    voices = [{"id": code, "name": name, "languages": languages} for code, name, languages in (
        ("v1", "Zoe", ["en_us"]), ("v2", "Anna", ["de"]), ("v3", "hugo", ["en_GB"]),
        ("v4", "My voice", []), ("v5", "Timofey", ["ru"]), ("v6", "Lena", ["de", "ru"]))]

    async def test(http, runtime):
        runtime.store.save_settings(languages="ru,en-US")
        with patch("bratan_ai.speech_providers.inworld_voices", return_value=voices) as listed:
            status, body = await http.get("/api/speech-voices/inworld")
            assert status == 200
            assert [(value["id"], value["label"]) for value in json.loads(body)["values"]] == [
                ("v6", "Lena · de, ru"), ("v5", "Timofey · ru"), ("v3", "hugo · en_GB"),
                ("v1", "Zoe · en_us"), ("v4", "My voice"), ("v2", "Anna · de")]
            listed.assert_called_once_with("fixture-inworld-" + "b" * 24)
            for provider in ("elevenlabs", "openai"):
                assert (await http.get(f"/api/speech-voices/{provider}"))[0] == 404

    scenario(tmp_path, test)


def test_demo_mode_checks_no_provider(tmp_path):
    async def test(http, runtime):
        with (
            patch("bratan_ai.speech_providers.check_inworld", AsyncMock()) as check,
            patch("bratan_ai.speech_providers.inworld_voices") as listed,
        ):
            assert (await http.post("/api/settings", FLASH))[0] == 200
            status, body = await http.get("/api/speech-voices/inworld")
        check.assert_not_called()
        listed.assert_not_called()
        assert json.loads(body)["values"] == []

    scenario(tmp_path, test, demo=True)
