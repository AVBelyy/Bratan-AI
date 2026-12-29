"""A speech provider is an adapter class and its rows in the provider tables, nothing more."""

import asyncio
import json
import logging
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from bratan_ai import model_registry, settings, web_settings
from bratan_ai.errors import AppError
from bratan_ai.journal import HOUSEHOLD
from bratan_ai.model_registry import EXTERNAL, PROVIDERS, ROUTES
from bratan_ai.reminders import synthesize
from bratan_ai.runtime import SUPERVISOR_PEER
from bratan_ai.settings import SETTINGS, Setting
from bratan_ai.speech_providers import ADAPTERS, ExternalProvider
from bratan_ai.voice_session import VoiceSession
from bratan_ai.web import create_app
from test_app import HTTP
from test_speaker import DEMO_REPLY, SpeakerSocket, configure, logged, services, wait_for

APP = Path(model_registry.__file__).parent
SPEECH = ("stt", "tts")


def test_every_speech_row_has_its_adapter_and_every_adapter_its_row():
    assert set(ADAPTERS) == set(SPEECH)
    for component, adapters in ADAPTERS.items():
        route = ROUTES[component]
        assert set(adapters) == set(route["adapters"])
        assert set(adapters) == set(SETTINGS[route["selector"]].choices)
        behind = route["fallback"]
        assert {"none", *behind.get("adapters", adapters)} == set(
            SETTINGS[behind["selector"]].choices)
        for provider, adapter in adapters.items():
            assert adapter.provider == provider
            assert adapter.external is ((provider, component) in EXTERNAL)
            assert adapter.external is ("key" in PROVIDERS[provider])
            assert issubclass(adapter, ExternalProvider) is adapter.external


@pytest.mark.parametrize("name", [
    "voice_session.py", "reply_speech.py", "reminders.py", "web_settings.py", "costs.py",
    "store.py", "rates.py", "static/models.js", "static/app.js", "static/usage.js",
    "static/index.html"])
def test_nothing_but_the_adapters_and_their_rows_names_an_external_provider(name):
    text = (APP / name).read_text().lower()
    assert [provider for provider, _ in EXTERNAL if provider in text] == []


@pytest.mark.parametrize("name", ["reply_speech.py", "reminders.py"])
def test_what_says_replies_and_reminders_names_no_provider_at_all(name):
    assert "openai" not in (APP / name).read_text().lower()


class Recognition(ExternalProvider):
    """What a call needs to hear requests with a provider: a live stream, replay() of a whole
    request, and how long a request may take."""

    provider = "acme"
    made: list

    def __init__(self, app, settings):
        super().__init__(app, settings, "stt")

    def stream(self, mark):
        self.made.append(Stream(mark))
        return self.made[-1]

    async def replay(self, audio, mark, *, bounded):
        return "Выключи свет"

    @staticmethod
    def timeout(backlog_seconds, *, connecting=False):
        return 1

    async def check(self):
        return "no such model" if self.model == "acme-9" else None


class Stream:
    failure = connect_failure = None
    available = False
    requests = 0

    def __init__(self, mark):
        self.mark = mark

    async def open(self):
        self.available = True

    async def begin(self):
        self.requests += 1

    async def append(self, pcm):
        pass

    def commit_timeout(self):
        return 1

    async def commit(self, *, bounded):
        return "Включи свет"

    def settle(self):
        pass

    async def close(self):
        pass


class Voice(ExternalProvider):
    """What a call and a reminder need to say something with a provider."""

    provider, strategy = "acme", "whole"
    native = literal = False
    open_limit = 1
    said: list
    broken = False

    def __init__(self, app, settings):
        super().__init__(app, settings, "tts")

    def stream(self, mark, *, connect_timeout=None):
        return self

    async def open(self):
        if self.broken:
            raise OSError("unreachable")

    async def speak(self, script, emit):
        self.said.append(str(script))
        await emit(b"ac" * len(script))

    async def finish(self):
        pass

    async def close(self):
        pass

    async def say(self, text, emit):
        await self.open()
        await self.speak(text, emit)

    async def check(self):
        return None

    @staticmethod
    def voices(key):
        return [{"id": "one", "name": "One", "languages": ["ru"]}]


@pytest.fixture
def acme(monkeypatch):
    """A provider of both speech components: its two classes, and its rows in the tables."""
    monkeypatch.setitem(PROVIDERS, "acme", {
        "label": "Acme", "key": "an Acme API key", "use": "Speech both ways.",
        "pricing_url": "https://acme.example/pricing"})
    monkeypatch.setitem(SETTINGS, "acme_model", Setting("model", "acme-1", "Enter an Acme model."))
    monkeypatch.setattr(web_settings, "CHECKED", settings.CHECKED | {"acme_model"})
    monkeypatch.setattr(Recognition, "made", [], raising=False)
    monkeypatch.setattr(Voice, "said", [], raising=False)
    for component, adapter, meter in (("stt", Recognition, "seconds"),
                                      ("tts", Voice, "characters")):
        row = {"model": "acme_model", "meters": [meter]}
        monkeypatch.setitem(ROUTES[component]["adapters"], "acme", row)
        monkeypatch.setitem(EXTERNAL, ("acme", component), row)
        monkeypatch.setitem(ADAPTERS[component], "acme", adapter)
    for selector in ("stt_provider", "tts_provider", "tts_fallback"):
        monkeypatch.setitem(SETTINGS, selector, replace(
            SETTINGS[selector], choices=(*SETTINGS[selector].choices, "acme")))


def chosen(runtime, voice="acme", behind="openai"):
    runtime.store.replace_speech_key("acme", "fixture-acme-" + "c" * 24)
    runtime.store.manual_price("acme", "stt", "acme-1", 300_000)
    runtime.store.manual_price("acme", "tts", "acme-1", 9_000_000)
    configure(runtime, save_household_voice=1, stt_provider="acme", tts_provider=voice,
              tts_fallback=behind)


@pytest.mark.parametrize(("voice", "behind", "broken"), [
    ("acme", "openai", False), ("acme", "openai", True), ("openai", "acme", True)])
def test_a_new_provider_hears_a_call_and_says_its_replies(
        tmp_path, acme, caplog, voice, behind, broken):
    async def lost(emit):
        raise OSError("lost")

    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            chosen(runtime, voice, behind)
            socket = SpeakerSocket()
            session = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
            _, Speech, _, openai = services([], speak_error=lost if voice == "openai" else None)
            with (
                patch.object(Voice, "broken", broken and voice == "acme"),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                call = asyncio.create_task(session.run())
                await socket.event("ready")
                await wait_for(lambda: Recognition.made and Recognition.made[0].available)
                socket.speak()
                assert (await socket.event("input"))["text"] == "Включи свет"
                await socket.event("audio_end")
                socket.put(command="stop")
                await call
            assert socket.audio
            said = {"acme": Voice.said, "openai": openai}
            assert " ".join(said[behind if broken else voice]) == DEMO_REPLY

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    said_by = ({"tts_provider": "acme", "tts_model": "acme-1", "tts_strategy": "whole"}
               if (behind if broken else voice) == "acme"
               else {"tts_provider": "openai", "tts_strategy": "openai"})
    assert logged(caplog, "turn_summary", stt_provider="acme", stt_model="acme-1", **said_by)


@pytest.mark.parametrize("fallback", [True, False])
def test_a_new_provider_says_reminders(tmp_path, acme, fallback):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            chosen(runtime)
            runtime.store.save_settings(tts_fallback="openai" if fallback else "none")

            async def openai(store, key, text, emit, voice, *, model, max_seconds):
                await emit(b"openai")

            with (patch("bratan_ai.speech_providers.stream_reply", openai),
                  patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"})):
                assert await synthesize(runtime, "Пора") == b"ac" * 4
                with patch.object(Voice, "broken", True):
                    if fallback:
                        assert await synthesize(runtime, "Пора") == b"openai"
                    else:
                        with pytest.raises(OSError):
                            await synthesize(runtime, "Пора")

    asyncio.run(scenario())


def test_settings_choose_check_price_and_describe_a_new_provider(tmp_path, acme):
    async def scenario():
        app = create_app(tmp_path, "fixture")
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime

            async def is_admin(user):
                return user == "fixture-admin"

            runtime.home.is_admin = is_admin
            http = HTTP(app, SUPERVISOR_PEER)
            headers = ((b"x-remote-user-id", b"fixture-admin"), (b"x-bratan-request", b"1"))

            async def post(path, payload):
                status, body = await http.request(path, payload, headers)
                return status, json.loads(body)

            choose = {"stt_provider": "acme", "acme_model": "acme-9"}
            for choice in (choose, {"tts_fallback": "acme"}):
                assert (await post("/api/settings", choice))[1]["error"] == (
                    "Add the acme API key before selecting this provider.")
            assert await post("/api/speech-key/acme", {"key": "fixture-acme-" + "c" * 24}) == (
                200, {"has_key": True})
            assert (await post("/api/settings", choose))[1]["error"] == (
                "Set a tariff for acme-9 in this card before selecting it.")
            for model in ("acme-1", "acme-9"):
                assert (await post("/api/provider-prices/acme", {
                    "component": "stt", "model": model, "amount": "0.30"}))[0] == 200
            assert runtime.store.speech_tariff("acme", "stt", "acme-1")["micro_usd"] == (
                pytest.approx(300_000 / 3600))
            assert (await post("/api/provider-prices/acme", {
                "component": "stt", "model": "acme-1", "amount": "free"}))[1]["error"] == (
                "Enter the Acme USD per audio hour.")
            assert (await post("/api/provider-prices/acme", {
                "component": "stt", "model": "acme-1", "clear": True}))[1]["error"] == (
                "Acme needs an explicit model tariff.")
            assert (await post("/api/settings", choose))[1]["error"] == (
                "Acme refused these settings: no such model")
            status, body = await post("/api/settings", {**choose, "acme_model": "acme-1"})
            assert status == 200 and body["settings"]["stt_provider"] == "acme"
            described = body["model_registry"]
            assert described["providers"]["acme"]["synced"] is False
            assert described["routes"]["stt"]["adapters"]["acme"]["fields"][0]["key"] == (
                "acme_model")
            status, body = await http.request("/api/speech-voices/acme", headers=headers[:1])
            assert json.loads(body)["values"] == [{"id": "one", "label": "One · ru"}]

    asyncio.run(scenario())


def test_an_unreadable_key_leaves_the_provider_to_its_fallback(tmp_path, acme):
    """The credential is read when a call or a reminder begins: neither may fail for it."""
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            chosen(runtime)
            with patch.object(runtime.store, "speech_key", side_effect=AppError("unreadable")):
                assert Voice(runtime, runtime.store.settings()).key == ""

    asyncio.run(scenario())
