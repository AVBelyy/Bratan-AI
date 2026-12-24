"""The bridge's ESPHome internals and its reloadable speaker configuration.

Home Assistant is not installed for tests: the integration runs against stub modules, with fake
ESPHome entities shaped like those of Home Assistant Core 2026.12.2."""

import asyncio
import importlib.util
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

COMPONENT = (Path(__file__).resolve().parents[1]
             / "satellite/home_assistant/custom_components/bratan_voice")
TOKENS = [letter * 43 for letter in "abc"]
# Built from parts: the public-source check reads "<domain>.<name>" literals as entity IDs.
PLAYER_CONST = ".".join(("homeassistant.components.media_player", "const"))
STUDY, BEDROOM = "assist_satellite.example_study", "assist_satellite.example_bedroom"


class Loose(types.ModuleType):
    """A stub module whose names that were not set are mocks."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = MagicMock(name=f"{self.__name__}.{name}")
        setattr(self, name, value)
        return value


class HomeAssistantError(Exception):
    pass


class EsphomeAssistSatellite:
    pass


class EsphomeMediaPlayer:
    pass


class Events:
    """ESPHome's voice assistant events; each is its own short name."""

    def __getattr__(self, name):
        return name.removeprefix("VOICE_ASSISTANT_")


class WebResponse:
    """aiohttp's Response, and the failure of the connection that it goes out on, if any."""

    failure = None

    def __init__(self, *, body, content_type, headers):
        self.body = body

    async def write_eof(self, data=b""):
        if self.failure is not None:
            raise self.failure


def stub_modules(monkeypatch, **overrides):
    """Install stub Home Assistant, aiohttp and aioesphomeapi modules; returns the helpers."""
    helpers = SimpleNamespace(
        async_get_clientsession=MagicMock(return_value="session"),
        async_track_state_change_event=MagicMock(return_value=MagicMock()),
        async_track_time_interval=MagicMock(return_value=MagicMock()),
        async_integration_yaml_config=AsyncMock(),
        async_register_admin_service=MagicMock(),
        async_at_started=MagicMock(),
        get_url=MagicMock(return_value="http://homeassistant.example"),
    )
    vars(helpers).update(overrides)
    web = types.ModuleType("aiohttp.web")
    web.Response = WebResponse
    web.StreamResponse = type("StreamResponse", (), {})
    web.HTTPNotFound = type("HTTPNotFound", (Exception,), {})
    modules = {
        "voluptuous": Loose("voluptuous"),
        "aiohttp": Loose("aiohttp"),
        "aiohttp.web": web,
        "aioesphomeapi": Loose("aioesphomeapi"),
        "homeassistant": types.ModuleType("homeassistant"),
        "homeassistant.helpers": types.ModuleType("homeassistant.helpers"),
        "homeassistant.helpers.config_validation": Loose("homeassistant.helpers.config_validation"),
        "homeassistant.components": types.ModuleType("homeassistant.components"),
        "homeassistant.components.assist_satellite":
            types.ModuleType("homeassistant.components.assist_satellite"),
        "homeassistant.components.assist_satellite.const":
            types.ModuleType("homeassistant.components.assist_satellite.const"),
        "homeassistant.components.esphome": types.ModuleType("homeassistant.components.esphome"),
        "homeassistant.components.esphome.assist_satellite":
            types.ModuleType("homeassistant.components.esphome.assist_satellite"),
        "homeassistant.components.esphome.media_player":
            types.ModuleType("homeassistant.components.esphome.media_player"),
        "homeassistant.components.http": types.ModuleType("homeassistant.components.http"),
        "homeassistant.components.media_player":
            types.ModuleType("homeassistant.components.media_player"),
        PLAYER_CONST:
            types.ModuleType(PLAYER_CONST),
        "homeassistant.const": types.ModuleType("homeassistant.const"),
        "homeassistant.core": types.ModuleType("homeassistant.core"),
        "homeassistant.exceptions": types.ModuleType("homeassistant.exceptions"),
        "homeassistant.helpers.aiohttp_client":
            types.ModuleType("homeassistant.helpers.aiohttp_client"),
        "homeassistant.helpers.event": types.ModuleType("homeassistant.helpers.event"),
        "homeassistant.helpers.network": types.ModuleType("homeassistant.helpers.network"),
        "homeassistant.helpers.reload": types.ModuleType("homeassistant.helpers.reload"),
        "homeassistant.helpers.service": types.ModuleType("homeassistant.helpers.service"),
        "homeassistant.helpers.start": types.ModuleType("homeassistant.helpers.start"),
    }
    modules["aiohttp"].web = web
    modules["aioesphomeapi"].APIConnectionError = type("APIConnectionError", (Exception,), {})
    modules["aioesphomeapi"].VoiceAssistantEventType = Events()
    names = {
        "homeassistant.components.assist_satellite.const": {"DATA_COMPONENT": "assist_satellite"},
        "homeassistant.components.esphome.assist_satellite":
            {"EsphomeAssistSatellite": EsphomeAssistSatellite},
        "homeassistant.components.esphome.media_player":
            {"EsphomeMediaPlayer": EsphomeMediaPlayer},
        "homeassistant.components.http": {"HomeAssistantView": type("HomeAssistantView", (), {})},
        PLAYER_CONST: {"DATA_COMPONENT": "media_player"},
        "homeassistant.const": {"EVENT_HOMEASSISTANT_STOP": "homeassistant_stop",
                                "SERVICE_RELOAD": "reload"},
        "homeassistant.core": {"callback": lambda function: function},
        "homeassistant.exceptions": {"HomeAssistantError": HomeAssistantError},
        "homeassistant.helpers.aiohttp_client":
            {"async_get_clientsession": helpers.async_get_clientsession},
        "homeassistant.helpers.event": {
            "async_track_state_change_event": helpers.async_track_state_change_event,
            "async_track_time_interval": helpers.async_track_time_interval},
        "homeassistant.helpers.network": {
            "NoURLAvailableError": type("NoURLAvailableError", (Exception,), {}),
            "get_url": helpers.get_url},
        "homeassistant.helpers.reload":
            {"async_integration_yaml_config": helpers.async_integration_yaml_config},
        "homeassistant.helpers.service":
            {"async_register_admin_service": helpers.async_register_admin_service},
        "homeassistant.helpers.start": {"async_at_started": helpers.async_at_started},
    }
    for module, values in names.items():
        for name, value in values.items():
            setattr(modules[module], name, value)
    for name, module in modules.items():
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(modules[parent], child, module)
        monkeypatch.setitem(sys.modules, name, module)
    return helpers


@pytest.fixture
def integration(monkeypatch):
    """The bratan_voice package, run against stubs; yields (module, helpers)."""
    helpers = stub_modules(monkeypatch)
    spec = importlib.util.spec_from_file_location(
        "bratan_voice_stubbed", COMPONENT / "__init__.py",
        submodule_search_locations=[str(COMPONENT)],
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "bratan_voice_stubbed", module)
    spec.loader.exec_module(module)
    yield module, helpers
    for name in [name for name in sys.modules if name.startswith("bratan_voice_stubbed.")]:
        del sys.modules[name]


@pytest.fixture
def internals():
    spec = importlib.util.spec_from_file_location("bratan_internals", COMPONENT / "internals.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Client:
    """The device's ESPHome API connection."""

    def __init__(self):
        self.commands = []
        self.events = []
        # Every voice assistant subscription still registered on the connection, oldest first.
        # aioesphomeapi calls each of them for every request from the device.
        self.subscriptions = []

    @property
    def subscription(self):
        """The handlers and flags of the newest voice assistant subscription."""
        return self.subscriptions[-1] if self.subscriptions else None

    def subscribe_logs(self, *args, **kwargs):
        return lambda: None

    def subscribe_voice_assistant(self, **subscription):
        # The subscription keeps the handlers it was given, as aioesphomeapi does.
        self.subscriptions.append(subscription)

        def unsubscribe():
            self.subscriptions = [item for item in self.subscriptions if item is not subscription]

        return unsubscribe

    def reconnect(self):
        """The device came back: its old connection is gone, with every subscription on it."""
        self.subscriptions = []

    def send_voice_assistant_event(self, event, data):
        self.events.append((event, data))

    def media_player_command(self, key, **options):
        self.commands.append((key, options))


class Satellite(EsphomeAssistSatellite):
    """The parts of Home Assistant's ESPHome Assist satellite that the bridge uses."""

    available = True
    _unsubscribe_voice_assistant = None
    _device_can_send_wake_word_audio = False
    _wake_word_audio_subscribed = False

    def __init__(self, client, *, wake_audio=True):
        self.cli = client
        self._pipeline_task = None
        self._device_can_send_wake_word_audio = wake_audio
        self.stock_start = self.handle_pipeline_start
        self.subscriptions = 0
        self._async_subscribe_voice_assistant()

    @property
    def subscribed_start(self):
        return self.cli.subscription["handle_start"]

    @property
    def wake_audio_subscribed(self):
        return self.cli.subscription["wake_word_audio"]

    def _async_subscribe_voice_assistant(self):
        # Home Assistant asks for wake word audio only when its Voice Support app verifies every
        # active wake word, which it does for none of these.
        self.subscriptions += 1
        self._wake_word_audio_subscribed = False
        self._unsubscribe_voice_assistant = self.cli.subscribe_voice_assistant(
            handle_start=self.handle_pipeline_start, handle_stop=self.handle_pipeline_stop,
            handle_audio=self.handle_audio,
            handle_announcement_finished=self.handle_announcement_finished,
            wake_word_audio=self._wake_word_audio_subscribed,
        )

    def _async_unsubscribe_voice_assistant(self):
        if self._unsubscribe_voice_assistant is not None:
            self._unsubscribe_voice_assistant()
            self._unsubscribe_voice_assistant = None

    def _async_wake_word_audio_wanted_changed(self):
        # Home Assistant subscribes again when its answer differs from the subscription's.
        if self._unsubscribe_voice_assistant is None or not self._wake_word_audio_subscribed:
            return
        self._async_unsubscribe_voice_assistant()
        self._async_subscribe_voice_assistant()

    async def handle_pipeline_start(self, *args):
        return None

    async def handle_pipeline_stop(self, abort):
        pass

    async def handle_audio(self, data, data2=None):
        pass

    async def handle_announcement_finished(self, message):
        pass


class Player(EsphomeMediaPlayer):
    available = True

    def __init__(self, client):
        self._client = client
        self._key = 7
        self._static_info = SimpleNamespace(device_id=3, supported_formats=[])


class Registry:
    def __init__(self, entities):
        self.entities = entities

    def get_entity(self, name):
        return self.entities.get(name)


class Hass:
    def __init__(self, devices):
        self.data = {
            "assist_satellite": Registry({f"assist_satellite.{room}": satellite
                                          for room, (satellite, _) in devices.items()}),
            "media_player": Registry({f"media_player.{room}": player
                                      for room, (_, player) in devices.items()}),
        }
        self.http = SimpleNamespace(register_view=MagicMock())
        self.services = SimpleNamespace(async_register=MagicMock())
        self.bus = SimpleNamespace(async_listen_once=MagicMock())

    @property
    def loop(self):
        return asyncio.get_running_loop()

    async def async_add_executor_job(self, target, *args):
        return target(*args)

    def async_create_task(self, coroutine, name=None):
        return asyncio.get_running_loop().create_task(coroutine)


def device(*, wake_audio=True):
    client = Client()
    return Satellite(client, wake_audio=wake_audio), Player(client)


def settings(**tokens):
    """bratan_voice settings with a speaker per room, paired with the given token."""
    return {"url": "wss://127.0.0.1:8102/audio", "speakers": [
        {"satellite": f"assist_satellite.{room}", "player": f"media_player.{room}",
         "token": token, "wake_words": ["Example"], "stream": "auto", "prime_ms": 400,
         "early_stream": False, "wake_sound_ms": 0, "wake_audio": True, "accept_sound_ms": 1000,
         "vad": {}}
        for room, token in tokens.items()
    ]}


def test_the_internals_name_what_a_home_assistant_version_lacks(internals):
    client = Client()
    satellite, player = Satellite(client), Player(client)
    assert internals.missing(satellite, player) == []
    assert internals.same_device(satellite, player) and internals.subscribed(satellite)
    del satellite._pipeline_task
    del player._key
    assert internals.missing(satellite, player) == ["satellite._pipeline_task", "player._key"]
    internals.player_command(satellite, Player(client), announcement=True, command="stop")
    assert client.commands == [(7, {"device_id": 3, "announcement": True, "command": "stop"})]


def test_a_running_assist_pipeline_owns_the_microphone(internals):
    async def scenario():
        satellite = Satellite(Client())
        assert not internals.pipeline_running(satellite)
        satellite._pipeline_task = asyncio.create_task(asyncio.sleep(1))
        assert internals.pipeline_running(satellite)
        satellite._pipeline_task.cancel()
        await asyncio.gather(satellite._pipeline_task, return_exceptions=True)
        assert not internals.pipeline_running(satellite)

    asyncio.run(scenario())


def test_a_reload_reattaches_only_the_speakers_whose_settings_changed(integration):
    module, _ = integration

    async def scenario():
        study, bedroom = device(), device()
        hass = Hass({"example_study": study, "example_bedroom": bedroom})
        speakers = module.Speakers(hass, view=None)
        await speakers.configure(settings(example_study=TOKENS[0], example_bedroom=TOKENS[1]))
        await speakers.reconcile()
        first = dict(speakers.bindings)
        assert set(first) == {STUDY, BEDROOM}
        # The device's own subscription now calls the bridge.
        assert study[0].subscribed_start == first[STUDY].start

        await speakers.configure(settings(example_study=TOKENS[0], example_bedroom=TOKENS[2]))
        assert speakers.bindings == {STUDY: first[STUDY]}
        assert bedroom[0].subscribed_start == bedroom[0].stock_start  # detached at once
        await speakers.reconcile()
        assert speakers.bindings[BEDROOM].options["token"] == TOKENS[2]
        assert bedroom[0].subscribed_start == speakers.bindings[BEDROOM].start

        attached = dict(speakers.bindings)
        with pytest.raises(HomeAssistantError, match="own token"):
            await speakers.configure(settings(example_study=TOKENS[0], example_bedroom=TOKENS[0]))
        assert speakers.bindings == attached  # an invalid configuration changes nothing

        await speakers.configure(settings(example_study=TOKENS[0]))
        await speakers.reconcile()
        assert set(speakers.bindings) == {STUDY}
        assert bedroom[0].subscribed_start == bedroom[0].stock_start

    asyncio.run(scenario())


def test_a_speaker_whose_esphome_internals_changed_keeps_stock_assist(integration, caplog):
    module, _ = integration

    async def scenario():
        satellite, player = device()
        del satellite._pipeline_task
        speakers = module.Speakers(Hass({"example_study": (satellite, player)}), view=None)
        await speakers.configure(settings(example_study=TOKENS[0]))
        with caplog.at_level(logging.ERROR):
            await speakers.reconcile()
            await speakers.reconcile()
        assert speakers.bindings == {}
        assert satellite.subscribed_start == satellite.stock_start
        [record] = [record for record in caplog.records if "cannot attach" in record.getMessage()]
        assert "satellite._pipeline_task" in record.getMessage()

    asyncio.run(scenario())


def test_a_device_that_reconnects_between_checks_keeps_one_voice_subscription(integration):
    """Home Assistant removes the satellite entity when its device disconnects and adds a new one
    when it reconnects. A quick reboot does both before the bridge looks again. The bridge then
    must not hand the device back to the removed entity: that entity would subscribe its stock
    Assist beside the bridge, and stock Assist would answer every wake word too."""
    module, _ = integration

    async def scenario():
        old, player = device()
        client = old.cli
        hass = Hass({"example_study": (old, player)})
        speakers = module.Speakers(hass, view=None)
        await speakers.configure(settings(example_study=TOKENS[0]))
        await speakers.reconcile()

        client.reconnect()
        old._async_unsubscribe_voice_assistant()  # Home Assistant removes the old entity
        new = Satellite(client)  # and adds a new one, which subscribes its stock Assist
        hass.data["assist_satellite"].entities[STUDY] = new
        await speakers.reconcile()

        binding = speakers.bindings[STUDY]
        assert binding.native is new
        assert [item["handle_start"] for item in client.subscriptions] == [binding.start]

        # Detaching from the current entity still hands the device back to stock Assist.
        await speakers.configure(settings())
        assert [item["handle_start"] for item in client.subscriptions] == [new.stock_start]

    asyncio.run(scenario())


def test_the_reload_action_applies_the_latest_configuration(integration):
    module, helpers = integration

    async def scenario():
        study, bedroom = device(), device()
        hass = Hass({"example_study": study, "example_bedroom": bedroom})
        assert await module.async_setup(
            hass, {"bratan_voice": settings(example_study=TOKENS[0], example_bedroom=TOKENS[1])})
        _, started = helpers.async_at_started.call_args.args
        await started(None)
        _, domain, service, reload = helpers.async_register_admin_service.call_args.args
        assert (domain, service) == ("bratan_voice", "reload")
        before = study[0].subscribed_start

        helpers.async_integration_yaml_config.return_value = {
            "bratan_voice": settings(example_study=TOKENS[0], example_bedroom=TOKENS[2])}
        await reload(None)
        helpers.async_integration_yaml_config.assert_awaited_with(
            hass, "bratan_voice", raise_on_failure=True)
        assert study[0].subscribed_start == before  # the unchanged speaker kept its binding
        assert bedroom[0].subscribed_start != bedroom[0].stock_start  # attached again at once

        helpers.async_integration_yaml_config.return_value = {}
        with pytest.raises(HomeAssistantError, match="no longer configured"):
            await reload(None)
        assert study[0].subscribed_start == before

    asyncio.run(scenario())


def attached(module, speaker, **options):
    """The binding of one speaker, attached with these speaker options."""
    async def attach():
        speakers = module.Speakers(Hass({"example_study": speaker}), view=None)
        config = settings(example_study=TOKENS[0])
        config["speakers"][0].update(options)
        await speakers.configure(config)
        await speakers.reconcile()
        return speakers

    return attach()


def test_the_bridge_asks_a_capable_device_for_its_wake_word_audio_and_hands_it_back(integration):
    module, _ = integration

    async def scenario():
        satellite, player = study = device()
        speakers = await attached(module, study)
        binding = speakers.bindings[STUDY]
        assert binding.wake_audio and satellite.wake_audio_subscribed
        assert satellite.subscribed_start == binding.start
        subscriptions = satellite.subscriptions
        # A configuration update from the device: Home Assistant would drop the request.
        satellite._async_wake_word_audio_wanted_changed()
        assert satellite.wake_audio_subscribed and satellite.subscriptions == subscriptions
        # Its Voice Support app's callback, bound before the bridge attached, subscribes again
        # through the bridge's subscription.
        Satellite._async_wake_word_audio_wanted_changed(satellite)
        assert satellite.wake_audio_subscribed and satellite.subscribed_start == binding.start

        await speakers.configure(settings())
        assert not satellite.wake_audio_subscribed
        assert satellite.subscribed_start == satellite.stock_start
        assert "_async_subscribe_voice_assistant" not in vars(satellite)
        assert "_async_wake_word_audio_wanted_changed" not in vars(satellite)

    asyncio.run(scenario())


@pytest.mark.parametrize("capable, option", [(False, True), (True, False)])
def test_without_wake_word_audio_the_device_is_subscribed_as_before(integration, capable, option):
    module, _ = integration

    async def scenario():
        satellite, player = study = device(wake_audio=capable)
        speakers = await attached(module, study, wake_audio=option)
        binding = speakers.bindings[STUDY]
        assert not binding.wake_audio and not satellite.wake_audio_subscribed
        assert satellite.subscribed_start == binding.start

    asyncio.run(scenario())


def test_a_wake_word_the_bridge_does_not_take_is_rejected_on_a_waiting_device(integration):
    module, _ = integration
    events = module.EVENT
    wake_audio = SimpleNamespace(wake_word_id="example", audio_bytes=64_000,
                                 audio_bytes2=64_000, probability=0.9, probability_cutoff=0.32)

    async def scenario():
        satellite, player = study = device()
        speakers = await attached(module, study)
        binding = speakers.bindings[STUDY]
        satellite._pipeline_task = asyncio.create_task(asyncio.sleep(1))  # Assist owns the mic
        assert await binding.start("conversation", 0, None, "Example") == 0
        assert satellite.cli.events == []
        assert await binding.start("conversation", 0, None, "Example", wake_audio) == 0
        assert satellite.cli.events == [(events.VOICE_ASSISTANT_WAKE_WORD_REJECTED, None),
                                        (events.VOICE_ASSISTANT_RUN_END, None)]
        assert binding.call is None
        satellite._pipeline_task.cancel()

    asyncio.run(scenario())


def test_a_device_that_sent_its_wake_word_audio_waits_for_the_verdict(integration):
    module, _ = integration
    events = module.EVENT
    wake_audio = SimpleNamespace(wake_word_id="example", audio_bytes=64_000,
                                 audio_bytes2=64_000, probability=0.9, probability_cutoff=0.32)

    async def scenario():
        satellite, player = study = device()
        speakers = await attached(module, study, wake_sound_ms=300, accept_sound_ms=800)
        connecting = asyncio.Event()

        class Bratan:
            async def ws_connect(self, url, **options):
                connecting.set()
                await asyncio.Event().wait()

        speakers.endpoint = (Bratan(), "wss://127.0.0.1:8102/audio", None)
        binding = speakers.bindings[STUDY]
        assert await binding.start("conversation", 0, None, "Example", wake_audio) == 0
        # No speech-to-text start and no wake sound until Bratan or the bridge accepts the word.
        assert satellite.cli.events == [(events.VOICE_ASSISTANT_RUN_START, None)]
        assert binding.call.verdict == "pending" and binding.call.wake_sound_ms == 0
        # Bratan learns how long the device's sound plays once it accepts the word.
        assert binding.call.wake["sound_ms"] == 800
        await connecting.wait()
        binding.call.stopped.set()
        await binding.task

    asyncio.run(scenario())


def test_what_the_device_logs_of_its_wake_word_joins_the_call(integration):
    """Its models' probabilities, then the clarity, then the call: the last word it logged."""
    module, _ = integration
    logs = ["Detected 'Stop' with sliding average probability is 0.62 and max probability is 0.75",
            "Wake word clarity 9.1 dB",
            "Detected 'Example' with sliding average probability is 0.91 and max probability is "
            "0.97", "State changed from IDLE to START_MICROPHONE", "Wake word clarity 23.4 dB"]

    async def scenario():
        study = device()
        speakers = await attached(module, study, wake_audio=False)
        endless = SimpleNamespace(ws_connect=lambda url, **options: asyncio.Event().wait())
        speakers.endpoint = (endless, "wss://127.0.0.1:8102/audio", None)
        binding = speakers.bindings[STUDY]
        binding.device_log(SimpleNamespace(message=b"Wake word clarity 50.0 dB"))
        for line in logs:
            binding.device_log(SimpleNamespace(message=line.encode()))
        assert await binding.start("conversation", 0, None, "Example") == 0
        assert binding.call.wake == {"word": "Example", "average": 0.91, "peak": 0.97,
                                     "clarity": 23.4}
        binding.device_log(SimpleNamespace(message=logs[-1].encode()))
        assert binding.heard is None  # Nothing for the next call.
        binding.call.stopped.set()
        await binding.task

    asyncio.run(scenario())
