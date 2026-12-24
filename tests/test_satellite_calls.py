"""The whole integration on a speaker that only records what it is told: what begins a call, what
does not, and what the device sees of a failure."""

import asyncio
import sys
from contextlib import asynccontextmanager, suppress
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from test_satellite_bridge import marked
from test_satellite_early_stream import BROKEN, App, pcm, run, until
from test_satellite_internals import (
    STUDY,
    TOKENS,
    Client,
    Hass,
    HomeAssistantError,
    device,
    settings,
)

WAKE_AUDIO = SimpleNamespace(wake_word_id="example", audio_bytes=0, audio_bytes2=0,
                             probability=0.9, probability_cutoff=0.32)
FAILS = Mock(side_effect=lambda *_, **__: offline())


def offline():
    raise sys.modules["aioesphomeapi"].APIConnectionError


@asynccontextmanager
async def home(integration, arrange=lambda satellite, player: None):
    """Home Assistant with the integration and one speaker, and Bratan, which the speaker calls."""
    module, helpers = integration
    sys.modules["aiohttp"].ClientError = type("ClientError", (Exception,), {})
    bridge = sys.modules["bratan_voice_stubbed.bridge"]
    app = App(bridge.PROTOCOL)
    helpers.async_get_clientsession.return_value = SimpleNamespace(
        ws_connect=AsyncMock(return_value=app))
    satellite, player = device()
    arrange(satellite, player)
    stock, client = satellite.handle_pipeline_start, satellite.cli
    hass = Hass({"example_study": (satellite, player)})
    assert await module.async_setup(hass, {"bratan_voice": settings(example_study=TOKENS[0])})
    await helpers.async_at_started.call_args.args[1](None)

    async def announce():
        service = hass.services.async_register.call_args.args[2]
        await service(SimpleNamespace(
            data={"satellite": STUDY, "announcement": "0123456789abcdef"}))

    async def wakes(phrase="Example", wake_audio=None):
        return await satellite.handle_pipeline_start("conversation", 0, None, phrase, wake_audio)

    async def begins():
        """A wake word begins a call that Bratan accepts."""
        app.answers.put_nowait({"type": "ready"})
        assert await wakes() == 0
        await until(lambda: "RUN_START" in told())

    def told():
        return [event for event, _ in client.events]

    async def ended():
        """What the device is told from here until the call is over."""
        client.events.clear()
        async with asyncio.timeout(3):
            await study.binding.task
        assert study.binding.call is None and not study.view.streams
        return told()

    study = SimpleNamespace(
        app=app, bridge=bridge, satellite=satellite, client=client,
        binding=getattr(satellite.handle_pipeline_start, "__self__", None),
        view=hass.http.register_view.call_args.args[0],
        announce=announce, wakes=wakes, begins=begins, told=told, ended=ended)
    yield study
    await hass.bus.async_listen_once.call_args.args[1](None)  # Home Assistant stops.
    await asyncio.sleep(0.01)
    assert satellite.handle_pipeline_start == stock and not study.view.streams


@pytest.mark.parametrize(("url", "valid"), [
    ("wss://bratan.example/audio", True), ("wss://bratan.example:8102/audio", True),
    ("ws://bratan.example/audio", False), ("wss:///audio", False),
    ("wss://bratan.example/other", False), ("wss://user:secret@bratan.example/audio", False),
    ("wss://bratan.example/audio?key=1", False), ("wss://bratan.example/audio#1", False),
])
def test_only_an_encrypted_address_of_bratan_is_accepted(integration, url, valid):
    module, _ = integration
    module.cv.string, module.vol.Invalid = str, ValueError
    if valid:
        assert module._url(url) == url
    else:
        with pytest.raises(ValueError, match="wss://"):
            module._url(url)


@pytest.mark.parametrize(("change", "reason"), [
    (lambda config: config.update(speakers=config["speakers"] * 2), "once"),
    (lambda config: config.update(ca_file="/missing"), "CA file"),
], ids=["a speaker twice", "no CA file"])
def test_a_configuration_that_cannot_work_is_refused(integration, caplog, change, reason):
    config = settings(example_study=TOKENS[0])
    change(config)
    assert not asyncio.run(integration[0].async_setup(Hass({}), {"bratan_voice": config}))
    assert reason in caplog.text


@pytest.mark.parametrize("obstacle", [
    lambda satellite, player: setattr(player, "_client", Client()),
    lambda satellite, player: setattr(satellite, "_unsubscribe_voice_assistant", None),
    lambda satellite, player: setattr(satellite.cli, "subscribe_voice_assistant", FAILS),
], ids=["another device's player", "not subscribed", "offline"])
def test_a_speaker_that_is_not_attached_announces_nothing(integration, obstacle):
    module, helpers = integration

    async def scenario():
        satellite, player = device()
        obstacle(satellite, player)
        hass = Hass({"example_study": (satellite, player)})
        await module.async_setup(hass, {"bratan_voice": settings(example_study=TOKENS[0])})
        await helpers.async_at_started.call_args.args[1](None)
        with pytest.raises(HomeAssistantError, match="not attached"):
            await hass.services.async_register.call_args.args[2](
                SimpleNamespace(data={"satellite": STUDY}))

    asyncio.run(scenario())


def test_without_a_call_the_device_is_served_by_stock_assist(integration):
    async def scenario():
        names = ("pipeline_start", "pipeline_stop", "audio", "announcement_finished")
        stock = [AsyncMock(return_value=name) for name in names]

        def arrange(satellite, player):
            for name, handler in zip(names, stock, strict=True):
                setattr(satellite, f"handle_{name}", handler)

        async with home(integration, arrange) as study:
            assert await study.wakes("Another") == "pipeline_start"
            await study.satellite.handle_pipeline_stop(True)
            await study.satellite.handle_audio(b"one", b"two")
            await study.satellite.handle_announcement_finished("finished")
            assert [handler.await_args.args for handler in stock] == [
                ("conversation", 0, None, "Another", None), (True,), (b"one", b"two"),
                ("finished",)]

    asyncio.run(scenario())


def test_a_device_whose_log_cannot_be_read_is_served_all_the_same(integration):
    async def scenario():
        async with home(integration, lambda satellite, player: setattr(
                satellite.cli, "subscribe_logs", FAILS)) as study:
            await study.begins()

    asyncio.run(scenario())


def test_without_an_address_to_play_from_the_wake_word_is_not_taken(integration, caplog):
    async def scenario():
        module, helpers = integration
        async with home(integration) as study:
            helpers.get_url.side_effect = module.NoURLAvailableError
            assert await study.wakes() is None
            assert study.binding.call is None and not study.told()

    asyncio.run(scenario())
    assert "requires an internal Home Assistant URL" in caplog.text


@pytest.mark.parametrize(("answer", "told"), [
    ("ready", ["WAKE_WORD_END", "STT_START", "INTENT_END", "RUN_END"]),
    ("skip", ["WAKE_WORD_REJECTED", "RUN_END"]),
    ("unknown", ["INTENT_END", "ERROR", "RUN_END"]),
])
def test_a_device_that_waits_for_a_verdict_gets_bratans(integration, answer, told):
    async def scenario():
        async with home(integration) as study:
            assert await study.wakes("", WAKE_AUDIO) == 0
            assert study.told() == ["RUN_START"]
            study.app.answers.put_nowait({"type": answer})
            study.app.say(None)
            assert await study.ended() == told

    asyncio.run(scenario())


@pytest.mark.parametrize(("phrase", "answer"), [("Example", 0), ("", None), ("Another", "stock")])
def test_only_another_wake_word_ends_a_call(integration, phrase, answer):
    async def scenario():
        async with home(integration, lambda satellite, player: setattr(
                satellite, "handle_pipeline_start", AsyncMock(return_value="stock"))) as study:
            await study.begins()
            study.client.events.clear()
            assert await study.wakes(phrase) == answer
            assert (study.binding.call is None) == (answer == "stock")
            assert not study.told()  # The device already runs for the other assistant.

    asyncio.run(scenario())


@pytest.mark.parametrize(("says", "error"), [
    (["closed"], None), (["error"], "app_error"), ([BROKEN], "ConnectionError"),
    (["reply", "audio_end"], "ValueError"),
], ids=["closed", "error", "connection", "empty reply"])
def test_the_device_is_told_how_its_call_ended(integration, caplog, says, error):
    async def scenario():
        async with home(integration) as study:
            await study.begins()
            study.app.say(*says)
            told = await study.ended()
            assert told[-1] == "RUN_END" and ("ERROR" in told) == (error is not None)

    run(scenario, caplog)
    assert error is None or error in caplog.text


def test_a_microphone_that_nobody_reads_ends_the_call(integration, caplog):
    async def scenario():
        async with home(integration) as study:
            assert await study.wakes() == 0  # Bratan does not answer.
            for _ in range(study.bridge.BUFFER_SECONDS):
                await study.satellite.handle_audio(bytes(32_000), bytes(32_000))
            assert not study.binding.call.stopped.is_set()
            await study.satellite.handle_audio(bytes(2))
            assert "ERROR" in await study.ended()

    run(scenario, caplog)
    assert marked(caplog, "microphone_buffer_rejected")


def test_a_device_that_listens_after_the_call_ended_is_told_so(integration, caplog):
    async def scenario():
        async with home(integration) as study:
            await study.begins()
            study.app.say("reply", pcm(450), "audio_end", "closed")
            assert await study.ended() == [
                "INTENT_END", "TTS_START", "TTS_END", "RUN_END", "INTENT_END", "RUN_END"]
            assert study.client.commands  # The player is stopped.
            study.client.events.clear()
            assert await study.wakes("") == 0
            assert study.binding.call is None
            await until(study.told)
            assert study.told() == ["RUN_END"]

    run(scenario, caplog)


@pytest.mark.parametrize(("failure", "event"), [
    (None, "http_written"), (ConnectionResetError(), "http_write_failed")])
def test_a_player_fetches_a_finished_reply_while_it_is_announced(
    integration, caplog, failure, event,
):
    async def scenario():
        async with home(integration) as study:
            await study.begins()
            study.app.say("reply", pcm(450), "audio_end")
            await until(lambda: "TTS_END" in study.told())
            url, = (data["url"] for name, data in study.client.events if name == "TTS_END")
            request, name = SimpleNamespace(headers={}), url.rpartition("/")[2]
            response = await study.view.get(request, name)
            assert response.body.endswith(pcm(450))
            response.failure = failure
            with suppress(ConnectionResetError):
                await response.write_eof()
            study.app.say(None)
            await study.ended()
            with pytest.raises(sys.modules["aiohttp"].web.HTTPNotFound):
                await study.view.get(request, name)

    run(scenario, caplog)
    assert marked(caplog, event)


@pytest.mark.parametrize("answers", [True, False])
def test_a_device_that_does_not_listen_after_a_reply_is_asked_to(integration, caplog, answers):
    async def scenario():
        async with home(integration) as study:
            study.bridge.NATIVE_FOLLOW_UP_SECONDS = 0.01

            async def play(url, *, timeout, start_conversation):
                if not answers:
                    raise TimeoutError
                assert start_conversation and await study.wakes("") == 0
                return SimpleNamespace(success=True)

            study.client.send_voice_assistant_announcement_await_response = play
            await study.begins()
            study.app.say("reply", pcm(450), "audio_end")
            await until(lambda: study.binding.call.phase == "playing")
            await study.satellite.handle_announcement_finished(SimpleNamespace(success=True))
            await until(lambda: marked(caplog, "clip_released")[1:])
            assert (study.binding.call.phase == "listening") == answers

    run(scenario, caplog)
    assert marked(caplog, "follow_up_ack" if answers else "follow_up_failed")


@pytest.mark.parametrize(("plays", "report"), [
    (True, "playback_finished"), (False, "playback_failed")])
def test_a_reminder_is_announced_on_an_idle_speaker(integration, caplog, plays, report):
    async def scenario():
        async with home(integration) as study:
            async def play(url, *, timeout, text, start_conversation):
                if not plays:
                    raise TimeoutError
                assert (text, start_conversation) == ("Take the cake out.", True)
                await study.satellite.handle_announcement_finished(SimpleNamespace(success=True))
                return SimpleNamespace(success=True)

            study.client.send_voice_assistant_announcement_await_response = play
            await study.announce()
            with pytest.raises(HomeAssistantError, match="busy"):
                await study.announce()
            study.app.answers.put_nowait({"type": "ready"})
            study.app.say({"type": "reply", "value": "Take the cake out."}, pcm(450), "audio_end")
            await until(lambda: report in study.app.told)

    run(scenario, caplog)
    assert marked(caplog, "announcement_ack" if plays else "announcement_not_sent")
