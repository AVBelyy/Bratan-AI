"""Follow-up after speaker playback: the device reopens its microphone, or an announcement does."""

import asyncio
import sys
import types
from importlib import import_module
from pathlib import Path

import pytest

COMPONENT = (Path(__file__).resolve().parents[1]
             / "satellite/home_assistant/custom_components/bratan_voice")


@pytest.fixture
def bridge(monkeypatch):
    """bridge.py with the Home Assistant-side network libraries stubbed out."""
    aiohttp = types.ModuleType("aiohttp")
    aioesphomeapi = types.ModuleType("aioesphomeapi")
    aioesphomeapi.APIConnectionError = type("APIConnectionError", (Exception,), {})
    package = types.ModuleType("bratan_voice_under_test")
    package.__path__ = [str(COMPONENT)]
    for name, module in (("aiohttp", aiohttp), ("aioesphomeapi", aioesphomeapi),
                         ("bratan_voice_under_test", package)):
        monkeypatch.setitem(sys.modules, name, module)
    yield import_module("bratan_voice_under_test.bridge")
    for name in ("bratan_voice_under_test.bridge", "bratan_voice_under_test.audio"):
        sys.modules.pop(name, None)


class Speaker:
    format = "flac"

    def __init__(self):
        self.follow_ups = 0

    def start(self, buffered_wake):
        pass

    def publish(self, mark):
        pass

    def release(self):
        pass

    def request_follow_up(self, mark):
        self.follow_ups += 1


def played(bridge, monkeypatch, *, audio_ms, seconds, complete=True, success=True):
    """A call whose reply of audio_ms finished on the device after `seconds`."""
    clock = [100.0]
    monkeypatch.setattr(bridge, "monotonic", lambda: clock[0])
    monkeypatch.setattr(bridge, "NATIVE_FOLLOW_UP_SECONDS", 0.05)
    speaker = Speaker()
    call = bridge.BridgeCall(None, "wss://example/audio", "t" * 43, None, speaker,
                             speaker_entity="assist_satellite.example")
    call.phase = "buffering"
    call.reply_bytes = audio_ms * 48  # 24 kHz mono PCM16
    call.reply_complete = complete
    call.publish()
    clock[0] += seconds
    call.playback_finished(success)
    return call, speaker


def test_a_finished_reply_lets_the_device_reopen_its_microphone(bridge, monkeypatch):
    async def scenario():
        call, speaker = played(bridge, monkeypatch, audio_ms=3000, seconds=3.4)
        assert call.phase == "follow_up" and speaker.follow_ups == 0
        assert call.resume()  # the device started the next pipeline itself
        await asyncio.sleep(0.1)
        assert call.phase == "listening" and speaker.follow_ups == 0

    asyncio.run(scenario())


def test_a_device_that_does_not_continue_gets_the_follow_up_announcement(bridge, monkeypatch):
    async def scenario():
        call, speaker = played(bridge, monkeypatch, audio_ms=3000, seconds=3.4)
        await asyncio.sleep(0.1)
        assert speaker.follow_ups == 1
        assert call.resume()  # the announcement reopened the microphone
        assert speaker.follow_ups == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(("seconds", "complete"), [
    (1.0, True),  # a local stop a second into a three-second reply
    (3.4, False),  # playback ended before the reply was fully received
])
def test_a_reply_stopped_on_the_device_ends_the_conversation(
        bridge, monkeypatch, seconds, complete):
    async def scenario():
        call, speaker = played(bridge, monkeypatch, audio_ms=3000, seconds=seconds,
                               complete=complete)
        assert call.stopped.is_set() and speaker.follow_ups == 0

    asyncio.run(scenario())


def test_failed_playback_reopens_the_microphone_at_once(bridge, monkeypatch):
    async def scenario():
        call, speaker = played(bridge, monkeypatch, audio_ms=3000, seconds=3.4, success=False)
        assert speaker.follow_ups == 1 and not call.stopped.is_set()

    asyncio.run(scenario())


def test_a_two_channel_satellite_is_heard_on_its_enhanced_channel(bridge):
    async def scenario():
        call = bridge.BridgeCall(None, "wss://example/audio", "t" * 43, None, Speaker(),
                                 speaker_entity="assist_satellite.example")
        enhanced, unprocessed = b"\x10\x00" * 8000, b"\x02\x00" * 8000
        call.feed(enhanced, unprocessed)
        assert call.audio.packets.get_nowait() == enhanced
        assert call.meters[0].report() == "16" and call.meters[1].report() == "2"

    asyncio.run(scenario())


def test_level_meter_reports_half_second_rms_without_audio(bridge):
    audio = sys.modules["bratan_voice_under_test.audio"]
    meter = audio.LevelMeter()
    meter.add((b"\xe8\x03\x18\xfc") * 4000)  # ±1000 for half a second
    meter.add(bytes(16_000))
    assert meter.report() == "1000/0"
    assert meter.report() == "-"
