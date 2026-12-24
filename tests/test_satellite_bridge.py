"""Home Assistant bridge: follow-up after playback, microphone levels and wake word measurements."""

import asyncio
import json
import logging
import re
import sys
import types
from importlib import import_module
from math import log10
from pathlib import Path
from struct import pack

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
    early = opened = False

    def __init__(self):
        self.follow_ups = 0
        self.handovers = []
        self.verdicts = []

    def start(self, verdict_pending=False):
        pass

    def accept_wake_word(self):
        self.verdicts.append("accepted")

    def reject_wake_word(self):
        self.verdicts.append("rejected")

    def error(self):
        self.verdicts.append("error")

    def finish(self):
        pass

    def play(self, text):
        pass

    def publish(self, mark):
        self.handovers.append("reply")

    def announce(self, mark, failed):
        self.handovers.append("announcement")
        self.failed = failed

    def release(self):
        pass

    def request_follow_up(self, mark):
        self.follow_ups += 1


def logged(text):
    """A line of an ESPHome device's log as the API delivers it, with its colour codes."""
    return f"\x1b[0;36m[D][micro_wake_word:334]: {text}\x1b[0m".encode()


STOP_HEARD = logged("Detected 'Stop' with sliding average probability is 0.62 and max "
                    "probability is 0.75")
WAKE_HEARD = logged("Detected 'Example' with sliding average probability is 0.91 and max "
                    "probability is 0.97")
WAKE_CLARITY = logged("Wake word clarity 23.4 dB")
STOP_VETOED = logged("Wake word model predicts 'Stop', but VAD model doesn't.")


def played(bridge, monkeypatch, *, audio_ms, seconds, complete=True, success=True, heard=()):
    """A call whose reply of audio_ms finished on the device `seconds` after it was handed over.
    The player starts 0.3 s in. `heard` holds (seconds after the handover, device log line)."""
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
    clock[0] += 0.3
    call.player_state("playing")
    for at, line in heard:
        clock[0] = 100.0 + at
        call.device_word(bridge.device_detection(line))
    clock[0] = 100.0 + seconds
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


def test_the_device_log_says_which_word_its_models_heard(bridge):
    heard = bridge.device_detection(STOP_HEARD)
    assert (heard.word, heard.average, heard.peak, heard.vad_blocked) == (
        "Stop", "0.62", "0.75", False)
    assert heard.fields() == {"word": '"Stop"', "average": "0.62", "max": "0.75"}
    wake = bridge.device_detection(logged(
        "Detected 'Эй Братан' with sliding average probability is 0.32 and max probability "
        "is 0.40"))
    assert wake.fields() == {"word": '"Эй Братан"', "average": "0.32", "max": "0.40"}
    vetoed = bridge.device_detection(STOP_VETOED)
    assert vetoed.vad_blocked and vetoed.fields() == {"word": '"Stop"'}
    assert bridge.device_detection(
        b"[D][voice_assistant:607]: State changed from IDLE to START_MICROPHONE") is None
    assert bridge.device_detection(b"\xff\xfe not text") is None


@pytest.mark.parametrize(("seconds", "complete", "reply_ms"), [
    (1.0, True, 500),  # a second into a three-second reply
    (3.4, False, 2900),  # before the reply was fully received
    (3.4, True, 2900),  # in its last half second, which counts as played in full
])
def test_a_word_heard_during_the_reply_ends_the_conversation(
        bridge, monkeypatch, caplog, seconds, complete, reply_ms):
    async def scenario():
        call, speaker = played(bridge, monkeypatch, audio_ms=3000, seconds=seconds,
                               complete=complete, heard=[(seconds - 0.2, STOP_HEARD)])
        await asyncio.sleep(0.1)
        assert call.stopped.is_set() and speaker.follow_ups == 0

    with caplog.at_level(logging.INFO, logger="bratan_voice_under_test.bridge"):
        asyncio.run(scenario())
    [word] = marked(caplog, "device_word")
    assert word.endswith(
        f' word="Stop" average=0.62 max=0.75 phase=playing reply_ms={reply_ms}')
    [stopped] = marked(caplog, "reply_stopped_on_device")
    assert stopped.endswith(' word="Stop"')


@pytest.mark.parametrize(("seconds", "complete"), [(1.0, True), (3.4, False)])
def test_a_reply_cut_short_without_a_word_ends_if_the_device_does_not_continue(
        bridge, monkeypatch, caplog, seconds, complete):
    async def scenario():
        call, speaker = played(bridge, monkeypatch, audio_ms=3000, seconds=seconds,
                               complete=complete)
        assert not call.stopped.is_set()
        await asyncio.sleep(0.1)
        # A button press, or a stop word the log did not deliver: no silent announcement.
        assert call.stopped.is_set() and speaker.follow_ups == 0

    with caplog.at_level(logging.INFO, logger="bratan_voice_under_test.bridge"):
        asyncio.run(scenario())
    assert marked(caplog, "reply_cut_short")
    [stopped] = marked(caplog, "reply_stopped_on_device")
    assert stopped.endswith(" word=none")


def test_a_reply_cut_short_without_a_word_continues_when_the_device_does(bridge, monkeypatch):
    async def scenario():
        call, speaker = played(bridge, monkeypatch, audio_ms=3000, seconds=1.0)
        assert call.resume()  # the player gave up; the device continued the conversation
        await asyncio.sleep(0.1)
        assert call.phase == "listening" and not call.stopped.is_set()
        assert speaker.follow_ups == 0

    asyncio.run(scenario())


def test_vetoed_predictions_are_logged_once_a_second_and_stop_nothing(
        bridge, monkeypatch, caplog):
    async def scenario():
        call, speaker = played(bridge, monkeypatch, audio_ms=3000, seconds=3.4,
                               heard=[(0.8, STOP_VETOED), (1.3, STOP_VETOED),
                                      (1.9, STOP_VETOED)])
        await asyncio.sleep(0.1)
        assert not call.stopped.is_set() and speaker.follow_ups == 1

    with caplog.at_level(logging.INFO, logger="bratan_voice_under_test.bridge"):
        asyncio.run(scenario())
    vetoed = marked(caplog, "device_word_vad_blocked")
    assert [line.rsplit(" reply_ms=", 1)[1] for line in vetoed] == ["500", "1600"]
    assert ' word="Stop" phase=playing ' in vetoed[0]


def test_the_wake_word_the_device_logged_joins_its_call(bridge, monkeypatch, caplog):
    clock = [100.0]
    monkeypatch.setattr(bridge, "monotonic", lambda: clock[0])
    wake = bridge.device_detection(logged(
        "Detected 'Эй Братан' with sliding average probability is 0.32 and max probability "
        "is 0.40"))
    heard = (clock[0], wake)
    clock[0] += 0.35
    assert bridge.heard_wake_word(heard, "эй братан") is wake
    assert bridge.heard_wake_word(heard, "Okay Nabu") is None
    assert bridge.heard_wake_word(None, "Эй Братан") is None
    with caplog.at_level(logging.INFO, logger="bratan_voice_under_test.bridge"):
        bridge.BridgeCall(None, "wss://example/audio", "t" * 43, None, Speaker(),
                          speaker_entity="assist_satellite.example",
                          wake_detection=bridge.heard_wake_word(heard, "Эй Братан"))
    [received] = marked(caplog, "wake_received")
    assert received.endswith(
        ' speaker=assist_satellite.example word="Эй Братан" average=0.32 max=0.40')
    clock[0] += 2
    assert bridge.heard_wake_word(heard, "Эй Братан") is None


def test_a_garbled_probability_is_unknown(bridge):
    heard = bridge.device_detection(logged(
        "Detected 'Example' with sliding average probability is 0.9.1 and max probability is 0.97"))
    call = bridge.BridgeCall(None, "wss://example/audio", "t" * 43, None, Speaker(),
                             speaker_entity="assist_satellite.example", wake_word="Example",
                             wake_detection=heard)
    assert call.wake == {"word": "Example", "average": None, "peak": 0.97}


def test_microphone_audio_stops_where_the_request_ends(bridge):
    sent = []

    async def scenario():
        call = bridge.BridgeCall(None, "wss://example/audio", "t" * 43, None, Speaker(),
                                 speaker_entity="assist_satellite.example")

        async def send_bytes(data):
            sent.append(len(data))
            call.phase = "processing"

        call.feed(bytes(3 * bridge.AUDIO_MESSAGE_BYTES))
        capture = asyncio.create_task(call.capture(types.SimpleNamespace(send_bytes=send_bytes)))
        await asyncio.sleep(0.01)
        capture.cancel()

    asyncio.run(scenario())
    assert sent == [bridge.AUDIO_MESSAGE_BYTES]


def test_the_device_says_how_clearly_it_heard_the_word(bridge):
    wake = bridge.device_detection(WAKE_HEARD)
    for line in (b"[D][bratan:028]: Wake word clarity nan dB", b"\xff\xfe not text", WAKE_HEARD):
        assert bridge.with_clarity(wake, line) == wake  # It has just started, or logs other things.
    clear = bridge.with_clarity(wake, WAKE_CLARITY)
    assert clear.fields() == {"word": '"Example"', "average": "0.91", "max": "0.97",
                              "clarity_db": "23.4"}

    def nominated(detection):
        return bridge.BridgeCall(None, "wss://example/audio", "t" * 43, None, Speaker(),
                                 speaker_entity="assist_satellite.example", wake_word="Example",
                                 wake_detection=detection).wake

    assert nominated(clear) == {"word": "Example", "average": 0.91, "peak": 0.97, "clarity": 23.4}
    assert nominated(wake) == {"word": "Example", "average": 0.91, "peak": 0.97}


def test_the_firmware_logs_the_clarity_as_the_bridge_reads_it(bridge):
    overlay = (COMPONENT.parents[2] / "voice_pe/bratan-voice-pe.yaml").read_text()
    [line] = re.findall(r'ESP_LOGD\("bratan", "(Wake word clarity .+?)",', overlay)
    detection = bridge.with_clarity(bridge.device_detection(WAKE_HEARD), (line % 23.44).encode())
    assert detection.clarity == "23.4"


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


def frames(*levels):
    """20 ms of a ±level square wave per level: its RMS is the level."""
    return b"".join(pack("<hh", level, -level) * 160 for level in levels)


def marked(caplog, event):
    return [record.getMessage() for record in caplog.records
            if f" event={event}" in record.getMessage()]


def test_wake_levels_match_the_voice_support_arbitration_measure(bridge):
    audio = sys.modules["bratan_voice_under_test.audio"]
    wake, background = audio.wake_levels(frames(*[10] * 5, *[1000] * 25))
    assert round(wake, 2) == round(20 * log10(1000 / 32768), 2) == -30.31
    assert round(background, 2) == -70.31
    assert audio.wake_levels(frames(*[1000] * 9)) is None  # under ten frames
    # Between ranks the percentile interpolates linearly, as numpy does by default.
    assert audio._percentile([0, 10], 90) == 9 and audio._percentile([0, 10, 20], 10) == 2


class WakeAudio:
    """aioesphomeapi's VoiceAssistantWakeWordAudio for a Voice PE detection."""

    wake_word_id = "ey_bratan"
    probability = 0.913
    probability_cutoff = 0.32

    def __init__(self, audio_bytes, audio_bytes2):
        self.audio_bytes = audio_bytes
        self.audio_bytes2 = audio_bytes2


def test_the_buffered_wake_word_is_measured_per_channel_and_sent_ahead_of_the_command(
        bridge, caplog):
    async def scenario():
        clip = frames(*[10] * 10, *[2000] * 30, *[10] * 10)  # 1 s on the enhanced channel
        quieter = frames(*[2] * 10, *[300] * 30, *[2] * 10)  # the same second before AGC
        command = b"\x10\x00" * 800
        call = bridge.BridgeCall(None, "wss://example/audio", "t" * 43, None, Speaker(),
                                 speaker_entity="assist_satellite.example",
                                 wake_audio=WakeAudio(len(clip), len(quieter)))
        # The device sends both channels together, in chunks that need not line up.
        call.feed(clip[:20_000], quieter[:12_000])
        assert not marked(caplog, "wake_clip") and call.audio.packets.empty()
        call.feed(clip[20_000:] + command[:600], quieter[12_000:] + command[:200])
        call.feed(command[600:], command[200:])
        wake_clip = call.audio.packets.get_nowait()
        assert [bytes(audio) for audio in wake_clip.audio] == [clip, quieter]
        forwarded = b"".join(call.audio.packets.get_nowait() for _ in range(2))
        assert forwarded == command

    with caplog.at_level(logging.INFO, logger="bratan_voice_under_test.bridge"):
        asyncio.run(scenario())
    [received] = marked(caplog, "wake_received")
    assert ("speaker=assist_satellite.example wake_audio_ms=1000/1000 probability=0.91 "
            "cutoff=0.32") in received
    [measured] = marked(caplog, "wake_clip")
    assert "clip_ms=1000/1000 " in measured and "incomplete" not in measured
    assert "ch0_wake_db=-24.3 ch0_background_db=-70.3 ch0_clarity_db=46.0" in measured
    assert "ch1_wake_db=-40.8 ch1_background_db=-84.3 ch1_clarity_db=43.5" in measured


def test_a_call_that_ends_before_its_wake_word_arrived_logs_what_it_received(bridge, caplog):
    with caplog.at_level(logging.INFO, logger="bratan_voice_under_test.bridge"):
        call = bridge.BridgeCall(None, "wss://example/audio", "t" * 43, None, Speaker(),
                                 speaker_entity="assist_satellite.example",
                                 wake_audio=WakeAudio(32_000, 32_000))
        call.feed(frames(*[500] * 12), frames(*[50] * 12))
        call.report_wake_clip()
    [measured] = marked(caplog, "wake_clip")
    assert "clip_ms=240/240 incomplete=True ch0_wake_db=" in measured


def test_the_microphone_backlog_drain_is_logged_once(bridge, caplog):
    class Socket:
        def __init__(self):
            self.sent = []

        async def send_bytes(self, data):
            self.sent.append(data)

        async def send_str(self, data):
            self.sent.append(data)

    async def scenario():
        call = bridge.BridgeCall(None, "wss://example/audio", "t" * 43, None, Speaker(),
                                 speaker_entity="assist_satellite.example")
        for _ in range(3):  # 300 ms queued while Bratan chose a speaker
            call.feed(b"\x01\x00" * 1600)
        socket = Socket()
        capture = asyncio.create_task(call.capture(socket))
        await asyncio.sleep(0.01)
        call.feed(b"\x01\x00" * 1600)  # live audio after the backlog
        await asyncio.sleep(0.01)
        capture.cancel()
        assert len(socket.sent) == 4

    with caplog.at_level(logging.INFO, logger="bratan_voice_under_test.bridge"):
        asyncio.run(scenario())
    [drained] = marked(caplog, "mic_backlog_drained")
    assert drained.endswith("sent_ms=300")


def test_level_meter_reports_half_second_rms_without_audio(bridge):
    audio = sys.modules["bratan_voice_under_test.audio"]
    meter = audio.LevelMeter()
    meter.add((b"\xe8\x03\x18\xfc") * 4000)  # ±1000 for half a second
    meter.add(bytes(16_000))
    assert meter.report() == "1000/0"
    assert meter.report() == "-"
    for _ in range(meter.LIMIT + 1):
        meter.add(bytes(16_000))
    assert meter.report() == "/".join("0" * meter.LIMIT)


def controls(call):
    """The control messages queued for Bratan, in order."""
    queued = []
    while not call.audio.packets.empty():
        packet = call.audio.packets.get_nowait()
        if isinstance(packet, str):
            queued.append(packet)
    return queued


def announced(bridge, monkeypatch):
    """A call that Bratan opened to say a reminder, with the reminder handed to the device."""
    monkeypatch.setattr(bridge, "NATIVE_FOLLOW_UP_SECONDS", 0.05)
    speaker = Speaker()
    call = bridge.BridgeCall(None, "wss://example/audio", "t" * 43, None, speaker,
                             speaker_entity="assist_satellite.example",
                             announcement="0123456789abcdef")
    assert call.phase == "announcing"
    call.feed(b"\0\0" * 160)  # The device is not listening yet: nothing is forwarded.
    assert call.audio.queued_bytes == 0
    call.phase = "buffering"
    call.reply_bytes = 3000 * 48
    call.reply_complete = True
    call.publish()
    return call, speaker


def test_a_reminder_plays_as_an_announcement_and_continues_as_a_call(bridge, monkeypatch):
    async def scenario():
        call, speaker = announced(bridge, monkeypatch)
        assert speaker.handovers == ["announcement"]
        call.player_state("playing")
        call.playback_finished(True)
        speaker.failed("TimeoutError")  # An acknowledgement that is late changes nothing.
        assert call.phase == "follow_up"
        assert call.resume()  # start_conversation: the device opens its microphone itself
        assert controls(call) == ["playback_started", "playback_finished", "listen"]
        await asyncio.sleep(0.1)
        assert speaker.follow_ups == 0
        # Later replies in the same call go to the voice assistant run as usual.
        call.phase = "buffering"
        call.publish()
        assert speaker.handovers == ["announcement", "reply"]

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["device", "api"])
def test_a_reminder_the_device_cannot_play_is_handed_back(bridge, monkeypatch, failure):
    async def scenario():
        call, speaker = announced(bridge, monkeypatch)
        if failure == "device":
            call.playback_finished(False)
        else:
            speaker.failed("TimeoutError")
            call.playback_finished(True)  # A late report changes nothing.
        assert call.phase == "announcement_failed"
        assert controls(call) == ["playback_failed"]
        assert not call.resume()
        await asyncio.sleep(0.1)
        assert speaker.follow_ups == 0

    asyncio.run(scenario())


def test_the_announcement_call_asks_bratan_for_its_reminder(bridge, monkeypatch):
    class Socket:
        protocol = bridge.PROTOCOL

        def __init__(self):
            self.sent = []

        async def send_json(self, payload):
            self.sent.append(payload)

        async def receive_json(self, timeout):
            return {"type": "skip"}

        async def close(self):
            pass

    class Client:
        async def ws_connect(self, url, **options):
            self.options = options
            return socket

    async def scenario():
        await call.exchange()

    monkeypatch.setattr(bridge.aiohttp, "ClientWSTimeout", lambda **_: None, raising=False)
    monkeypatch.setattr(bridge.aiohttp, "ClientError", OSError, raising=False)
    socket, client = Socket(), Client()
    call = bridge.BridgeCall(client, "wss://example/audio", "t" * 43, None, Speaker(),
                             speaker_entity="assist_satellite.example",
                             announcement="0123456789abcdef", vad={"onset_ratio": 5.0})
    asyncio.run(scenario())
    assert socket.sent == [{"type": "announce", "announcement": "0123456789abcdef",
                            "call_id": call.call_id, "speaker_entity": "assist_satellite.example",
                            "vad": {"onset_ratio": 5.0}, "asides": False}]
    assert client.options["headers"] == {"Authorization": "Bearer " + "t" * 43}


class Bratan:
    """Bratan's side of a wake word call: what the bridge sent, and Bratan's answer when given."""

    def __init__(self, protocol):
        self.protocol = protocol
        self.sent = []
        self.answers = asyncio.Queue()
        self.events = asyncio.Queue()  # What Bratan says once it has accepted the call.

    async def send_json(self, payload):
        self.sent.append(payload)

    async def send_str(self, text):
        self.sent.append(json.loads(text) if text.startswith("{") else text)

    async def send_bytes(self, data):
        self.sent.append(bytes(data))

    async def receive_json(self, timeout):
        async with asyncio.timeout(timeout):
            return await self.answers.get()

    def __aiter__(self):
        return self

    async def __anext__(self):
        return types.SimpleNamespace(type="text", data=json.dumps(await self.events.get()))

    async def close(self):
        pass


def wake_call(bridge, monkeypatch, clip, quieter):
    """A call from a device that sent this wake word audio, and Bratan's side of it."""
    monkeypatch.setattr(bridge.aiohttp, "ClientWSTimeout", lambda **_: None, raising=False)
    monkeypatch.setattr(bridge.aiohttp, "ClientError", OSError, raising=False)
    socket = Bratan(bridge.PROTOCOL)

    class Client:
        async def ws_connect(self, url, **options):
            return socket

    speaker = Speaker()
    detection = bridge.device_detection(WAKE_HEARD)
    call = bridge.BridgeCall(Client(), "wss://example/audio", "t" * 43, None, speaker,
                             speaker_entity="assist_satellite.example", wake_word="Example",
                             wake_audio=WakeAudio(len(clip), len(quieter)),
                             wake_detection=detection, accept_sound_ms=1000)
    return call, speaker, socket


def test_bratan_hears_the_wake_word_and_the_command_before_it_accepts_the_word(
        bridge, monkeypatch, caplog):
    clip, quieter, command = frames(*[900] * 50), frames(*[90] * 50), b"\x10\x00" * 800

    async def scenario():
        call, speaker, socket = wake_call(bridge, monkeypatch, clip, quieter)
        run = asyncio.create_task(call.run())
        call.feed(clip + command, quieter + command)
        await asyncio.sleep(0.05)
        nomination, header, *audio = socket.sent
        assert nomination["wake"] == {"word": "Example", "average": 0.913, "peak": 0.97,
                                      "cutoff": 0.32, "clip": True, "sound_ms": 1000}
        assert header == {"type": "wake_clip", "bytes": [len(clip), len(quieter)]}
        assert b"".join(audio) == clip + quieter + command
        assert all(len(message) <= 7680 for message in audio)
        assert speaker.verdicts == []  # The device waits while Bratan chooses a speaker.
        await socket.answers.put({"type": "ready", "value": None})
        await asyncio.sleep(0.05)
        assert speaker.verdicts == ["accepted"]
        call.stopped.set()
        await run

    with caplog.at_level(logging.INFO, logger="bratan_voice_under_test.bridge"):
        asyncio.run(scenario())
    [accepted] = marked(caplog, "wake_word_accepted")
    assert accepted.endswith("reason=bratan")


def test_a_word_is_accepted_although_its_audio_is_still_on_its_way(bridge, monkeypatch):
    """Another speaker's audio has proved the word, and this one heard it best."""
    clip, quieter, command = frames(*[900] * 50), frames(*[90] * 50), b"\x10\x00" * 800

    async def scenario():
        call, speaker, socket = wake_call(bridge, monkeypatch, clip, quieter)
        run = asyncio.create_task(call.run())
        call.feed(clip[:4000], quieter[:4000])
        await socket.answers.put({"type": "ready", "value": None})
        await asyncio.sleep(0.05)
        assert speaker.verdicts == ["accepted"] and len(socket.sent) == 1
        call.feed(clip[4000:] + command, quieter[4000:] + command)
        await asyncio.sleep(0.05)
        assert socket.sent[1] == {"type": "wake_clip", "bytes": [len(clip), len(quieter)]}
        assert b"".join(socket.sent[2:]) == clip + quieter + command
        call.stopped.set()
        await run

    asyncio.run(scenario())


def test_a_skip_rejects_the_wake_word_with_bratans_reason(bridge, monkeypatch, caplog):
    async def scenario():
        call, speaker, socket = wake_call(bridge, monkeypatch, frames(*[900] * 20),
                                          frames(*[90] * 20))
        await socket.answers.put({"type": "skip", "value": None, "reason": "election"})
        await call.run()
        assert speaker.verdicts == ["rejected"]

    with caplog.at_level(logging.INFO, logger="bratan_voice_under_test.bridge"):
        asyncio.run(scenario())
    [rejected] = marked(caplog, "wake_word_rejected")
    assert rejected.endswith("reason=election")


def test_without_a_verdict_in_time_the_bridge_accepts_the_wake_word_itself(
        bridge, monkeypatch, caplog):
    monkeypatch.setattr(bridge, "VERDICT_SECONDS", 0.05)

    async def scenario():
        call, speaker, socket = wake_call(bridge, monkeypatch, frames(*[900] * 20),
                                          frames(*[90] * 20))
        run = asyncio.create_task(call.run())
        await asyncio.sleep(0.1)
        assert speaker.verdicts == ["accepted"]
        # Bratan's late skip ends the call; the device already heard the verdict.
        await socket.answers.put({"type": "skip", "value": None, "reason": "election"})
        await run
        assert speaker.verdicts == ["accepted"]

    with caplog.at_level(logging.INFO, logger="bratan_voice_under_test.bridge"):
        asyncio.run(scenario())
    [accepted] = marked(caplog, "wake_word_accepted")
    assert accepted.endswith("reason=no_verdict")


def test_without_wake_word_audio_the_microphone_waits_for_ready(bridge, monkeypatch):
    monkeypatch.setattr(bridge.aiohttp, "ClientWSTimeout", lambda **_: None, raising=False)
    monkeypatch.setattr(bridge.aiohttp, "ClientError", OSError, raising=False)
    socket, command = Bratan(bridge.PROTOCOL), b"\x10\x00" * 800

    class Client:
        async def ws_connect(self, url, **options):
            return socket

    async def scenario():
        speaker = Speaker()
        call = bridge.BridgeCall(Client(), "wss://example/audio", "t" * 43, None, speaker,
                                 speaker_entity="assist_satellite.example", wake_word="Example")
        run = asyncio.create_task(call.run())
        call.feed(command)
        await asyncio.sleep(0.05)
        assert socket.sent == [{"type": "wake", "confidence": 500, "call_id": call.call_id,
                                "speaker_entity": "assist_satellite.example",
                                "wake_sound_ms": 0, "vad": {}, "asides": False,
                                "wake": {"word": "Example"}}]
        await socket.answers.put({"type": "ready", "value": None})
        await asyncio.sleep(0.05)
        assert socket.sent[1:] == [command]
        assert speaker.verdicts == []  # A device without wake word audio waits for no verdict.
        call.stopped.set()
        await run

    asyncio.run(scenario())


def test_bratan_the_bridge_and_the_reference_client_speak_one_protocol(bridge):
    from importlib.util import module_from_spec, spec_from_file_location

    from bratan_ai.satellite import SUBPROTOCOL

    spec = spec_from_file_location("reference_client", COMPONENT.parents[2] / "client.py")
    client = module_from_spec(spec)
    spec.loader.exec_module(client)
    assert bridge.PROTOCOL == client.PROTOCOL == SUBPROTOCOL


def test_the_speaker_reports_when_its_player_starts_the_reply(bridge, monkeypatch):
    """Counted from the reply's announcement, which Bratan has the time of."""
    monkeypatch.setattr(bridge.aiohttp, "ClientWSTimeout", lambda **_: None, raising=False)
    monkeypatch.setattr(bridge.aiohttp, "ClientError", OSError, raising=False)
    monkeypatch.setattr(bridge.aiohttp, "WSMsgType", types.SimpleNamespace(
        TEXT="text", BINARY="binary", ERROR="error"), raising=False)
    socket, clock = Bratan(bridge.PROTOCOL), [100.0]
    monkeypatch.setattr(bridge, "monotonic", lambda: clock[0])

    class Client:
        async def ws_connect(self, url, **options):
            return socket

    async def scenario():
        call = bridge.BridgeCall(Client(), "wss://example/audio", "t" * 43, None, Speaker(),
                                 speaker_entity="assist_satellite.example", wake_word="Example")
        run = asyncio.create_task(call.run())
        await socket.answers.put({"type": "ready", "value": None})
        await socket.events.put({"type": "reply", "value": "Hello"})
        await asyncio.sleep(0.05)
        call.phase = "playing"
        for seconds, state in ((0.7, "idle"), (0.2, "playing"), (0.1, "paused"), (3, "playing")):
            clock[0] += seconds
            call.player_state(state)
        await asyncio.sleep(0.05)
        assert socket.sent[1:] == [{"type": "reply_playing", "ms": 900}]
        call.stopped.set()
        await run

    asyncio.run(scenario())


def test_the_speaker_reports_how_much_reply_was_left_when_it_reopens(bridge, monkeypatch):
    async def scenario():
        # The player reported playing 0.3 s after the handover and the end at 3.1 s, while
        # 3.0 s of audio from 0.3 s on still had 0.2 s to go.
        call, _ = played(bridge, monkeypatch, audio_ms=3000, seconds=3.1)
        assert call.resume()
        assert controls(call) == [
            "playback_finished", json.dumps({"type": "reply_tail", "ms": 200}), "listen"]
        # A reply cut short reports nothing.
        call, _ = played(bridge, monkeypatch, audio_ms=3000, seconds=1.0)
        call.phase = "follow_up"
        assert call.resume()
        assert controls(call) == ["playback_finished", "listen"]

    asyncio.run(scenario())
