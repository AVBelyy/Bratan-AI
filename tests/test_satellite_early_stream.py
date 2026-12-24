"""A reply whose player connects before its audio is there (early_stream), and the words it can
play while it waits, on a device that acts like Voice PE: the whole integration, from Bratan's
messages to the sound."""

import asyncio
import json
import logging
import sys
from base64 import b64encode
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from test_satellite_audio import decode_flac
from test_satellite_bridge import STOP_HEARD, WAKE_HEARD, Bratan, marked
from test_satellite_internals import (
    STUDY,
    TOKENS,
    Client,
    Hass,
    Player,
    Satellite,
    settings,
)

BROKEN = object()  # Said by Bratan's side, its connection fails.


class VoicePE(Client):
    """ESPHome 2026.12's voice_assistant with its media player, as far as a reply concerns them.

    A reply's URL starts the player, and the device then waits for its end on a timer: 15 s until
    the player has connected, 2 s after it was last seen playing. The player has connected, and
    Home Assistant sees it playing, whether or not audio arrives. An error, or a stop that comes
    before the player has connected, leaves that timer running into the next conversation."""

    def __init__(self, command):
        super().__init__()
        self.stop_command = command.STOP
        self.state, self.ring = "idle", "off"
        self.told = []  # The events of the reply, in order.
        self.stops = 0  # The times Home Assistant stopped the player.
        self.continued = 0  # The times the device asked to go on after a reply.
        self.continues = self.timer = self.announcing = False
        self.reachable, self.connected = asyncio.Event(), asyncio.Event()
        self.reachable.set()  # Cleared, the player takes its time to connect.
        self.heard = []
        self.offline = None

    def attach(self, binding, view):
        self.binding, self.view = binding, view

    def send_voice_assistant_event(self, event, data):
        if self.offline:
            raise self.offline
        self.told.append(event)
        match event:
            case "STT_START":
                self.state, self.ring = "listening", "listening"
            case "STT_VAD_END":
                self.state, self.ring = "awaiting", "thinking"
            case "INTENT_END":
                self.continues = data["continue_conversation"] == "1"
            case "TTS_START" if data["text"]:
                self.ring = "replying"
            case "TTS_END":
                self.state, self.timer = "replying", True
                self.player = asyncio.create_task(self.play(data["url"]))
            case "RUN_END" if self.state != "replying":
                self.state, self.ring = "idle", "off" if self.ring != "error" else "error"
            case "ERROR":
                self.state, self.ring = "idle", "error"

    def media_player_command(self, key, *, command, **options):
        assert command is self.stop_command
        self.stops += 1
        self.stop_player()

    def reports(self, state):
        self.binding.player_state_changed(SimpleNamespace(data={
            "old_state": None, "new_state": SimpleNamespace(state=state)}))

    async def play(self, url):
        await self.reachable.wait()
        received = asyncio.Queue()
        self.request = SimpleNamespace(headers={}, received=received, closed=False)
        serving = asyncio.create_task(self.view.get(self.request, url.rpartition("/")[2]))
        try:
            self.body = await received.get()  # The header comes at once.
            self.announcing = True
            self.connected.set()
            self.reports("playing")
            while (data := await received.get()) is not None:
                self.body += data
            await serving
            self.heard.append(self.sound)
            await asyncio.sleep(0.02)
        finally:
            self.request.closed = True
            self.announcing = False
            self.connected.clear()
        await self.finished()

    @property
    def sound(self):
        """What the player has of the reply so far."""
        return decode_flac(self.body)[2]

    async def finished(self):
        self.reports("idle")
        if self.state != "replying":
            return
        self.timer, self.state = False, "idle"
        await self.subscription["handle_announcement_finished"](SimpleNamespace(success=True))
        if self.continues:
            self.continued += 1
            await self.subscription["handle_start"]("conversation", 0, None, "")

    def stop_player(self):
        self.player.cancel()
        if self.announcing:
            self.ending = asyncio.create_task(self.finished())

    async def press_button(self):
        """request_stop(): while the player has the reply, only the player hears of it."""
        self.continues = False
        if self.state == "awaiting":
            await self.subscription["handle_stop"](True)
        elif self.state == "replying":
            self.stop_player()

    async def hears_wake_word(self):
        self.binding.device_log(SimpleNamespace(message=WAKE_HEARD))
        await self.press_button()


class App(Bratan):
    """Bratan's side: events, PCM, and None when it hangs up."""

    async def __anext__(self):
        types = sys.modules["aiohttp"].WSMsgType
        item = await self.events.get()
        if item is None:
            raise StopAsyncIteration
        if item is BROKEN:
            return SimpleNamespace(type=types.ERROR)
        if isinstance(item, bytes):
            return SimpleNamespace(type=types.BINARY, data=item)
        return SimpleNamespace(type=types.TEXT, data=json.dumps(item))

    def say(self, *items):
        for item in items:
            self.events.put_nowait({"type": item, "value": ""} if isinstance(item, str) else item)

    @property
    def told(self):
        """What the speaker told Bratan after its nomination."""
        return self.sent[1:]


class Response:
    """aiohttp's StreamResponse, whose reader is the device's player."""

    def __init__(self, headers):
        assert headers["Content-Type"] == "audio/flac"

    def enable_chunked_encoding(self):
        pass

    async def prepare(self, request):
        self.request = request

    async def write(self, data):
        if self.request.closed:
            raise ConnectionResetError
        if data:
            self.request.received.put_nowait(data)

    async def write_eof(self):
        self.request.received.put_nowait(None)


async def until(condition):
    async with asyncio.timeout(3):
        while not condition():
            await asyncio.sleep(0.002)


def pcm(ms, level=1000):
    return level.to_bytes(2, "little") * (24 * ms)


def aside(words):
    return {"type": "aside", "value": b64encode(words).decode()}


def spoken_first(words):
    """What the player gets of an aside: with silence to the end of a FLAC block, and one more."""
    return words + bytes(2 * 8192 - len(words) % 8192)


@asynccontextmanager
async def request(integration, *, early=True, stream="flac"):
    """A call on a Voice PE whose user has asked for something: Bratan begins its reply."""
    module, _ = integration
    aiohttp = sys.modules["aiohttp"]
    aiohttp.ClientError = type("ClientError", (Exception,), {})
    aiohttp.web.StreamResponse = Response
    device = VoicePE(module.MediaPlayerCommand)
    satellite, view = Satellite(device), module.AudioView()
    speakers = module.Speakers(Hass({"example_study": (satellite, Player(device))}), view)
    config = settings(example_study=TOKENS[0])
    config["speakers"][0].update(stream=stream, early_stream=early)
    await speakers.configure(config)
    await speakers.reconcile()
    bridge = sys.modules["bratan_voice_stubbed.bridge"]
    bridge.HUSH_SECONDS = 5  # A device that answers is not waited out.
    app = App(bridge.PROTOCOL)
    speakers.endpoint = (SimpleNamespace(ws_connect=AsyncMock(return_value=app)),
                         "wss://127.0.0.1:8102/audio", None)
    binding = speakers.bindings[STUDY]
    device.attach(binding, view)
    await binding.start("conversation", 0, None, "Example")
    app.answers.put_nowait({"type": "ready"})
    app.say("speech_started", "processing", "reply")
    await until(lambda: binding.call.phase == "buffering")
    call = SimpleNamespace(app=app, device=device, binding=binding, speakers=speakers, view=view,
                           bridge=binding.call, task=binding.task)
    device.told.clear()
    yield call
    if binding.call is not None:
        app.say(None)
    await ended(call)
    await asyncio.sleep(0.01)
    # However the call ended, nothing of it is left on the device or in Home Assistant.
    assert device.state == "idle" and not device.timer and not device.announcing
    assert binding.call is None and not view.streams


async def ended(call):
    """The call is over, without a needless wait."""
    async with asyncio.timeout(1):
        await call.task


async def waiting(call):
    """The reply's speech is on its way, and the player has connected."""
    call.app.say("synthesizing")
    async with asyncio.timeout(3):
        await call.device.connected.wait()
    assert call.bridge.player_waits and call.device.ring == "thinking"


def run(scenario, caplog):
    with caplog.at_level(logging.INFO, "bratan_voice_stubbed.bridge"):
        asyncio.run(scenario())


def test_the_player_connects_while_the_reply_is_synthesized(integration, caplog):
    async def scenario():
        async with request(integration) as call:
            await waiting(call)
            assert call.device.told == ["INTENT_PROGRESS", "INTENT_END", "TTS_END"]
            call.app.say("synthesizing", pcm(200))  # More text, and not enough audio to play.
            await until(lambda: call.bridge.reply_bytes)
            await asyncio.sleep(0.01)
            assert call.bridge.player_waits and call.device.ring == "thinking"
            call.app.say(pcm(200, 2000))
            await until(lambda: call.device.ring == "replying")
            assert call.device.told[3:] == ["INTENT_PROGRESS", "TTS_START", "RUN_END"]
            call.app.say(pcm(50, 3000), "audio_end")
            await until(lambda: call.bridge.phase == "listening")
            # The device plays the whole reply and opens its microphone itself.
            assert call.device.heard == [pcm(200) + pcm(200, 2000) + pcm(50, 3000)]
            assert call.device.state == "listening" and call.device.continued == 1
            await until(lambda: "listen" in call.app.told)
            [playing, tail] = [item for item in call.app.told if isinstance(item, dict)]
            assert playing["type"] == "reply_playing" and 100 <= playing["ms"] < 1000
            assert tail["type"] == "reply_tail"
            assert [item for item in call.app.told if isinstance(item, str)] == [
                "playback_finished", "listen"]

            # The next reply of the call begins afresh.
            call.app.say("speech_started", "processing", "reply")
            await until(lambda: call.bridge.phase == "buffering")
            assert not call.bridge.player_waits and not call.bridge.player_ready
            await waiting(call)
            call.app.say(pcm(450, 4000), "audio_end")
            await until(lambda: call.bridge.phase == "listening")
            assert call.device.heard[1:] == [pcm(450, 4000)]

    run(scenario, caplog)
    assert len(marked(caplog, "clip_published")) == len(marked(caplog, "clip_released")) == 2
    [first, _] = marked(caplog, "stream_first_bytes")
    assert " waited_ms=" in first and "buffered_ms=400" in first
    assert len(marked(caplog, "reply_playing")) == 2


def test_a_reply_whose_audio_stalls_is_logged_and_goes_on(integration, caplog):
    async def scenario():
        integration[0].STALL_LOG_MS = 10
        async with request(integration) as call:
            await waiting(call)
            call.app.say(pcm(450))
            await until(lambda: call.device.ring == "replying")
            await asyncio.sleep(0.05)
            call.app.say(pcm(50, 2000), "audio_end")
            await until(lambda: call.bridge.phase == "listening")
            assert call.device.heard == [pcm(450) + pcm(50, 2000)]

    run(scenario, caplog)
    assert " sent_ms=450" in marked(caplog, "stream_stall")[0]
    assert " stalls=1 " in marked(caplog, "stream_finished")[0]


def test_a_reply_shorter_than_the_buffer_plays_when_it_is_complete(integration, caplog):
    async def scenario():
        async with request(integration) as call:
            await waiting(call)
            call.app.say(pcm(120), "audio_end")
            await until(lambda: call.bridge.phase == "listening")
            assert call.device.heard == [pcm(120)]

    run(scenario, caplog)


def test_audio_that_overtakes_the_player_plays_as_soon_as_it_connects(integration, caplog):
    async def scenario():
        async with request(integration) as call:
            call.device.reachable.clear()
            call.app.say("synthesizing", pcm(450))
            await until(lambda: call.device.ring == "replying")
            assert not call.bridge.player_ready and call.bridge.playing_at is None
            call.device.reachable.set()
            call.app.say("audio_end")
            await until(lambda: call.bridge.phase == "listening")
            assert call.device.heard == [pcm(450)]

    run(scenario, caplog)
    # The player's own report says when it began.
    assert len(marked(caplog, "reply_playing")) == 1


def test_a_player_of_finished_replies_gets_them_finished(integration, caplog):
    async def scenario():
        async with request(integration, stream="wav") as call:
            call.device.play = AsyncMock()
            call.app.say("synthesizing", pcm(450))
            await until(lambda: call.bridge.reply_bytes)
            await asyncio.sleep(0.01)
            assert call.device.told == ["INTENT_PROGRESS"] and not call.view.streams
            call.app.say("audio_end")
            await until(lambda: call.device.ring == "replying")
            assert call.device.play.await_args.args[0].endswith(".wav")
            await call.device.finished()

    run(scenario, caplog)


def test_other_speakers_get_the_reply_once_its_audio_is_there(integration, caplog):
    async def scenario():
        async with request(integration, early=False) as call:
            call.app.say("synthesizing", pcm(200))
            await until(lambda: call.bridge.reply_bytes)
            await asyncio.sleep(0.01)
            assert call.device.told == ["INTENT_PROGRESS"] and not call.view.streams
            call.app.say(pcm(250), "audio_end")
            await until(lambda: call.bridge.phase == "listening")
            assert call.device.told[1:5] == ["INTENT_END", "TTS_START", "TTS_END", "RUN_END"]
            assert call.device.heard == [pcm(450)]

    run(scenario, caplog)


@pytest.mark.parametrize("connected", [True, False])
@pytest.mark.parametrize("failure", ["error", None, "malformed"])
def test_a_reply_that_gets_no_audio_ends_on_the_device_first(
        integration, caplog, failure, connected):
    """An error in the middle of a reply would leave Voice PE a timer that stops its next
    conversation, and a player that is stopped before it has connected would leave it thinking."""
    async def scenario():
        async with request(integration) as call:
            if connected:
                await waiting(call)
            else:
                call.device.reachable.clear()
                call.app.say("synthesizing")
                await until(lambda: call.bridge.player_waits)
            # What there is of the reply is no word yet, and the bridge gives up on half a sample.
            call.app.say(pcm(200), b"\0" if failure == "malformed" else failure)
            if not connected:
                await asyncio.sleep(0.02)
                assert call.binding.call is not None and call.device.ring != "error"
                call.device.reachable.set()
            await ended(call)
            assert call.device.heard == [bytes(12_000)]  # A moment of silence.
            assert call.device.ring == ("off" if failure is None else "error")
            assert not call.device.continued and not call.device.stops

    run(scenario, caplog)
    [closed] = marked(caplog, "bridge_closed")
    assert closed.endswith("phase=hushing")


def test_a_device_that_never_reports_the_end_is_stopped(integration, caplog, monkeypatch):
    async def scenario():
        async with request(integration) as call:
            await waiting(call)
            monkeypatch.setattr(sys.modules["bratan_voice_stubbed.bridge"], "HUSH_SECONDS", 0.05)
            monkeypatch.setattr(call.device, "finished", AsyncMock())
            call.app.say("error")
            await ended(call)
            assert call.device.stops == 1 and call.device.ring == "error"
            call.device.state, call.device.timer = "idle", False

    run(scenario, caplog)


@pytest.mark.parametrize("word", [True, False])
def test_a_reply_stopped_by_hand_before_it_sounds_ends_the_call(integration, caplog, word):
    async def scenario():
        async with request(integration) as call:
            await waiting(call)
            await (call.device.hears_wake_word() if word else call.device.press_button())
            await ended(call)
            await until(lambda: "stop" in call.app.told)
            assert call.app.told[-2:] == ["playback_finished", "stop"]
            assert not call.device.heard and call.device.ring == "off"

    run(scenario, caplog)
    [stopped] = marked(caplog, "reply_stopped_on_device")
    assert stopped.endswith(' word="Example"' if word else " word=none")
    assert "played_ms=0 " in (stopped if word else marked(caplog, "reply_cut_short")[0])


def test_a_player_that_gives_up_leaves_the_conversation_open(integration, caplog):
    async def scenario():
        async with request(integration) as call:
            await waiting(call)
            call.device.stop_player()  # Not by hand: the device goes on with the conversation.
            await until(lambda: call.bridge.phase == "listening")
            await until(lambda: "listen" in call.app.told)
            assert call.app.told == ["playback_finished", "listen"]
            await asyncio.sleep(0.6)
            assert call.binding.call is call.bridge

    run(scenario, caplog)


def test_a_stop_that_crosses_the_reply_ends_it(integration, caplog):
    """The device was still thinking when its stop left, and has the reply when it arrives."""
    async def scenario():
        async with request(integration) as call:
            await waiting(call)
            await call.device.subscription["handle_stop"](True)
            await ended(call)
            assert not call.device.continued and call.device.ring == "off"

    run(scenario, caplog)


@pytest.mark.parametrize("offline", [True, False])
def test_a_speaker_that_is_detached_waits_for_no_report(integration, caplog, offline):
    module, _ = integration

    async def scenario():
        async with request(integration) as call:
            await waiting(call)
            if offline:
                call.device.offline = sys.modules["aioesphomeapi"].APIConnectionError()
                call.device.player.cancel()
            await call.speakers.configure(settings())
            await ended(call)
            call.device.state, call.device.timer = "idle", False

    run(scenario, caplog)


def test_a_reminder_is_announced_with_its_audio(integration, caplog):
    async def scenario():
        async with request(integration) as call:
            call.bridge.announcing = True
            call.app.say("synthesizing", pcm(100))
            await until(lambda: call.bridge.reply_bytes)
            assert not call.bridge.player_waits and not call.device.told
            call.bridge.announcing = False

    run(scenario, caplog)


def test_a_stop_word_during_the_reply_still_stops_it(integration, caplog):
    async def scenario():
        async with request(integration) as call:
            await waiting(call)
            call.app.say(pcm(450))
            await until(lambda: call.device.ring == "replying")
            call.device.binding.device_log(SimpleNamespace(message=STOP_HEARD))
            await call.device.press_button()
            await ended(call)
            assert call.device.ring == "off"

    run(scenario, caplog)
    [stopped] = marked(caplog, "reply_stopped_on_device")
    assert stopped.endswith(' word="Stop"')


# Words that play while the reply is still being written.

WORDS = pcm(900, 500)
AHEAD = spoken_first(WORDS)
AHEAD_MS = len(AHEAD) // 48


def test_words_ahead_of_a_reply_play_while_the_device_still_thinks(integration, caplog):
    async def scenario():
        async with request(integration) as call:
            assert call.app.sent[0]["asides"] is True
            call.app.say(aside(WORDS))
            await until(lambda: call.device.connected.is_set() and call.device.sound)
            # All of the words have reached the player; the device shows no reply yet.
            assert call.device.sound == AHEAD and call.device.ring == "thinking"
            assert call.device.told == ["INTENT_END", "TTS_END"] and call.bridge.player_waits
            call.app.say("synthesizing", pcm(200))
            await until(lambda: call.bridge.reply_bytes)
            await asyncio.sleep(0.01)
            assert call.device.sound == AHEAD and call.device.ring == "thinking"
            call.app.say(pcm(200))
            await until(lambda: call.device.ring == "replying")
            assert call.device.told[2:] == ["INTENT_PROGRESS", "TTS_START", "RUN_END"]
            assert call.bridge.reply_ms == 400
            call.app.say(pcm(50, 3000), "audio_end")
            await until(lambda: call.bridge.phase == "listening")
            assert call.device.heard == [AHEAD + pcm(400) + pcm(50, 3000)]
            # The next reply has no words ahead of it.
            call.app.say("speech_started", "processing", "reply")
            await until(lambda: call.bridge.phase == "buffering")
            await waiting(call)
            began = asyncio.get_running_loop().time()
            call.app.say(pcm(450), "audio_end")
            await until(lambda: call.device.heard[1:])
            assert call.device.heard[1] == pcm(450)
            assert (call.bridge.playing_at - began) * 1000 < 200

    run(scenario, caplog)
    [words] = marked(caplog, "stream_aside")
    assert f"audio_ms={AHEAD_MS} " in words
    first, _ = marked(caplog, "stream_first_bytes")
    assert "buffered_ms=400" in first and "stream_stall" not in caplog.text
    assert "audio_ms=900" in marked(caplog, "aside_received")[0]


@pytest.mark.parametrize("player", ["waits already", "connects after the reply is there"])
def test_a_reply_begins_when_the_words_ahead_of_it_have_ended(
        integration, caplog, player):
    """Bratan hears when the reply itself begins, and a reply stopped by hand is seen as such."""
    async def scenario():
        async with request(integration) as call:
            if player != "waits already":
                call.device.reachable.clear()
            began = asyncio.get_running_loop().time()
            call.app.say(aside(WORDS))
            if player == "waits already":
                await until(lambda: call.device.connected.is_set() and call.device.sound)
            call.app.say("synthesizing", pcm(1000), "audio_end")
            await until(lambda: call.device.ring == "replying")
            call.device.reachable.set()
            await until(lambda: call.bridge.playing_at is not None)
            begins = AHEAD_MS + (100 if player == "waits already" else 0)
            assert 0 <= (call.bridge.playing_at - began) * 1000 - begins < 60
            await until(lambda: "listen" in call.app.told)
            [playing] = [item for item in call.app.told if isinstance(item, dict)]
            assert playing["type"] == "reply_playing" and 0 <= playing["ms"] - begins < 100

    run(scenario, caplog)
    # The device model plays in no time, as if the player had stopped during the words.
    [cut] = marked(caplog, "reply_cut_short")
    assert int(cut.partition("played_ms=")[2].split()[0]) < 0 and "audio_ms=1000" in cut


@pytest.mark.parametrize("failure", ["error", None])
def test_a_reply_that_does_not_come_leaves_the_words_whole(integration, caplog, failure):
    async def scenario():
        async with request(integration) as call:
            call.app.say(aside(WORDS))
            await until(lambda: call.device.connected.is_set() and call.device.sound)
            call.app.say("synthesizing", pcm(200), failure)
            await ended(call)
            assert call.device.heard == [AHEAD + bytes(12_000)]
            assert call.device.ring == ("off" if failure is None else "error")
            assert not call.device.continued and not call.device.stops

    run(scenario, caplog)


def test_a_failed_reply_lets_the_words_ahead_of_it_end(integration, caplog, monkeypatch):
    async def scenario():
        async with request(integration) as call:
            call.app.say(aside(pcm(100)))
            await until(lambda: call.device.connected.is_set() and call.device.sound)
            monkeypatch.setattr(sys.modules["bratan_voice_stubbed.bridge"], "HUSH_SECONDS", 0.05)
            monkeypatch.setattr(call.device, "finished", AsyncMock())  # It never tells.
            started = asyncio.get_running_loop().time()
            call.app.say("error")
            await ended(call)
            waited = asyncio.get_running_loop().time() - started
            assert waited > len(spoken_first(pcm(100))) / 48_000
            assert call.device.stops == 1
            call.device.state, call.device.timer = "idle", False

    run(scenario, caplog)


@pytest.mark.parametrize("word", [True, False])
def test_words_stopped_by_hand_end_the_call(integration, caplog, word):
    async def scenario():
        async with request(integration) as call:
            call.app.say(aside(WORDS))
            await until(lambda: call.device.connected.is_set() and call.device.sound)
            await (call.device.hears_wake_word() if word else call.device.press_button())
            await ended(call)
            assert not call.device.heard and call.device.ring == "off"

    run(scenario, caplog)
    assert marked(caplog, "reply_stopped_on_device")


def test_a_player_that_waits_already_plays_the_words(integration, caplog):
    async def scenario():
        async with request(integration) as call:
            await waiting(call)
            began = asyncio.get_running_loop().time()
            call.app.say(aside(WORDS))
            await until(lambda: call.device.sound == AHEAD)
            assert call.device.told.count("TTS_END") == 1
            call.app.say(pcm(400), "audio_end")
            await until(lambda: call.device.heard)
            assert 0 <= (call.bridge.playing_at - began) * 1000 - AHEAD_MS - 100 < 60

    run(scenario, caplog)


def test_words_come_only_ahead_of_a_reply_that_a_player_waits_for(integration, caplog):
    async def scenario(prepare, **options):
        async with request(integration, **options) as call:
            assert call.app.sent[0]["asides"] is (not options)
            prepare(call)
            call.app.say(aside(WORDS), pcm(20))
            await until(lambda: call.bridge.reply_bytes)
            await asyncio.sleep(0.01)
            assert not call.bridge.aside_seconds and not call.device.told
            call.bridge.announcing = False

    def begun(call):
        call.app.say(pcm(20))

    def announces(call):
        call.bridge.announcing = True

    run(lambda: scenario(lambda call: None, early=False), caplog)
    run(lambda: scenario(begun), caplog)
    run(lambda: scenario(announces), caplog)
    assert not marked(caplog, "aside_received")


def test_only_words_ahead_of_a_reply_move_its_start(integration, caplog):
    """How much of a reply has played is counted from its handover, not from the player's report,
    which comes later."""
    async def scenario():
        async with request(integration, early=False) as call:
            call.device.reachable.clear()
            call.app.say(pcm(450))
            await until(lambda: call.bridge.published)
            published = call.bridge.published
            await asyncio.sleep(0.02)
            call.device.reachable.set()
            await until(lambda: call.bridge.playing_at)
            assert call.bridge.published == published < call.bridge.playing_at
            call.app.say("audio_end")

    run(scenario, caplog)


def test_a_player_waits_for_a_reply_as_long_as_it_takes(
        integration, caplog, monkeypatch):
    monkeypatch.setattr(integration[0], "STALL_ABANDON_SECONDS", 0.05)

    async def scenario():
        async with request(integration) as call:
            call.app.say(aside(WORDS))
            await until(lambda: call.device.connected.is_set() and call.device.sound)
            await asyncio.sleep(0.15)
            call.app.say(pcm(450))
            await until(lambda: call.device.ring == "replying")
            await asyncio.sleep(0.15)  # Once it plays, a reply that breaks off is given up.
            assert call.device.heard == [AHEAD + pcm(450)]

    run(scenario, caplog)
    assert len(marked(caplog, "stream_abandoned")) == 1


def test_the_longest_reply_fits_after_words(integration):
    audio = sys.modules["bratan_voice_stubbed.audio"]
    playback = audio.StreamingPlayback(400)
    assert playback.aside(WORDS) == len(AHEAD) / 48_000 and not playback.primed
    playback.append(bytes(audio.MAX_OUTPUT))
    with pytest.raises(ValueError):
        playback.append(bytes(2))
    for wrong in (b"", b"\0"):
        with pytest.raises(ValueError):
            audio.StreamingPlayback().aside(wrong)
