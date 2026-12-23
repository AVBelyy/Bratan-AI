"""Route a native ESPHome voice conversation to the Bratan socket."""

import asyncio
import json
import logging
import re
from base64 import b64decode
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import partial
from time import monotonic
from uuid import uuid4

import aiohttp
from aioesphomeapi import APIConnectionError

from .audio import (
    CAPTURE_BYTES_PER_MS,
    LIVE_RATE,
    SAMPLE_BYTES,
    CaptureBuffer,
    LevelMeter,
    WakeClip,
    wake_levels,
)

_LOGGER = logging.getLogger(__name__)
PROTOCOL = "bratan-satellite.v2"
CONNECT_TIMEOUT = 8
READY_TIMEOUT = 15
BUFFER_SECONDS = CONNECT_TIMEOUT + READY_TIMEOUT + 1
# Replies ask the device to continue the conversation itself, which reopens its microphone right
# after playback, or after a delay the device is configured to wait. If the device has not done so
# by then, a silent announcement reopens it.
NATIVE_FOLLOW_UP_SECONDS = 1.5
# Playback that ends this much before the reply's length was cut short on the device.
EARLY_STOP_MS = 500
# A player that already waits for the reply starts it this long after its first audio. Voice PE
# reports playing 0.1 s after the first bytes of a reply it has just asked for.
PLAYER_START_SECONDS = 0.1
# A player that stops waiting for the reply was stopped by hand, unless the device continues the
# conversation this soon: Voice PE does within 0.15 s when its player gives up.
GAVE_UP_SECONDS = 0.5
# How long a device may take to finish a reply that ends without audio.
HUSH_SECONDS = 2
# ESPHome's microWakeWord logs each detection at debug level, and each prediction that its voice
# activity model vetoed, for as long as the prediction lasts.
DETECTED = re.compile(r"Detected '(?P<word>.+)' with sliding average probability is "
                      r"(?P<average>[0-9.]+) and max probability is (?P<peak>[0-9.]+)")
VAD_BLOCKED = re.compile(r"Wake word model predicts '(?P<word>.+)', but VAD model doesn't")
# Bratan's firmware adds how clearly the device heard the word it has just detected.
CLARITY = re.compile(r"Wake word clarity (?P<clarity>[0-9.]+) dB")
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
VAD_BLOCKED_LOG_SECONDS = 1
# A device logs its wake word this long or less before it starts the call.
WAKE_DETECTION_SECONDS = 2
# A device that sends its wake word audio waits for a verdict on the word: Voice PE for 2 s, then
# it shows an error. Without Bratan's verdict by this time the bridge accepts the word itself.
VERDICT_SECONDS = 1.6
# Microphone audio goes to Bratan in messages of at most this many bytes.
AUDIO_MESSAGE_BYTES = 7680
REASON = re.compile(r"[a-z_]{1,40}")


def number(text):
    """A number the device logged, such as "0.87"; None if there is none."""
    try:
        return float(text)
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class Detection:
    """A word that one of the device's wake word models heard, as the device logged it."""

    word: str
    average: str = ""
    peak: str = ""
    vad_blocked: bool = False
    clarity: str = ""

    def fields(self):
        fields = {"word": json.dumps(self.word, ensure_ascii=False)}
        if not self.vad_blocked:
            fields.update(average=self.average, max=self.peak)
        if self.clarity:
            fields.update(clarity_db=self.clarity)
        return fields


def device_detection(message):
    """The detection a line of the device's log reports, if any."""
    line = ANSI_ESCAPE.sub("", message.decode("utf-8", "replace"))
    if match := DETECTED.search(line):
        return Detection(match["word"], match["average"], match["peak"])
    if match := VAD_BLOCKED.search(line):
        return Detection(match["word"], vad_blocked=True)
    return None


def with_clarity(detection, message):
    """The detection with the clarity that a later line of the device's log tells, if it does."""
    match = CLARITY.search(message.decode("utf-8", "replace"))
    return replace(detection, clarity=match["clarity"]) if match else detection


def heard_wake_word(heard, phrase):
    """The device's detection of the wake phrase it has just called with, if it logged one."""
    if heard is None:
        return None
    logged, detection = heard
    if (monotonic() - logged > WAKE_DETECTION_SECONDS
            or detection.word.casefold() != phrase.strip().casefold()):
        return None
    return detection


class BridgeCall:
    """One call between a speaker and Bratan: opened by the wake word, or by Bratan to say a due
    reminder (announcement), which the device plays unprompted and then continues as a call.

    A wake word call streams to Bratan from the start, while Bratan chooses the speaker that
    heard the word best. A device that sent its wake word audio waits for a verdict on the word:
    Bratan's ready accepts it, a skip rejects it, and without either the bridge accepts it."""

    def __init__(self, client, url, token, tls, speaker, *, speaker_entity, wake_sound_ms=0,
                 accept_sound_ms=0, wake_word="", wake_audio=None, wake_detection=None,
                 announcement=None, vad=None):
        self.client = client
        self.url = url
        self.token = token
        self.tls = tls
        self.speaker = speaker
        self.speaker_entity = speaker_entity
        self.wake_sound_ms = wake_sound_ms
        self.vad = vad or {}  # This speaker's speech detection; empty keeps Bratan's defaults.
        self.started = monotonic()
        self.call_id = uuid4().hex[:16]
        self.turn = 0
        self.stopped = asyncio.Event()
        self.audio = CaptureBuffer(BUFFER_SECONDS)
        self.announcement = announcement
        # Until the reminder has played, its reply is handed over as a device announcement.
        self.announcing = announcement is not None
        self.phase = "announcing" if self.announcing else "listening"
        self.first_packet = False
        self.player_changes = 0
        # The device finished a reply that ended without audio, or will not tell the bridge.
        self.hushed = asyncio.Event()
        self.expect_reply()
        self.vad_blocked_logged = {}
        self.follow_up_timer = None
        self.meters = (LevelMeter(), LevelMeter())
        self.catching_up = True
        # A device that buffers its wake word (Voice PE 26.11+, when the bridge asks for it)
        # starts the stream with that audio on each channel. It goes to Bratan ahead of the
        # command, as the wake word clip, and the device waits for a verdict on the word.
        self.wake_clip = None
        self.verdict = None  # "pending" until the device is told whether its wake word stands
        self.verdict_timer = None
        # What the nomination tells Bratan about the wake word.
        self.wake = {"word": wake_word}
        if announcement is not None:
            self.mark("announcement_received", speaker=speaker_entity)
            return
        wake = {"speaker": speaker_entity}
        if wake_detection is not None:
            wake.update(wake_detection.fields())
            self.wake.update(average=number(wake_detection.average),
                             peak=number(wake_detection.peak))
            if wake_detection.clarity:
                self.wake.update(clarity=number(wake_detection.clarity))
        if wake_audio is not None:
            self.wake_clip = WakeClip(wake_audio.audio_bytes, wake_audio.audio_bytes2)
            self.verdict = "pending"
            # The device plays its wake sound, if any, once the word is accepted.
            self.wake.update(average=round(wake_audio.probability, 3),
                             cutoff=round(wake_audio.probability_cutoff, 3), clip=True,
                             sound_ms=accept_sound_ms)
            wake.update(
                wake_audio_ms=f"{wake_audio.audio_bytes // CAPTURE_BYTES_PER_MS}/"
                              f"{wake_audio.audio_bytes2 // CAPTURE_BYTES_PER_MS}",
                probability=f"{wake_audio.probability:.2f}",
                cutoff=f"{wake_audio.probability_cutoff:.2f}",
            )
        self.mark("wake_received", **wake)

    def expect_reply(self):
        """Forget the reply before."""
        self.reply_at = None  # When Bratan announced the reply.
        self.reply_bytes = 0
        self.reply_complete = False
        self.aside_seconds = 0.0  # How long the player says something else first.
        self.aside_end = 0.0  # When it will have said that.
        self.published = None  # When its audio was there for the player.
        self.player_ready = False  # The player has connected and waits for the audio.
        self.playing_at = None
        # When a reply that played to its end stops sounding, if the player reported playing.
        self.reply_end = None
        # A word the device acted on during the reply: it stopped the reply there.
        self.reply_word = None

    @property
    def player_waits(self) -> bool:
        """Whether the device has the URL of a reply whose audio is not there yet."""
        return self.phase == "buffering" and self.speaker.opened

    @property
    def reply_ms(self) -> int:
        """How long the reply received so far plays."""
        return self.reply_bytes * 1000 // (LIVE_RATE * SAMPLE_BYTES)

    def mark(self, event, *, turn=None, **fields):
        details = "".join(f" {key}={value}" for key, value in fields.items())
        _LOGGER.info(
            "voice call=%s turn=%d side=ha ms=%.0f event=%s%s", self.call_id,
            self.turn if turn is None else turn, (monotonic() - self.started) * 1000,
            event, details,
        )

    def feed(self, pcm, other=None):
        """Forward the enhanced microphone channel; also meter the second one if present.
        Voice PE's second channel is too quiet to transcribe; the wake word clip has both."""
        if self.wake_clip is not None:
            pcm = self.wake_clip.take(0, pcm)
            if other is not None:
                other = self.wake_clip.take(1, other)
            if self.wake_clip.complete:
                clip = self.report_wake_clip()
                if self.phase == "listening" and not self.stopped.is_set():
                    self.audio.control(clip)  # Bratan hears the wake word ahead of the command.
        if self.phase != "listening" or self.stopped.is_set() or not pcm:
            return
        if not self.first_packet:
            self.first_packet = True
            self.mark("microphone_pcm", turn=self.turn + 1, channels=1 if other is None else 2)
        self.meters[0].add(pcm)
        if other is not None:
            self.meters[1].add(other)
        if not self.audio.offer(pcm):
            self.mark("microphone_buffer_rejected", bytes=len(pcm))
            self.speaker.error()
            self.stopped.set()

    def report_levels(self):
        """Half-second RMS of both microphone channels for the turn, without the audio."""
        self.mark("mic_levels", ch0=self.meters[0].report(), ch1=self.meters[1].report())

    def report_wake_clip(self):
        """How loud the wake word was over the background on each channel, without the audio.
        Voice PE's first channel has passed automatic gain control; the second has not."""
        clip, self.wake_clip = self.wake_clip, None
        fields = {"clip_ms": "/".join(str(len(audio) // CAPTURE_BYTES_PER_MS)
                                      for audio in clip.audio)}
        if not clip.complete:
            fields["incomplete"] = True
        for channel, audio in enumerate(clip.audio):
            if (levels := wake_levels(audio)) is not None:
                wake, background = levels
                fields[f"ch{channel}_wake_db"] = f"{wake:.1f}"
                fields[f"ch{channel}_background_db"] = f"{background:.1f}"
                fields[f"ch{channel}_clarity_db"] = f"{wake - background:.1f}"
        self.mark("wake_clip", **fields)
        return clip

    def wake_verdict(self, accepted, reason):
        """Tell a device that sent its wake word audio whether the word stands, once."""
        if self.verdict != "pending":
            return
        self.verdict = "accepted" if accepted else "rejected"
        if self.verdict_timer is not None:
            self.verdict_timer.cancel()
            self.verdict_timer = None
        self.mark("wake_word_accepted" if accepted else "wake_word_rejected", reason=reason)
        if accepted:
            self.speaker.accept_wake_word()
        else:
            self.speaker.reject_wake_word()

    def verdict_timeout(self):
        self.verdict_timer = None
        if not self.stopped.is_set():
            self.wake_verdict(True, "no_verdict")

    def resume(self):
        if self.phase != "follow_up" or self.stopped.is_set():
            return False
        self.cancel_follow_up()
        self.phase = "listening"
        self.first_packet = False
        self.mark("microphone_reopened")
        if self.reply_end is not None:
            # How much of the reply may still play into the reopened microphone. An app that
            # does not know this report ignores it.
            tail = round((self.reply_end - monotonic()) * 1000)
            self.reply_end = None
            self.audio.control(json.dumps({"type": "reply_tail", "ms": tail}))
        self.audio.control("listen")
        self.speaker.start()
        return True

    def cancel_follow_up(self):
        if self.follow_up_timer is not None:
            self.follow_up_timer.cancel()
            self.follow_up_timer = None

    def request_follow_up(self, reason="native_timeout"):
        self.follow_up_timer = None
        if self.phase == "follow_up" and not self.stopped.is_set():
            self.mark("follow_up_announcement", reason=reason)
            self.speaker.request_follow_up(partial(self.mark, turn=self.turn))

    def publish(self):
        """Enough of the reply's audio is there to play it, or all of it."""
        waited, self.phase = self.player_waits, "playing"
        self.published = max(monotonic(), self.aside_end)
        if waited:
            self.speaker.begin()
            if self.player_ready:
                self.note_playing(self.published + PLAYER_START_SECONDS)
        elif self.announcing:
            # The device is idle: it plays the reminder unprompted, then opens its microphone.
            self.speaker.announce(partial(self.mark, turn=self.turn), self.announcement_failed)
        else:
            self.speaker.publish(partial(self.mark, turn=self.turn))

    def play_aside(self, pcm):
        """A few words while Bratan searches. The player goes on waiting for the reply, and the
        device goes on showing that it thinks."""
        self.mark("aside_received", audio_ms=len(pcm) * 1000 // (LIVE_RATE * SAMPLE_BYTES))
        self.aside_seconds = self.speaker.aside(pcm)
        self.connect_player()
        if self.player_ready:
            self.aside_end = monotonic() + self.aside_seconds

    def connect_player(self):
        """Give the device the reply's URL ahead of its audio, if its player waits for that."""
        if self.speaker.early and not self.speaker.opened:
            self.speaker.publish(partial(self.mark, turn=self.turn), early=True)

    def announcement_failed(self, reason):
        """The device did not play the reminder: Bratan delivers it another way."""
        if not self.announcing or self.phase not in ("buffering", "playing"):
            return
        self.announcing = False
        self.mark("announcement_failed", reason=reason)
        self.speaker.release()
        self.phase = "announcement_failed"
        self.audio.control("playback_failed")

    def player_state(self, state):
        waits = self.player_waits
        if (waits or self.phase in ("playing", "follow_up")) and self.player_changes < 8:
            self.player_changes += 1
            self.mark("player_state", phase=self.phase, state=state)
        if state != "playing":
            return
        reply = monotonic() + self.aside_seconds
        if waits:
            self.player_ready, self.aside_end = True, reply
        elif self.phase == "playing" and self.playing_at is None:
            if self.aside_seconds:
                self.published = reply
            self.note_playing(reply)

    def note_playing(self, at):
        """The player plays the reply from this moment on."""
        self.playing_at = at
        if self.announcing:
            # Heard at least in part, even if a stop word ends the call before it finishes.
            self.audio.control("playback_started")
        elif self.reply_at is not None:
            ms = round((at - self.reply_at) * 1000)
            self.mark("reply_playing", after_reply_ms=ms)
            # An app that does not know this report ignores it.
            self.audio.control(json.dumps({"type": "reply_playing", "ms": ms}))

    def device_word(self, detection):
        """Log a word that the device's wake word models heard during the call. Unless its voice
        activity model vetoed it, the device stops its voice assistant, and with it the reply."""
        now = monotonic()
        if detection.vad_blocked:
            logged = self.vad_blocked_logged.get(detection.word)
            if logged is not None and now - logged < VAD_BLOCKED_LOG_SECONDS:
                return
            self.vad_blocked_logged[detection.word] = now
        fields = detection.fields()
        fields["phase"] = self.phase
        if self.phase == "playing" and self.playing_at is not None:
            fields["reply_ms"] = round((now - self.playing_at) * 1000)
        self.mark("device_word_vad_blocked" if detection.vad_blocked else "device_word", **fields)
        if (self.phase == "playing" or self.player_waits) and not detection.vad_blocked:
            self.reply_word = detection.word

    def playback_finished(self, success):
        self.mark("device_announcement_finished", phase=self.phase, success=success)
        if self.phase == "hushing":
            self.speaker.release()
            self.hushed.set()
        waited = self.player_waits
        if self.phase != "playing" and not waited:
            return
        if self.announcing:
            if not success:
                self.announcement_failed("device_failed")
                return
            self.announcing = False
        self.speaker.release()
        self.phase = "follow_up"
        self.audio.control("playback_finished")
        # ESPHome reports completion both after the end of the reply and after a local stop.
        audio_ms = self.reply_ms
        played_ms = 0 if waited else round((monotonic() - self.published) * 1000)
        if not success:
            self.request_follow_up("playback_failed")
        elif self.reply_word is not None:
            # The stop word or the wake word stopped the reply and the conversation on the device.
            self.mark("reply_stopped_on_device", played_ms=played_ms, audio_ms=audio_ms,
                      word=json.dumps(self.reply_word, ensure_ascii=False))
            self.stopped.set()
        elif not self.reply_complete or played_ms < audio_ms - EARLY_STOP_MS:
            # Cut short without a word: by the button, or the player gave up. A device that was
            # stopped does not continue the conversation; otherwise it reopens its microphone.
            self.mark("reply_cut_short", played_ms=played_ms, audio_ms=audio_ms)
            self.follow_up_timer = asyncio.get_running_loop().call_later(
                GAVE_UP_SECONDS if waited else NATIVE_FOLLOW_UP_SECONDS,
                self.end_unless_continued)
        else:
            # Voice PE reports the end before its last audio has played (by 160–270 ms).
            if self.playing_at is not None:
                self.reply_end = self.playing_at + audio_ms / 1000
            self.mark("follow_up_native_wait", played_ms=played_ms, audio_ms=audio_ms)
            self.follow_up_timer = asyncio.get_running_loop().call_later(
                NATIVE_FOLLOW_UP_SECONDS, self.request_follow_up)

    def end_unless_continued(self):
        self.follow_up_timer = None
        if self.phase == "follow_up" and not self.stopped.is_set():
            self.mark("reply_stopped_on_device", word="none")
            self.stopped.set()

    async def hush(self):
        """The call ends while the player waits for the reply's audio. The device finishes the
        reply first: an error in the middle of it would leave the device a timer that stops its
        next conversation."""
        self.phase = "hushing"
        self.speaker.hush()
        with suppress(TimeoutError):
            async with asyncio.timeout(max(0, self.aside_end - monotonic()) + HUSH_SECONDS):
                await self.hushed.wait()

    async def capture(self, socket):
        sent = 0
        while True:
            packet = await self.audio.read()
            if isinstance(packet, str):
                await socket.send_str(packet)
            elif isinstance(packet, WakeClip):
                # The wake word clip: its size on each channel, then the first channel's audio
                # and the second's.
                await socket.send_str(json.dumps(
                    {"type": "wake_clip", "bytes": [len(audio) for audio in packet.audio]}))
                for audio in packet.audio:
                    for start in range(0, len(audio), AUDIO_MESSAGE_BYTES):
                        await socket.send_bytes(bytes(audio[start:start + AUDIO_MESSAGE_BYTES]))
            elif self.phase == "listening":
                for start in range(0, len(packet), AUDIO_MESSAGE_BYTES):
                    if self.phase != "listening":
                        break
                    await socket.send_bytes(packet[start:start + AUDIO_MESSAGE_BYTES])
                sent += len(packet)
                if self.catching_up and not self.audio.queued_bytes:
                    # Audio queued while Bratan connected and chose a speaker has been sent: from
                    # here on the microphone reaches Bratan as it is captured.
                    self.catching_up = False
                    self.mark("mic_backlog_drained", sent_ms=sent // CAPTURE_BYTES_PER_MS)

    async def receive(self, socket):
        async for message in socket:
            if message.type is aiohttp.WSMsgType.BINARY:
                # Reply audio streams in while the player may already be playing it.
                if self.phase in ("buffering", "playing") and self.speaker.receiving:
                    if not self.reply_bytes:
                        self.mark("reply_first_audio")
                    self.reply_bytes += len(message.data)
                    self.speaker.append(message.data)
                    if self.phase == "buffering" and self.speaker.ready():
                        self.publish()
            elif message.type is aiohttp.WSMsgType.TEXT:
                event = json.loads(message.data)
                match event.get("type"):
                    case "speech_started":
                        self.turn += 1
                        self.player_changes = 0
                        self.mark("speech_started")
                        self.speaker.speech_started()
                    case "processing":
                        self.phase = "processing"
                        self.mark("processing")
                        self.report_levels()
                        self.audio.clear()
                        self.speaker.processing()
                    case "reply":
                        self.phase = "buffering"
                        self.expect_reply()
                        self.reply_at = monotonic()
                        self.mark("reply_received", format=self.speaker.format)
                        self.speaker.play(event["value"])
                    case "synthesizing" if self.phase == "buffering" and not self.announcing:
                        self.speaker.synthesizing()
                        self.connect_player()  # The reply's speech is on its way.
                    case "aside" if (self.phase == "buffering" and self.speaker.early
                                     and not self.announcing and not self.reply_bytes):
                        self.play_aside(b64decode(event["value"]))
                    case "audio_end":
                        self.reply_complete = True
                        self.mark("reply_audio_complete", audio_ms=self.reply_ms)
                        self.speaker.end_reply()
                        if self.phase == "buffering":
                            self.publish()
                    case "error":
                        self.speaker.error()
                        self.mark("app_error", phase=self.phase)
                        return
                    case "closed":
                        self.mark("app_closed", phase=self.phase)
                        return
            elif message.type is aiohttp.WSMsgType.ERROR:
                raise ConnectionError("Bratan speaker socket closed with an error")

    async def exchange(self):
        async with asyncio.timeout(CONNECT_TIMEOUT):
            socket = await self.client.ws_connect(
                self.url, headers={"Authorization": "Bearer " + self.token},
                protocols=(PROTOCOL,), ssl=self.tls, heartbeat=15, max_msg_size=512 * 1024,
                timeout=aiohttp.ClientWSTimeout(ws_close=1),
            )
        capture = None
        try:
            if self.announcement is not None:
                await socket.send_json({
                    "type": "announce", "announcement": self.announcement,
                    "call_id": self.call_id, "speaker_entity": self.speaker_entity,
                    "vad": self.vad, "asides": self.speaker.early,
                })
            else:
                await socket.send_json({
                    "type": "wake", "confidence": 500, "call_id": self.call_id,
                    "speaker_entity": self.speaker_entity,
                    "wake_sound_ms": self.wake_sound_ms, "vad": self.vad, "wake": self.wake,
                    # Whether its player can say a few words and then wait for the reply.
                    "asides": self.speaker.early,
                })
                if self.wake.get("clip"):
                    # Bratan reads the wake word clip and the start of the command while it
                    # chooses a speaker.
                    capture = asyncio.create_task(self.capture(socket))
            self.mark("nominated")
            event = await socket.receive_json(timeout=READY_TIMEOUT)
            if event.get("type") == "skip":
                # Another speaker heard the word better, Bratan is busy, or it declined the word.
                reason = event.get("reason")
                reason = (reason if isinstance(reason, str) and REASON.fullmatch(reason)
                          else "skip")
                self.mark("skipped", reason=reason)
                self.wake_verdict(False, reason)
                return
            if event.get("type") != "ready" or socket.protocol != PROTOCOL:
                raise ConnectionError("Bratan did not accept the turn-based speaker call")
            self.mark("app_ready", queued_mic_ms=self.audio.duration_ms)
            self.wake_verdict(True, "bratan")
            capture = capture or asyncio.create_task(self.capture(socket))
            receive = asyncio.create_task(self.receive(socket))
            try:
                done, _ = await asyncio.wait(
                    {capture, receive}, return_when=asyncio.FIRST_COMPLETED,
                )
                for task in done:
                    task.result()
            finally:
                for task in (capture, receive):
                    task.cancel()
                await asyncio.gather(capture, receive, return_exceptions=True)
                capture = None
                with suppress(aiohttp.ClientError, OSError, TimeoutError):
                    async with asyncio.timeout(1):
                        await socket.send_str("stop")
        finally:
            if capture is not None:
                capture.cancel()
                await asyncio.gather(capture, return_exceptions=True)
            with suppress(aiohttp.ClientError, OSError, TimeoutError):
                await socket.close()

    async def run(self):
        if self.verdict == "pending":
            self.verdict_timer = asyncio.get_running_loop().call_later(
                max(0.0, VERDICT_SECONDS - (monotonic() - self.started)), self.verdict_timeout)
        exchange = asyncio.create_task(self.exchange())
        stop = asyncio.create_task(self.stopped.wait())
        try:
            done, _ = await asyncio.wait({exchange, stop}, return_when=asyncio.FIRST_COMPLETED)
            if exchange in done:
                exchange.result()
        except (
            APIConnectionError, aiohttp.ClientError, OSError, TimeoutError, ValueError, TypeError,
        ) as error:
            self.mark("bridge_error", phase=self.phase, error=type(error).__name__)
            self.speaker.error()
        finally:
            self.stopped.set()
            self.cancel_follow_up()
            if self.verdict_timer is not None:
                self.verdict_timer.cancel()
                self.verdict_timer = None
            for task in (exchange, stop):
                task.cancel()
            await asyncio.gather(exchange, stop, return_exceptions=True)
            if self.phase == "listening":
                self.report_levels()
            if self.wake_clip is not None:
                self.report_wake_clip()
            if self.player_waits and not self.speaker.replaced:
                await self.hush()
            self.mark("bridge_closed", phase=self.phase)
            self.speaker.finish()
