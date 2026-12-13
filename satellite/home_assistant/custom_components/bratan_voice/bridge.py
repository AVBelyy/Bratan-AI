"""Route a native ESPHome voice conversation to the Bratan socket."""

import asyncio
import json
import logging
from contextlib import suppress
from functools import partial
from time import monotonic
from uuid import uuid4

import aiohttp
from aioesphomeapi import APIConnectionError

from .audio import CAPTURE_BYTES_PER_MS, CaptureBuffer, LevelMeter, WakeClip, wake_levels

_LOGGER = logging.getLogger(__name__)
PROTOCOL = "bratan-satellite.v2"
CONNECT_TIMEOUT = 8
READY_TIMEOUT = 15
BUFFER_SECONDS = CONNECT_TIMEOUT + READY_TIMEOUT + 1
# Replies ask the device to continue the conversation itself, which reopens its microphone right
# after playback (ThirdReality waits 0.5 s by default). If the device has not done so by then, a
# silent announcement reopens it.
NATIVE_FOLLOW_UP_SECONDS = 1.5
# Playback that ends this much before the reply's length was stopped on the device.
EARLY_STOP_MS = 500


class BridgeCall:
    def __init__(self, client, url, token, tls, speaker, *, speaker_entity, wake_sound_ms=0,
                 wake_audio=None):
        self.client = client
        self.url = url
        self.token = token
        self.tls = tls
        self.speaker = speaker
        self.speaker_entity = speaker_entity
        self.wake_sound_ms = wake_sound_ms
        self.started = monotonic()
        self.call_id = uuid4().hex[:16]
        self.turn = 0
        self.stopped = asyncio.Event()
        self.audio = CaptureBuffer(BUFFER_SECONDS)
        self.phase = "listening"
        self.first_packet = False
        self.player_changes = 0
        self.reply_bytes = 0
        self.reply_complete = False
        self.published = None
        self.follow_up_timer = None
        self.meters = (LevelMeter(), LevelMeter())
        self.catching_up = True
        # A device that buffers its wake word (Voice PE 26.11+, when Home Assistant asks for it)
        # starts the stream with that audio on each channel: it is measured, not forwarded.
        self.wake_clip = None
        wake = {"speaker": speaker_entity}
        if wake_audio is not None:
            self.wake_clip = WakeClip(wake_audio.audio_bytes, wake_audio.audio_bytes2)
            wake.update(
                wake_audio_ms=f"{wake_audio.audio_bytes // CAPTURE_BYTES_PER_MS}/"
                              f"{wake_audio.audio_bytes2 // CAPTURE_BYTES_PER_MS}",
                probability=f"{wake_audio.probability:.2f}",
                cutoff=f"{wake_audio.probability_cutoff:.2f}",
            )
        self.mark("wake_received", **wake)

    def mark(self, event, *, turn=None, **fields):
        details = "".join(f" {key}={value}" for key, value in fields.items())
        _LOGGER.info(
            "voice call=%s turn=%d side=ha ms=%.0f event=%s%s", self.call_id,
            self.turn if turn is None else turn, (monotonic() - self.started) * 1000,
            event, details,
        )

    def feed(self, pcm, other=None):
        """Forward the enhanced microphone channel; also meter the second one if present.
        Voice PE's second channel carries speech at only ~10 RMS, too quiet to transcribe."""
        if self.wake_clip is not None:
            pcm = self.wake_clip.take(0, pcm)
            if other is not None:
                other = self.wake_clip.take(1, other)
            if self.wake_clip.complete:
                self.report_wake_clip()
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

    def resume(self):
        if self.phase != "follow_up" or self.stopped.is_set():
            return False
        self.cancel_follow_up()
        self.phase = "listening"
        self.first_packet = False
        self.mark("microphone_reopened")
        self.audio.control("listen")
        self.speaker.start(buffered_wake=False)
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
        self.phase = "playing"
        self.published = monotonic()
        self.speaker.publish(partial(self.mark, turn=self.turn))

    def player_state(self, state):
        if self.phase in ("playing", "follow_up") and self.player_changes < 8:
            self.player_changes += 1
            self.mark("player_state", phase=self.phase, state=state)

    def playback_finished(self, success):
        self.mark("device_announcement_finished", phase=self.phase, success=success)
        if self.phase != "playing":
            return
        self.speaker.release()
        self.phase = "follow_up"
        self.audio.control("playback_finished")
        # ESPHome reports completion both after the end of the reply and after a local stop.
        audio_ms = self.reply_bytes * 1000 // (24_000 * 2)
        played_ms = round((monotonic() - self.published) * 1000)
        if not success:
            self.request_follow_up("playback_failed")
        elif not self.reply_complete or played_ms < audio_ms - EARLY_STOP_MS:
            # A local stop (stop word, button or wake word during the reply) ends the call.
            self.mark("reply_stopped_on_device", played_ms=played_ms, audio_ms=audio_ms)
            self.stopped.set()
        else:
            self.mark("follow_up_native_wait", played_ms=played_ms, audio_ms=audio_ms)
            self.follow_up_timer = asyncio.get_running_loop().call_later(
                NATIVE_FOLLOW_UP_SECONDS, self.request_follow_up)

    async def capture(self, socket):
        sent = 0
        while True:
            packet = await self.audio.read()
            if isinstance(packet, str):
                await socket.send_str(packet)
            elif self.phase == "listening":
                for start in range(0, len(packet), 7680):
                    if self.phase != "listening":
                        break
                    await socket.send_bytes(packet[start:start + 7680])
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
                        self.reply_bytes = 0
                        self.reply_complete = False
                        self.mark("reply_received", format=self.speaker.format)
                        self.speaker.play(event["value"])
                    case "audio_end":
                        self.reply_complete = True
                        self.mark("reply_audio_complete",
                                  audio_ms=self.reply_bytes * 1000 // (24_000 * 2))
                        self.speaker.end_reply()
                        if self.phase == "buffering":
                            self.publish()
                    case "no_speech":
                        self.phase = "follow_up"
                        self.mark("no_speech")
                        self.report_levels()
                        self.speaker.request_follow_up(partial(self.mark, turn=self.turn))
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
        try:
            await socket.send_json({
                "type": "wake", "confidence": 500, "call_id": self.call_id,
                "speaker_entity": self.speaker_entity,
                "wake_sound_ms": self.wake_sound_ms,
            })
            self.mark("nominated")
            event = await socket.receive_json(timeout=READY_TIMEOUT)
            if event.get("type") == "skip":
                self.mark("skipped")
                return
            if event.get("type") != "ready" or socket.protocol != PROTOCOL:
                raise ConnectionError("Bratan did not accept the turn-based speaker call")
            self.mark("app_ready", queued_mic_ms=self.audio.duration_ms)
            capture = asyncio.create_task(self.capture(socket))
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
                with suppress(aiohttp.ClientError, OSError, TimeoutError):
                    async with asyncio.timeout(1):
                        await socket.send_str("stop")
        finally:
            with suppress(aiohttp.ClientError, OSError, TimeoutError):
                await socket.close()

    async def run(self):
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
            for task in (exchange, stop):
                task.cancel()
            await asyncio.gather(exchange, stop, return_exceptions=True)
            if self.phase == "listening":
                self.report_levels()
            if self.wake_clip is not None:
                self.report_wake_clip()
            self.mark("bridge_closed", phase=self.phase)
            self.speaker.finish()
