"""Route a native ESPHome voice conversation to the Bratan socket."""

import asyncio
import json
import logging
from contextlib import suppress
from time import monotonic

import aiohttp
from aioesphomeapi import APIConnectionError

from .audio import CaptureBuffer

_LOGGER = logging.getLogger(__name__)
PROTOCOL = "bratan-satellite.v2"
CONNECT_TIMEOUT = 8
READY_TIMEOUT = 15
BUFFER_SECONDS = CONNECT_TIMEOUT + READY_TIMEOUT + 1


class BridgeCall:
    def __init__(self, client, url, token, tls, speaker):
        self.client = client
        self.url = url
        self.token = token
        self.tls = tls
        self.speaker = speaker
        self.started = monotonic()
        self.stopped = asyncio.Event()
        self.audio = CaptureBuffer(BUFFER_SECONDS)
        self.phase = "listening"

    def feed(self, pcm):
        if self.phase == "listening" and not self.stopped.is_set() and not self.audio.offer(pcm):
            _LOGGER.warning("Bratan speaker microphone buffer rejected an audio packet")
            self.speaker.error()
            self.stopped.set()

    def resume(self):
        if self.phase != "follow_up" or self.stopped.is_set():
            return False
        self.speaker.release()
        self.phase = "listening"
        self.audio.control("listen")
        self.speaker.start(buffered_wake=False)
        return True

    def playback_finished(self):
        if self.phase != "playing":
            return
        self.speaker.release()
        self.phase = "follow_up"
        self.audio.control("playback_finished")
        # ESPHome reports playback completion both after EOF and after local
        # stop. Reopen the native microphone in either case.
        self.speaker.request_follow_up()

    async def capture(self, socket):
        while True:
            packet = await self.audio.read()
            if isinstance(packet, str):
                await socket.send_str(packet)
            elif self.phase == "listening":
                for start in range(0, len(packet), 7680):
                    if self.phase != "listening":
                        break
                    await socket.send_bytes(packet[start:start + 7680])

    async def receive(self, socket):
        async for message in socket:
            if message.type is aiohttp.WSMsgType.BINARY:
                if self.phase == "buffering":
                    self.speaker.append(message.data)
            elif message.type is aiohttp.WSMsgType.TEXT:
                event = json.loads(message.data)
                match event.get("type"):
                    case "speech_started":
                        self.speaker.speech_started()
                    case "processing":
                        self.phase = "processing"
                        self.audio.clear()
                        self.speaker.processing()
                    case "reply":
                        self.phase = "buffering"
                        self.speaker.play(event["value"])
                    case "audio_end":
                        self.phase = "playing"
                        self.speaker.complete()
                    case "no_speech":
                        self.phase = "follow_up"
                        self.speaker.request_follow_up()
                    case "error":
                        self.speaker.error()
                        _LOGGER.warning("Bratan speaker call failed: %s", event.get("value"))
                        return
                    case "closed":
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
            await socket.send_json({"type": "wake", "confidence": 500})
            event = await socket.receive_json(timeout=READY_TIMEOUT)
            if event.get("type") == "skip":
                return
            if event.get("type") != "ready" or socket.protocol != PROTOCOL:
                raise ConnectionError("Bratan did not accept the turn-based speaker call")
            _LOGGER.debug(
                "Bratan speaker ready after %.0f ms with %d ms of microphone audio queued",
                (monotonic() - self.started) * 1000, self.audio.duration_ms,
            )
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
            _LOGGER.warning("Bratan speaker call ended (%s)", type(error).__name__)
            self.speaker.error()
        finally:
            self.stopped.set()
            for task in (exchange, stop):
                task.cancel()
            await asyncio.gather(exchange, stop, return_exceptions=True)
            self.speaker.finish()
