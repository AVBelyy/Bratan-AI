"""Bounded microphone buffering and complete native announcement audio."""

import asyncio
import struct

CAPTURE_RATE = 16_000
LIVE_RATE = 24_000
SAMPLE_BYTES = 2
FRAME = LIVE_RATE * SAMPLE_BYTES // 25  # 40 ms
MAX_OUTPUT = LIVE_RATE * SAMPLE_BYTES * 100


def wav_header(length: int) -> bytes:
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI", b"RIFF", length + 36, b"WAVE", b"fmt ", 16, 1, 1,
        LIVE_RATE, LIVE_RATE * SAMPLE_BYTES, SAMPLE_BYTES, 16, b"data", length,
    )


SILENCE = wav_header(FRAME) + bytes(FRAME)


class CaptureBuffer:
    """Hold the oldest available post-wake audio until Bratan can consume it."""

    def __init__(self, seconds: int):
        self.limit = CAPTURE_RATE * SAMPLE_BYTES * seconds
        self.queued_bytes = 0
        self.packets = asyncio.Queue()

    @property
    def duration_ms(self):
        return self.queued_bytes * 1000 // (CAPTURE_RATE * SAMPLE_BYTES)

    def offer(self, pcm: bytes) -> bool:
        if not pcm:
            return True
        if len(pcm) % SAMPLE_BYTES or self.queued_bytes + len(pcm) > self.limit:
            return False
        self.packets.put_nowait(pcm)
        self.queued_bytes += len(pcm)
        return True

    def control(self, event):
        self.packets.put_nowait(event)

    def clear(self):
        while not self.packets.empty():
            self.packets.get_nowait()
        self.queued_bytes = 0

    async def read(self):
        packet = await self.packets.get()
        if isinstance(packet, bytes):
            self.queued_bytes -= len(packet)
        return packet


class Playback:
    """Collect the full PCM before publishing an immutable announcement."""

    def __init__(self):
        self.buffer = bytearray()

    def append(self, pcm: bytes) -> None:
        if not pcm or len(pcm) % 2 or len(self.buffer) + len(pcm) > MAX_OUTPUT:
            raise ValueError("Invalid or excessive Bratan playback audio")
        self.buffer.extend(pcm)

    def complete(self) -> bytes:
        length = len(self.buffer)
        if not length:
            raise ValueError("Bratan sent an empty reply")
        return wav_header(length) + self.buffer
