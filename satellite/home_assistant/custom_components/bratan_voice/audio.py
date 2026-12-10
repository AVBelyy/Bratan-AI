"""Bounded microphone buffering, PCM conversion and paced speaker playback."""

import asyncio
import struct
import sys
from array import array

CAPTURE_RATE = 16_000
LIVE_RATE = 24_000
SAMPLE_BYTES = 2
FRAME = LIVE_RATE * SAMPLE_BYTES // 25  # 40 ms
MAX_OUTPUT = LIVE_RATE * SAMPLE_BYTES * 20


def wav_header(length: int) -> bytes:
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI", b"RIFF", length + 36, b"WAVE", b"fmt ", 16, 1, 1,
        LIVE_RATE, LIVE_RATE * SAMPLE_BYTES, SAMPLE_BYTES, 16, b"data", length,
    )


SILENCE = wav_header(FRAME) + bytes(FRAME)
# A WAV decoder can start before the end of a live stream is known. The connection
# closes at the real EOF. Keep the placeholder below signed RIFF size limits.
STREAM_HEADER = wav_header(LIVE_RATE * SAMPLE_BYTES * 3600)


class CaptureBuffer:
    """Hold the oldest available post-wake audio until Live can consume it."""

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

    async def read(self):
        pcm = await self.packets.get()
        self.queued_bytes -= len(pcm)
        return pcm


class CaptureResampler:
    """Convert native 16 kHz mono PCM to 24 kHz, preserving phase between packets."""

    def __init__(self):
        self.tail = array("h")

    def convert(self, pcm: bytes) -> bytes:
        if not pcm:
            return b""
        samples = array("h", pcm)
        if sys.byteorder != "little":
            samples.byteswap()
        self.tail.extend(samples)
        count = (len(self.tail) - 1) // 2
        result = array("h")
        for i in range(0, count * 2, 2):
            left, middle, right = self.tail[i], self.tail[i + 1], self.tail[i + 2]
            result.extend((left, (left + 2 * middle) // 3, (2 * middle + right) // 3))
        del self.tail[:count * 2]
        if sys.byteorder != "little":
            result.byteswap()
        return result.tobytes()


class Playback:
    """A single revocable announcement stream, paced close to wall-clock time."""

    def __init__(self):
        self.buffer = bytearray()
        self.ended = asyncio.Event()
        self.claimed = False

    def append(self, pcm: bytes) -> None:
        if self.ended.is_set():
            return
        if len(pcm) % 2 or len(self.buffer) + len(pcm) > MAX_OUTPUT:
            raise ValueError("Invalid or excessive Live playback audio")
        self.buffer.extend(pcm)

    def finish(self):
        self.ended.set()
        self.buffer.clear()

    async def frames(self):
        clock = asyncio.get_running_loop().time
        deadline = clock()
        yield STREAM_HEADER
        while not self.ended.is_set():
            data = bytes(self.buffer[:FRAME])
            del self.buffer[:FRAME]
            yield data or bytes(FRAME)
            duration = len(data) / (LIVE_RATE * SAMPLE_BYTES) if data else 0.04
            deadline = max(deadline + duration, clock() - 0.2)
            # A small priming buffer lets the player start while the model streams.
            delay = deadline - clock() - 0.2
            if delay > 0:
                try:
                    await asyncio.wait_for(self.ended.wait(), timeout=delay)
                except TimeoutError:
                    pass
