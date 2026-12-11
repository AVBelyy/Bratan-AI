"""Bounded microphone buffering, PCM conversion and paced speaker playback."""

import asyncio
import struct

CAPTURE_RATE = 16_000
LIVE_RATE = 24_000
SAMPLE_BYTES = 2
FRAME = LIVE_RATE * SAMPLE_BYTES // 25  # 40 ms
MAX_OUTPUT = LIVE_RATE * SAMPLE_BYTES * 20
INITIAL_CAF_AUDIO = LIVE_RATE * SAMPLE_BYTES * 3 // 5
INITIAL_CAF_WAIT = 0.45


def wav_header(length: int) -> bytes:
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI", b"RIFF", length + 36, b"WAVE", b"fmt ", 16, 1, 1,
        LIVE_RATE, LIVE_RATE * SAMPLE_BYTES, SAMPLE_BYTES, 16, b"data", length,
    )


SILENCE = wav_header(FRAME) + bytes(FRAME)
# A WAV decoder can start before the end of a live stream is known. The connection
# closes at the real EOF. Keep the placeholder below signed RIFF size limits.
STREAM_HEADER = wav_header(LIVE_RATE * SAMPLE_BYTES * 3600)
# CAF describes the PCM before the data and supports an indefinite-length chunk.
# FFmpeg can start decoding it without the several seconds of WAV probing.
CAF_STREAM_HEADER = struct.pack(
    ">4sHH4sqd4sIIIII4sqI",
    b"caff", 1, 0, b"desc", 32, float(LIVE_RATE), b"lpcm", 2,
    SAMPLE_BYTES, 1, 1, SAMPLE_BYTES * 8, b"data", -1, 0,
)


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
    """A single revocable announcement stream, paced close to wall-clock time."""

    def __init__(self, *, caf: bool = False):
        self.extension = "caf" if caf else "wav"
        self.header = CAF_STREAM_HEADER if caf else STREAM_HEADER
        self.buffer = bytearray()
        self.ended = asyncio.Event()
        self.changed = asyncio.Event()
        self.completed = False
        self.claimed = False

    def append(self, pcm: bytes) -> None:
        if self.ended.is_set() or self.completed:
            return
        if len(pcm) % 2 or len(self.buffer) + len(pcm) > MAX_OUTPUT:
            raise ValueError("Invalid or excessive Live playback audio")
        self.buffer.extend(pcm)
        self.changed.set()

    def finish(self):
        self.ended.set()
        self.changed.set()
        self.buffer.clear()

    def complete(self):
        self.completed = True
        self.changed.set()

    async def frames(self):
        if self.extension == "caf":
            async for item in self.caf_frames():
                yield item
            return
        clock = asyncio.get_running_loop().time
        deadline = clock()
        yield self.header
        while not self.ended.is_set() and (self.buffer or not self.completed):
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

    async def caf_frames(self):
        # libmpv can queue PCM faster than real time. Priming with real audio
        # absorbs provider jitter without inserting silence between syllables.
        yield self.header
        try:
            async with asyncio.timeout(INITIAL_CAF_WAIT):
                while (len(self.buffer) < INITIAL_CAF_AUDIO
                       and not self.ended.is_set() and not self.completed):
                    self.changed.clear()
                    await self.changed.wait()
        except TimeoutError:
            pass
        while not self.ended.is_set() and (self.buffer or not self.completed):
            if self.buffer:
                data = bytes(self.buffer[:FRAME * 8])
                del self.buffer[:len(data)]
                yield data
            else:
                self.changed.clear()
                await self.changed.wait()
