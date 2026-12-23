"""Bounded microphone buffering and native announcement audio (finite WAV or streaming FLAC)."""

import asyncio
import struct
import sys
from array import array
from math import log10, sqrt, sumprod

CAPTURE_RATE = 16_000
LIVE_RATE = 24_000
SAMPLE_BYTES = 2
CAPTURE_BYTES_PER_MS = CAPTURE_RATE * SAMPLE_BYTES // 1000
WAKE_FRAME = CAPTURE_RATE // 50  # 20 ms
FRAME = LIVE_RATE * SAMPLE_BYTES // 25  # 40 ms
MAX_OUTPUT = LIVE_RATE * SAMPLE_BYTES * 100
FLAC_BLOCK = 4096
FLAC_RATE_CODES = {8000: 0b0100, 16000: 0b0101, 22050: 0b0110, 24000: 0b0111, 32000: 0b1000,
                   44100: 0b1001, 48000: 0b1010, 96000: 0b1011}
ANNOUNCEMENT = 1  # aioesphomeapi MediaPlayerFormatPurpose.ANNOUNCEMENT


def announcement_format(declared, option="auto"):
    """(format, sample rate, channels) for replies sent to a player with these formats."""
    if option == "wav":
        return "wav", LIVE_RATE, 1
    declared = list(declared or [])
    formats = [item for item in declared if getattr(item, "purpose", 0) == ANNOUNCEMENT] or declared
    if option == "flac" or any(str(getattr(item, "format", "")).lower() == "flac"
                               for item in formats):
        # The reply's own 24 kHz mono: the player resamples it with a proper filter, whereas
        # linear upsampling here dulled Voice PE's speech. Declared rates are for HA's proxy.
        return "flac", LIVE_RATE, 1
    # Players that declare nothing get the finite WAV known to play to the end. A player built
    # on libmpv 0.35.1 with FFmpeg 4.4.4 ended this streamed FLAC with an error after its first
    # buffered frames, then also failed the next announcement.
    return "wav", LIVE_RATE, 1


def wav_header(length: int) -> bytes:
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI", b"RIFF", length + 36, b"WAVE", b"fmt ", 16, 1, 1,
        LIVE_RATE, LIVE_RATE * SAMPLE_BYTES, SAMPLE_BYTES, 16, b"data", length,
    )


SILENCE = wav_header(FRAME) + bytes(FRAME)


class LevelMeter:
    """RMS of each half second of microphone audio, logged instead of the audio itself."""

    WINDOW = CAPTURE_RATE // 2
    LIMIT = 60

    def __init__(self):
        self.values = []
        self.squares = 0
        self.samples = 0

    def add(self, pcm: bytes) -> None:
        if len(self.values) >= self.LIMIT:
            return
        samples = array("h")
        samples.frombytes(pcm[:len(pcm) // 2 * 2])
        if sys.byteorder != "little":
            samples.byteswap()
        self.squares += sumprod(samples, samples)
        self.samples += len(samples)
        if self.samples >= self.WINDOW:
            self.values.append(round((self.squares / self.samples) ** 0.5))
            self.squares = self.samples = 0

    def report(self) -> str:
        values, self.values, self.squares, self.samples = self.values, [], 0, 0
        return "/".join(map(str, values)) or "-"


def _percentile(ordered, percent):
    """Linear interpolation between the closest ranks, as numpy computes it by default."""
    position = (len(ordered) - 1) * percent / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def wake_levels(pcm: bytes) -> tuple[float, float] | None:
    """The wake word and the background in a clip, in dB of full scale: the 90th and the 10th
    percentile of its 20 ms frames' levels, the measure Home Assistant's Voice Support app uses to
    pick the satellite that heard a wake word best. None for less than ten frames."""
    samples = array("h")
    samples.frombytes(pcm[:len(pcm) // 2 * 2])
    if sys.byteorder != "little":
        samples.byteswap()
    frames = len(samples) // WAKE_FRAME
    if frames < 10:
        return None
    levels = []
    for start in range(0, frames * WAKE_FRAME, WAKE_FRAME):
        frame = samples[start:start + WAKE_FRAME]
        levels.append(20 * log10(sqrt(sumprod(frame, frame) / WAKE_FRAME) / 32768 + 1e-9))
    levels.sort()
    return _percentile(levels, 90), _percentile(levels, 10)


class WakeClip:
    """The wake word audio a device sends ahead of the live audio, a prefix on each channel."""

    def __init__(self, *sizes: int):
        self.missing = list(sizes)
        self.audio = tuple(bytearray() for _ in sizes)

    @property
    def complete(self) -> bool:
        return not any(self.missing)

    def take(self, channel: int, pcm: bytes) -> bytes:
        """Keep the clip's part of pcm and return the audio after it."""
        count = min(self.missing[channel], len(pcm))
        self.audio[channel].extend(pcm[:count])
        self.missing[channel] -= count
        return pcm[count:]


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

    streaming = False
    aside_bytes = 0

    def __init__(self):
        self.buffer = bytearray()

    @property
    def duration_ms(self):
        return len(self.buffer) * 1000 // (LIVE_RATE * SAMPLE_BYTES)

    def append(self, pcm: bytes) -> None:
        length = len(self.buffer) - self.aside_bytes + len(pcm)
        if not pcm or len(pcm) % 2 or length > MAX_OUTPUT:
            raise ValueError("Invalid or excessive Bratan playback audio")
        self.buffer.extend(pcm)

    def complete(self) -> bytes:
        length = len(self.buffer)
        if not length:
            raise ValueError("Bratan sent an empty reply")
        return wav_header(length) + self.buffer


class StreamingPlayback(Playback):
    """Reply PCM that readers can stream while it is still arriving. It is primed, ready to be
    played, with prime_ms of audio or all of it. An aside at its start plays before that."""

    streaming = True

    def __init__(self, prime_ms: int = 0):
        super().__init__()
        self.prime_bytes = prime_ms * LIVE_RATE * SAMPLE_BYTES // 1000
        self.primed = False
        self.finished = False
        self.updated = asyncio.Event()

    def _signal(self):
        updated, self.updated = self.updated, asyncio.Event()
        updated.set()

    def append(self, pcm: bytes) -> None:
        if self.finished:
            raise ValueError("Bratan sent audio after the end of the reply")
        super().append(pcm)
        if len(self.buffer) - self.aside_bytes >= self.prime_bytes:
            self.primed = True
        self._signal()

    def aside(self, pcm: bytes) -> float:
        """Words to play while the reply is still being written, all of them at once. Silence
        fills the encoder's last block, or their end would sound only with the reply. Returns
        the seconds until the reply can follow."""
        super().append(pcm)
        block = FLAC_BLOCK * SAMPLE_BYTES
        self.buffer.extend(bytes(2 * block - len(self.buffer) % block))
        self.aside_bytes = len(self.buffer)
        self._signal()
        return self.aside_bytes / (LIVE_RATE * SAMPLE_BYTES)

    def finish(self) -> None:
        if not self.finished:
            self.finished = self.primed = True
            self._signal()

    def hush(self, silence: bytes) -> None:
        """End without the reply: silence takes the place of what there is of it."""
        self.buffer[self.aside_bytes:] = silence
        self.finish()

    async def read(self, offset: int, timeout: float) -> bytes:
        """New PCM from offset, b"" once the reply is complete. It waits as long as it takes for
        the reply to be primed, and then raises TimeoutError on a stall."""
        while True:
            end = len(self.buffer) if self.primed else self.aside_bytes
            if offset < end:
                return bytes(self.buffer[offset:end])
            if self.finished:
                return b""
            async with asyncio.timeout(timeout if self.primed else None):
                await self.updated.wait()


def _crc8(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


_CRC16 = []
for _value in range(256):
    _crc = _value << 8
    for _ in range(8):
        _crc = ((_crc << 1) ^ 0x8005) & 0xFFFF if _crc & 0x8000 else (_crc << 1) & 0xFFFF
    _CRC16.append(_crc)


# The same for two bytes at once: a reply's checksums are most of the encoder's work.
_CRC16_PAIR = array("H", (((_CRC16[_high] << 8) & 0xFFFF) ^ _CRC16[_CRC16[_high] >> 8] ^ _low
                          for _high in range(256) for _low in _CRC16))


def _crc16(data: bytes) -> int:
    crc, table = 0, _CRC16_PAIR
    pairs = array("H")
    pairs.frombytes(data[:len(data) // 2 * 2])
    if sys.byteorder == "little":
        pairs.byteswap()
    for pair in pairs:
        crc = table[crc ^ pair]
    if len(data) % 2:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC16[(crc >> 8) ^ data[-1]]
    return crc


def _coded_number(value: int) -> bytes:
    """FLAC frame numbers use UTF-8 style variable-length coding."""
    if value < 0x80:
        return bytes([value])
    length = 2
    while value >= 1 << (5 * length + 1):
        length += 1
    first = (0xFF << (8 - length)) & 0xFF
    tail = [0x80 | ((value >> (6 * index)) & 0x3F) for index in range(length - 1)]
    return bytes([first | (value >> (6 * (length - 1))), *reversed(tail)])


class FlacEncoder:
    """Streamable FLAC with verbatim subframes for 16-bit PCM of unknown total length."""

    def __init__(self, rate: int, channels: int = 1):
        if not 1 <= channels <= 2:
            raise ValueError("FLAC announcements use one or two channels")
        self.rate = rate
        self.channels = channels
        self.frame_number = 0
        self.pending = bytearray()

    def header(self) -> bytes:
        info = struct.pack(">HH", FLAC_BLOCK, FLAC_BLOCK) + bytes(6)  # unknown frame sizes
        packed = (self.rate << 44) | ((self.channels - 1) << 41) | (15 << 36)  # total unknown
        info += packed.to_bytes(8, "big") + bytes(16)  # MD5 unknown
        return b"fLaC" + bytes([0x80, 0, 0, len(info)]) + info

    def encode(self, pcm: bytes, *, final: bool = False) -> bytes:
        """Frames for complete blocks; final=True also emits the last partial block."""
        self.pending.extend(pcm)
        out = bytearray()
        block = FLAC_BLOCK * SAMPLE_BYTES
        while len(self.pending) >= block or (final and self.pending):
            chunk = bytes(self.pending[:block])
            del self.pending[:block]
            out += self._frame(chunk)
        return bytes(out)

    def _frame(self, chunk: bytes) -> bytes:
        samples = array("h")
        samples.frombytes(chunk)
        if sys.byteorder == "little":
            samples.byteswap()  # FLAC stores big-endian samples.
        count = len(samples)
        if count == FLAC_BLOCK:
            size_code, size = 0b1100, b""
        elif count <= 256:
            size_code, size = 0b0110, bytes([count - 1])
        else:
            size_code, size = 0b0111, (count - 1).to_bytes(2, "big")
        channel_code = 0b0000 if self.channels == 1 else 0b0001  # mono or independent L/R
        header = bytearray(b"\xff\xf8")  # sync code, fixed block size
        header.append(size_code << 4 | FLAC_RATE_CODES.get(self.rate, 0))
        header.append(channel_code << 4 | 0b100 << 1)  # 16 bits per sample
        header += _coded_number(self.frame_number) + size
        header.append(_crc8(header))
        subframe = b"\x02" + samples.tobytes()  # verbatim subframe, no wasted bits
        frame = bytes(header) + subframe * self.channels
        self.frame_number += 1
        return frame + _crc16(frame).to_bytes(2, "big")
