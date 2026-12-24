import asyncio
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from struct import pack

from bratan_ai.options import RANGES

source = (
    Path(__file__).resolve().parents[1]
    / "satellite/home_assistant/custom_components/bratan_voice/audio.py"
)
spec = spec_from_file_location("bratan_satellite_audio", source)
audio = module_from_spec(spec)
spec.loader.exec_module(audio)


class SatelliteAudioTest(unittest.IsolatedAsyncioTestCase):
    async def test_capture_keeps_first_words_through_delayed_live_start(self):
        capture = audio.CaptureBuffer(seconds=24)
        ready = asyncio.Event()
        beginning = pack("<4h", 200, -400, 600, -800)
        silence = bytes(23 * audio.CAPTURE_RATE * audio.SAMPLE_BYTES)
        continuation = pack("<4h", -1000, 1200, -1400, 1600)

        async def flush():
            await ready.wait()
            return [await capture.read() for _ in range(3)]

        flush_task = asyncio.create_task(flush())
        self.assertTrue(capture.offer(beginning))
        self.assertTrue(capture.offer(silence))
        await asyncio.sleep(0)
        self.assertEqual(capture.duration_ms, 23_000)
        self.assertFalse(flush_task.done())
        ready.set()
        await asyncio.sleep(0)
        self.assertTrue(capture.offer(continuation))
        self.assertEqual(
            await asyncio.wait_for(flush_task, timeout=1), [beginning, silence, continuation],
        )
        self.assertEqual(capture.duration_ms, 0)

    async def test_capture_reports_overflow_without_replacing_the_start(self):
        capture = audio.CaptureBuffer(seconds=1)
        beginning = b"\x02\x00" * audio.CAPTURE_RATE
        self.assertTrue(capture.offer(b""))
        self.assertTrue(capture.offer(beginning))
        self.assertFalse(capture.offer(b"\x04\x00"))
        self.assertFalse(capture.offer(b"\x04"))
        self.assertEqual(await capture.read(), beginning)
        self.assertEqual(capture.duration_ms, 0)

    async def test_resume_is_sent_before_new_microphone_audio(self):
        capture = audio.CaptureBuffer(seconds=1)
        capture.offer(pack("<h", 1000))
        capture.clear()
        capture.control("listen")
        frame = pack("<h", 2000)
        capture.offer(frame)
        self.assertEqual(await capture.read(), "listen")
        self.assertEqual(await capture.read(), frame)

    def test_wav_announcement_has_exact_size_and_preserves_its_tail(self):
        playback = audio.Playback()
        # More than the old 20-second queue limit, with an unaligned last chunk.
        frame = b"\x80\x00" * (21 * audio.LIVE_RATE)
        last = pack("<h", -825) * 16
        playback.append(frame)
        playback.append(last)
        body = playback.complete()
        self.assertEqual(body, audio.wav_header(len(frame) + len(last)) + frame + last)

    def test_output_is_bounded(self):
        playback = audio.Playback()
        with self.assertRaises(ValueError):
            playback.append(b"\x00")
        with self.assertRaises(ValueError):
            playback.append(bytes(audio.MAX_OUTPUT + 2))
        with self.assertRaises(ValueError):
            playback.complete()
        self.assertFalse(playback.buffer)

    def test_the_longest_reply_bratan_may_speak_fits(self):
        longest = RANGES["reply_speech_seconds"][1]
        self.assertLessEqual(longest * audio.LIVE_RATE * audio.SAMPLE_BYTES, audio.MAX_OUTPUT)


def decode_flac(data):
    """A strict reader for the verbatim FLAC the bridge streams: checks CRCs, returns PCM."""
    assert data[:4] == b"fLaC" and data[4] == 0x80 and data[5:8] == b"\x00\x00\x22"
    info = int.from_bytes(data[18:26], "big")
    rate, channels = info >> 44, ((info >> 41) & 7) + 1
    position, frames, pcm = 42, 0, bytearray()
    while position < len(data):
        start = position
        assert data[position:position + 2] == b"\xff\xf8"
        size_code = data[position + 2] >> 4
        position += 4
        first = data[position]
        length = 1 if first < 0x80 else 8 - (~first & 0xFF).bit_length()
        number = first & (0xFF >> (length + 1)) if length > 1 else first
        for byte in data[position + 1:position + length]:
            number = number << 6 | (byte & 0x3F)
        assert number == frames
        position += length
        if size_code == 0b1100:
            count = 4096
        elif size_code == 0b0110:
            count, position = data[position] + 1, position + 1
        else:
            count, position = int.from_bytes(data[position:position + 2], "big") + 1, position + 2
        assert audio._crc8(data[start:position]) == data[position]
        position += 1
        channel_data = []
        for _ in range(channels):
            assert data[position] == 0x02
            channel_data.append(data[position + 1:position + 1 + 2 * count])
            position += 1 + 2 * count
        assert audio._crc16(data[start:position]) == int.from_bytes(
            data[position:position + 2], "big")
        position += 2
        for index in range(count):
            for channel in channel_data:
                pcm += channel[2 * index:2 * index + 2][::-1]  # big-endian to little-endian
        frames += 1
    return rate, channels, bytes(pcm)


class StreamingAudioTest(unittest.IsolatedAsyncioTestCase):
    def test_flac_frames_follow_arbitrary_chunks_and_end_with_a_short_block(self):
        pcm = b"".join(pack("<h", (index * 37) % 20000 - 10000) for index in range(9000))
        encoder = audio.FlacEncoder(24_000)
        stream = encoder.header()
        for start in range(0, len(pcm), 777):
            stream += encoder.encode(pcm[start:start + 777])
        stream += encoder.encode(b"", final=True)
        self.assertEqual(decode_flac(stream), (24_000, 1, pcm))
        for size in (400, 600):  # Up to 256 samples, and more: their count is coded differently.
            stereo = audio.FlacEncoder(48_000, 2)
            body = stereo.header() + stereo.encode(pcm[:size], final=True)
            rate, channels, decoded = decode_flac(body)
            self.assertEqual((rate, channels), (48_000, 2))
            self.assertEqual(decoded[:4], pcm[:2] * 2)
        with self.assertRaises(ValueError):
            audio.FlacEncoder(48_000, 3)

    def test_frame_numbers_use_multi_byte_coding(self):
        self.assertEqual(audio._coded_number(0x7F), b"\x7f")
        self.assertEqual(audio._coded_number(0x80), b"\xc2\x80")
        self.assertEqual(audio._coded_number(0x800), b"\xe0\xa0\x80")

    async def test_streaming_playback_serves_audio_before_the_reply_is_complete(self):
        playback = audio.StreamingPlayback()
        playback.append(b"\x01\x00" * 4)
        self.assertEqual(await playback.read(0, 1), b"\x01\x00" * 4)
        waiting = asyncio.create_task(playback.read(8, 1))
        await asyncio.sleep(0)
        self.assertFalse(waiting.done())
        playback.append(b"\x02\x00")
        self.assertEqual(await waiting, b"\x02\x00")
        playback.finish()
        self.assertEqual(await playback.read(10, 1), b"")
        with self.assertRaises(ValueError):
            playback.append(b"\x03\x00")
        stalled = audio.StreamingPlayback()
        stalled.append(b"\x01\x00")
        with self.assertRaises(TimeoutError):
            await stalled.read(2, 0.01)

    def test_announcement_format_follows_the_players_declared_formats(self):
        from types import SimpleNamespace as Format

        voice_pe = [Format(format="flac", sample_rate=48000, num_channels=2, purpose=0),
                    Format(format="flac", sample_rate=48000, num_channels=1, purpose=1)]
        self.assertEqual(audio.announcement_format(voice_pe), ("flac", 24000, 1))
        self.assertEqual(audio.announcement_format([]), ("wav", 24000, 1))  # Declares none.
        self.assertEqual(audio.announcement_format([], "flac"), ("flac", 24000, 1))
        mp3_only = [Format(format="mp3", sample_rate=44100, num_channels=1, purpose=1)]
        self.assertEqual(audio.announcement_format(mp3_only), ("wav", 24000, 1))
        self.assertEqual(audio.announcement_format(mp3_only, "flac"), ("flac", 24000, 1))
        self.assertEqual(audio.announcement_format(voice_pe, "wav"), ("wav", 24000, 1))

