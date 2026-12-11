import asyncio
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from struct import pack, unpack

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

    async def test_interruption_discards_buffered_reply_and_wakes_player(self):
        playback = audio.Playback()
        frame = b"\x80\x00" * (audio.FRAME // 2)
        playback.append(frame * 3)
        stream = playback.frames()
        self.assertEqual(await anext(stream), audio.STREAM_HEADER)
        self.assertEqual(await anext(stream), frame)
        playback.finish()
        playback.append(frame)
        with self.assertRaises(StopAsyncIteration):
            await asyncio.wait_for(anext(stream), timeout=0.2)
        self.assertFalse(playback.buffer)

    async def test_thirdreality_caf_stream_preserves_pcm_without_a_known_length(self):
        playback = audio.Playback(caf=True)
        frame = pack("<4h", -1200, 0, 2500, -400)
        playback.append(frame)
        playback.complete()
        stream = playback.frames()
        header = await anext(stream)
        self.assertEqual(playback.extension, "caf")
        self.assertEqual(
            unpack(">4sHH4sqd4sIIIII4sqI", header),
            (b"caff", 1, 0, b"desc", 32, 24000.0, b"lpcm", 2, 2, 1, 1, 16, b"data", -1, 0),
        )
        self.assertEqual(await anext(stream), frame)
        with self.assertRaises(StopAsyncIteration):
            await anext(stream)

    async def test_caf_playout_waits_for_missing_pcm_without_inserting_silence(self):
        playback = audio.Playback(caf=True)
        first = pack("<h", 2010) * (audio.INITIAL_CAF_AUDIO // 2)
        playback.append(first)
        stream = playback.frames()
        await anext(stream)
        chunks = []
        while playback.buffer:
            chunks.append(await anext(stream))
        self.assertEqual(b"".join(chunks), first)

        pending = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        self.assertFalse(pending.done())
        last = pack("<h", -825) * 16
        playback.append(last)
        self.assertEqual(await asyncio.wait_for(pending, 0.2), last)
        playback.finish()
        with self.assertRaises(StopAsyncIteration):
            await anext(stream)

    def test_output_is_bounded(self):
        playback = audio.Playback()
        with self.assertRaises(ValueError):
            playback.append(b"\x00")
        with self.assertRaises(ValueError):
            playback.append(bytes(audio.MAX_OUTPUT + 2))
        self.assertFalse(playback.buffer)
