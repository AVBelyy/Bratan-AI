"""A second opinion on each wake word, and the clips it was given: cascaded wake word detection.

A speaker's own model decides first; Voice PE runs microWakeWord. With wake word audio, the bridge
forwards what the device heard up to the detection, about two seconds on each microphone channel,
then the command after it. Bratan elects the speaker that heard the word best, and judges score
the word:

- peak: the device model's highest probability during the word, from the device's log;
- oww: an openWakeWord model for the phrase, read from /share/openwakeword/<phrase>.tflite with
  the phrase in lower case and its spaces as underscores;
- speech: Silero VAD's highest speech probability in the clip.

Each judge is off, in shadow (its verdict is only logged) or enforced (its rejection declines the
wake word: the speaker returns to idle). One `wake check` line logs every score. With the
save_wake_clips setting on, the clip, the scores and how the call went are kept as files in
wake_clips/ for evaluation (scripts/wake_eval.py) until the wake_clip_ttl option.
"""

import asyncio
import io
import json
import logging
import lzma
import re
import sys
import wave
import zipfile
from array import array
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from math import log10, sqrt, sumprod
from pathlib import Path
from time import monotonic

LOGGER = logging.getLogger("uvicorn.error").getChild("voice")
MIC_RATE = 16_000
BYTES_PER_MS = MIC_RATE * 2 // 1000
MAX_CLIP_BYTES = 5 * MIC_RATE * 2  # A device buffers at most five seconds of its wake word.
# openWakeWord scores a phrase 0.1-0.2 s after its end, which can come after the detection.
TAIL_MS = 300
CLIP_WAIT_SECONDS = 1.0  # From the nomination until the clip has arrived
TAIL_WAIT_SECONDS = 0.6  # and from the clip until the audio after it has.
JUDGES = ("peak", "oww", "speech")
MODES = ("off", "shadow", "enforce")
MODELS = Path("/share/openwakeword")
# openWakeWord sees about two seconds at once: zeros in front give a short clip its context.
AUTOFILL_SECONDS = 0.5
OWW_CHUNK_BYTES = 2560  # 80 ms
FRAME = MIC_RATE // 50  # 20 ms
CLIP_NAME = re.compile(r"\d{8}T\d{6}-[a-f0-9]{16}\.(?:json|wav\.xz)")
# From the nomination back to the detection, and from the verdict to the device's sound.
SOUND_LAG_MS = 200
MAX_SOUND_WINDOW_MS = 4000


def samples(pcm: bytes) -> array:
    values = array("h")
    values.frombytes(pcm[:len(pcm) // 2 * 2])
    if sys.byteorder != "little":
        values.byteswap()
    return values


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
    values = samples(pcm)
    frames = len(values) // FRAME
    if frames < 10:
        return None
    levels = sorted(
        20 * log10(sqrt(sumprod(frame, frame) / FRAME) / 32768 + 1e-9)
        for frame in (values[start:start + FRAME] for start in range(0, frames * FRAME, FRAME))
    )
    return _percentile(levels, 90), _percentile(levels, 10)


def phrase_file(word: str) -> str:
    """The file name a phrase's openWakeWord model has: "Hey Example" → "hey_example"."""
    return re.sub(r"\W+", "_", word.casefold()).strip("_")


def _probability(value):
    if type(value) in (int, float) and 0 <= value <= 1:
        return float(value)
    return None


@dataclass(eq=False)
class WakeWord:
    """What a speaker said about its wake word, and the audio of it as that arrives: the clip,
    a prefix of the call's stream announced by a wake_clip message, then the command."""

    word: str = ""
    average: float | None = None  # The device model's sliding average at the detection
    peak: float | None = None  # and its highest probability during the word.
    cutoff: float | None = None
    clip_expected: bool = False
    sound_ms: int = 0  # How long the device's wake sound plays once its word is accepted.
    sizes: list[int] | None = None
    channels: list[bytearray] = field(default_factory=list)
    tail: bytearray = field(default_factory=bytearray)
    levels: list = field(default_factory=list)  # (wake, background) dB per channel
    clip_done: asyncio.Event = field(default_factory=asyncio.Event)
    tail_done: asyncio.Event = field(default_factory=asyncio.Event)
    clip_ms: int | None = None  # When the clip was complete, after the nomination.
    started: float = field(default_factory=monotonic)

    @classmethod
    def from_payload(cls, value) -> WakeWord | None:
        if not isinstance(value, dict):
            return None
        word = value.get("word")
        sound_ms = value.get("sound_ms")
        return cls(word=word.strip()[:80] if isinstance(word, str) else "",
                   average=_probability(value.get("average")),
                   peak=_probability(value.get("peak")),
                   cutoff=_probability(value.get("cutoff")),
                   clip_expected=value.get("clip") is True,
                   sound_ms=sound_ms if type(sound_ms) is int and 0 <= sound_ms <= 3000 else 0)

    def accepted_sound_ms(self) -> int:
        """How much of the start of the command the device's wake sound may cover when the word
        is accepted now: the sound starts once the device hears the verdict, and the command
        started with the detection, a little before the nomination."""
        if not self.clip_expected or not self.sound_ms:
            return 0
        elapsed = round((monotonic() - self.started) * 1000)
        return min(elapsed + SOUND_LAG_MS + self.sound_ms, MAX_SOUND_WINDOW_MS)

    def background(self) -> list[float]:
        """The RMS of each 20 ms block of the clip on the channel the conversation hears: the
        room before and during the wake word, for the first turn's background level."""
        if self.clip is None:
            return []
        values = samples(self.clip[0])
        return [sqrt(sumprod(block, block) / FRAME)
                for block in (values[start:start + FRAME]
                              for start in range(0, len(values) // FRAME * FRAME, FRAME))]

    def header(self, text: str) -> bool:
        """Read a wake_clip message: how many bytes of each channel follow."""
        try:
            message = json.loads(text)
        except ValueError:
            return False
        if not isinstance(message, dict) or message.get("type") != "wake_clip":
            return False
        sizes = message.get("bytes")
        if not (isinstance(sizes, list) and 1 <= len(sizes) <= 2 and all(
                type(size) is int and 0 <= size <= MAX_CLIP_BYTES and size % 2 == 0
                for size in sizes) and sizes[0]):
            return False
        sizes = [size for size in sizes if size]  # A device without a second channel sends 0.
        self.sizes = sizes
        self.channels = [bytearray() for _ in sizes]
        return True

    @property
    def receiving_clip(self) -> bool:
        return self.sizes is not None and not self.clip_done.is_set()

    def take(self, data: bytes) -> bytes:
        """Keep the clip's part of a binary message; returns the audio after the clip."""
        for channel, size in zip(self.channels, self.sizes, strict=True):
            count = min(size - len(channel), len(data))
            channel.extend(data[:count])
            data = data[count:]
        if all(len(channel) == size for channel, size in zip(self.channels, self.sizes,
                                                             strict=True)):
            self.levels = [wake_levels(bytes(channel)) for channel in self.channels]
            self.clip_ms = round((monotonic() - self.started) * 1000)
            self.clip_done.set()
        return data

    def add_tail(self, data: bytes) -> None:
        """Keep the start of the command after the clip, for the openWakeWord check."""
        if self.tail_done.is_set():
            return
        self.tail.extend(data[:TAIL_MS * BYTES_PER_MS - len(self.tail)])
        if len(self.tail) >= TAIL_MS * BYTES_PER_MS:
            self.tail_done.set()

    def end(self) -> None:
        """No more audio arrives for the clip or the audio after it."""
        self.clip_done.set()
        self.tail_done.set()

    @property
    def clip(self) -> list[bytes] | None:
        """Each channel's wake word audio, once all of it arrived."""
        if self.sizes is None or any(len(channel) != size for channel, size
                                     in zip(self.channels, self.sizes, strict=True)):
            return None
        return [bytes(channel) for channel in self.channels]

    @property
    def clarity(self) -> float | None:
        """How far the word rose over the background on the channel before automatic gain
        control (Voice PE's second), in dB; the louder and closer, the more."""
        if self.clip is None or not self.levels or self.levels[-1] is None:
            return None
        wake, background = self.levels[-1]
        return wake - background

    def summary(self) -> dict:
        """The wake word's measurements, for the election log and the saved record."""
        values = {}
        if self.clip is not None:
            values["clip_ms"] = len(self.channels[0]) // BYTES_PER_MS
            values["clip_arrived_ms"] = self.clip_ms
            for channel, levels in enumerate(self.levels):
                if levels is not None:
                    values[f"ch{channel}_clarity_db"] = round(levels[0] - levels[1], 1)
        elif self.clip_expected:
            values["clip"] = "missing"
        for name in ("average", "peak"):
            if getattr(self, name) is not None:
                values[name] = round(getattr(self, name), 3)
        return values


@dataclass(frozen=True)
class Verdict:
    """One judge's opinion of a wake word; a score of None abstains."""

    judge: str
    mode: str
    threshold: float
    score: float | None = None
    detail: dict = field(default_factory=dict)  # More scores, such as the other channel's
    reason: str = ""  # Why the judge abstained

    @property
    def accepted(self) -> bool | None:
        return None if self.score is None else self.score >= self.threshold

    def text(self) -> str:
        if self.score is None:
            return f"none/{self.reason or 'abstained'}"
        return f"{self.score:.2f}/{'accept' if self.accepted else 'reject'}"

    def record(self) -> dict:
        record = {"mode": self.mode, "threshold": self.threshold,
                  "score": None if self.score is None else round(self.score, 4)}
        if self.score is not None:
            record["verdict"] = "accept" if self.accepted else "reject"
        if self.reason:
            record["reason"] = self.reason
        record.update({key: round(value, 4) if isinstance(value, float) else value
                       for key, value in self.detail.items()})
        return record


@dataclass(frozen=True)
class WakeCheck:
    verdicts: dict
    verify_ms: int

    @property
    def rejected_by(self) -> list[str]:
        """The enforced judges that rejected the word."""
        return [name for name, verdict in self.verdicts.items()
                if verdict.mode == "enforce" and verdict.accepted is False]

    def record(self) -> dict:
        return {name: verdict.record() for name, verdict in self.verdicts.items()}


class WakeChecker:
    """The judges of each wake word. Models load on first use and run one at a time, on a
    worker thread with one TFLite thread, so a check never holds up the event loop."""

    def __init__(self, options, models: Path = MODELS):
        self.modes = {judge: getattr(options, f"wake_check_{judge}") for judge in JUDGES}
        self.thresholds = {judge: getattr(options, f"wake_check_{judge}_threshold")
                           for judge in JUDGES}
        self.models = models
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="wake-check")
        self.features = None
        self.phrase_models = {}  # file → (modification time, model)
        self.vad = None
        self.failed = set()  # Judges whose libraries failed to load, logged once.

    @property
    def active(self) -> bool:
        return any(mode != "off" for mode in self.modes.values())

    @property
    def enforced(self) -> bool:
        return "enforce" in self.modes.values()

    def close(self) -> None:
        self.worker.shutdown(wait=False, cancel_futures=True)

    async def check(self, wake: WakeWord, *, call_id: str, speaker: str) -> WakeCheck:
        started = monotonic()
        verdicts = {}
        if self.modes["peak"] != "off":
            verdicts["peak"] = Verdict("peak", self.modes["peak"], self.thresholds["peak"],
                                       wake.peak, reason="" if wake.peak is not None
                                       else "not_logged")
        audio_judges = [judge for judge in ("oww", "speech") if self.modes[judge] != "off"]
        scores = {}
        if audio_judges and wake.clip_expected:
            await _wait(wake.clip_done, CLIP_WAIT_SECONDS - (monotonic() - wake.started))
            if "oww" in audio_judges:
                await _wait(wake.tail_done, TAIL_WAIT_SECONDS)
            if wake.clip is not None:
                scores = await asyncio.get_running_loop().run_in_executor(
                    self.worker, self.score, audio_judges, wake.word, wake.clip, bytes(wake.tail))
        for judge in audio_judges:
            mode, threshold = self.modes[judge], self.thresholds[judge]
            if judge in scores:
                score, detail, reason = scores[judge]
                verdicts[judge] = Verdict(judge, mode, threshold, score, detail, reason)
            else:
                verdicts[judge] = Verdict(judge, mode, threshold, reason="no_clip")
        result = WakeCheck(verdicts, round((monotonic() - started) * 1000))
        details = "".join(
            f" {name}_{key}={value:.2f}" if isinstance(value, float) else f" {name}_{key}={value}"
            for name, verdict in verdicts.items() for key, value in verdict.detail.items())
        decision = (("reject:" + ",".join(result.rejected_by)) if result.rejected_by
                    else "accept") if self.enforced else "shadow"
        LOGGER.info(
            "wake check call=%s speaker=%s word=%s %s%s decision=%s verify_ms=%d", call_id,
            speaker, json.dumps(wake.word, ensure_ascii=False),
            " ".join(f"{name}={verdict.text()}" for name, verdict in verdicts.items()) or "-",
            details, decision, result.verify_ms)
        return result

    def score(self, judges, word, clip, tail) -> dict:
        """(score, details, reason) per judge, on the worker thread."""
        scores = {}
        for judge in judges:
            try:
                scores[judge] = self.oww(word, clip, tail) if judge == "oww" else self.speech(clip)
            except Exception as error:  # A model that cannot run abstains; the call goes on.
                if judge not in self.failed:
                    self.failed.add(judge)
                    LOGGER.warning("wake check %s failed (%s)", judge, type(error).__name__)
                scores[judge] = None, {}, "failed"
        return scores

    def warm(self) -> None:
        """Load the models before the first wake word, on the worker thread, so the first check
        takes no longer than the others and does not slow the call it judges."""
        started = monotonic()
        silence = bytes(MIC_RATE * 2)
        loaded = []
        try:
            if self.modes["oww"] != "off":
                for path in sorted(self.models.glob("*.tflite")):
                    self.scan(self.phrase_model(path), silence, b"")
                    loaded.append(path.stem)
            if self.modes["speech"] != "off":
                self.speech([silence])
                loaded.append("silero")
        except Exception as error:  # The judges load again, and fail, on the first wake word.
            LOGGER.warning("wake check models not loaded (%s)", type(error).__name__)
            return
        LOGGER.info("wake check models loaded in %d ms: %s",
                    round((monotonic() - started) * 1000), ", ".join(loaded) or "none")

    def phrase_model(self, path: Path):
        """The openWakeWord model in this file, loaded again when the file changes."""
        modified = path.stat().st_mtime
        if self.features is None:
            from pyopen_wakeword import OpenWakeWordFeatures

            self.features = one_thread(OpenWakeWordFeatures.from_builtin())
        cached = self.phrase_models.get(path)
        if cached is None or cached[0] != modified:
            from pyopen_wakeword import OpenWakeWord

            self.phrase_models[path] = cached = modified, one_thread(OpenWakeWord.from_model(path))
        return cached[1]

    def oww(self, word, clip, tail):
        try:
            model = self.phrase_model(self.models / f"{phrase_file(word)}.tflite")
        except OSError:
            return None, {}, "no_model"
        clip_score, with_tail = self.scan(model, clip[0], tail)
        detail = {"clip": clip_score, "tail_ms": len(tail) // BYTES_PER_MS}
        if len(clip) > 1 and clip[1]:
            detail["ch1"] = self.scan(model, clip[1], b"")[0]
        return with_tail, detail, ""

    def scan(self, model, clip, tail):
        """The model's highest probability over the clip, and over the clip and the tail."""
        from pyopen_wakeword.openwakeword import SAMPLE_RATE

        features = self.features
        features.reset()
        features.new_audio_samples = int(AUTOFILL_SECONDS * SAMPLE_RATE)
        model.reset()
        best = [0.0, 0.0]
        for part, audio in enumerate((clip, tail)):
            for start in range(0, len(audio), OWW_CHUNK_BYTES):
                for embedding in features.process_streaming(audio[start:start + OWW_CHUNK_BYTES]):
                    for probability in model.process_streaming(embedding):
                        best[part] = max(best[part], probability)
        return best[0], max(best)

    def speech(self, clip):
        if self.vad is None:
            from pysilero_vad import SileroVoiceActivityDetector

            self.vad = SileroVoiceActivityDetector()
        size = self.vad.chunk_bytes()
        peaks = []
        for audio in clip:
            self.vad.reset()
            peaks.append(max((self.vad(audio[start:start + size])
                              for start in range(0, len(audio) - size + 1, size)), default=0.0))
        detail = {"ch1": peaks[1]} if len(peaks) > 1 else {}
        return peaks[0], detail, ""


def one_thread(model):
    """Recreate a pyopen-wakeword model's TFLite interpreters with one thread each: the default
    spreads one small model over every core and is slower."""
    import ctypes

    lib = model.lib
    lib.TfLiteInterpreterOptionsCreate.restype = ctypes.c_void_p
    lib.TfLiteInterpreterOptionsSetNumThreads.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.TfLiteInterpreterOptionsDelete.argtypes = [ctypes.c_void_p]

    def interpreter(old, compiled, shape=None):
        options = lib.TfLiteInterpreterOptionsCreate()
        lib.TfLiteInterpreterOptionsSetNumThreads(options, 1)
        created = lib.TfLiteInterpreterCreate(compiled, options)
        lib.TfLiteInterpreterOptionsDelete(options)
        if shape is not None:
            dims = (ctypes.c_int32 * len(shape))(*shape)
            lib.TfLiteInterpreterResizeInputTensor(created, ctypes.c_int32(0), dims,
                                                   ctypes.c_int32(len(shape)))
        lib.TfLiteInterpreterAllocateTensors(created)
        lib.TfLiteInterpreterDelete(old)
        return (created, lib.TfLiteInterpreterGetInputTensor(created, ctypes.c_int32(0)),
                lib.TfLiteInterpreterGetOutputTensor(created, ctypes.c_int32(0)))

    if hasattr(model, "mel_interpreter"):
        from pyopen_wakeword.openwakeword import EMB_SHAPE, MEL_SHAPE

        model.mel_interpreter, model.mel_input_tensor, model.mel_output_tensor = interpreter(
            model.mel_interpreter, model.mel_model, MEL_SHAPE)
        model.emb_interpreter, model.emb_input_tensor, model.emb_output_tensor = interpreter(
            model.emb_interpreter, model.emb_model, EMB_SHAPE)
    else:
        model.interpreter, model.input_tensor, model.output_tensor = interpreter(
            model.interpreter, model.model)
    return model


async def _wait(event: asyncio.Event, seconds: float) -> None:
    if not event.is_set() and seconds > 0:
        try:
            async with asyncio.timeout(seconds):
                await event.wait()
        except TimeoutError:
            pass


class WakeClips:
    """Wake word clips kept for evaluation: per wake word, a JSON record of what was measured,
    decided and how the call went, and the audio as a compressed WAV file whose left channel is
    the first microphone channel with the start of the command after the word, and whose right
    channel is the second microphone channel."""

    def __init__(self, directory: Path):
        self.directory = directory

    def save(self, record: dict, wake: WakeWord, at: datetime | None = None) -> str:
        at = at or datetime.now(UTC)
        name = f"{at:%Y%m%dT%H%M%S}-{record['call']}"
        clip = wake.clip
        audio = io.BytesIO()
        with wave.open(audio, "wb") as output:
            output.setnchannels(len(clip))
            output.setsampwidth(2)
            output.setframerate(MIC_RATE)
            if len(clip) == 1:
                output.writeframes(clip[0] + bytes(wake.tail))
            else:
                first, second = samples(clip[0] + bytes(wake.tail)), samples(clip[1])
                second.extend([0] * (len(first) - len(second)))
                first.extend([0] * (len(second) - len(first)))
                both = array("h", bytes(4 * len(first)))
                both[0::2], both[1::2] = first, second
                if sys.byteorder != "little":
                    both.byteswap()
                output.writeframes(both.tobytes())
        record = {**record, "id": name, "at": at.isoformat(timespec="milliseconds"),
                  "audio": {"file": f"{name}.wav.xz", "rate": MIC_RATE,
                            "channels": ["ch0+tail", "ch1"][:len(clip)],
                            "clip_ms": len(clip[0]) // BYTES_PER_MS,
                            "tail_ms": len(wake.tail) // BYTES_PER_MS}}
        self.directory.mkdir(mode=0o700, exist_ok=True)
        (self.directory / f"{name}.wav.xz").write_bytes(
            lzma.compress(audio.getvalue(), preset=6))
        (self.directory / f"{name}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        return name

    def files(self) -> list[Path]:
        if not self.directory.is_dir():
            return []
        return sorted(path for path in self.directory.iterdir()
                      if path.is_file() and CLIP_NAME.fullmatch(path.name))

    def count(self) -> int:
        """How many wake words are kept."""
        return sum(path.name.endswith(".json") for path in self.files())

    def prune(self, retention: timedelta) -> int:
        """Delete the clips saved before the retention; returns how many wake words went."""
        cutoff = f"{datetime.now(UTC) - retention:%Y%m%dT%H%M%S}"
        removed = 0
        for path in self.files():
            if path.name[:15] < cutoff:
                path.unlink(missing_ok=True)
                removed += path.name.endswith(".json")
        return removed

    def archive(self, target) -> int:
        """Write every kept clip into a zip file; returns how many wake words it holds."""
        files = self.files()
        with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as archive:
            for path in files:
                archive.write(path, f"wake_clips/{path.name}",
                              zipfile.ZIP_DEFLATED if path.suffix == ".json"
                              else zipfile.ZIP_STORED)
        return sum(path.name.endswith(".json") for path in files)
