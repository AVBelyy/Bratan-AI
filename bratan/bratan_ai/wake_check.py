"""A second opinion on each wake word, and the clips it was given: cascaded wake word detection.

A speaker's own model decides first; Voice PE runs microWakeWord. With wake word audio, the bridge
forwards what the device heard up to the detection, about two seconds on each microphone channel,
then the command after it. Bratan elects the speaker that heard the word best, and judges score
the word:

- peak: the device model's highest probability during the word, from the device's log, or, if
  higher, the same model's over the clip's processed channel: a microWakeWord manifest in
  /share/microwakeword whose wake_word is the phrase, with its .tflite beside it;
- speech: Silero VAD's highest speech probability in the clip's processed channel.

Each judge is off, in shadow (its verdict is only logged) or enforced (its rejection declines the
wake word, unless another speaker's clip passes; so does a clip that was promised and never came).
One `wake check` line logs the verdicts as soon as they are in; the scores they did not need follow
once the call is over, in a `wake record` line with how the election and the call went. With the
save_wake_clips setting on, every wake word's record, and its clip when one came, is kept as files
in wake_clips/ for evaluation (scripts/wake_eval.py) until the wake_clip_ttl option.
"""

import asyncio
import io
import json
import logging
import lzma
import os
import re
import sys
import wave
import zipfile
from array import array
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from math import log10, sqrt, sumprod
from pathlib import Path
from time import monotonic

LOGGER = logging.getLogger("uvicorn.error").getChild("voice")
MIC_RATE = 16_000
BYTES_PER_MS = MIC_RATE * 2 // 1000
MAX_CLIP_BYTES = 5 * MIC_RATE * 2  # A device buffers at most five seconds of its wake word.
TAIL_MS = 300  # The start of the command after the clip, kept with it.
CLIP_WAIT_SECONDS = 1.0  # From the nomination until the clip has arrived
JUDGES = ("peak", "speech")
MODES = ("off", "shadow", "enforce")
MODELS = Path("/share/microwakeword")
# The server model hears silence before the clip, as a device listens before a word, and after
# it, so the word's end goes through the model's whole sliding window.
LEAD_BYTES = 500 * BYTES_PER_MS
FLUSH_BYTES = 300 * BYTES_PER_MS
MWW_CHUNK_BYTES = 10 * BYTES_PER_MS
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


def frame_levels(pcm: bytes) -> list[float]:
    """The RMS of each whole 20 ms frame."""
    values = samples(pcm)
    return [sqrt(sumprod(frame, frame) / FRAME)
            for frame in (values[start:start + FRAME]
                          for start in range(0, len(values) // FRAME * FRAME, FRAME))]


def wake_levels(frames: list[float]) -> tuple[float, float] | None:
    """The wake word and the background in the RMS of 20 ms frames, in dB of full scale: the 90th
    and the 10th percentile, the measure Home Assistant's Voice Support app uses to pick the
    satellite that heard a wake word best. None for less than ten frames."""
    if len(frames) < 10:
        return None
    levels = sorted(20 * log10(rms / 32768 + 1e-9) for rms in frames)
    return _percentile(levels, 90), _percentile(levels, 10)


def rise(levels: tuple[float, float] | None) -> float | None:
    """How far a wake word rose over its background, in dB: the louder and closer, the more."""
    return levels[0] - levels[1] if levels is not None else None


def _number(value, highest=1):
    if type(value) in (int, float) and 0 <= value <= highest:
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
    own_clarity: float | None = None  # How clearly the device measured that it heard the word
    clip_expected: bool = False
    sound_ms: int = 0  # How long the device's wake sound plays once its word is accepted.
    sizes: list[int] | None = None
    channels: list[bytearray] = field(default_factory=list)
    tail: bytearray = field(default_factory=bytearray)
    levels: list = field(default_factory=list)  # (wake, background) dB per channel
    clip_done: asyncio.Event = field(default_factory=asyncio.Event)
    tail_done: asyncio.Event = field(default_factory=asyncio.Event)
    turn: asyncio.Event = field(default_factory=asyncio.Event)  # The judges may hear the clip.
    clip_ms: int | None = None  # When the clip was complete, after the nomination.
    awaited: Callable | None = None  # Called then
    started: float = field(default_factory=monotonic)

    @classmethod
    def from_payload(cls, value) -> WakeWord | None:
        if not isinstance(value, dict):
            return None
        word = value.get("word")
        sound_ms = value.get("sound_ms")
        return cls(word=word.strip()[:80] if isinstance(word, str) else "",
                   average=_number(value.get("average")), peak=_number(value.get("peak")),
                   cutoff=_number(value.get("cutoff")),
                   own_clarity=_number(value.get("clarity"), 200),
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
        return frame_levels(self.clip[0]) if self.clip is not None else []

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
            self.levels = [wake_levels(frame_levels(bytes(channel)))
                           for channel in self.channels]
            self.clip_ms = round((monotonic() - self.started) * 1000)
            self.clip_done.set()
            if self.awaited is not None:
                self.awaited()
        return data

    def when_heard(self, callback: Callable) -> None:
        """Call back once the clip is complete, or now if it is."""
        if self.clip is not None:
            callback()
        else:
            self.awaited = callback

    def add_tail(self, data: bytes) -> None:
        """Keep the start of the command after the clip, to be saved with it."""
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
        """The word's rise on the channel before automatic gain control (Voice PE's second). As
        the device measured it, or else from the clip, once that is here."""
        if self.own_clarity is not None:
            return self.own_clarity
        return rise(self.levels[-1]) if self.levels else None

    @property
    def heard_clarity(self) -> float | None:
        """Its rise on the channel the conversation hears, to compare with a speaker that is in
        one; `clarity` until the clip is here."""
        heard = rise(self.levels[0]) if self.levels else None
        return self.clarity if heard is None else heard

    def summary(self) -> dict:
        """The wake word's measurements, for the election log and the saved record."""
        values = {}
        if self.own_clarity is not None:
            values["clarity_db"] = round(self.own_clarity, 1)
        if self.clip is not None:
            values["clip_ms"] = len(self.channels[0]) // BYTES_PER_MS
            values["clip_arrived_ms"] = self.clip_ms
            for channel, levels in enumerate(self.levels):
                if levels is not None:
                    values[f"ch{channel}_clarity_db"] = round(rise(levels), 1)
        elif self.clip_expected:
            values["clip"] = "missing"
        for name in ("average", "peak"):
            if getattr(self, name) is not None:
                values[name] = round(getattr(self, name), 3)
        return values


class NoModel(LookupError):
    """No microWakeWord manifest in the models folder names the phrase."""


@dataclass(frozen=True)
class Verdict:
    """One judge's opinion of a wake word; a score of None abstains."""

    judge: str
    mode: str
    threshold: float
    score: float | None = None
    detail: dict = field(default_factory=dict)  # The scores behind it, or why one is missing
    reason: str = ""  # Why the judge has no score

    @property
    def accepted(self) -> bool | None:
        return None if self.score is None else self.score >= self.threshold

    @property
    def declines(self) -> bool:
        """An enforced judge declines a word below its threshold, or whose clip never came."""
        return self.mode == "enforce" and (self.accepted is False or self.reason == "no_clip")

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
        """The enforced judges that declined the word."""
        return [name for name, verdict in self.verdicts.items() if verdict.declines]

    @property
    def accepted(self) -> bool:
        """Whether an enforced judge accepted the word, and none declined it."""
        return not self.rejected_by and any(
            verdict.mode == "enforce" and verdict.accepted for verdict in self.verdicts.values())

    def record(self) -> dict:
        return {name: verdict.record() for name, verdict in self.verdicts.items()}

    def scores(self) -> str:
        """Every score and the details behind it, as log fields."""
        return " ".join(
            f"{name}{'_' + key if key else ''}={value:.2f}" if isinstance(value, float)
            else f"{name}{'_' + key if key else ''}={value}"
            for name, verdict in self.verdicts.items()
            for key, value in (("", verdict.score if verdict.score is not None
                                else f"none/{verdict.reason}"), *verdict.detail.items()))


class WakeChecker:
    """The judges of each wake word. Models load on first use and run one at a time, on a
    worker thread, so a check never holds up the event loop."""

    def __init__(self, options, models: Path = MODELS):
        self.modes = {judge: getattr(options, f"wake_check_{judge}") for judge in JUDGES}
        self.thresholds = {judge: getattr(options, f"wake_check_{judge}_threshold")
                           for judge in JUDGES}
        self.models = models
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="wake-check")
        self.vad = None
        self.features = None  # microWakeWord's audio features, shared by its models
        self.word_models = {}  # manifest → (modification times, model)
        self.failed = set()  # Scores whose models failed to run, logged once.

    @property
    def active(self) -> bool:
        return any(mode != "off" for mode in self.modes.values())

    @property
    def enforced(self) -> bool:
        return "enforce" in self.modes.values()

    def close(self) -> None:
        self.worker.shutdown(wait=False, cancel_futures=True)

    def sure(self, wake: WakeWord) -> bool:
        """Whether the device's own probability passes the peak judge without the server's."""
        return wake.peak is not None and wake.peak >= self.thresholds["peak"]

    async def check(self, wake: WakeWord, *, call_id: str, speaker: str) -> WakeCheck:
        """The verdicts, as soon as they can be given: the device's probability at once, then the
        scores that can still change a verdict, once the clip has arrived and it is its turn."""
        started = monotonic()
        scores = {}
        if wake.clip_expected and (self.modes["speech"] != "off" or (
                self.modes["peak"] != "off" and not self.sure(wake))):
            await _wait(wake.clip_done, CLIP_WAIT_SECONDS - (monotonic() - wake.started))
            if wake.clip is not None:
                await wake.turn.wait()
                started = monotonic()
                scores = await asyncio.get_running_loop().run_in_executor(
                    self.worker, self.decisive, wake)
        verdicts = self.verdicts(wake, scores)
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

    def decisive(self, wake: WakeWord) -> dict:
        """The scores the verdicts need, on the worker thread: Silero's, then the server model's
        if the device was not sure enough and speech has not declined the word already."""
        scores = self.score(wake, ["speech"]) if self.modes["speech"] != "off" else {}
        speech = scores.get("speech")
        declined = (self.modes["speech"] == "enforce" and isinstance(speech, float)
                    and speech < self.thresholds["speech"])
        if self.modes["peak"] != "off" and not self.sure(wake) and not declined:
            scores.update(self.score(wake, ["server"]))
        return scores

    async def complete(self, wake: WakeWord, result: WakeCheck) -> WakeCheck:
        """The verdicts with the scores they did not need added, for evaluation: the server
        model's where the device was sure, and Silero's on the second channel. All of them, if
        the clip came later than an election waits for it."""
        clip = wake.clip
        if clip is not None and any(verdict.reason == "no_clip"
                                    for verdict in result.verdicts.values()):
            scores = await asyncio.get_running_loop().run_in_executor(
                self.worker, self.decisive, wake)
            result = replace(result, verdicts=self.verdicts(wake, scores))
        verdicts = dict(result.verdicts)
        wanted = []
        if clip is not None and "peak" in verdicts and "server" not in verdicts["peak"].detail:
            wanted.append("server")
        if (clip is not None and len(clip) > 1 and "speech" in verdicts
                and "ch1" not in verdicts["speech"].detail):
            wanted.append("speech_ch1")
        if not wanted:
            return result
        scores = await asyncio.get_running_loop().run_in_executor(
            self.worker, self.score, wake, wanted)
        for key, (judge, name) in {"server": ("peak", "server"),
                                   "speech_ch1": ("speech", "ch1")}.items():
            if key in scores:
                verdict = verdicts[judge]
                verdicts[judge] = replace(verdict, detail={**verdict.detail, name: scores[key]})
        return WakeCheck(verdicts, result.verify_ms)

    def verdicts(self, wake: WakeWord, scores: dict) -> dict:
        def value(key):
            return scores[key] if isinstance(scores.get(key), float) else None

        # A clip that was promised and never came declines the word where a judge needs it;
        # a device that sends no clip leaves the judges without one.
        missing = "no_audio" if not wake.clip_expected else "no_clip" if wake.clip is None else ""
        verdicts = {}
        if self.modes["peak"] != "off":
            detail = {} if wake.peak is None else {"device": wake.peak}
            if "server" in scores:
                detail["server"] = scores["server"]
            found = [score for score in (wake.peak, value("server")) if score is not None]
            reason = "" if found else missing or detail.get("server") or "not_logged"
            verdicts["peak"] = Verdict("peak", self.modes["peak"], self.thresholds["peak"],
                                       max(found) if found else None, detail, reason)
        if self.modes["speech"] != "off":
            score = value("speech")
            reason = "" if score is not None else missing or scores.get("speech") or "no_clip"
            verdicts["speech"] = Verdict("speech", self.modes["speech"],
                                         self.thresholds["speech"], score, {}, reason)
        return verdicts

    def score(self, wake: WakeWord, keys) -> dict:
        """Each score by name, on the worker thread: a probability, or why there is none."""
        clip = wake.clip
        scores = {}
        for key in keys:
            try:
                if key == "server":
                    scores[key] = self.server(wake.word, clip[0])
                else:
                    scores[key] = self.speech(clip[1] if key == "speech_ch1" else clip[0])
            except NoModel:
                scores[key] = "no_model"
            except Exception as error:  # A model that cannot run abstains; the call goes on.
                if key not in self.failed:
                    self.failed.add(key)
                    LOGGER.warning("wake check %s failed (%s)", key, type(error).__name__)
                scores[key] = "failed"
        return scores

    def warm(self) -> None:
        """Load the models before the first wake word, on the worker thread, so the first check
        takes no longer than the others and does not slow the call it judges."""
        started = monotonic()
        silence = bytes(MIC_RATE * 2)
        loaded = []
        try:
            if self.modes["peak"] != "off":
                for path, manifest in self.manifests():
                    self.server(manifest["wake_word"], silence)
                    loaded.append(path.stem)
            if self.modes["speech"] != "off":
                self.speech(silence)
                loaded.append("silero")
        except Exception as error:  # The judges load again, and fail, on the first wake word.
            LOGGER.warning("wake check models not loaded (%s)", type(error).__name__)
            return
        LOGGER.info("wake check models loaded in %d ms: %s",
                    round((monotonic() - started) * 1000), ", ".join(loaded) or "none")

    def manifests(self):
        """The microWakeWord manifests in the models folder, with the phrase each one hears."""
        for path in sorted(self.models.glob("*.json")) if self.models.is_dir() else ():
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if (isinstance(manifest, dict) and manifest.get("type") == "micro"
                    and isinstance(manifest.get("wake_word"), str)
                    and isinstance(manifest.get("model"), str)):
                yield path, manifest

    def word_model(self, word: str):
        """The microWakeWord model for a phrase, loaded again when its files change."""
        wanted = word.strip().casefold()
        for path, manifest in self.manifests():
            if manifest["wake_word"].strip().casefold() != wanted:
                continue
            try:
                modified = path.stat().st_mtime, (path.parent / manifest["model"]).stat().st_mtime
            except OSError:
                continue
            cached = self.word_models.get(path)
            if cached is None or cached[0] != modified:
                from pymicro_wakeword import MicroWakeWord

                self.word_models[path] = cached = modified, MicroWakeWord.from_config(path)
            return cached[1]
        raise NoModel(word)

    def server(self, word: str, audio: bytes) -> float:
        """The phrase's microWakeWord model run again over one channel of the clip: its highest
        probability, as the device's log gives it for the device's own run."""
        model = self.word_model(word)
        if self.features is None:
            from pymicro_wakeword import MicroWakeWordFeatures

            self.features = MicroWakeWordFeatures()
        features = self.features
        features.reset()
        model.reset()
        best = 0.0
        pcm = bytes(LEAD_BYTES) + audio + bytes(FLUSH_BYTES)
        for start in range(0, len(pcm), MWW_CHUNK_BYTES):
            for feature in features.process_streaming(pcm[start:start + MWW_CHUNK_BYTES]):
                model.process_streaming_prob(feature)
                # The probabilities behind the sliding average; the newest is this step's.
                if model._probabilities:
                    best = max(best, model._probabilities[-1])
        return float(best)

    def speech(self, audio: bytes) -> float:
        """Silero VAD's highest speech probability over one channel of the clip."""
        if self.vad is None:
            from pysilero_vad import SileroVoiceActivityDetector

            self.vad = SileroVoiceActivityDetector()
        size = self.vad.chunk_bytes()
        self.vad.reset()
        return float(max((self.vad(audio[start:start + size])
                          for start in range(0, len(audio) - size + 1, size)), default=0.0))


async def _wait(event: asyncio.Event, seconds: float) -> None:
    if not event.is_set() and seconds > 0:
        try:
            async with asyncio.timeout(seconds):
                await event.wait()
        except TimeoutError:
            pass


class WakeClips:
    """Wake words kept for evaluation: per wake word, a JSON record of what was measured, decided
    and how the call went, and, when its clip came, the audio as a compressed WAV file whose left
    channel is the first microphone channel with the start of the command after the word, and
    whose right channel is the second microphone channel."""

    def __init__(self, directory: Path):
        self.directory = directory

    def save(self, record: dict, wake: WakeWord, at: datetime | None = None) -> str:
        at = at or datetime.now(UTC)
        name = f"{at:%Y%m%dT%H%M%S}-{record['call']}"
        clip = wake.clip
        self.directory.mkdir(mode=0o700, exist_ok=True)
        audio = None
        if clip is not None:
            wav = io.BytesIO()
            with wave.open(wav, "wb") as output:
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
            (self.directory / f"{name}.wav.xz").write_bytes(lzma.compress(wav.getvalue(), preset=6))
            audio = {"file": f"{name}.wav.xz", "rate": MIC_RATE,
                     "channels": ["ch0+tail", "ch1"][:len(clip)],
                     "clip_ms": len(clip[0]) // BYTES_PER_MS,
                     "tail_ms": len(wake.tail) // BYTES_PER_MS}
        record = {**record, "id": name, "at": at.isoformat(timespec="milliseconds"),
                  "audio": audio}
        (self.directory / f"{name}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        return name

    def names(self) -> list[str]:
        """The names of the kept files, oldest first."""
        try:
            return sorted(name for name in os.listdir(self.directory) if CLIP_NAME.fullmatch(name))
        except FileNotFoundError:
            return []

    def files(self) -> list[Path]:
        return [self.directory / name for name in self.names()]

    def count(self) -> int:
        """How many wake words are kept."""
        return sum(name.endswith(".json") for name in self.names())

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
