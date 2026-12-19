"""Silero VAD on each turn's microphone audio, in shadow: what it hears around every start and
resumption of speech, logged so that a later check can keep sounds without words from opening or
holding a turn (voice_session.py). Nothing here changes how a turn goes.

Each 32 ms of audio gets a speech probability as it arrives. Each start or resumption of speech
gets one `speech_check` line once the second of audio after it is scored, or when listening ends:
- speech: the highest probability from 0.5 s before it to 0.5 s after it, and whether that would
  keep it (at the threshold or above) or veto it;
- first_ms: when the first 32 ms at the threshold or above ended, after it (negative: before it);
- trace: the highest probability of each 100 ms from 0.5 s before it to 1 s after it.
A turn's summary adds its request's highest probability and how many milliseconds of it were at
the threshold or above, and the call's last line the CPU time the model took.

The model runs on the event loop: it holds the GIL anyway, and takes ~1 ms per 32 ms on HA Green.
"""

import logging
from time import thread_time

LOGGER = logging.getLogger("uvicorn.error").getChild("voice")

MS = 16  # samples per millisecond at 16 kHz
CHUNK_SAMPLES = 512  # Silero's window: 32 ms.
CHUNK_BYTES = CHUNK_SAMPLES * 2
BEFORE_MS = 500  # The speech detector's lead-in.
DECIDE_MS = 500
AFTER_MS = 1000
BUCKET_MS = 100

# Loaded models that no call holds. Calls take turns, so one model serves them all.
IDLE = []


def load_model():
    if IDLE:
        return IDLE.pop()
    from pysilero_vad import SileroVoiceActivityDetector

    return SileroVoiceActivityDetector()


class SpeechCheck:
    """Speech probabilities for one call's listening windows, and the lines they make."""

    def __init__(self, threshold: float, mark):
        self.threshold = threshold
        self.mark = mark
        self.model = None
        self.failed = False
        self.cpu = 0.0  # Seconds the model took in this call.
        self.chunks = 0  # 32 ms chunks it scored in this call.
        self.start()

    def start(self):
        """The microphone opened: a new stream, which the model hears from the start."""
        self.probabilities = []  # One for each 32 ms of the stream.
        self.pending = bytearray()
        self.samples = 0  # Samples received, scored or not.
        self.notes = []
        if self.model is not None:
            self.model.reset()

    def feed(self, data: bytes):
        """Score each complete 32 ms of new microphone audio."""
        if self.failed:
            return
        self.samples += len(data) // 2
        self.pending.extend(data)
        if len(self.pending) < CHUNK_BYTES:
            return
        began = thread_time()
        try:
            if self.model is None:
                self.model = load_model()
            while len(self.pending) >= CHUNK_BYTES:
                self.probabilities.append(self.model(bytes(self.pending[:CHUNK_BYTES])))
                del self.pending[:CHUNK_BYTES]
                self.chunks += 1
        except Exception:  # A shadow check never fails a call.
            self.fail()
            return
        finally:
            self.cpu += thread_time() - began
        self.report()

    def fail(self):
        LOGGER.exception("Speech check failed; it is off for the rest of this call.")
        self.failed = True

    def note(self, kind: str, at: int, **fields):
        """A start ("onset") or resumption ("resume") of speech at this sample of the stream."""
        if not self.failed:
            self.notes.append((kind, at, fields))
            self.report()

    def report(self, final: bool = False):
        """Log each noted start once the second after it is scored, or all of them."""
        scored = len(self.probabilities) * CHUNK_SAMPLES
        try:
            for note in [note for note in self.notes
                         if final or scored >= note[1] + AFTER_MS * MS]:
                self.notes.remove(note)
                kind, at, fields = note
                self.mark("speech_check", kind=kind, **fields, **self.verdict(at))
        except Exception:
            self.fail()

    def window(self, start: int, end: int) -> tuple[int, list[float]]:
        """The first chunk that overlaps samples [start, end), and the probabilities of all."""
        first = max(0, start // CHUNK_SAMPLES)
        return first, self.probabilities[first:max(first, -(-end // CHUNK_SAMPLES))]

    def verdict(self, at: int) -> dict:
        start = at - BEFORE_MS * MS
        trace = []
        for bucket in range(start, at + AFTER_MS * MS, BUCKET_MS * MS):
            values = self.window(bucket, bucket + BUCKET_MS * MS)[1]
            trace.append(f"{max(values):.2f}" if values else "-")
        decided = self.window(start, at + DECIDE_MS * MS)[1]
        first, values = self.window(start, at + AFTER_MS * MS)
        reached = next((first + index for index, value in enumerate(values)
                        if value >= self.threshold), None)
        if decided:
            best = max(decided)
            speech = f"{best:.2f}/{'keep' if best >= self.threshold else 'veto'}"
        else:
            speech = "none"
        return {"speech": speech,
                "first_ms": "none" if reached is None
                else round(((reached + 1) * CHUNK_SAMPLES - at) / MS),
                "trace": "/".join(trace)}

    def stats(self, start: int, end: int) -> dict:
        """A request's highest probability, and its milliseconds at the threshold or above."""
        values = self.window(start, end)[1]
        if self.failed or not values:
            return {}
        return {"speech_max": f"{max(values):.2f}",
                "speech_ms": sum(value >= self.threshold for value in values) * CHUNK_SAMPLES
                // MS}

    def finish(self):
        """Listening ended: log what is left, with the audio there is."""
        if not self.failed:
            self.report(final=True)

    def close(self) -> dict:
        """The call ended: its model goes back for the next call. Returns the call's totals."""
        if self.model is not None and not self.failed:
            IDLE.append(self.model)
        self.model = None
        return {"speech_check_ms": round(self.cpu * 1000),
                "speech_audio_ms": self.chunks * CHUNK_SAMPLES // MS}
