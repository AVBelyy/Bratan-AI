"""Silero VAD on each turn's microphone audio: whether the sound at each start and resumption of
speech has speech in it. Enforced, a sound without speech neither starts a turn nor resumes one
(voice_session.py); in shadow it is only logged.

Each 32 ms of audio gets a speech probability as it arrives. Each start or resumption of speech
gets one `speech_check` line once the second of audio after it is scored and it is decided, or
when listening ends:
- speech: the highest probability from 0.2 s before it to 0.5 s after it, and whether that keeps
  it (at the threshold or above) or vetoes it;
- first_ms: when the first 32 ms at the threshold or above in that window ended, after it
  (negative: before it), or none;
- trace: the highest probability of each 100 ms from 0.5 s before it to 1 s after it;
- enforced: action (kept, vetoed, exempt, or unfinished when listening ended first) and
  decided_ms, how long after it that was decided.
A turn's summary adds its request's highest probability and how many milliseconds of it were at
the threshold or above, and the call's last line the CPU time the model took and, enforced, how
many sounds it vetoed.

The model runs on the event loop: it holds the GIL anyway, and takes ~1.4 ms per 32 ms on HA
Green.
"""

import logging
from time import thread_time

LOGGER = logging.getLogger("uvicorn.error").getChild("voice")

MS = 16  # samples per millisecond at 16 kHz
CHUNK_SAMPLES = 512  # Silero's window: 32 ms.
CHUNK_BYTES = CHUNK_SAMPLES * 2
TRACE_MS = 500  # How far before a sound its trace starts.
# Speech this long before a sound counts for it: the detector hears a soft first syllable late.
# Further back is the end of the previous phrase, which says nothing about this sound.
LEAD_MS = 200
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


class Note:
    """A start ("onset") or resumption ("resume") of speech at this sample of the stream, with
    the fields of its line and, once decided, what the check did about it."""

    def __init__(self, kind: str, at: int, fields: dict, decision: dict | None):
        self.kind, self.at, self.fields, self.decision = kind, at, fields, decision


class SpeechCheck:
    """Speech probabilities for one call's listening windows, and the lines they make."""

    def __init__(self, threshold: float, mark, *, enforce: bool = False):
        self.threshold = threshold
        self.mark = mark
        self.enforce = enforce
        self.model = None
        self.failed = False
        self.cpu = 0.0  # Seconds the model took in this call.
        self.chunks = 0  # 32 ms chunks it scored in this call.
        self.vetoed = 0  # Sounds it vetoed in this call.
        self.start()

    def start(self):
        """The microphone opened: a new stream, which the model hears from the start."""
        self.probabilities = []  # One for each 32 ms of the stream.
        self.pending = bytearray()
        self.samples = 0  # Samples received, scored or not.
        self.notes = []
        if self.model is not None:
            self.model.reset()

    @property
    def scored(self) -> int:
        """Samples of the stream scored so far."""
        return len(self.probabilities) * CHUNK_SAMPLES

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
        except Exception:  # noqa: BLE001 - the check never fails a call
            self.fail()
            return
        finally:
            self.cpu += thread_time() - began
        self.report()

    def fail(self):
        LOGGER.exception(  # noqa: LOG004 - the callers are handling it
            "Speech check failed; it is off for the rest of this call.")
        self.failed = True

    def hears(self, at: int) -> bool:
        """Whether the audio scored so far has speech for a sound at this sample: 32 ms at the
        threshold or above, from LEAD_MS before it on. A check that failed hears speech
        everywhere, so that it vetoes nothing."""
        return self.failed or self.began(at) is not None

    def began(self, at: int) -> int | None:
        """The sample at which speech was first heard for a sound at this one; None before that."""
        first, values = self.window(at - LEAD_MS * MS, self.scored)
        return next(((first + index) * CHUNK_SAMPLES for index, value in enumerate(values)
                     if value >= self.threshold), None)

    def heard_past(self, at: int, ms: int) -> bool:
        """Whether the audio up to this long after the sample is scored."""
        return self.scored >= at + ms * MS

    def highest(self, at: int) -> str:
        """The highest probability scored for a sound at this sample, for a log line."""
        values = self.window(at - LEAD_MS * MS, self.scored)[1]
        return f"{max(values):.2f}" if values else "none"

    def note(self, kind: str, at: int, **fields) -> Note | None:
        """A start ("onset") or resumption ("resume") of speech at this sample of the stream.
        Enforced, its line waits for decide()."""
        if self.failed:
            return None
        note = Note(kind, at, fields, None if self.enforce else {})
        self.notes.append(note)
        self.report()
        return note

    def decide(self, note: Note | None, action: str, decided_ms: int):
        """What the enforced check did about a noted sound: kept, vetoed, exempt or unfinished."""
        if note is None:
            return
        note.decision = {"action": action, "decided_ms": decided_ms}
        self.vetoed += action == "vetoed"
        self.report()

    def report(self, final: bool = False):
        """Log each decided note once the second after it is scored, or all of them."""
        scored = self.scored
        try:
            for note in [note for note in self.notes if final or note.decision is not None
                         and scored >= note.at + AFTER_MS * MS]:
                self.notes.remove(note)
                self.mark("speech_check", kind=note.kind, **note.fields, **self.verdict(note.at),
                          **(note.decision or {}))
        except Exception:  # noqa: BLE001 - as above
            self.fail()

    def window(self, start: int, end: int) -> tuple[int, list[float]]:
        """The first chunk that overlaps samples [start, end), and the probabilities of all."""
        first = max(0, start // CHUNK_SAMPLES)
        return first, self.probabilities[first:max(first, -(-end // CHUNK_SAMPLES))]

    def verdict(self, at: int) -> dict:
        trace = []
        for bucket in range(at - TRACE_MS * MS, at + AFTER_MS * MS, BUCKET_MS * MS):
            values = self.window(bucket, bucket + BUCKET_MS * MS)[1]
            trace.append(f"{max(values):.2f}" if values else "-")
        first, values = self.window(at - LEAD_MS * MS, at + DECIDE_MS * MS)
        reached = next((first + index for index, value in enumerate(values)
                        if value >= self.threshold), None)
        if values:
            best = max(values)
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
        totals = {"speech_check_ms": round(self.cpu * 1000),
                  "speech_audio_ms": self.chunks * CHUNK_SAMPLES // MS}
        if self.enforce:
            totals["speech_vetoed"] = self.vetoed
        return totals
