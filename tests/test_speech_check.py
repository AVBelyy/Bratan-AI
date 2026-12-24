"""The speech check: Silero's probability around each start and resumption of speech."""

import logging
from struct import pack, unpack

import pytest
from bratan_ai import speech_check
from bratan_ai.speech_check import CHUNK_SAMPLES, SpeechCheck

LOUD = pack("<h", 3000)
QUIET = pack("<h", 10)


def audio(*parts):
    """Microphone audio from (milliseconds, loud) pairs."""
    return b"".join((LOUD if loud else QUIET) * (ms * 16) for ms, loud in parts)


class Model:
    """Speech wherever a chunk has a loud sample."""

    def __init__(self):
        self.resets = 0
        self.chunks = 0

    def __call__(self, chunk):
        assert len(chunk) == CHUNK_SAMPLES * 2
        self.chunks += 1
        return 0.9 if max(unpack(f"<{CHUNK_SAMPLES}h", chunk)) > 1000 else 0.1

    def reset(self):
        self.resets += 1


@pytest.fixture
def model(monkeypatch):
    made = Model()
    monkeypatch.setattr(speech_check, "IDLE", [made])
    return made


def checker():
    lines = []
    return SpeechCheck(0.5, lambda event, **fields: lines.append((event, fields))), lines


def feed(check, data, frame=600):
    """In frames of an odd size, as microphones send them."""
    for start in range(0, len(data), frame):
        check.feed(data[start:start + frame])


def test_a_start_of_speech_gets_its_probabilities_once_the_second_after_it_is_heard(model):
    check, lines = checker()
    feed(check, audio((1000, False), (60, True)))
    check.note("onset", 1060 * 16, gen=0, event_ms=1234)  # 60 ms into the speech
    feed(check, audio((999, True)))
    assert lines == []
    feed(check, audio((441, True)))
    assert lines == [("speech_check", {
        "kind": "onset", "gen": 0, "event_ms": 1234, "speech": "0.90/keep",
        # The first chunk with speech, 31, ends 36 ms before the onset: speech starts in its middle.
        "first_ms": -36,
        "trace": "/".join(["0.10"] * 4 + ["0.90"] * 11)})]
    assert check.began(1060 * 16) == 31 * CHUNK_SAMPLES


def test_a_sound_without_speech_would_be_vetoed(model):
    check, lines = checker()
    feed(check, audio((2000, False)))
    check.note("resume", 800 * 16, gen=2, event_ms=5)
    assert lines == [("speech_check", {"kind": "resume", "gen": 2, "event_ms": 5,
                                       "speech": "0.10/veto", "first_ms": "none",
                                       "trace": "/".join(["0.10"] * 15)})]
    assert check.began(800 * 16) is None


def test_an_enforced_note_waits_for_its_decision_and_the_call_counts_vetoes(model):
    lines = []
    check = SpeechCheck(0.5, lambda event, **fields: lines.append((event, fields)), enforce=True)
    feed(check, audio((500, False), (200, True), (300, False)))
    note = check.note("resume", 1000 * 16, gen=1, event_ms=7)
    # Speech that ended 300 ms before the sound says nothing about it; 120 ms before, it does.
    assert not check.hears(note.at) and check.highest(note.at) == "0.10"
    assert check.hears(820 * 16) and check.highest(820 * 16) == "0.90"
    feed(check, audio((480, False)))
    assert not check.heard_past(note.at, 500)
    feed(check, audio((60, False)))
    assert check.heard_past(note.at, 500)
    feed(check, audio((560, False)))
    assert lines == []
    check.decide(note, "vetoed", 500)
    [(event, fields)] = lines
    assert event == "speech_check" and fields["speech"] == "0.10/veto"
    assert fields["first_ms"] == "none" and fields["trace"].startswith("0.90/0.90/0.90/0.10/")
    assert (fields["action"], fields["decided_ms"]) == ("vetoed", 500)
    assert check.close()["speech_vetoed"] == 1


def test_the_end_of_listening_logs_what_is_left_with_the_audio_there_is(model):
    check, lines = checker()
    feed(check, audio((300, False), (200, True)))
    check.note("onset", 360 * 16, gen=0, event_ms=1)
    check.finish()
    [(_, fields)] = lines
    trace = fields["trace"].split("/")
    # The first 100 ms are before the stream, and the 32 ms chunks scored end 120 ms after it.
    assert trace[:2] == ["-", "0.10"] and trace[7:] == ["-"] * 8 and fields["speech"] == "0.90/keep"
    check.finish()
    assert len(lines) == 1


def test_a_request_gets_its_highest_probability_and_its_milliseconds_of_speech(model):
    check, _ = checker()
    feed(check, audio((500, False), (320, True), (500, False)))
    # The 320 ms of speech overlap 11 chunks of 32 ms.
    assert check.stats(0, 1320 * 16) == {"speech_max": "0.90", "speech_ms": 352}
    assert check.stats(0, 400 * 16) == {"speech_max": "0.10", "speech_ms": 0}


def test_a_new_listening_window_starts_the_model_over_and_the_call_returns_it(model):
    check, _ = checker()
    feed(check, audio((100, False)))
    check.start()
    assert model.resets == 1 and check.samples == 0 and check.probabilities == []
    feed(check, audio((64, False)))
    totals = check.close()
    assert totals["speech_audio_ms"] == (3 + 2) * 32 and totals["speech_check_ms"] >= 0
    assert "speech_vetoed" not in totals  # Only an enforced check vetoes.
    assert speech_check.IDLE == [model]  # The next call reuses the loaded model.


def test_a_failing_model_turns_the_check_off_without_failing_the_call(monkeypatch, caplog):
    class Broken(Model):
        def __call__(self, chunk):
            raise RuntimeError("model failure")

    monkeypatch.setattr(speech_check, "IDLE", [Broken()])
    check, lines = checker()
    with caplog.at_level(logging.ERROR, logger="uvicorn.error.voice"):
        feed(check, audio((500, True)))
    assert check.note("onset", 100, gen=0, event_ms=0) is None
    assert check.hears(100)  # It vetoes nothing.
    check.decide(None, "kept", 0)
    check.finish()
    assert lines == [] and check.stats(0, 8000) == {}
    assert caplog.text.count("Speech check failed") == 1
    check.close()
    assert speech_check.IDLE == []  # A model that failed is not reused.


def test_the_real_model_hears_no_speech_in_silence(monkeypatch):
    pytest.importorskip("pysilero_vad")
    monkeypatch.setattr(speech_check, "IDLE", [])
    check, _ = checker()
    feed(check, bytes(32_000))
    assert len(check.probabilities) == 31
    assert max(check.probabilities) < 0.5
    check.close()


def test_a_sound_before_any_scored_audio_has_no_speech(model):
    check, lines = checker()
    check.note("onset", 0, gen=0, event_ms=1)
    check.finish()
    [(_, fields)] = lines
    assert fields["speech"] == fields["first_ms"] == "none"


def test_a_line_that_cannot_be_written_turns_the_check_off(model, caplog):
    def broken(event, **fields):
        raise RuntimeError("log failure")

    check = SpeechCheck(0.5, broken)
    check.note("onset", 0, gen=0, event_ms=1)
    with caplog.at_level(logging.ERROR, logger="uvicorn.error.voice"):
        check.finish()
    assert check.failed and "Speech check failed" in caplog.text
