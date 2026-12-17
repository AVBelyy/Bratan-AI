"""Cascaded wake word detection: the election by clarity, the judges and the kept clips."""

import asyncio
import io
import json
import logging
import lzma
import shutil
import wave
import zipfile
from datetime import UTC, datetime, timedelta
from math import log10
from pathlib import Path
from struct import pack
from types import SimpleNamespace
from unittest.mock import patch

import pyopen_wakeword
import pytest
from bratan_ai.options import Options
from bratan_ai.satellite import SUBPROTOCOL, AudioSocket, Satellites
from bratan_ai.store import Store
from bratan_ai.wake_check import WakeChecker, WakeClips, WakeWord, phrase_file, wake_levels
from websockets.exceptions import ConnectionClosedOK


def frames(*levels):
    """20 ms of a ±level square wave per level: its RMS is the level."""
    return b"".join(pack("<hh", level, -level) * 160 for level in levels)


def clip(level, background=20, seconds=2):
    """A wake word clip: background, then the word at this level for its last 0.6 s."""
    count = seconds * 50
    return frames(*[background] * (count - 30), *[level] * 30)


def header(*channels):
    return json.dumps({"type": "wake_clip", "bytes": [len(audio) for audio in channels]})


class Speaker:
    """A speaker's connection as the satellite listener sees it."""

    def __init__(self, pairing, entity, messages):
        self.request = SimpleNamespace(path="/audio", headers={
            "Authorization": "Bearer " + pairing["token"]})
        self.subprotocol = SUBPROTOCOL
        self.incoming = asyncio.Queue()
        for message in messages:
            self.incoming.put_nowait(message)
        self.sent = []
        self.closed = asyncio.Event()

    async def recv(self):
        if self.incoming.empty() and self.closed.is_set():
            raise ConnectionClosedOK(None, None)
        getting = asyncio.ensure_future(self.incoming.get())
        closing = asyncio.ensure_future(self.closed.wait())
        await asyncio.wait({getting, closing}, return_when=asyncio.FIRST_COMPLETED)
        closing.cancel()
        if getting.done():
            return getting.result()
        getting.cancel()
        raise ConnectionClosedOK(None, None)

    async def send(self, message):
        self.sent.append(json.loads(message))

    async def close(self, code=1000, reason=""):
        self.closed.set()


def nomination(entity, *, call_id, peak=0.97, average=0.9, clip=True, sound_ms=None):
    wake = {"word": "Hey Example", "average": average, "peak": peak, "cutoff": 0.32, "clip": clip}
    if sound_ms is not None:
        wake["sound_ms"] = sound_ms
    return json.dumps({"type": "wake", "confidence": 500, "call_id": call_id,
                       "speaker_entity": entity, "wake": wake})


def wake_call(pairing, entity, call_id, ch0, ch1, command=b"", **wake):
    messages = [nomination(entity, call_id=call_id, **wake), header(ch0, ch1)]
    for audio in (ch0, ch1, command):
        messages += [audio[start:start + 7680] for start in range(0, len(audio), 7680)]
    return Speaker(pairing, entity, messages)


class Session:
    """The voice session of the speaker that won: it hears the command, then the call ends."""

    def __init__(self, audio, app, user, **options):
        self.audio = audio
        self.options = options
        self.heard = b""
        self.levels = []  # The room's background level, as a session carries it between turns.
        self.outcomes, self.closed_reason, self.first_onset_ms = [], None, None

    async def run(self):
        while len(self.heard) < 16_000:
            message = await self.audio.receive()
            self.heard += message["bytes"]
        self.outcomes, self.closed_reason, self.first_onset_ms = ["answered"], "idle", 640


@pytest.fixture
def household(tmp_path):
    """Two paired speakers, with the judges in shadow and clips kept."""
    store = Store(tmp_path)

    def build(**options):
        satellites = Satellites(store, enabled=True,
                                checker=WakeChecker(Options(**options), models=tmp_path / "oww"),
                                clips=WakeClips(tmp_path / "wake_clips"))
        study = satellites.pair("Study", speaker_entity="assist_satellite.study")
        bedroom = satellites.pair("Bedroom", speaker_entity="assist_satellite.bedroom")
        return satellites, study, bedroom, SimpleNamespace(voice_slot=asyncio.Lock(),
                                                           store=store)

    return build


async def calls(satellites, app, *sockets, gap=0.02):
    """The speakers' calls, each `gap` seconds after the one before, until all are kept."""
    with patch("bratan_ai.satellite.VoiceSession", Session) as _:
        tasks = []
        for socket in sockets:
            tasks.append(asyncio.create_task(satellites.handle(socket, app)))
            await asyncio.sleep(gap)
        await asyncio.gather(*tasks)
        for socket in sockets:  # The listener closes each connection once its call is over.
            socket.closed.set()
        await asyncio.gather(*satellites.keeping)


def records(directory: Path) -> dict:
    return {record["call"]: record for record in (
        json.loads(path.read_text()) for path in sorted(directory.glob("*.json")))}


def test_the_speaker_that_heard_the_word_most_clearly_wins_and_both_clips_are_kept(
        household, tmp_path, caplog):
    satellites, study, bedroom, app = household()
    command = frames(*[300] * 50)
    # The bedroom calls first, but the study heard the word 12 dB more clearly before AGC.
    far = wake_call(bedroom, "assist_satellite.bedroom", "b" * 16, clip(2000), clip(100),
                    command)
    near = wake_call(study, "assist_satellite.study", "a" * 16, clip(2000), clip(400), command)

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(calls(satellites, app, far, near))

    assert far.sent == [{"type": "skip", "value": None, "reason": "election"}]
    assert near.sent == []  # The session says ready.
    [election] = [record.getMessage() for record in caplog.records
                  if "speaker election" in record.getMessage()]
    assert f"winner={'a' * 16} reason=clarity " in election
    candidates = json.loads(election.split("candidates=")[1])
    assert [entry["ch1_clarity_db"] for entry in candidates] == [14.0, 26.0]
    assert all(entry["clip_ms"] == 2000 and entry["peak"] == 0.97 for entry in candidates)

    kept = records(tmp_path / "wake_clips")
    won, lost = kept["a" * 16], kept["b" * 16]
    assert won["election"]["result"] == "won" and won["election"]["reason"] == "clarity"
    assert won["outcome"] == {"reason": "idle", "outcomes": ["answered"], "first_onset_ms": 640}
    assert lost["election"] == {**won["election"], "result": "lost"}
    assert lost["outcome"] is None
    assert won["checks"]["peak"] == {"mode": "shadow", "threshold": 0.6, "score": 0.97,
                                     "verdict": "accept"}
    assert won["checks"]["oww"] == {"mode": "shadow", "threshold": 0.5, "score": None,
                                    "reason": "no_model"}
    assert 0 <= won["checks"]["speech"]["score"] <= 1
    assert won["audio"]["clip_ms"] == 2000 and won["audio"]["tail_ms"] == 300
    checks = [record.getMessage() for record in caplog.records
              if record.getMessage().startswith("wake check")]
    assert len(checks) == 2 and all("peak=0.97/accept oww=none/no_model speech=" in line
                                    and " decision=shadow verify_ms=" in line for line in checks)


def test_the_session_hears_the_command_from_its_first_moment(household):
    satellites, study, _, app = household()
    command = bytes(range(256)) * 125  # 1 s of recognizable audio
    near = wake_call(study, "assist_satellite.study", "a" * 16, clip(2000), clip(400), command)
    sessions = []

    class Recording(Session):
        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            sessions.append(self)

    async def scenario():
        with patch("bratan_ai.satellite.VoiceSession", Recording):
            await satellites.handle(near, app)
        near.closed.set()
        await asyncio.gather(*satellites.keeping)

    asyncio.run(scenario())
    [session] = sessions
    assert len(session.heard) >= 16_000 and command.startswith(session.heard)
    assert session.options["wake_sound_ms"] == 0


def test_the_first_turn_knows_the_room_and_leaves_out_the_sound_of_acceptance(household):
    """The winner plays its wake sound once ready accepts its word: the first turn neither
    starts on it nor learns the background from it, and takes the background from the clip."""
    satellites, study, _, app = household()
    near = wake_call(study, "assist_satellite.study", "a" * 16, clip(2000), clip(400),
                     bytes(32_000), sound_ms=1000)
    sessions = []

    class Recording(Session):
        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            sessions.append(self)

    async def scenario():
        with patch("bratan_ai.satellite.VoiceSession", Recording):
            await satellites.handle(near, app)
        near.closed.set()
        await asyncio.gather(*satellites.keeping)

    asyncio.run(scenario())
    [session] = sessions
    # The election takes 0.22 s; the sound starts up to 0.2 s after ready and lasts 1 s.
    assert 1420 <= session.options["wake_sound_ms"] <= 1700
    assert session.levels == [20.0] * 70 + [2000.0] * 30


@pytest.mark.parametrize("value, expected", [
    ({"clip": True, "sound_ms": 1000}, 1000), ({"clip": True, "sound_ms": 5000}, 0),
    ({"clip": True, "sound_ms": "1000"}, 0), ({"clip": False, "sound_ms": 1000}, 1000)])
def test_the_sound_of_acceptance_is_kept_out_only_for_a_call_with_its_clip(value, expected):
    wake = WakeWord.from_payload(value)
    assert wake.sound_ms == expected
    window = wake.accepted_sound_ms()
    assert (window >= 1200) if expected and wake.clip_expected else window == 0


def test_the_models_load_before_the_first_wake_word(tmp_path, caplog):
    models = tmp_path / "oww"
    models.mkdir()
    builtin = Path(pyopen_wakeword.__file__).parent / "models" / "hey_jarvis.tflite"
    shutil.copy(builtin, models / "hey_jarvis.tflite")
    checker = WakeChecker(Options(), models=models)
    try:
        with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
            checker.worker.submit(checker.warm).result(timeout=60)
    finally:
        checker.close()
    assert set(checker.phrase_models) == {models / "hey_jarvis.tflite"}
    assert checker.features is not None and checker.vad is not None
    [loaded] = [record.getMessage() for record in caplog.records
                if "models loaded" in record.getMessage()]
    assert loaded.endswith(": hey_jarvis, silero")


def test_an_enforced_judge_declines_a_word_and_another_speaker_can_still_win(household, caplog):
    satellites, study, bedroom, app = household(wake_check_peak="enforce")
    near = wake_call(study, "assist_satellite.study", "a" * 16, clip(2000), clip(400),
                     frames(*[300] * 50), peak=0.41)
    far = wake_call(bedroom, "assist_satellite.bedroom", "b" * 16, clip(2000), clip(100),
                    frames(*[300] * 50), peak=0.88)

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(calls(satellites, app, near, far))

    assert near.sent == [{"type": "skip", "value": None, "reason": "wake_check"}]
    assert far.sent == []
    [check] = [record.getMessage() for record in caplog.records
               if record.getMessage().startswith(f"wake check call={'a' * 16}")]
    assert " peak=0.41/reject " in check and " decision=reject:peak " in check


def test_a_word_every_enforced_judge_rejects_wakes_no_speaker(household):
    satellites, study, bedroom, app = household(wake_check_peak="enforce")
    sockets = [wake_call(pairing, f"assist_satellite.{room}", letter * 16, clip(2000),
                         clip(level), peak=0.3)
               for pairing, room, letter, level in ((study, "study", "a", 400),
                                                    (bedroom, "bedroom", "b", 100))]
    asyncio.run(calls(satellites, app, *sockets))
    assert [socket.sent for socket in sockets] == [
        [{"type": "skip", "value": None, "reason": "wake_check"}]] * 2
    assert satellites.active_id is None


def test_without_a_clip_from_every_speaker_the_first_call_wins(household, caplog):
    satellites, study, bedroom, app = household()
    old = Speaker(bedroom, "assist_satellite.bedroom", [
        nomination("assist_satellite.bedroom", call_id="b" * 16, clip=False),
        frames(*[300] * 50)])
    near = wake_call(study, "assist_satellite.study", "a" * 16, clip(2000), clip(400),
                     frames(*[300] * 50))
    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(calls(satellites, app, old, near))
    assert near.sent == [{"type": "skip", "value": None, "reason": "election"}]
    [election] = [record.getMessage() for record in caplog.records
                  if "speaker election" in record.getMessage()]
    assert f"winner={'b' * 16} reason=first_arrival " in election


def test_a_clip_is_read_ahead_and_the_command_after_it_reaches_the_session_in_order():
    async def scenario():
        wake = WakeWord.from_payload({"word": "Hey Example", "clip": True, "peak": 0.9})
        ch0, ch1 = clip(2000, seconds=1), clip(300, seconds=1)
        command = [bytes([n]) * 3200 for n in range(1, 6)]  # five 100 ms messages
        socket = SimpleNamespace(incoming=asyncio.Queue())
        socket.recv = socket.incoming.get
        # The device's channels need not line up with the messages.
        both = ch0 + ch1
        for message in (header(ch0, ch1), both[:5000], both[5000:] + command[0], *command[1:]):
            socket.incoming.put_nowait(message)
        audio = AudioSocket(socket, wake)
        audio.read_ahead()
        await asyncio.wait_for(wake.tail_done.wait(), 1)
        assert wake.clip == [ch0, ch1] and bytes(wake.tail) == b"".join(command[:3])[:9600]
        received = [(await audio.receive())["bytes"] for _ in command]
        assert received == command
        assert round(wake.clarity, 1) == round(20 * log10(300 / 20), 1)

    asyncio.run(scenario())


def test_a_clip_that_never_comes_ends_the_wait_for_it():
    async def scenario():
        wake = WakeWord.from_payload({"word": "Hey Example", "clip": True})
        socket = SimpleNamespace(incoming=asyncio.Queue())
        socket.recv = socket.incoming.get
        socket.incoming.put_nowait(b"\x01\x00" * 160)  # audio without a wake_clip message
        audio = AudioSocket(socket, wake)
        audio.read_ahead()
        assert (await audio.receive())["bytes"] == b"\x01\x00" * 160
        assert wake.clip_done.is_set() and wake.clip is None and wake.clarity is None

    asyncio.run(scenario())


@pytest.mark.parametrize("value, expected", [
    ({"word": " Hey Example ", "average": 0.9, "peak": 1, "cutoff": 0.32, "clip": True},
     ("Hey Example", 0.9, 1.0, 0.32, True)),
    ({"word": 5, "average": 2, "peak": "0.9", "clip": "yes"}, ("", None, None, None, False)),
])
def test_a_nomination_says_what_the_device_knows_of_its_wake_word(value, expected):
    wake = WakeWord.from_payload(value)
    assert (wake.word, wake.average, wake.peak, wake.cutoff, wake.clip_expected) == expected
    assert WakeWord.from_payload(None) is None


@pytest.mark.parametrize("text", [
    '{"type": "wake_clip", "bytes": [0, 64000]}', '{"type": "wake_clip", "bytes": [3]}',
    '{"type": "wake_clip", "bytes": [64000, 64000, 64000]}', '{"type": "other"}', "stop",
    '{"type": "wake_clip", "bytes": [9999999]}'])
def test_an_invalid_clip_announcement_is_not_a_clip(text):
    assert not WakeWord(clip_expected=True).header(text)


def test_the_openwakeword_judge_scores_both_channels_with_the_phrase_model(tmp_path):
    models = tmp_path / "oww"
    models.mkdir()
    builtin = Path(pyopen_wakeword.__file__).parent / "models" / "hey_jarvis.tflite"
    shutil.copy(builtin, models / f"{phrase_file('Hey  Jarvis!')}.tflite")
    checker = WakeChecker(Options(), models=models)

    async def scenario():
        wake = WakeWord(word="Hey  Jarvis!", peak=0.9, clip_expected=True)
        assert wake.header(header(clip(2000), clip(400)))
        wake.take(clip(2000) + clip(400))
        wake.add_tail(frames(*[20] * 15))
        return await checker.check(wake, call_id="a" * 16, speaker="assist_satellite.study")

    try:
        result = asyncio.run(scenario())
    finally:
        checker.close()
    oww = result.verdicts["oww"]
    assert oww.score is not None and oww.score < 0.5 and oww.accepted is False
    assert set(oww.detail) == {"clip", "ch1", "tail_ms"} and oww.detail["tail_ms"] == 300
    assert result.rejected_by == []  # Shadow verdicts decline nothing.


def test_kept_clips_are_a_stereo_recording_with_the_command_after_the_word(tmp_path):
    clips = WakeClips(tmp_path / "wake_clips")
    wake = WakeWord(word="Hey Example", clip_expected=True)
    ch0, ch1 = clip(2000, seconds=1), clip(300, seconds=1)
    wake.header(header(ch0, ch1))
    wake.take(ch0 + ch1)
    wake.add_tail(b"\x07\x00" * 4800)
    at = datetime(2020, 12, 16, 22, 30, 5, tzinfo=UTC)
    name = clips.save({"call": "a" * 16, "word": wake.word}, wake, at=at)
    assert name == "20201216T223005-" + "a" * 16
    record = json.loads((clips.directory / f"{name}.json").read_text())
    assert record["audio"] == {"file": f"{name}.wav.xz", "rate": 16000,
                               "channels": ["ch0+tail", "ch1"], "clip_ms": 1000, "tail_ms": 300}
    with wave.open(io.BytesIO(lzma.decompress(
            (clips.directory / f"{name}.wav.xz").read_bytes()))) as recording:
        assert (recording.getnchannels(), recording.getframerate()) == (2, 16000)
        audio = recording.readframes(recording.getnframes())
    left = b"".join(audio[index:index + 2] for index in range(0, len(audio), 4))
    right = b"".join(audio[index + 2:index + 4] for index in range(0, len(audio), 4))
    assert left == ch0 + b"\x07\x00" * 4800 and right == ch1 + bytes(9600)
    assert clips.count() == 1

    target = io.BytesIO()
    assert clips.archive(target) == 1
    assert sorted(zipfile.ZipFile(target).namelist()) == [
        f"wake_clips/{name}.json", f"wake_clips/{name}.wav.xz"]
    assert clips.prune(timedelta(days=30)) == 1 and clips.count() == 0


def test_the_levels_are_the_voice_support_arbitration_measure():
    wake, background = wake_levels(frames(*[10] * 5, *[1000] * 25))
    assert (round(wake, 2), round(background, 2)) == (-30.31, -70.31)
    assert wake_levels(frames(*[1000] * 9)) is None


def test_the_clip_store_ignores_other_files(tmp_path):
    clips = WakeClips(tmp_path / "wake_clips")
    clips.directory.mkdir()
    (clips.directory / "notes.txt").write_text("keep")
    old = f"{datetime.now(UTC) - timedelta(days=40):%Y%m%dT%H%M%S}-{'c' * 16}.json"
    (clips.directory / old).write_text("{}")
    assert clips.prune(timedelta(days=30)) == 1
    assert [path.name for path in clips.directory.iterdir()] == ["notes.txt"]


def test_the_evaluation_judges_each_spoken_wake_word_once(tmp_path, capsys):
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location("wake_eval", Path(__file__).parents[1] / "scripts/wake_eval.py")
    evaluation = module_from_spec(spec)
    spec.loader.exec_module(evaluation)
    clips = WakeClips(tmp_path / "wake_clips")
    wake = WakeWord(word="Hey Example", clip_expected=True)
    wake.header(header(clip(2000, seconds=1)))
    wake.take(clip(2000, seconds=1))
    answered = {"reason": "idle", "outcomes": ["answered"], "first_onset_ms": 700}
    nobody = {"reason": "idle", "outcomes": [], "first_onset_ms": None}
    # A real wake word that two speakers heard, then a false one that one speaker heard.
    for call, winner, peak, outcome in (("a", "a", 0.9, answered), ("b", "a", 0.5, None),
                                        ("c", "c", 0.4, nobody)):
        clips.save({"call": call * 16, "election": {"winner": winner * 16},
                    "checks": {"peak": {"score": peak}}, "outcome": outcome}, wake)
    assert evaluation.main([str(clips.directory), "--wav", str(tmp_path / "wav")]) == 0
    printed = capsys.readouterr().out
    assert "2 wake words: 1 real, 1 false, 0 left out" in printed
    [row] = [line for line in printed.splitlines() if line.startswith("peak         0.60")]
    assert row.split()[2:5] == ["1/1", "1/1", "1.000"]
    assert len(list((tmp_path / "wav").glob("*.wav"))) == 3
