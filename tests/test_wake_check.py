"""Cascaded wake word detection: the election by clarity, the judges and the kept clips."""

import asyncio
import io
import json
import logging
import lzma
import re
import shutil
import threading
import wave
import zipfile
from datetime import UTC, datetime, timedelta
from math import log10
from pathlib import Path
from runpy import run_path
from struct import pack
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pymicro_wakeword
import pytest
from bratan_ai.options import Options
from bratan_ai.satellite import SUBPROTOCOL, AudioSocket, Satellites
from bratan_ai.store import Store
from bratan_ai.wake_check import (
    BYTES_PER_MS,
    TAIL_MS,
    NoModel,
    Verdict,
    WakeCheck,
    WakeChecker,
    WakeClips,
    WakeWord,
    frame_levels,
    samples,
    wake_levels,
)
from test_speaker import wait_for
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
        try:
            await asyncio.wait({getting, closing}, return_when=asyncio.FIRST_COMPLETED)
            if getting.done():
                return getting.result()
            raise ConnectionClosedOK(None, None)
        finally:
            getting.cancel()
            closing.cancel()

    async def send(self, message):
        self.sent.append(json.loads(message))

    async def close(self, code=1000, reason=""):
        self.closed.set()


def nomination(entity, *, call_id, peak=0.97, average=0.9, clip=True, **measured):
    wake = {"word": "Hey Example", "average": average, "peak": peak, "cutoff": 0.32, "clip": clip,
            **measured}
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
                                checker=WakeChecker(Options(**options), models=tmp_path / "mww"),
                                clips=WakeClips(tmp_path / "wake_clips"))
        study = satellites.pair("Study", speaker_entity="assist_satellite.study")
        bedroom = satellites.pair("Bedroom", speaker_entity="assist_satellite.bedroom")
        return satellites, study, bedroom, SimpleNamespace(voice_slot=asyncio.Lock(),
                                                           store=store)

    return build


async def calls(satellites, app, *sockets, judge=None):
    """The speakers' calls, one shortly after another, until all are kept. A `judge` has the first
    clip before the next one comes, and is still at it when the last one has come."""
    with patch("bratan_ai.satellite.VoiceSession", Session) as _:
        tasks = []
        for socket in sockets:
            tasks.append(asyncio.create_task(satellites.handle(socket, app)))
            await asyncio.sleep(0.02)
            if judge:
                await wait_for(lambda: judge.asked.is_set() and len(tasks) == len(
                    [entry for entry in satellites.candidates.values() if entry.wake.clip]))
        if judge:
            judge.going.set()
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
    # The device was sure: the server model ran only for the record, and found no model here.
    assert won["checks"]["peak"] == {"mode": "shadow", "threshold": 0.5, "score": 0.97,
                                     "verdict": "accept", "device": 0.97, "server": "no_model"}
    assert 0 <= won["checks"]["speech"]["score"] <= 1 and 0 <= won["checks"]["speech"]["ch1"] <= 1
    assert won["audio"]["clip_ms"] == 2000 and won["audio"]["tail_ms"] == 300
    assert won["clip"] == "yes" and won["version"] == 2
    checks = [record.getMessage() for record in caplog.records
              if record.getMessage().startswith("wake check")]
    assert len(checks) == 2 and all("peak=0.97/accept speech=" in line
                                    and " decision=shadow verify_ms=" in line for line in checks)
    kept_lines = {record.getMessage().split()[2]: record.getMessage() for record in caplog.records
                  if record.getMessage().startswith("wake record")}
    assert " result=won " in kept_lines[f"call={'a' * 16}"]
    assert kept_lines[f"call={'a' * 16}"].endswith(" outcome=answered")
    assert " result=lost " in kept_lines[f"call={'b' * 16}"]
    assert all(" peak=0.97 peak_device=0.97 peak_server=no_model speech=" in line
               and " speech_ch1=" in line for line in kept_lines.values())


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


def word_models(directory: Path) -> Path:
    """A models folder with microWakeWord's Hey Jarvis: its manifest and its model."""
    directory.mkdir()
    builtin = Path(pymicro_wakeword.__file__).parent / "models"
    for name in ("hey_jarvis.json", "hey_jarvis.tflite"):
        shutil.copy(builtin / name, directory / name)
    (directory / "notes.json").write_text('{"type": "other"}')
    return directory


def test_the_models_load_before_the_first_wake_word(tmp_path, caplog):
    models = word_models(tmp_path / "mww")
    checker = WakeChecker(Options(), models=models)
    try:
        with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
            checker.worker.submit(checker.warm).result(timeout=60)
    finally:
        checker.close()
    assert set(checker.word_models) == {models / "hey_jarvis.json"}
    assert checker.features is not None and checker.vad is not None
    [loaded] = [record.getMessage() for record in caplog.records
                if "models loaded" in record.getMessage()]
    assert loaded.endswith(": hey_jarvis, silero")


def test_a_word_accepted_in_one_recording_goes_to_the_speaker_that_heard_it_best(
        household, monkeypatch, caplog):
    monkeypatch.setattr("bratan_ai.satellite.VERDICT_SECONDS", 20)
    satellites, study, bedroom, app = household(wake_check_peak="enforce")
    near = wake_call(study, "assist_satellite.study", "a" * 16, clip(2000), clip(400),
                     frames(*[300] * 50), peak=0.41)
    far = wake_call(bedroom, "assist_satellite.bedroom", "b" * 16, clip(2000), clip(100),
                    frames(*[300] * 50), peak=0.88)

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(calls(satellites, app, near, far))

    assert near.sent == []
    assert far.sent == [{"type": "skip", "value": None, "reason": "election"}]
    [check] = [record.getMessage() for record in caplog.records
               if record.getMessage().startswith(f"wake check call={'a' * 16}")]
    assert " peak=0.41/reject " in check and " decision=reject:peak " in check
    [candidates] = re.findall(r"candidates=(.*)", caplog.text)
    assert [entry.get("rejected_by") for entry in json.loads(candidates)] == [["peak"], None]


def test_a_word_every_enforced_judge_rejects_wakes_no_speaker(household, monkeypatch):
    monkeypatch.setattr("bratan_ai.satellite.VERDICT_SECONDS", 20)
    satellites, study, bedroom, app = household(wake_check_peak="enforce")
    sockets = [wake_call(pairing, f"assist_satellite.{room}", letter * 16, clip(2000),
                         clip(level), peak=0.3)
               for pairing, room, letter, level in ((study, "study", "a", 400),
                                                    (bedroom, "bedroom", "b", 100))]
    asyncio.run(calls(satellites, app, *sockets))
    assert [socket.sent for socket in sockets] == [
        [{"type": "skip", "value": None, "reason": "wake_check"}]] * 2
    assert satellites.active is None and not app.voice_slot.locked()


LOUD = {2000: "a", 1900: "b", 1800: "c"}


class Judge:
    """A speech judge that takes its time over the first clip, until told to go on. It knows the
    calls by how loud their clips are."""

    def __init__(self, monkeypatch, declined=""):
        self.declined = declined
        self.asked, self.going = threading.Event(), threading.Event()
        monkeypatch.setattr(WakeChecker, "speech", lambda _, audio: self.hear(audio))

    def hear(self, audio):
        self.asked.set()
        assert self.going.wait(20)
        return 0.1 if LOUD.get(max(samples(audio)), "-") in self.declined else 0.9


def events(caplog) -> list:
    """The order of the checks' lines and the election's, each check by its call's letter."""
    lines = [record.getMessage() for record in caplog.records]
    return [line[len("wake check call=")] if line.startswith("wake check call=")
            else "election " + line.split("winner=")[1][0] for line in lines
            if line.startswith(("wake check call=", "speaker election"))]


def held_up(socket) -> list:
    """Leave only the nomination of a speaker's call; returns the messages that come later."""
    messages = [socket.incoming.get_nowait() for _ in range(socket.incoming.qsize())]
    socket.incoming.put_nowait(messages[0])
    return messages[1:]


def decided_ms(caplog) -> int:
    [decided] = re.findall(r"speaker election .* decided_ms=(\d+) ", caplog.text)
    return int(decided)


@pytest.fixture
def hall(household):
    """A third speaker's calls, beside the household's two."""
    def build(**options):
        satellites, study, bedroom, app = household(**options)
        rooms = {"a": study, "b": bedroom,
                 "c": satellites.pair("Hall", speaker_entity="assist_satellite.example_hall")}
        entities = {"a": "study", "b": "bedroom", "c": "example_hall"}

        def call(letter, level, **measured):
            loud = next(level for level, name in LOUD.items() if name == letter)
            return wake_call(rooms[letter], f"assist_satellite.{entities[letter]}", letter * 16,
                             clip(loud), clip(level), frames(*[300] * 50), **measured)

        return satellites, app, call

    return build


@pytest.mark.parametrize("order, declined, expected", [
    ("abc", "", ["a", "election a", "b", "c"]),  # The others are judged for the record alone.
    ("acb", "a", ["a", "b", "election a", "c"]),  # Declined, but the next clearest was not.
    ("cba", "", ["c", "election a", "a", "b"]),  # The first to come proves the word for all.
    ("cba", "c", ["c", "a", "election a", "b"]),
    ("abc", "abc", ["a", "b", "c", "election N"]),
])
def test_one_accepted_recording_decides_for_the_clearest(hall, monkeypatch, caplog, order, declined,
                                                 expected):
    monkeypatch.setattr("bratan_ai.satellite.VERDICT_SECONDS", 20)
    satellites, app, call = hall(wake_check_speech="enforce")
    sockets = {letter: call(letter, clarity) for letter, clarity
               in zip("abc", (900, 400, 100), strict=True)}
    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(calls(satellites, app, *(sockets[letter] for letter in order),
                          judge=Judge(monkeypatch, declined)))
    decided = expected.index(next(event for event in expected if event.startswith("election")))
    assert events(caplog)[:decided + 1] == expected[:decided + 1]
    assert sorted(events(caplog)[decided + 1:]) == expected[decided + 1:]
    winner = expected[decided][-1]
    assert {letter: [message["reason"] for message in socket.sent]
            for letter, socket in sockets.items()} == {
        letter: [] if letter == winner else ["wake_check" if winner == "N" else "election"]
        for letter in "abc"}
    scores = {name[0]: record["checks"]["speech"]["score"]
              for name, record in records(satellites.clips.directory).items()}
    assert scores == {letter: 0.1 if letter in declined else 0.9 for letter in "abc"}


def test_judges_in_shadow_hear_nothing_before_the_answer(hall, monkeypatch, caplog):
    satellites, app, call = hall(wake_check_speech="shadow")
    Judge(monkeypatch).going.set()
    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(calls(satellites, app, call("a", 900), call("b", 400)))
    assert events(caplog)[0] == "election a" and sorted(events(caplog)[1:]) == ["a", "b"]
    # The time of a check leaves out how long it waited for its turn, here the whole election.
    assert all(record["verify_ms"] < 150
               for record in records(satellites.clips.directory).values())


@pytest.mark.parametrize("options, least", [
    ({"wake_check_speech": "shadow"}, 800),
    ({"wake_check_speech": "enforce"}, 1000),
    ({"wake_check_speech": "off", "wake_check_peak": "enforce"}, 800),  # The device was sure.
])
def test_only_a_judge_that_needs_the_clip_waits_longer_for_it(household, caplog, options, least):
    satellites, study, _, app = household(**options)
    silent = Speaker(study, "assist_satellite.study", [
        nomination("assist_satellite.study", call_id="a" * 16)])

    async def scenario():
        calling = asyncio.create_task(calls(satellites, app, silent))
        await asyncio.sleep(1.1)
        silent.incoming.put_nowait(frames(*[300] * 50))
        await calling

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert least <= decided_ms(caplog) < least + 190


@pytest.mark.parametrize("options, late, expected", [
    # Later than an election without judges waits for a clip.
    ({"wake_check_speech": "enforce"}, 0.88, ["b", "election a", "a"]),
    # Both words are accepted at once, by the devices' own probabilities.
    ({"wake_check_speech": "off", "wake_check_peak": "enforce"}, 0.4, ["b", "a", "election a"]),
])
def test_the_clearest_word_can_come_late(hall, monkeypatch, caplog, options, late, expected):
    satellites, app, call = hall(**options)
    Judge(monkeypatch).going.set()
    near, far = call("a", 900), call("b", 400)
    messages = held_up(near)

    async def scenario():
        calling = asyncio.create_task(calls(satellites, app, far, near))
        await asyncio.sleep(late)
        for message in messages:
            near.incoming.put_nowait(message)
        await calling

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert events(caplog) == expected


def test_a_speaker_that_measured_its_word_wins_although_its_recording_is_held_up(
        household, monkeypatch, caplog):
    """The nearest speaker's audio is stuck: another speaker's proves the word, and the nearest
    one gets the conversation at once. The rest of its audio is the session's from the start."""
    satellites, study, bedroom, app = household(wake_check_speech="enforce")
    monkeypatch.setattr(WakeChecker, "speech", lambda self, audio: 0.9)
    command = bytes(range(256)) * 125
    near = wake_call(study, "assist_satellite.study", "a" * 16, clip(2000), clip(100), command,
                     clarity=31.5)
    far = wake_call(bedroom, "assist_satellite.bedroom", "b" * 16, clip(2000), clip(400), command,
                    clarity=17.2)
    late, sessions = held_up(near), []

    class Recording(Session):
        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            sessions.append(self)

    async def scenario():
        with patch("bratan_ai.satellite.VoiceSession", Recording):
            answering = [asyncio.create_task(satellites.handle(socket, app))
                         for socket in (far, near)]
            await asyncio.wait_for(answering[0], 20)
            [session] = sessions
            assert session.levels == [] and not session.heard
            for message in late:
                near.incoming.put_nowait(message)
            await answering[1]
        for socket in (near, far):
            socket.closed.set()
        await asyncio.gather(*satellites.keeping)

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert near.sent == [] and [message["reason"] for message in far.sent] == ["election"]
    assert events(caplog) == ["b", "election a", "a"] and decided_ms(caplog) < 500
    [session] = sessions
    assert command.startswith(session.heard) and session.levels == [20.0] * 70 + [2000.0] * 30
    [candidates] = re.findall(r"candidates=(.*)", caplog.text)
    lost, won = json.loads(candidates)
    # The speakers' own measure decides, not that of the one clip that is here.
    assert (won["clarity_db"], won["clip"], won["eligible"]) == (31.5, "missing", True)
    assert (lost["clarity_db"], lost["ch1_clarity_db"]) == (17.2, 26.0)
    kept = records(satellites.clips.directory)["a" * 16]
    assert kept["clip"] == "yes" and kept["device"]["clarity"] == 31.5
    assert kept["checks"]["speech"]["score"] == 0.9


@pytest.mark.parametrize("declined, sent", [
    ("b", ["wake_check", "wake_check"]),  # No recording proves the word.
    ("", ["election", None]),
])
def test_a_held_up_recording_needs_another_that_proves_the_word(hall, monkeypatch, caplog,
                                                                declined, sent):
    satellites, app, call = hall(wake_check_speech="enforce")
    judge = Judge(monkeypatch, declined)
    judge.going.set()
    far, near = call("b", 100, clarity=12), call("a", 900, clarity=30)
    late = held_up(near)

    async def scenario():
        calling = asyncio.create_task(calls(satellites, app, far, near))
        await asyncio.sleep(1.3)
        for message in late:
            near.incoming.put_nowait(message)
        await calling

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert [socket.sent[0]["reason"] if socket.sent else None for socket in (far, near)] == sent
    # Its audio may still come within a second; without it, nobody is answered.
    assert (950 < decided_ms(caplog) < 1190) if declined else decided_ms(caplog) < 600
    # The late recording is judged for the record, although its verdict was that it was missing.
    kept = records(satellites.clips.directory)["a" * 16]
    assert kept["checks"]["speech"]["score"] == (None if declined else 0.9)


@pytest.mark.parametrize("peak, speech, accepted", [
    (("enforce", 0.9), ("enforce", 0.9), True),
    (("enforce", 0.9), ("enforce", 0.1), False),
    (("enforce", 0.9), ("enforce", None), True),  # The other abstains.
    (("shadow", 0.1), ("enforce", 0.9), True),
    (("shadow", 0.9), ("enforce", None), False),  # Nobody asked the one that accepts it.
])
def test_a_word_is_proven_by_an_enforced_judge_unless_another_declines(peak, speech, accepted):
    check = WakeCheck({name: Verdict(name, mode, 0.5, score)
                       for name, (mode, score) in (("peak", peak), ("speech", speech))}, 0)
    assert check.accepted is accepted


def test_a_speaker_whose_recording_never_came_does_not_win_on_anothers(
        hall, monkeypatch, caplog):
    """It has not measured the word either: nothing says how well it heard it."""
    satellites, app, call = hall(wake_check_speech="enforce")
    Judge(monkeypatch).going.set()
    first, second = call("a", 900), call("b", 100)
    held_up(first)
    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(asyncio.wait_for(calls(satellites, app, first, second), 20))
    assert [message["reason"] for message in first.sent] == ["wake_check"] and second.sent == []


@pytest.mark.parametrize(("measured", "waits"), [
    ({"a": 30, "b": 20}, False), ({"a": 30}, True),  # Only the clip tells how b heard it.
    ({}, True)])
def test_an_election_waits_only_for_what_the_speakers_do_not_say(hall, monkeypatch, caplog,
                                                                 measured, waits):
    satellites, app, call = hall(wake_check_speech="shadow")
    Judge(monkeypatch).going.set()
    sockets = [call(letter, level, **({"clarity": measured[letter]} if letter in measured else {}))
               for letter, level in (("b", 100), ("a", 900))]
    late = [held_up(socket) for socket in sockets]

    async def scenario():
        calling = asyncio.create_task(calls(satellites, app, *sockets))
        await asyncio.sleep(0.4)
        for socket, messages in zip(sockets, late, strict=True):
            for message in messages:
                socket.incoming.put_nowait(message)
        await calling

    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(scenario())
    assert "election a" in events(caplog)
    # The clips come 400 ms after the words; without them the election would end at 800.
    assert (390 if waits else 220) <= decided_ms(caplog) < (790 if waits else 390)


def test_equally_clear_words_go_to_the_surer_model(hall, monkeypatch, caplog):
    satellites, app, call = hall(wake_check_speech="shadow")
    Judge(monkeypatch).going.set()
    sockets = [call("a", 900, clarity=25.1, average=0.6), call("b", 100, clarity=24, average=0.8)]
    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(calls(satellites, app, *sockets))
    assert "election b" in events(caplog) and " reason=probability " in caplog.text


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
    assert decided_ms(caplog) < 400  # Nothing waits for the clip that nobody promised.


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
        await asyncio.wait_for(wake.tail_done.wait(), 20)
        assert wake.clip == [ch0, ch1] and bytes(wake.tail) == b"".join(command[:3])[:9600]
        received = [(await audio.receive())["bytes"] for _ in command]
        assert received == command
        assert round(wake.clarity, 1) == round(20 * log10(300 / 20), 1)
        assert round(wake.heard_clarity, 1) == 40  # The first channel: 2000 against 20.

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
    ({"word": " Hey Example ", "average": 0.9, "peak": 1, "cutoff": 0.32, "clip": True,
      "clarity": 21.6}, ("Hey Example", 0.9, 1.0, 0.32, True, 21.6)),
    ({"word": 5, "average": 2, "peak": "0.9", "clip": "yes", "clarity": -3},
     ("", None, None, None, False, None)),
    ({"clarity": float("nan")}, ("", None, None, None, False, None)),
])
def test_a_nomination_says_what_the_device_knows_of_its_wake_word(value, expected):
    wake = WakeWord.from_payload(value)
    assert (wake.word, wake.average, wake.peak, wake.cutoff, wake.clip_expected,
            wake.clarity) == expected
    assert wake.heard_clarity == wake.clarity  # Until its clip is here.
    assert WakeWord.from_payload(None) is None


@pytest.mark.parametrize("text", [
    '{"type": "wake_clip", "bytes": [0, 64000]}', '{"type": "wake_clip", "bytes": [3]}',
    '{"type": "wake_clip", "bytes": [64000, 64000, 64000]}', '{"type": "other"}', "stop",
    '{"type": "wake_clip", "bytes": [9999999]}'])
def test_an_invalid_clip_announcement_is_not_a_clip(text):
    assert not WakeWord(clip_expected=True).header(text)


def test_the_server_model_hears_the_phrase_its_manifest_names(tmp_path):
    checker = WakeChecker(Options(), models=word_models(tmp_path / "mww"))

    async def scenario():
        wake = WakeWord(word=" hey JARVIS ", peak=0.3, clip_expected=True)
        assert wake.header(header(clip(2000), clip(400)))
        wake.take(clip(2000) + clip(400))
        wake.turn.set()
        return await checker.check(wake, call_id="a" * 16, speaker="assist_satellite.study")

    try:
        result = asyncio.run(scenario())
        with pytest.raises(NoModel):
            checker.server("Hey Example", bytes(32_000))
    finally:
        checker.close()
    # The device was unsure, so the server model ran: a square wave is no "Hey Jarvis".
    peak = result.verdicts["peak"]
    assert set(peak.detail) == {"device", "server"} and 0 <= peak.detail["server"] < 0.3
    assert peak.score == 0.3 and peak.accepted is False
    assert result.rejected_by == []  # Shadow verdicts decline nothing.


def test_the_server_model_can_vouch_for_a_word_the_device_was_unsure_of(household, caplog):
    satellites, study, bedroom, app = household(wake_check_peak="enforce",
                                                wake_check_speech="enforce")
    servers = []

    def server(self, word, audio):
        servers.append(word)
        return 0.8

    near = wake_call(study, "assist_satellite.study", "a" * 16, clip(2000), clip(400),
                     frames(*[300] * 50), peak=0.41)
    far = wake_call(bedroom, "assist_satellite.bedroom", "b" * 16, clip(2000), clip(100),
                    frames(*[300] * 50), peak=0.88)
    with (patch.object(WakeChecker, "server", server),
          patch.object(WakeChecker, "speech", lambda self, audio: 0.9),
          caplog.at_level(logging.INFO, logger="uvicorn.error.voice")):
        asyncio.run(calls(satellites, app, near, far))

    assert near.sent == [] and far.sent == [{"type": "skip", "value": None, "reason": "election"}]
    [check] = [record.getMessage() for record in caplog.records
               if record.getMessage().startswith(f"wake check call={'a' * 16}")]
    assert " peak=0.80/accept speech=0.90/accept peak_device=0.41 peak_server=0.80 " in check
    assert " decision=accept " in check
    # Twice for the verdicts of the speaker that was unsure, once more for the other's record.
    assert len(servers) == 2


def test_speech_that_declines_a_word_spares_the_server_model_until_the_record(household, caplog):
    satellites, study, _, app = household(wake_check_peak="enforce", wake_check_speech="enforce")
    servers = []

    def server(self, word, audio):
        servers.append(word)
        return 0.8

    near = wake_call(study, "assist_satellite.study", "a" * 16, clip(2000), clip(400),
                     frames(*[300] * 50), peak=0.41)
    with (patch.object(WakeChecker, "server", server),
          patch.object(WakeChecker, "speech", lambda self, audio: 0.2),
          caplog.at_level(logging.INFO, logger="uvicorn.error.voice")):
        asyncio.run(calls(satellites, app, near))

    assert near.sent == [{"type": "skip", "value": None, "reason": "wake_check"}]
    [check] = [record.getMessage() for record in caplog.records
               if record.getMessage().startswith("wake check")]
    assert " peak=0.41/reject speech=0.20/reject " in check and "peak_server" not in check
    assert " decision=reject:peak,speech " in check
    assert len(servers) == 1  # Only for the record, after the verdicts.
    [kept] = records(satellites.clips.directory).values()
    assert kept["checks"]["peak"]["server"] == 0.8 and kept["election"]["result"] == "rejected"


def test_an_enforced_speech_check_declines_a_word_whose_clip_never_came(household, caplog):
    satellites, study, _, app = household(wake_check_speech="enforce")
    lost = Speaker(study, "assist_satellite.study", [
        nomination("assist_satellite.study", call_id="a" * 16), frames(*[300] * 50)])
    with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
        asyncio.run(calls(satellites, app, lost))

    assert lost.sent == [{"type": "skip", "value": None, "reason": "wake_check"}]
    [check] = [record.getMessage() for record in caplog.records
               if record.getMessage().startswith("wake check")]
    assert " speech=none/no_clip " in check and " decision=reject:speech " in check
    # The word is counted all the same: a record without audio.
    [kept] = records(satellites.clips.directory).values()
    assert kept["clip"] == "missing" and kept["audio"] is None
    assert kept["checks"]["speech"] == {"mode": "enforce", "threshold": 0.5, "score": None,
                                        "reason": "no_clip"}
    assert list(satellites.clips.directory.glob("*.wav.xz")) == []


def test_a_speaker_that_sends_no_clip_is_not_declined_for_it(household):
    satellites, study, _, app = household(wake_check_speech="enforce")
    old = Speaker(study, "assist_satellite.study", [
        nomination("assist_satellite.study", call_id="a" * 16, clip=False), frames(*[300] * 50)])
    asyncio.run(calls(satellites, app, old))
    assert old.sent == []
    [kept] = records(satellites.clips.directory).values()
    assert kept["clip"] == "none" and kept["checks"]["speech"]["reason"] == "no_audio"


def test_a_judge_whose_model_fails_abstains(household, caplog):
    satellites, study, _, app = household(wake_check_speech="enforce")

    def broken(self, audio):
        raise RuntimeError("no model")

    near = wake_call(study, "assist_satellite.study", "a" * 16, clip(2000), clip(400),
                     frames(*[300] * 50))
    with (patch.object(WakeChecker, "speech", broken),
          caplog.at_level(logging.INFO, logger="uvicorn.error.voice")):
        asyncio.run(calls(satellites, app, near))
    assert near.sent == []
    assert "wake check speech failed (RuntimeError)" in caplog.text
    assert " speech=none/failed " in caplog.text and " decision=accept " in caplog.text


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
    wake, background = wake_levels(frame_levels(frames(*[10] * 5, *[1000] * 25)))
    assert (round(wake, 2), round(background, 2)) == (-30.31, -70.31)
    assert wake_levels(frame_levels(frames(*[1000] * 9))) is None


def test_a_wake_word_without_its_clip_is_kept_as_a_record(tmp_path):
    clips = WakeClips(tmp_path / "wake_clips")
    name = clips.save({"call": "a" * 16}, WakeWord(word="Hey Example", clip_expected=True),
                      at=datetime(2020, 12, 16, 22, 30, 5, tzinfo=UTC))
    assert json.loads((clips.directory / f"{name}.json").read_text())["audio"] is None
    assert [path.name for path in clips.files()] == [f"{name}.json"] and clips.count() == 1


def test_the_clip_store_ignores_other_files(tmp_path):
    clips = WakeClips(tmp_path / "wake_clips")
    clips.directory.mkdir()
    (clips.directory / "notes.json").write_text("keep")
    old = f"{datetime.now(UTC) - timedelta(days=40):%Y%m%dT%H%M%S}-{'c' * 16}.json"
    (clips.directory / old).write_text("{}")
    assert clips.count() == 1
    assert clips.prune(timedelta(days=30)) == 1
    assert [path.name for path in clips.directory.iterdir()] == ["notes.json"]


@pytest.mark.parametrize("zipped", [True, False])
def test_the_evaluation_judges_each_spoken_wake_word_once(tmp_path, capsys, zipped):
    evaluate = run_path(str(Path(__file__).parents[1] / "scripts/wake_eval.py"))["main"]
    clips = WakeClips(tmp_path / "wake_clips")
    wake = WakeWord(word="Hey Example", clip_expected=True)
    wake.header(header(clip(2000, seconds=1)))
    wake.take(clip(2000, seconds=1))
    answered = {"reason": "idle", "outcomes": ["answered"], "first_onset_ms": 700}
    nobody = {"reason": "idle", "outcomes": [], "first_onset_ms": None}
    stopped = {"reason": "stop_command", "outcomes": ["stop_command"], "first_onset_ms": 700}
    # A real wake word that two speakers heard, then a false one that one speaker heard, a real
    # one that a judge declined, with only a label to say it was real, another that nothing was
    # decided on, and one that was followed only by a stop word.
    for call, result, peak, server, outcome in (
            ("a", "won", 0.9, 0.2, answered), ("b", "lost", 0.5, None, None),
            ("c", "won", 0.4, 0.3, nobody), ("d", "rejected", 0.3, 0.45, None),
            ("e", "busy", 0.6, None, None), ("f", "won", 0.7, None, stopped)):
        clips.save({"call": call * 16, "device": {"peak": peak},
                    "election": {"winner": (call if result != "lost" else "a") * 16,
                                 "result": result},
                    "checks": {"peak": {"score": peak, "server": server}}, "outcome": outcome},
                   wake)
    (tmp_path / "labels.csv").write_text(f"# id,label\n{'d' * 16},real\n{'e' * 16},real\n")
    source = clips.directory
    if zipped:
        source = tmp_path / "wake-clips.zip"
        with source.open("wb") as target:
            clips.archive(target)
    assert evaluate([str(source), "--wav", str(tmp_path / "wav"),
                     "--labels", str(tmp_path / "labels.csv")]) == 0
    printed = capsys.readouterr().out
    assert "5 wake words: 3 real, 1 false, 1 left out" in printed
    assert "Decisions: TP 1, FP 1, TN 0, FN 1, not decided 1" in printed
    # peak takes the higher of the device's and the server model's probabilities.
    [row] = [line for line in printed.splitlines() if line.startswith("peak         0.45")]
    assert row.split()[2:5] == ["3/3", "1/1", "1.000"]
    assert len(list((tmp_path / "wav").glob("*.wav"))) == 6
    (tmp_path / "empty").mkdir()
    assert evaluate([str(tmp_path / "empty")]) == 1


def test_the_command_after_the_clip_is_kept_only_up_to_its_limit():
    wake = WakeWord.from_payload({"clip": True})
    wake.add_tail(b"a" * TAIL_MS * BYTES_PER_MS * 2)
    assert wake.tail_done.is_set() and len(wake.tail) == TAIL_MS * BYTES_PER_MS
    wake.add_tail(b"b")
    assert b"b" not in wake.tail


def test_models_that_do_not_load_are_tried_again_on_the_first_wake_word(tmp_path, caplog):
    models = word_models(tmp_path / "mww")
    (models / "broken.json").write_text("{")
    (models / "gone.json").write_text(json.dumps(
        {"type": "micro", "wake_word": "Hey Gone", "model": "gone.tflite"}))
    checker = WakeChecker(Options(), models=models)
    try:
        with caplog.at_level(logging.INFO, logger="uvicorn.error.voice"):
            checker.warm()
        assert [path.stem for path, _ in checker.manifests()] == ["gone", "hey_jarvis"]
        assert checker.word_model("hey jarvis") is not None
    finally:
        checker.close()
    assert "wake check models not loaded (NoModel)" in caplog.text


@pytest.mark.parametrize(("kept", "change"), [
    (1, "check"), (0, "clips"), (0, "setting"), (0, "disk")])
def test_a_wake_word_is_recorded_as_far_as_it_can_be(household, monkeypatch, caplog, kept, change):
    satellites, study, _, app = household()
    clips = satellites.clips
    if change == "check":
        monkeypatch.setattr(WakeChecker, "complete", AsyncMock(side_effect=RuntimeError("defect")))
    elif change == "clips":
        satellites.clips = None
    elif change == "setting":
        app.store.save_settings(save_wake_clips=0)
    else:
        monkeypatch.setattr(WakeClips, "save", Mock(side_effect=OSError("disk full")))
    asyncio.run(calls(satellites, app, wake_call(
        study, "assist_satellite.study", "a" * 16, clip(2000), clip(400), frames(*[300] * 50))))
    assert clips.count() == kept
    assert ("failed" in caplog.text) == (change == "check")
    assert ("not saved (OSError)" in caplog.text) == (change == "disk")
