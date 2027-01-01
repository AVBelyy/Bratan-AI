"""Optional authenticated, TLS-only audio endpoint for wake-word satellites.

Every speaker that hears the wake word calls in. The calls of the first 0.22 s form an election:
the speaker that heard the word most clearly gets the conversation, and the others are skipped.
How clearly is measured on its unprocessed microphone channel, by the speaker itself or else from
the wake word audio it sends, which the election waits for up to 0.8 s. The judges (wake_check.py)
give a second opinion: once an enforced one accepts the word in any speaker's audio, it was said.

The home has one voice conversation at a time. While a speaker only waits for a follow-up, a wake
word that another speaker hears moves the conversation there, unless the first one, to which the
word is speech like any other, heard it clearly better. A busy one keeps the conversation.
"""

import asyncio
import hashlib
import json
import logging
import re
import secrets
import ssl
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from sqlite3 import IntegrityError, Row
from uuid import uuid4

from starlette.websockets import WebSocketDisconnect, WebSocketState
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .errors import AppError
from .journal import HOUSEHOLD, utcnow
from .voice_session import Endpointing, VoiceSession
from .wake_check import WakeCheck, WakeWord, rise, wake_levels

AUTH_PREFIX = "Bearer "
LOGGER = logging.getLogger("uvicorn.error").getChild("voice")
SUBPROTOCOL = "bratan-satellite.v2"
SPEAKER_ENTITY = re.compile(r"assist_satellite\.[a-z0-9_]{1,238}\Z")
ELECTION_SECONDS = .22
# How long after the first call the election waits for the clips of speakers that do not say how
# clearly they heard the word, and for a verdict on the word while a judge is enforced.
CLIP_SECONDS = .8
VERDICT_SECONDS = 1.2
# Speakers that heard the word this close to the clearest one tie; the device model's
# probability, then the first call, breaks the tie.
CLARITY_MARGIN_DB = 1.5
# A call this soon after the first one is the same phrase heard by a slower speaker: in two weeks
# of logs those came within 0.91 s, and the first repeated phrase after 1.93 s.
SAME_PHRASE_SECONDS = 1.5
# How long after its first call an election's winner waits for the conversation of a speaker that
# hands it over, or that hangs up because it heard the same wake word.
HANDOVER_SECONDS = 1.0
SATELLITE_PORT = 8102
# How often a renewed certificate is looked for, and how soon a listener that could not start is
# tried again.
CERTIFICATE_SECONDS = 3600
LISTENER_SECONDS = 30
CALL_ID = re.compile("[a-f0-9]{16}")
# Why a speaker's call is skipped, as the skip message tells it.
SKIP_REASONS = {"lost": "election", "rejected": "wake_check"}


def skip(reason: str) -> str:
    """Another speaker, a conversation or a judge has this call."""
    return json.dumps({"type": "skip", "value": None, "reason": reason})


def call_id_of(payload: dict) -> str:
    """The id the speaker gave its call, which its logs share, or a new one."""
    call_id = payload.get("call_id")
    return call_id if isinstance(call_id, str) and CALL_ID.fullmatch(call_id) else uuid4().hex[:16]


@dataclass(slots=True)
class WakeCandidate:
    confidence: int
    call_id: str
    speaker_entity: str | None
    received_at: float
    result: asyncio.Future
    wake: WakeWord | None = None
    check: asyncio.Task | None = None  # The judges' verdicts on the wake word
    report: dict = field(default_factory=dict)  # How the election went for this call

    @property
    def unjudged(self) -> bool:
        return self.check is not None and not self.check.done()

    @property
    def verdict(self) -> WakeCheck | None:
        check = self.check
        if check is None or not check.done() or check.cancelled() or check.exception():
            return None
        return check.result()

    @property
    def rejected_by(self) -> list[str]:
        """The enforced judges that rejected this call's wake word."""
        return self.verdict.rejected_by if self.verdict is not None else []

    @property
    def accepted(self) -> bool:
        """Whether the enforced judges heard this call's wake word and accepted it."""
        return self.verdict is not None and self.verdict.accepted

    @property
    def clarity(self) -> float | None:
        return self.wake.clarity if self.wake is not None else None


@dataclass(slots=True, eq=False)
class SpeakerCall:
    """The speaker call that has the home's voice conversation."""

    identifier: str
    call_id: str
    since: float  # Event-loop time when its wake word, or its reminder's call, came.
    socket: object
    session: VoiceSession | None = None


def rank(candidates: dict, eligible: list) -> tuple:
    """The winner among the eligible candidates, in arrival order, and why it won."""
    if not eligible:
        return None, "no_eligible_candidate"
    if len(eligible) == 1:
        return eligible[0], "only_candidate"
    clarity = {key: candidates[key].clarity for key in eligible}
    if None not in clarity.values():
        best = max(clarity.values())
        near = [key for key in eligible if clarity[key] >= best - CLARITY_MARGIN_DB]
        if len(near) == 1:
            return near[0], "clarity"
        averages = {key: candidates[key].wake.average for key in near}
        if None not in averages.values():
            top = max(averages.values())
            near = [key for key in near if averages[key] == top]
            if len(near) == 1:
                return near[0], "probability"
        return near[0], "first_arrival"
    # Without a clip from every speaker: the speakers' own confidence, then the first call.
    top = max(candidates[key].confidence for key in eligible)
    leaders = [key for key in eligible if candidates[key].confidence == top]
    return leaders[0], "highest_confidence" if len(leaders) == 1 else "first_arrival"


def standing(candidates: dict) -> dict:
    """The candidates that can win. A word that the judges accepted in one speaker's audio was
    said: then every speaker that measured its clarity can win, although its own audio is late or
    was declined. Until then, only a speaker whose word no enforced judge has declined can."""
    said = any(entry.accepted for entry in candidates.values())
    return {key: entry for key, entry in candidates.items()
            if not entry.rejected_by or said and entry.clarity is not None}


class Satellites:
    def __init__(self, store, *, enabled: bool, checker=None, clips=None):
        self.store = store
        self.enabled = enabled
        self.checker = checker  # The judges of each wake word (wake_check.WakeChecker)
        self.clips = clips  # and the clips kept for evaluation (wake_check.WakeClips).
        self.keeping = set()  # Wake words whose record is being completed
        self.candidates = {}
        self.election_task = None
        self.active: SpeakerCall | None = None
        # Event-loop time of the first call in the latest election that a speaker won.
        self.won_at = None
        # Due reminders by speaker entity, each waiting for its speaker to call back.
        self.announcements = {}
        self.problem = None  # Why no speaker can call, if the listener could not start.

    def paired(self) -> list[dict]:
        with self.store.connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT id,label,created,speaker_entity FROM satellite ORDER BY label"
            )]

    def pair(self, label: str, *, speaker_entity: str | None = None) -> dict:
        if not self.enabled:
            raise AppError("Enable the satellite listener in the Home Assistant app options.")
        if not isinstance(label, str) or not 1 <= len(label.strip()) <= 80:
            raise AppError("Enter a short satellite name.")
        if speaker_entity is not None and not SPEAKER_ENTITY.fullmatch(speaker_entity):
            raise AppError("Choose a Home Assistant voice speaker.")
        identifier, token = uuid4().hex, secrets.token_urlsafe(32)
        try:
            with self.store.connect() as db:
                db.execute(
                    "INSERT INTO satellite (id,label,token_hash,created,speaker_entity) "
                    "VALUES (?,?,?,?,?)",
                    (identifier, label.strip(), self.digest(token), utcnow(), speaker_entity),
                )
        except IntegrityError as error:
            raise AppError(
                "Revoke the speaker's existing token before creating another.", 409,
            ) from error
        return {"id": identifier, "token": token}

    async def revoke(self, identifier: str):
        if not isinstance(identifier, str):
            raise AppError("Choose a paired satellite.")
        with self.store.connect() as db:
            db.execute("DELETE FROM satellite WHERE id=?", (identifier,))
        if self.active is not None and self.active.identifier == identifier:
            await self.active.socket.close(code=1008)

    def active_ms(self) -> int | None:
        """How long ago the current speaker call began, for skip logs."""
        if self.active is None and not self.same_phrase():
            return None
        since = self.active.since if self.active is not None else self.won_at
        return round((asyncio.get_running_loop().time() - since) * 1000)

    def same_phrase(self) -> bool:
        """Whether a wake word heard now is the one that the latest election gave to a speaker."""
        return (self.won_at is not None
                and asyncio.get_running_loop().time() - self.won_at < SAME_PHRASE_SECONDS)

    @staticmethod
    def digest(token: str) -> str:
        return hashlib.sha256(token.encode("ascii")).hexdigest()

    def authenticate(self, header: str) -> Row | None:
        if not header.startswith(AUTH_PREFIX):
            return None
        token = header.removeprefix(AUTH_PREFIX)
        if not re.fullmatch(r"[\w-]{43}", token, re.ASCII):
            return None
        with self.store.connect() as db:
            return db.execute(
                "SELECT id,speaker_entity FROM satellite WHERE token_hash=?", (self.digest(token),),
            ).fetchone()

    async def settle(self) -> None:
        """Wait until the speakers can be ranked and the word stands, or time is up. The enforced
        judges hear one clip at a time, the clearest that is here, until they accept one: a verdict
        on any other would only hold up the answer."""
        loop = asyncio.get_running_loop()
        first = loop.time()
        enforced = self.checker is not None and self.checker.enforced
        while (now := loop.time()) < first + (VERDICT_SECONDS if enforced else CLIP_SECONDS):
            entries = {key: entry for key, entry in self.candidates.items()
                       if not entry.result.done()}
            able = standing(entries)
            ranked = [key for key, entry in able.items() if entry.wake is None
                      or not entry.wake.clip_expected or entry.wake.clip_done.is_set()
                      or entry.clarity is not None
                      or now >= first + CLIP_SECONDS and not entry.unjudged]
            leader = able.get(rank(able, ranked)[0])
            doubtful = (enforced and leader is not None and leader.unjudged
                        and not any(entry.accepted for entry in entries.values()))
            if doubtful and not any(entry.unjudged and entry.wake.turn.is_set()
                                    for entry in entries.values()):
                here = [key for key, entry in able.items()
                        if entry.unjudged and entry.wake.clip is not None]
                if here:
                    able[rank(able, here)[0]].wake.turn.set()
            if now >= first + ELECTION_SECONDS and len(ranked) == len(able) and not doubtful:
                return
            await asyncio.sleep(0.01)

    def offer(self, leader: WakeCandidate, heard: tuple | None):
        """Move the conversation to the speaker that won the wake word, from one that only waited
        for speech when the word came, or does so by now. If that one heard the word clearly
        better, it keeps the conversation: the user is talking to it, wake word or not."""
        rival = self.active
        if rival is None:
            return
        frames = heard[1] if heard is not None and heard[0] is rival else None
        if frames is None and (frames := rival.session.hearing()) is None:
            return  # Busy, when the word came and now.
        there = rise(wake_levels(frames))
        here = leader.wake.heard_clarity if leader.wake is not None else None
        if None not in (here, there) and there >= here + CLARITY_MARGIN_DB:
            LOGGER.info("speaker keeps call=%s from=%s clarity_db=%.1f from_clarity_db=%.1f",
                        rival.call_id, leader.call_id, there, here)
        elif rival.session.hand_over():
            LOGGER.info("speaker handover call=%s from=%s clarity_db=%s from_clarity_db=%s",
                        leader.call_id, rival.call_id,
                        *(value and f"{value:.1f}" for value in (here, there)))

    async def choose_winner(self, heard: tuple | None = None):
        """Hold the election. However it goes, every speaker in it gets an answer, and the next
        wake word gets an election of its own."""
        try:
            await self.settle()
        finally:
            candidates, self.candidates = self.candidates, {}
            self.election_task = None
            try:
                if candidates:
                    self.decide(candidates, heard)
            finally:
                for entry in candidates.values():
                    if not entry.result.done():
                        entry.result.set_result(False)

    def decide(self, candidates: dict, heard: tuple | None):
        """Tell the speakers which of them won, and offer that one the conversation that another
        speaker has. `heard`: that speaker's call and what it had heard when the wake word came."""
        with self.store.connect() as db:
            valid = {row[0] for row in db.execute("SELECT id FROM satellite")}
        entered = {key: entry for key, entry in candidates.items()
                   if key in valid and not entry.result.done()}
        eligible = list(standing(entered))
        rejected = [key for key in entered if key not in eligible]
        # Dict order is arrival order, so ties favor the first nomination.
        winner, reason = rank(candidates, eligible)
        leader = candidates[winner] if winner is not None else None
        first = next(iter(candidates.values())).received_at
        decided_ms = round((asyncio.get_running_loop().time() - first) * 1000)
        summary = [
            {
                "call": entry.call_id, "speaker": entry.speaker_entity or key[:8],
                "confidence": entry.confidence,
                "arrival_ms": round((entry.received_at - first) * 1000),
                "eligible": key in eligible,
                **(entry.wake.summary() if entry.wake is not None else {}),
                **({"rejected_by": entry.rejected_by} if entry.rejected_by else {}),
            }
            for key, entry in candidates.items()
        ]
        LOGGER.info("speaker election winner=%s reason=%s decided_ms=%d candidates=%s",
                    leader.call_id if leader else None, reason, decided_ms,
                    json.dumps(summary, ensure_ascii=False))
        if leader is not None:
            self.won_at = first
            self.offer(leader, heard)
        for identifier, entry in candidates.items():
            if not entry.result.done():
                entry.report.update(
                    result="won" if identifier == winner
                    else "rejected" if identifier in rejected else "lost",
                    reason=reason, winner=leader.call_id if leader else None,
                    candidates=len(candidates), decided_ms=decided_ms)
                entry.result.set_result(identifier == winner)

    async def elect(self, identifier, confidence, *, call_id=None, speaker_entity=None,
                    wake=None, check=None, report=None) -> bool:
        if (same_phrase := self.same_phrase()) or identifier in self.candidates:
            self.skipped(call_id, speaker_entity or identifier[:8],
                         "voice_active" if same_phrase else "same_pairing", report)
            return False
        loop = asyncio.get_running_loop()
        result = loop.create_future()
        candidate = self.candidates[identifier] = WakeCandidate(
            confidence, call_id or identifier, speaker_entity, loop.time(), result, wake, check,
            report if report is not None else {},
        )
        if self.election_task is None:
            # Asked now: the speaker in the conversation hears this wake word, and what the user
            # says after it, too.
            rival = self.active
            heard = (rival, rival.session.hearing()) if rival is not None else None
            self.election_task = asyncio.create_task(self.choose_winner(heard))
        try:
            return await result
        finally:
            if self.candidates.get(identifier) is candidate:
                del self.candidates[identifier]

    def skipped(self, call_id, speaker, reason, report):
        LOGGER.info("speaker skipped call=%s speaker=%s reason=%s active_ms=%s",
                    call_id, speaker, reason, self.active_ms())
        if report is not None:
            report.update(result="skipped", reason=reason)

    @staticmethod
    async def take_conversation(app, since: float) -> bool:
        """Take the voice conversation for the speaker that won the election begun at `since`. It
        is free, or about to be, unless the speaker that has it is busy."""
        # After the latest verdicts too, the answer reaches the speaker's integration before it
        # accepts the word itself, 1.6 s after the word.
        until = max(since + HANDOVER_SECONDS, asyncio.get_running_loop().time() + .2)
        try:
            async with asyncio.timeout_at(until):
                await app.voice_slot.acquire()
        except TimeoutError:
            return False
        return True

    def over(self, call: SpeakerCall):
        if self.active is call:
            self.active = None
        if self.won_at == call.since:
            self.won_at = None

    async def handle(self, socket, app):
        pairing = self.authenticate(socket.request.headers.get("Authorization", ""))
        if pairing is None or socket.request.path != "/audio" or socket.subprotocol != SUBPROTOCOL:
            await socket.close(code=1008)
            return
        identifier = pairing["id"]
        try:
            async with asyncio.timeout(3):
                payload = json.loads(await socket.recv())
            if isinstance(payload, dict) and payload.get("type") == "announce":
                await self.announce(socket, app, pairing, payload)
                return
            if not isinstance(payload, dict) or payload.get("type") != "wake":
                await socket.close(code=1003)
                return
            confidence = payload.get("confidence")
            if type(confidence) is not int or not 0 <= confidence <= 1000:
                await socket.close(code=1003)
                return
            call_id = call_id_of(payload)
            speaker_entity = payload.get("speaker_entity")
            if speaker_entity != pairing["speaker_entity"]:
                await self.reject_speaker(socket, call_id, pairing)
                return
            await self.wake(socket, app, identifier, payload, confidence, call_id,
                            speaker_entity)
        except (ConnectionClosed, ValueError, TimeoutError):
            return

    async def wake(self, socket, app, identifier, payload, confidence, call_id, speaker_entity):
        """A speaker heard its wake word: the speaker that heard it best gets the conversation.
        A speaker that sends its wake word clip streams it, then the command, from the start."""
        # A speaker that plays a wake sound while its microphone streams says for how long.
        wake_sound_ms = payload.get("wake_sound_ms", 0)
        if type(wake_sound_ms) is not int or not 0 <= wake_sound_ms <= 3000:
            wake_sound_ms = 0
        speaker = speaker_entity or identifier[:8]
        wake = WakeWord.from_payload(payload.get("wake"))
        audio = AudioSocket(socket, wake)
        audio.read_ahead()
        check = None
        if wake is not None and self.checker is not None and self.checker.active:
            check = asyncio.create_task(self.checker.check(wake, call_id=call_id,
                                                           speaker=speaker))
        report, session = {}, None
        try:
            if self.active is None and app.voice_slot.locked():
                # The dashboard has the conversation, or a reminder that is about to be said.
                self.skipped(call_id, speaker, "voice_active", report)
                await socket.send(skip("voice_active"))
                return
            if not await self.elect(identifier, confidence, call_id=call_id,
                                    speaker_entity=speaker_entity, wake=wake, check=check,
                                    report=report):
                await socket.send(skip(SKIP_REASONS.get(report.get("result"))
                                       or report.get("reason") or "election"))
                return
            since = self.won_at
            if not await self.take_conversation(app, since):
                self.skipped(call_id, speaker, "voice_active", report)
                await socket.send(skip("voice_active"))
                return
            call = self.active = SpeakerCall(identifier, call_id, since, socket)
            # The conversation is free again once the call ends for its speaker (hold.close),
            # although its last answer may still be finishing.
            with ExitStack() as hold:
                hold.callback(app.voice_slot.release)
                hold.callback(self.over, call)
                if wake is not None and wake.clip_expected:
                    # Ready accepts the word, and the device's wake sound plays from then on.
                    wake_sound_ms = wake.accepted_sound_ms()
                session = call.session = self.session(
                    audio, app, payload, call_id, speaker_entity, wake_sound_ms=wake_sound_ms,
                    on_over=hold.close)
                if wake is not None:
                    # The clip holds the room before the word: the first turn starts with its
                    # background level rather than learning it after the wake sound. It comes
                    # ahead of the command, if not before the election is over.
                    wake.when_heard(lambda: session.levels.extend(wake.background()))
                await session.run()
        finally:
            if wake is not None:
                task = asyncio.create_task(self.keep(app, wake, check, call_id, speaker_entity,
                                                     report, session))
                self.keeping.add(task)
                task.add_done_callback(self.keeping.discard)

    async def keep(self, app, wake, check, call_id, speaker_entity, report, session):
        """Complete a wake word's record once its call is over, log it and keep it, with its clip
        when that came: every wake word counts, whether it won, lost, was declined or skipped."""
        result = None
        if check is not None:
            wake.turn.set()
            try:
                async with asyncio.timeout(30):
                    result = await check
                    result = await self.checker.complete(wake, result)
            except Exception:  # A failed check leaves the record without verdicts.
                LOGGER.warning("wake check call=%s failed", call_id, exc_info=True)
        if wake.clip is not None:
            await _wait_set(wake.tail_done, 2)
        outcome = outcome_of(session)
        LOGGER.info(
            "wake record call=%s speaker=%s word=%s result=%s average=%s clip=%s %s outcome=%s",
            call_id, speaker_entity, json.dumps(wake.word, ensure_ascii=False),
            report.get("result", "none"), "none" if wake.average is None else f"{wake.average:.2f}",
            "yes" if wake.clip is not None else "missing" if wake.clip_expected else "none",
            result.scores() if result is not None else f"peak={wake.peak}",
            ",".join(outcome["outcomes"]) or outcome["reason"] if outcome else "none")
        if self.clips is None or not app.store.settings()["save_wake_clips"]:
            return
        record = {
            "version": 2, "call": call_id, "speaker": speaker_entity, "word": wake.word,
            "device": {"average": wake.average, "peak": wake.peak, "cutoff": wake.cutoff,
                       "clarity": wake.own_clarity},
            "levels": {f"ch{channel}": {"wake_db": round(levels[0], 2),
                                        "background_db": round(levels[1], 2)}
                       for channel, levels in enumerate(wake.levels) if levels is not None},
            "clip_arrived_ms": wake.clip_ms,
            "clip": "yes" if wake.clip is not None else "missing" if wake.clip_expected
                    else "none",
            "election": report,
            "checks": result.record() if result is not None else None,
            "verify_ms": result.verify_ms if result is not None else None,
            "outcome": outcome,
        }
        try:
            await asyncio.to_thread(self.clips.save, record, wake)
        except OSError as error:
            LOGGER.warning("wake clip call=%s not saved (%s)", call_id, type(error).__name__)

    @staticmethod
    async def reject_speaker(socket, call_id, pairing):
        LOGGER.warning("speaker rejected call=%s pairing=%s reason=wrong_speaker",
                       call_id, pairing["id"][:8])
        await socket.close(code=1008, reason="Use a token paired to this HA speaker")

    @staticmethod
    def session(audio, app, payload, call_id, speaker_entity, **options) -> VoiceSession:
        """The household conversation a speaker's call carries."""
        return VoiceSession(
            audio, app, HOUSEHOLD, household=True, call_id=call_id,
            speaker_entity=speaker_entity,
            endpointing=Endpointing.from_payload(payload.get("vad")),
            asides=payload.get("asides") is True, **options,
        )

    async def announce(self, socket, app, pairing, payload):
        """A speaker calls back to say a due reminder that Bratan asked it to play.

        The reminder's delivery holds the voice slot and hands it to this call."""
        call_id = call_id_of(payload)
        speaker_entity = payload.get("speaker_entity")
        if speaker_entity is None or speaker_entity != pairing["speaker_entity"]:
            await self.reject_speaker(socket, call_id, pairing)
            return
        announcement = self.announcements.get(speaker_entity)
        if (announcement is None or announcement.claimed.is_set()
                or announcement.id != payload.get("announcement")):
            LOGGER.info("speaker skipped call=%s speaker=%s reason=unknown_announcement",
                        call_id, speaker_entity)
            await socket.send(skip("unknown_announcement"))
            return
        announcement.claimed.set()
        call = self.active = SpeakerCall(pairing["id"], call_id, asyncio.get_running_loop().time(),
                                         socket)
        with ExitStack() as hold:
            hold.callback(announcement.release)
            hold.callback(self.over, call)
            hold.callback(announcement.resolve, "call_ended")
            call.session = self.session(AudioSocket(socket), app, payload, call_id, speaker_entity,
                                        announcement=announcement, on_over=hold.close)
            await call.session.run()


def outcome_of(session) -> dict | None:
    """How a speaker's call went, for its wake word's record."""
    outcomes = getattr(session, "outcomes", None)
    reason = getattr(session, "closed_reason", None)
    if not isinstance(outcomes, list) or not isinstance(reason, str):
        return None
    onset = getattr(session, "first_onset_ms", None)
    return {"reason": reason, "outcomes": [item for item in outcomes if isinstance(item, str)],
            "first_onset_ms": onset if type(onset) is int else None}


async def _wait_set(event: asyncio.Event, seconds: float) -> None:
    try:
        async with asyncio.timeout(seconds):
            await event.wait()
    except TimeoutError:
        pass


class AudioSocket:
    """Translate one satellite connection to the same audio stream used by the browser.

    A call that starts with its wake word clip is read ahead while Bratan chooses a speaker:
    the clip goes to its WakeWord, the start of the command to the session later."""

    client_state = WebSocketState.CONNECTED

    def __init__(self, socket, wake: WakeWord | None = None):
        self.socket = socket
        self.wake = wake if wake is not None and wake.clip_expected else None
        self.pending = deque()
        self.reader = None

    def read_ahead(self) -> None:
        if self.wake is not None:
            self.reader = asyncio.create_task(self._read_ahead())

    async def _read_ahead(self):
        """Read the clip and the audio after it; stop at a text message or the end."""
        while not self.wake.tail_done.is_set():
            message = await self._next()
            if message is None:
                continue
            self.pending.append(message)
            if "bytes" not in message:
                break

    async def _next(self) -> dict | None:
        """The socket's next message for the session; None for the clip's own messages."""
        try:
            message = await self.socket.recv()
        except ConnectionClosed:
            if self.wake is not None:
                self.wake.end()
            return {"type": "websocket.disconnect"}
        wake = self.wake
        if wake is not None and not wake.tail_done.is_set():
            if isinstance(message, bytes):
                if wake.receiving_clip:
                    message = wake.take(message)
                    if not message:
                        return None
                if wake.clip_done.is_set():
                    wake.add_tail(message)
                else:
                    wake.end()  # Audio without the clip announced first: there is no clip.
            elif wake.sizes is None and not wake.clip_done.is_set() and wake.header(message):
                return None
            else:
                wake.end()
        return {"type": "websocket.receive",
                "bytes" if isinstance(message, bytes) else "text": message}

    async def receive(self):
        if self.reader is not None:
            reader, self.reader = self.reader, None
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        if self.pending:
            return self.pending.popleft()
        while (message := await self._next()) is None:
            pass
        return message

    async def send_json(self, value):
        await self._send(json.dumps(value, ensure_ascii=False))

    async def send_bytes(self, value):
        await self._send(value)

    async def _send(self, value):
        try:
            await self.socket.send(value)
        except ConnectionClosed as error:
            raise WebSocketDisconnect() from error


class Certificate:
    """The listener's TLS certificate and key, which may be renewed while the app runs."""

    def __init__(self, *files: Path):
        self.files, self.context, self.loaded = files, None, None

    def load(self) -> ssl.SSLContext:
        """The settings of new connections. Renewed files are tried apart first: a certificate
        whose key is not there yet must leave the one in use alone."""
        found = [file.stat().st_mtime_ns for file in self.files]
        if found != self.loaded:
            fresh = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            fresh.minimum_version = ssl.TLSVersion.TLSv1_2
            fresh.load_cert_chain(*self.files)
            if self.context is None:
                self.context = fresh
            else:
                self.context.load_cert_chain(*self.files)
            self.loaded = found
        return self.context


async def satellite_listener(app, cert: Path, key: Path) -> None:
    """Let the speakers call. The rest of the app does without them while the port or its
    certificate is not available."""
    certificate, satellites = Certificate(cert, key), app.satellites

    async def handle(socket):
        await satellites.handle(socket, app)

    while True:
        try:
            async with serve(handle, "0.0.0.0", SATELLITE_PORT, ssl=certificate.load(),
                             max_size=8192, max_queue=8, compression=None, origins=[None],
                             subprotocols=[SUBPROTOCOL], close_timeout=1, open_timeout=3):
                LOGGER.info("voice event=listening")
                satellites.problem = None
                while True:
                    await asyncio.sleep(CERTIFICATE_SECONDS)
                    try:
                        certificate.load()
                    except OSError as error:
                        LOGGER.warning("voice event=certificate_not_renewed error=%s",
                                       type(error).__name__)
        except Exception as error:  # It is tried again, whatever it was.
            problem = str(error) or type(error).__name__
            if satellites.problem != problem:
                LOGGER.exception("voice event=not_listening error=%s", type(error).__name__)
            satellites.problem = problem
        await asyncio.sleep(LISTENER_SECONDS)
