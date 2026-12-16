"""Optional authenticated, TLS-only audio endpoint for wake-word satellites."""

import asyncio
import hashlib
import json
import logging
import re
import secrets
import ssl
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from sqlite3 import IntegrityError, Row
from uuid import uuid4

from starlette.websockets import WebSocketDisconnect, WebSocketState
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .errors import AppError
from .journal import HOUSEHOLD, utcnow
from .voice_session import Endpointing, VoiceSession

AUTH_PREFIX = "Bearer "
LOGGER = logging.getLogger("uvicorn.error").getChild("voice")
SUBPROTOCOL = "bratan-satellite.v2"
SPEAKER_ENTITY = re.compile(r"assist_satellite\.[a-z0-9_]{1,238}\Z")
ELECTION_SECONDS = .22
SATELLITE_PORT = 8102
CALL_ID = re.compile("[a-f0-9]{16}")
SKIP = '{"type":"skip","value":null}'  # Another speaker or conversation has this call.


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


class Satellites:
    def __init__(self, store, *, enabled: bool):
        self.store = store
        self.enabled = enabled
        self.candidates = {}
        self.election_task = None
        self.active_id = None
        self.active_since = None  # Event-loop time when the active speaker call began.
        self.active_socket = None
        # Due reminders by speaker entity, each waiting for its speaker to call back.
        self.announcements = {}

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
        if self.active_id == identifier and self.active_socket is not None:
            await self.active_socket.close(code=1008)

    def active_ms(self) -> int | None:
        """How long the current speaker call has held the voice, for skip logs: a wake from a
        second speaker soon after is usually the same request heard twice."""
        if self.active_id is None or self.active_since is None:
            return None
        return round((asyncio.get_running_loop().time() - self.active_since) * 1000)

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

    async def choose_winner(self):
        await asyncio.sleep(ELECTION_SECONDS)
        candidates, self.candidates = self.candidates, {}
        self.election_task = None
        if not candidates:
            return
        with self.store.connect() as db:
            valid = {row[0] for row in db.execute("SELECT id FROM satellite")}
        eligible = [key for key, entry in candidates.items()
                    if key in valid and not entry.result.done()]
        # Dict order is arrival order. Equal scores therefore favor the first nomination.
        winner = max(eligible, key=lambda key: candidates[key].confidence, default=None)
        leader = candidates[winner] if winner is not None else None
        reason = "no_eligible_candidate"
        if len(eligible) == 1:
            reason = "only_candidate"
        elif leader is not None:
            tied = sum(candidates[key].confidence == leader.confidence for key in eligible) > 1
            reason = "first_arrival" if tied else "highest_confidence"
        first = next(iter(candidates.values())).received_at
        decided_ms = round((asyncio.get_running_loop().time() - first) * 1000)
        summary = [
            {
                "call": entry.call_id, "speaker": entry.speaker_entity or key[:8],
                "confidence": entry.confidence,
                "arrival_ms": round((entry.received_at - first) * 1000),
                "eligible": key in eligible,
            }
            for key, entry in candidates.items()
        ]
        LOGGER.info("speaker election winner=%s reason=%s decided_ms=%d candidates=%s",
                    leader.call_id if leader else None, reason, decided_ms, json.dumps(summary))
        self.active_id = winner
        self.active_since = asyncio.get_running_loop().time()
        for identifier, entry in candidates.items():
            if not entry.result.done():
                entry.result.set_result(identifier == winner)

    async def elect(self, identifier, confidence, *, call_id=None, speaker_entity=None) -> bool:
        if self.active_id or identifier in self.candidates:
            LOGGER.info("speaker skipped call=%s speaker=%s reason=%s active_ms=%s",
                        call_id, speaker_entity or identifier[:8],
                        "voice_active" if self.active_id else "same_pairing", self.active_ms())
            return False
        loop = asyncio.get_running_loop()
        result = loop.create_future()
        candidate = self.candidates[identifier] = WakeCandidate(
            confidence, call_id or identifier, speaker_entity, loop.time(), result,
        )
        if self.election_task is None:
            self.election_task = asyncio.create_task(self.choose_winner())
        try:
            return await result
        except asyncio.CancelledError:
            if self.active_id == identifier and self.active_socket is None:
                self.active_id = None
            raise
        finally:
            if self.candidates.get(identifier) is candidate:
                del self.candidates[identifier]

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
            # A speaker that plays a wake sound while its microphone streams says for how long.
            wake_sound_ms = payload.get("wake_sound_ms", 0)
            if type(wake_sound_ms) is not int or not 0 <= wake_sound_ms <= 3000:
                wake_sound_ms = 0
            speaker_entity = payload.get("speaker_entity")
            if speaker_entity != pairing["speaker_entity"]:
                await self.reject_speaker(socket, call_id, pairing)
                return
            if app.voice_slot.locked():
                LOGGER.info("speaker skipped call=%s speaker=%s reason=voice_active active_ms=%s",
                            call_id, speaker_entity or identifier[:8], self.active_ms())
                await socket.send(SKIP)
                return
            if not await self.elect(identifier, confidence, call_id=call_id,
                                    speaker_entity=speaker_entity):
                await socket.send(SKIP)
                return
            self.active_socket = socket
            try:
                if app.voice_slot.locked():
                    LOGGER.info("speaker skipped call=%s speaker=%s reason=voice_active",
                                call_id, speaker_entity or identifier[:8])
                    await socket.send(SKIP)
                    return
                async with app.voice_slot:
                    await self.session(socket, app, payload, call_id, speaker_entity,
                                       wake_sound_ms=wake_sound_ms).run()
            finally:
                self.active_id = self.active_socket = None
        except (ConnectionClosed, ValueError, TimeoutError):
            return

    @staticmethod
    async def reject_speaker(socket, call_id, pairing):
        LOGGER.warning("speaker rejected call=%s pairing=%s reason=wrong_speaker",
                       call_id, pairing["id"][:8])
        await socket.close(code=1008, reason="Use a token paired to this HA speaker")

    @staticmethod
    def session(socket, app, payload, call_id, speaker_entity, **options) -> VoiceSession:
        """The household conversation a speaker's call carries."""
        return VoiceSession(
            AudioSocket(socket), app, HOUSEHOLD, household=True, call_id=call_id,
            speaker_entity=speaker_entity,
            endpointing=Endpointing.from_payload(payload.get("vad")), **options,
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
            await socket.send(SKIP)
            return
        announcement.claimed.set()
        self.active_id, self.active_socket = pairing["id"], socket
        self.active_since = asyncio.get_running_loop().time()
        try:
            await self.session(socket, app, payload, call_id, speaker_entity,
                               announcement=announcement).run()
        finally:
            self.active_id = self.active_socket = None
            announcement.resolve("call_ended")
            announcement.release()


class AudioSocket:
    """Translate one satellite connection to the same audio stream used by the browser."""

    client_state = WebSocketState.CONNECTED

    def __init__(self, socket):
        self.socket = socket

    async def receive(self):
        try:
            message = await self.socket.recv()
        except ConnectionClosed:
            return {"type": "websocket.disconnect"}
        return {"type": "websocket.receive",
                "bytes" if isinstance(message, bytes) else "text": message}

    async def send_json(self, value):
        await self._send(json.dumps(value, ensure_ascii=False))

    async def send_bytes(self, value):
        await self._send(value)

    async def _send(self, value):
        try:
            await self.socket.send(value)
        except ConnectionClosed as error:
            raise WebSocketDisconnect() from error


@asynccontextmanager
async def satellite_listener(app, cert: Path | None, key: Path | None):
    if cert is None or key is None:
        yield
        return
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(cert, key)

    async def handle(socket):
        await app.satellites.handle(socket, app)

    async with serve(handle, "0.0.0.0", SATELLITE_PORT, ssl=context, max_size=8192,
                     max_queue=8, compression=None, origins=[None],
                     subprotocols=[SUBPROTOCOL], close_timeout=1, open_timeout=3):
        yield
