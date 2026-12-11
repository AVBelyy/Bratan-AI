"""Optional authenticated, TLS-only audio endpoint for wake-word satellites."""

import asyncio
import hashlib
import json
import re
import secrets
import ssl
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from starlette.websockets import WebSocketDisconnect, WebSocketState
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .errors import AppError
from .journal import HOUSEHOLD, utcnow
from .voice_session import VoiceSession

AUTH_PREFIX = "Bearer "
SUBPROTOCOL = "bratan-satellite.v2"
ELECTION_SECONDS = .22
SATELLITE_PORT = 8102
SATELLITE_DDL = """
CREATE TABLE IF NOT EXISTS satellite (
    id TEXT PRIMARY KEY, label TEXT NOT NULL, token_hash TEXT NOT NULL UNIQUE,
    created TEXT NOT NULL
);
"""


class Satellites:
    def __init__(self, store, *, enabled: bool):
        self.store = store
        self.enabled = enabled
        self.candidates = {}
        self.election_task = None
        self.active_id = None
        self.active_socket = None
        with store.connect() as db:
            db.executescript(SATELLITE_DDL)

    def paired(self) -> list[dict]:
        with self.store.connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT id,label,created FROM satellite ORDER BY label"
            )]

    def pair(self, label: str) -> dict:
        if not self.enabled:
            raise AppError("Enable the satellite listener in the Home Assistant app options.")
        if not isinstance(label, str) or not 1 <= len(label.strip()) <= 80:
            raise AppError("Enter a short satellite name.")
        identifier, token = uuid4().hex, secrets.token_urlsafe(32)
        with self.store.connect() as db:
            db.execute("INSERT INTO satellite VALUES (?,?,?,?)",
                       (identifier, label.strip(), self.digest(token), utcnow()))
        return {"id": identifier, "token": token}

    async def revoke(self, identifier: str):
        if not isinstance(identifier, str):
            raise AppError("Choose a paired satellite.")
        with self.store.connect() as db:
            db.execute("DELETE FROM satellite WHERE id=?", (identifier,))
        if self.active_id == identifier and self.active_socket is not None:
            await self.active_socket.close(code=1008)

    @staticmethod
    def digest(token: str) -> str:
        return hashlib.sha256(token.encode("ascii")).hexdigest()

    def authenticate(self, header: str) -> str | None:
        if not header.startswith(AUTH_PREFIX):
            return None
        token = header.removeprefix(AUTH_PREFIX)
        if not re.fullmatch(r"[\w-]{43}", token, re.ASCII):
            return None
        with self.store.connect() as db:
            row = db.execute(
                "SELECT id FROM satellite WHERE token_hash=?", (self.digest(token),),
            ).fetchone()
        return row["id"] if row else None

    async def choose_winner(self):
        await asyncio.sleep(ELECTION_SECONDS)
        candidates, self.candidates = self.candidates, {}
        self.election_task = None
        if not candidates:
            return
        winner = min(candidates, key=lambda key: (-candidates[key][0], key))
        with self.store.connect() as db:
            valid = {row[0] for row in db.execute("SELECT id FROM satellite")}
        if winner not in valid:
            winner = min(valid & candidates.keys(),
                         key=lambda key: (-candidates[key][0], key), default=None)
        for identifier, (_, result) in candidates.items():
            if not result.done():
                result.set_result(identifier == winner)
        self.active_id = winner

    async def elect(self, identifier: str, confidence: int) -> bool:
        if self.active_id or identifier in self.candidates:
            return False
        result = asyncio.get_running_loop().create_future()
        self.candidates[identifier] = (confidence, result)
        if self.election_task is None:
            self.election_task = asyncio.create_task(self.choose_winner())
        try:
            return await result
        finally:
            self.candidates.pop(identifier, None)

    async def handle(self, socket, app):
        user = self.authenticate(socket.request.headers.get("Authorization", ""))
        if user is None or socket.request.path != "/audio" or socket.subprotocol != SUBPROTOCOL:
            await socket.close(code=1008)
            return
        try:
            async with asyncio.timeout(3):
                payload = json.loads(await socket.recv())
            if not isinstance(payload, dict) or payload.get("type") != "wake":
                await socket.close(code=1003)
                return
            confidence = payload.get("confidence")
            if type(confidence) is not int or not 0 <= confidence <= 1000:
                await socket.close(code=1003)
                return
            call_id = payload.get("call_id")
            if not isinstance(call_id, str) or not re.fullmatch("[a-f0-9]{16}", call_id):
                call_id = None
            if app.voice_slot.locked() or not await self.elect(user, confidence):
                await socket.send('{"type":"skip","value":null}')
                return
            self.active_socket = socket
            try:
                if app.voice_slot.locked():
                    await socket.send('{"type":"skip","value":null}')
                    return
                async with app.voice_slot:
                    await VoiceSession(
                        AudioSocket(socket), app, HOUSEHOLD, household=True, call_id=call_id,
                    ).run()
            finally:
                self.active_id = self.active_socket = None
        except (ConnectionClosed, ValueError, TimeoutError):
            return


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
