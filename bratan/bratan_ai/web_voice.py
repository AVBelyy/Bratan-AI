"""Voice routes: the dashboard's voice socket and its tickets, speaker pairing and the wake word
clips kept for evaluation."""

import asyncio
import os
import tempfile
from contextlib import ExitStack, suppress
from pathlib import Path

from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from .errors import AppError
from .runtime import SUPERVISOR_PEER, json_body, runtime
from .voice_session import VoiceSession

VOICE_PROTOCOL = "bratan-voice"


async def voice_ticket(request: Request) -> Response:
    app = runtime(request)
    if app.demo:
        raise AppError("The demo has no voice.")
    app.store.require_key()
    body = await json_body(request)
    thread_id = body.get("thread_id")
    if not isinstance(thread_id, str):
        raise AppError("Choose a conversation first.")
    with app.store.connect() as db:
        app.journal.access(db, thread_id, request.state.user, active=True)
    ticket = app.tickets.issue(
        request.state.user, thread_id, debug=body.get("debug") is True,
    )
    return JSONResponse({"ticket": ticket})


async def voice_audio(socket: WebSocket) -> None:
    app = socket.app.state.runtime
    protocols = socket.scope.get("subprotocols", [])
    user = socket.headers.get("x-remote-user-id", "")
    if (app.demo or not socket.client or socket.client.host != SUPERVISOR_PEER or not user
            or len(protocols) != 2 or protocols[0] != VOICE_PROTOCOL
            or socket.headers.get("sec-fetch-site") == "cross-site"):
        await socket.close(code=1008)
        return
    ticket = app.tickets.consume(protocols[1], user)
    if ticket is None:
        await socket.close(code=1008)
        return
    try:
        verified = await app.home.is_admin(user)
        if verified:
            with app.store.connect() as db:
                app.journal.access(db, ticket.thread_id, user, active=True)
    except AppError:
        verified = False
    if not verified:
        await socket.close(code=1008)
        return

    await socket.accept(subprotocol=VOICE_PROTOCOL)
    session = VoiceSession(
        socket, app, user, thread_id=ticket.thread_id, debug=ticket.debug,
    )
    try:
        if app.voice_slot.locked():
            await session.send("error", "Another voice conversation is active.")
        else:
            await app.voice_slot.acquire()
            with ExitStack() as hold:
                hold.callback(app.voice_slot.release)
                session.on_over = hold.close
                await session.run()
    finally:
        if socket.application_state == socket.client_state == WebSocketState.CONNECTED:
            with suppress(OSError, WebSocketDisconnect):
                await socket.close()


async def satellites_view(request: Request) -> Response:
    app = runtime(request)
    satellites = app.satellites
    if request.method == "POST":
        body = await json_body(request)
        if "revoke" in body:
            await satellites.revoke(body["revoke"])
            return Response(status_code=204)
        entity_id = body.get("speaker_entity")
        if entity_id is None:
            return JSONResponse(satellites.pair(body.get("label")), status_code=201)
        if not satellites.enabled:
            raise AppError("Enable the satellite listener in the Home Assistant app options.")
        speaker = next((item for item in await app.home.voice_speakers()
                        if item["entity_id"] == entity_id), None)
        if speaker is None:
            raise AppError("Choose a discovered Home Assistant voice speaker.", 404)
        return JSONResponse(satellites.pair(speaker["name"][:80], speaker_entity=entity_id),
                            status_code=201)
    speakers = await app.home.voice_speakers() if satellites.enabled else []
    return JSONResponse({"enabled": satellites.enabled, "problem": satellites.problem,
                         "paired": satellites.paired(), "speakers": speakers})


async def wake_clips(request: Request) -> Response:
    """Every kept wake word clip with its record, as one zip file (see scripts/wake_eval.py)."""
    clips = runtime(request).satellites.clips
    if clips is None:
        raise AppError("This app keeps no wake word clips.", 404)
    handle, name = tempfile.mkstemp(prefix="wake-clips-", suffix=".zip")
    path = Path(name)
    try:
        with os.fdopen(handle, "wb") as target:
            await asyncio.to_thread(clips.archive, target)
    except BaseException:
        path.unlink(missing_ok=True)  # noqa: ASYNC240 - quick, and the request is ending
        raise
    return FileResponse(path, media_type="application/zip", filename="wake-clips.zip",
                        background=BackgroundTask(path.unlink, missing_ok=True))
