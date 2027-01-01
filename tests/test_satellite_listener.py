"""The speakers' TLS listener, and the reference Linux satellite that talks to it."""

import asyncio
import json
import os
import ssl
from argparse import Namespace
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from bratan_ai import satellite
from bratan_ai.errors import AppError
from bratan_ai.satellite import SUBPROTOCOL, AudioSocket, Satellites, SpeakerCall, rank
from bratan_ai.store import Store
from bratan_ai.wake_check import WakeWord
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
from cryptography.x509.oid import NameOID
from starlette.websockets import WebSocketDisconnect
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, ConnectionClosedOK, WebSocketException

SPEAKER = "assist_satellite.example_speaker"
REPLY = b"\x01\x02" * 480
spec = spec_from_file_location("satellite_client",
                               Path(__file__).parents[1] / "satellite/client.py")
client = module_from_spec(spec)
spec.loader.exec_module(client)


def issue(directory, serial=1):
    """A certificate for this computer, as its owner makes one for the speakers."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now, public = datetime.now(UTC), key.public_key()
    signed = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(public)
        .serial_number(serial).not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(public), critical=False)
        .sign(key, hashes.SHA256()))
    directory.mkdir(exist_ok=True)
    (directory / "cert.pem").write_bytes(signed.public_bytes(Encoding.PEM))
    (directory / "key.pem").write_bytes(
        key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
    return directory / "cert.pem", directory / "key.pem"


@pytest.fixture(scope="module")
def certificate(tmp_path_factory):
    return issue(tmp_path_factory.mktemp("ssl"))


async def until(condition):
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(.001)


class Session:
    """A conversation of one turn: it hears the user, replies and hears the user again."""

    made = []

    def __init__(self, audio, app, user, **options):
        self.audio, self.options, self.levels, self.heard = audio, options, [], []
        self.made.append(self)

    async def hear(self, *texts):
        while (message := await self.audio.receive()).get("text") not in texts:
            self.heard.append(message)
        self.heard.append(message)

    async def run(self):
        await self.audio.send_json({"type": "ready"})
        self.heard.append(await self.audio.receive())
        for event in ("processing", "reply"):
            await self.audio.send_json({"type": event})
        await self.audio.send_bytes(REPLY)
        await self.audio.send_json({"type": "audio_end"})
        await self.hear("playback_finished")
        await self.hear("listen")
        for event in ("review", "closed"):
            await self.audio.send_json({"type": event})


@pytest.fixture
def listening(monkeypatch, certificate, tmp_path):
    """The app's listener on a free port of this computer: `async with listening() as (url,
    satellites, app)`."""
    served, Session.made = satellite.serve, []
    monkeypatch.setattr(satellite, "VoiceSession", Session)

    @asynccontextmanager
    async def listen(files=certificate):
        satellites = Satellites(Store(tmp_path), enabled=True)
        app = SimpleNamespace(satellites=satellites, voice_slot=asyncio.Lock(),
                              store=satellites.store, port=None)

        @asynccontextmanager
        async def serve(handle, host, port, **options):
            assert (host, port) == ("0.0.0.0", satellite.SATELLITE_PORT)
            async with served(handle, "127.0.0.1", 0, **options) as server:
                app.port = server.sockets[0].getsockname()[1]
                yield

        monkeypatch.setattr(satellite, "serve", serve)
        listener = asyncio.create_task(satellite.satellite_listener(app, *files))
        try:
            await until(lambda: app.port or satellites.problem)
            yield f"wss://localhost:{app.port}/audio", satellites, app
        finally:
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)

    return listen


@pytest.mark.parametrize(("token", "path", "message", "code"), [
    ("", "", None, 1008), ("Bearer short", "", None, 1008), ("paired", "/other", None, 1008),
    ("paired", "", "[]", 1003), ("paired", "", '{"type": "hello"}', 1003),
    ("paired", "", '{"type": "wake", "confidence": "high"}', 1003),
    ("paired", "", "not JSON", 1000)])
def test_only_a_paired_speaker_with_a_wake_word_is_heard(
        listening, certificate, token, path, message, code):
    async def scenario():
        async with listening() as (url, satellites, _):
            paired = "Bearer " + satellites.pair("Study")["token"]
            async with connect(
                    url + path, proxy=None, subprotocols=[SUBPROTOCOL],
                    ssl=ssl.create_default_context(cafile=certificate[0]),
                    additional_headers={"Authorization": paired if token == "paired" else token},
            ) as socket:
                if message is not None:
                    await socket.send(message)
                with pytest.raises(ConnectionClosed):
                    await socket.recv()
                assert socket.close_code == code
        assert not Session.made

    asyncio.run(scenario())


@pytest.mark.parametrize(("payload", "answer"), [
    ({"type": "wake", "confidence": 500, "wake_sound_ms": 9000}, {"type": "ready"}),
    ({"type": "announce", "announcement": "0" * 16},
     {"type": "skip", "value": None, "reason": "unknown_announcement"})])
def test_a_speaker_is_answered_as_it_calls(listening, certificate, payload, answer):
    async def scenario():
        async with listening() as (url, satellites, _):
            token = satellites.pair("Study", speaker_entity=SPEAKER)["token"]
            async with connect(url, proxy=None, subprotocols=[SUBPROTOCOL],
                               ssl=ssl.create_default_context(cafile=certificate[0]),
                               additional_headers={"Authorization": "Bearer " + token}) as socket:
                await socket.send(json.dumps({**payload, "speaker_entity": SPEAKER}))
                assert json.loads(await socket.recv()) == answer
        assert [session.options["wake_sound_ms"] for session in Session.made] == (
            [0] if answer == {"type": "ready"} else [])

    asyncio.run(scenario())


def test_the_app_goes_on_without_its_certificate_and_listens_once_it_is_there(
        listening, monkeypatch, caplog, tmp_path):
    caplog.set_level("INFO")
    monkeypatch.setattr(satellite, "LISTENER_SECONDS", .001)

    async def scenario():
        async with listening((tmp_path / "ssl/cert.pem", tmp_path / "ssl/key.pem")) as (
                _, satellites, app):
            assert "cert.pem" in satellites.problem and app.port is None
            await asyncio.sleep(.01)  # Tried again and again, told once.
            issue(tmp_path / "ssl")
            await until(lambda: app.port and satellites.problem is None)
        assert [record.message for record in caplog.records if "voice" in record.name] == [
            "voice event=not_listening error=FileNotFoundError", "voice event=listening"]

    asyncio.run(scenario())


def test_new_calls_get_a_renewed_certificate(listening, monkeypatch, caplog, tmp_path):
    monkeypatch.setattr(satellite, "CERTIFICATE_SECONDS", .001)
    files = certificate, key = issue(tmp_path / "ssl")
    anyone = ssl.create_default_context()
    anyone.check_hostname, anyone.verify_mode = False, ssl.CERT_NONE

    async def serial(port):
        _, writer = await asyncio.open_connection("127.0.0.1", port, ssl=anyone)
        shown = writer.get_extra_info("ssl_object").getpeercert(binary_form=True)
        writer.close()
        return x509.load_der_x509_certificate(shown).serial_number

    async def scenario():
        async with listening(files) as (_, satellites, app):
            assert await serial(app.port) == 1
            renewed, its_key = issue(tmp_path / "renewed", serial=2)
            certificate.write_bytes(renewed.read_bytes())
            await until(lambda: "certificate_not_renewed error=SSLError" in caplog.text)
            assert await serial(app.port) == 1  # Until its key is there too.
            key.write_bytes(its_key.read_bytes())
            async with asyncio.timeout(5):
                while await serial(app.port) != 2:
                    pass
            assert satellites.problem is None

    asyncio.run(scenario())


@pytest.fixture
def programs(monkeypatch, tmp_path):
    """A microphone that hears silence, and a player that keeps what it plays."""
    directory = tmp_path / "bin"
    directory.mkdir()

    def write(name, script):
        (directory / name).write_text("#!/bin/sh\n" + script)
        (directory / name).chmod(0o755)

    write("arecord", "exec cat /dev/zero\n")
    write("aplay", f"exec cat > '{tmp_path}/played'\n")
    monkeypatch.setenv("PATH", f"{directory}{os.pathsep}{os.environ['PATH']}")
    return write


def arguments(tmp_path, url="wss://localhost/audio", token="t" * 43, mode=0o600, ca_file=None):
    (tmp_path / "token").write_text(token + "\n")
    (tmp_path / "token").chmod(mode)
    return Namespace(url=url, token_file=tmp_path / "token", ca_file=ca_file, confidence=500,
                     capture="default", playback="default")


def test_the_reference_satellite_has_a_conversation(
        listening, certificate, programs, tmp_path, capsys):
    async def scenario():
        async with listening() as (url, satellites, app):
            token = satellites.pair("Study")["token"]
            run = client.run(arguments(tmp_path, url, token, ca_file=certificate[0]))
            await asyncio.wait_for(run, 20)
            await app.voice_slot.acquire()  # Now the dashboard has the conversation.
            await client.run(arguments(tmp_path, url, token, ca_file=certificate[0]))
        [session] = Session.made
        texts = [message["text"] for message in session.heard if "text" in message]
        assert texts == ["playback_finished", "listen"]
        assert session.heard[0]["bytes"] == bytes(client.FRAME)

    asyncio.run(scenario())
    assert (tmp_path / "played").read_bytes() == REPLY
    assert "waiting for confirmation" in capsys.readouterr().out


class Messages:
    """A connection to Bratan that brings these messages."""

    def __init__(self, *messages):
        self.messages, self.send = list(messages), AsyncMock()

    async def __aiter__(self):
        for message in self.messages:
            yield message if isinstance(message, bytes) else json.dumps(message)


@pytest.mark.parametrize(("messages", "refusal"), [
    ([b"odd"], "Invalid or excessive"), ([{"type": "audio_end"}], "empty reply"),
    ([{"type": "error", "value": "Speech failed."}], "Speech failed"),
    ([b"\0\0", {"type": "audio_end"}], "could not finish the reply")])
def test_the_reference_satellite_stops_when_a_reply_fails(programs, tmp_path, messages, refusal):
    programs("aplay", "cat > /dev/null; exit 1\n")
    with pytest.raises((ValueError, RuntimeError), match=refusal):
        asyncio.run(client.conversation(Messages(*messages), arguments(tmp_path)))


@pytest.mark.parametrize(("changes", "answer", "refusal"), [
    ({"mode": 0o644}, None, "mode 0600"), ({"url": "ws://localhost/audio"}, None, "Use the wss://"),
    ({}, {"type": "error", "value": "Bratan is busy."}, "Bratan is busy"),
    ({}, {"type": "hello"}, "was refused")])
def test_the_reference_satellite_needs_a_private_token_and_a_ready_server(
        monkeypatch, tmp_path, changes, answer, refusal):
    socket = AsyncMock()
    socket.recv.return_value = json.dumps(answer)
    socket.__aenter__.return_value = socket
    monkeypatch.setattr(client, "connect", Mock(return_value=socket))
    with pytest.raises((ValueError, RuntimeError), match=refusal):
        asyncio.run(client.run(arguments(tmp_path, **changes)))


@pytest.mark.parametrize(("failure", "said"), [
    (None, ""), (ValueError("Set the token."), "Set the token.\n"),
    (WebSocketException("private"), "Bratan satellite audio connection failed.\n")])
def test_the_reference_satellite_says_why_it_ended(monkeypatch, capsys, failure, said):
    monkeypatch.setattr("sys.argv", ["client", "wss://localhost/audio", "--token-file", "token"])
    monkeypatch.setattr(client, "run", AsyncMock(side_effect=failure))
    if failure is None:
        client.main()
    else:
        with pytest.raises(SystemExit):
            client.main()
    assert capsys.readouterr().err == said


def test_a_program_that_does_not_stop_is_killed():
    process = SimpleNamespace(returncode=None, terminate=Mock(), kill=Mock(),
                              wait=AsyncMock(side_effect=[TimeoutError, -9]))
    asyncio.run(client.stop(process))
    process.terminate.assert_called_once()
    process.kill.assert_called_once()


@pytest.mark.parametrize(("enabled", "label", "entity", "refusal"), [
    (False, "Study", None, "Enable the satellite listener"),
    (True, " ", None, "short satellite name"),
    (True, "Study", "light.example_lamp", "Choose a Home Assistant voice speaker")])
def test_a_speaker_is_paired_by_name_and_entity(tmp_path, enabled, label, entity, refusal):
    satellites = Satellites(Store(tmp_path), enabled=enabled)
    with pytest.raises(AppError, match=refusal):
        satellites.pair(label, speaker_entity=entity)


def test_a_revoked_speaker_leaves_its_conversation(tmp_path):
    async def scenario():
        satellites = Satellites(Store(tmp_path), enabled=True)
        pairing = satellites.pair("Study")["id"]
        satellites.active = SpeakerCall(pairing, "call", 0.0, AsyncMock())
        await satellites.revoke(pairing)
        satellites.active.socket.close.assert_awaited_once_with(code=1008)
        with pytest.raises(AppError, match="Choose a paired satellite"):
            await satellites.revoke(7)

    asyncio.run(scenario())


def test_a_speaker_that_hangs_up_leaves_the_election(tmp_path):
    async def scenario():
        satellites = Satellites(Store(tmp_path), enabled=True)
        call = asyncio.create_task(satellites.elect("pairing", 500))
        await asyncio.sleep(0)
        election = satellites.election_task
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
        assert not satellites.candidates
        await election
        assert satellites.won_at is None

    asyncio.run(scenario())


@pytest.mark.parametrize("step", ["settle", "decide"])
def test_an_election_that_fails_keeps_no_speaker_from_the_next_one(tmp_path, monkeypatch, step):
    async def scenario():
        satellites = Satellites(Store(tmp_path), enabled=True)
        pairing = satellites.pair("Study")["id"]
        with monkeypatch.context() as patched:
            patched.setattr(satellites, step, Mock(side_effect=RuntimeError("defect")))
            failed = asyncio.create_task(satellites.elect(pairing, 500))
            await asyncio.sleep(0)
            election = satellites.election_task
            # Without the wait for others, the only speaker still wins.
            assert await asyncio.wait_for(failed, 20) == (step == "settle")
            with pytest.raises(RuntimeError, match="defect"):
                await election
        satellites.won_at = None
        assert await asyncio.wait_for(satellites.elect(pairing, 500), 20)

    asyncio.run(scenario())


def test_the_first_of_equal_speakers_wins():
    equal = SimpleNamespace(clarity=20.0, wake=SimpleNamespace(average=0.9))
    assert rank({"a": equal, "b": equal}, ["a", "b"]) == ("a", "first_arrival")


def test_a_call_that_brings_no_clip_or_ends_is_told_to_its_session():
    async def scenario():
        wake = WakeWord.from_payload({"clip": True})
        socket = SimpleNamespace(recv=AsyncMock(return_value="listen"),
                                 send=AsyncMock(side_effect=ConnectionClosedOK(None, None)))
        audio = AudioSocket(socket, wake)
        assert await audio.receive() == {"type": "websocket.receive", "text": "listen"}
        assert wake.clip_done.is_set() and wake.clip is None
        with pytest.raises(WebSocketDisconnect):
            await audio.send_bytes(b"reply")
        await satellite._wait_set(asyncio.Event(), 0)

    asyncio.run(scenario())
