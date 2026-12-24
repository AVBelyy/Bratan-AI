"""Connection stages, TCP statistics, event-loop lag and failed calls for the logs."""

import asyncio
import socket
import struct
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from bratan_ai.diagnostics import (
    CallFailures,
    ConnectStages,
    LoopLag,
    running,
    tcp_fields,
    tcp_stats,
)


def test_tcp_statistics_are_read_from_linux_tcp_info():
    values = [0] * 24
    values[0] = 1_204_000  # rto, µs
    values[4], values[6], values[11] = 3, 1, 1500  # unacked, lost, last data received (ms)
    values[15], values[16], values[23] = 412_500, 90_250, 7  # rtt, rttvar (µs), total retrans
    raw = bytes([1, 0, 0, 0, 0, 0, 0, 0]) + struct.pack("=24I", *values)
    assert tcp_fields(raw) == {
        "tcp_state": "established", "tcp_rtt_ms": 412.5, "tcp_rttvar_ms": 90.2,
        "tcp_rto_ms": 1204, "tcp_retrans": 7, "tcp_lost": 1, "tcp_unacked": 3,
        "tcp_idle_ms": 1500,
    }
    assert tcp_fields(raw[:50]) == {}


def test_a_closed_or_missing_socket_has_no_statistics():
    sock = socket.socket()
    sock.close()
    assert tcp_stats(sock) == {} and tcp_stats(None) == {}


def test_dialing_marks_the_dns_lookup_and_the_tcp_connection(monkeypatch):
    monkeypatch.undo()  # The real dial, against a local server.

    async def scenario():
        server = await asyncio.start_server(lambda reader, writer: writer.close(), "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        marks = []
        stages = ConnectStages(lambda event, **fields: marks.append((event, fields)), "stt")
        sock = await stages.dial(f"ws://127.0.0.1:{port}/socket")
        try:
            assert [event for event, _ in marks] == ["stt_dns", "stt_tcp"]
            assert marks[0][1]["addresses"] >= 1 and marks[1][1]["family"] == 4
            assert stages.stage == "tls" and stages.sock is sock
        finally:
            sock.close()
            server.close()
            await server.wait_closed()

    asyncio.run(scenario())


def test_a_refused_connection_fails_in_its_tcp_stage(monkeypatch):
    monkeypatch.undo()

    async def scenario():
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()  # Nothing listens there now.
        stages = ConnectStages(lambda event, **fields: None, "tts")
        with pytest.raises(OSError):
            await stages.dial(f"wss://127.0.0.1:{port}/")
        assert stages.failed()["stage"] == "tcp"

    asyncio.run(scenario())


def test_the_loop_lag_is_the_longest_delay_of_a_short_timer_and_names_its_function():
    def compare_words():
        until = time.monotonic() + 0.3
        while time.monotonic() < until:
            pass

    async def scenario():
        lag = LoopLag()
        lag.start()
        await asyncio.sleep(0.12)
        compare_words()  # The loop is blocked.
        await asyncio.sleep(0.12)
        first = lag.take()
        await lag.stop()
        return first, lag.take()

    first, after = asyncio.run(scenario())
    assert 220 <= first["loop_lag_ms"] < 600
    assert first["loop_lag_in"].endswith("compare_words")
    assert after == {"loop_lag_ms": 0}


def test_a_held_up_loop_is_blamed_on_the_innermost_function_of_bratan():
    """Not on the library it called, which every part of Bratan calls."""
    def frame(module, function, back=None):
        return SimpleNamespace(f_globals={"__name__": module}, f_back=back,
                               f_code=SimpleNamespace(co_qualname=function))

    loop = frame("asyncio.base_events", "BaseEventLoop._run_once", frame("__main__", "<module>"))
    search = frame("bratan_ai.entity_search", "rank", frame("bratan_ai.assistant", "reply", loop))
    assert running(frame("json.encoder", "JSONEncoder.encode", search)) == "entity_search.rank"
    assert running(frame("selectors", "EpollSelector.select", loop)) == (
        "selectors.EpollSelector.select")


def test_failed_calls_are_kept_for_a_day_newest_first():
    failures = CallFailures()
    now = time.time()
    with patch("bratan_ai.diagnostics.time.time", return_value=now - 25 * 3600):
        failures.add("stt", call_id="old", side="speaker", reason="stt_deadline", summary="")
    for number in range(6):
        failures.add("stt", call_id=str(number), side="dashboard", reason="stt_deadline",
                     summary="STT: ElevenLabs live")
    view = failures.view()
    assert [entry["call_id"] for entry in view["stt"]] == ["5", "4", "3", "2", "1"]
    assert "tts" not in view


class Linux:
    """A socket with Linux's TCP statistics, or with the error that asking for them gives."""

    def __init__(self, answer, number=3):
        self.answer, self.number = answer, number

    def fileno(self):
        return self.number

    def getsockopt(self, *_):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.mark.parametrize(("sock", "state"), [
    (Linux(bytes([1]) + bytes(103)), "established"), (Linux(b"", number=-1), None),
    (Linux(OSError("not connected")), None)])
def test_linux_tells_the_state_of_an_open_connection(monkeypatch, sock, state):
    monkeypatch.setattr("bratan_ai.diagnostics.TCP_INFO", 11)
    assert tcp_stats(sock).get("tcp_state") == state


def test_a_cancelled_dial_closes_its_socket(monkeypatch):
    monkeypatch.undo()

    async def scenario():
        loop, socks = asyncio.get_running_loop(), []

        async def wait(sock, address):
            socks.append(sock)
            await asyncio.Event().wait()

        stages = ConnectStages(lambda event, **fields: None, "stt")
        with patch.object(loop, "sock_connect", wait):
            dialing = asyncio.create_task(stages.dial("ws://127.0.0.1:1/"))
            while not socks:
                await asyncio.sleep(0.001)
            dialing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await dialing
        assert [sock.fileno() for sock in socks] == [-1]

    asyncio.run(scenario())
