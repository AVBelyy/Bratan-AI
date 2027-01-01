"""Why providers fail, connection stages, TCP statistics, event-loop lag and failed calls for the
logs."""

import asyncio
import json
import logging
import socket
import struct
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import requests
from bratan_ai.connections import tls
from bratan_ai.diagnostics import (
    Answered,
    CallFailures,
    ConnectStages,
    LoopLag,
    provider_call,
    provider_failed,
    running,
    tcp_fields,
    tcp_stats,
    why_failed,
)
from bratan_ai.errors import AppError
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosedError, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Response


def over_http(status, told):
    """A refusal over HTTP, as the app tells the user of it."""
    error = AppError("Refused.", 502)
    error.__cause__ = Answered.over_http(
        status, told if isinstance(told, bytes) else json.dumps(told).encode())
    return error


def openai(code, kind=None, message=""):
    return {"error": {"message": message, "type": kind, "param": None, "code": code}}


def google(code, status, reason=None, message=""):
    details = [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason,
                "domain": "googleapis.com", "metadata": {"consumer": "projects/1"}}]
    return {"error": {"code": code, "message": message, "status": status,
                      "details": details if reason else []}}


def mistral(code, kind, message):
    return {"object": "error", "message": message, "type": kind, "param": None, "code": code}


def upgrade(status, told):
    """A refusal to open a WebSocket."""
    return InvalidStatus(Response(status, "Refused", Headers(), json.dumps(told).encode()))


# Each provider's own errors, as its documentation has them (December 2026).

@pytest.mark.parametrize(("error", "status", "code"), [
    (over_http(429, openai("credit_balance_exhausted", "insufficient_quota")), 429,
     "credit_balance_exhausted"),
    (over_http(429, openai("project_spend_limit_exceeded")), 429, "project_spend_limit_exceeded"),
    (over_http(429, openai("organization_usage_limit_exceeded")), 429,
     "organization_usage_limit_exceeded"),
    (Answered(None, openai(None, "insufficient_quota")["error"]), None, "insufficient_quota"),
    (over_http(402, {"detail": {"error_type": "no_credits", "message": "Top up."}}), 402,
     "no_credits"),
    (over_http(402, b"<html>"), 402, None),
    (over_http(402, mistral("2308", "billing_wallet_depleted", "Out of credits.")), 402,
     "billing_wallet_depleted"),
    (over_http(403, mistral("2307", "billing_spend_check_denied", "Spend check denied.")), 403,
     "billing_spend_check_denied"),
    (Answered(None, {"message": "API budget exhausted.", "code": 2303}), None, "2303"),
    (Answered(None, {"message": "Please resolve your last payment failure.", "code": 2302}), None,
     "2302"),
    (Answered(None, {"message_type": "quota_exceeded", "error": "You have used it up."}), None,
     "quota_exceeded"),
    (upgrade(402, {"detail": {"type": "payment_required", "code": "insufficient_credits"}}), 402,
     "insufficient_credits"),
    (over_http(403, google(403, "PERMISSION_DENIED", "BILLING_DISABLED")), 403,
     "BILLING_DISABLED"),
    (over_http(429, google(429, "RESOURCE_EXHAUSTED", message="Your prepayment credits are "
                                                              "depleted.")), 429,
     "RESOURCE_EXHAUSTED")])
def test_a_provider_without_money_is_told_from_one_that_fails(error, status, code):
    assert why_failed(error) == {"reason": "no_money", "status": status, "code": code}


@pytest.mark.parametrize(("error", "status", "code"), [
    (over_http(429, openai("rate_limit_exceeded", "requests", "Rate limit reached. Add a payment "
                           "method at https://platform.openai.com/account/billing.")), 429,
     "rate_limit_exceeded"),
    (over_http(503, openai("server_is_overloaded")), 503, "server_is_overloaded"),
    (over_http(429, mistral("1300", "rate_limited", "Rate limit exceeded")), 429, "rate_limited"),
    (Answered(None, {"message_type": "rate_limited", "error": "Slow down."}), None,
     "rate_limited"),
    (Answered(None, {"code": 8, "message": "Too many concurrent requests"}), None, "8"),
    (over_http(429, google(429, "RESOURCE_EXHAUSTED", "RATE_LIMIT_EXCEEDED", "You exceeded your "
                           "current quota, please check your plan and billing details.")), 429,
     "RATE_LIMIT_EXCEEDED"),
    (over_http(429, google(429, "RESOURCE_EXHAUSTED", "RESOURCE_QUOTA_EXCEEDED")), 429,
     "RESOURCE_QUOTA_EXCEEDED"),
    (over_http(403, google(403, "PERMISSION_DENIED", "CONSUMER_SUSPENDED")), 403,
     "CONSUMER_SUSPENDED"),
    (over_http(422, {"detail": [{"type": "missing", "msg": "Field required"}]}), 422, "missing"),
    (over_http(500, b"<html>"), 500, None), (over_http(500, ["Error"]), 500, None),
    (requests.HTTPError(response=SimpleNamespace(status_code=500, content=None)), 500, None),
    (ConnectionClosedError(Close(1011, "Internal server error"), None), None, "1011")])
def test_what_a_provider_says_when_it_fails_is_told_by_its_code(error, status, code):
    assert why_failed(error) == {"reason": "error", "status": status, "code": code}


@pytest.mark.parametrize(("cause", "why"), [
    (TimeoutError(), {"reason": "timeout"}), (requests.ReadTimeout(), {"reason": "timeout"}),
    (requests.ConnectionError(), {"reason": "connection", "error": "ConnectionError"}),
    (requests.HTTPError(), {"reason": "connection", "error": "HTTPError"}),
    (ConnectionClosedError(None, None), {"reason": "connection",
                                         "error": "ConnectionClosedError"}),
    (ValueError(), {"reason": "bad_answer"}), (None, {"reason": "bad_answer"})])
def test_a_provider_that_says_nothing_fails_by_what_the_app_saw(cause, why):
    error = AppError("Try again.", 502)
    error.__cause__ = cause
    assert why_failed(error) == why
    assert why_failed(AppError("No sound.", 502, code="no_answer")) == {"reason": "no_answer"}


def test_the_log_tells_of_a_failure_once_and_without_what_was_said(caplog):
    error = over_http(429, openai("credit_balance_exhausted", message="A secret message."))
    with caplog.at_level(logging.INFO, "uvicorn.error"):
        with pytest.raises(AppError), provider_call("openai", "tts", "gpt-voice"):
            with provider_call("openai", "llm", "gpt-6-luna"):
                raise error
        for nothing in (None, asyncio.CancelledError(), AppError("Add a key."),
                        AppError("Too long.", 502, code="reply_limit")):
            provider_failed("openai", "llm", "gpt-6-luna", nothing)
    [line] = caplog.records
    assert (line.levelname, line.getMessage()) == (
        "WARNING", "provider event=failed provider=openai component=llm model=gpt-6-luna "
                   "reason=no_money status=429 code=credit_balance_exhausted")


@pytest.mark.parametrize(("error", "traced"), [
    (AttributeError(), True), (KeyError("delta"), True), (ValueError(), False)])
def test_the_log_shows_where_an_answer_of_another_form_was_read(caplog, error, traced):
    provider_failed("mistral", "tts", "voxtral", error)
    [line] = caplog.records
    assert "reason=bad_answer" in line.getMessage() and bool(line.exc_info) is traced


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


@pytest.mark.parametrize(("scheme", "port"), [("ws", 80), ("wss", 443)])
def test_dialing_knows_the_usual_port_and_the_tls_settings(monkeypatch, scheme, port):
    monkeypatch.undo()
    asked = []

    async def getaddrinfo(host, port, **_):
        asked.append((host, port))
        return []

    async def scenario():
        asyncio.get_running_loop().getaddrinfo = getaddrinfo
        stages = ConnectStages(lambda event, **fields: None, "stt")
        with pytest.raises(OSError, match="No address"):
            await stages.dial(f"{scheme}://example.org/socket")
        assert asked == [("example.org", port)]
        assert stages.options()["ssl"] is tls(f"{scheme}://example.org/")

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
