"""Kept HTTPS connections to a provider, against a real server on this machine."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests
from bratan_ai import connections
from bratan_ai.connections import Connections, tls
from urllib3.exceptions import ProtocolError

CLOSED = requests.ConnectionError(ProtocolError("Connection aborted.", OSError()))
REFUSED = requests.ConnectionError(OSError("refused"))


@pytest.fixture
def server():
    """What a server was asked, and on which connection. It refuses what has no key."""
    asked = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do(self):
            asked.append((self.command, self.client_address[1]))
            self.rfile.read(int(self.headers.get("content-length", 0)))
            self.send_response(200 if self.headers.get("authorization") else 401)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_HEAD = do_POST = do

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        threading.Thread(target=http.serve_forever).start()
        yield SimpleNamespace(address=f"http://127.0.0.1:{http.server_port}/", asked=asked)
        http.shutdown()


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(connections, "monotonic", lambda: clock.now)
    monkeypatch.setattr(connections, "threading", SimpleNamespace(
        Thread=lambda target, args, daemon: Mock(start=lambda: target(*args))))
    return clock


def test_a_request_finds_the_connection_that_opened_before_it(server, clock):
    kept = Connections()

    def ask():
        return kept.send("POST", server.address, data=b"{}", headers={"Authorization": "key"})

    for seconds, opened, new in [
        (0, 1, 0), (10, 1, 0),  # Nothing opens while one has just been used.
        (20, 2, 0), (50, 3, 0), (51, 4, 0)]:  # One idle for long is replaced, also ahead.
        clock.now += seconds
        kept.open(server.address)
        kept.open(server.address)
        assert [method for method, _ in server.asked].count("HEAD") == opened
        answer = ask()
        assert (answer.status_code, answer.new_connections) == (200, new)
    assert len({port for _, port in server.asked}) == 2
    clock.now += 51
    assert ask().new_connections == 1
    assert len({port for _, port in server.asked}) == 3


def test_those_who_ask_at_the_same_time_open_one_connection(monkeypatch):
    monkeypatch.setattr(connections, "threading", threads := Mock())
    kept = Connections()
    for _ in range(3):
        kept.open("https://example.org")
    assert threads.Thread.call_count == 1


@pytest.mark.parametrize(("before", "after", "new"), [
    (None, 1, None), (1, None, None), (1, 2, 1), (2, 1, 0)])
def test_new_connections_are_counted_where_the_library_still_tells(before, after, new):
    kept = Connections()
    kept.http, kept.made = Mock(), Mock(side_effect=[before, after])
    assert kept.send("GET", "https://example.org").new_connections == new


def test_a_server_out_of_reach_shows_at_the_request(clock):
    kept = Connections()
    kept.http.request = Mock(side_effect=REFUSED)
    kept.open("https://example.org")
    with pytest.raises(requests.ConnectionError, match="refused"):
        kept.send("POST", "https://example.org")


@pytest.mark.parametrize(("failures", "again", "answered"), [
    ([CLOSED], True, True), ([CLOSED], False, False), ([CLOSED, CLOSED], True, False),
    ([REFUSED], True, False)])
def test_a_request_goes_again_once_if_the_server_had_closed_its_connection(
        failures, again, answered):
    kept = Connections()
    kept.http = Mock(request=Mock(side_effect=[*failures, Mock()]),
                     get_adapter=Mock(return_value=None))
    if answered:
        assert kept.send("GET", "https://example.org", again=again).new_connections is None
    else:
        with pytest.raises(requests.ConnectionError):
            kept.send("GET", "https://example.org", again=again)
    assert kept.http.request.call_count == len(failures) + answered


def test_the_websockets_share_their_tls_settings():
    assert tls("wss://example.org/a") is tls("wss://example.com/b") is not None
    assert tls("ws://127.0.0.1:1234") is None
