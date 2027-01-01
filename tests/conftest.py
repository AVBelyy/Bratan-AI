import os
import socket

import pytest
from bratan_ai import model_socket
from bratan_ai.diagnostics import ConnectStages
from test_satellite_internals import integration  # noqa: F401 - a fixture for every module

# The speech detector's threads wait for each other at every step. Beside the processes of the other
# tests that took 300 times as long as one thread takes, so calls ran out of time.
os.environ["OMP_THREAD_LIMIT"] = "1"

find_address = socket.getaddrinfo


# Only the tests on the real model, which run if this is set, reach beyond this machine.
REACHED = {"127.0.0.1", "localhost"} | (
    {"api.openai.com"} if "BRATAN_LIVE_KEY_FILE" in os.environ else set())


def find_local_address(host, *args, **kwargs):
    """Tests look up no other address, so no slow name server can hold them up."""
    if host in REACHED:
        return find_address(host, *args, **kwargs)
    raise socket.gaierror(socket.EAI_NONAME, "Tests look up no addresses.")


socket.getaddrinfo = find_local_address  # Not a fixture: a thread may outlive its test.


def pytest_terminal_summary(terminalreporter):
    """Name what failed in annotations: anyone can read those, but the log of a run on GitHub only
    who is signed in."""
    if "GITHUB_ACTIONS" in os.environ:
        for report in (terminalreporter.getreports("failed")
                       + terminalreporter.getreports("error")):
            crash = getattr(report.longrepr, "reprcrash", report.longrepr)
            text = f"{report.nodeid} {crash}"[:500].replace("%", "%25").replace("\n", "%0A")
            terminalreporter.write_line(f"::error::{text}")
        coverage = terminalreporter.config.pluginmanager.getplugin("_cov")
        for line in coverage.cov_report.getvalue().splitlines() if coverage else ():
            if ".py " in line:  # Only a file with lines that no test ran is listed.
                terminalreporter.write_line(f"::error::{line.replace('%', '%25')}")


@pytest.fixture(autouse=True)
def no_dial(monkeypatch):
    """Tests fake the providers' WebSockets: no DNS lookup or TCP connection comes first. The
    model's standing connection stays closed, so its requests go over HTTP."""
    async def dial(self, url):
        return None

    def refuse(*args, **kwargs):
        raise OSError("A test opens no connection to OpenAI.")

    monkeypatch.setattr(ConnectStages, "dial", dial)
    monkeypatch.setattr(model_socket, "connect", refuse)
