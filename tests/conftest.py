import socket

import pytest
from bratan_ai import model_socket
from bratan_ai.diagnostics import ConnectStages
from test_satellite_internals import integration  # noqa: F401 - a fixture for every module

find_address = socket.getaddrinfo


def find_local_address(host, *args, **kwargs):
    """Tests reach nothing beyond this machine, so no slow name server can hold them up."""
    if host in ("127.0.0.1", "localhost"):
        return find_address(host, *args, **kwargs)
    raise socket.gaierror(socket.EAI_NONAME, "Tests look up no addresses.")


socket.getaddrinfo = find_local_address  # Not a fixture: a thread may outlive its test.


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
