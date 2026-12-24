import pytest
from bratan_ai import model_socket
from bratan_ai.diagnostics import ConnectStages
from test_satellite_internals import integration  # noqa: F401 - a fixture for every module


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
