import pytest
from bratan_ai.diagnostics import ConnectStages


@pytest.fixture(autouse=True)
def no_dial(monkeypatch):
    """Tests fake the providers' WebSockets: no DNS lookup or TCP connection comes first."""
    async def dial(self, url):
        return None

    monkeypatch.setattr(ConnectStages, "dial", dial)
