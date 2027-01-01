"""What the app does by itself: it starts and ends with the app."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from bratan_ai import web
from bratan_ai.costs import Costs
from bratan_ai.home import HomeAssistant


def test_the_app_runs_what_goes_on_by_itself_until_it_ends(tmp_path, monkeypatch):
    """If some of it fails, the rest goes on, and everything is closed."""
    running, closed = set(), []

    def work(name):
        async def run(*_):
            if name == "expiry":
                raise RuntimeError("defect")
            running.add(name)
            try:
                await asyncio.Event().wait()
            finally:
                running.discard(name)
        return run

    def worker(name):
        async def close():
            closed.append((name, name in running))
        return lambda _runtime: SimpleNamespace(run=work(name), poke=Mock(), close=close)

    for name, function in (("expiry", "expire"), ("log", "checkpoint"),
                           ("listener", "satellite_listener")):
        monkeypatch.setattr(web, function, work(name))
    monkeypatch.setattr(web, "Courier", worker("reminders"))
    monkeypatch.setattr(web, "PromiseKeeper", worker("promises"))
    monkeypatch.setattr(HomeAssistant, "watch", work("home"))
    monkeypatch.setattr(Costs, "run", work("costs"))
    monkeypatch.setattr(web.WakeChecker, "warm", Mock())

    async def scenario():
        app = web.create_app(tmp_path, "token", satellite_tls=(tmp_path, tmp_path))
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            runtime.home.stop, runtime.provider.close = Mock(), AsyncMock()
            await asyncio.sleep(0)
            assert running == {"log", "listener", "reminders", "promises", "home", "costs"}
        assert not running and closed == [("reminders", False), ("promises", False)]
        runtime.home.stop.assert_called_once_with()
        runtime.provider.close.assert_awaited_once_with()

    asyncio.run(scenario())
