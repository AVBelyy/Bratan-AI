"""The database fails for a while, as on a full disk: nothing stays stuck once it works again."""

import asyncio
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from bratan_ai import reminders as reminders_module
from bratan_ai.errors import AppError
from bratan_ai.provider import DebugFrame, ModelResult
from bratan_ai.reminders import Courier
from bratan_ai.store import Store, insist
from bratan_ai.web import create_app
from test_app import HTTP

AWAY = AppError("Bratan's database is not available.", 503)


@pytest.fixture
def disk(monkeypatch):
    disk, connect = SimpleNamespace(full=False), sqlite3.connect

    def opened(*args, **options):
        if disk.full:
            raise sqlite3.OperationalError("unable to open database file")
        return connect(*args, **options)

    monkeypatch.setattr(sqlite3, "connect", opened)
    return disk


def test_a_failing_database_is_an_error_like_any_other(tmp_path, disk, caplog):
    store = Store(tmp_path)
    for defect in ("SELECT 1 FROM missing", "SELECT ?"):
        with pytest.raises(AppError, match="not available"), store.connect() as db:
            db.execute(defect)
    disk.full = True
    with pytest.raises(AppError, match="not available") as failure, store.connect():
        pass
    assert failure.value.status == 503 and failure.value.in_log
    assert [(record.getMessage(), bool(record.exc_info)) for record in caplog.records] == [
        ("database event=failed error=SQLITE_ERROR", True),
        ("database event=failed error=ProgrammingError", True),
        ("database event=failed error=OperationalError", False)]


def test_a_chat_is_answered_and_goes_on_when_its_answer_cannot_be_saved(tmp_path, disk, caplog):
    fails = [True, False]

    class Model:
        async def stream(self, *_, **__):
            disk.full = fails.pop(0)
            yield DebugFrame("OpenAI Responses request", [])
            yield "Done."
            yield ModelResult([])

    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            app.state.runtime.provider = Model()
            client = HTTP(app)
            thread = json.loads((await client.post("/api/threads", {}))[1])["id"]
            for number in ("first", "second"):
                _, body = await client.post("/api/chat", {
                    "thread_id": thread, "request_id": number, "text": "Turn it on"})
                disk.full = False
                lines = [json.loads(line) for line in body.splitlines()]
                assert [(line["type"], line["value"]) for line in lines][0] == ("delta", "Done.")
                assert lines[-1]["type"] == "done"
            page = json.loads((await client.request(f"/api/threads/{thread}"))[1])
            assert [turn["status"] for turn in page["turns"]] == ["interrupted", "complete"]

    asyncio.run(scenario())
    assert "Could not save 1 debug frames" in caplog.text


def test_a_change_is_told_when_its_outcome_cannot_be_saved(tmp_path, disk):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            disk.full = True
            app.state.runtime.journal.settle_review("example", {"outcome": "verified"})

    asyncio.run(scenario())


def test_a_reminder_that_was_given_is_recorded_once_the_database_works_again(monkeypatch):
    monkeypatch.setattr(reminders_module, "PUSH_RETRY_SECONDS", 0)
    settle = Mock(side_effect=[AWAY, AWAY, None])
    courier = Courier(SimpleNamespace(
        reminders=SimpleNamespace(zone=Mock(), settle=settle),
        store=SimpleNamespace(settings=lambda: {"reminder_after_speaker": "quiet"})))
    courier.push = AsyncMock(return_value=(["Alex phone"], None))
    asyncio.run(courier.deliver({"id": "r_example", "due": "2027-01-01T12:00:00+00:00",
                                 "speaker": None, "urgency": "normal"}))
    assert [call.args for call in settle.call_args_list] == [
        ("r_example", "delivered", {"push": ["Alex phone"]})] * 3


def test_only_a_failure_of_the_database_is_tried_again():
    with pytest.raises(TypeError):
        asyncio.run(insist(Mock(side_effect=[AWAY, TypeError("defect")]), pause=0))
