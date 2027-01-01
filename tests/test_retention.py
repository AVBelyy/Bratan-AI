"""Conversations, finished reminders, spending receipts and wake word clips are deleted once past
their retention."""

import asyncio
import logging
import sqlite3
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from bratan_ai import web
from bratan_ai.errors import AppError
from bratan_ai.journal import Journal
from bratan_ai.options import Options
from bratan_ai.store import Store
from bratan_ai.wake_check import WakeClips
from test_reminders import book, created_id


def days_ago(days: float) -> str:
    return (datetime.now(UTC) - timedelta(days=days)).isoformat()


def count(store, sql, *parameters):
    with store.connect() as db:
        return db.execute(sql, parameters).fetchone()[0]


def saved_turn(journal, store, thread, text, created):
    """A finished turn with an observation, a camera frame, a clarification, an action review, a
    debug frame and a spending receipt."""
    turn, _ = journal.start(thread, "person", "text", text, text, created=created)
    journal.finish(turn, "Done.", completed=True,
                   clarification=("person", {"question": "Which lamp?"}), observations=[
                       {"source": "read_home", "data": {"result": {"state": "on"}}},
                       {"source": "camera_frame", "data": {"result": {"frames": 1}, "content": [
                           {"type": "input_image", "image_url": "data:image/png;base64,AA=="}]}},
                   ])
    journal.append_trace(turn, {"label": "Provider request", "data": {"text": text}})
    with store.connect() as db:
        db.execute("INSERT INTO receipt VALUES(?,?,?,?,?,?,?,?)",
                   (f"review-{turn}", turn, "person", '{"name": "Porch camera", "_camera": "Look"}',
                    "{}", created, "captured",
                    '{"outcome": "captured"}'))
        db.execute("""INSERT INTO usage(created, micro_usd, settled, thread_id, turn_id)
                      VALUES (?, 100, 1, ?, ?)""", (created, thread, turn))
    return turn


def test_turns_expire_with_their_evidence_and_idle_conversations_with_them(tmp_path):
    store = Store(tmp_path)
    journal = Journal(store)
    ongoing = journal.create("person")["id"]
    old = saved_turn(journal, store, ongoing, "old", days_ago(40))
    recent = saved_turn(journal, store, ongoing, "recent", days_ago(1))
    idle = journal.create("person")["id"]
    saved_turn(journal, store, idle, "idle", days_ago(31))
    trashed = journal.create("person")["id"]
    journal.edit(trashed, "person", "delete")
    unused = journal.create("person")["id"]
    with store.connect() as db:
        db.execute("UPDATE thread SET updated=? WHERE id IN (?,?)", (days_ago(31), idle, trashed))
        for ref, created in (("history_old", days_ago(40)), ("history_new", days_ago(1))):
            db.execute("INSERT INTO history_result VALUES(?,?,?,?,?,?)",
                       (ref, ongoing, created, "{}", '{"rows": []}', 12))
        db.execute("INSERT INTO receipt VALUES('loose',NULL,'person','{}','{}',?,'expired',NULL)",
                   (days_ago(40),))

    assert journal.prune_conversations(Options.conversation_ttl) == {
        "turns": 2, "threads": 2, "history_results": 1, "loose_reviews": 1}

    # The ongoing and the unused conversations stay; the idle one and the one in Trash are gone.
    assert [turn["user_text"] for turn in journal.page(ongoing, "person")["turns"]] == ["recent"]
    assert journal.page(unused, "person")["turns"] == []
    for gone in (idle, trashed):
        with pytest.raises(AppError):
            journal.page(gone, "person")
    # Everything saved for an expired turn went with it, and a restart brings none of it back.
    Journal(store)
    for table in ("turn_observation", "home_clarification", "trace_event", "receipt"):
        assert count(store, f"SELECT COUNT(*) FROM {table} WHERE turn_id<>?", recent) == 0
        assert count(store, f"SELECT COUNT(*) FROM {table} WHERE turn_id=?", recent) >= 1
    assert count(store, "SELECT COUNT(*) FROM receipt WHERE turn_id IS NULL") == 0
    assert count(store, "SELECT group_concat(id) FROM history_result") == "history_new"
    # Spending stays, but forgets the deleted turns: their ids may be given to new turns.
    assert count(store, "SELECT COUNT(*) FROM usage") == 3
    assert count(store, "SELECT COUNT(*) FROM usage WHERE turn_id IS NOT NULL") == 1
    assert count(store, "SELECT COUNT(*) FROM usage WHERE thread_id=?", ongoing) == 2
    assert count(store, "SELECT COUNT(*) FROM usage WHERE turn_id=?", old) == 0

    assert set(journal.prune_conversations(Options.conversation_ttl).values()) == {0}


def test_finished_reminders_expire_and_upcoming_ones_stay(tmp_path):
    async def scenario():
        reminders, store, _ = book(tmp_path)
        ids = {name: await created_id(reminders) for name in (
            "scheduled", "delivering", "done", "cancelled", "delivered", "just_done")}
        return reminders, store, ids

    reminders, store, ids = asyncio.run(scenario())
    with store.connect() as db:
        for name, identifier in ids.items():
            status = "done" if name == "just_done" else name
            updated = days_ago(1) if name == "just_done" else days_ago(31)
            db.execute("UPDATE reminder SET status=?, updated=? WHERE id=?",
                       (status, updated, identifier))

    assert reminders.prune(Options.conversation_ttl) == 3
    with store.connect() as db:
        kept = {row[0] for row in db.execute("SELECT id FROM reminder")}
    assert kept == {ids["scheduled"], ids["delivering"], ids["just_done"]}


def test_spending_receipts_are_kept_for_90_days(tmp_path):
    store = Store(tmp_path)
    old, recent = store.reserve(), store.reserve()
    with store.connect() as db:
        db.execute("UPDATE usage SET created=? WHERE id=?", (days_ago(91), old))
        db.execute("UPDATE usage SET created=? WHERE id=?", (days_ago(89), recent))
    assert store.prune_usage(Options.usage_ttl) == 1
    assert count(store, "SELECT group_concat(id) FROM usage") == str(recent)


def test_the_app_expires_old_data_on_start_and_logs_what_went(tmp_path, monkeypatch, caplog):
    store = Store(tmp_path)
    journal = Journal(store)
    thread = journal.create("person")["id"]
    saved_turn(journal, store, thread, "old", days_ago(40))
    clips = WakeClips(tmp_path / "wake_clips")
    clips.directory.mkdir()
    recent = f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{'b' * 16}"
    for name in ("20201216T101500-" + "a" * 16, recent):
        for suffix in (".json", ".wav.xz"):
            (clips.directory / (name + suffix)).write_bytes(b"{}")
    runtime = SimpleNamespace(journal=journal, store=store, reminders=None, promises=None,
                              options=Options(), satellites=SimpleNamespace(clips=clips))

    class Stop(Exception):
        pass

    async def stop(_seconds):
        raise Stop

    monkeypatch.setattr(web.asyncio, "sleep", stop)
    caplog.set_level(logging.INFO, logger="uvicorn.error.retention")
    with pytest.raises(Stop):
        asyncio.run(web.expire(runtime))
    assert count(store, "SELECT COUNT(*) FROM thread") == 0
    assert "Expired turns=1 threads=1 wake_clips=1\n" in caplog.text
    assert sorted(path.name for path in clips.directory.iterdir()) == [
        recent + ".json", recent + ".wav.xz"]


def test_what_could_not_expire_is_tried_again(tmp_path, monkeypatch, caplog):
    tries = []

    def prune(_retention):
        tries.append("turns")
        raise TypeError("defect")

    async def sleep(_seconds):
        if len(tries) == 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(web.asyncio, "sleep", sleep)
    runtime = SimpleNamespace(journal=SimpleNamespace(prune_conversations=prune), options=Options())
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(web.expire(runtime))
    assert caplog.text.count("Could not expire old data") == 2


def test_the_log_is_moved_into_the_database_again_and_again(monkeypatch):
    store = SimpleNamespace(checkpoint=Mock(
        side_effect=[sqlite3.OperationalError("disk I/O error"), None]))

    async def sleep(_seconds):
        if store.checkpoint.call_count == 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(web.asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(web.checkpoint(store))


def test_the_app_closes_what_it_opened_whatever_has_failed(tmp_path, monkeypatch):
    async def defect(_runtime):
        raise RuntimeError("defect")

    async def scenario():
        app = web.create_app(tmp_path, "token")
        async with app.router.lifespan_context(app):
            closed = app.state.runtime.provider.close = AsyncMock()
            await asyncio.sleep(0)
        closed.assert_awaited_once_with()

    monkeypatch.setattr(web, "expire", defect)
    asyncio.run(scenario())
