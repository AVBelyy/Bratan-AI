"""Databases from earlier releases are brought up to date once, by schema migrations."""

import hashlib
import json
import sqlite3
from contextlib import closing

from bratan_ai import schema
from bratan_ai.journal import Journal
from bratan_ai.store import Store


def earlier(directory, migration):
    """A database as the release before `migration` left it."""
    directory.mkdir(exist_ok=True)
    version = schema.MIGRATIONS.index(migration)
    db = closing(sqlite3.connect(directory / "bratan.sqlite3"))
    with db as connection, connection:
        for step in schema.MIGRATIONS[:version]:
            step(connection)
        connection.execute(f"PRAGMA user_version = {version}")
    return sqlite3.connect(directory / "bratan.sqlite3")


def test_an_unedited_former_default_prompt_is_dropped_once(tmp_path, monkeypatch):
    old = "You are an older default.\n"
    monkeypatch.setattr(
        schema, "FORMER_DEFAULT_PROMPTS", {hashlib.sha256(old.encode()).hexdigest()})
    with closing(earlier(tmp_path / "old", schema.former_default_prompts)) as db, db:
        db.execute("INSERT INTO setting VALUES ('text_prompt', ?)", (old,))
    store = Store(tmp_path / "old")
    with store.connect() as db:
        assert db.execute("SELECT value FROM setting WHERE name='text_prompt'").fetchone() is None
    with closing(earlier(tmp_path / "edited", schema.former_default_prompts)) as db, db:
        db.execute("INSERT INTO setting VALUES ('text_prompt', 'Custom instructions')")
    assert Store(tmp_path / "edited").settings()["text_prompt"] == "Custom instructions"


def test_unlabeled_live_holds_become_voice_holds(tmp_path):
    with closing(earlier(tmp_path, schema.voice_reserves)) as db, db:
        db.executemany(
            "INSERT INTO usage (created, micro_usd, settled, billing) VALUES (?, ?, 0, '')",
            (("2026-12-13T10:00:00+00:00", 50_000), ("2026-12-13T10:00:01+00:00", 10_000)),
        )
    store = Store(tmp_path)
    with store.connect() as db:
        rows = db.execute("SELECT micro_usd, billing FROM usage ORDER BY id").fetchall()
    assert [tuple(row) for row in rows] == [(50_000, "voice-reserved"), (10_000, "")]


def turn_with_review(db, status, result):
    db.execute("INSERT INTO thread VALUES ('thread', 'reader', 'Lamp', 't0', 't0', 0)")
    db.execute("INSERT INTO turn (thread_id, channel, user_text, status, created) "
               "VALUES ('thread', 'text', 'Turn on the lamp', 'completed', 't1')")
    db.execute("INSERT INTO receipt VALUES ('review', 1, 'reader', '{}', 'on', 't2', ?, ?)",
               (status, json.dumps(result)))


def observations(store):
    with store.connect() as db:
        return [(row[0], row[1], json.loads(row[2])) for row in db.execute(
            "SELECT source, created, payload FROM turn_observation ORDER BY id")]


def test_results_saved_only_with_their_review_become_turn_observations(tmp_path):
    with closing(earlier(tmp_path, schema.review_observations)) as db, db:
        turn_with_review(db, "verified", {"outcome": "verified"})
    store = Store(tmp_path)
    assert observations(store) == [("review:review", "t1", {"result": {"outcome": "verified"}})]
    Journal(store)
    assert len(observations(store)) == 1  # Starting again adds nothing.


def test_a_change_dispatching_when_the_app_stopped_is_uncertain_once(tmp_path):
    store = Store(tmp_path)
    with store.connect() as db:
        turn_with_review(db, "dispatching", {"outcome": "uncertain", "authorization": "grant"})
    Journal(store)
    with store.connect() as db:
        assert db.execute("SELECT status FROM receipt").fetchone()[0] == "uncertain"
    result = {"result": {"outcome": "uncertain", "authorization": "grant"}}
    assert observations(store) == [("review:review", "t1", result)]
    Journal(Store(tmp_path))
    assert len(observations(store)) == 1


def test_the_unused_grants_table_is_dropped(tmp_path):
    with closing(earlier(tmp_path, schema.unused_grants)) as db, db:
        db.execute("INSERT INTO write_grant VALUES ('lamp')")
    with Store(tmp_path).connect() as db:
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='write_grant'").fetchone() is None
