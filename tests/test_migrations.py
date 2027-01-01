"""Databases from earlier releases are brought up to date once, by schema migrations."""

import hashlib
import json
import sqlite3
from contextlib import closing

import bratan_ai.store
import pytest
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


def test_a_change_is_not_written_through_to_the_disk_at_once(tmp_path, monkeypatch):
    """It stays in the write-ahead log for a while: a slow disk would hold up each change. And it
    stays there during a backup, which copies the two files one after the other."""
    monkeypatch.setattr(bratan_ai.store, "BACKING_UP", backup := tmp_path / "backup")
    store = Store(tmp_path)
    store.checkpoint()
    before = store.path.read_bytes()
    with store.connect() as db:  # More than SQLite by itself leaves in the log.
        assert db.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL: no wait for the disk.
        db.execute("CREATE TABLE large AS SELECT zeroblob(5000000) AS content")
    store.save_settings(daily=7)
    backup.touch()
    store.checkpoint()
    assert store.settings()["daily"] == 7 and store.path.read_bytes() == before
    backup.unlink()
    store.checkpoint()
    assert store.settings()["daily"] == 7 and store.path.read_bytes() != before


def test_spending_is_added_up_without_reading_the_receipts(tmp_path):
    with closing(earlier(tmp_path, schema.spending_index)) as db, db:
        db.execute("INSERT INTO usage (created, micro_usd) VALUES ('2026-12-13T10:00:00', 7)")
    queries = []
    with Store(tmp_path).connect() as db:
        db.set_trace_callback(queries.append)
        assert Store._total(db, "2026-12", "2027-01") == 7
        plan = db.execute("EXPLAIN QUERY PLAN " + queries[0]).fetchall()
        indexes = [row["name"] for row in db.execute("PRAGMA index_list(usage)")]
    assert "COVERING INDEX usage_spent" in plan[0]["detail"] and "usage_created" not in indexes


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


def test_the_size_of_saved_results_is_counted_once_when_its_column_is_added(tmp_path):
    with closing(sqlite3.connect(tmp_path / "bratan.sqlite3")) as db, db:
        db.execute("CREATE TABLE history_result (id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, "
                   "created TEXT NOT NULL, query TEXT NOT NULL, data TEXT NOT NULL)")
        db.execute("INSERT INTO history_result VALUES ('r', 't', 'now', '{}', 'восемь12')")
    with Store(tmp_path).connect() as db:
        assert db.execute("SELECT data_bytes FROM history_result").fetchone()[0] == 14


def test_a_configured_speech_rate_becomes_the_price_of_that_model(tmp_path):
    with closing(earlier(tmp_path, schema.provider_prices)) as db, db:
        db.executemany("INSERT INTO setting VALUES (?, ?)", [
            ("tts_provider", "inworld"), ("inworld_tts_model", "inworld-tts-2"),
            ("inworld_tts_rate", "25000000")])
    store = Store(tmp_path)
    tariff = store.speech_tariff("inworld", "tts", "inworld-tts-2")
    assert (tariff["micro_usd"], tariff["source"]) == (25, "legacy_configured")
    assert store.speech_tariff("inworld", "tts", "inworld-tts-2-flash") is None


@pytest.mark.parametrize(("saved", "stt", "tts"), [
    ({}, "openai", "openai"),
    ({"stt_openai_fallback": "1", "tts_openai_fallback": "1", "tts_provider": "mistral"},
     "openai", "openai"),
    ({"stt_openai_fallback": "0", "tts_openai_fallback": "0", "tts_provider": "mistral"},
     "none", "none"),
    # OpenAI's own voice had its second try whatever the switch said.
    ({"tts_openai_fallback": "0", "tts_provider": "openai"}, "openai", "openai"),
    ({"tts_openai_fallback": "0"}, "openai", "openai"),
], ids=["never set", "on", "off", "off with OpenAI's voice", "off with the default voice"])
def test_the_switch_of_openais_fallback_becomes_a_choice(tmp_path, saved, stt, tts):
    with closing(earlier(tmp_path, schema.chosen_fallbacks)) as db, db:
        db.executemany("INSERT INTO setting VALUES (?, ?)", saved.items())
    settings = Store(tmp_path).settings()
    assert (settings["stt_fallback"], settings["tts_fallback"]) == (stt, tts)


def test_a_migration_that_fails_leaves_the_database_as_it_was(tmp_path, monkeypatch):
    def broken(db):
        db.execute("CREATE TABLE half (done)")
        raise RuntimeError("disk full")

    Store(tmp_path)
    monkeypatch.setattr(schema, "MIGRATIONS", [*schema.MIGRATIONS, broken])
    with closing(sqlite3.connect(tmp_path / "bratan.sqlite3")) as db:
        db.isolation_level = None
        version = db.execute("PRAGMA user_version").fetchone()
        with pytest.raises(RuntimeError, match="disk full"):
            schema.migrate(db)
        assert db.execute("PRAGMA user_version").fetchone() == version
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='half'").fetchone()
