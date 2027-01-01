"""The SQLite schema of every module, and its ordered migrations.

`PRAGMA user_version` records how many migrations a database has applied. Each migration runs in
one transaction with the version bump, and is written to be safe to repeat. Add a function to
MIGRATIONS to change the schema; never edit one that has shipped.
"""

import hashlib
import json
from datetime import UTC, datetime
from uuid import uuid4

from . import traces

BASELINE = (
    # Settings, permissions and spending.
    "CREATE TABLE IF NOT EXISTS setting (name TEXT PRIMARY KEY, value TEXT NOT NULL)",
    # Dropped by unused_grants().
    "CREATE TABLE IF NOT EXISTS write_grant (identity TEXT PRIMARY KEY)",
    """CREATE TABLE IF NOT EXISTS control_permission (
        domain TEXT NOT NULL, area TEXT NOT NULL, mode TEXT NOT NULL,
        PRIMARY KEY (domain, area)
    )""",
    """CREATE TABLE IF NOT EXISTS usage (
        id INTEGER PRIMARY KEY, created TEXT NOT NULL, micro_usd INTEGER NOT NULL,
        input_tokens INTEGER, output_tokens INTEGER, settled INTEGER NOT NULL DEFAULT 0,
        voice_seconds INTEGER
    )""",
    "CREATE INDEX IF NOT EXISTS usage_created ON usage(created)",
    # Threads, turns, evidence and action receipts.
    """CREATE TABLE IF NOT EXISTS thread (
        id TEXT PRIMARY KEY, owner TEXT NOT NULL, title TEXT NOT NULL,
        created TEXT NOT NULL, updated TEXT NOT NULL, archived INTEGER NOT NULL DEFAULT 0
    )""",
    "CREATE INDEX IF NOT EXISTS thread_owner ON thread(owner, archived, updated DESC)",
    """CREATE TABLE IF NOT EXISTS turn (
        id INTEGER PRIMARY KEY, thread_id TEXT NOT NULL REFERENCES thread(id) ON DELETE CASCADE,
        channel TEXT NOT NULL, user_text TEXT NOT NULL, response TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL, request_id TEXT, created TEXT NOT NULL, response_sent_at TEXT,
        UNIQUE(thread_id, request_id)
    )""",
    """CREATE UNIQUE INDEX IF NOT EXISTS one_running_turn ON turn(thread_id)
        WHERE status = 'running'""",
    "CREATE INDEX IF NOT EXISTS turn_thread_latest ON turn(thread_id, id DESC)",
    """CREATE TABLE IF NOT EXISTS home_clarification (
        turn_id INTEGER PRIMARY KEY REFERENCES turn(id) ON DELETE CASCADE,
        owner TEXT NOT NULL, payload TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS trace_event (
        id INTEGER PRIMARY KEY, turn_id INTEGER NOT NULL REFERENCES turn(id) ON DELETE CASCADE,
        created TEXT NOT NULL, payload TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS trace_event_turn ON trace_event(turn_id, id)",
    """CREATE TABLE IF NOT EXISTS turn_observation (
        id INTEGER PRIMARY KEY, turn_id INTEGER NOT NULL REFERENCES turn(id) ON DELETE CASCADE,
        created TEXT NOT NULL, source TEXT NOT NULL, payload TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS turn_observation_turn ON turn_observation(turn_id, id)",
    """CREATE TABLE IF NOT EXISTS history_result (
        id TEXT PRIMARY KEY, thread_id TEXT NOT NULL REFERENCES thread(id) ON DELETE CASCADE,
        created TEXT NOT NULL, metadata TEXT NOT NULL, data TEXT,
        data_bytes INTEGER NOT NULL DEFAULT 0
    )""",
    "CREATE INDEX IF NOT EXISTS history_result_thread ON history_result(thread_id, created DESC)",
    """CREATE INDEX IF NOT EXISTS history_result_cached ON history_result(created DESC)
        WHERE data IS NOT NULL""",
    """CREATE TABLE IF NOT EXISTS receipt (
        id TEXT PRIMARY KEY, turn_id INTEGER REFERENCES turn(id) ON DELETE CASCADE,
        owner TEXT NOT NULL, entity TEXT NOT NULL, target TEXT NOT NULL,
        expires TEXT NOT NULL, status TEXT NOT NULL, result TEXT
    )""",
    # Shared memories and agent tool permissions.
    """CREATE TABLE IF NOT EXISTS memory (
        id TEXT PRIMARY KEY, owner TEXT NOT NULL, body TEXT NOT NULL,
        source TEXT NOT NULL, entity_ref TEXT, created TEXT NOT NULL, updated TEXT NOT NULL,
        approved INTEGER NOT NULL, UNIQUE(owner, body)
    )""",
    "CREATE TABLE IF NOT EXISTS tool_permission (name TEXT PRIMARY KEY, enabled INTEGER NOT NULL)",
    # The installation's catalog and user overrides.
    """CREATE TABLE IF NOT EXISTS inventory (
        identity TEXT PRIMARY KEY, entity_id TEXT NOT NULL, payload TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS inventory_override (
        identity TEXT PRIMARY KEY, label TEXT NOT NULL, area TEXT NOT NULL,
        note TEXT NOT NULL, updated TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS discovery_profile (
        id INTEGER PRIMARY KEY CHECK (id = 1), payload TEXT NOT NULL
    )""",
    # Paired speakers and reminders.
    """CREATE TABLE IF NOT EXISTS satellite (
        id TEXT PRIMARY KEY, label TEXT NOT NULL, token_hash TEXT NOT NULL UNIQUE,
        created TEXT NOT NULL, speaker_entity TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS reminder (
        id TEXT PRIMARY KEY, text TEXT NOT NULL, due TEXT NOT NULL,
        person TEXT NOT NULL, person_name TEXT NOT NULL, speaker TEXT, room TEXT,
        urgency TEXT NOT NULL, icon TEXT, status TEXT NOT NULL, origin TEXT NOT NULL,
        owner TEXT NOT NULL, thread_id TEXT, created TEXT NOT NULL, updated TEXT NOT NULL,
        delivered TEXT, outcome TEXT, repeats INTEGER NOT NULL DEFAULT 0, spoken TEXT
    )""",
    "CREATE INDEX IF NOT EXISTS reminder_due ON reminder(status, due)",
)


def columns(db, table: str) -> set[str]:
    return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}


def add_column(db, table: str, column: str, definition: str) -> bool:
    if column in columns(db, table):
        return False
    db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
    return True


def baseline(db) -> None:
    """Bring a database from any earlier release, none of which set a version, up to date."""
    for statement in BASELINE:
        db.execute(statement)
    add_column(db, "usage", "voice_seconds", "INTEGER")
    add_column(db, "usage", "billing", "TEXT NOT NULL DEFAULT ''")
    for name in ("cache_read_tokens", "cache_write_tokens"):
        add_column(db, "usage", name, "INTEGER NOT NULL DEFAULT 0")
    add_column(db, "turn", "response_sent_at", "TEXT")
    if add_column(db, "history_result", "data_bytes", "INTEGER NOT NULL DEFAULT 0"):
        db.execute("UPDATE history_result SET data_bytes=COALESCE(length(CAST(data AS BLOB)),0)")
    add_column(db, "inventory_override", "camera_power", "TEXT NOT NULL DEFAULT ''")
    add_column(db, "satellite", "speaker_entity", "TEXT")
    db.execute("CREATE UNIQUE INDEX IF NOT EXISTS satellite_speaker ON satellite(speaker_entity)")
    add_column(db, "reminder", "spoken", "TEXT")
    # Retire the separate alias store without losing existing device bindings.
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='alias'").fetchone():
        now = datetime.now(UTC).isoformat()
        for label, identity in db.execute("SELECT label, identity FROM alias").fetchall():
            db.execute(
                "INSERT OR IGNORE INTO memory VALUES (?,?,?,?,?,?,?,1)",
                (uuid4().hex, "household",
                 f"Use “{label}” as another name for the linked Home Assistant entity.",
                 "alias migration", identity, now, now),
            )
        db.execute("DELETE FROM alias")
    # Preserve opt-outs from the old tool layout. Legacy skill tables stay unread.
    for name, previous in {
        "control_home": ("home_request", "apply_home_action", "propose_on_off"),
        "read_home": ("read_state",),
    }.items():
        if any(db.execute("SELECT 1 FROM tool_permission WHERE name=? AND enabled=0",
                          (old,)).fetchone() for old in previous):
            db.execute("INSERT OR IGNORE INTO tool_permission VALUES (?,0)", (name,))


def trace_blobs(db) -> None:
    """Store the large, repeated parts of debug frames once, and expire frames by age."""
    db.execute("""CREATE TABLE IF NOT EXISTS trace_blob (
        hash TEXT PRIMARY KEY, payload TEXT NOT NULL, used TEXT NOT NULL
    )""")
    db.execute("CREATE INDEX IF NOT EXISTS trace_blob_used ON trace_blob(used)")
    db.execute("CREATE INDEX IF NOT EXISTS trace_event_created ON trace_event(created)")
    rows = db.execute("SELECT id, created, payload FROM trace_event ORDER BY id").fetchall()
    for identifier, created, payload in rows:
        blobs = {}
        packed = json.dumps(traces.pack(blobs, json.loads(payload)), ensure_ascii=False)
        traces.save(db, blobs, created)
        if len(packed) < len(payload):
            db.execute("UPDATE trace_event SET payload=? WHERE id=?", (packed, identifier))


trace_blobs.vacuum = True  # Return the space of the repacked frames to the file system.


def thread_spending(db) -> None:
    """Charge each spending receipt to the conversation it was spent on.

    Receipts are never deleted with a conversation: the spending caps count them. Earlier
    receipts stay unassigned, and the setting records when assignment began."""
    add_column(db, "usage", "thread_id", "TEXT")
    db.execute("""CREATE INDEX IF NOT EXISTS usage_thread ON usage(thread_id)
        WHERE thread_id IS NOT NULL""")
    db.execute("INSERT OR IGNORE INTO setting VALUES ('thread_spending_since', ?)",
               (datetime.now(UTC).isoformat(),))


def openai_prices(db) -> None:
    """Price receipts at what OpenAI charged instead of rates built into Bratan.

    A receipt keeps its model and the quantities OpenAI reported, so it is priced once OpenAI's
    Costs API has a price for each of them. Receipts settled earlier used built-in rates, which
    `price_source` records."""
    add_column(db, "usage", "model", "TEXT")
    add_column(db, "usage", "quantities", "TEXT")
    add_column(db, "usage", "price_source", "TEXT")
    db.execute("UPDATE usage SET price_source='builtin' WHERE settled=1 AND price_source IS NULL")
    db.execute("""CREATE INDEX IF NOT EXISTS usage_unpriced ON usage(id)
        WHERE settled=1 AND price_source IS NULL""")
    # OpenAI's price per unit (token, second or character) in micro-USD, by model and kind.
    db.execute("""CREATE TABLE IF NOT EXISTS price (
        model TEXT NOT NULL, kind TEXT NOT NULL, micro_usd REAL NOT NULL,
        line_item TEXT NOT NULL, observed TEXT NOT NULL, PRIMARY KEY (model, kind)
    )""")


def turn_spending(db) -> None:
    """Receipts name the turn they were spent on, so each turn's model, tokens and cost can be
    totalled. Receipts from before stay without a turn."""
    add_column(db, "usage", "turn_id", "INTEGER")
    db.execute("""CREATE INDEX IF NOT EXISTS usage_turn ON usage(turn_id)
        WHERE turn_id IS NOT NULL""")


def review_observations(db) -> None:
    """Earlier versions saved a confirmed change's result only with its review. Each result
    becomes an observation of its turn, as results are saved now, so later turns can read it. A
    review still dispatching is left to the journal's start, which marks its result uncertain."""
    for row in db.execute("""SELECT r.id, r.turn_id, r.result, t.created FROM receipt r
            JOIN turn t ON t.id=r.turn_id WHERE r.result IS NOT NULL AND r.status != 'dispatching'
            AND NOT EXISTS (SELECT 1 FROM turn_observation o WHERE o.source='review:' || r.id)
            """).fetchall():
        db.execute("INSERT INTO turn_observation(turn_id,created,source,payload) VALUES(?,?,?,?)",
                   (row[1], row[3], "review:" + row[0],
                    json.dumps({"result": json.loads(row[2])}, ensure_ascii=False)))


def voice_reserves(db) -> None:
    """Holds of 5¢ and 8.5¢ that early Live voice calls left unsettled carry no billing label.
    Label them as voice holds, which is what Usage counted them as."""
    db.execute("""UPDATE usage SET billing='voice-reserved'
        WHERE settled=0 AND billing='' AND micro_usd IN (50000, 85000)""")


# SHA-256 of the system prompts that earlier versions stored as their default.
FORMER_DEFAULT_PROMPTS = {
    "d90145037b1551c839b11900f110752de28e5c6356c8020427bced9ef8c261c3",
    "fed37eef81119cb220af811f521c00a28a318236600de2bc1a797d12c4902949",
    "33dc291e0f04f60a8bbca7e92991a152ccc658debcc0929638cf659e08edf944",
}


def former_default_prompts(db) -> None:
    """A stored prompt that an earlier version saved as its default was never edited: drop it,
    so the default in prompts.py applies and updates with Bratan."""
    row = db.execute("SELECT value FROM setting WHERE name='text_prompt'").fetchone()
    if row and hashlib.sha256(row[0].encode()).hexdigest() in FORMER_DEFAULT_PROMPTS:
        db.execute("DELETE FROM setting WHERE name='text_prompt'")


def provider_prices(db) -> None:
    """Separate provider identity, metering and price provenance without repricing history."""
    add_column(db, "usage", "provider", "TEXT")
    add_column(db, "usage", "component", "TEXT")
    add_column(db, "usage", "rate_snapshot", "TEXT")
    db.execute("""UPDATE usage SET provider=CASE
        WHEN price_source IN ('elevenlabs','inworld') THEN price_source
        WHEN model IS NOT NULL OR price_source IN ('openai','builtin') THEN 'openai'
        ELSE NULL END,
        component=CASE
        WHEN billing='web-search' THEN 'web_search'
        WHEN billing LIKE 'transcription%' THEN 'stt'
        WHEN billing LIKE 'speech%' THEN 'tts'
        WHEN billing LIKE 'voice%' OR voice_seconds IS NOT NULL THEN 'audio_llm'
        ELSE 'llm' END""")
    db.execute("""UPDATE usage SET price_source=CASE
        WHEN price_source='openai' THEN 'openai_costs'
        WHEN price_source IN ('elevenlabs','inworld') THEN 'legacy_configured'
        ELSE price_source END""")
    db.execute("""CREATE TABLE IF NOT EXISTS model_price (
        provider TEXT NOT NULL, component TEXT NOT NULL, model TEXT NOT NULL,
        kind TEXT NOT NULL, source TEXT NOT NULL, scope TEXT NOT NULL,
        micro_usd REAL NOT NULL, line_item TEXT NOT NULL, observed TEXT NOT NULL,
        PRIMARY KEY(provider, component, model, kind, source, scope)
    )""")
    db.execute("""INSERT OR IGNORE INTO model_price
        SELECT 'openai', '*', model, kind, 'openai_costs', '', micro_usd, line_item, observed
        FROM price""")
    # Preserve the tariff that was configured on the existing model only; never apply it to
    # another model. Automatic rates outrank this migration fallback.
    from .settings import SETTINGS
    values = dict(db.execute("SELECT name,value FROM setting"))
    for provider, component, model_key, rate_key, kind, factor, scope in (
        ("elevenlabs", "stt", "eleven_stt_model", "eleven_stt_rate", "seconds", 3600, ""),
        ("inworld", "tts", "inworld_tts_model", "inworld_tts_rate", "characters", 1_000_000,
         "on_demand"),
    ):
        if rate_key not in values and values.get(f"{component}_provider") != provider:
            continue
        model = SETTINGS[model_key].load(values.get(model_key))
        rate = SETTINGS[rate_key].load(values.get(rate_key)) / factor
        db.execute("""INSERT OR IGNORE INTO model_price VALUES (?,?,?,?,?,?,?,?,?)""",
                   (provider, component, model, kind, "legacy_configured", scope, rate,
                    model, datetime.now(UTC).isoformat(timespec="seconds")))


def unused_grants(db) -> None:
    """Control permissions replaced the per-device grants long ago."""
    db.execute("DROP TABLE IF EXISTS write_grant")


def promises(db) -> None:
    """What the agent does later, at a time or when something happens at home (promises.py).
    What a condition was and when Home Assistant last told of it are kept, so that a change is
    noticed even if it comes during a restart."""
    db.execute("""CREATE TABLE IF NOT EXISTS promise (
        id TEXT PRIMARY KEY, kind TEXT NOT NULL CHECK(kind IN ('time','state','event')),
        summary TEXT NOT NULL, plan TEXT NOT NULL, repeats INTEGER NOT NULL,
        status TEXT NOT NULL, due TEXT, until TEXT, value TEXT, seen TEXT NOT NULL,
        owner TEXT NOT NULL, origin TEXT NOT NULL, thread_id TEXT,
        created TEXT NOT NULL, updated TEXT NOT NULL, last TEXT, outcome TEXT,
        warned TEXT NOT NULL DEFAULT '',
        step INTEGER NOT NULL DEFAULT 0, fired INTEGER NOT NULL DEFAULT 0
    )""")
    db.execute("CREATE INDEX IF NOT EXISTS promise_status ON promise(status, due)")


def chosen_fallbacks(db) -> None:
    """A fallback is chosen, like the provider it stands behind. Until now it was OpenAI, on or
    off; OpenAI's own voice had its second try either way."""
    db.execute("""INSERT OR IGNORE INTO setting SELECT 'stt_fallback', 'none' FROM setting
        WHERE name='stt_openai_fallback' AND value='0'""")
    db.execute("""INSERT OR IGNORE INTO setting SELECT 'tts_fallback', 'none' FROM setting
        WHERE name='tts_openai_fallback' AND value='0' AND EXISTS (
            SELECT 1 FROM setting WHERE name='tts_provider' AND value!='openai')""")


def spending_index(db) -> None:
    """Every paid request adds up the day's and the month's spending. With the amounts in the
    index that reads a few of its pages, not every receipt of the month."""
    db.execute("CREATE INDEX IF NOT EXISTS usage_spent ON usage(created, micro_usd)")
    db.execute("DROP INDEX IF EXISTS usage_created")


MIGRATIONS = (baseline, trace_blobs, thread_spending, openai_prices, turn_spending,
              review_observations, voice_reserves, former_default_prompts, provider_prices,
              unused_grants, promises, chosen_fallbacks, spending_index)


def migrate(db) -> int:
    """Apply the migrations this database lacks; return the resulting version."""
    version = db.execute("PRAGMA user_version").fetchone()[0]
    vacuum = False
    for number, step in enumerate(MIGRATIONS[version:], version + 1):
        db.execute("BEGIN IMMEDIATE")
        try:
            step(db)
            db.execute(f"PRAGMA user_version = {number}")
        except BaseException:
            db.execute("ROLLBACK")
            raise
        db.execute("COMMIT")
        vacuum = vacuum or getattr(step, "vacuum", False)
    if vacuum:
        db.execute("VACUUM")
    return max(version, len(MIGRATIONS))
