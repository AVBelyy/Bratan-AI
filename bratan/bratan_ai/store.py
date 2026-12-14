import hashlib
import sqlite3
import threading
import weakref
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .errors import AppError
from .prompts import TEXT_PROMPT
from .schema import migrate
from .vault import Vault

# Reserve one cent per bounded provider call, including failed or interrupted calls.
RESERVATION = 10_000
DEFAULT_DAILY = 1_000_000
DEFAULT_MONTHLY = 10_000_000
LIVE_MICRO_USD_PER_MINUTE = 50_000
# SHA-256 of the system prompts that earlier versions stored as their default. A stored prompt
# with one of these was never edited, so it is dropped and the default in prompts.py applies.
FORMER_DEFAULT_PROMPTS = {
    "d90145037b1551c839b11900f110752de28e5c6356c8020427bced9ef8c261c3",
    "fed37eef81119cb220af811f521c00a28a318236600de2bc1a797d12c4902949",
    "33dc291e0f04f60a8bbca7e92991a152ccc658debcc0929638cf659e08edf944",
}
DEFAULT_MODELS = {
    "model": "gpt-6-luna",
    "live_stt_model": "gpt-live-transcribe",
    "upload_stt_model": "gpt-transcribe",
    "tts_model": "gpt-realtime-2.1-mini",
    "live_tts_model": "gpt-live-1.1",
}


def voice_cost(seconds: int) -> int:
    return (LIVE_MICRO_USD_PER_MINUTE * seconds + 59) // 60


def listed(value: str) -> list[str]:
    """A comma-separated setting as a list, without blanks."""
    return [item.strip() for item in value.split(",") if item.strip()]


def default_prompt(text: str) -> bool:
    """Whether a prompt is the current default or one an earlier version stored, unedited."""
    return (text.strip() == TEXT_PROMPT.strip()
            or hashlib.sha256(text.encode()).hexdigest() in FORMER_DEFAULT_PROMPTS)


class Store:
    def __init__(self, directory: Path):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = directory / "bratan.sqlite3"
        self.vault = Vault(directory)
        # Settings and permissions change rarely and are read on every model round.
        # Writers below clear the copy after their transaction commits.
        self._lock = threading.Lock()
        self._cache = {}
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            migrate(db)
            db.execute("INSERT OR IGNORE INTO setting VALUES ('parallel_tools', '1')")
            stored = db.execute("SELECT value FROM setting WHERE name='text_prompt'").fetchone()
            if stored and default_prompt(stored[0]):
                db.execute("DELETE FROM setting WHERE name='text_prompt'")
        self.path.chmod(0o600)
        # SQLite checkpoints and deletes the WAL whenever its last connection closes. One idle
        # connection keeps it open, so each short-lived connection below costs no file I/O.
        keeper = sqlite3.connect(self.path, check_same_thread=False)
        self._keeper = keeper
        weakref.finalize(self, keeper.close)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=2)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        # In WAL mode NORMAL never corrupts the database; a power cut may lose the last commits.
        db.execute("PRAGMA synchronous=NORMAL")
        try:
            with db:
                yield db
        finally:
            db.close()

    def _cached(self, name, load):
        with self._lock:
            if name not in self._cache:
                self._cache[name] = load()
            return self._cache[name]

    def _changed(self, *names) -> None:
        with self._lock:
            for name in names:
                self._cache.pop(name, None)

    def _values(self) -> dict:
        def load():
            with self.connect() as db:
                return dict(db.execute("SELECT name, value FROM setting"))

        return self._cached("setting", load)

    def settings(self) -> dict:
        values = self._values()
        return {
            "pipeline": values.get("pipeline", ""),
            **{name: values.get(name, default) for name, default in DEFAULT_MODELS.items()},
            "effort": values.get("effort", "low"),
            "save_household_voice": values.get("save_household_voice", "0") == "1",
            "live_idle_seconds": int(values.get("live_idle_seconds", "15")),
            "live_max_seconds": int(values.get("live_max_seconds", "600")),
            "live_pause_ms": int(values.get("live_pause_ms", "3000")),
            "reply_voice": values.get("reply_voice", "cedar"),
            # The household's languages (codes) and stop words. Nothing is assumed by default.
            "languages": listed(values.get("languages", "")),
            "stop_words": listed(values.get("stop_words", "")),
            "reminder_morning": values.get("reminder_morning", "09:00"),
            "reminder_afternoon": values.get("reminder_afternoon", "13:00"),
            "reminder_evening": values.get("reminder_evening", "19:00"),
            "reminder_night": values.get("reminder_night", "22:00"),
            "reminder_urgency_limit": values.get("reminder_urgency_limit", "urgent"),
            "reminder_after_speaker": values.get("reminder_after_speaker", "quiet"),
            "text_prompt": values.get("text_prompt", TEXT_PROMPT),
            "parallel_tools": values["parallel_tools"] == "1",
            "daily": int(values.get("daily", DEFAULT_DAILY)),
            "monthly": int(values.get("monthly", DEFAULT_MONTHLY)),
        }

    def save_settings(self, pipeline: str | None = None, daily: int | None = None,
                      monthly: int | None = None, **extra) -> None:
        changes = {"pipeline": pipeline, "daily": daily, "monthly": monthly, **extra}
        prompt = changes.pop("text_prompt", None)
        with self.connect() as db:
            if prompt is not None and default_prompt(prompt):
                db.execute("DELETE FROM setting WHERE name='text_prompt'")
            elif prompt is not None:
                changes["text_prompt"] = prompt
            db.executemany(
                "INSERT OR REPLACE INTO setting VALUES (?, ?)",
                ((name, str(value)) for name, value in changes.items() if value is not None),
            )
        self._changed("setting")

    def grants(self) -> set[str]:
        def load():
            with self.connect() as db:
                return frozenset(row[0] for row in db.execute("SELECT identity FROM write_grant"))

        return set(self._cached("write_grant", load))

    def save_grant(self, identity: str, enabled: bool) -> None:
        with self.connect() as db:
            if enabled:
                db.execute("INSERT OR IGNORE INTO write_grant VALUES (?)", (identity,))
            else:
                db.execute("DELETE FROM write_grant WHERE identity = ?", (identity,))
        self._changed("write_grant")

    def control_permissions(self):
        def load():
            with self.connect() as db:
                return {(row["domain"], row["area"]): row["mode"] for row in db.execute(
                    "SELECT domain, area, mode FROM control_permission ORDER BY domain, area"
                )}

        return dict(self._cached("control_permission", load))

    def save_control_permission(self, domain: str, area: str, mode: str) -> None:
        with self.connect() as db:
            if mode == "inherit":
                db.execute("DELETE FROM control_permission WHERE domain=? AND area=?", (domain, area))
            else:
                db.execute("INSERT OR REPLACE INTO control_permission VALUES (?,?,?)", (domain, area, mode))
        self._changed("control_permission")

    def default_targets(self):
        return {name.removeprefix("control_target."): value
                for name, value in sorted(self._values().items())
                if name.startswith("control_target.")}

    def save_default_target(self, domain: str, identity: str):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO setting VALUES (?, ?)", (f"control_target.{domain}", identity))
        self._changed("setting")

    def read_key(self) -> str:
        return self.vault.read()

    def replace_key(self, key: str) -> None:
        self.vault.save(key)

    def clear_key(self) -> None:
        self.vault.clear()

    def usage(self) -> dict:
        now = datetime.now(UTC)
        with self.connect() as db:
            daily = self._total(db, *self._day(now))
            monthly = self._total(db, *self._month(now))
            totals = db.execute("""
                SELECT COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0),
                    COUNT(*) FILTER (WHERE settled = 0)
                FROM usage WHERE created >= ?
            """, (now.strftime("%Y-%m"),)).fetchone()
            trends = {}
            for days in (1, 7, 30):
                row = db.execute("""
                    SELECT COALESCE(SUM(micro_usd), 0), COALESCE(SUM(input_tokens), 0),
                        COALESCE(SUM(output_tokens), 0), COALESCE(SUM(voice_seconds), 0),
                        COALESCE(SUM(cache_read_tokens), 0), COALESCE(SUM(cache_write_tokens), 0)
                    FROM usage WHERE created >= ?
                """, ((now - timedelta(days=days)).isoformat(),)).fetchone()
                trends[str(days)] = dict(zip(("cost", "input", "output", "voice", "cache_read", "cache_write"), row, strict=True))
        return {
            "daily": daily, "monthly": monthly, "input": totals[0],
            "output": totals[1], "unsettled": totals[2], "trends": trends,
        }

    def spending_history(self) -> dict:
        now = datetime.now(UTC)
        day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        next_day = day + timedelta(days=1)
        month = day.replace(day=1)
        next_month = (month + timedelta(days=32)).replace(day=1)
        with self.connect() as db:
            db.execute("BEGIN")  # Read the receipts and caps from the same snapshot.
            caps = dict(db.execute(
                "SELECT name, value FROM setting WHERE name IN ('daily', 'monthly')"
            ))
            receipts = [tuple(row) for row in db.execute("""
                SELECT created, micro_usd, input_tokens, output_tokens FROM usage
                WHERE created >= ? AND created < ?
                ORDER BY created, id
            """, (month.isoformat(), next_month.isoformat()))]
            breakdown = db.execute("""
                SELECT CASE
                    WHEN settled = 0 AND billing = 'voice-reserved' THEN 'live_reserved'
                    WHEN settled = 0 AND billing = 'speech-reserved' THEN 'speech_reserved'
                    WHEN settled = 0 AND billing = 'transcription-reserved' THEN 'transcription_reserved'
                    WHEN settled = 0 AND billing = '' AND micro_usd IN (50000, 85000)
                        THEN 'legacy_live_reserved'
                    WHEN settled = 0 THEN 'text_reserved'
                    WHEN billing = 'voice-estimate' THEN 'live_estimated'
                    WHEN billing = 'speech' THEN 'speech_reported'
                    WHEN billing = 'speech-estimate' THEN 'speech_estimated'
                    WHEN billing = 'transcription-estimate' THEN 'transcription_estimated'
                    WHEN voice_seconds IS NOT NULL THEN 'live_reported'
                    ELSE 'text_reported'
                END AS category,
                    SUM(micro_usd) FILTER (WHERE created >= ? AND created < ?),
                    SUM(micro_usd)
                FROM usage WHERE created >= ? AND created < ? GROUP BY category
            """, (day.isoformat(), next_day.isoformat(), month.isoformat(),
                  next_month.isoformat())).fetchall()
        return {
            "as_of": now.isoformat(),
            "daily_breakdown": {
                category: daily for category, daily, _ in breakdown if daily is not None
            },
            "monthly_breakdown": {category: monthly for category, _, monthly in breakdown},
            "daily": {
                "start": day.isoformat(), "end": next_day.isoformat(),
                "limit": int(caps.get("daily", DEFAULT_DAILY)),
            },
            "monthly": {
                "start": month.isoformat(), "end": next_month.isoformat(),
                "limit": int(caps.get("monthly", DEFAULT_MONTHLY)),
            },
            "receipts": receipts,
        }

    def reserve(self, amount: int = RESERVATION, *, billing: str = "") -> int:
        now = datetime.now(UTC)
        caps = self._values()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            periods = (
                ("daily", self._day(now), DEFAULT_DAILY),
                ("monthly", self._month(now), DEFAULT_MONTHLY),
            )
            for name, (start, end), default in periods:
                if self._total(db, start, end) + amount > int(caps.get(name, default)):
                    raise AppError(f"The {name} OpenAI spending cap was reached.", 429)
            receipt = db.execute(
                "INSERT INTO usage (created, micro_usd, billing) VALUES (?, ?, ?)",
                (now.isoformat(), amount, billing),
            ).lastrowid
            assert receipt is not None
            return receipt

    def settle(self, receipt: int, input_tokens: int, output_tokens: int,
               cache_read: int | None = None, cache_write: int | None = None,
               model: str = DEFAULT_MODELS["model"]) -> None:
        # Keep the higher of the built-in text estimates for unfamiliar model IDs.
        ordinary_rate, read_rate, write_rate, output_rate = (
            (100, 10, 125, 500) if model == DEFAULT_MODELS["model"] else (2000, 100, 2500, 10_000)
        )
        if cache_read is None or cache_write is None:
            # Older receipts do not distinguish cache writes from ordinary input.
            weighted = input_tokens * write_rate
            cache_read = cache_write = 0
        else:
            cache_read = max(0, min(input_tokens, cache_read))
            cache_write = max(0, min(input_tokens - cache_read, cache_write))
            ordinary = input_tokens - cache_read - cache_write
            weighted = ordinary * ordinary_rate + cache_read * read_rate + cache_write * write_rate
        estimate = (weighted + output_tokens * output_rate + 999) // 1000
        with self.connect() as db:
            db.execute("""
                UPDATE usage SET micro_usd=?, input_tokens=?, output_tokens=?,
                cache_read_tokens=?, cache_write_tokens=?, settled=1 WHERE id=? AND settled=0
            """, (estimate, input_tokens, output_tokens, cache_read, cache_write, receipt))

    def settle_voice(self, receipt: int, seconds: int) -> None:
        self.settle_voice_session([receipt], seconds)

    def settle_transcription(self, receipt: int, amount: int) -> None:
        with self.connect() as db:
            db.execute(
                "UPDATE usage SET micro_usd=?, settled=1, billing='transcription-estimate' "
                "WHERE id=? AND settled=0", (amount, receipt),
            )

    def settle_speech(self, receipt: int, amount: int, *, estimated: bool) -> None:
        with self.connect() as db:
            db.execute(
                "UPDATE usage SET micro_usd = ?, settled = 1, billing = ? WHERE id = ? AND settled = 0",
                (amount, "speech-estimate" if estimated else "speech", receipt),
            )

    def settle_voice_session(self, receipts: list[int], seconds: int, *, estimated=False) -> None:
        """Replace all reservations for a call with billed or measured seconds."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            billing = "voice-estimate" if estimated else "voice"
            for index, receipt in enumerate(receipts):
                row = db.execute(
                    "SELECT micro_usd FROM usage WHERE id = ? AND settled = 0", (receipt,),
                ).fetchone()
                if row is None:
                    continue
                used = seconds
                if index < len(receipts) - 1:
                    reserved_seconds = row[0] * 60 // LIVE_MICRO_USD_PER_MINUTE
                    used = min(seconds, reserved_seconds)
                db.execute("""
                    UPDATE usage SET micro_usd = ?, voice_seconds = ?, settled = 1, billing = ?
                    WHERE id = ?
                """, (voice_cost(used), used, billing, receipt))
                seconds -= used

    # `created` is a UTC ISO timestamp, so a UTC day or month is a range of strings that the
    # index on it can serve.
    @staticmethod
    def _day(now: datetime) -> tuple[str, str]:
        return now.strftime("%Y-%m-%d"), (now + timedelta(days=1)).strftime("%Y-%m-%d")

    @staticmethod
    def _month(now: datetime) -> tuple[str, str]:
        following = (now.replace(day=1) + timedelta(days=32)).replace(day=1)
        return now.strftime("%Y-%m"), following.strftime("%Y-%m")

    @staticmethod
    def _total(db: sqlite3.Connection, start: str, end: str) -> int:
        return db.execute(
            "SELECT COALESCE(SUM(micro_usd), 0) FROM usage WHERE created >= ? AND created < ?",
            (start, end),
        ).fetchone()[0]
