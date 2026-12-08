import os
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from .errors import AppError

# Reserve one cent per bounded provider call, including failed or interrupted calls.
RESERVATION = 10_000
DEFAULT_DAILY = 1_000_000
DEFAULT_MONTHLY = 10_000_000


def normalize_alias(value: str) -> str:
    return " ".join(value.casefold().split())


class Store:
    def __init__(self, directory: Path):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = directory / "bratan.sqlite3"
        self.key_path = directory / "openai.key"
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS setting (name TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS alias (
                    name TEXT PRIMARY KEY, label TEXT NOT NULL, identity TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS write_grant (identity TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS usage (
                    id INTEGER PRIMARY KEY, created TEXT NOT NULL, micro_usd INTEGER NOT NULL,
                    input_tokens INTEGER, output_tokens INTEGER, settled INTEGER NOT NULL DEFAULT 0,
                    voice_seconds INTEGER
                );
                CREATE INDEX IF NOT EXISTS usage_created ON usage(created);
            """)
            if "voice_seconds" not in {row[1] for row in db.execute("PRAGMA table_info(usage)")}:
                db.execute("ALTER TABLE usage ADD COLUMN voice_seconds INTEGER")
        self.path.chmod(0o600)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=2)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def settings(self) -> dict:
        with self.connect() as db:
            values = dict(db.execute("SELECT name, value FROM setting"))
        return {
            "pipeline": values.get("pipeline", ""),
            "live_model": values.get("live_model", ""),
            "daily": int(values.get("daily", DEFAULT_DAILY)),
            "monthly": int(values.get("monthly", DEFAULT_MONTHLY)),
        }

    def save_settings(self, pipeline: str, daily: int, monthly: int, live_model: str = "") -> None:
        with self.connect() as db:
            db.executemany(
                "INSERT OR REPLACE INTO setting VALUES (?, ?)",
                (("pipeline", pipeline), ("daily", str(daily)), ("monthly", str(monthly)),
                 ("live_model", live_model)),
            )

    def aliases(self) -> list[dict]:
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM alias ORDER BY name")]

    def save_alias(self, label: str, identity: str, previous: str | None = None) -> None:
        name = normalize_alias(label)
        if not 1 <= len(name) <= 80:
            raise AppError("Enter an alias between 1 and 80 characters.")
        with self.connect() as db:
            if previous and normalize_alias(previous) != name:
                db.execute("DELETE FROM alias WHERE name = ?", (normalize_alias(previous),))
            db.execute("INSERT OR REPLACE INTO alias VALUES (?, ?, ?)", (name, label, identity))

    def delete_alias(self, label: str) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM alias WHERE name = ?", (normalize_alias(label),))

    def grants(self) -> set[str]:
        with self.connect() as db:
            return {row[0] for row in db.execute("SELECT identity FROM write_grant")}

    def save_grant(self, identity: str, enabled: bool) -> None:
        with self.connect() as db:
            if enabled:
                db.execute("INSERT OR IGNORE INTO write_grant VALUES (?)", (identity,))
            else:
                db.execute("DELETE FROM write_grant WHERE identity = ?", (identity,))

    def read_key(self) -> str:
        try:
            return self.key_path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return ""

    def replace_key(self, key: str) -> None:
        if not key.startswith("sk-") or not key.isascii() or not 20 <= len(key) <= 512:
            raise AppError("Enter an OpenAI API key.")
        if any(character.isspace() for character in key):
            raise AppError("Remove whitespace from the API key.")
        fd, temporary = tempfile.mkstemp(dir=self.key_path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                file.write(key)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, self.key_path)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def clear_key(self) -> None:
        self.key_path.unlink(missing_ok=True)

    def usage(self) -> dict:
        now = datetime.now(UTC)
        with self.connect() as db:
            daily = self._total(db, now.strftime("%Y-%m-%d"))
            monthly = self._total(db, now.strftime("%Y-%m"))
            totals = db.execute("""
                SELECT COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0),
                    COUNT(*) FILTER (WHERE settled = 0)
                FROM usage WHERE created >= ?
            """, (now.strftime("%Y-%m"),)).fetchone()
            trends = {}
            for days in (1, 7, 30):
                row = db.execute("""
                    SELECT COALESCE(SUM(micro_usd), 0), COALESCE(SUM(input_tokens), 0),
                        COALESCE(SUM(output_tokens), 0), COALESCE(SUM(voice_seconds), 0)
                    FROM usage WHERE julianday(created) >= julianday(?) - ?
                """, (now.isoformat(), days)).fetchone()
                trends[str(days)] = dict(zip(("cost", "input", "output", "voice"), row, strict=True))
        return {
            "daily": daily, "monthly": monthly, "input": totals[0],
            "output": totals[1], "unsettled": totals[2], "trends": trends,
        }

    def reserve(self, amount: int = RESERVATION) -> int:
        now = datetime.now(UTC)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            caps = dict(db.execute("SELECT name, value FROM setting"))
            periods = (
                ("daily", now.strftime("%Y-%m-%d"), DEFAULT_DAILY),
                ("monthly", now.strftime("%Y-%m"), DEFAULT_MONTHLY),
            )
            for name, start, default in periods:
                if self._total(db, start) + amount > int(caps.get(name, default)):
                    raise AppError(f"The {name} OpenAI spending cap was reached.", 429)
            receipt = db.execute(
                "INSERT INTO usage (created, micro_usd) VALUES (?, ?)",
                (now.isoformat(), amount),
            ).lastrowid
            assert receipt is not None
            return receipt

    def settle(self, receipt: int, input_tokens: int, output_tokens: int) -> None:
        # Standard Luna rates. Count every input token at the cache-write rate.
        estimate = (input_tokens + 7) // 8 + (output_tokens + 1) // 2
        with self.connect() as db:
            db.execute("""
                UPDATE usage SET micro_usd = ?, input_tokens = ?, output_tokens = ?, settled = 1
                WHERE id = ? AND settled = 0
            """, (estimate, input_tokens, output_tokens, receipt))

    def settle_voice(self, receipt: int, seconds: int) -> None:
        # Live WebSockets are billed at the active rate, $0.05 per minute.
        estimate = (50_000 * seconds + 59) // 60
        with self.connect() as db:
            db.execute("""
                UPDATE usage SET micro_usd = ?, voice_seconds = ?, settled = 1
                WHERE id = ? AND settled = 0
            """, (estimate, seconds, receipt))

    @staticmethod
    def _total(db: sqlite3.Connection, prefix: str) -> int:
        return db.execute(
            "SELECT COALESCE(SUM(micro_usd), 0) FROM usage WHERE substr(created, 1, ?) = ?",
            (len(prefix), prefix),
        ).fetchone()[0]
