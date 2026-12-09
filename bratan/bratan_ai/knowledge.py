"""Shared free-form memories and agent tool permissions."""

import json
import re
import sqlite3
from uuid import uuid4

from .errors import AppError
from .journal import HOUSEHOLD, utcnow

SECRET = re.compile(
    r"\b(?:sk-[a-z0-9_-]{15,}|gh[pousr]_[a-z0-9_]{15,}|github_pat_[a-z0-9_]{15,})", re.I
)
DDL = """
CREATE TABLE IF NOT EXISTS memory (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, body TEXT NOT NULL,
    source TEXT NOT NULL, entity_ref TEXT, created TEXT NOT NULL, updated TEXT NOT NULL,
    approved INTEGER NOT NULL, UNIQUE(owner, body)
);
CREATE TABLE IF NOT EXISTS tool_permission (name TEXT PRIMARY KEY, enabled INTEGER NOT NULL);
"""


def memory_text(body: str) -> str:
    if not isinstance(body, str) or not 1 <= len(body.strip()) <= 2000:
        raise AppError("Enter a memory between 1 and 2,000 characters.")
    text = body.strip()
    if SECRET.search(text):
        raise AppError("Use the separate secrets page for credentials.")
    return text


class Knowledge:
    def __init__(self, store):
        self.store = store
        with store.connect() as db:
            db.executescript(DDL)
            # Retire the separate alias store without losing existing device bindings.
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='alias'"
            ).fetchone():
                now = utcnow()
                for row in db.execute("SELECT label,identity FROM alias").fetchall():
                    db.execute(
                        "INSERT OR IGNORE INTO memory VALUES (?,?,?,?,?,?,?,1)",
                        (
                            uuid4().hex,
                            HOUSEHOLD,
                            f"Use “{row['label']}” as another name "
                            "for the linked Home Assistant entity.",
                            "alias migration",
                            row["identity"],
                            now,
                            now,
                        ),
                    )
                db.execute("DELETE FROM alias")
            # Legacy skill tables are left untouched, but are no longer read or used.
            # Preserve opt-outs from the old tool layout when upgrading.
            for name, previous in {
                "control_home": ("home_request", "apply_home_action", "propose_on_off"),
                "read_home": ("read_state",),
            }.items():
                if any(
                    db.execute(
                        "SELECT 1 FROM tool_permission WHERE name=? AND enabled=0", (old,)
                    ).fetchone()
                    for old in previous
                ):
                    db.execute("INSERT OR IGNORE INTO tool_permission VALUES (?,0)", (name,))

    def view(self, user: str):
        del user  # Memories are shared across HA users, browser Live and speakers.
        with self.store.connect() as db:
            memory = db.execute(
                "SELECT * FROM memory ORDER BY updated DESC,id",
            ).fetchall()
            permissions = dict(db.execute("SELECT name, enabled FROM tool_permission"))
        return {
            "memories": [dict(row) for row in memory],
            "permissions": permissions,
        }

    def save(self, body: str, owner: str, source: str, *, approved=True, entity_ref=None) -> str:
        text = memory_text(body)
        if entity_ref is not None and (not isinstance(entity_ref, str) or len(entity_ref) > 255):
            raise AppError("Invalid entity reference.")
        now = utcnow()
        with self.store.connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO memory VALUES (?,?,?,?,?,?,?,?)",
                (uuid4().hex, owner, text, source, entity_ref, now, now, approved),
            )
            return db.execute(
                "SELECT id FROM memory WHERE owner=? AND body=?", (owner, text)
            ).fetchone()[0]

    def update(self, identifier: str, user: str, operation: str, body=None):
        del user
        with self.store.connect() as db:
            entry = db.execute("SELECT * FROM memory WHERE id=?", (identifier,)).fetchone()
            if not entry:
                raise AppError("Memory is unavailable.", 404)
            if operation == "forget":
                db.execute("DELETE FROM memory WHERE id=?", (identifier,))
            elif operation == "approve":
                db.execute(
                    "UPDATE memory SET approved=1, updated=? WHERE id=?", (utcnow(), identifier)
                )
            elif operation == "edit":
                try:
                    db.execute(
                        """UPDATE memory SET body=?, approved=1,
                        source='edited',updated=? WHERE id=?""",
                        (memory_text(body), utcnow(), identifier),
                    )
                except sqlite3.IntegrityError as error:
                    raise AppError("This memory is already saved.", 409) from error
            else:
                raise AppError("Choose an action and a valid memory.")

    def set_tool(self, name: str, enabled: bool):
        with self.store.connect() as db:
            db.execute("INSERT OR REPLACE INTO tool_permission VALUES (?,?)", (name, enabled))

    def enabled(self, name: str) -> bool:
        with self.store.connect() as db:
            row = db.execute("SELECT enabled FROM tool_permission WHERE name=?", (name,)).fetchone()
            return not row or bool(row["enabled"])

    def for_turn(self, query: str, user: str, thread_id: str | None = None) -> dict:
        # No query-dependent filtering: a different language must not hide saved context.
        del query
        with self.store.connect() as db:
            if thread_id:
                from .journal import Journal

                Journal.access(db, thread_id, user, active=True)
            memories = db.execute(
                """SELECT id,body,source,entity_ref FROM memory
                WHERE approved=1 ORDER BY updated DESC,id""",
            ).fetchall()

        def page(rows, budget):
            result, used = [], 0
            for row in rows:
                size = len(json.dumps(row, ensure_ascii=False).encode())
                if used + size > budget:
                    break
                result.append(row)
                used += size
            return result

        memory_rows = [
            {
                "id": row["id"],
                "text": row["body"],
                "source": row["source"],
                **({"entity_ref": row["entity_ref"]} if row["entity_ref"] else {}),
            }
            for row in memories
        ]
        selected = page(memory_rows, 24_000)
        return {
            "memories": selected,
            "memories_total": len(memories),
            "memories_complete": len(selected) == len(memories),
        }

    def read(self, user, reference=None, offset=0, *, thread_id=None):
        if type(offset) is not int or offset < 0:
            raise AppError("Choose a nonnegative memory offset.")
        if reference is not None and (not isinstance(reference, str) or len(reference) > 100):
            raise AppError("Choose a saved knowledge reference.")
        with self.store.connect() as db:
            if thread_id:
                from .journal import Journal

                Journal.access(db, thread_id, user, active=True)
            rows = db.execute(
                """SELECT id,body AS text,source,entity_ref FROM memory
                WHERE approved=1 ORDER BY updated DESC,id""",
            ).fetchall()
            if reference:
                row = next((row for row in rows if row["id"] == reference), None)
                if row is None:
                    raise AppError("Memory is unavailable.", 404)
                return dict(row)
            selected = [dict(row) for row in rows[offset : offset + 8]]
            end = offset + len(selected)
            return {
                "items": selected,
                "total": len(rows),
                "next_offset": end if end < len(rows) else None,
            }
