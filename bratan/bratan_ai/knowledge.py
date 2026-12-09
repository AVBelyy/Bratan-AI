"""User-written skills and scoped free-form memory."""

import json
import re
import sqlite3
from uuid import uuid4

from .errors import AppError
from .journal import HOUSEHOLD, utcnow

SECRET = re.compile(
    r"\b(?:sk-[a-z0-9_-]{15,}|gh[pousr]_[a-z0-9_]{15,}|github_pat_[a-z0-9_]{15,})", re.I
)
SKILL_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")
DDL = """
CREATE TABLE IF NOT EXISTS memory (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, body TEXT NOT NULL,
    source TEXT NOT NULL, entity_ref TEXT, created TEXT NOT NULL, updated TEXT NOT NULL,
    approved INTEGER NOT NULL, UNIQUE(owner, body)
);
CREATE TABLE IF NOT EXISTS skill (
    name TEXT PRIMARY KEY, description TEXT NOT NULL, markdown TEXT NOT NULL,
    enabled INTEGER NOT NULL, updated TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS thread_knowledge (
    thread_id TEXT NOT NULL REFERENCES thread(id) ON DELETE CASCADE,
    actor TEXT NOT NULL, kind TEXT NOT NULL, reference TEXT NOT NULL, touched TEXT NOT NULL,
    PRIMARY KEY (thread_id, actor, kind, reference)
);
CREATE TABLE IF NOT EXISTS tool_permission (name TEXT PRIMARY KEY, enabled INTEGER NOT NULL);
"""


def skill_fields(markdown: str) -> tuple[str, str]:
    if not isinstance(markdown, str) or len(markdown.encode()) > 64_000:
        raise AppError("Use a UTF-8 SKILL.md file under 64 KB.")
    front = markdown.removeprefix("\ufeff").replace("\r\n", "\n")
    sections = front.split("\n---", 1)
    if not front.startswith("---\n") or len(sections) != 2:
        raise AppError("SKILL.md needs name and description in YAML frontmatter.")
    fields = {}
    for line in sections[0].splitlines()[1:]:
        if not line.startswith((" ", "\t")) and ":" in line:
            key, value = line.split(":", 1)
            if key in {"name", "description"}:
                fields[key] = value.strip().strip("\"'")
        elif line.startswith(" ") and fields.get("description", "").startswith((">", "|")):
            fields["description"] = fields["description"] + " " + line.strip()
    name = fields.get("name", "")
    description = fields.get("description", "").lstrip(">|-+ ")
    if not SKILL_NAME.fullmatch(name) or len(name) > 64 or not 1 <= len(description) <= 1024:
        raise AppError("SKILL.md needs a lowercase hyphenated name and a short description.")
    return name, description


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
        with self.store.connect() as db:
            memory = db.execute(
                """SELECT * FROM memory WHERE owner IN (?,?) ORDER BY updated DESC LIMIT 250""",
                (HOUSEHOLD, user),
            ).fetchall()
            skills = db.execute("SELECT * FROM skill ORDER BY name").fetchall()
            permissions = dict(db.execute("SELECT name, enabled FROM tool_permission"))
        return {
            "memories": [dict(row) for row in memory],
            "skills": [dict(row) for row in skills],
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
        with self.store.connect() as db:
            entry = db.execute(
                "SELECT * FROM memory WHERE id=? AND owner IN (?,?)", (identifier, user, HOUSEHOLD)
            ).fetchone()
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
                        """UPDATE memory SET body=?, entity_ref=NULL, approved=1,
                        source='edited',updated=? WHERE id=?""",
                        (memory_text(body), utcnow(), identifier),
                    )
                except sqlite3.IntegrityError as error:
                    raise AppError("This memory is already saved.", 409) from error
            else:
                raise AppError("Choose an action and a valid memory.")

    def import_skill(self, markdown: str):
        name, description = skill_fields(markdown)
        if SECRET.search(markdown):
            raise AppError("Use the separate secrets page for credentials.")
        with self.store.connect() as db:
            db.execute(
                """INSERT INTO skill VALUES (?,?,?,1,?) ON CONFLICT(name) DO UPDATE SET
                description=excluded.description, markdown=excluded.markdown,
                updated=excluded.updated""",
                (name, description, markdown, utcnow()),
            )
        return name

    def toggle(self, kind: str, name: str, enabled: bool):
        with self.store.connect() as db:
            if kind == "skill":
                if (
                    db.execute("UPDATE skill SET enabled=? WHERE name=?", (enabled, name)).rowcount
                    != 1
                ):
                    raise AppError("Skill is unavailable.", 404)
            elif kind == "tool":
                db.execute("INSERT OR REPLACE INTO tool_permission VALUES (?,?)", (name, enabled))
            else:
                raise AppError("Unknown configuration type.")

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
                WHERE owner IN (?,?) AND approved=1 ORDER BY updated DESC,id""",
                (user, HOUSEHOLD),
            ).fetchall()
            skills = db.execute(
                "SELECT name,description FROM skill WHERE enabled=1 ORDER BY name"
            ).fetchall()
            loaded = []
            if thread_id:
                loaded = db.execute(
                    """SELECT s.* FROM thread_knowledge t JOIN skill s ON t.reference=s.name
                    WHERE t.thread_id=? AND t.actor=? AND t.kind='skill' AND s.enabled=1
                    ORDER BY t.touched DESC,s.name""",
                    (thread_id, user),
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
        skill_rows = page([dict(row) for row in skills], 16_000)
        instructions = page(
            [{"name": row["name"], "instructions": row["markdown"]} for row in loaded], 32_000
        )
        return {
            "memories": selected,
            "memories_total": len(memories),
            "memories_complete": len(selected) == len(memories),
            "skills": skill_rows,
            "skills_total": len(skills),
            "skills_complete": len(skill_rows) == len(skills),
            "loaded_skills": instructions,
        }

    def read(self, user, kind, reference=None, offset=0, *, thread_id=None):
        if type(offset) is not int or offset < 0 or kind not in {"skill", "memory"}:
            raise AppError("Choose skill or memory and a nonnegative offset.")
        if reference is not None and (not isinstance(reference, str) or len(reference) > 100):
            raise AppError("Choose a saved knowledge reference.")
        with self.store.connect() as db:
            if thread_id:
                from .journal import Journal

                Journal.access(db, thread_id, user, active=True)
            if kind == "skill":
                if reference:
                    row = db.execute(
                        "SELECT * FROM skill WHERE name=? AND enabled=1", (reference,)
                    ).fetchone()
                    if not row:
                        raise AppError("Skill is unavailable.", 404)
                    text = row["markdown"]
                    end = min(offset + 16_000, len(text))
                    if thread_id:
                        db.execute(
                            "INSERT OR REPLACE INTO thread_knowledge VALUES (?,?,?,?,?)",
                            (thread_id, user, "skill", reference, utcnow()),
                        )
                    return {
                        "name": reference,
                        "instructions": text[offset:end],
                        "complete": offset == 0 and end == len(text),
                        "offset": offset,
                        "next_offset": end if end < len(text) else None,
                    }
                rows = db.execute(
                    "SELECT name,description FROM skill WHERE enabled=1 ORDER BY name"
                ).fetchall()
            else:
                rows = db.execute(
                    """SELECT id,body AS text,source,entity_ref FROM memory
                    WHERE owner IN (?,?) AND approved=1 ORDER BY updated DESC,id""",
                    (user, HOUSEHOLD),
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
