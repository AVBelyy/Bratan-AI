"""User-written skills and scoped free-form memory."""

import re
import sqlite3
from uuid import uuid4

from .errors import AppError
from .journal import HOUSEHOLD, utcnow

WORD = re.compile(r"[^\W_]+")
TOPICS = (
    ("weight", "weigh", "вес", "взвес", "масс"),
    ("pet", "cat", "dog", "кот", "кош", "питом"),
    ("temperature", "температур", "градус"),
    ("humidity", "влажн"),
    ("brief", "concise", "short", "кратк", "коротк"),
)
STYLE_PREFERENCE = re.compile(
    r"\b(?:prefer\w*|предпочита\w*|люблю)\b.{0,100}"
    r"\b(?:repl\w*|respons\w*|answer\w*|ответ\w*|кратк\w*|коротк\w*|language|язык\w*)\b",
    re.I,
)
SECRET = re.compile(r"\b(?:sk-[a-z0-9_-]{15,}|gh[pousr]_[a-z0-9_]{15,}|github_pat_[a-z0-9_]{15,})", re.I)
SKILL_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")
DDL = """
CREATE TABLE IF NOT EXISTS memory (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, body TEXT NOT NULL,
    source TEXT NOT NULL, entity_ref TEXT, created TEXT NOT NULL, updated TEXT NOT NULL,
    approved INTEGER NOT NULL, UNIQUE(owner, body)
);
CREATE VIRTUAL TABLE IF NOT EXISTS memory_search USING fts5(id UNINDEXED, body, tokenize='unicode61');
CREATE TRIGGER IF NOT EXISTS memory_insert AFTER INSERT ON memory BEGIN
    INSERT INTO memory_search VALUES (new.id, new.body);
END;
CREATE TRIGGER IF NOT EXISTS memory_update AFTER UPDATE OF body ON memory BEGIN
    DELETE FROM memory_search WHERE id=old.id;
    INSERT INTO memory_search VALUES (new.id, new.body);
END;
CREATE TRIGGER IF NOT EXISTS memory_delete AFTER DELETE ON memory BEGIN
    DELETE FROM memory_search WHERE id=old.id;
END;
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


def words(text: str) -> set[str]:
    return {word for word in WORD.findall(text.casefold().replace("ё", "е")) if 3 <= len(word) <= 40}


def keywords(query: str) -> list[str]:
    tokens = words(query)
    expanded = set(tokens)
    for topic in TOPICS:
        if any(token.startswith(term) for term in topic for token in tokens):
            expanded.update(topic)
    return sorted(expanded)[:45]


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

    def view(self, user: str):
        with self.store.connect() as db:
            memory = db.execute("""SELECT * FROM memory WHERE owner IN (?,?) ORDER BY updated DESC LIMIT 250""",
                                (HOUSEHOLD, user)).fetchall()
            skills = db.execute("SELECT * FROM skill ORDER BY name").fetchall()
            permissions = dict(db.execute("SELECT name, enabled FROM tool_permission"))
        return {"memories": [dict(row) for row in memory], "skills": [dict(row) for row in skills],
                "permissions": permissions}

    def save(self, body: str, owner: str, source: str, *, approved=True, entity_ref=None) -> str:
        text = memory_text(body)
        if entity_ref is not None and (not isinstance(entity_ref, str) or len(entity_ref) > 255):
            raise AppError("Invalid entity reference.")
        now = utcnow()
        with self.store.connect() as db:
            db.execute("INSERT OR IGNORE INTO memory VALUES (?,?,?,?,?,?,?,?)",
                       (uuid4().hex, owner, text, source, entity_ref, now, now, approved))
            return db.execute("SELECT id FROM memory WHERE owner=? AND body=?", (owner, text)).fetchone()[0]

    def update(self, identifier: str, user: str, operation: str, body=None):
        with self.store.connect() as db:
            entry = db.execute("SELECT * FROM memory WHERE id=? AND owner IN (?,?)",
                               (identifier, user, HOUSEHOLD)).fetchone()
            if not entry:
                raise AppError("Memory is unavailable.", 404)
            if operation == "forget":
                db.execute("DELETE FROM memory WHERE id=?", (identifier,))
            elif operation == "approve":
                db.execute("UPDATE memory SET approved=1, updated=? WHERE id=?", (utcnow(), identifier))
            elif operation == "edit":
                try:
                    db.execute("""UPDATE memory SET body=?, entity_ref=NULL, approved=1,
                        source='edited',updated=? WHERE id=?""", (memory_text(body), utcnow(), identifier))
                except sqlite3.IntegrityError as error:
                    raise AppError("This memory is already saved.", 409) from error
            else:
                raise AppError("Choose an action and a valid memory.")

    def import_skill(self, markdown: str):
        name, description = skill_fields(markdown)
        if SECRET.search(markdown):
            raise AppError("Use the separate secrets page for credentials.")
        with self.store.connect() as db:
            db.execute("""INSERT INTO skill VALUES (?,?,?,1,?) ON CONFLICT(name) DO UPDATE SET
                description=excluded.description, markdown=excluded.markdown, updated=excluded.updated""",
                       (name, description, markdown, utcnow()))
        return name

    def toggle(self, kind: str, name: str, enabled: bool):
        with self.store.connect() as db:
            if kind == "skill":
                if db.execute("UPDATE skill SET enabled=? WHERE name=?", (enabled, name)).rowcount != 1:
                    raise AppError("Skill is unavailable.", 404)
            elif kind == "tool":
                db.execute("INSERT OR REPLACE INTO tool_permission VALUES (?,?)", (name, enabled))
            else:
                raise AppError("Unknown configuration type.")

    def enabled(self, name: str) -> bool:
        with self.store.connect() as db:
            row = db.execute("SELECT enabled FROM tool_permission WHERE name=?", (name,)).fetchone()
            return not row or bool(row["enabled"])

    def bindings(self, query: str, user: str) -> list[str]:
        phrase = " ".join(WORD.findall(query.casefold()))
        with self.store.connect() as db:
            rows = db.execute("""SELECT body,entity_ref FROM memory
                WHERE owner IN (?,?) AND entity_ref IS NOT NULL AND approved=1 LIMIT 300""",
                              (user, HOUSEHOLD)).fetchall()
        if not phrase:
            return []
        matches = [row["entity_ref"] for row in rows if len(phrase) >= 5
                   and f" {phrase} " in " " + " ".join(WORD.findall(row["body"].casefold())) + " "]
        return list(dict.fromkeys(matches))

    def for_turn(self, query: str, user: str, thread_id: str | None = None) -> dict:
        tokens = keywords(query)
        expression = " OR ".join(f'"{token}"*' for token in tokens)
        with self.store.connect() as db:
            matches = []
            if expression:
                matches = db.execute("""
                    SELECT memory.id,memory.body,memory.source
                    FROM memory_search JOIN memory ON memory.id=memory_search.id
                    WHERE memory_search MATCH ? AND owner IN (?,?) AND approved=1
                    ORDER BY bm25(memory_search),updated DESC LIMIT 5
                """, (expression, user, HOUSEHOLD)).fetchall()
            recent = db.execute("""
                SELECT id,body,source FROM memory WHERE owner IN (?,?) AND approved=1
                AND entity_ref IS NULL ORDER BY updated DESC LIMIT 50
            """, (user, HOUSEHOLD)).fetchall()
            skills = db.execute("SELECT * FROM skill WHERE enabled=1 ORDER BY name").fetchall()
            prior_memories = []
            prior_skills = []
            if thread_id:
                prior_memories = db.execute("""
                    SELECT m.id,m.body,m.source FROM thread_knowledge t JOIN memory m ON t.reference=m.id
                    WHERE t.thread_id=? AND t.actor=? AND t.kind='memory'
                        AND m.owner IN (?,?) AND m.approved=1 ORDER BY t.touched DESC, m.id
                """, (thread_id, user, user, HOUSEHOLD)).fetchall()
                prior_skills = db.execute("""
                    SELECT s.* FROM thread_knowledge t JOIN skill s ON t.reference=s.name
                    WHERE t.thread_id=? AND t.actor=? AND t.kind='skill' AND s.enabled=1
                    ORDER BY t.touched DESC, s.name
                """, (thread_id, user)).fetchall()
            preferences = [row for row in recent if STYLE_PREFERENCE.search(row["body"])][:2]
            query_words = set(tokens)
            ranked = sorted(
                ((len(query_words & words(row["name"] + " " + row["description"])), row) for row in skills),
                key=lambda item: (-item[0], item[1]["name"]),
            )
            fresh_skills = [row for score, row in ranked[:2] if score]
            if thread_id:
                now = utcnow()
                db.executemany("INSERT OR REPLACE INTO thread_knowledge VALUES (?,?,?,?,?)", [
                    *((thread_id, user, "memory", row["id"], now) for row in [*preferences, *matches]),
                    *((thread_id, user, "skill", row["name"], now) for row in fresh_skills),
                ])

        def within_budget(rows, key, field, limit, budget):
            selected = []
            seen = set()
            for row in rows:
                if row[key] in seen:
                    continue
                content = row[field][:limit]
                cost = len(content.encode()) + 128
                if cost > budget:
                    continue
                budget -= cost
                seen.add(row[key])
                selected.append((row, content))
            return selected

        return {
            "memories": [{"text": body, "source": row["source"]} for row, body in within_budget(
                [*preferences, *matches, *prior_memories], "id", "body", 800, 5_000,
            )],
            "skills": [{"name": row["name"], "instructions": body} for row, body in within_budget(
                [*fresh_skills, *prior_skills], "name", "markdown", 3500, 7_000,
            )],
        }
