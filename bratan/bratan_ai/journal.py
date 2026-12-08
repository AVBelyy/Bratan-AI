"""Durable threads and action receipts, scoped to HA users and household voice."""

import json
import re
import sqlite3
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from .errors import AppError

HOUSEHOLD = "household"
CONTEXT_BYTES = 12_000
FOLLOW_UP = re.compile(r"^(?:а\s+(?:вчера|сегодня|сейчас|там|утром|вечером)|а\s+если|"
                       r"что насч[её]т|and (?:yesterday|today|now|there)|what about)\b", re.I)
NEW_THREAD = re.compile(r"^(?:новый (?:разговор|чат)|начни новый разговор|"
                        r"(?:start a )?new (?:thread|conversation|chat))\b", re.I)
RESUME = re.compile(r"^(?:продолжи(?: разговор| чат)?(?: про)?|resume(?: the thread)?)\b", re.I)

DDL = """
CREATE TABLE IF NOT EXISTS thread (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, title TEXT NOT NULL,
    created TEXT NOT NULL, updated TEXT NOT NULL, archived INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS thread_owner ON thread(owner, archived, updated DESC);
CREATE TABLE IF NOT EXISTS turn (
    id INTEGER PRIMARY KEY, thread_id TEXT NOT NULL REFERENCES thread(id) ON DELETE CASCADE,
    channel TEXT NOT NULL, user_text TEXT NOT NULL, response TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL, request_id TEXT, created TEXT NOT NULL,
    UNIQUE(thread_id, request_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_running_turn ON turn(thread_id) WHERE status = 'running';
CREATE TABLE IF NOT EXISTS receipt (
    id TEXT PRIMARY KEY, turn_id INTEGER REFERENCES turn(id) ON DELETE CASCADE,
    owner TEXT NOT NULL, entity TEXT NOT NULL, target TEXT NOT NULL,
    expires TEXT NOT NULL, status TEXT NOT NULL, result TEXT
);
"""


def utcnow() -> str:
    return datetime.now(UTC).isoformat()


class Journal:
    def __init__(self, store):
        self.store = store
        with store.connect() as db:
            db.executescript(DDL)
            db.execute("UPDATE turn SET status='interrupted' WHERE status='running'")
            db.execute("UPDATE receipt SET status='uncertain' WHERE status='dispatching'")

    @staticmethod
    def access(db, thread_id: str, user: str, *, active: bool = False):
        data = db.execute("SELECT * FROM thread WHERE id=? AND owner IN (?,?)",
                          (thread_id, user, HOUSEHOLD)).fetchone()
        if data is None or (active and data["archived"]):
            raise AppError("This conversation is unavailable.", 404)
        return data

    def list(self, user: str, archived: bool = False) -> list[dict]:
        with self.store.connect() as db:
            return [dict(row) for row in db.execute("""
                SELECT * FROM thread WHERE owner IN (?,?) AND archived=?
                ORDER BY updated DESC LIMIT 200
            """, (user, HOUSEHOLD, archived))]

    def create(self, owner: str, title: str = "New conversation") -> dict:
        identifier, now = uuid4().hex, utcnow()
        with self.store.connect() as db:
            db.execute("INSERT INTO thread VALUES(?,?,?,?,?,0)",
                       (identifier, owner, title[:100], now, now))
            return dict(self.access(db, identifier, owner))

    def edit(self, thread_id: str, user: str, operation: str, value=None) -> None:
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self.access(db, thread_id, user)
            if operation == "rename" and isinstance(value, str) and value.strip():
                db.execute("UPDATE thread SET title=? WHERE id=?", (value.strip()[:100], thread_id))
            elif operation in {"archive", "restore"}:
                db.execute("UPDATE thread SET archived=? WHERE id=?", (operation == "archive", thread_id))
                if operation == "archive":
                    db.execute("""UPDATE receipt SET status='expired' WHERE status='pending'
                        AND turn_id IN (SELECT id FROM turn WHERE thread_id=?)""", (thread_id,))
            else:
                raise AppError("Choose a thread name or an archive action.")

    def page(self, thread_id: str, user: str, before: int | None = None) -> dict:
        with self.store.connect() as db:
            thread = dict(self.access(db, thread_id, user))
            rows = db.execute("""
                SELECT id, channel, user_text, response, status, created
                FROM turn WHERE thread_id=? AND (? IS NULL OR id<?) ORDER BY id DESC LIMIT 31
            """, (thread_id, before, before)).fetchall()
            reviews = [dict(row) for row in db.execute("""
                SELECT receipt.id, receipt.entity, receipt.target, receipt.status, receipt.result
                FROM receipt JOIN turn ON turn.id=receipt.turn_id
                WHERE turn.thread_id=? AND receipt.owner IN (?,?) AND
                    (receipt.status!='pending' OR receipt.expires>?) AND receipt.status!='expired'
                ORDER BY receipt.rowid DESC LIMIT 25
            """, (thread_id, user, HOUSEHOLD, utcnow()))]
        for review in reviews:
            entity = json.loads(review.pop("entity"))
            review["name"] = entity["name"]
            if review["result"]:
                review["result"] = json.loads(review["result"])
        return {"thread": thread, "turns": [dict(row) for row in reversed(rows[:30])],
                "before": rows[29]["id"] if len(rows) > 30 else None, "reviews": reviews}

    def start(self, thread_id: str, user: str, channel: str, text: str, request_id: str):
        now = utcnow()
        try:
            with self.store.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                thread = self.access(db, thread_id, user, active=True)
                history = db.execute("""
                    SELECT user_text,response FROM turn
                    WHERE thread_id=? AND status='complete' ORDER BY id DESC LIMIT 16
                """, (thread_id,)).fetchall()
                cursor = db.execute("""
                    INSERT INTO turn(thread_id,channel,user_text,status,request_id,created)
                    VALUES(?,?,?,'running',?,?)
                """, (thread_id, channel, text, request_id, now))
                title = text.splitlines()[0][:78] if thread["title"] == "New conversation" else thread["title"]
                db.execute("UPDATE thread SET updated=?, title=? WHERE id=?", (now, title, thread_id))
        except sqlite3.IntegrityError as error:
            raise AppError("A reply is already running or this request was submitted before.", 409) from error
        messages = [{"role": "user", "content": text}]
        remaining = CONTEXT_BYTES - len(text.encode())
        for row in history:
            size = len((row["user_text"] + row["response"]).encode())
            if size > remaining:
                break
            if row["response"]:
                messages.insert(0, {"role": "assistant", "content": row["response"]})
            messages.insert(0, {"role": "user", "content": row["user_text"]})
            remaining -= size
        return cursor.lastrowid, messages

    def finish(self, turn_id: int, response: str, *, completed: bool) -> None:
        with self.store.connect() as db:
            db.execute("UPDATE turn SET response=?, status=? WHERE id=? AND status='running'",
                       (response[:6000], "complete" if completed else "interrupted", turn_id))

    def voice_thread(self, utterance: str, minutes: int, selected: str = "") -> dict:
        """Only household history is eligible for unauthenticated paired voice."""
        if NEW_THREAD.match(utterance.strip()):
            return self.create(HOUSEHOLD)
        explicit = RESUME.match(utterance.strip())
        if explicit:
            title = re.sub(RESUME, "", utterance.strip(), count=1).strip(" «»\"?.")
            visible = [row for row in self.list(HOUSEHOLD) if not title or title.casefold() in row["title"].casefold()]
            if (title and len(visible) == 1) or (not title and visible):
                return visible[0]
            raise AppError("Say the title of a saved household conversation.", 409)
        if selected:
            with self.store.connect() as db:
                return dict(self.access(db, selected, HOUSEHOLD, active=True))
        if minutes and FOLLOW_UP.match(utterance.strip()):
            since = (datetime.now(UTC) - timedelta(minutes=minutes)).isoformat()
            recent = [row for row in self.list(HOUSEHOLD) if row["updated"] > since]
            if len(recent) == 1:
                return recent[0]
        return self.create(HOUSEHOLD)

    def add_review(self, proposal, turn_id: int | None) -> dict:
        from dataclasses import asdict

        key = uuid4().hex
        expires = (datetime.now(UTC) + timedelta(seconds=90)).isoformat()
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if turn_id is not None and not db.execute("""SELECT 1 FROM turn JOIN thread
                    ON thread.id=turn.thread_id WHERE turn.id=? AND thread.archived=0""",
                    (turn_id,)).fetchone():
                raise AppError("This conversation was archived during the request.", 409)
            db.execute("INSERT INTO receipt VALUES(?,?,?,?,?,?,'pending',NULL)",
                       (key, turn_id, proposal.user, json.dumps(asdict(proposal.entity)),
                        proposal.desired, expires))
        return {"id": key, "name": proposal.entity.name, "target": proposal.desired}

    def household_reviews(self):
        with self.store.connect() as db:
            rows = db.execute("""SELECT id,entity,target FROM receipt
                WHERE owner=? AND status='pending' AND expires>? ORDER BY rowid DESC LIMIT 20""",
                              (HOUSEHOLD, utcnow())).fetchall()
        return [{"id": row["id"], "name": json.loads(row["entity"])["name"],
                 "target": row["target"]} for row in rows]

    def recent_context(self, thread_id: str, user: str) -> list[dict]:
        rows = self.page(thread_id, user)["turns"]
        messages = []
        for row in rows[-6:]:
            if row["status"] == "complete":
                messages.extend((
                    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": row["user_text"][:800]}]},
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": row["response"][:800]}]},
                ))
        return messages

    def claim_review(self, key: str, user: str, confirm: bool) -> dict:
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM receipt WHERE id=? AND owner IN (?,?)", (key, user, HOUSEHOLD)).fetchone()
            if not row or row["status"] != "pending":
                raise AppError("This review is no longer available.", 404)
            if row["expires"] <= utcnow():
                raise AppError("This review expired. Ask for the change again.", 409)
            db.execute("UPDATE receipt SET status=? WHERE id=?",
                       ("dispatching" if confirm else "declined", key))
            return dict(row)

    def settle_review(self, key: str, outcome: dict) -> None:
        with self.store.connect() as db:
            db.execute("UPDATE receipt SET status=?, result=? WHERE id=? AND status='dispatching'",
                       (outcome["outcome"], json.dumps(outcome), key))
