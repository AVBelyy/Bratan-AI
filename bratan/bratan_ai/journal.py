"""Durable threads and action receipts, scoped to HA users and household voice."""

import json
import re
import sqlite3
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from .errors import AppError

HOUSEHOLD = "household"
CONTEXT_BYTES = 12_000
OBSERVATION_BYTES = 12_000
IMAGE_BYTES = 1_340_000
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
    status TEXT NOT NULL, request_id TEXT, created TEXT NOT NULL, response_sent_at TEXT,
    UNIQUE(thread_id, request_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_running_turn ON turn(thread_id) WHERE status = 'running';
CREATE INDEX IF NOT EXISTS turn_thread_latest ON turn(thread_id, id DESC);
CREATE TABLE IF NOT EXISTS home_clarification (
    turn_id INTEGER PRIMARY KEY REFERENCES turn(id) ON DELETE CASCADE,
    owner TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trace_event (
    id INTEGER PRIMARY KEY, turn_id INTEGER NOT NULL REFERENCES turn(id) ON DELETE CASCADE,
    created TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS trace_event_turn ON trace_event(turn_id, id);
CREATE TABLE IF NOT EXISTS turn_observation (
    id INTEGER PRIMARY KEY, turn_id INTEGER NOT NULL REFERENCES turn(id) ON DELETE CASCADE,
    created TEXT NOT NULL, source TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS turn_observation_turn ON turn_observation(turn_id, id);
CREATE TABLE IF NOT EXISTS history_result (
    id TEXT PRIMARY KEY, thread_id TEXT NOT NULL REFERENCES thread(id) ON DELETE CASCADE,
    created TEXT NOT NULL, metadata TEXT NOT NULL, data TEXT, data_bytes INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS history_result_thread ON history_result(thread_id, created DESC);
CREATE INDEX IF NOT EXISTS history_result_cached ON history_result(created DESC) WHERE data IS NOT NULL;
CREATE TABLE IF NOT EXISTS receipt (
    id TEXT PRIMARY KEY, turn_id INTEGER REFERENCES turn(id) ON DELETE CASCADE,
    owner TEXT NOT NULL, entity TEXT NOT NULL, target TEXT NOT NULL,
    expires TEXT NOT NULL, status TEXT NOT NULL, result TEXT
);
"""


def utcnow() -> str:
    return datetime.now(UTC).isoformat()


def review_details(payload):
    from .controls import action_label

    if "_camera" in payload:
        return {"name": payload["name"], "camera": True, "will_enable_camera": bool(payload.get("_power"))}
    if "_batch" in payload:
        return {"name": payload["name"], "changes": [
            {"name": entity["name"], "area": entity["area"], "target": action_label(target)}
            for entity, target in payload["_batch"]
        ]}
    return {"name": payload["name"]}


class Journal:
    def __init__(self, store):
        self.store = store
        with store.connect() as db:
            db.executescript(DDL)
            if "response_sent_at" not in {row[1] for row in db.execute("PRAGMA table_info(turn)")}:
                db.execute("ALTER TABLE turn ADD COLUMN response_sent_at TEXT")
            if "data_bytes" not in {row[1] for row in db.execute("PRAGMA table_info(history_result)")}:
                db.execute("ALTER TABLE history_result ADD COLUMN data_bytes INTEGER NOT NULL DEFAULT 0")
                db.execute("UPDATE history_result SET data_bytes=COALESCE(length(CAST(data AS BLOB)),0)")
            db.execute("UPDATE turn SET status='interrupted' WHERE status='running'")
            db.execute("UPDATE receipt SET status='uncertain' WHERE status='dispatching'")
            # Recover previously saved action/analysis results; old image bytes were never stored.
            for row in db.execute("""SELECT r.*, t.created AS turn_created FROM receipt r
                    JOIN turn t ON t.id=r.turn_id WHERE r.turn_id IS NOT NULL
                    AND r.result IS NOT NULL AND NOT EXISTS (
                        SELECT 1 FROM turn_observation o WHERE o.source='review:' || r.id)""").fetchall():
                self._insert_observation(db, row["turn_id"], {
                    "source": "review:" + row["id"], "created": row["turn_created"],
                    "data": {"result": json.loads(row["result"])},
                })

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
                SELECT thread.*, (
                    SELECT channel FROM turn WHERE turn.thread_id=thread.id ORDER BY turn.id DESC LIMIT 1
                ) AS last_channel
                FROM thread WHERE owner IN (?,?) AND archived=?
                ORDER BY updated DESC LIMIT 200
            """, (user, HOUSEHOLD, archived))]

    def create(self, owner: str, title: str = "New conversation") -> dict:
        identifier, now = uuid4().hex, utcnow()
        with self.store.connect() as db:
            db.execute("INSERT INTO thread VALUES(?,?,?,?,?,0)",
                       (identifier, owner, title[:100], now, now))
            return dict(self.access(db, identifier, owner))

    def edit(self, thread_id: str, user: str, operation: str) -> None:
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self.access(db, thread_id, user)
            if operation in {"delete", "restore"}:
                db.execute("UPDATE thread SET archived=? WHERE id=?", (operation == "delete", thread_id))
                if operation == "delete":
                    db.execute("""UPDATE receipt SET status='expired' WHERE status='pending'
                        AND turn_id IN (SELECT id FROM turn WHERE thread_id=?)""", (thread_id,))
            else:
                raise AppError("Choose delete or restore.")

    def page(self, thread_id: str, user: str, before: int | None = None) -> dict:
        with self.store.connect() as db:
            thread = dict(self.access(db, thread_id, user))
            rows = db.execute("""
                SELECT id, channel, user_text, response, status, created, response_sent_at,
                    (SELECT COUNT(*) FROM trace_event WHERE turn_id=turn.id) AS debug_events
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
            review.update(review_details(entity))
            if review["result"]:
                review["result"] = json.loads(review["result"])
        return {"thread": thread, "turns": [dict(row) for row in reversed(rows[:30])],
                "before": rows[29]["id"] if len(rows) > 30 else None, "reviews": reviews}

    def append_trace(self, turn_id: int, event: dict) -> None:
        with self.store.connect() as db:
            db.execute("INSERT INTO trace_event(turn_id, created, payload) VALUES (?,?,?)",
                       (turn_id, utcnow(), json.dumps(event, ensure_ascii=False)))

    def trace(self, thread_id: str, turn_id: int, user: str) -> list[dict]:
        with self.store.connect() as db:
            self.access(db, thread_id, user)
            if not db.execute("SELECT 1 FROM turn WHERE id=? AND thread_id=?", (turn_id, thread_id)).fetchone():
                raise AppError("This turn is unavailable.", 404)
            return [{"created": row["created"], **json.loads(row["payload"])} for row in db.execute(
                "SELECT created, payload FROM trace_event WHERE turn_id=? ORDER BY id", (turn_id,),
            )]

    def start(
        self, thread_id: str, user: str, channel: str, text: str, request_id: str,
        *, created: str | None = None,
    ):
        now = created or utcnow()
        try:
            with self.store.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                thread = self.access(db, thread_id, user, active=True)
                messages = self._context(db, thread_id, reserved=len(text.encode()))
                messages.append({"role": "user", "content": text})
                cursor = db.execute("""
                    INSERT INTO turn(thread_id,channel,user_text,status,request_id,created)
                    VALUES(?,?,?,'running',?,?)
                """, (thread_id, channel, text, request_id, now))
                title = text.splitlines()[0][:78] if thread["title"] == "New conversation" else thread["title"]
                db.execute("UPDATE thread SET updated=?, title=? WHERE id=?", (now, title, thread_id))
        except sqlite3.IntegrityError as error:
            raise AppError("A reply is already running or this request was submitted before.", 409) from error
        return cursor.lastrowid, messages

    def preview(self, thread_id: str, user: str, text: str) -> list[dict]:
        """The context start() would return, without opening a turn (speculative voice work)."""
        with self.store.connect() as db:
            self.access(db, thread_id, user, active=True)
            messages = self._context(db, thread_id, reserved=len(text.encode()))
        messages.append({"role": "user", "content": text})
        return messages

    def latest_home_clarification(self, thread_id: str, actor: str) -> dict | None:
        """The clarification pending_home_clarification() will find once the next turn opens."""
        with self.store.connect() as db:
            row = db.execute("""
                SELECT payload FROM home_clarification WHERE owner=? AND turn_id=(
                    SELECT id FROM turn WHERE thread_id=? ORDER BY id DESC LIMIT 1)
            """, (actor, thread_id)).fetchone()
        return json.loads(row["payload"]) if row else None

    def pending_home_clarification(self, turn_id: int, actor: str) -> dict | None:
        with self.store.connect() as db:
            row = db.execute("""
                SELECT payload FROM home_clarification
                WHERE owner=? AND turn_id=(
                    SELECT previous.id FROM turn AS current JOIN turn AS previous
                        ON previous.thread_id=current.thread_id AND previous.id<current.id
                    WHERE current.id=? ORDER BY previous.id DESC LIMIT 1
                )
            """, (actor, turn_id)).fetchone()
        return json.loads(row["payload"]) if row else None

    def finish(
        self, turn_id: int, response: str, *, completed: bool, clarification=None,
        observations=(), response_sent_at: str | None = None,
    ) -> None:
        with self.store.connect() as db:
            status = "complete" if completed else "interrupted"
            changed = db.execute("""
                UPDATE turn SET response=?, status=?, response_sent_at=?
                WHERE id=? AND status='running'
            """, (response[:6000], status, response_sent_at, turn_id))
            if changed.rowcount:
                for item in observations:
                    self._insert_observation(db, turn_id, item)
            if changed.rowcount and completed and clarification:
                actor, payload = clarification
                db.execute("INSERT INTO home_clarification VALUES (?,?,?)",
                           (turn_id, actor, json.dumps(payload, ensure_ascii=False)))

    def voice_thread(self, utterance: str, minutes: int, selected: str = "", *,
                     create: bool = True) -> dict | None:
        """Only household history is eligible for unauthenticated paired voice.

        With create=False a decision to start a new thread returns None instead of creating it.
        """
        if NEW_THREAD.match(utterance.strip()):
            return self.create(HOUSEHOLD) if create else None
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
        return self.create(HOUSEHOLD) if create else None

    def add_review(self, proposal, turn_id: int | None) -> dict:
        from dataclasses import asdict

        key = uuid4().hex
        expires = (datetime.now(UTC) + timedelta(seconds=90)).isoformat()
        payload = asdict(proposal.entity)
        if proposal.batch:
            payload["_batch"] = [(asdict(entity), target) for entity, target in proposal.batch]
        if proposal.camera:
            payload.update(_camera=proposal.question,
                           _power=asdict(proposal.power) if proposal.power else None)
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if turn_id is not None and not db.execute("""SELECT 1 FROM turn JOIN thread
                    ON thread.id=turn.thread_id WHERE turn.id=? AND thread.archived=0""",
                    (turn_id,)).fetchone():
                raise AppError("This conversation was deleted during the request.", 409)
            if turn_id is not None:
                db.execute("""UPDATE receipt SET status='expired' WHERE status='pending'
                    AND owner=? AND turn_id IN (SELECT id FROM turn WHERE thread_id=
                    (SELECT thread_id FROM turn WHERE id=?))""", (proposal.user, turn_id))
            db.execute("INSERT INTO receipt VALUES(?,?,?,?,?,?,'pending',NULL)",
                       (key, turn_id, proposal.user, json.dumps(payload),
                        proposal.desired, expires))
        return {"id": key, "target": proposal.desired, **review_details(payload)}

    def pending_review(self, thread_id, user):
        with self.store.connect() as db:
            self.access(db, thread_id, user, active=True)
            rows = db.execute("""SELECT r.*, t.user_text FROM receipt r JOIN turn t ON t.id=r.turn_id
                WHERE t.thread_id=? AND r.owner=? AND r.status='pending' AND r.expires>?
                AND t.id=(SELECT MAX(id) FROM turn WHERE thread_id=? AND status!='running')
                ORDER BY r.rowid DESC LIMIT 2""", (thread_id, user, utcnow(), thread_id)).fetchall()
        return dict(rows[0]) if len(rows) == 1 else None

    def pending_receipt(self, key, user):
        """Read an exact session-held receipt; never search across unsaved voice sessions."""
        with self.store.connect() as db:
            row = db.execute("""SELECT * FROM receipt WHERE id=? AND owner=?
                AND status='pending' AND expires>?""", (key, user, utcnow())).fetchone()
        return dict(row) if row else None

    def household_reviews(self):
        with self.store.connect() as db:
            rows = db.execute("""SELECT id,entity,target FROM receipt
                WHERE owner=? AND status='pending' AND expires>? ORDER BY rowid DESC LIMIT 20""",
                              (HOUSEHOLD, utcnow())).fetchall()
        return [{"id": row["id"], **review_details(json.loads(row["entity"])),
                 "target": row["target"]} for row in rows]

    @staticmethod
    def _insert_observation(db, turn_id, item):
        db.execute("INSERT INTO turn_observation(turn_id,created,source,payload) VALUES(?,?,?,?)",
                   (turn_id, item.get("created") or utcnow(), item["source"],
                    json.dumps(item["data"], ensure_ascii=False)))

    def append_observation(self, turn_id: int, source: str, data: dict) -> None:
        with self.store.connect() as db:
            self._insert_observation(db, turn_id, {"source": source, "data": data})

    @staticmethod
    def _observation(row):
        return {"id": row["id"], "created": row["created"], "source": row["source"],
                **json.loads(row["payload"])}

    def recall(self, thread_id: str, user: str, observation_id=None, offset=0) -> dict:
        with self.store.connect() as db:
            self.access(db, thread_id, user, active=True)
            if observation_id is not None:
                row = db.execute("""SELECT o.* FROM turn_observation o JOIN turn t ON t.id=o.turn_id
                    WHERE t.thread_id=? AND o.id=?""", (thread_id, observation_id)).fetchone()
                if not row:
                    raise AppError("This saved observation is unavailable.", 404)
                return self._observation(row)
            rows = db.execute("""SELECT o.*, t.user_text FROM turn_observation o
                JOIN turn t ON t.id=o.turn_id WHERE t.thread_id=? ORDER BY o.id DESC LIMIT 13 OFFSET ?""",
                              (thread_id, offset)).fetchall()
        return {"observations": [{"id": row["id"], "created": row["created"],
                                  "source": row["source"], "request": row["user_text"][:200],
                                  "preview": json.dumps(json.loads(row["payload"]).get("result"),
                                                        ensure_ascii=False)[:400]}
                                 for row in rows[:12]],
                "next_offset": offset + 12 if len(rows) > 12 else None}

    def _context(self, db, thread_id, *, reserved=0, images=True):
        """Replay bounded evidence independently of debug traces and model wording."""
        turns, remaining = [], CONTEXT_BYTES - reserved
        for row in db.execute("""SELECT id,user_text,response,status FROM turn
                WHERE thread_id=? AND status IN ('complete','interrupted')
                ORDER BY id DESC LIMIT 100""", (thread_id,)):
            row = dict(row)
            if row["status"] == "interrupted":
                row["response"] = ("[Request interrupted; do not assume actions failed or completed.] "
                                   + row["response"])
            size = len((row["user_text"] + row["response"]).encode())
            if size > remaining:
                break
            turns.append(row)
            remaining -= size
        evidence, remaining, image_remaining = {}, OBSERVATION_BYTES, IMAGE_BYTES if images else 0
        for turn in turns:
            for row in db.execute("SELECT * FROM turn_observation WHERE turn_id=? ORDER BY id DESC",
                                  (turn["id"],)):
                item = self._observation(row)
                content = item.pop("content", [])
                encoded = json.dumps(item, ensure_ascii=False)
                if len(encoded.encode()) > remaining:
                    item = {key: item[key] for key in ("id", "created", "source")}
                    item["omitted"] = "Call recall_context with this id to retrieve the saved data."
                    encoded = json.dumps(item, ensure_ascii=False)
                if len(encoded.encode()) > remaining:
                    continue
                remaining -= len(encoded.encode())
                parts = [{"type": "input_text", "text": "Saved home observation: " + encoded}]
                for part in content:
                    size = len(json.dumps(part).encode())
                    if part.get("type") == "input_image" and size <= image_remaining:
                        parts.append(part)
                        image_remaining = 0  # Include the latest frame; older ones remain retrievable.
                evidence.setdefault(turn["id"], []).append({"role": "user", "content": parts})
        messages = []
        for turn in reversed(turns):
            messages.append({"role": "user", "content": turn["user_text"]})
            if turn["response"]:
                messages.append({"role": "assistant", "content": turn["response"]})
            messages.extend(reversed(evidence.get(turn["id"], [])))
        return messages

    def recent_context(self, thread_id: str, user: str) -> list[dict]:
        with self.store.connect() as db:
            self.access(db, thread_id, user, active=True)
            context = self._context(db, thread_id, images=False)
        return [{"type": "message", **message,
                 "content": ([{"type": "output_text" if message["role"] == "assistant" else "input_text",
                               "text": message["content"]}]
                             if isinstance(message["content"], str) else message["content"])}
                for message in context]

    def claim_review(self, key: str, user: str, confirm: bool, *, authorization=None) -> dict:
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM receipt WHERE id=? AND owner IN (?,?)", (key, user, HOUSEHOLD)).fetchone()
            if not row or row["status"] != "pending":
                raise AppError("This review is no longer available.", 404)
            if row["expires"] <= utcnow():
                raise AppError("This review expired. Ask for the change again.", 409)
            db.execute("UPDATE receipt SET status=? WHERE id=?",
                       ("dispatching" if confirm else "declined", key))
            if confirm and authorization is not None:
                db.execute("UPDATE receipt SET result=? WHERE id=?", (json.dumps(
                    {"outcome": "uncertain", "authorization": authorization}), key))
            return dict(row)

    def settle_review(self, key: str, outcome: dict) -> None:
        with self.store.connect() as db:
            changed = db.execute("UPDATE receipt SET status=?, result=? WHERE id=? AND status='dispatching'",
                                 (outcome["outcome"], json.dumps(outcome), key))
            if changed.rowcount:
                row = db.execute("SELECT turn_id FROM receipt WHERE id=?", (key,)).fetchone()
                if row["turn_id"] is not None:
                    self._insert_observation(db, row["turn_id"], {
                        "source": "review:" + key, "data": {"result": outcome},
                    })
                    db.execute("UPDATE thread SET updated=? WHERE id=(SELECT thread_id FROM turn WHERE id=?)",
                               (utcnow(), row["turn_id"]))
