"""Durable threads and action receipts, scoped to HA users and household voice."""

import json
import logging
import sqlite3
from contextlib import suppress
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from . import traces
from .errors import AppError
from .google_answer import withheld

LOGGER = logging.getLogger("uvicorn.error").getChild("journal")
HOUSEHOLD = "household"
CONTEXT_BYTES = 12_000
OBSERVATION_BYTES = 12_000
IMAGE_BYTES = 1_340_000


def utcnow() -> str:
    return datetime.now(UTC).isoformat()


def review_details(payload):
    from .controls import action_label

    if "_camera" in payload:
        return {"name": payload["name"], "camera": True,
                "will_enable_camera": bool(payload.get("_power"))}
    if "_batch" in payload:
        return {"name": payload["name"], "changes": [
            {"name": entity["name"], "area": entity["area"], "target": action_label(target)}
            for entity, target in payload["_batch"]
        ]}
    return {"name": payload["name"]}


def refused_plan(observations, words) -> dict | None:
    """The plan that a turn's last consent check did not approve, if that was just now, and what
    the user had said: a short yes can be their answer to that, as to a card."""
    since = (datetime.now(UTC) - timedelta(seconds=90)).isoformat()
    for item in reversed(observations):
        if item["source"] == "consent_check":
            check = item["data"]
            return None if check["result"]["approved"] or item["created"] < since else {
                "plan": check["arguments"]["plan"], "previous_user_request": words}
    return None


class Journal:
    def __init__(self, store):
        self.store = store
        self.answering = set()  # The turns that are being answered now.
        with store.connect() as db:
            # Work that the previous run left unfinished: a turn it was answering is
            # interrupted, and a confirmed change it was dispatching has an uncertain outcome.
            db.execute("UPDATE turn SET status='interrupted' WHERE status='running'")
            for row in db.execute("""SELECT r.id, r.turn_id, r.result, t.created FROM receipt r
                    LEFT JOIN turn t ON t.id=r.turn_id WHERE r.status='dispatching'""").fetchall():
                db.execute("UPDATE receipt SET status='uncertain' WHERE id=?", (row["id"],))
                if row["turn_id"] is not None and row["result"] is not None:
                    self._insert_observation(db, row["turn_id"], {
                        "source": "review:" + row["id"], "created": row["created"],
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
            return self.store.thread_spending(db, [dict(row) for row in db.execute("""
                SELECT thread.*, (
                    SELECT channel FROM turn WHERE turn.thread_id=thread.id
                    ORDER BY turn.id DESC LIMIT 1
                ) AS last_channel
                FROM thread WHERE owner IN (?,?) AND archived=?
                ORDER BY updated DESC LIMIT 200
            """, (user, HOUSEHOLD, archived))])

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
                db.execute("UPDATE thread SET archived=? WHERE id=?",
                           (operation == "delete", thread_id))
                if operation == "delete":
                    db.execute("""UPDATE receipt SET status='expired' WHERE status='pending'
                        AND turn_id IN (SELECT id FROM turn WHERE thread_id=?)""", (thread_id,))
            else:
                raise AppError("Choose delete or restore.")

    def page(self, thread_id: str, user: str, before: int | None = None) -> dict:
        with self.store.connect() as db:
            [thread] = self.store.thread_spending(db, [dict(self.access(db, thread_id, user))])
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
        self.append_traces(turn_id, [(utcnow(), event)])

    def append_traces(self, turn_id: int, frames: list[tuple[str, dict]]) -> None:
        """Save frames, each with the time it was made. The database is locked only to insert, and
        a frame that is lost does not end the answer that it is about."""
        try:
            blobs = {}
            rows = [(turn_id, created, json.dumps(traces.pack(blobs, frame), ensure_ascii=False))
                    for created, frame in frames]
            with self.store.connect() as db:
                traces.save(db, blobs, utcnow())
                db.executemany(
                    "INSERT INTO trace_event(turn_id, created, payload) VALUES (?,?,?)", rows)
        except Exception:
            LOGGER.exception("Could not save %d debug frames", len(frames))

    def trace(self, thread_id: str, turn_id: int, user: str) -> list[dict]:
        with self.store.connect() as db:
            self.access(db, thread_id, user)
            if not db.execute("SELECT 1 FROM turn WHERE id=? AND thread_id=?",
                              (turn_id, thread_id)).fetchone():
                raise AppError("This turn is unavailable.", 404)
            blobs = {}
            return [
                {"created": row["created"], **traces.unpack(db, json.loads(row["payload"]), blobs)}
                for row in db.execute(
                    "SELECT created, payload FROM trace_event WHERE turn_id=? ORDER BY id",
                    (turn_id,),
                ).fetchall()
            ]

    def prune_traces(self, retention: timedelta) -> tuple[int, int]:
        """Delete debug frames older than the retention; the turns and their text remain."""
        cutoff = (datetime.now(UTC) - retention).isoformat()
        with self.store.connect() as db:
            return traces.prune(db, cutoff)

    def prune_conversations(self, retention: timedelta) -> dict[str, int]:
        """Delete turns, history results and empty conversations older than the retention.

        A turn takes its observations, camera frames, action reviews, clarifications and debug
        frames with it. Spending receipts stay for the caps and Usage, but forget the turn: SQLite
        may give a deleted turn's id to a later one."""
        cutoff = (datetime.now(UTC) - retention).isoformat()
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""UPDATE usage SET turn_id=NULL WHERE turn_id IN (
                SELECT id FROM turn WHERE created<?)""", (cutoff,))
            turns = db.execute("DELETE FROM turn WHERE created<?", (cutoff,)).rowcount
            # A review expires 90 seconds after it is made.
            reviews = db.execute("DELETE FROM receipt WHERE turn_id IS NULL AND expires<?",
                                 (cutoff,)).rowcount
            results = db.execute("DELETE FROM history_result WHERE created<?", (cutoff,)).rowcount
            threads = db.execute("""DELETE FROM thread WHERE updated<? AND NOT EXISTS (
                SELECT 1 FROM turn WHERE turn.thread_id=thread.id)""", (cutoff,)).rowcount
        return {"turns": turns, "threads": threads, "history_results": results,
                "loose_reviews": reviews}

    def start(
        self, thread_id: str, user: str, channel: str, text: str, request_id: str,
        *, created: str | None = None,
    ):
        now = created or utcnow()
        try:
            with self.store.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                thread = self.access(db, thread_id, user, active=True)
                # A turn whose end could not be saved does not keep its conversation busy.
                db.execute("""UPDATE turn SET status='interrupted' WHERE thread_id=? AND
                    status='running' AND id NOT IN (SELECT value FROM json_each(?))""",
                           (thread_id, json.dumps([*self.answering])))
                messages = self._context(db, thread_id, reserved=len(text.encode()))
                messages.append({"role": "user", "content": text})
                cursor = db.execute("""
                    INSERT INTO turn(thread_id,channel,user_text,status,request_id,created)
                    VALUES(?,?,?,'running',?,?)
                """, (thread_id, channel, text, request_id, now))
                title = thread["title"]
                if title == "New conversation":
                    title = text.splitlines()[0][:78]
                db.execute("UPDATE thread SET updated=?, title=? WHERE id=?",
                           (now, title, thread_id))
        except sqlite3.IntegrityError as error:
            raise AppError(
                "A reply is already running or this request was submitted before.", 409
            ) from error
        self.answering.add(cursor.lastrowid)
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
        """Save the answer. One that cannot be saved is given all the same: the next turn of the
        conversation closes this one."""
        self.answering.discard(turn_id)
        with suppress(AppError), self.store.connect() as db:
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

    def add_review(self, proposal, turn_id: int | None) -> dict:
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
            rows = db.execute("""SELECT r.*, t.user_text FROM receipt r
                JOIN turn t ON t.id=r.turn_id
                WHERE t.thread_id=? AND r.owner=? AND r.status='pending' AND r.expires>?
                AND t.id=(SELECT MAX(id) FROM turn WHERE thread_id=? AND status!='running')
                ORDER BY r.rowid DESC LIMIT 2""", (thread_id, user, utcnow(), thread_id)).fetchall()
        return dict(rows[0]) if len(rows) == 1 else None

    def refused_plan(self, thread_id, user) -> dict | None:
        """That of the latest turn of a conversation."""
        with self.store.connect() as db:
            self.access(db, thread_id, user, active=True)
            row = db.execute("""SELECT o.source, o.created, o.payload, t.user_text
                FROM turn_observation o JOIN turn t ON t.id=o.turn_id
                WHERE o.source='consent_check' AND t.id=(
                    SELECT MAX(id) FROM turn WHERE thread_id=? AND status!='running')
                ORDER BY o.id DESC LIMIT 1""", (thread_id,)).fetchone()
        return row and refused_plan(
            [dict(row) | {"data": json.loads(row["payload"])}], row["user_text"])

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
                JOIN turn t ON t.id=o.turn_id WHERE t.thread_id=?
                ORDER BY o.id DESC LIMIT 13 OFFSET ?""",
                              (thread_id, offset)).fetchall()
        return {"observations": [{"id": row["id"], "created": row["created"],
                                  "source": row["source"], "request": row["user_text"][:200],
                                  "preview": json.dumps(json.loads(row["payload"]).get("result"),
                                                        ensure_ascii=False)[:400]}
                                 for row in rows[:12]],
                "next_offset": offset + 12 if len(rows) > 12 else None}

    @staticmethod
    def _turns(db, thread_id, *, reserved=0):
        """The latest finished turns that fit in the context, newest first."""
        turns, remaining = [], CONTEXT_BYTES - reserved
        for row in db.execute("""SELECT id,user_text,response,status FROM turn
                WHERE thread_id=? AND status IN ('complete','interrupted')
                ORDER BY id DESC LIMIT 100""", (thread_id,)):
            row = dict(row)
            if row["status"] == "interrupted":
                row["response"] = (
                    "[Request interrupted; do not assume actions failed or completed.] "
                    + row["response"]
                )
            size = len((row["user_text"] + row["response"]).encode())
            if size > remaining:
                break
            turns.append(row)
            remaining -= size
        return turns

    def _context(self, db, thread_id, *, reserved=0):
        """Replay bounded evidence independently of debug traces and model wording."""
        turns = self._turns(db, thread_id, reserved=reserved)
        evidence, remaining, image_remaining = {}, OBSERVATION_BYTES, IMAGE_BYTES
        for turn in turns:
            for row in db.execute("SELECT * FROM turn_observation WHERE turn_id=? ORDER BY id DESC",
                                  (turn["id"],)):
                item = self._observation(row)
                if item["source"] == "google_answer":
                    turn["by_google"] = withheld(
                        item["arguments"]["question"],
                        turn["response"] if turn["status"] == "complete" else None)
                    continue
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
                        # Include the latest frame; older ones remain retrievable.
                        image_remaining = 0
                evidence.setdefault(turn["id"], []).append({"role": "user", "content": parts})
        messages = []
        for turn in reversed(turns):
            messages.append({"role": "user", "content": turn["user_text"]})
            if "by_google" in turn:
                messages.append(turn["by_google"])
            elif turn["response"]:
                messages.append({"role": "assistant", "content": turn["response"]})
            messages.extend(reversed(evidence.get(turn["id"], [])))
        return messages

    def claim_review(self, key: str, user: str, confirm: bool, *, authorization=None) -> dict:
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""
                SELECT receipt.*, turn.thread_id FROM receipt
                LEFT JOIN turn ON turn.id=receipt.turn_id
                WHERE receipt.id=? AND receipt.owner IN (?,?)
            """, (key, user, HOUSEHOLD)).fetchone()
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
        """Save what came of an action. That is told also if it cannot be saved: then the action
        counts as uncertain after a restart."""
        with suppress(AppError), self.store.connect() as db:
            changed = db.execute(
                "UPDATE receipt SET status=?, result=? WHERE id=? AND status='dispatching'",
                (outcome["outcome"], json.dumps(outcome), key),
            )
            if changed.rowcount:
                row = db.execute("SELECT turn_id FROM receipt WHERE id=?", (key,)).fetchone()
                if row["turn_id"] is not None:
                    self._insert_observation(db, row["turn_id"], {
                        "source": "review:" + key, "data": {"result": outcome},
                    })
                    db.execute(
                        "UPDATE thread SET updated=? "
                        "WHERE id=(SELECT thread_id FROM turn WHERE id=?)",
                        (utcnow(), row["turn_id"]),
                    )
