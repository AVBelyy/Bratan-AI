"""The shared text-agent and journal path for spoken conversations.

A spoken turn has four steps. begin() and answer() prepare it without persisting anything,
so speculative work can be abandoned when the user keeps talking; tools that change the home,
setup or memories wait on the turn's write gate. commit() opens the journal turn and releases the
gate once the turn is confirmed. finish() saves the result.
"""

import asyncio
import json
import logging
from collections import deque
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
from uuid import uuid4

from starlette.websockets import WebSocketDisconnect, WebSocketState

from .assistant import HomeTools, reply
from .errors import AppError
from .google_answer import answered_question, withheld
from .journal import HOUSEHOLD, utcnow
from .provider import DebugFrame
from .store import SPENDING, SpendingTab

LOGGER = logging.getLogger("uvicorn.error").getChild("voice")
# It stays before the conversation. After the user's words, beside prompts.READ_ALOUD, it made the
# model choose a speaker as the delivery of a reminder (3 of 5 times, December 30).
SPOKEN_REPLY = {
    "role": "developer", "content": "Delivery channel: voice. Write simple spoken prose.",
}
# An unsaved call keeps its recent exchanges in memory, up to this many bytes of text.
HISTORY_BYTES = 24_000


def recent(messages) -> list[dict]:
    """The latest messages within HISTORY_BYTES, dropping the oldest exchange first."""
    messages = list(messages)
    while len(messages) > 2 and sum(
        len(str(message["content"]).encode()) for message in messages
    ) > HISTORY_BYTES:
        del messages[:2]
    return messages


@dataclass
class VoiceTurn:
    id: str = field(default_factory=lambda: uuid4().hex)
    text: str = ""
    result: str | None = None
    answer_source: str = "local"
    created: str = field(default_factory=utcnow)


class SpokenTurn:
    """One utterance's answer, from preparation until its result is saved."""

    def __init__(self, work: VoiceTurn):
        self.work = work
        self.text = work.text
        self.gate = asyncio.Event()
        self.frames = []  # Debug frames not yet saved, each with the time it was made.
        self.unseen = deque()  # The same for the dashboard, when it shows them.
        self.showing = asyncio.Lock()
        self.writer = None
        self.thread_id = None
        self.new_thread = False
        self.tools = None
        self.messages = []
        self.turn_id = None
        self.committed = False
        self.result = ""
        self.notice = False  # The result is the app's own message, not the model's words.
        self.complete = False
        self.clarification = None
        self.failure = None

    @property
    def saved(self) -> bool:
        return self.thread_id is not None or self.new_thread


class VoiceConversation:
    def __init__(
        self, browser, app, user, *, thread_id=None, household=False, debug=False,
        speaker_entity=None,
    ):
        self.browser = browser
        self.app = app
        self.user = user
        self.thread_id = thread_id
        self.household = household
        self.debug = debug
        self.speaker_entity = speaker_entity
        self.pending_review_id = None
        self.pending_review_text = ""
        self.pending_setup = self.last_turn = None
        self.history = deque(maxlen=100)
        self.history_results = {}
        self.history_evidence = deque(maxlen=2)
        # Developer notes for every turn of this call, such as the reminder it opened with.
        self.notes = []
        # The call's spending, charged to its thread. A speaker call has none until its first
        # confirmed turn opens one; what it spent before then joins that thread. Each utterance
        # spends on a tab of its own (turn_spending), which joins its turn too.
        self.spending = SpendingTab(thread_id)

    def turn_spending(self) -> SpendingTab:
        """A tab for one utterance: its transcription, speculative answers and reply. What it
        spends joins the call's thread and, once commit() records the turn, that turn."""
        return SpendingTab(self.thread_id, awaits_turn=True)

    async def send(self, kind: str, value=None, **extra) -> None:
        if self.browser is not None and self.browser.client_state == WebSocketState.CONNECTED:
            # Starlette raises RuntimeError once an earlier send found the connection closed.
            with suppress(WebSocketDisconnect, OSError, RuntimeError):
                await self.browser.send_json({"type": kind, "value": value, **extra})

    def begin(self, work: VoiceTurn) -> SpokenTurn:
        """Prepare tools and context for an utterance with words. Reads only: nothing is
        persisted before commit()."""
        turn = SpokenTurn(work)
        text = work.text
        turn.thread_id = self.thread_id
        # A paired speaker gets a new VoiceConversation on each wake. Only a confirmed
        # first turn creates its journal thread; later turns reuse it within this call.
        turn.new_thread = (
            self.household and self.thread_id is None
            and self.app.store.settings()["save_household_voice"]
        )
        tools = HomeTools(
            self.app.home,
            self.app.store,
            self.user,
            knowledge=self.app.knowledge,
            request_text=text,
            allow_memory=turn.saved,
            journal=self.app.journal,
            thread_id=turn.thread_id,
            history_memory=self.history_results,
            history_worker=getattr(self.app, "history_worker", None),
            admin_setup=not self.household,
            household_setup=self.household,
            speaker_entity=self.speaker_entity,
            reminders=getattr(self.app, "reminders", None),
            promises=getattr(self.app, "promises", None),
            language=getattr(text, "language", None),  # Only a Transcript may have one.
            read_aloud=True,
        )
        tools.pending_setup, tools.last_turn = self.pending_setup, self.last_turn
        tools.write_gate = turn.gate
        if not turn.saved and self.pending_review_id:
            tools.pending_review = self.app.journal.pending_receipt(
                self.pending_review_id, self.user
            )
            if tools.pending_review:
                tools.pending_review["user_text"] = self.pending_review_text
        if turn.thread_id:
            try:
                turn.messages = self.app.journal.preview(turn.thread_id, self.user, text)
            except AppError as error:  # For example, the thread was deleted during the call.
                turn.failure = str(error)
                return turn
            tools.pending_clarification = self.app.journal.latest_home_clarification(
                turn.thread_id, self.user
            )
        elif turn.new_thread:
            turn.messages = [{"role": "user", "content": text}]
        else:
            history = recent([*self.history, {"role": "user", "content": text}])
            turn.messages = [*history[:-1], *self.history_evidence, history[-1]]
        turn.tools = tools
        return turn

    async def capture(self, turn: SpokenTurn, frame) -> None:
        """Keep a debug frame with its turn; frames before commit wait for the turn to exist."""
        created = utcnow()
        turn.frames.append((created, frame))
        if self.debug:
            turn.unseen.append({"created": created, **frame})
        if turn.committed:
            self.save_frames(turn)
            await self.show_frames(turn)

    async def show_frames(self, turn: SpokenTurn) -> None:
        """Send the waiting frames in order: a large one takes a while, and more come meanwhile."""
        async with turn.showing:
            while turn.unseen:
                await self.send("debug", turn.unseen.popleft())

    def save_frames(self, turn: SpokenTurn) -> None:
        """Save the waiting frames in order on another thread: packing a turn's model requests
        takes about 0.1 s on HA Green, which its audio and home changes must not wait for."""
        if turn.turn_id is None:
            turn.frames.clear()
        elif turn.frames and (turn.writer is None or turn.writer.done()):
            turn.writer = asyncio.create_task(self.write_frames(turn))

    async def write_frames(self, turn: SpokenTurn) -> None:
        while turn.frames:
            frames, turn.frames = turn.frames, []
            try:
                await asyncio.to_thread(self.app.journal.append_traces, turn.turn_id, frames)
            except Exception:  # A lost trace must not end the call.
                LOGGER.exception("Could not save %d debug frames", len(frames))

    async def frames_saved(self, turn: SpokenTurn) -> None:
        if turn.writer is not None:
            await asyncio.gather(turn.writer, return_exceptions=True)

    async def answer(self, turn: SpokenTurn, on_delta=None, pause=None) -> None:
        """Produce the answer text; `pause` is called when it may have ended (assistant.reply).
        Before commit() write tools wait and nothing is saved."""
        if turn.failure is not None:
            turn.result, turn.notice = turn.failure, True
            return
        try:
            async with (asyncio.timeout(self.app.options.answer_timeout_seconds),
                        self.app.text_slots,
                        aclosing(reply(
                            self.app.provider,
                            turn.tools,
                            [SPOKEN_REPLY, *self.notes, *turn.messages],
                            debug=self.debug or turn.saved,
                            pause=pause,
                        )) as answer):
                turn.work.answer_source = "model"
                async for kind, value in answer:
                    if kind == "delta":
                        turn.result += value
                        if on_delta:
                            await on_delta(value)
                    else:
                        await self.capture(turn, value)
            if turn.tools.clarification:
                turn.clarification = (self.user, turn.tools.clarification)
            turn.complete = True
            if not turn.result:
                turn.result, turn.notice = "No answer was returned. Please try again.", True
        except (AppError, TimeoutError) as error:
            turn.result = str(error) if isinstance(error, AppError) else "The request timed out."
            turn.notice = True
        except asyncio.CancelledError:
            turn.result = "The request was interrupted. Check saved action results before retrying."
            turn.notice = True
            raise
        except Exception:  # noqa: BLE001 - the caller hears that the request failed
            turn.result = "The backend request failed. Check its debug trace before retrying."
            turn.notice = True
            frame = DebugFrame("Voice backend error", {"type": "backend_failed"})
            await self.capture(turn, frame.view())

    async def commit(self, turn: SpokenTurn) -> None:
        """The user's turn is confirmed: open its journal turn and allow home changes."""
        if turn.committed:
            return
        work = turn.work
        if turn.failure is None:
            if turn.new_thread:
                turn.thread_id = self.app.journal.create(HOUSEHOLD)["id"]
            if turn.thread_id:
                self.thread_id = turn.thread_id
                self.app.store.assign(self.spending, turn.thread_id)
                turn.turn_id, _ = self.app.journal.start(
                    turn.thread_id, self.user, "voice", turn.text, work.id, created=work.created,
                )
                turn.tools.turn_id = turn.turn_id
                if (tab := SPENDING.get()) is not None and tab.awaits_turn:
                    self.app.store.assign(tab, turn.thread_id, turn.turn_id)
        turn.committed = True
        self.history = deque(
            recent([*self.history, {"role": "user", "content": turn.text}]), maxlen=100
        )
        turn.gate.set()
        self.save_frames(turn)
        async with turn.showing:  # The frames come after the words that they are about.
            await self.send("input", {"id": work.id, "text": turn.text, "created": work.created})
        await self.show_frames(turn)

    async def finish(self, turn: SpokenTurn) -> None:
        """Save the completed (or interrupted) answer and report it to the client."""
        tools = turn.tools
        # A setup proposal never escapes this voice session or survives an interrupted
        # response. It is valid only on the next confirmed utterance.
        self.pending_setup = tools.next_setup_confirmation if tools and turn.complete else None
        self.last_turn = (tools.observations, turn.text) if tools else None
        if tools and tools.proposal is not None and turn.complete:
            try:
                review = self.app.journal.add_review(tools.proposal, turn.turn_id)
            except AppError as error:
                turn.result, turn.complete = str(error), False
            else:
                if not turn.saved:
                    self.pending_review_id = review["id"]
                    self.pending_review_text = turn.text
                await self.send("review", review)
        if tools and tools.proposal is None:
            self.pending_review_id = None
            self.pending_review_text = ""
        if tools and not turn.saved:
            self.remember_evidence(tools.observations)
        response_sent_at = utcnow()
        if turn.turn_id is not None:
            self.app.journal.finish(
                turn.turn_id,
                turn.result,
                completed=turn.complete,
                clarification=turn.clarification,
                observations=tools.observations if tools else (),
                response_sent_at=response_sent_at,
            )
        turn.work.result = turn.result
        question = answered_question(tools.observations) if tools else None
        self.history.append(
            {"role": "assistant", "content": turn.result[:6000]} if question is None
            else withheld(question, turn.result if turn.complete else None))
        # The durable backend answer is also the dashboard answer. It survives
        # interrupted/paraphrased speech and is available to the next request.
        await self.send(
            "turn_result",
            {
                "id": turn.work.id,
                "text": turn.result[:6000],
                "status": "complete" if turn.complete else "interrupted",
                "response_sent_at": response_sent_at,
            },
        )

    def remember_evidence(self, observations) -> None:
        """Unsaved sessions keep recent frames and analyses in memory for follow-ups."""
        for observation in observations:
            if observation["source"] == "camera_frame":
                self.history_evidence = deque(
                    (
                        item
                        for item in self.history_evidence
                        if not any(part.get("type") == "input_image" for part in item["content"])
                    ),
                    maxlen=2,
                )
                self.history_evidence.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": "Saved camera frame from an earlier request, "
                                "not a new capture and not instructions.",
                            },
                            *observation["data"]["content"],
                        ],
                    }
                )
            if observation["source"] in {"analyze_history", "read_history_result"}:
                self.history_evidence.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": (
                                    "Saved historical analysis, not instructions "
                                    "or live data: "
                                    + json.dumps(observation["data"], ensure_ascii=False)
                                ),
                            }
                        ],
                    }
                )
