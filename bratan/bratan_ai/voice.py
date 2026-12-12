"""The shared text-agent and journal path for spoken conversations.

A spoken turn has four steps. begin() and answer() prepare it without persisting anything,
so speculative work can be abandoned when the user keeps talking; tools that change the home,
setup or memories wait on the turn's write gate. commit() opens the journal turn and releases the
gate once the turn is confirmed. finish() saves the result.
"""

import asyncio
import json
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from uuid import uuid4

from starlette.websockets import WebSocketDisconnect, WebSocketState

from .assistant import DEEP_PHRASE, HomeTools, reply
from .errors import AppError
from .journal import HOUSEHOLD, utcnow
from .provider import DebugFrame

VOICE_REQUEST_SECONDS = 25
SOCIAL_REPLIES = {
    "привет": "Привет, братан. Я на связи.",
    "как дела": "Всё ровно, братан. Я на связи.",
    "как у тебя дела": "Всё ровно, братан. Я на связи.",
    "hello": "Hey, I'm here.",
    "how are you": "Doing well. I'm here.",
}
SPOKEN_REPLY = {"role": "developer",
                "content": "Delivery channel: voice. The reply will be spoken aloud."}
NOT_HEARD = "I didn't catch which home device you meant. Please ask again."


@dataclass
class VoiceTurn:
    id: str = field(default_factory=lambda: uuid4().hex)
    text: str = ""
    deep: bool = False
    result: str | None = None
    answer_source: str = "local"
    created: str = field(default_factory=utcnow)


class SpokenTurn:
    """One utterance's answer, from preparation until its result is saved."""

    def __init__(self, work: VoiceTurn):
        self.work = work
        self.text = work.text
        self.short_phrase = " ".join(work.text.casefold().strip(" .,!?:…").split())
        self.gate = asyncio.Event()
        self.frames = []
        self.thread_id = None
        self.new_thread = False
        self.tools = None
        self.messages = []
        self.deep = False
        self.turn_id = None
        self.committed = False
        self.result = ""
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
        self.history = deque(maxlen=100)
        self.history_results = {}
        self.history_evidence = deque(maxlen=2)

    async def send(self, kind: str, value=None) -> None:
        if self.browser is not None and self.browser.client_state == WebSocketState.CONNECTED:
            with suppress(WebSocketDisconnect, OSError):
                await self.browser.send_json({"type": kind, "value": value})

    def resolve_thread(self, text: str) -> tuple[str | None, bool]:
        """The thread for this utterance and whether commit() must create it."""
        if not self.household or not self.app.store.settings()["save_household_voice"]:
            return self.thread_id, False
        minutes = self.app.store.settings()["follow_up_minutes"]
        thread = self.app.journal.voice_thread(text, minutes, self.thread_id or "", create=False)
        return (thread["id"], False) if thread else (None, True)

    def begin(self, work: VoiceTurn) -> SpokenTurn:
        """Prepare tools and context. Reads only: nothing is persisted before commit()."""
        turn = SpokenTurn(work)
        text = work.text
        if not text:
            return turn
        try:
            turn.thread_id, turn.new_thread = self.resolve_thread(text)
        except AppError as error:
            turn.failure = str(error)
            return turn
        reconsidering = bool(DEEP_PHRASE.match(text))
        turn.deep = work.deep or reconsidering
        tools = HomeTools(
            self.app.home,
            self.app.store,
            self.user,
            reconsidering=reconsidering,
            knowledge=self.app.knowledge,
            request_text=text,
            allow_memory=turn.saved,
            journal=self.app.journal,
            thread_id=turn.thread_id,
            history_memory=self.history_results,
            admin_setup=not self.household,
            speaker_entity=self.speaker_entity,
        )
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
            history = [*self.history, {"role": "user", "content": text}]
            while len(history) > 2 and sum(
                len(str(message["content"]).encode()) for message in history
            ) > 24_000:
                del history[:2]
            turn.messages = [*history[:-1], *self.history_evidence, history[-1]]
        turn.tools = tools
        return turn

    async def capture(self, turn: SpokenTurn, frame) -> None:
        """Keep a debug frame with its turn; frames before commit wait for the turn to exist."""
        if not turn.committed:
            turn.frames.append(frame)
            return
        if turn.turn_id is not None:
            self.app.journal.append_trace(turn.turn_id, frame)
        if self.debug:
            await self.send("debug", frame)

    async def answer(self, turn: SpokenTurn, on_delta=None) -> None:
        """Produce the answer text. Before commit() write tools wait and nothing is saved."""
        if turn.failure is not None:
            turn.result = turn.failure
            return
        if not turn.text:
            turn.result, turn.complete = NOT_HEARD, True
            return
        try:
            local = SOCIAL_REPLIES.get(turn.short_phrase, "")
            if local:
                # Exact standalone greetings need neither the catalog nor a text API call.
                frame = DebugFrame("Local social reply", {"type": "social_reply"})
                await self.capture(turn, frame.view())
                turn.result = local
                if on_delta:
                    await on_delta(local)
            else:
                async with asyncio.timeout(VOICE_REQUEST_SECONDS), self.app.text_slots:
                    turn.work.answer_source = "model"
                    async for kind, value in reply(
                        self.app.provider,
                        turn.tools,
                        [SPOKEN_REPLY, *turn.messages],
                        turn.deep,
                        debug=self.debug or turn.saved,
                    ):
                        if kind == "delta":
                            turn.result += value
                            if on_delta:
                                await on_delta(value)
                        else:
                            await self.capture(turn, value)
                if turn.tools.clarification:
                    turn.clarification = (self.user, turn.tools.clarification)
            turn.complete = True
            turn.result = turn.result or "No answer was returned. Please try again."
        except (AppError, TimeoutError) as error:
            turn.result = str(error) if isinstance(error, AppError) else "The request timed out."
        except asyncio.CancelledError:
            turn.result = "The request was interrupted. Check saved action results before retrying."
            raise
        except Exception:
            turn.result = "The backend request failed. Check its debug trace before retrying."
            frame = DebugFrame("Voice backend error", {"type": "backend_failed"})
            await self.capture(turn, frame.view())

    async def commit(self, turn: SpokenTurn) -> None:
        """The user's turn is confirmed: open its journal turn and allow home changes."""
        if turn.committed:
            return
        work = turn.work
        if turn.text and turn.failure is None:
            if turn.new_thread:
                turn.thread_id = self.app.journal.create(HOUSEHOLD)["id"]
            if turn.thread_id:
                self.thread_id = turn.thread_id
                turn.turn_id, _ = self.app.journal.start(
                    turn.thread_id, self.user, "voice", turn.text, work.id, created=work.created,
                )
                turn.tools.turn_id = turn.turn_id
        turn.committed = True
        self.history.append({"role": "user", "content": turn.text})
        while (
            len(self.history) > 2
            and sum(len(str(message["content"]).encode()) for message in self.history) > 24_000
        ):
            self.history.popleft()
            self.history.popleft()
        await self.send("input", {"id": work.id, "text": turn.text, "created": work.created})
        frames, turn.frames = turn.frames, []
        for frame in frames:
            await self.capture(turn, frame)
        turn.gate.set()

    async def finish(self, turn: SpokenTurn) -> None:
        """Save the completed (or interrupted) answer and report it to the client."""
        tools = turn.tools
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
        if tools and tools.proposal is None and turn.short_phrase not in SOCIAL_REPLIES:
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
        self.history.append({"role": "assistant", "content": turn.result[:6000]})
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

    async def request(self, work: VoiceTurn) -> None:
        """Answer a confirmed utterance without speculation."""
        turn = self.begin(work)
        try:
            await self.commit(turn)
        except AppError as error:
            turn.result = str(error)
            await self.finish(turn)
            return
        answer = asyncio.create_task(self.answer(turn))
        try:
            await asyncio.shield(answer)
        except asyncio.CancelledError:
            # Finish and save a dispatched request even if the caller is cancelled.
            await asyncio.gather(answer, return_exceptions=True)
            await self.finish(turn)
            raise
        await self.finish(turn)
