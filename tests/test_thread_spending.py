"""Each conversation's OpenAI spending: charged where it was spent, totalled like Usage."""

import asyncio
import json
import sqlite3
import time
from contextlib import closing
from unittest.mock import patch

import pytest
from bratan_ai import schema
from bratan_ai.assistant import Proposal
from bratan_ai.entities import Entity
from bratan_ai.journal import HOUSEHOLD, Journal
from bratan_ai.provider import ModelResult
from bratan_ai.rates import price_row
from bratan_ai.store import SpendingTab, Store, charged_to
from bratan_ai.typesafe import Jev
from bratan_ai.voice_session import VoiceSession
from openai_prices import price
from test_app import HTTP
from test_speaker import SpeakerSocket, configure, services, session_app, wait_for
from test_typesafe import KEY, MODEL, reply


def charges(store):
    """Each receipt's conversation, by receipt."""
    with store.connect() as db:
        return dict(db.execute("SELECT id, thread_id FROM usage ORDER BY id").fetchall())


def turns(store):
    """Each receipt's turn, by receipt."""
    with store.connect() as db:
        return dict(db.execute("SELECT id, turn_id FROM usage ORDER BY id").fetchall())


class PayingModel:
    """Spends like the OpenAI provider: a reservation per round, settled from reported usage."""

    def __init__(self, store, text="Done."):
        self.store, self.text = store, text

    async def stream(self, context, allowed, **kwargs):
        receipt = self.store.reserve()
        self.store.settle(receipt, 2_000, 40, 1_500, 0)
        yield self.text
        yield ModelResult([])


class ChoosingModel(PayingModel):
    """The same beside Jev, which reads 5,000 tokens to find that a request needs nothing."""

    def __init__(self, store, text="Done."):
        super().__init__(store, text)
        store.replace_speech_key("typesafe", KEY)
        store.save_settings(selection_provider="typesafe")
        store.save_provider_prices("typesafe", [price_row(
            "typesafe", "selection", MODEL, "input", "openrouter", .042, "2026-12-30")])
        self.jev = Jev(store)
        self.jev.connections.send = self.choose

    def choose(self, method, address, *, data, **options):
        return reply(body={"usage": {"input_tokens": 5_000}, "answers": {
            name: {"noul": .01, "probabilities": dict.fromkeys(question.get("criteria", ()), 0)}
            for name, question in json.loads(data)["questions"].items()}})


both_models = pytest.mark.parametrize(("model", "chosen"), [
    (PayingModel, {}), (ChoosingModel, {"selection_reported": 210})])


def test_receipts_are_charged_to_the_conversation_being_served(tmp_path):
    async def scenario():
        store = Store(tmp_path)
        price(store)
        journal = Journal(store)
        chat = journal.create("reader")["id"]
        call = journal.create(HOUSEHOLD)["id"]
        unrelated = store.reserve()
        async with charged_to(SpendingTab(chat)):
            text = store.reserve()
            # Upload transcription reserves from a worker thread.
            heard = await asyncio.to_thread(store.reserve, 300, billing="transcription-reserved")
        store.settle(text, 2_000, 40, 1_500, 0)
        store.settle_transcription(heard, "gpt-transcribe", {"seconds": 3}, estimated=True)
        # A speaker call spends before its first confirmed turn opens its thread.
        tab = SpendingTab()
        async with charged_to(tab):
            early = store.reserve(300, billing="transcription-reserved")
            store.assign(tab, call)
            later = store.reserve(5_000, billing="speech-reserved")
        store.settle_transcription(early, "gpt-transcribe", {"seconds": 2}, estimated=True)
        assert charges(store) == {
            unrelated: None, text: chat, heard: chat, early: call, later: call,
        }

        rows = {row["id"]: row for row in journal.list("reader")}
        assert rows[chat]["spending"] == {"text_reported": 85, "transcription_estimated": 225}
        # A call still producing speech shows the amount held for it as reserved.
        assert rows[call]["spending"] == {"transcription_estimated": 150, "speech_reserved": 5_000}
        assert journal.page(call, "reader")["thread"]["spending"] == rows[call]["spending"]
        assert rows[chat]["spending_since"] is None

        # Usage and conversations total the same receipts by the same categories.
        monthly = store.spending_history()["monthly_breakdown"]
        assert monthly == {"text_reported": 85, "transcription_estimated": 375,
                           "speech_reserved": 5_000, "text_reserved": 10_000}

        # Costs are what each call cost when OpenAI priced it: neither other settings nor new
        # prices change them.
        store.save_settings(model="another-model", tts_model="another-voice-model")
        price(store, {"gpt-6-luna": {"input": 1, "input_cached": 1, "output": 1},
                      "gpt-transcribe": {"seconds": 1}}, observed="2026-12-15")
        assert journal.list("reader") == list(rows.values())

    asyncio.run(scenario())


def test_an_utterance_spends_on_its_turn_once_the_turn_is_recorded(tmp_path):
    async def scenario():
        store = Store(tmp_path)
        journal = Journal(store)
        thread = journal.create(HOUSEHOLD)["id"]
        # A speaker call hears and answers its first utterance before the thread exists.
        first = SpendingTab(awaits_turn=True)
        async with charged_to(first):
            heard = store.reserve(billing="transcription-reserved")
            turn, _ = journal.start(thread, HOUSEHOLD, "voice", "Hello", "a")
            store.assign(first, thread, turn)
            spoken = store.reserve(billing="speech-reserved")
        journal.finish(turn, "Hi.", completed=True)
        # The next utterance joins the thread at once, and its turn once recorded.
        second = SpendingTab(thread, awaits_turn=True)
        async with charged_to(second):
            heard_next = store.reserve(billing="transcription-reserved")
            assert (charges(store)[heard_next], turns(store)[heard_next]) == (thread, None)
            # The first reply is still being spoken on its own tab.
            async with charged_to(first):
                still_spoken = store.reserve(billing="speech-reserved")
            next_turn, _ = journal.start(thread, HOUSEHOLD, "voice", "And?", "b")
            store.assign(second, thread, next_turn)
        # Spending outside any turn, such as an announcement, joins the thread alone.
        async with charged_to(SpendingTab(thread)):
            announced = store.reserve(billing="speech-reserved")
        assert turns(store) == {heard: turn, spoken: turn, heard_next: next_turn,
                                still_spoken: turn, announced: None}
        assert set(charges(store).values()) == {thread}

    asyncio.run(scenario())


def test_conversations_from_before_charging_say_since_when(tmp_path):
    # A database as the previous release left it, with a receipt and a conversation.
    with closing(sqlite3.connect(tmp_path / "bratan.sqlite3")) as db, db:
        for step in schema.MIGRATIONS[:2]:
            step(db)
        db.execute("PRAGMA user_version = 2")
        db.execute("INSERT INTO usage (created, micro_usd, settled) VALUES (?, 4000, 1)",
                   ("2026-12-13T10:00:00+00:00",))
        db.execute("INSERT INTO thread VALUES ('earlier', 'reader', 'Earlier', ?, ?, 0)",
                   ("2026-12-13T09:59:00+00:00", "2026-12-13T10:00:00+00:00"))
    store = Store(tmp_path)
    price(store)
    journal = Journal(store)
    assert list(charges(store).values()) == [None]
    later = journal.create("reader")["id"]

    async def spend():
        async with charged_to(SpendingTab("earlier")):
            store.settle(store.reserve(), 1_000, 10, 0, 0)

    asyncio.run(spend())
    rows = {row["id"]: row for row in journal.list("reader")}
    since = rows["earlier"]["spending_since"]
    assert since > "2026-12-13T10:00:00+00:00"
    assert rows["earlier"]["spending"] == {"text_reported": 105}
    assert (rows[later]["spending"], rows[later]["spending_since"]) == ({}, None)


@both_models
def test_a_chat_charges_its_thread_and_a_threadless_request_charges_none(tmp_path, model, chosen):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            price(runtime.store)
            runtime.provider = model(runtime.store)
            client = HTTP(app)
            _, raw = await client.post("/api/threads", {})
            thread = json.loads(raw)["id"]
            for number in (1, 2):
                status, raw = await client.post("/api/chat", {
                    "thread_id": thread, "request_id": str(number), "text": "Hello",
                })
                assert status == 200 and b'"type": "done"' in raw
            await client.ask("Hello without a thread")
            _, raw = await client.request("/api/threads")
            [row] = json.loads(raw)
            one = {"text_reported": 85, **chosen}
            two = {category: 2 * amount for category, amount in one.items()}
            assert row["spending"] == two
            _, raw = await client.request("/api/threads/" + thread)
            page = json.loads(raw)
            assert page["thread"]["spending"] == two
            assert [*charges(runtime.store).values()] == [
                owner for owner in (thread, thread, None) for _ in one]
            # Each turn's model calls name that turn.
            assert [*turns(runtime.store).values()] == [
                turn for turn in (*(turn["id"] for turn in page["turns"]), None) for _ in one]
            # The day and the month have them all, and the caps count them.
            history, usage = runtime.store.spending_history(), runtime.store.usage()
            for period in ("daily", "monthly"):
                assert history[period + "_breakdown"] == {
                    category: 3 * amount for category, amount in one.items()}
                assert usage[period] == 3 * sum(one.values())

    asyncio.run(scenario())


def test_describing_a_confirmed_camera_frame_charges_its_conversation(tmp_path):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            thread = runtime.journal.create("local-demo-user")["id"]
            turn, _ = runtime.journal.start(thread, "local-demo-user", "text", "Who is there?", "a")
            runtime.journal.finish(turn, "Confirm the frame.", completed=True)
            camera = Entity("camera.example", "camera-id", "Example camera", "idle")
            review = runtime.journal.add_review(Proposal(
                camera, "frame", "local-demo-user", time.monotonic() + 90,
                camera=True, question="Who is there?",
            ), turn)

            async def describe(app, *args, **kwargs):
                receipt = app.store.reserve(100_000)
                app.store.settle(receipt, 3_000, 60, 0, 0)
                return {"outcome": "camera", "text": "Nobody."}

            with patch("bratan_ai.web.review_camera", describe):
                status, _ = await HTTP(app).post(
                    "/api/review", {"id": review["id"], "confirm": True})
            assert status == 200
            assert list(charges(runtime.store).values()) == [thread]
            assert list(turns(runtime.store).values()) == [turn]

    asyncio.run(scenario())


def paid_services(store, transcripts):
    """Speaker fixtures that spend like live transcription and reply speech."""
    Transcriber, Speech, transcribers, _ = services(transcripts)

    class PaidTranscriber(Transcriber):
        """Reserves at the start of speech, before the call has a thread."""

        receipt = None

        async def begin(self):
            await super().begin()
            self.receipt = store.reserve(billing="transcription-reserved")

        def settle(self):
            if self.receipt is not None:
                store.settle_transcription(self.receipt, "gpt-live-transcribe",
                                           {"seconds": 2}, estimated=True)
                self.receipt = None

    class PaidSpeech(Speech):
        async def speak(self, script, emit):
            receipt = store.reserve(billing="speech-reserved")
            try:
                return await super().speak(script, emit)
            finally:
                store.settle_speech(receipt, "gpt-realtime-2.1-mini",
                                    {"text_input": 75, "audio_output": 115},
                                    estimated=False)

    return PaidTranscriber, PaidSpeech, transcribers


async def speaker_call(runtime, transcripts, model=PayingModel):
    """A paired speaker hears each transcript in turn, plays each reply, and is stopped."""
    store = runtime.store
    runtime.provider = model(store, "Готово.")
    Transcriber, Speech, transcribers = paid_services(store, list(transcripts))
    socket = SpeakerSocket()
    speaker = VoiceSession(socket, runtime, HOUSEHOLD, household=True)
    with (
        patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
        patch("bratan_ai.speech_providers.SpeechStream", Speech),
        patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
    ):
        call = asyncio.create_task(speaker.run())
        await socket.event("ready")
        await wait_for(lambda: transcribers and transcribers[0].available)
        for _ in transcripts:
            socket.speak()
            await socket.event("audio_end")
            socket.put(command="playback_finished")
            socket.put(command="listen")
            await wait_for(lambda: speaker.phase == "listening")
        socket.put(command="stop")
        assert (await socket.event("closed"))["reason"] == "stopped"
        await call


@pytest.mark.parametrize("saved", [True, False])
def test_a_speaker_call_charges_the_thread_it_opens_with_what_it_spent_before(tmp_path, saved):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            store = runtime.store
            price(store)
            configure(runtime, save_household_voice=int(saved))
            await speaker_call(runtime, ["Привет"])

            threads = runtime.journal.list(HOUSEHOLD)
            charged = set(charges(store).values())
            if not saved:
                assert threads == [] and charged == {None}
                assert set(turns(store).values()) == {None}
                return
            [thread] = threads
            assert charged == {thread["id"]}
            assert thread["spending"] == {
                "transcription_estimated": 567, "text_reported": 85, "speech_reported": 2_345,
            }

    asyncio.run(scenario())


@both_models
def test_each_utterance_of_a_speaker_call_is_spent_on_its_own_turn(tmp_path, model, chosen):
    async def scenario():
        app = session_app(tmp_path)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            price(runtime.store)
            configure(runtime, save_household_voice=1)
            await speaker_call(runtime, ["Привет", "Пока"], model)

            [thread] = runtime.journal.list(HOUSEHOLD)
            page = runtime.journal.page(thread["id"], HOUSEHOLD)
            first, second = (turn["id"] for turn in page["turns"])
            # Hearing, choosing, answering and speaking: one receipt each, on its turn.
            with runtime.store.connect() as db:
                rows = db.execute(
                    "SELECT turn_id, billing FROM usage ORDER BY turn_id, billing").fetchall()
            assert [tuple(row) for row in rows] == [
                (turn, billing) for turn in (first, second)
                for billing in ("", *(["selection"] if chosen else []), "speech",
                                "transcription-estimate")
            ]

    asyncio.run(scenario())
