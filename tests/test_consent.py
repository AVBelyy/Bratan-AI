"""Exact-scope consent, policy races, camera links and durable follow-ups."""

import asyncio
import json
import time
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from bratan_ai.assistant import HomeTools, Proposal, capture_camera_frame
from bratan_ai.consent import (
    CAMERA,
    HERE,
    LATER,
    MEMORIES,
    NOTHING_PENDING,
    PENDING,
    POWER,
    TASK,
    ConsentEvaluator,
    ConsentGrant,
    instructions,
    is_said,
    plan_hash,
)
from bratan_ai.context import entity_handle
from bratan_ai.discovery import DiscoveryProfile
from bratan_ai.entities import Entity
from bratan_ai.errors import AppError
from bratan_ai.home import HomeBase
from bratan_ai.inventory import Inventory
from bratan_ai.journal import Journal
from bratan_ai.provider import DebugFrame, ModelResult
from bratan_ai.store import Store


def verdicts(data, approved=True, quote=None) -> dict:
    """What record_consent gets: a verdict for each action, the same for all or by operation."""
    return {"actions": [{
        "asked": quote or data["current_user_message"], "target": None,
        "reason": "Synthetic decision.",
        "approved": approved if isinstance(approved, bool) else action["operation"] in approved,
    } for action in data["plan"]["actions"]]}


class Judge:
    def __init__(self, *, approved=True, quote=None, mutate=None, fail=False):
        self.approved, self.quote, self.mutate, self.fail = approved, quote, mutate, fail
        self.inputs = []

    async def stream(self, items, allowed, *, debug, definitions, system_prompt, forced):
        assert allowed == {forced} == {"record_consent"}
        assert len(items) == 1 and items[0]["role"] == "user"
        assert "CURRENT" in system_prompt
        data = json.loads(items[0]["content"])
        asked = definitions[0]["parameters"]["properties"]["actions"]
        assert asked["minItems"] == asked["maxItems"] == len(data["plan"]["actions"])
        self.inputs.append(data)
        if self.mutate:
            self.mutate()
        if self.fail:
            raise AppError("Provider unavailable.")
        yield ModelResult(
            [
                {
                    "type": "function_call",
                    "name": "record_consent",
                    "arguments": json.dumps(verdicts(data, self.approved, self.quote)),
                }
            ]
        )


class Home(HomeBase):
    def __init__(self):
        self.camera = Entity(
            "camera.example", "camera", "Example camera", "idle", camera_power="power"
        )
        self.power = Entity(
            "switch.example",
            "power",
            "Example power",
            "off",
            actions=(("on", "turn_on"), ("off", "turn_off")),
        )
        self.change = AsyncMock(side_effect=self._change)
        self.snapshot = AsyncMock(return_value=(b"fixture-image", "image/png"))

    async def catalog(self):
        return [self.camera, self.power]

    async def discovery_profile(self):
        return DiscoveryProfile(await self.catalog())

    async def _change(self, changes, allowed):
        [(_, target)] = changes
        assert allowed()
        self.power = replace(self.power, state=target)
        return [{"outcome": "verified", "state": target}]


def tools_for(tmp_path, judge, text="Show a new frame; I permit turning on the camera."):
    store, home = Store(tmp_path), Home()
    tools = HomeTools(home, store, "reader", request_text=text)
    tools.consent = ConsentEvaluator(judge, "reader", text)
    return tools, home, store


def test_grant_is_bound_to_actor_request_scope_expiry_and_single_use():
    plan = {"actions": [{"operation": "home_control", "target": "on"}]}

    def grant():
        return ConsentGrant(
            "reader", "request", plan_hash(plan), ["yes"], "ok", time.monotonic() + 90, "grant"
        )

    for actor, request, candidate in [
        ("other", "request", plan),
        ("reader", "other", plan),
        ("reader", "request", {"actions": []}),
    ]:
        with pytest.raises(AppError):
            grant().consume(actor, request, candidate)
    token = grant()
    assert token.consume("reader", "request", plan)["single_use"]
    with pytest.raises(AppError):
        token.consume("reader", "request", plan)
    token = grant()
    token.expires = 0
    with pytest.raises(AppError):
        token.consume("reader", "request", plan)


@pytest.mark.parametrize(
    "options", [{"approved": False}, {"quote": "quote from old history"}, {"fail": True}]
)
def test_failed_or_unsupported_consent_keeps_review_without_side_effects(tmp_path, options):
    async def scenario():
        tools, home, _ = tools_for(tmp_path, Judge(**options))
        result = await tools.run("request_camera", {"handle": entity_handle(home.camera)})
        assert result["status"] == "waiting_for_user_confirmation"
        assert tools.proposal is not None
        home.change.assert_not_awaited()
        home.snapshot.assert_not_awaited()

    asyncio.run(scenario())


def test_bound_template_camera_accepts_independent_consent_and_saves_evidence(tmp_path):
    async def scenario():
        judge = Judge()
        tools, home, store = tools_for(tmp_path, judge)
        journal = Journal(store)
        tools.journal = journal
        tools.thread_id = journal.create("reader")["id"]
        tools.turn_id, _ = journal.start(
            tools.thread_id, "reader", "text", tools.request_text, "one"
        )
        result = await tools.run("request_camera", {"handle": entity_handle(home.camera)})
        assert result["outcome"] == "captured" and tools.proposal is None
        assert result["authorization"]["quotes"] == [tools.request_text]
        assert len(judge.inputs[0]["plan"]["actions"]) == 2
        home.change.assert_awaited_once()
        home.snapshot.assert_awaited_once()
        assert len(tools.attachments) == 1
        journal.finish(
            tools.turn_id, "Frame described.", completed=True, observations=tools.observations
        )
        reopened = Journal(Store(tmp_path))
        page = reopened.page(tools.thread_id, "reader")
        assert page["reviews"][0]["status"] == "captured"
        context = reopened.start(
            tools.thread_id, "reader", "text", "What about that frame?", "two"
        )[1]
        assert "input_image" in json.dumps(context)
        with pytest.raises(AppError):
            reopened.claim_review(page["reviews"][0]["id"], "reader", True)

    asyncio.run(scenario())


@pytest.mark.parametrize("outcome", ["sent", "unknown", "blocked"])
def test_a_frame_shows_what_the_cameras_switch_has_not_confirmed_yet(tmp_path, outcome):
    async def scenario():
        tools, home, _ = tools_for(tmp_path, Judge())
        home.change = AsyncMock(return_value=[{"outcome": outcome, "state": "off"}])
        asked = tools.run("request_camera", {"handle": entity_handle(home.camera)})
        if outcome == "sent":
            assert (await asked)["outcome"] == "captured"
        else:
            with pytest.raises(AppError, match="could not verify that the camera turned on"):
                await asked
        assert home.snapshot.await_count == (outcome == "sent")

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["confirm", "block"])
def test_manual_only_and_blocked_camera_policies_cannot_be_overridden(tmp_path, mode):
    async def scenario():
        judge = Judge()
        tools, home, store = tools_for(tmp_path, judge)
        store.save_control_permission("camera", "", mode)
        if mode == "block":
            with pytest.raises(AppError):
                await tools.run("request_camera", {"handle": entity_handle(home.camera)})
        else:
            assert (await tools.run("request_camera", {"handle": entity_handle(home.camera)}))[
                "status"
            ] == "waiting_for_user_confirmation"
        assert judge.inputs == []
        home.change.assert_not_awaited()

    asyncio.run(scenario())


def test_room_exceptions_never_weaken_a_camera_without_a_room(tmp_path):
    async def scenario():
        judge = Judge()
        tools, home, store = tools_for(tmp_path, judge)
        store.save_control_permission("camera", "", "block")
        store.save_control_permission("camera", "kitchen", "confirm")
        with pytest.raises(AppError):
            await tools.run("request_camera", {"handle": entity_handle(home.camera)})
        assert judge.inputs == []
        home.snapshot.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("rules", "area", "expected"),
    [
        ({("camera", ""): "block", ("camera", "kitchen"): "confirm"}, "", "block"),
        ({("camera", ""): "block", ("camera", "kitchen"): "confirm"}, "kitchen", "confirm"),
        ({("camera", "kitchen"): "block"}, "", "block"),
        ({("light", ""): "allow", ("light", "study"): "consent"}, "", "consent"),
        ({("light", ""): "confirm", ("light", "study"): "consent"}, "", "confirm"),
        ({("light", "study"): "block"}, "hall", "allow"),
    ],
)
def test_one_permission_rule_for_devices_and_cameras(rules, area, expected):
    from bratan_ai.assistant import permission

    domain = next(iter(rules))[0]
    default = "consent" if domain == "camera" else "allow"
    assert permission(rules, domain, area, default) == expected


@pytest.mark.parametrize("change", ["block", "manual", "binding", "area"])
def test_policy_or_scope_change_while_judge_runs_prevents_dispatch(tmp_path, change):
    async def scenario():
        judge = Judge()
        tools, home, store = tools_for(tmp_path, judge)

        def mutate():
            if change in {"block", "manual"}:
                store.save_control_permission(
                    "switch", "", "block" if change == "block" else "confirm"
                )
            elif change == "binding":
                home.camera = replace(home.camera, camera_power="replacement")
            else:
                home.power = replace(home.power, area="Different room")

        judge.mutate = mutate
        with pytest.raises(AppError):
            await tools.run("request_camera", {"handle": entity_handle(home.camera)})
        home.change.assert_not_awaited()
        home.snapshot.assert_not_awaited()

    asyncio.run(scenario())


def test_control_plan_uses_same_consent_mechanism(tmp_path):
    async def scenario():
        tools, home, store = tools_for(tmp_path, Judge(), "Turn on Example power.")
        store.save_control_permission("switch", "", "consent")
        result = await tools.run(
            "control_home",
            {
                "changes": [
                    {"targets": [entity_handle(home.power)], "action": "turn_on", "value": None}
                ]
            },
        )
        assert result["outcome"] == "batch"
        assert result["changes"][0]["outcome"] == "verified"
        home.change.assert_awaited_once()

    asyncio.run(scenario())


def test_short_followup_is_bound_to_one_recent_pending_plan(tmp_path):
    async def scenario():
        judge = Judge()
        tools, home, store = tools_for(tmp_path, judge, "Yes, I approve.")
        journal = Journal(store)
        thread = journal.create("reader")["id"]
        turn, _ = journal.start(
            thread, "reader", "text", "Show a frame and enable the camera.", "one"
        )
        proposal = Proposal(
            home.camera,
            "camera",
            "reader",
            time.monotonic() + 90,
            camera=True,
            power=home.power,
            question="Show a frame.",
        )
        review = journal.add_review(proposal, turn)
        journal.finish(turn, "Please confirm.", completed=True)
        tools.turn_id, _ = journal.start(thread, "reader", "text", tools.request_text, "two")
        tools.journal, tools.thread_id = journal, thread
        tools.pending_review = journal.pending_review(thread, "reader")
        await tools.run("request_camera", {"handle": entity_handle(home.camera)})
        assert (
            judge.inputs[0]["pending"]["previous_user_request"]
            == "Show a frame and enable the camera."
        )
        assert journal.page(thread, "reader")["reviews"][0]["id"] == review["id"]
        with pytest.raises(AppError):
            journal.claim_review(review["id"], "reader", True)

    asyncio.run(scenario())


def test_unrelated_turn_or_expiry_invalidates_short_reply_context(tmp_path):
    store, home = Store(tmp_path), Home()
    journal = Journal(store)
    thread = journal.create("reader")["id"]
    turn, _ = journal.start(thread, "reader", "text", "Show a frame", "one")
    journal.add_review(
        Proposal(home.camera, "camera", "reader", time.monotonic() + 90, camera=True), turn
    )
    journal.finish(turn, "Confirm?", completed=True)
    assert journal.pending_review(thread, "reader")
    turn, _ = journal.start(thread, "reader", "text", "Different question", "two")
    journal.finish(turn, "Answer", completed=True)
    assert journal.pending_review(thread, "reader") is None


def test_inventory_binding_is_private_durable_validated_and_preserved_on_other_edits(tmp_path):
    store = Store(tmp_path)
    inventory = Inventory(store)
    inventory.update(
        [
            {"identity": "camera", "entity_id": "camera.example", "enabled": True},
            {"identity": "power", "entity_id": "switch.example", "enabled": True},
        ]
    )
    inventory.set_override("camera", {"camera_power": "power"})
    inventory.set_override("camera", {"note": "Example note"})
    assert Inventory(Store(tmp_path)).overrides()["camera"]["camera_power"] == "power"
    with pytest.raises(AppError):
        inventory.set_override("power", {"camera_power": "camera"})
    with pytest.raises(AppError):
        inventory.set_override("camera", {"camera_power": "missing"})


def test_power_on_is_not_included_when_already_enabled_and_binding_is_rechecked(tmp_path):
    async def scenario():
        judge = Judge()
        tools, home, store = tools_for(tmp_path, judge, "Show a new frame.")
        home.power = replace(home.power, state="on")
        await tools.run("request_camera", {"handle": entity_handle(home.camera)})
        assert len(judge.inputs[0]["plan"]["actions"]) == 1
        home.change.assert_not_awaited()
        home.power = replace(home.power, state="off")
        with pytest.raises(AppError):
            await capture_camera_frame(home, store, home.camera, None, message_approved=True)

    asyncio.run(scenario())


class RoutedModel(Judge):
    async def stream(self, items, allowed, **kwargs):
        if allowed == {"record_consent"}:
            async for event in super().stream(items, allowed, **kwargs):
                yield event
        elif "request_camera" not in allowed and not any(
            item.get("type") == "function_call_output" for item in items
        ):
            yield "No repeated changes."
            yield ModelResult([])
        elif any(item.get("type") == "function_call_output" for item in items):
            image_parts = [
                part
                for item in items
                if isinstance(item.get("content"), list)
                for part in item["content"]
                if part.get("type") == "input_image"
            ]
            if self.approved:
                assert len(image_parts) == 1
                assert any(
                    "New camera frame" in part.get("text", "")
                    for item in items
                    if isinstance(item.get("content"), list)
                    for part in item["content"]
                )
            yield "Synthetic frame described." if self.approved else "Please confirm the card."
            yield ModelResult([])
        else:
            yield ModelResult(
                [
                    {
                        "type": "function_call",
                        "name": "request_camera",
                        "call_id": "capture",
                        "arguments": json.dumps({"handle": entity_handle(Home().camera)}),
                    }
                ]
            )


@pytest.mark.parametrize("channel", ["text", "local_voice"])
def test_text_and_local_audio_transcript_use_same_checker_and_no_card(tmp_path, channel):
    from bratan_ai.web import create_app
    from test_app import HTTP

    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            model, home = RoutedModel(), Home()
            runtime.provider, runtime.home = model, home
            runtime.knowledge.save("The camera is the one in the hall.", "reader", "user")
            client = HTTP(app)
            _, raw = await client.post("/api/threads", {})
            thread = json.loads(raw)["id"]
            text = "Покажи свежий кадр. Разрешаю включить камеру."
            _, raw = await client.post(
                "/api/chat",
                {"thread_id": thread, "request_id": "one", "channel": channel, "text": text},
            )
            events = [json.loads(line) for line in raw.splitlines()]
            assert not {"review", "error"}.intersection(event["type"] for event in events)
            assert model.inputs[0]["current_user_message"] == text
            assert model.inputs[0]["memories"] == ["The camera is the one in the hall."]
            assert runtime.journal.page(thread, "local-demo-user")["turns"][0]["channel"] == channel
            home.snapshot.assert_awaited_once()

    asyncio.run(scenario())


@pytest.mark.parametrize("saved", [True, False])
def test_voice_spoken_yes_resumes_pending_camera_plan(tmp_path, saved):
    from types import SimpleNamespace

    from bratan_ai.voice import VoiceConversation
    from bratan_ai.web import create_app
    from starlette.websockets import WebSocketState
    from test_voice import spoken_turn

    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            model, home = RoutedModel(approved=False), Home()
            runtime.provider, runtime.home = model, home
            thread = runtime.journal.create("reader")["id"] if saved else None
            browser = SimpleNamespace(client_state=WebSocketState.CONNECTED, send_json=AsyncMock())
            session = VoiceConversation(browser, runtime, "reader", thread_id=thread)
            await spoken_turn(session, "Show a new frame.")
            home.snapshot.assert_not_awaited()
            assert (
                runtime.journal.pending_review(thread, "reader")
                if saved
                else session.pending_review_id
            )
            model.approved = True
            await spoken_turn(session, "Да, разрешаю.")
            assert model.inputs[-1]["pending"] is not None
            assert model.inputs[-1]["current_user_message"] == "Да, разрешаю."
            home.snapshot.assert_awaited_once()
            if not saved:
                assert session.pending_review_id is None
                assert runtime.journal.list("reader") == []
                assert any(
                    part.get("type") == "input_image"
                    for message in session.history_evidence
                    for part in message["content"]
                )

    asyncio.run(scenario())


def test_authorization_is_durable_before_dispatch_even_if_execution_is_interrupted(tmp_path):
    async def scenario():
        tools, home, store = tools_for(tmp_path, Judge())
        journal = Journal(store)
        tools.journal = journal
        tools.thread_id = journal.create("reader")["id"]
        tools.turn_id, _ = journal.start(
            tools.thread_id, "reader", "text", tools.request_text, "one"
        )

        async def interrupted(*args, **kwargs):
            page = journal.page(tools.thread_id, "reader")
            receipt = page["reviews"][0]
            assert receipt["status"] == "dispatching"
            assert receipt["result"]["authorization"]["quotes"] == [tools.request_text]
            raise asyncio.CancelledError()

        home.change = interrupted
        with pytest.raises(asyncio.CancelledError):
            await tools.run("request_camera", {"handle": entity_handle(home.camera)})
        reopened = Journal(Store(tmp_path))
        assert reopened.page(tools.thread_id, "reader")["reviews"][0]["result"]["authorization"]
        home.snapshot.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("change", [
    {"name": "another_tool"},
    {"arguments": {"actions": "yes"}}, {"arguments": {"actions": []}},
    {"arguments": {"actions": [{"approved": True}]}},
    {"arguments": {"actions": [{"asked": 1, "target": None, "reason": "", "approved": True}]}},
])
def test_a_malformed_decision_is_no_consent(change):
    class Odd(Judge):
        async def stream(self, *args, **options):
            async for result in super().stream(*args, **options):
                [call] = result.output
                changed = {**json.loads(call["arguments"]), **change.get("arguments", {})}
                yield DebugFrame("Provider request", {})
                yield ModelResult([{**call, **change, "arguments": json.dumps(changed)}])

    evaluator = ConsentEvaluator(Odd(), "reader", "Yes, do it.")
    grant, decision = asyncio.run(evaluator.evaluate({"actions": [{"operation": "test"}]}))
    assert grant is None and decision["reason"] == "Consent check unavailable."
    assert [trace["label"] for trace in evaluator.traces] == ["Consent check · Provider request"]


@pytest.mark.parametrize(("text", "checks"), [(" ", 0), ("Yes, do it.", 2)])
def test_silence_and_a_third_check_ask_no_model(text, checks):
    judge = Judge()
    evaluator = ConsentEvaluator(judge, "reader", text)
    evaluator.checks = checks
    assert asyncio.run(evaluator.evaluate({"actions": []}))[0] is None and judge.inputs == []


@pytest.mark.parametrize(("approved", "granted"), [
    (True, True), (False, False), ({"capture_frame"}, False),
])
def test_a_plan_needs_a_verdict_for_each_of_its_actions(approved, granted):
    plan = {"actions": [{"operation": "home_control"}, {"operation": "capture_frame"}]}
    evaluator = ConsentEvaluator(Judge(approved=approved), "reader", "Show a frame.")
    grant, decision = asyncio.run(evaluator.evaluate(plan))
    assert (grant is not None) == decision["approved"] == granted
    assert [item["approved"] for item in decision["actions"]] == [
        approved is True, approved is not False]
    assert not granted or grant.quotes == ["Show a frame."]


@pytest.mark.parametrize(("quote", "message", "said"), [
    ("через минуту", "Через минуту опиши кадр.", True),  # Its case may change,
    ("Когда-нибудь откроет дверь", "Когда кто-нибудь откроет дверь, скажи.", True),  # or a word go.
    ("打开门", "请打开门", True), ("открой дверь", "Дверь открой.", False),
    ("Open the door", "Open the window.", False), (" ", "Yes.", False), (None, "Yes.", False),
])
def test_what_is_quoted_must_be_the_users_words(quote, message, said):
    assert is_said(quote, message) == said


@pytest.mark.parametrize(("operations", "options", "told"), [
    (["home_control"], {}, [TASK, NOTHING_PENDING]),
    (["home_control"], {"speaker_room": "Study", "memories": ["A note."]},
     [TASK, HERE, MEMORIES, NOTHING_PENDING]),
    (["capture_frame"], {}, [TASK, LATER, CAMERA, NOTHING_PENDING]),
    (["home_control", "capture_frame"], {"pending": {"plan": {}}}, [TASK, CAMERA, POWER, PENDING]),
])
def test_the_checker_is_told_only_what_concerns_the_plan(operations, options, told):
    plan = {"later": LATER in told,
            "actions": [{"operation": operation} for operation in operations]}
    assert instructions(plan, **options) == "".join(told)
