import asyncio
import json
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from bratan_ai.assistant import HomeTools, entity_handle, reply
from bratan_ai.context import catalog_context
from bratan_ai.controls import capabilities
from bratan_ai.discovery import DiscoveryProfile, dashboard_entities
from bratan_ai.entities import Entity, entity_from_state
from bratan_ai.errors import AppError
from bratan_ai.home import HomeBase
from bratan_ai.journal import Journal
from bratan_ai.knowledge import Knowledge
from bratan_ai.provider import ModelResult
from bratan_ai.store import Store


def lamp(suffix="desk", name="Desk lamp", **fields):
    return Entity(
        ".".join(("light", "example_" + suffix)),
        suffix,
        name,
        "off",
        area="Study",
        area_id="study",
        actions=(("on", "turn_on"), ("off", "turn_off"), ("brightness", "turn_on")),
        **fields,
    )


class Home(HomeBase):
    def __init__(self, *entities):
        self.entities = list(entities)
        self.change = AsyncMock(side_effect=lambda changes, _: [
            {"outcome": "verified", "state": "on"} for _ in changes])
        self.read = AsyncMock(
            side_effect=lambda e: next(x for x in self.entities if x.identity == e.identity)
        )

    async def catalog(self):
        return self.entities

    async def discovery_profile(self):
        return DiscoveryProfile(self.entities)


def plan(entity, action="turn_on", value=None):
    return {
        "changes": [
            {
                "targets": [entity_handle(entity)] if entity else None,
                "action": action,
                "value": value,
            }
        ]
    }


def test_dashboard_references_include_controls_and_graphs():
    config = {
        "views": [
            {
                "path": "rooms",
                "sections": [
                    {
                        "cards": [
                            {
                                "type": "tile",
                                "entity": "light.example_a",
                                "visibility": [{"entity": "binary_sensor.example_b"}],
                            },
                            {
                                "type": "history-graph",
                                "entities": ["sensor.example_a", {"entity": "sensor.example_b"}],
                            },
                            {
                                "type": "conditional",
                                "conditions": [{"entity": "switch.example_hidden"}],
                                "card": {
                                    "type": "picture-entity",
                                    "camera_entity": "camera.example_a",
                                },
                            },
                        ]
                    }
                ],
            }
        ]
    }
    assert set(dashboard_entities(config, "main")) == {
        "light.example_a",
        "sensor.example_a",
        "sensor.example_b",
        "camera.example_a",
    }


def test_trace_is_durable_and_scoped(tmp_path):
    from bratan_ai.errors import AppError
    from bratan_ai.journal import Journal

    database = Store(tmp_path)
    journal = Journal(database)
    thread_id = journal.create("person")["id"]
    turn, _ = journal.start(thread_id, "person", "text", "fixture request", "idempotency-key")
    journal.append_trace(turn, {"label": "Provider request", "data": {"model": "fixture"}})
    journal.finish(turn, "fixture response", completed=True)

    reopened = Journal(Store(tmp_path))
    assert reopened.page(thread_id, "person")["turns"][0]["debug_events"] == 1
    assert reopened.trace(thread_id, turn, "person")[0]["label"] == "Provider request"
    with pytest.raises(AppError):
        reopened.trace(thread_id, turn, "other")


def test_repeated_parts_of_debug_frames_are_stored_once_and_expire(tmp_path):
    import sqlite3
    from contextlib import closing
    from datetime import UTC, datetime, timedelta

    from bratan_ai.journal import Journal
    from bratan_ai.options import period as retention_period

    store = Store(tmp_path)
    journal = Journal(store)
    thread_id = journal.create("person")["id"]
    catalog = "Home catalog data: " + json.dumps([[f"entity_{n}", f"Lamp {n}"] for n in range(200)])
    tools = [{"name": "analyze_history", "description": "x" * 4000}, {"name": "read_home"}]

    def request(user):
        return {"label": "OpenAI Responses request", "data": {
            "tools": tools, "input": [{"role": "developer", "content": catalog},
                                      {"role": "user", "content": user}]}}

    turns = []
    for text in ("first", "second"):
        turn, _ = journal.start(thread_id, "person", "voice", text, text)
        journal.append_trace(turn, request(text))
        journal.finish(turn, "reply", completed=True)
        turns.append(turn)
    # Debug frames are kept for every saved turn and read back exactly.
    assert [journal.trace(thread_id, turn, "person")[0]["data"] for turn in turns] == [
        request("first")["data"], request("second")["data"]]
    with store.connect() as db:
        stored = sum(len(row[0]) for row in db.execute("SELECT payload FROM trace_event"))
        blobs = db.execute("SELECT COUNT(*), SUM(length(payload)) FROM trace_blob").fetchone()
    # The catalog and the long tool are stored once each: two frames take the room of one.
    assert blobs[0] == 2 and stored + blobs[1] < 1.2 * len(json.dumps(request("first")))

    # Frames past the retention expire with the parts only they used; the turns remain.
    with store.connect() as db:
        db.execute("UPDATE trace_event SET created=? WHERE turn_id=?",
                   ((datetime.now(UTC) - timedelta(days=40)).isoformat(), turns[0]))
    assert journal.prune_traces(retention_period("30d")) == (1, 0)
    assert journal.trace(thread_id, turns[0], "person") == []
    assert journal.trace(thread_id, turns[1], "person")[0]["data"] == request("second")["data"]
    with store.connect() as db:
        db.execute("UPDATE trace_event SET created=?", ("2000-01-01T00:00:00+00:00",))
        db.execute("UPDATE trace_blob SET used=?", ("2000-01-01T00:00:00+00:00",))
    assert journal.prune_traces(retention_period("12h")) == (1, 2)
    assert [turn["user_text"] for turn in journal.page(thread_id, "person")["turns"]] == [
        "first", "second"]
    for wrong in ("", "0d", "30", "2w", "-1d"):
        with pytest.raises(ValueError):
            retention_period(wrong)
    assert retention_period("30D") == timedelta(days=30)

    # Frames saved before this format are repacked once by the migration.
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    with closing(sqlite3.connect(legacy / "bratan.sqlite3")) as db, db:
        db.execute("""CREATE TABLE thread (id TEXT PRIMARY KEY, owner TEXT NOT NULL,
            title TEXT NOT NULL, created TEXT NOT NULL, updated TEXT NOT NULL,
            archived INTEGER NOT NULL DEFAULT 0)""")
        db.execute("""CREATE TABLE turn (id INTEGER PRIMARY KEY, thread_id TEXT NOT NULL,
            channel TEXT NOT NULL, user_text TEXT NOT NULL, response TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL, request_id TEXT, created TEXT NOT NULL)""")
        db.execute("""CREATE TABLE trace_event (id INTEGER PRIMARY KEY, turn_id INTEGER NOT NULL,
            created TEXT NOT NULL, payload TEXT NOT NULL)""")
        db.execute("INSERT INTO thread VALUES ('t1', 'person', 'Old', 'x', 'x', 0)")
        db.execute(
            "INSERT INTO turn VALUES (1, 't1', 'text', 'old', 'reply', 'complete', 'r', 'x')")
        db.execute("INSERT INTO trace_event VALUES (1, 1, ?, ?)",
                   (datetime.now(UTC).isoformat(), json.dumps(request("old"))))
    upgraded = Journal(Store(legacy))
    assert upgraded.trace("t1", 1, "person")[0]["data"] == request("old")["data"]
    with closing(sqlite3.connect(legacy / "bratan.sqlite3")) as db, db:
        assert len(db.execute("SELECT payload FROM trace_event").fetchone()[0]) < 1000


def test_pending_home_action_survives_a_restart(tmp_path):
    from bratan_ai.journal import Journal

    store = Store(tmp_path)
    journal = Journal(store)
    owner = "fixture"
    thread = journal.create(owner)["id"]
    first, _ = journal.start(thread, owner, "text", "raise the shades", "command")
    action = {"domain": "cover", "target": "open", "request": "raise the shades"}
    journal.finish(first, "Which room?", completed=True, clarification=(owner, action))
    reopened = Journal(Store(tmp_path))
    second, context = reopened.start(thread, owner, "live", "study", "clarification")
    assert context[0] == {"role": "user", "content": "raise the shades"}
    assert reopened.pending_home_clarification(second, owner) == action
    assert reopened.pending_home_clarification(second, "other") is None
    reopened.finish(second, "Done.", completed=True)
    third, _ = reopened.start(thread, owner, "text", "thanks", "next")
    assert reopened.pending_home_clarification(third, owner) is None


def test_catalog_has_all_small_home_entities_and_no_live_values(tmp_path):
    store = Store(tmp_path)
    desk, ceiling = lamp(), lamp("ceiling", "Ceiling light")
    desk = replace(desk, aliases=("Reading light",))
    store.save_default_target("light", ceiling.identity)
    data = catalog_context([desk, ceiling], store)
    assert data["complete"] and data["included"] == data["total"] == 2
    assert set(row[0] for row in data["entities"]) == {entity_handle(desk), entity_handle(ceiling)}
    assert "Reading light" in json.dumps(data)
    assert data["defaults"] == {"light": entity_handle(ceiling)}
    assert '"off"' not in json.dumps(data)
    small = catalog_context([desk, ceiling], store, budget=1)
    assert not small["complete"] and small["total"] == 2 and small["continuation"]


def test_specific_lamp_never_expands_to_room_and_power_preserves_brightness(tmp_path):
    async def scenario():
        desk, ceiling = lamp(), lamp("ceiling", "Ceiling light")
        home, store = Home(desk, ceiling), Store(tmp_path)
        tools = HomeTools(
            home, store, "reader", request_text="Включи только настольную лампу"
        )
        result = await tools.run("control_home", plan(desk))
        assert len(result["applied"]) == 1
        home.change.assert_awaited_once()
        assert home.change.await_args.args[0] == [(desk, "on")]
        assert "control_home" not in tools.allowed()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "action,value,desired",
    [
        ("brightness", 40, {"action": "brightness", "value": 40}),
        ("turn_off", None, "off"),
    ],
)
def test_control_uses_only_the_requested_property(tmp_path, action, value, desired):
    async def scenario():
        item = lamp()
        home = Home(item)
        await HomeTools(home, Store(tmp_path), "reader").run(
            "control_home", plan(item, action, value)
        )
        assert home.change.await_args.args[0] == [(item, desired)]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "changes",
    [
        [{"targets": ["missing"], "action": "turn_on", "value": None}],
        [{"targets": [], "action": "turn_on", "value": None}],
        [{"targets": ["ENTITY"], "action": "brightness", "value": 101}],
        [{"targets": ["ENTITY"], "action": "turn_on", "value": 100}],
        [{"targets": ["ENTITY", "ENTITY"], "action": "turn_on", "value": None}],
    ],
)
def test_invalid_plans_never_dispatch(tmp_path, changes):
    async def scenario():
        item, store = lamp(), Store(tmp_path)
        text = json.dumps(changes).replace("ENTITY", entity_handle(item))
        home = Home(item)
        with pytest.raises(AppError):
            await HomeTools(home, store, "reader").run(
                "control_home", {"changes": json.loads(text)}
            )
        home.change.assert_not_awaited()

    asyncio.run(scenario())


def test_all_changes_are_validated_before_any_write(tmp_path):
    async def scenario():
        item = lamp()
        home = Home(item)
        changes = plan(item)["changes"] + [
            {"targets": ["missing"], "action": "turn_off", "value": None}
        ]
        with pytest.raises(AppError):
            await HomeTools(home, Store(tmp_path), "reader").run(
                "control_home", {"changes": changes}
            )
        home.change.assert_not_awaited()

    asyncio.run(scenario())


def test_pending_plan_requires_model_resolution_and_never_runs_for_new_question(tmp_path):
    async def scenario():
        item, store = lamp(), Store(tmp_path)
        home = Home(item)
        first = HomeTools(home, store, "reader", request_text="Включи лампу")
        result = await first.run("control_home", plan(None))
        assert result["status"] == "needs_target" and first.clarification
        home.change.assert_not_awaited()

        class Model:
            async def stream(self, context, allowed, **kwargs):
                assert "pending_home_action" in json.dumps(context)
                # The pending plan belongs to this turn, so it follows the cached prefix.
                cached = max(index for index, item in enumerate(context)
                             if "prompt_cache_breakpoint" in json.dumps(item))
                pending = next(index for index, item in enumerate(context)
                               if "pending_home_action" in json.dumps(item))
                assert pending > cached
                yield "There are two lamps."
                yield ModelResult([])

        follow = HomeTools(home, store, "reader", request_text="How many lamps are there?")
        follow.pending_clarification = first.clarification
        events = [e async for e in reply(Model(), follow, [])]
        assert events[-1] == ("delta", "There are two lamps.")
        home.change.assert_not_awaited()

    asyncio.run(scenario())


def test_confirm_rechecks_permissions_and_freezes_group_targets(tmp_path):
    from bratan_ai.assistant import change_batch

    async def scenario():
        desk = lamp()
        group = lamp("group", "Room lights", members=(desk.id,))
        home, store = Home(desk, group), Store(tmp_path)
        store.save_control_permission("light", "study", "confirm")
        tools = HomeTools(home, store, "reader")
        result = await tools.run("control_home", plan(group))
        assert result["status"] == "waiting_for_user_confirmation"
        home.change.assert_not_awaited()
        store.save_control_permission("light", "study", "block")
        with pytest.raises(AppError):
            await change_batch(home, store, tools.proposal.batch, confirmed=True)
        store.save_control_permission("light", "study", "allow")
        other = lamp("other")
        home.entities = [desk, other, replace(group, members=(other.id,))]
        await change_batch(home, store, tools.proposal.batch, confirmed=True)
        assert [entity.identity for entity, _ in home.change.await_args.args[0]] == [
            desk.identity]
        assert len(tools.proposal.batch) == 1

    asyncio.run(scenario())


def test_groups_obey_member_permissions_and_cannot_overlap(tmp_path):
    async def scenario():
        desk = lamp()
        child = replace(lamp("child"), area="Other", area_id="other")
        group = lamp("group", members=(desk.id, child.id))
        store, home = Store(tmp_path), Home(desk, child, group)
        store.save_control_permission("light", "other", "block")
        result = await HomeTools(home, store, "reader").run("control_home", plan(group))
        assert result["blocked"]
        store.save_control_permission("light", "other", "allow")
        changes = plan(group)["changes"] + plan(desk)["changes"]
        with pytest.raises(AppError, match="must not repeat or contradict each other"):
            await HomeTools(home, store, "reader").run("control_home", {"changes": changes})
        home.change.assert_not_awaited()

    asyncio.run(scenario())


def test_capabilities_follow_native_features_and_no_room_is_inferred_from_names():
    state = {
        "entity_id": "light.example",
        "state": "off",
        "attributes": {"supported_color_modes": ["brightness"]},
    }
    services = {"light": {"turn_on": {}, "turn_off": {}}}
    item = entity_from_state(state, {"id": "fixture"}, services=services)
    assert "brightness" in capabilities(item)
    state["attributes"]["supported_color_modes"] = ["onoff"]
    assert "brightness" not in capabilities(
        entity_from_state(state, {"id": "fixture"}, services=services)
    )
    select = Entity(
        "select.example",
        "select",
        "Study shade mode",
        "Off",
        options=("Off", "Blackout"),
        actions=(("select", "select_option"),),
    )
    profile = DiscoveryProfile([select, lamp()])
    assert profile.entities[0].area == ""
    assert next(row for row in profile.export() if row["category"] == "select")["actions"] == [
        "select"
    ]


def test_shared_memory_is_language_independent_but_threads_stay_scoped(tmp_path):
    store, owner = Store(tmp_path), "reader"
    journal = Journal(store)
    thread = journal.create(owner)["id"]
    knowledge = Knowledge(store)
    knowledge.save("We use the desk lamp for reading.", owner, "requested")
    knowledge.save("A fact from another user.", "other", "requested")
    knowledge.save("An unapproved fact.", owner, "imported", approved=False)
    first = knowledge.for_turn("Подготовь ко сну", owner, thread)
    assert len(first["memories"]) == 2
    assert set(first) == {"memories", "memories_total", "memories_complete"}
    assert knowledge.for_turn("anything else", owner, thread) == first
    assert Knowledge(Store(tmp_path)).for_turn("ладно", "household") == first
    with pytest.raises(AppError):
        knowledge.for_turn("hello", "other", thread)
