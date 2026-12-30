"""Upgrade old knowledge without losing memory or device references."""

import asyncio
import json
import sqlite3
from contextlib import closing

import pytest
from bratan_ai.assistant import HomeTools, reply, turn_context
from bratan_ai.context import entity_handle
from bratan_ai.errors import AppError
from bratan_ai.journal import HOUSEHOLD, Journal
from bratan_ai.knowledge import Knowledge
from bratan_ai.provider import ModelResult
from bratan_ai.store import Store
from bratan_ai.tools import tool_definitions
from test_agent_context import Home


def test_upgrade_migrates_aliases_once_and_retires_skill_context(tmp_path):
    # A database from a release with separate alias and skill tables and no schema version.
    with closing(sqlite3.connect(tmp_path / "bratan.sqlite3")) as db, db:
        db.executescript("""
            CREATE TABLE alias (name TEXT PRIMARY KEY, label TEXT, identity TEXT);
            CREATE TABLE skill (name TEXT PRIMARY KEY, description TEXT, markdown TEXT,
                enabled INTEGER, updated TEXT);
            CREATE TABLE thread_knowledge (thread_id TEXT, actor TEXT, kind TEXT,
                reference TEXT, touched TEXT);
            INSERT INTO skill VALUES ('legacy', 'Old procedure', 'Legacy instructions', 1, '');
        """)
        db.execute("INSERT INTO alias VALUES (?,?,?)", ("room reading", "Room reading", "fixture"))
    store, home = Store(tmp_path), Home()
    Journal(store)
    knowledge = Knowledge(store)
    migrated = knowledge.view("reader")["memories"]
    assert len(migrated) == 1 and migrated[0]["entity_ref"] == "fixture"
    assert "Room reading" in migrated[0]["body"]
    assert "skills" not in knowledge.view("reader")
    assert "Legacy instructions" not in json.dumps(knowledge.for_turn("anything", HOUSEHOLD))
    assert len(Knowledge(Store(tmp_path)).view(HOUSEHOLD)["memories"]) == 1

    async def read_from_another_channel():
        tools = HomeTools(home, store, HOUSEHOLD, knowledge=knowledge)
        for arguments in ({"reference": migrated[0]["id"]}, {"reference": None}):
            result = await tools.run("read_knowledge", arguments)
            memory = result["items"][0] if "items" in result else result
            assert memory["entity_handle"] == entity_handle(home.item)
            assert "entity_ref" not in memory

    asyncio.run(read_from_another_channel())
    knowledge.update(migrated[0]["id"], "another-user", "edit", "Our preferred room reading.")
    assert knowledge.read(HOUSEHOLD, migrated[0]["id"])["entity_ref"] == "fixture"
    knowledge.update(migrated[0]["id"], HOUSEHOLD, "forget")
    assert Knowledge(Store(tmp_path)).view("reader")["memories"] == []
    with store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM skill").fetchone()[0] == 1


@pytest.mark.parametrize("actor", ["text-user", "live-user", HOUSEHOLD])
def test_every_agent_receives_legacy_and_new_memories_without_private_threads(tmp_path, actor):
    store, home = Store(tmp_path), Home()
    journal, knowledge = Journal(store), Knowledge(store)
    memory = knowledge.save("Use the room sensor for air temperature.", "old-user", "requested")
    knowledge.save("Unapproved entry", "old-user", "imported", approved=False)
    private_thread = journal.create("old-user")["id"]
    turn, _ = journal.start(private_thread, "old-user", "text", "Private conversation", "old")
    journal.finish(turn, "Private answer", completed=True)

    class InspectProvider:
        async def stream(self, items, allowed, **kwargs):
            contexts = [
                item["content"] if isinstance(item["content"], str)
                else "".join(part["text"] for part in item["content"])
                for item in items if item.get("role") == "developer"
            ]
            memories = next(
                text for text in contexts if text.startswith("Approved shared memories")
            )
            assert memory in memories and "Use the room sensor" in memories
            assert "Unapproved entry" not in memories and "skills" not in memories
            assert "Private conversation" not in json.dumps(items)
            yield "Shared memory is available."
            yield ModelResult([])

    async def scenario():
        tools = HomeTools(home, store, actor, knowledge=knowledge)
        async for _ in reply(
            InspectProvider(), tools, [{"role": "user", "content": "Which sensor?"}]
        ):
            pass
        saved = await tools.run("propose_memory", {"text": "Prefer concise sensor readings."})
        reopened = Knowledge(Store(tmp_path))
        assert reopened.read("different-channel", saved["memory_id"])["text"].startswith("Prefer")
        with pytest.raises(AppError) as failure:
            reopened.for_turn("anything", actor, private_thread)
        assert "unavailable" in str(failure.value).lower()

    asyncio.run(scenario())


@pytest.mark.parametrize(("updates", "text", "answer", "left"), [
    (None, "Three", {}, {"One", "Two", "Three"}),
    ("", "Three", {}, {"One", "Two", "Three"}),  # As some models write null.
    ("One", "One, but later", {"replaced": "One"}, {"One, but later", "Two"}),
    ("One", "Two", "already saved", {"One", "Two"}),
    ("One", " ", "between 1 and 2,000", {"One", "Two"}),
    ("Not approved", "Three", "This memory was deleted", {"One", "Two"}),
    ("unknown", "Three", "This memory was deleted", {"One", "Two"}),
])
def test_the_agent_adds_a_memory_or_writes_one_anew(tmp_path, updates, text, answer, left):
    knowledge = Knowledge(Store(tmp_path))
    ids = {body: knowledge.save(body, "another-user", "requested") for body in ("One", "Two")}
    ids["Not approved"] = knowledge.save("Not approved", "reader", "imported", approved=False)
    tools = HomeTools(Home(), knowledge.store, "reader", knowledge=knowledge)
    call = tools.run("propose_memory", {"updates": ids.get(updates, updates), "text": text})
    if isinstance(answer, str):
        with pytest.raises(AppError, match=answer):
            asyncio.run(call)
        assert "propose_memory" in tools.allowed()  # What the error advises can be done at once.
    else:
        saved = asyncio.run(call)
        told = {row["id"]: row["text"] for row in knowledge.read("reader")["items"]}
        assert told[saved["memory_id"]] == text
        assert saved == {"status": "saved", "memory_id": ids.get(updates, saved["memory_id"]),
                         **answer}
    assert {row["text"] for row in knowledge.read("reader")["items"]} == left


def test_memory_tool_has_no_skill_selector():
    read = next(tool for tool in tool_definitions() if tool["name"] == "read_knowledge")
    assert set(read["input"]["properties"]) == {"reference", "offset"}


@pytest.mark.parametrize(("act", "refusal"), [
    (lambda known, memory: known.save(" ", "reader", "requested"), "between 1 and 2,000"),
    (lambda known, memory: known.save("Key sk-" + "x" * 20, "reader", "requested"), "secrets page"),
    (lambda known, memory: known.save("Fine", "reader", "requested", entity_ref="x" * 256),
     "Invalid entity reference"),
    (lambda known, memory: known.update("unknown", "reader", "forget"), "This memory was deleted"),
    (lambda known, memory: known.update(memory, "reader", "edit", "Another"), "already saved"),
    (lambda known, memory: known.update(memory, "reader", "archive"), "Choose an action"),
    (lambda known, memory: known.read("reader", offset=-1), "nonnegative"),
    (lambda known, memory: known.read("reader", "x" * 101), "saved knowledge reference"),
    (lambda known, memory: known.read("reader", thread_id="unknown"), "conversation"),
])
def test_what_cannot_be_remembered_or_read_says_why(tmp_path, act, refusal):
    store = Store(tmp_path)
    Journal(store)
    knowledge = Knowledge(store)
    memory = knowledge.save("One", "reader", "requested")
    knowledge.save("Another", "reader", "requested")
    with pytest.raises(AppError, match=refusal):
        act(knowledge, memory)
    assert {row["body"] for row in knowledge.view("reader")["memories"]} == {"One", "Another"}


def test_an_imported_memory_is_read_once_approved(tmp_path):
    knowledge = Knowledge(Store(tmp_path))
    memory = knowledge.save("Imported", "reader", "imported", approved=False)
    assert knowledge.read("reader")["items"] == []
    knowledge.update(memory, "reader", "approve")
    assert [item["text"] for item in knowledge.read("reader")["items"]] == ["Imported"]


@pytest.mark.parametrize(("act", "refusal"), [
    (lambda k, _: k.save(" ", "reader", "requested"), "between 1 and 2,000"),
    (lambda k, _: k.save("sk-" + "x" * 40, "reader", "requested"), "separate secrets page"),
    (lambda k, _: k.save("One", "reader", "requested", entity_ref=7), "Invalid entity reference"),
    (lambda k, _: k.update("gone", "reader", "edit", "Two"), "This memory was deleted"),
    (lambda k, memory: k.update(memory, "reader", "edit", "Two"), "already saved"),
    (lambda k, memory: k.update(memory, "reader", "polish"), "Choose an action"),
    (lambda k, _: k.read("reader", offset=-1), "nonnegative memory offset"),
    (lambda k, _: k.read("reader", "x" * 101), "saved knowledge reference")])
def test_a_memory_that_cannot_be_kept_or_found_is_refused(tmp_path, act, refusal):
    knowledge = Knowledge(Store(tmp_path))
    memory = knowledge.save("One", "reader", "requested")
    knowledge.save("Two", "reader", "requested")
    with pytest.raises(AppError, match=refusal):
        act(knowledge, memory)
    assert len(knowledge.view("reader")["memories"]) == 2


def test_an_approved_memory_is_told_in_the_readers_own_conversation(tmp_path):
    store = Store(tmp_path)
    knowledge, thread = Knowledge(store), Journal(store).create("reader")["id"]
    memory = knowledge.save("One", "other", "imported", approved=False)
    assert not knowledge.read("reader", thread_id=thread)["items"]
    knowledge.update(memory, "reader", "approve")
    assert [item["text"] for item in knowledge.read("reader", thread_id=thread)["items"]] == ["One"]
    with pytest.raises(AppError):
        knowledge.read("other", thread_id=thread)


def test_a_memory_about_a_device_reaches_the_model_with_its_handle(tmp_path):
    async def scenario():
        home, knowledge = Home(), Knowledge(Store(tmp_path))
        device, *_ = await home.catalog()
        knowledge.save("Needs a minute", "reader", "requested", entity_ref=device.identity)
        tools = HomeTools(home, knowledge.store, "reader", knowledge=knowledge)
        context = await turn_context(object(), tools, [{"role": "user", "content": "Hi"}])
        return json.dumps(context), entity_handle(device)

    context, handle = asyncio.run(scenario())
    assert "Needs a minute" in context and f'\\"entity_handle\\": \\"{handle}\\"' in context
