"""Upgrade old knowledge without losing memory or device references."""

import asyncio
import json

import pytest
from bratan_ai.assistant import HomeTools, reply
from bratan_ai.context import entity_handle
from bratan_ai.errors import AppError
from bratan_ai.journal import HOUSEHOLD, Journal
from bratan_ai.knowledge import Knowledge
from bratan_ai.prompts import PREVIOUS_AGENT_PROMPT, TEXT_PROMPT
from bratan_ai.provider import ModelResult, tool_definitions
from bratan_ai.store import Store
from test_agent_context import Home


def test_upgrade_migrates_aliases_once_and_retires_skill_context(tmp_path):
    store, home = Store(tmp_path), Home()
    Journal(store)
    with store.connect() as db:
        db.executescript("""
            CREATE TABLE alias (name TEXT PRIMARY KEY, label TEXT, identity TEXT);
            CREATE TABLE skill (name TEXT PRIMARY KEY, description TEXT, markdown TEXT,
                enabled INTEGER, updated TEXT);
            CREATE TABLE thread_knowledge (thread_id TEXT, actor TEXT, kind TEXT,
                reference TEXT, touched TEXT);
            INSERT INTO skill VALUES ('legacy', 'Old procedure', 'Legacy instructions', 1, '');
        """)
        db.execute("INSERT INTO alias VALUES (?,?,?)", ("room reading", "Room reading", "fixture"))
    knowledge = Knowledge(store)
    migrated = knowledge.view("reader")["memories"]
    assert len(migrated) == 1 and migrated[0]["entity_ref"] == "fixture"
    assert "Room reading" in migrated[0]["body"]
    assert "skills" not in knowledge.view("reader")
    assert "Legacy instructions" not in json.dumps(knowledge.for_turn("anything", HOUSEHOLD))
    assert len(Knowledge(Store(tmp_path)).view(HOUSEHOLD)["memories"]) == 1

    async def read_from_another_channel():
        tools = HomeTools(home, store, HOUSEHOLD, False, knowledge=knowledge)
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
        async def stream(self, items, deep, allowed, **kwargs):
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
        tools = HomeTools(home, store, actor, False, knowledge=knowledge)
        async for _ in reply(
            InspectProvider(), tools, [{"role": "user", "content": "Which sensor?"}], False
        ):
            pass
        saved = await tools.run("propose_memory", {"text": "Prefer concise sensor readings."})
        reopened = Knowledge(Store(tmp_path))
        assert reopened.read("different-channel", saved["memory_id"])["text"].startswith("Prefer")
        with pytest.raises(AppError) as failure:
            reopened.for_turn("anything", actor, private_thread)
        assert "unavailable" in str(failure.value).lower()

    asyncio.run(scenario())


def test_default_prompt_upgrades_and_memory_tool_has_no_skill_selector(tmp_path):
    store = Store(tmp_path)
    with store.connect() as db:
        db.execute("UPDATE setting SET value=? WHERE name='text_prompt'", (PREVIOUS_AGENT_PROMPT,))
    assert Store(tmp_path).settings()["text_prompt"] == TEXT_PROMPT
    read = next(tool for tool in tool_definitions() if tool["name"] == "read_knowledge")
    assert set(read["input"]["properties"]) == {"reference", "offset"}
