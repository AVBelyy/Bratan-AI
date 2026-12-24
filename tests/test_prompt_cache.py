import asyncio
import json
import sqlite3
from contextlib import closing
from unittest.mock import AsyncMock, patch

import pytest
from bratan_ai import prompt_cache
from bratan_ai.assistant import HomeTools, reply
from bratan_ai.model_registry import model_registry
from bratan_ai.prompt_cache import CacheKeeper, renewal_body
from bratan_ai.provider import OpenAIProvider
from bratan_ai.store import SpendingTab, Store, charged_to
from test_consent import Home

USAGE = {"input_tokens": 3000, "output_tokens": 5,
         "input_tokens_details": {"cached_tokens": 2900, "cache_write_tokens": 0}}


def marked(item):
    return isinstance(item.get("content"), list) and any(
        "prompt_cache_breakpoint" in part for part in item["content"])


def test_renewal_repeats_the_cached_prefix_and_asks_for_almost_nothing():
    prefix = [{"role": "system", "content": "rules"},
              {"role": "developer", "content": [{"type": "input_text", "text": "catalog",
                                                 "prompt_cache_breakpoint": {"mode": "explicit"}}]}]
    body = {"model": "m", "input": [*prefix, {"role": "user", "content": "private question"}],
            "tools": [{"name": "t"}], "tool_choice": "auto", "max_output_tokens": 800,
            "prompt_cache_key": "k", "prompt_cache_options": {"mode": "explicit"},
            "reasoning": {"effort": "low"}, "stream": True}
    renewal = renewal_body(body)
    assert renewal["input"] == [*prefix, {"role": "user", "content": "."}]
    assert "private question" not in json.dumps(renewal)
    assert renewal["tool_choice"] == "auto" and renewal["max_output_tokens"] == 16
    same = ("model", "tools", "prompt_cache_key", "prompt_cache_options", "reasoning", "stream")
    assert {key: renewal[key] for key in same} == {key: body[key] for key in same}
    implicit = {key: value for key, value in body.items() if key != "prompt_cache_options"}
    assert renewal_body(implicit) is None


def test_the_default_keeps_nothing_beyond_openais_own_expiry():
    keeper = CacheKeeper(None, lambda: 30)
    keeper.body, keeper.requested, keeper.used = {}, 1000.0, 1000.0
    assert keeper.due(1001.0) is None
    keeper.minutes = lambda: 120
    assert keeper.due(1001.0) == 1000.0 + 25 * 60
    keeper.used = 1000.0 + 95 * 60  # a renewal at 95 minutes keeps it until 125
    assert keeper.due(keeper.used) is None
    keeper.used = 1000.0
    assert keeper.due(1000.0 + 31 * 60) is None  # never renew an expired cache


def test_renewals_follow_the_last_agent_request_and_charge_no_conversation(tmp_path):
    store = Store(tmp_path)
    store.save_settings(prompt_cache_minutes=60)
    agent, renewals = [], []

    def events(key, body):
        (renewals if body["max_output_tokens"] == 16 else agent).append(body)
        yield {"type": "response.completed", "response": {"usage": USAGE, "output": [
            {"type": "message", "role": "assistant",
             "content": [{"type": "output_text", "text": "Hi."}]}]}}

    async def scenario():
        tools = HomeTools(Home(), store, "reader")
        provider = OpenAIProvider(store)
        # One minute here lasts 0.05 s: OpenAI keeps the cache 1.5 s, renewed 0.25 s early,
        # and the setting asks for 3 s: two renewals.
        with (patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
              patch.object(provider, "_events", events),
              patch.multiple(prompt_cache, CACHE_SECONDS=1.5, MARGIN_SECONDS=0.25,
                             CHECK_SECONDS=0.02),
              patch.object(provider.cache, "minutes", lambda: 3 / 60)):
            async with charged_to(SpendingTab("thread-1", 7)):
                async for _ in reply(provider, tools, [{"role": "user", "content": "Hello"}]):
                    pass
            await asyncio.sleep(3.5)
            assert provider.cache.task.done()

    asyncio.run(scenario())
    assert agent and len(renewals) == 2
    prefix = agent[-1]["input"][:next(i for i, item in enumerate(agent[-1]["input"])
                                      if marked(item)) + 1]
    assert all(body["input"][:-1] == prefix for body in renewals)
    with closing(sqlite3.connect(store.path)) as db, db:
        rows = db.execute("SELECT thread_id, turn_id, settled FROM usage ORDER BY id").fetchall()
    assert rows[0][:2] == ("thread-1", 7)
    assert rows[-len(renewals):] == [(None, None, 1)] * len(renewals)


def test_the_text_llm_card_offers_the_setting():
    fields = model_registry()["routes"]["llm"]["adapters"]["openai"]["fields"]
    setting = next(field for field in fields if field["key"] == "prompt_cache_minutes")
    assert (setting["min"], setting["max"], setting["kind"]) == (30, 720, "number")


@pytest.mark.parametrize("failure", [RuntimeError("provider down"), asyncio.CancelledError()])
def test_a_failed_renewal_is_tried_again_and_a_cancelled_one_ends(monkeypatch, caplog, failure):
    monkeypatch.setattr(prompt_cache, "RETRY_SECONDS", 0)
    keeper = CacheKeeper(None, lambda: 60)
    keeper.body = {}
    due = iter([0.0, 0.0, None])
    keeper.due = lambda now: next(due)
    keeper.renew = AsyncMock(side_effect=[failure, None])
    if isinstance(failure, asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(keeper.run())
        assert keeper.renew.await_count == 1
    else:
        asyncio.run(keeper.run())
        assert keeper.renew.await_count == 2
        assert "prompt cache renewal failed: provider down" in caplog.text
