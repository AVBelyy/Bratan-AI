"""Recorded extrema use long-term statistics and an explicitly requested period."""

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from bratan_ai.assistant import HomeTools, entity_handle, reply
from bratan_ai.discovery import DiscoveryProfile
from bratan_ai.errors import AppError
from bratan_ai.home import Entity, HomeAssistant
from bratan_ai.journal import Journal
from bratan_ai.knowledge import Knowledge
from bratan_ai.provider import ModelResult, tool_definitions
from bratan_ai.store import Store


def sensor():
    return Entity("sensor.example_temperature", "thermometer", "Room thermometer", "21", "°C")


def home_with_statistics(recorded=None, raw=None):
    home, item = HomeAssistant("fixture"), sensor()
    home.read = AsyncMock(return_value=item)
    metadata = [
        {
            "statistic_id": item.id,
            "display_unit_of_measurement": "°C",
            "mean_type": 1,
            "statistics_unit_of_measurement": "°F",
            "unit_class": "temperature",
        }
    ]

    @asynccontextmanager
    async def socket(**_):
        yield None

    home.socket = socket
    home.call = AsyncMock(
        side_effect=[metadata, recorded if recorded is not None else {"min": 12, "max": 29}]
    )
    home.fetch_core = lambda *_args, **_kwargs: (
        json.dumps([raw or []]).encode(),
        "application/json",
    )
    return home, item


def test_all_time_extrema_have_no_lookback_limit_and_include_uncompiled_raw_states():
    async def scenario():
        now = datetime.now(UTC)
        raw = [{"state": "32", "last_changed": (now - timedelta(minutes=1)).isoformat()}]
        home, item = home_with_statistics(raw=raw)
        result = await home.statistics(item, "all_available")
        assert result["scope"] == "all_available" and result["start"] is None
        assert result["summary"] == {"min": 12, "max": 32}
        assert result["sources"][0]["summary"] == {"min": 12, "max": 29}
        assert result["unit"] == "°C"
        command = home.call.await_args_list[1]
        assert command.args[2] == "recorder/statistic_during_period"
        assert "fixed_period" not in command.kwargs
        assert "start_time" not in command.kwargs
        assert command.kwargs["units"] == {"temperature": "°C"}
        assert {row["source"] for row in result["sources"]} == {
            "recorder_statistics",
            "recorder_history",
        }
        assert "exact occurrence timestamps" in result["limitations"][0]

    asyncio.run(scenario())


def test_statistics_accept_calendar_periods_longer_than_a_week():
    async def scenario():
        home, item = home_with_statistics()
        end = datetime.now(UTC) - timedelta(days=2)
        start = end - timedelta(days=90)
        result = await home.statistics(item, "period", start=start.isoformat(), end=end.isoformat())
        assert result["start"] == start.isoformat()
        assert result["end"] == end.isoformat()
        assert result["summary"] == {"min": 12, "max": 29}
        assert home.call.await_args_list[1].kwargs["fixed_period"] == {
            "start_time": start.isoformat(),
            "end_time": end.isoformat(),
        }
        assert datetime.fromisoformat(result["sources"][1]["start"]) == end - timedelta(hours=1)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "arguments",
    [
        {"scope": None},
        {"scope": "all_available", "start": "2020-01-01T00:00:00Z"},
        {"scope": "all_available", "end": "2020-01-01T00:00:00Z"},
        {"scope": "period"},
        {"scope": "period", "start": "2020-01-01T00:00:00"},
        {"scope": "period", "start": "2030-01-01T00:00:00Z"},
        {"scope": "period", "start": "2020-01-02T00:00:00Z", "end": "2020-01-01T00:00:00Z"},
    ],
)
def test_statistics_reject_ambiguous_or_invalid_periods(arguments):
    home, item = home_with_statistics()
    with pytest.raises(AppError):
        asyncio.run(home.statistics(item, **arguments))
    home.call.assert_not_awaited()


def test_missing_statistics_do_not_silently_fall_back_to_a_day():
    async def scenario():
        home, item = home_with_statistics()
        home.call = AsyncMock(return_value=[])
        home.history = AsyncMock()
        with pytest.raises(AppError, match="Raw recorded history may still exist"):
            await home.statistics(item, "all_available")
        home.history.assert_not_awaited()

    asyncio.run(scenario())


def test_recent_history_failure_keeps_statistics_and_reports_the_missing_tail():
    async def scenario():
        home, item = home_with_statistics()
        home.history = AsyncMock(side_effect=AppError("Recorder unavailable"))
        result = await home.statistics(item, "all_available")
        assert result["summary"] == {"min": 12, "max": 29}
        assert len(result["sources"]) == 1
        assert any("latest readings may be missing" in text for text in result["limitations"])

    asyncio.run(scenario())


def test_counter_statistics_and_empty_extrema_cannot_be_presented_as_all_time():
    async def scenario():
        home, item = home_with_statistics()
        home.call = AsyncMock(
            return_value=[{"statistic_id": item.id, "mean_type": 0, "has_sum": True}]
        )
        with pytest.raises(AppError, match="all-time extrema are not established"):
            await home.statistics(item, "all_available")
        home, item = home_with_statistics(
            recorded={"min": None, "max": None},
            raw=[
                {
                    "state": "21",
                    "last_changed": datetime.now(UTC).isoformat(),
                }
            ],
        )
        result = await home.statistics(item, "all_available")
        assert result["summary"] == {"min": 21, "max": 21}
        assert any("Recent raw states alone cannot" in text for text in result["limitations"])

    asyncio.run(scenario())


def test_different_units_and_nonfinite_statistics_cannot_corrupt_the_extrema():
    async def scenario():
        home, item = home_with_statistics()
        home.history = AsyncMock(return_value={"unit": "°F", "summary": {"min": 45, "max": 80}})
        result = await home.statistics(item, "all_available")
        assert result["summary"] == {"min": 12, "max": 29}
        assert any("different display units" in text for text in result["limitations"])
        home, item = home_with_statistics({"min": float("nan"), "max": 20})
        with pytest.raises(AppError, match="invalid numeric statistic"):
            await home.statistics(item, "all_available")

    asyncio.run(scenario())


def test_history_requires_an_explicit_window_in_tool_and_backend(tmp_path):
    async def scenario():
        home, item = home_with_statistics()
        home.catalog = AsyncMock(return_value=[item])
        home.discovery_profile = AsyncMock(return_value=DiscoveryProfile(await home.catalog()))
        tools = HomeTools(home, Store(tmp_path), "reader", False)
        handle = entity_handle(item)
        for period in (
            {},
            {"hours": None, "start": None, "end": None},
            {"hours": True},
            {"hours": 169},
            {"hours": 24, "start": "2020-01-01T00:00:00Z"},
        ):
            result = await tools.run("read_history", {"handle": handle, **period})
            assert "error" in result
            assert "read_statistics" in result["error"]
        with pytest.raises(AppError):
            await home.history(item)
        home.call.assert_not_awaited()

    asyncio.run(scenario())


def test_all_time_tool_result_survives_followup_and_obeys_tool_permissions(tmp_path):
    async def scenario():
        home, item = home_with_statistics()
        home.catalog = AsyncMock(return_value=[item])
        store, journal = Store(tmp_path), Journal(Store(tmp_path))
        thread = journal.create("reader")["id"]
        turn, context = journal.start(
            thread, "reader", "text", "Temperature extrema for all time?", "one"
        )
        home.discovery_profile = AsyncMock(return_value=DiscoveryProfile(await home.catalog()))
        tools = HomeTools(home, store, "reader", False, journal=journal, thread_id=thread)

        class Model:
            async def stream(self, context, deep, allowed, *, debug, definitions=None):
                assert "read_statistics" in allowed
                if not any(m.get("type") == "function_call_output" for m in context):
                    yield ModelResult(
                        [
                            {
                                "type": "function_call",
                                "name": "read_statistics",
                                "call_id": "statistics",
                                "arguments": json.dumps(
                                    {
                                        "handle": entity_handle(item),
                                        "scope": "all_available",
                                        "start": None,
                                        "end": None,
                                    }
                                ),
                            }
                        ]
                    )
                else:
                    result = json.loads(
                        next(
                            m["output"] for m in context if m.get("type") == "function_call_output"
                        )
                    )
                    assert result["scope"] == "all_available"
                    assert result["summary"] == {"min": 12, "max": 29}
                    yield "12 to 29 °C across retained statistics."
                    yield ModelResult([])

        events = [event async for event in reply(Model(), tools, context, False)]
        journal.finish(turn, events[-1][1], completed=True, observations=tools.observations)
        _, context = Journal(Store(tmp_path)).start(
            thread, "reader", "text", "Repeat the minimum", "two"
        )
        evidence = json.dumps(context).replace('\\"', '"')
        assert '"scope": "all_available"' in evidence and '"min": 12' in evidence
        knowledge = Knowledge(store)
        with store.connect() as db:
            db.execute("INSERT INTO tool_permission VALUES ('read_statistics', 0)")
        home.discovery_profile = AsyncMock(return_value=DiscoveryProfile(await home.catalog()))
        tools = HomeTools(home, store, "reader", False, knowledge=knowledge)
        assert "error" in await tools.run(
            "read_statistics",
            {
                "handle": entity_handle(item),
                "scope": "all_available",
            },
        )
        names = {t["name"] for t in tool_definitions()}
        assert "analyze_history" in names and "read_statistics" not in names

    asyncio.run(scenario())
