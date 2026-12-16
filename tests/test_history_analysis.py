"""Historical calculations, resource admission and corrections preserve their evidence."""

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from bratan_ai.assistant import HomeTools, entity_handle, reply
from bratan_ai.entities import Entity
from bratan_ai.errors import AppError
from bratan_ai.history import ComputeWorker, HistoryAnalysis, resolve_period
from bratan_ai.history_compute import AnalysisError, compute
from bratan_ai.home import HomeAssistant, HomeBase
from bratan_ai.journal import HOUSEHOLD, Journal
from bratan_ai.knowledge import Knowledge
from bratan_ai.options import Options
from bratan_ai.provider import ModelResult
from bratan_ai.store import Store
from bratan_ai.tools import TOOLS, tool_definitions
from bratan_ai.voice import VoiceConversation
from bratan_ai.web import create_app
from test_voice import spoken_turn

FIRST = datetime(2026, 1, 1, tzinfo=UTC)


def interval(days=10):
    return {
        "type": "interval",
        "start": FIRST.isoformat(),
        "end": (FIRST + timedelta(days=days)).isoformat(),
    }


def query(handle, **changes):
    return {
        "previous_result": None,
        "targets": [handle],
        "period": interval(),
        "analysis": {"type": "series", "bucket": "day", "metrics": ["min", "max"]},
        "transforms": [],
        "allow_approximation": False,
        "refresh": False,
        **changes,
    }


def follow(ref, **changes):
    return {
        "previous_result": ref,
        "targets": None,
        "period": None,
        "analysis": None,
        "transforms": None,
        "allow_approximation": None,
        "refresh": False,
        **changes,
    }


def ranking(k):
    return [
        {"op": "subtract", "left": "max", "right": "min", "as": "spread"},
        {"op": "top_k", "by": "spread", "order": "descending", "k": k},
    ]


class Home(HomeBase):
    def __init__(self, days=12):
        self.entities = [
            Entity("sensor.example_temperature", "thermometer", "Room thermometer", "21", "°C"),
            Entity("sensor.example_other_temperature", "other", "Other thermometer", "22", "°C"),
        ]
        self.points = [
            {
                "entity_id": entity.id,
                "start": (FIRST + timedelta(hours=h)).timestamp() * 1000,
                "end": (FIRST + timedelta(hours=h + 1)).timestamp() * 1000,
                "min": 10,
                "max": 10 + h // 24,
                "mean": 10 + h // 24 / 2,
                "change": 1,
            }
            for entity in self.entities
            for h in range(days * 24)
        ]
        self.analysis_statistics = AsyncMock(side_effect=self.statistics)
        self.analysis_segments = AsyncMock(return_value={})

    async def catalog(self):
        return self.entities

    def clock_context(self):
        return {"timezone": "UTC"}

    async def statistics(self, entities, start, end, metrics, *, resolution=None):
        selected = [
            p
            for p in self.points
            if p["entity_id"] in {e.id for e in entities}
            and (start is None or p["start"] >= datetime.fromisoformat(start).timestamp() * 1000)
            and p["start"] < datetime.fromisoformat(end).timestamp() * 1000
        ]
        if not resolution:
            selected = [
                {"entity_id": e.id, **{m: 12 if m == "min" else 29 for m in metrics}}
                for e in entities
            ]
        return {
            "rows": selected,
            "metadata": [{"entity_id": e.id, "unit": e.unit} for e in entities],
        }


def setup(tmp_path, *, home=None, owner="reader"):
    store = Store(tmp_path)
    journal = Journal(store)
    thread = journal.create(owner)["id"]
    home = home or Home()
    handles = {entity_handle(e): e for e in home.entities}
    return home, journal, thread, handles


def test_calendar_periods_respect_dst_months_and_elapsed_rolling_hours():
    now = datetime(2026, 12, 8, 12, tzinfo=UTC)
    resolved = resolve_period(
        {"type": "calendar", "unit": "month", "offset": -1, "timezone": "home"},
        "America/New_York",
        now,
    )
    assert resolved["start"] == "2026-11-01T04:00:00+00:00"
    assert resolved["end"] == "2026-12-01T05:00:00+00:00"
    assert (
        datetime.fromisoformat(resolved["end"]) - datetime.fromisoformat(resolved["start"])
    ).total_seconds() == 721 * 3600
    day = resolve_period(
        {"type": "calendar", "unit": "day", "offset": -1, "timezone": None},
        "America/New_York",
        datetime(2026, 11, 2, 12, tzinfo=UTC),
    )
    assert (
        datetime.fromisoformat(day["end"]) - datetime.fromisoformat(day["start"])
    ).total_seconds() == 25 * 3600
    rolling = resolve_period({"type": "rolling", "hours": 24}, "America/New_York", now)
    assert (
        datetime.fromisoformat(rolling["end"]) - datetime.fromisoformat(rolling["start"])
    ).total_seconds() == 86400


def test_correcting_top_k_uses_full_base_and_survives_restart(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        engine = HistoryAnalysis(home, journal, "reader", thread)
        first = await engine.analyze(query(next(iter(handles)), transforms=ranking(2)), handles)
        assert first["status"] == "ok", first
        assert [r["spread"] for r in first["rows"]] == [9, 8]
        assert home.analysis_statistics.await_count == 1
        reopened = HistoryAnalysis(home, Journal(Store(tmp_path)), "reader", thread)
        corrected = await reopened.analyze(
            follow(first["result_ref"], transforms=ranking(7)), handles
        )
        assert corrected["status"] == "ok", corrected
        assert [r["spread"] for r in corrected["rows"]] == list(range(9, 2, -1))
        assert corrected["execution"]["cache_hit"]
        assert home.analysis_statistics.await_count == 1
        assert corrected["requested_period"] == first["requested_period"]
        cleared = await reopened.analyze(follow(corrected["result_ref"], transforms=[]), handles)
        assert cleared["row_count"] == 10 and "spread" not in cleared["rows"][0]

    asyncio.run(scenario())


def test_changed_bucket_uses_cached_sources_but_changed_metrics_fetches_needed_fields(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        engine = HistoryAnalysis(home, journal, "reader", thread)
        first = await engine.analyze(query(next(iter(handles))), handles)
        weekly = await engine.analyze(
            follow(
                first["result_ref"],
                analysis={"type": "series", "bucket": "week", "metrics": ["min", "max"]},
            ),
            handles,
        )
        assert weekly["status"] == "ok" and weekly["execution"]["cache_hit"], weekly
        assert home.analysis_statistics.await_count == 1
        mean = await engine.analyze(
            follow(
                first["result_ref"],
                analysis={"type": "series", "bucket": "day", "metrics": ["mean"]},
            ),
            handles,
        )
        assert mean["status"] == "ok", mean
        assert not mean["execution"]["cache_hit"] and home.analysis_statistics.await_count == 2
        assert mean["rows"][0]["mean"] == 10

    asyncio.run(scenario())


def test_oversized_queries_are_rejected_before_ha_and_can_be_corrected(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        engine = HistoryAnalysis(home, journal, "reader", thread)
        oversized = await engine.analyze(
            query(
                next(iter(handles)),
                period={
                    "type": "interval",
                    "start": "2023-01-01T00:00:00Z",
                    "end": FIRST.isoformat(),
                },
            ),
            handles,
        )
        assert oversized["status"] == "needs_narrowing" and oversized["result_ref"], oversized
        home.analysis_statistics.assert_not_awaited()
        corrected = await engine.analyze(
            follow(oversized["result_ref"], period=interval(2)), handles
        )
        assert corrected["status"] == "ok" and corrected["row_count"] == 2, corrected

    asyncio.run(scenario())


def test_pages_are_bounded_and_do_not_change_calculation_scope(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path, home=Home(days=90))
        engine = HistoryAnalysis(home, journal, "reader", thread)
        first = await engine.analyze(query(next(iter(handles)), period=interval(90)), handles)
        assert first["status"] == "ok" and first["row_count"] == 90, first
        assert first["output_truncated"] and not first["input_truncated"]
        assert len(json.dumps(first, ensure_ascii=False).encode()) <= 10_000
        rows, page = [], first
        while True:
            rows.extend(page["rows"])
            if page["next_offset"] is None:
                break
            page = engine.read({"result_ref": first["result_ref"], "offset": page["next_offset"]})
        assert len(rows) == 90
        top = await engine.analyze(follow(first["result_ref"], transforms=ranking(1)), handles)
        assert top["rows"][0]["spread"] == 89
        assert home.analysis_statistics.await_count == 1

    asyncio.run(scenario())


def test_references_are_scoped_to_thread_owner_and_archive(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        engine = HistoryAnalysis(home, journal, "reader", thread)
        result = await engine.analyze(query(next(iter(handles))), handles)
        other_thread = journal.create("reader")["id"]
        for actor, identifier in (("other", thread), (HOUSEHOLD, thread), ("reader", other_thread)):
            with pytest.raises(AppError):
                HistoryAnalysis(home, journal, actor, identifier).read(
                    {"result_ref": result["result_ref"]}
                )
        journal.edit(thread, "reader", "delete")
        with pytest.raises(AppError):
            engine.read({"result_ref": result["result_ref"]})
        journal.edit(thread, "reader", "restore")
        assert engine.read({"result_ref": result["result_ref"]})["status"] == "ok"

    asyncio.run(scenario())


def test_cache_eviction_preserves_the_request_for_reexecution(tmp_path, monkeypatch):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        engine = HistoryAnalysis(home, journal, "reader", thread)
        monkeypatch.setattr("bratan_ai.history.CACHE_BYTES", 1)
        first = await engine.analyze(query(next(iter(handles))), handles)
        assert engine.read({"result_ref": first["result_ref"]})["status"] == "expired"
        repeated = await engine.analyze(follow(first["result_ref"], transforms=ranking(3)), handles)
        assert repeated["status"] == "ok" and repeated["row_count"] == 3, repeated
        assert repeated["requested_period"] == first["requested_period"]
        assert home.analysis_statistics.await_count == 2

    asyncio.run(scenario())


def test_raw_durations_integrate_elapsed_time_and_ignore_unknown_values(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        item = home.entities[0]
        home.analysis_segments.return_value = {
            item.id: [
                {
                    "start": FIRST.isoformat(),
                    "end": (FIRST + timedelta(minutes=1)).isoformat(),
                    "state": "10",
                },
                {
                    "start": (FIRST + timedelta(minutes=1)).isoformat(),
                    "end": (FIRST + timedelta(hours=1)).isoformat(),
                    "state": "20",
                },
            ]
        }
        engine = HistoryAnalysis(home, journal, "reader", thread)
        first = await engine.analyze(
            query(
                entity_handle(item),
                period=interval(1 / 24),
                analysis={"type": "duration", "predicate": {"op": "gt", "value": 15, "unit": "°C"}},
            ),
            handles,
        )
        assert first["status"] == "ok" and first["rows"][0]["duration_seconds"] == 3540, first
        assert first["coverage"]["status"] == "complete"
        mean = await engine.analyze(
            follow(first["result_ref"], analysis={"type": "aggregate", "metrics": ["time_mean"]}),
            handles,
        )
        assert mean["rows"][0]["time_mean"] == pytest.approx((10 * 60 + 20 * 3540) / 3600)
        assert mean["execution"]["cache_hit"] and home.analysis_segments.await_count == 1
        wrong_unit = await engine.analyze(
            follow(
                first["result_ref"],
                analysis={"type": "duration", "predicate": {"op": "gt", "value": 60, "unit": "°F"}},
            ),
            handles,
        )
        assert wrong_unit["status"] == "unsupported"
        home.analysis_statistics.assert_not_awaited()

    asyncio.run(scenario())


def test_transition_counts_exclude_initial_and_unknown_boundaries(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        item = home.entities[0]
        states = ["on", "on", "off", "on", "unknown", "on"]
        home.analysis_segments.return_value = {
            item.id: [
                {
                    "start": (FIRST + timedelta(minutes=i * 10)).isoformat(),
                    "end": (FIRST + timedelta(minutes=(i + 1) * 10)).isoformat(),
                    "state": state,
                }
                for i, state in enumerate(states)
            ]
        }
        engine = HistoryAnalysis(home, journal, "reader", thread)
        result = await engine.analyze(
            query(
                entity_handle(item),
                period=interval(1 / 24),
                analysis={"type": "transitions", "from_state": None, "to_state": "on"},
            ),
            handles,
        )
        assert result["status"] == "ok" and result["rows"][0]["count"] == 1, result
        assert result["coverage"]["status"] == "partial"

    asyncio.run(scenario())


def test_missing_hour_is_not_bridged_by_rolling_mean(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        home.points = [
            p for p in home.points if p["start"] != (FIRST + timedelta(hours=1)).timestamp() * 1000
        ]
        engine = HistoryAnalysis(home, journal, "reader", thread)
        result = await engine.analyze(
            query(
                next(iter(handles)),
                period=interval(1 / 8),
                analysis={"type": "series", "bucket": "hour", "metrics": ["mean"]},
                transforms=[{"op": "rolling_mean", "column": "mean", "window": 2, "as": "rolling"}],
            ),
            handles,
        )
        assert result["status"] == "ok" and len(result["rows"]) == 3, result
        assert all(row["rolling"] is None for row in result["rows"])
        assert result["rows"][1]["mean"] is None and result["coverage"]["status"] == "partial"

    asyncio.run(scenario())


def test_all_time_scalar_and_refreshed_followup_freeze_dates_explicitly(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        engine = HistoryAnalysis(home, journal, "reader", thread)
        first = await engine.analyze(
            query(
                next(iter(handles)),
                period={"type": "all_available"},
                analysis={"type": "aggregate", "metrics": ["min", "max"]},
            ),
            handles,
        )
        assert first["status"] == "ok" and first["rows"][0]["min"] == 12, first
        home.analysis_statistics.assert_awaited_once()
        repeated = await engine.analyze(follow(first["result_ref"]), handles)
        assert (
            repeated["requested_period"] == first["requested_period"]
            and repeated["execution"]["cache_hit"]
        )
        refreshed = await engine.analyze(follow(first["result_ref"], refresh=True), handles)
        assert refreshed["requested_period"]["end"] > first["requested_period"]["end"]
        assert home.analysis_statistics.await_count == 2

    asyncio.run(scenario())


def test_no_compiled_extrema_cannot_be_replaced_with_recent_only_data(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        home.analysis_statistics.return_value = None
        home.analysis_statistics.side_effect = None
        item = home.entities[0]
        home.analysis_statistics.return_value = {
            "rows": [{"entity_id": item.id, "min": None, "max": None}],
            "metadata": [{"entity_id": item.id, "unit": item.unit}],
        }
        result = await HistoryAnalysis(home, journal, "reader", thread).analyze(
            query(
                entity_handle(item),
                period={"type": "all_available"},
                analysis={"type": "aggregate", "metrics": ["min", "max"]},
            ),
            handles,
        )
        assert result["status"] == "insufficient_data", result
        home.analysis_segments.assert_not_awaited()

    asyncio.run(scenario())


def test_live_followups_stay_in_session_memory_when_recording_is_off(tmp_path):
    async def scenario():
        home = Home()
        handles = {entity_handle(e): e for e in home.entities}
        memory = {}
        first = await HistoryAnalysis(home, None, "speaker", None, memory).analyze(
            query(next(iter(handles)), transforms=ranking(2)), handles
        )
        corrected = await HistoryAnalysis(home, None, "speaker", None, memory).analyze(
            follow(first["result_ref"], transforms=ranking(4)), handles
        )
        assert corrected["status"] == "ok" and corrected["row_count"] == 4, corrected
        assert home.analysis_statistics.await_count == 1
        assert list(tmp_path.iterdir()) == []
        with pytest.raises(AppError):
            HistoryAnalysis(home, None, "speaker", None, {}).read(
                {"result_ref": first["result_ref"]}
            )

    asyncio.run(scenario())


def test_tool_loop_replays_query_provenance_without_debug_enabled(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        store = journal.store
        turn, context = journal.start(
            thread, "reader", "text", "Show the biggest daily spreads", "one"
        )
        tools = HomeTools(home, store, "reader", journal=journal, thread_id=thread)

        class Model:
            async def stream(self, context, allowed, *, debug, definitions=None):
                if not any(m.get("type") == "function_call_output" for m in context):
                    yield ModelResult(
                        [
                            {
                                "type": "function_call",
                                "name": "analyze_history",
                                "call_id": "history",
                                "arguments": json.dumps(
                                    query(next(iter(handles)), transforms=ranking(2))
                                ),
                            }
                        ]
                    )
                else:
                    yield "The biggest daily spreads were 9 and 8 degrees."
                    yield ModelResult([])

        events = [event async for event in reply(Model(), tools, context)]
        journal.finish(turn, events[-1][1], completed=True, observations=tools.observations)
        journal = Journal(Store(tmp_path))
        _, context = journal.start(thread, "reader", "text", "Actually show seven", "two")
        evidence = json.dumps(context)
        ref = tools.observations[-1]["data"]["result"]["result_ref"]
        assert ref in evidence and "previous_result" in evidence and "spread" in evidence
        corrected = await HomeTools(
            home, store, "reader", journal=journal, thread_id=thread
        ).run("analyze_history", follow(ref, transforms=ranking(7)))
        assert corrected["row_count"] == 7
        home.analysis_statistics.assert_awaited_once()
        definitions = {tool["name"]: tool for tool in tool_definitions()}
        assert {"analyze_history", "read_history_result"} <= definitions.keys()

    asyncio.run(scenario())


def test_tool_schema_is_strict_and_keeps_operations_discriminated():
    def walk(value):
        if isinstance(value, dict):
            if value.get("type") == "object":
                assert set(value["required"]) == set(value["properties"])
                assert value["additionalProperties"] is False
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(TOOLS)


def test_discovered_entity_ids_normalize_to_handles_and_bad_identifiers_do_not_claim_data_loss(
    tmp_path,
):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        engine = HistoryAnalysis(home, journal, "reader", thread)
        first = await engine.analyze(query(home.entities[0].id), handles)
        assert first["status"] == "ok", first
        assert first["request"]["targets"] == [entity_handle(home.entities[0])]
        duplicate = await engine.analyze(
            query(
                home.entities[0].id, targets=[home.entities[0].id, entity_handle(home.entities[0])]
            ),
            handles,
        )
        assert duplicate["status"] == "unsupported"
        missing = await engine.analyze(query("invalid-reference"), handles)
        assert missing["status"] == "unsupported" and "argument error" in missing["reason"]

    asyncio.run(scenario())


def test_mixed_units_and_missing_columns_are_rejected_by_transforms():
    payload = {
        "kind": "base",
        "targets": [],
        "period": {"start": None, "end": FIRST.isoformat(), "timezone": "UTC"},
        "coverage": {"status": "unknown"},
        "records": [
            {"target": "a", "unit": "°C", "max": 20},
            {"target": "b", "unit": "°F", "max": 60},
        ],
        "request": {
            "analysis": {"type": "aggregate", "metrics": ["max"]},
            "transforms": [{"op": "top_k", "by": "max", "order": "descending", "k": 1}],
        },
    }
    with pytest.raises(AnalysisError, match="comparable units"):
        compute(payload)


def test_partial_hour_boundaries_use_exact_raw_edges_instead_of_whole_hour_extrema(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        item = home.entities[0]
        start, end = FIRST + timedelta(minutes=30), FIRST + timedelta(hours=2, minutes=30)

        async def segments(entities, first, last):
            return {item.id: [{"start": first, "end": last, "state": "21"}]}

        home.analysis_segments.side_effect = segments
        engine = HistoryAnalysis(home, journal, "reader", thread)
        result = await engine.analyze(
            query(
                entity_handle(item),
                period={"type": "interval", "start": start.isoformat(), "end": end.isoformat()},
                analysis={"type": "aggregate", "metrics": ["min", "max"]},
            ),
            handles,
        )
        assert result["status"] == "ok", result
        assert result["rows"][0]["min"] == 10 and result["rows"][0]["max"] == 21
        assert result["coverage"]["status"] == "complete"
        assert home.analysis_segments.await_count == 2
        assert (
            home.analysis_statistics.await_args.args[1] == (FIRST + timedelta(hours=1)).isoformat()
        )
        assert (
            home.analysis_statistics.await_args.args[2] == (FIRST + timedelta(hours=2)).isoformat()
        )

    asyncio.run(scenario())


def test_unknown_or_non_numeric_raw_states_are_not_zero_or_observed_threshold_time(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        item = home.entities[0]
        home.analysis_segments.return_value = {
            item.id: [
                {
                    "start": FIRST.isoformat(),
                    "end": (FIRST + timedelta(hours=1)).isoformat(),
                    "state": "not_a_measurement",
                }
            ]
        }
        result = await HistoryAnalysis(home, journal, "reader", thread).analyze(
            query(
                entity_handle(item),
                period=interval(1 / 24),
                analysis={"type": "duration", "predicate": {"op": "lt", "value": 40, "unit": "°C"}},
            ),
            handles,
        )
        assert result["status"] == "ok", result
        assert result["rows"][0]["duration_seconds"] is None
        assert result["coverage"]["targets"][0]["represented_seconds"] == 0

    asyncio.run(scenario())


def test_comparison_keeps_aligned_buckets_and_nulls_on_missing_target_data(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        home.points = [
            p
            for p in home.points
            if p["entity_id"] != home.entities[1].id
            or p["start"] >= (FIRST + timedelta(days=1)).timestamp() * 1000
        ]
        result = await HistoryAnalysis(home, journal, "reader", thread).analyze(
            query(
                next(iter(handles)),
                targets=list(handles),
                period=interval(2),
                analysis={"type": "series", "bucket": "day", "metrics": ["mean"]},
                transforms=[
                    {
                        "op": "compare",
                        "column": "mean",
                        "left": list(handles)[0],
                        "right": list(handles)[1],
                        "as": "difference",
                    }
                ],
            ),
            handles,
        )
        assert result["status"] == "ok", result
        assert len(result["rows"]) == 2 and result["rows"][0]["difference"] is None
        assert result["rows"][1]["difference"] == 0

    asyncio.run(scenario())


def test_filter_and_difference_run_on_complete_chronological_buckets(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        result = await HistoryAnalysis(home, journal, "reader", thread).analyze(
            query(
                next(iter(handles)),
                transforms=[
                    {"op": "difference", "column": "max", "as": "daily_change"},
                    {"op": "filter", "column": "daily_change", "op_compare": "gte", "value": 1},
                    {"op": "sort", "by": "start", "order": "descending"},
                ],
            ),
            handles,
        )
        assert result["status"] == "ok" and result["row_count"] == 9, result
        assert result["rows"][0]["start"].startswith("2026-01-10")

    asyncio.run(scenario())


def test_history_lock_prevents_parallel_heavy_queries(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        entered, release = asyncio.Event(), asyncio.Event()

        async def slow(*args, **kwargs):
            entered.set()
            await release.wait()
            return await home.statistics(*args, **kwargs)

        home.analysis_statistics.side_effect = slow
        first = asyncio.create_task(
            HistoryAnalysis(home, journal, "reader", thread).analyze(
                query(next(iter(handles))), handles
            )
        )
        await entered.wait()
        second = await HistoryAnalysis(home, journal, "reader", thread).analyze(
            query(next(iter(handles))), handles
        )
        assert second["status"] == "needs_narrowing" and "active" in second["reason"], second
        release.set()
        assert (await first)["status"] == "ok"
        home.analysis_statistics.assert_awaited_once()

    asyncio.run(scenario())


def test_query_timeout_enters_cooldown_and_does_not_immediately_retry_ha(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        home.analysis_statistics.side_effect = AppError(
            "Home Assistant is temporarily unavailable.", 503
        )
        engine = HistoryAnalysis(home, journal, "reader", thread)
        first = await engine.analyze(query(next(iter(handles))), handles)
        assert first["status"] == "insufficient_data"
        second = await engine.analyze(follow(first["result_ref"]), handles)
        assert second["status"] == "needs_narrowing"
        home.analysis_statistics.assert_awaited_once()

    asyncio.run(scenario())


def test_hourly_cache_cannot_be_used_to_fabricate_five_minute_series(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        engine = HistoryAnalysis(home, journal, "reader", thread)
        first = await engine.analyze(query(next(iter(handles)), period=interval(1 / 24)), handles)
        second = await engine.analyze(
            follow(
                first["result_ref"],
                analysis={"type": "series", "bucket": "5minute", "metrics": ["min", "max"]},
            ),
            handles,
        )
        assert home.analysis_statistics.await_count == 2
        assert home.analysis_statistics.await_args.kwargs["resolution"] == "5minute"
        # The fixture deliberately returns hourly points; the worker must reject this source shape.
        assert second["status"] == "insufficient_data", second

    asyncio.run(scenario())


def test_ha_adapter_uses_bounded_history_action_and_explicit_display_unit_conversion():
    async def scenario():
        home, item = HomeAssistant("fixture"), Home().entities[0]

        @asynccontextmanager
        async def socket(**options):
            assert options["maximum"] == 2_000_000
            yield None

        home.socket = socket
        home.call = AsyncMock(return_value={"response": {"history": {item.id: []}}})
        result = await home.analysis_segments([item], interval()["start"], interval()["end"])
        assert result == {item.id: []}
        call = home.call.await_args
        assert call.args[2] == "call_service"
        assert call.kwargs["service"] == "get_history" and call.kwargs["return_response"]
        assert call.kwargs["service_data"]["allow_truncation"] is False
        home.call = AsyncMock(
            side_effect=[
                [
                    {
                        "statistic_id": item.id,
                        "mean_type": 1,
                        "has_sum": False,
                        "unit_class": "temperature",
                        "display_unit_of_measurement": "°C",
                        "statistics_unit_of_measurement": "°F",
                    }
                ],
                {item.id: []},
            ]
        )
        await home.analysis_statistics(
            [item], interval()["start"], interval()["end"], ["min", "max"], resolution="hour"
        )
        call = home.call.await_args
        assert call.args[2] == "recorder/statistics_during_period"
        assert call.kwargs["period"] == "hour" and call.kwargs["types"] == ["min", "max"]
        assert call.kwargs["units"] == {"temperature": "°C"}
        home.call = AsyncMock(return_value={"response": {"history": {}, "truncated": [item.id]}})
        with pytest.raises(AppError, match="truncated"):
            await home.analysis_segments([item], interval()["start"], interval()["end"])

    asyncio.run(scenario())


def test_all_available_adapter_preserves_the_requested_as_of_cutoff():
    async def scenario():
        home, item = HomeAssistant("fixture"), Home().entities[0]

        @asynccontextmanager
        async def socket(**options):
            yield None

        home.socket = socket
        home.call = AsyncMock(
            side_effect=[
                [{"statistic_id": item.id, "mean_type": 1, "display_unit_of_measurement": "°C"}],
                {"max": 29},
            ]
        )
        cutoff = "2026-01-10T00:00:00+00:00"
        await home.analysis_statistics([item], None, cutoff, ["max"])
        assert home.call.await_args.kwargs["fixed_period"] == {"end_time": cutoff}
        assert "start_time" not in home.call.await_args.kwargs["fixed_period"]

    asyncio.run(scenario())


def test_cancelling_a_calculation_kills_and_reaps_its_worker(tmp_path, monkeypatch):
    async def scenario():
        entered = asyncio.Event()

        async def readexactly(size):
            entered.set()
            await asyncio.Event().wait()

        process = SimpleNamespace(
            returncode=None,
            stdin=SimpleNamespace(write=lambda body: None, drain=AsyncMock()),
            stdout=SimpleNamespace(readexactly=readexactly),
            wait=AsyncMock(),
        )
        process.kill = lambda: setattr(process, "returncode", -9)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
        engine = HistoryAnalysis(Home(), None, "reader", None)
        task = asyncio.create_task(engine.calculate({}))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert process.returncode == -9
        process.wait.assert_awaited_once()

    asyncio.run(scenario())


def test_one_worker_process_serves_calculations_until_it_fails(tmp_path, monkeypatch):
    async def scenario():
        worker = ComputeWorker()
        engine = HistoryAnalysis(Home(), None, "reader", None, worker=worker)
        try:
            for _ in range(2):
                with pytest.raises(AnalysisError, match="Invalid history computation"):
                    await engine.calculate({})
                process = worker.process
                assert process.returncode is None  # A refused calculation keeps the worker.
            assert worker.process is process
            # A worker that ends is replaced by the next calculation.
            process.kill()
            await process.wait()
            with pytest.raises(AnalysisError, match="Invalid history computation"):
                await engine.calculate({})
            assert worker.process not in (None, process)
            # One that overruns its time is ended at once, and the next starts another.
            worker.seconds = 0.000_001
            overrun = worker.process
            with pytest.raises(AnalysisError, match="time budget"):
                await engine.calculate({})
            assert worker.process is None and overrun.returncode is not None
            worker.seconds = 2
            with pytest.raises(AnalysisError, match="Invalid history computation"):
                await engine.calculate({})
            # One that dies mid-calculation counts as exceeding its limits.
            dying = tmp_path / "dying.py"
            dying.write_text("import sys\nsys.stdin.buffer.read(4)\nsys.exit(3)\n")
            monkeypatch.setattr(ComputeWorker, "SCRIPT", dying)
            await worker.stop()
            with pytest.raises(AnalysisError, match="resource limits"):
                await engine.calculate({})
            assert worker.process is None
        finally:
            await worker.close()

    asyncio.run(scenario())


def test_the_app_ends_its_calculation_worker_when_it_stops(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            worker = app.state.runtime.history_worker
            engine = HistoryAnalysis(Home(), None, "reader", None, worker=worker)
            with pytest.raises(AnalysisError, match="Invalid history computation"):
                await engine.calculate({})
            process = worker.process
            assert process.returncode is None
        assert process.returncode == 0 and worker.process is None

    asyncio.run(scenario())


def test_unrecorded_live_delegations_replay_query_evidence_before_the_followup(tmp_path):
    async def scenario():
        home, journal, _, handles = setup(tmp_path)
        contexts = []

        class Model:
            async def stream(self, context, allowed, *, debug, definitions=None):
                if any(m.get("type") == "function_call_output" for m in context):
                    yield "The historical calculation is complete."
                    yield ModelResult([])
                    return
                contexts.append(context)
                if len(contexts) == 1:
                    arguments = query(next(iter(handles)), transforms=ranking(2))
                else:
                    current = [m for m in context if m.get("role") == "user"][-1]
                    assert current["content"] == "Actually show seven."
                    saved = [
                        part["text"]
                        for m in context
                        if isinstance(m.get("content"), list)
                        for part in m["content"]
                        if part.get("type") == "input_text"
                    ]
                    observation = json.loads(
                        next(
                            s.split(": ", 1)[1]
                            for s in saved
                            if s.startswith("Saved historical analysis,")
                        )
                    )
                    arguments = follow(observation["result"]["result_ref"], transforms=ranking(7))
                yield ModelResult(
                    [
                        {
                            "type": "function_call",
                            "name": "analyze_history",
                            "call_id": "history",
                            "arguments": json.dumps(arguments),
                        }
                    ]
                )

        app = SimpleNamespace(
            home=home,
            store=journal.store,
            journal=journal,
            knowledge=Knowledge(journal.store),
            provider=Model(),
            text_slots=asyncio.Semaphore(1),
            options=Options(),
        )
        session = VoiceConversation(None, app, "reader")
        await spoken_turn(session, "Show two historical days.")
        await spoken_turn(session, "Actually show seven.")
        assert len(contexts) == 2 and len(session.history_evidence) == 2
        home.analysis_statistics.assert_awaited_once()
        with journal.store.connect() as db:
            assert db.execute("SELECT COUNT(*) FROM turn").fetchone()[0] == 0
            assert db.execute("SELECT COUNT(*) FROM history_result").fetchone()[0] == 0
        assert len(session.history_results) == 2

    asyncio.run(scenario())


def test_last_raw_value_handles_late_daily_reset_and_unknown_tail(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        key = next(iter(handles))
        entity = handles[key]

        def point(start, end, state):
            return {
                "start": (FIRST + timedelta(seconds=start)).isoformat(),
                "end": (FIRST + timedelta(seconds=end)).isoformat(),
                "state": state,
            }

        home.analysis_segments.return_value = {
            entity.id: [point(0, 120, "9"), point(120, 3600, "0"), point(3600, 86400, "2")]
        }
        engine = HistoryAnalysis(home, journal, "reader", thread)
        last = await engine.analyze(
            query(key, period=interval(1), analysis={"type": "aggregate", "metrics": ["last"]}),
            handles,
        )
        assert last["status"] == "ok" and last["rows"][0]["last"] == 2, last
        assert last["coverage"]["status"] == "complete"
        home.analysis_statistics.assert_not_awaited()
        maximum = await engine.analyze(
            follow(last["result_ref"], analysis={"type": "aggregate", "metrics": ["max"]}), handles
        )
        assert maximum["rows"][0]["max"] == 9 and maximum["execution"]["cache_hit"]
        assert home.analysis_segments.await_count == 1
        home.analysis_segments.return_value[entity.id][-1] = point(3600, 82800, "2")
        home.analysis_segments.return_value[entity.id].append(point(82800, 86400, "unknown"))
        unknown = await engine.analyze(
            query(key, period=interval(1), analysis={"type": "aggregate", "metrics": ["last"]}),
            handles,
        )
        assert unknown["rows"][0]["last"] is None and unknown["coverage"]["status"] == "partial"

    asyncio.run(scenario())


def test_missing_compiled_extrema_can_fall_back_but_not_change_mean_semantics(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        key = next(iter(handles))
        entity = handles[key]
        home.analysis_statistics.side_effect = AppError("No compiled extrema", 422)
        home.analysis_segments.return_value = {
            entity.id: [
                {
                    "start": FIRST.isoformat(),
                    "end": (FIRST + timedelta(days=1)).isoformat(),
                    "state": "2",
                }
            ]
        }
        engine = HistoryAnalysis(home, journal, "reader", thread)
        result = await engine.analyze(
            query(
                key,
                period=interval(1),
                analysis={"type": "series", "bucket": "hour", "metrics": ["min", "max"]},
            ),
            handles,
        )
        assert result["status"] == "ok" and len(result["rows"]) == 24, result
        assert result["accuracy"]["source_resolution"] == "states"
        assert any("bounded retained raw" in item for item in result["limitations"])
        assert home.analysis_segments.await_count == 1
        engine = HistoryAnalysis(home, journal, "reader", thread)
        mean = await engine.analyze(
            query(key, period=interval(1), analysis={"type": "aggregate", "metrics": ["mean"]}),
            handles,
        )
        assert mean["status"] == "unsupported"
        assert home.analysis_segments.await_count == 1

    asyncio.run(scenario())
