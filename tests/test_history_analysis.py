"""Historical calculations, resource admission and corrections preserve their evidence."""

import asyncio
import io
import json
import resource
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from bratan_ai.assistant import HomeTools, entity_handle, reply
from bratan_ai.entities import Entity
from bratan_ai.errors import AppError
from bratan_ai.history import (
    ComputeWorker,
    HistoryAnalysis,
    resolve_period,
    validate_request,
)
from bratan_ai.history_compute import (
    FRAME,
    AnalysisError,
    answer,
    bounds,
    compute,
    matches,
    number,
    serve,
    timestamp,
    transform,
)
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


@pytest.fixture(autouse=True)
def calculate_here(monkeypatch):
    """Calculations run in this process: `monkeypatch.undo()` gives them their own again."""
    async def run(self, body):
        return answer(body)

    monkeypatch.setattr(ComputeWorker, "run", run)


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
            assert None not in [*value.get("properties", {}).values(), *value.get("anyOf", ())]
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


@pytest.mark.parametrize("patience", [20, 0], ids=["in time", "too late"])
def test_one_heavy_query_waits_for_another(tmp_path, monkeypatch, patience):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        running, release = [], asyncio.Event()

        async def slow(*args, **kwargs):
            running.append(args)
            await release.wait()
            return await home.statistics(*args, **kwargs)

        def analysis():
            return HistoryAnalysis(home, journal, "reader", thread).analyze(
                query(next(iter(handles))), handles)

        home.analysis_statistics.side_effect = slow
        first = asyncio.create_task(analysis())
        while not running:
            await asyncio.sleep(0)
        monkeypatch.setattr("bratan_ai.history.SOURCE_SECONDS", patience)
        second = asyncio.create_task(analysis())
        if patience:
            await asyncio.sleep(0.01)
            assert not second.done() and len(running) == 1
            release.set()
            assert (await second)["status"] == "ok"
        else:
            answer = await second
            assert answer["status"] == "needs_narrowing" and "took too long" in answer["reason"]
            release.set()
        assert (await first)["status"] == "ok"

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
        assert second["status"] == "insufficient_data" and "half a minute" in second["reason"]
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
    monkeypatch.undo()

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
    monkeypatch.undo()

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


def test_the_app_ends_its_calculation_worker_when_it_stops(tmp_path, monkeypatch):
    monkeypatch.undo()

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


@pytest.mark.parametrize(("unit", "start", "end"), [
    ("hour", "2026-12-09T11:00", "2026-12-09T12:00"),
    ("week", "2026-11-30T00:00", "2026-12-07T00:00")])
def test_the_hour_and_the_week_before_this_one(unit, start, end):
    wednesday = datetime(2026, 12, 9, 12, 30, tzinfo=UTC)
    resolved = resolve_period(
        {"type": "calendar", "unit": unit, "offset": -1, "timezone": None}, "UTC", wednesday)
    assert (resolved["start"][:16], resolved["end"][:16]) == (start, end)


@pytest.mark.parametrize("period", [
    {"type": "interval", "start": "yesterday", "end": None}, interval(0),
    {"type": "calendar", "unit": "day", "offset": -1, "timezone": "Mars/Olympus"}])
def test_a_period_that_is_none_is_refused(period):
    with pytest.raises(AnalysisError, match="Use valid timezone-aware dates"):
        resolve_period(period, "UTC")


@pytest.mark.parametrize(("changes", "refusal"), [
    ({"targets": []}, "one to four distinct"), ({"targets": ["e" * 6000]}, "too large"),
    ({"allow_approximation": 1}, "boolean accuracy"),
    ({"period": "today"}, "structured history operation"),
    ({"period": {"type": "rolling"}}, "Use the fields defined"),
    ({"period": {"type": "rolling", "hours": "1"}}, "Invalid value for history field hours"),
    ({"period": {"type": "rolling", "hours": 0}}, "outside the allowed range"),
    ({"period": {"type": "interval", "start": "x" * 161, "end": None}}, "short strings"),
    ({"analysis": {"type": "aggregate", "metrics": []}}, "supported numeric metrics"),
    ({"analysis": {"type": "aggregate", "metrics": ["last", "mean"]}}, "separately"),
    *(({"analysis": {"predicate": {"op": "lt", "value": "on", "unit": None}, **analysis}},
       "eq and ne only") for analysis in (
           {"type": "duration"}, {"type": "occurrences", "latest": None})),
    ({"analysis": {"type": "occurrences", "predicate": None, "latest": 0}}, "allowed range"),
    ({"transforms": ranking(1) * 5}, "at most eight")])
def test_a_history_request_that_cannot_be_calculated_is_refused(changes, refusal):
    with pytest.raises(AnalysisError, match=refusal):
        validate_request({**query("e"), **changes}, {})


def day(number, **fields):
    """A row of the saved base result: one day of January."""
    return {"target": "a", "name": "A", "unit": "°C",
            "start": (FIRST + timedelta(days=number)).isoformat(),
            "end": (FIRST + timedelta(days=number + 1)).isoformat(), "max": number, **fields}


@pytest.mark.parametrize(("rows", "operation", "refusal"), [
    ([day(1)], {"op": "difference", "column": "max", "as": "Max!"}, "short new numeric column"),
    ([day(1, spread=1)], {"op": "difference", "column": "max", "as": "spread"}, "overwrite"),
    ([day(1)], {"op": "sort", "by": "spread", "order": "ascending"}, "column is absent"),
    ([day(1), day(2, unit="°F")],
     {"op": "filter", "column": "max", "op_compare": "gt", "value": 1}, "comparable units"),
    ([day(1, start=None)], {"op": "difference", "column": "max", "as": "step"}, "a time series"),
    ([day(1)], {"op": "compare", "column": "max", "left": "a", "right": "b", "as": "gap"},
     "two present targets"),
    ([day(1)], {"op": "guess"}, "Unsupported history transformation")])
def test_a_transformation_that_makes_no_sense_is_refused(rows, operation, refusal):
    with pytest.raises(AnalysisError, match=refusal):
        transform(rows, [operation])


def test_a_difference_starts_again_after_a_gap():
    rows = transform([day(1), day(2), day(4)],
                     [{"op": "difference", "column": "max", "as": "step"}])
    assert [row["step"] for row in rows] == [None, 1, None]


@pytest.mark.parametrize(("state", "op", "value", "matched"), [
    ("on", "eq", "on", True), ("21", "gte", 21, True), ("unknown", "lt", 40, None),
    ("inf", "gt", 40, None)])
def test_a_state_is_compared_as_the_predicate_asks(state, op, value, matched):
    assert matches(state, {"op": op, "value": value}) == matched


def test_buckets_numbers_and_moments_are_exact():
    december = datetime(2026, 12, 9, 12, tzinfo=UTC).timestamp()
    assert bounds(december, "month", "UTC") == (
        datetime(2026, 12, 1, tzinfo=UTC).timestamp(), datetime(2027, 1, 1, tzinfo=UTC).timestamp())
    with pytest.raises(AnalysisError, match="month bucket"):
        bounds(december, "year", "UTC")
    with pytest.raises(AnalysisError, match="invalid numeric value"):
        number("5")
    with pytest.raises(ValueError, match="must have a timezone"):
        timestamp("2026-01-01T00:00:00")


def calculation(kind, analysis, *records, transforms=(), approximate=False, days=2, targets=1):
    """What the worker is given for the first days of January."""
    return {
        "kind": kind, "records": [
            {"entity_id": "sensor.example_n0", "start": FIRST.timestamp() + first * 3600,
             "end": FIRST.timestamp() + last * 3600, **fields} for first, last, fields in records],
        "targets": [{"entity_id": f"sensor.example_n{index}", "handle": str(index), "name": "Meter",
                     "unit": "°C"} for index in range(targets)],
        "period": {**interval(days), "timezone": "UTC"},
        "request": {"analysis": analysis, "transforms": list(transforms),
                    "allow_approximation": approximate}}


HIGHEST = {"type": "aggregate", "metrics": ["max"]}
DAILY = {"type": "series", "bucket": "day", "metrics": ["max"]}


@pytest.mark.parametrize(("payload", "refusal"), [
    (calculation("statistics", HIGHEST, targets=5), "exceeds its record budget"),
    (calculation("statistics", DAILY, days=9), "Too many output buckets"),
    (calculation("statistics", HIGHEST, (0, 2, {"max": 1}), (1, 3, {"max": 2})), "overlap"),
    (calculation("statistics", HIGHEST, (47, 49, {"max": 1})), "Requested boundaries cut")])
def test_a_calculation_with_unusable_sources_is_refused(monkeypatch, payload, refusal):
    monkeypatch.setattr("bratan_ai.history_compute.MAX_ROWS", 8)
    assert refusal in json.loads(answer(json.dumps(payload).encode()))["reason"]


def test_a_result_too_large_to_send_is_refused(monkeypatch):
    monkeypatch.setattr("bratan_ai.history_compute.MAX_BYTES", 10)
    payload = calculation("statistics", HIGHEST, (0, 48, {"max": 7}))
    assert "byte limit" in json.loads(answer(json.dumps(payload).encode()))["reason"]


def test_a_calculation_uses_only_what_lies_in_the_period():
    cut = compute(calculation("statistics", HIGHEST, (47, 49, {"max": 7}), (50, 51, {"max": 9}),
                              approximate=True))
    assert cut["approximate"] and cut["rows"][0]["max"] == 7
    endless = compute(calculation("segments", HIGHEST, (0, 1, {"state": "inf"})))
    assert endless["rows"][0]["max"] is None
    changes = compute(calculation(
        "segments", {"type": "transitions", "from_state": None, "to_state": None}))
    assert changes["rows"][0]["count"] is None


def is_(value, op="eq", unit=None):
    return {"op": op, "value": value, "unit": unit}


def listed(predicate, *states, transforms=(), targets=1, latest=None):
    """When something held in the first two days: the hours of the recorded states go in, those of
    the occurrences come out."""
    def hour(moment):
        return (datetime.fromisoformat(moment) - FIRST) / timedelta(hours=1)

    result = compute(calculation(
        "segments", {"type": "occurrences", "predicate": predicate, "latest": latest},
        *((first, last, {"state": state}) for first, last, state in states),
        transforms=transforms, targets=targets))
    return [{**{key: value for key, value in row.items() if key not in ("target", "name")},
             "start": hour(row["start"]), "end": hour(row["end"]),
             "duration_seconds": row["duration_seconds"] / 3600} for row in result["rows"]]


def held(first, last, state, **more):
    return {"state": state, "start": first, "end": last, "duration_seconds": last - first} | more


GONE = "unavailable"


@pytest.mark.parametrize(("predicate", "states", "found"), [
    (is_("on"), [(0, 1, "off"), (1, 2, "on"), (2, 3, "off"), (3, 5, "on"), (5, 48, "off")],
     [held(3, 5, "on"), held(1, 2, "on")]),
    # A device that was away for a while did the same before and after, as far as is known.
    (is_("on"), [(0, 1, "off"), (1, 2, "on"), (2, 3, GONE), (3, 4, "on"), (4, 48, "off")],
     [held(1, 4, "on", duration_seconds=2, unknown_seconds=3600)]),
    (is_("on"), [(0, 1, "off"), (1, 2, "on"), (3, 4, "on"), (4, 5, ""), (5, 6, "on"),
                 (6, 48, "off")], [held(1, 6, "on", duration_seconds=3, unknown_seconds=7200)]),
    (is_("on"), [(0, 1, "on"), (1, 2, GONE), (2, 48, "off")],
     [held(0, 1, "on", may_have_begun_earlier=True, may_have_ended_later=True)]),
    (is_("on"), [(0, 1, "off"), (1, 2, GONE), (2, 3, "on"), (3, 48, GONE)],
     [held(2, 3, "on", may_have_begun_earlier=True, may_have_ended_later=True)]),
    (is_("on"), [(0, 1, "off"), (1, 48, "on")], [held(1, 48, "on", continues=True)]),
    (is_("on"), [(0, 48, "off")], []),
    # Several states can hold, and then none of them is named.
    (is_("home", "ne"), [(0, 1, "home"), (1, 2, "work"), (2, 3, "gym"), (3, 48, "home")],
     [{key: value for key, value in held(1, 3, "").items() if key != "state"}]),
    (is_(25, "gt", "°C"), [(0, 1, "20"), (1, 2, "26"), (2, 3, "none"), (3, 4, "26"), (4, 48, "9")],
     [held(1, 4, "26", duration_seconds=2, unknown_seconds=3600)]),
    (is_(GONE), [(0, 1, "on"), (1, 2, GONE), (2, 48, "on")], [held(1, 2, GONE)]),
    # Without a condition each state is one, a missing one too.
    (None, [(0, 1, "off"), (1, 2, GONE), (2, 48, "off")],
     [held(2, 48, "off", continues=True), held(1, 2, GONE),
      held(0, 1, "off", may_have_begun_earlier=True)])])
def test_occurrences_say_when_something_held(predicate, states, found):
    assert listed(predicate, *states) == found


def test_occurrences_are_filtered_and_ranked_like_other_rows():
    states = [(0, 1, "off"), (1, 2, "on"), (2, 3, "off"), (3, 5, "on"), (5, 6, "off"), (6, 9, "on"),
              (9, 48, "off")]
    longest = {"op": "top_k", "by": "duration_seconds", "order": "descending", "k": 1}
    short = {"op": "filter", "column": "duration_seconds", "op_compare": "lt", "value": 9000}
    assert listed(is_("on"), *states, transforms=[longest]) == [held(6, 9, "on")]
    assert listed(is_("on"), *states, transforms=[short]) == [held(3, 5, "on"), held(1, 2, "on")]
    # A device without records, the second one here, has none.
    assert listed(is_("on"), *states, latest=1, targets=2) == [held(6, 9, "on")]


@pytest.mark.parametrize("platform", ["linux", "darwin"])
@pytest.mark.parametrize("hard", [resource.RLIM_INFINITY, 1])
def test_the_worker_answers_each_calculation_within_its_limits(monkeypatch, platform, hard):
    def framed(body):
        return len(body).to_bytes(FRAME, "big") + body

    asked = [json.dumps(calculation("statistics", HIGHEST, (0, 48, {"max": 7}))).encode(), b"{"]
    stdin = io.BytesIO(b"".join(map(framed, asked)) + (2**30).to_bytes(FRAME, "big") + b"rest")
    stdout, limits = io.BytesIO(), []
    monkeypatch.setattr("bratan_ai.history_compute.sys", SimpleNamespace(
        platform=platform, stdin=SimpleNamespace(buffer=stdin),
        stdout=SimpleNamespace(buffer=stdout)))
    monkeypatch.setattr(resource, "getrlimit", lambda _: (0, hard))
    monkeypatch.setattr(resource, "setrlimit", lambda *limit: limits.append(limit))
    serve()
    assert stdout.getvalue() == b"".join(framed(answer(body)) for body in asked)
    assert stdin.read() == b"rest"  # One too large ends the worker.
    kinds = [kind for kind, _ in limits]
    assert kinds == [resource.RLIMIT_AS] * (platform == "linux") + [resource.RLIMIT_CPU] * 2
    if hard == 1:
        assert limits[-1][1] == (1, 1)


async def analyzed(tmp_path, home=None, engine=None, **request):
    """The answer to one query about the first thermometer."""
    home, journal, thread, handles = setup(tmp_path, home=home)
    engine = engine or HistoryAnalysis(home, journal, "reader", thread)
    return await engine.analyze(query(next(iter(handles)), **request), handles)


def segment(first, last, state="21"):
    return {"start": (FIRST + timedelta(minutes=first)).isoformat(),
            "end": (FIRST + timedelta(minutes=last)).isoformat(), "state": state}


def minutes(first, last):
    return {"type": "interval", "start": segment(first, last)["start"],
            "end": segment(first, last)["end"]}


THERMOMETER = "sensor.example_temperature"


@pytest.mark.parametrize(("request_changes", "home_changes", "refusal"), [
    ({"period": {"type": "all_available"}}, {}, "Give an explicit period"),
    ({"period": minutes(30, 90), "analysis": {"type": "series", "bucket": "hour",
                                             "metrics": ["change"]}}, {}, "hour-aligned dates"),
    ({"period": minutes(30, 150), "analysis": HIGHEST},
     {"unit": "°F", "segments": [segment(30, 60)]}, "Boundary history and statistics use"),
    ({"analysis": HIGHEST}, {"unit": "°F", "segments": [segment(30, 60)]},
     "Recent history and statistics have"),
    ({}, {"rows": [{"entity_id": "sensor.example_unrelated", "start": 0, "end": 3_600_000}]},
     "unrelated entity"),
    ({}, {"rows": []}, "No applicable records"),
    ({"analysis": {"type": "transitions", "from_state": None, "to_state": None}},
     {"segments": [segment(0, 1)] * 1002}, "bounded source limit"),
    ({"analysis": {"type": "transitions", "from_state": None, "to_state": None}},
     {"segments": [segment(0, 2), segment(1, 3)]}, "overlapping raw history"),
])
def test_history_that_cannot_answer_says_why(tmp_path, request_changes, home_changes, refusal):
    home = Home()
    plain = home.statistics

    async def statistics(*arguments, **options):
        found = await plain(*arguments, **options)
        if "rows" in home_changes:
            found["rows"] = home_changes["rows"]
        for row in found["metadata"]:
            row["unit"] = home_changes.get("unit", row["unit"])
        return found

    home.analysis_statistics.side_effect = statistics
    home.analysis_segments.return_value = {THERMOMETER: home_changes.get("segments", [])}
    result = asyncio.run(analyzed(tmp_path, home, **request_changes))
    assert result["status"] in ("needs_narrowing", "insufficient_data")
    assert refusal in result["reason"]


def test_when_something_last_happened_needs_no_dates(tmp_path):
    async def scenario():
        home, journal, thread, handles = setup(tmp_path)
        home.analysis_segments.return_value = {THERMOMETER: [
            segment(minute, minute + 1, "30" if minute % 2 else "20") for minute in range(100)]}
        engine = HistoryAnalysis(home, journal, "reader", thread)
        warm = {"type": "occurrences", "predicate": is_(25, "gt", "°C"), "latest": None}
        first = await engine.analyze(query(
            next(iter(handles)), period={"type": "all_available"}, analysis=warm), handles)
        (_, start, _), _ = home.analysis_segments.await_args
        assert datetime.fromisoformat(start) == datetime(1970, 1, 1, tzinfo=UTC)
        assert first["status"] == "ok" and first["row_count"] == 50 and first["next_offset"] == 40
        assert first["rows"][0]["start"] == segment(99, 100)["start"]
        assert first["effective_period"]["start"] == FIRST.isoformat()
        covered, until = first["coverage"]["targets"][0], first["requested_period"]["end"]
        assert covered["represented_seconds"] == 6000
        assert covered["requested_seconds"] == pytest.approx(timestamp(until) - FIRST.timestamp())
        earliest = {"op": "sort", "by": "start", "order": "ascending"}
        turned = await engine.analyze(follow(first["result_ref"], transforms=[earliest]), handles)
        assert turned["rows"][0]["start"] == segment(1, 2)["start"]
        last = await engine.analyze(
            follow(first["result_ref"], analysis={**warm, "latest": 1}), handles)
        assert last["rows"] == first["rows"][:1] and last["next_offset"] is None
        other_unit = await engine.analyze(follow(first["result_ref"], analysis={
            **warm, "predicate": is_(77, "gt", "°F")}), handles)
        assert "display unit" in other_unit["reason"]
        assert home.analysis_segments.await_count == 1  # The rest came from what was read.

    asyncio.run(scenario())


@pytest.mark.parametrize(("period", "highest"), [(minutes(10, 20), 21), (interval(1), 31)])
def test_what_statistics_do_not_hold_yet_comes_from_raw_history(tmp_path, period, highest):
    home = Home()
    home.analysis_segments.return_value = {THERMOMETER: [
        segment(0, 5, "unavailable"), segment(10, 20, "21"), segment(1390, 1440, "31")]}
    result = asyncio.run(analyzed(tmp_path, home, period=period, analysis=HIGHEST))
    assert result["status"] == "ok" and result["rows"][0]["max"] == highest


@pytest.mark.parametrize(("limit", "value", "refusal"), [
    ("fetches", 12, "query budget is exhausted"), ("MAX_BYTES", 100, "record or byte budget")])
def test_a_history_query_keeps_to_its_budget(tmp_path, monkeypatch, limit, value, refusal):
    home, journal, thread, _ = setup(tmp_path)
    engine = HistoryAnalysis(home, journal, "reader", thread)
    if limit == "fetches":
        engine.fetches = value
    else:
        monkeypatch.setattr("bratan_ai.history.MAX_BYTES", value)
    result = asyncio.run(analyzed(tmp_path / "other", engine=engine))
    assert refusal in result["reason"]
    with pytest.raises(AnalysisError, match="local byte budget"):
        monkeypatch.setattr("bratan_ai.history.MAX_BYTES", 1)
        asyncio.run(engine.calculate({}))


def test_an_approximate_result_does_not_answer_an_exact_question(tmp_path):
    async def scenario():
        home, _, _, handles = setup(tmp_path)
        engine = HistoryAnalysis(home, None, "reader", None)
        rough = await engine.analyze(query(
            next(iter(handles)), period=minutes(30, 150), allow_approximation=True), handles)
        assert rough["status"] == "ok", rough
        exact = await engine.analyze(
            follow(rough["result_ref"], allow_approximation=False), handles)
        assert not exact["execution"]["cache_hit"]
        for arguments in ({"result_ref": rough["result_ref"], "offset": -1}, {"result_ref": 7}):
            with pytest.raises(AppError):
                engine.read(arguments)
        home.analysis_statistics.side_effect = AppError("Not allowed.", 403)
        with pytest.raises(AppError, match="Not allowed"):
            await engine.analyze(query(next(iter(handles))), handles)

    asyncio.run(scenario())


def test_a_live_session_keeps_only_recent_results():
    engine = HistoryAnalysis(Home(), None, "reader", None)
    first = engine.save({}, {"rows": "x" * 7_000_000})
    second = engine.save({}, {"rows": "x" * 7_000_000})
    assert engine.memory[first] == ({}, None) and engine.memory[second][1]
    for _ in range(40):
        engine.save({}, None)
    assert len(engine.memory) == 40 and first not in engine.memory


@pytest.mark.parametrize("closing", [False, True])
def test_a_worker_that_answers_too_much_or_does_not_end_is_killed(monkeypatch, closing):
    monkeypatch.undo()

    async def scenario():
        ended = asyncio.Event()
        process = SimpleNamespace(
            returncode=None, kill=ended.set, wait=ended.wait,
            stdin=SimpleNamespace(write=Mock(), drain=AsyncMock(), close=Mock()),
            stdout=SimpleNamespace(readexactly=AsyncMock(return_value=b"\xff" * FRAME)))
        worker = ComputeWorker(0.01)
        worker.process = process
        if closing:
            await worker.close()
        else:
            with pytest.raises(AnalysisError, match="exceeds its byte limit"):
                await worker.run(b"{}")
        assert ended.is_set() and worker.process is None

    asyncio.run(scenario())


def test_a_result_that_was_never_saved_cannot_be_read(tmp_path):
    tools = HomeTools(Home(), Store(tmp_path), "reader")
    with pytest.raises(AppError):
        asyncio.run(tools.read_history_result({"result_id": "gone"}))
