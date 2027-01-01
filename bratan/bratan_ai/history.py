"""History planning, scoped durable results and bounded source reads."""

import asyncio
import json
import math
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .errors import AppError
from .history_compute import (
    CPU_SECONDS,
    FRAME,
    MAX_BYTES,
    MAX_ROWS,
    METRICS,
    AnalysisError,
    number,
    timestamp,
)
from .journal import utcnow
from .toolkit import NULL_STRING, OFFSET, STRING, Tool, enum, function, object_schema

MAX_TARGETS = 4
TURN_SOURCE_ROWS = 16_384
MAX_OUTPUT_BYTES = 10_000
MAX_OUTPUT_ROWS = 40
CACHE_BYTES = 48_000_000
SOURCE_SECONDS = 10  # For one reading, with the wait for another to end.
EVER = datetime.fromtimestamp(0, UTC).isoformat()  # Before anything that is recorded.


INTEGER = {"type": "integer"}
VALUE = {"type": ["number", "string"]}
PREDICATE = object_schema(
    {"op": enum("eq", "ne", "lt", "lte", "gt", "gte"), "value": VALUE, "unit": NULL_STRING}
)
PERIODS = [
    object_schema({"type": enum("all_available")}),
    object_schema({"type": enum("interval"), "start": STRING, "end": NULL_STRING}),
    object_schema({"type": enum("rolling"), "hours": {"type": "number", "exclusiveMinimum": 0}}),
    object_schema(
        {
            "type": enum("calendar"),
            "unit": enum("hour", "day", "week", "month", "year"),
            "offset": INTEGER,
            "timezone": NULL_STRING,
        }
    ),
]
ANALYSES = [
    object_schema(
        {"type": enum("aggregate"), "metrics": {"type": "array", "items": enum(*sorted(METRICS))}}
    ),
    object_schema(
        {
            "type": enum("series"),
            "bucket": enum("5minute", "hour", "day", "week", "month"),
            "metrics": {"type": "array", "items": enum(*sorted(METRICS))},
        }
    ),
    object_schema({"type": enum("duration"), "predicate": PREDICATE}),
    object_schema({
        "type": enum("occurrences"), "predicate": {"anyOf": [{"type": "null"}, PREDICATE]},
        "latest": {"type": ["integer", "null"], "minimum": 1, "maximum": 100,
                   "description": "How many of each target, 1 for the last time; null for all."}}),
    object_schema(
        {"type": enum("transitions"), "from_state": NULL_STRING, "to_state": NULL_STRING}
    ),
]
ORDER = enum("ascending", "descending")
TRANSFORMS = [
    object_schema({"op": enum("subtract"), "left": STRING, "right": STRING, "as": STRING}),
    object_schema({"op": enum("sort"), "by": STRING, "order": ORDER}),
    object_schema(
        {
            "op": enum("top_k"),
            "by": STRING,
            "order": ORDER,
            "k": {"type": "integer", "minimum": 1, "maximum": 100},
        }
    ),
    object_schema(
        {
            "op": enum("filter"),
            "column": STRING,
            "op_compare": enum("eq", "ne", "lt", "lte", "gt", "gte"),
            "value": VALUE,
        }
    ),
    object_schema(
        {
            "op": enum("rolling_mean"),
            "column": STRING,
            "window": {"type": "integer", "minimum": 1, "maximum": 168},
            "as": STRING,
        }
    ),
    object_schema({"op": enum("difference"), "column": STRING, "as": STRING}),
    object_schema(
        {"op": enum("compare"), "column": STRING, "left": STRING, "right": STRING, "as": STRING}
    ),
]
PURPOSE = ("what devices and sensors at home showed earlier: when something happened, how often, a "
           "minimum, a maximum or a trend")
HISTORY_TOOLS = (
    Tool(
        function(
            "analyze_history",
            "Analyze discovered entities' history with aggregate, series, "
            "duration, occurrences or transitions. "
            "Targets accept returned entity_ handles or exact discovered "
            "entity_id values; prefer handles. "
            "Choose an explicit period; calendar periods use HA's timezone "
            "(offset -1 means previous period). "
            "min/max/mean use retained HA statistics; bounded min/max can fall back to raw states. "
            "last returns the numeric raw state immediately before the period "
            "ends, or null if unknown; "
            "use last for a past daily/resetting counter, not max or transitions. "
            "time_mean integrates numeric raw state durations; change is "
            "meter consumption from recorded sums. duration returns seconds "
            "matching a predicate (supply the "
            "display unit for numeric thresholds); transitions counts actual "
            "from/to changes, not an initial state; occurrences lists when a predicate "
            "held, or with null each state, with start, end and duration_seconds, the "
            "latest first. "
            "Transforms run after the base analysis: subtract, compare "
            "targets, difference, rolling_mean (window "
            "in consecutive buckets), filter, sort, top_k. Nulls stay "
            "unknown. For a follow-up, pass previous_result "
            "and null for unchanged targets/period/analysis/transforms. A "
            "supplied transforms array REPLACES the "
            "previous pipeline over its FULL BASE data, never over a "
            "truncated preview or top-k subset. [] clears "
            "transforms. Period bounds stay frozen unless replaced or "
            "refresh=true. Read status, coverage and "
            "accuracy; never treat requested dates as retention. Limits may "
            "require a narrower request; never "
            "silently change dates or precision. Results and unsuccessful "
            "valid requests have durable result_ref "
            "handles within this thread. Exact occurrence times are unavailable from statistics.",
            {
                "previous_result": NULL_STRING,
                "targets": {
                    "type": ["array", "null"],
                    "items": STRING,
                    "maxItems": MAX_TARGETS,
                    "description": "Entity handles or exact entity_id values from the "
                    "catalog/find_entities. Null inherits previous_result targets.",
                },
                "period": {"anyOf": [{"type": "null"}, *PERIODS]},
                "analysis": {"anyOf": [{"type": "null"}, *ANALYSES]},
                "transforms": {
                    "type": ["array", "null"],
                    "maxItems": 8,
                    "items": {"anyOf": TRANSFORMS},
                },
                "allow_approximation": {"type": ["boolean", "null"]},
                "refresh": {"type": "boolean"},
            },
        ),
        requires=("history",), purpose=PURPOSE, brings=("read_home",), home=True,
    ),
    Tool(
        function(
            "read_history_result",
            "Read a saved analysis result or the next page using result_ref "
            "and next_offset. "
            "No new HA query occurs. For corrections or another calculation, "
            "use analyze_history(previous_result=ref). "
            "Offsets index the complete computed result; coverage and the "
            "original request accompany every page.",
            {"result_ref": STRING, "offset": OFFSET},
        ),
        requires=("history",), purpose=PURPOSE, home=True,
    ),
)


def state_number(state) -> float | None:
    """A numeric state as a finite number; None for text states such as unavailable."""
    try:
        value = float(state)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def validate_object(value, choices):
    if not isinstance(value, dict):
        raise AnalysisError("unsupported", "Choose a structured history operation.")
    selector = "op" if "op" in value else "type"
    definition = next(
        (
            choice
            for choice in choices
            if value.get(selector) in choice["properties"][selector]["enum"]
        ),
        None,
    )
    if definition is None or set(value) != set(definition["properties"]):
        raise AnalysisError(
            "unsupported", "Use the fields defined for the selected history operation."
        )
    for key, description in definition["properties"].items():
        item = value[key]
        types = description.get("type") or [one["type"] for one in description["anyOf"]]
        types = types if isinstance(types, list) else [types]
        valid = (
            (item is None and "null" in types)
            or (isinstance(item, str) and "string" in types)
            or (type(item) is int and "integer" in types)
            or (type(item) in (float, int) and "number" in types and math.isfinite(item))
            or (type(item) is bool and "boolean" in types)
            or (isinstance(item, list) and "array" in types)
            or (isinstance(item, dict) and "object" in types)
        )
        if not valid or ("enum" in description and item not in description["enum"]):
            raise AnalysisError("unsupported", "Invalid value for history field " + key + ".")
        if isinstance(item, str) and len(item) > 160:
            raise AnalysisError("unsupported", "History arguments must be short strings.")
        if type(item) in (float, int) and (
            item < description.get("minimum", -math.inf)
            or item > description.get("maximum", math.inf)
            or item <= description.get("exclusiveMinimum", -math.inf)
        ):
            raise AnalysisError("unsupported", "History argument is outside the allowed range.")


def validate_request(request: dict, arguments: dict) -> None:
    """Check a history request completed from a previous one; raises AnalysisError."""
    if (
        not isinstance(request["targets"], list)
        or not 1 <= len(request["targets"]) <= MAX_TARGETS
        or any(not isinstance(t, str) for t in request["targets"])
        or len(set(request["targets"])) != len(request["targets"])
    ):
        raise AnalysisError(
            "unsupported", "Choose one to four distinct discovered entity handles."
        )
    if (
        type(request["allow_approximation"]) is not bool
        or type(arguments.get("refresh", False)) is not bool
    ):
        raise AnalysisError("unsupported", "Use boolean accuracy and refresh flags.")
    validate_object(request["period"], PERIODS)
    validate_object(request["analysis"], ANALYSES)
    analysis = request["analysis"]
    if "metrics" in analysis and (
        not analysis["metrics"]
        or len(analysis["metrics"]) > 6
        or any(m not in METRICS for m in analysis["metrics"])
    ):
        raise AnalysisError("unsupported", "Choose supported numeric metrics.")
    if set(analysis.get("metrics", [])) & {"last", "time_mean"} and set(
        analysis["metrics"]
    ) & {"mean", "change"}:
        raise AnalysisError(
            "unsupported", "Analyze raw-state metrics separately from compiled mean/change."
        )
    if predicate := analysis.get("predicate"):
        validate_object(predicate, [PREDICATE])
        if isinstance(predicate["value"], str) and predicate["op"] not in {"eq", "ne"}:
            raise AnalysisError("unsupported", "State strings support eq and ne only.")
    if not isinstance(request["transforms"], list) or len(request["transforms"]) > 8:
        raise AnalysisError("unsupported", "Use at most eight history transformations.")
    for operation in request["transforms"]:
        validate_object(operation, TRANSFORMS)
    if len(json.dumps(request).encode()) > 6000:
        raise AnalysisError("unsupported", "The history request is too large.")


def saved_source(data: dict) -> dict:
    """The part of a saved result that a follow-up computes from again."""
    return {key: data[key]
            for key in ("kind", "records", "metrics", "resolution", "estimated_source_rows")}


def keep_units(targets: list[dict], saved: dict) -> None:
    """Saved rows keep the units they were read in."""
    for target in targets:
        target["unit"] = saved[target["handle"]]["unit"]


def resolve_period(period, home_timezone, now=None):
    now = now or datetime.now(UTC)
    timezone = period.get("timezone") or home_timezone
    if timezone == "home":
        timezone = home_timezone
    try:
        tz = ZoneInfo(timezone)
        kind = period["type"]
        if kind == "all_available":
            first, last = None, now
        elif kind == "interval":
            first = datetime.fromisoformat(period["start"])
            last = datetime.fromisoformat(period["end"]) if period["end"] else now
        elif kind == "rolling":
            first, last = now - timedelta(hours=period["hours"]), now
        else:
            unit, offset = period["unit"], period["offset"]
            local = now.astimezone(tz)
            if unit == "hour":
                first = local.replace(minute=0, second=0, microsecond=0).astimezone(
                    UTC
                ) + timedelta(hours=offset)
                last = first + timedelta(hours=1)
            else:
                first = local.replace(hour=0, minute=0, second=0, microsecond=0)
                if unit == "day":
                    first += timedelta(days=offset)
                    last = first + timedelta(days=1)
                elif unit == "week":
                    first += timedelta(days=-first.weekday() + offset * 7)
                    last = first + timedelta(days=7)
                else:
                    month = (
                        first.year * 12
                        + first.month
                        - 1
                        + (offset * 12 if unit == "year" else offset)
                    )
                    year, month = divmod(month, 12)
                    first = first.replace(
                        year=year, month=1 if unit == "year" else month + 1, day=1
                    )
                    last = (
                        first.replace(year=year + 1)
                        if unit == "year"
                        else first.replace(
                            year=year + (month == 11), month=month % 12 + 2 if month < 11 else 1
                        )
                    )
            last = min(last.astimezone(UTC), now)
        if (
            first is not None
            and (not first.tzinfo or first.astimezone(UTC) >= last.astimezone(UTC))
            or not last.tzinfo
            or last > now + timedelta(seconds=1)
        ):
            raise ValueError
        return {
            "start": first.astimezone(UTC).isoformat() if first else None,
            "end": last.astimezone(UTC).isoformat(),
            "timezone": timezone,
        }
    except (ValueError, TypeError, OverflowError, ZoneInfoNotFoundError) as error:
        raise AnalysisError(
            "unsupported",
            "Use valid timezone-aware dates ending no later than now, "
            "or a current/past calendar period.",
        ) from error


def source_kind(period, analysis):
    if "metrics" not in analysis or set(analysis["metrics"]) & {
        "time_mean",
        "last",
    }:
        return "segments"
    aligned = period["start"] is None or all(
        timestamp(period[key]) % 3600 == 0 for key in ("start", "end")
    )
    return "summary" if analysis["type"] == "aggregate" and aligned else "statistics"


class ComputeWorker:
    """The history_compute process, kept between calculations and used by one at a time. A
    calculation that overruns, fails or is cancelled ends the process; the next one starts
    another. Starting Python for each calculation cost more than most calculations."""

    SCRIPT = Path(__file__).with_name("history_compute.py")

    def __init__(self, seconds: float = CPU_SECONDS):
        self.seconds = seconds
        self.lock = asyncio.Lock()
        self.process = None

    async def run(self, body: bytes) -> bytes:
        async with self.lock:
            process = self.process
            if process is None or process.returncode is not None:
                process = self.process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    str(self.SCRIPT),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
            try:
                async with asyncio.timeout(self.seconds):
                    process.stdin.write(len(body).to_bytes(FRAME, "big") + body)
                    await process.stdin.drain()
                    size = int.from_bytes(await process.stdout.readexactly(FRAME), "big")
                    if size > MAX_BYTES:
                        raise AnalysisError(
                            "needs_narrowing", "The computed dataset exceeds its byte limit."
                        )
                    return await process.stdout.readexactly(size)
            except TimeoutError as error:
                await self.stop()
                raise AnalysisError(
                    "needs_narrowing", "The isolated computation exceeded its time budget."
                ) from error
            except (asyncio.IncompleteReadError, ConnectionError) as error:
                await self.stop()  # The worker ended mid-calculation: it overran a limit.
                raise AnalysisError(
                    "needs_narrowing", "The isolated computation exceeded its resource limits."
                ) from error
            except BaseException:
                await self.stop()
                raise

    async def stop(self) -> None:
        """End the process now; a calculation in progress is abandoned."""
        process, self.process = self.process, None
        if process is not None:
            if process.returncode is None:
                process.kill()
            await process.wait()

    async def close(self) -> None:
        """End the process once a calculation in progress has finished."""
        async with self.lock:
            process = self.process
            if process is not None and process.returncode is None:
                process.stdin.close()
                try:
                    async with asyncio.timeout(self.seconds):
                        await process.wait()
                except TimeoutError:
                    pass
            await self.stop()


class HistoryAnalysis:
    def __init__(self, home, journal, user, thread_id, memory=None, worker=None):
        self.home, self.journal, self.user, self.thread_id = home, journal, user, thread_id
        self.memory = memory if memory is not None else {}
        self.compute_worker = worker
        self.remaining = TURN_SOURCE_ROWS
        self.fetches = 0

    def load(self, ref):
        if not isinstance(ref, str) or len(ref) > 64:
            raise AppError("Choose a saved result reference.", 404)
        if not self.journal or not self.thread_id:
            if ref not in self.memory:
                raise AppError("This result is unavailable in the current live session.", 404)
            return self.memory[ref]
        with self.journal.store.connect() as db:
            self.journal.access(db, self.thread_id, self.user, active=True)
            row = db.execute(
                "SELECT * FROM history_result WHERE id=? AND thread_id=?", (ref, self.thread_id)
            ).fetchone()
            if not row:
                raise AppError("This history result is unavailable in this conversation.", 404)
            return json.loads(row["metadata"]), json.loads(row["data"]) if row["data"] else None

    def save(self, meta, data):
        ref = "history_" + uuid4().hex
        if not self.journal or not self.thread_id:
            self.memory[ref] = (meta, data)
            used = 0
            for key in reversed(list(self.memory)):
                saved_meta, saved_data = self.memory[key]
                used += len(json.dumps(saved_data).encode()) if saved_data else 0
                if used > 12_000_000:
                    self.memory[key] = (saved_meta, None)
            while len(self.memory) > 40:
                self.memory.pop(next(iter(self.memory)))
            return ref
        encoded = (
            json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            if data
            else None
        )
        with self.journal.store.connect() as db:
            self.journal.access(db, self.thread_id, self.user, active=True)
            db.execute(
                "INSERT INTO history_result VALUES(?,?,?,?,?,?)",
                (
                    ref,
                    self.thread_id,
                    utcnow(),
                    json.dumps(meta, ensure_ascii=False),
                    encoded,
                    len(encoded.encode()) if encoded else 0,
                ),
            )
            used = 0
            for row in db.execute(
                "SELECT id,data_bytes AS size FROM history_result "
                "WHERE data IS NOT NULL ORDER BY created DESC"
            ).fetchall():
                used += row["size"]
                if used > CACHE_BYTES:
                    db.execute(
                        "UPDATE history_result SET data=NULL,data_bytes=0 WHERE id=?", (row["id"],)
                    )
        return ref

    @staticmethod
    def page(ref, meta, data, offset=0):
        rows = data["computed"]["rows"] if data else []
        result = {
            "status": meta["status"],
            "result_ref": ref,
            "request": meta["request"],
            "requested_period": meta["period"],
            "targets": meta["targets"],
            "coverage": meta.get("coverage", {"status": "unknown"}),
            "effective_period": meta.get("effective_period", {"start": None, "end": None}),
            "accuracy": meta.get("accuracy", {}),
            "limitations": meta.get("limitations", []),
            "execution": meta.get("execution", {}),
            "input_truncated": False,
            "row_count": len(rows),
            "rows": [],
            "offset": offset,
            "next_offset": None,
            "output_truncated": False,
        }
        if meta.get("reason"):
            result["reason"] = meta["reason"]
        if data is None and meta["status"] == "ok":
            result.update(
                status="expired",
                reason="The cached data was evicted; the saved request remains. "
                "Use analyze_history with this previous_result to rerun its frozen period.",
            )
        for row in rows[offset : offset + MAX_OUTPUT_ROWS]:
            result["rows"].append(row)
            if len(json.dumps(result, ensure_ascii=False).encode()) > MAX_OUTPUT_BYTES - 200:
                result["rows"].pop()
                break
        if offset + len(result["rows"]) < len(rows):
            result["next_offset"] = offset + len(result["rows"])
            result["output_truncated"] = True
        return result

    def read(self, arguments):
        offset = arguments.get("offset")
        if offset is None:
            offset = 0
        if type(offset) is not int or not 0 <= offset <= MAX_ROWS:
            raise AppError("Choose a valid history result offset.")
        meta, data = self.load(arguments.get("result_ref"))
        return self.page(arguments["result_ref"], meta, data, offset)

    async def calculate(self, payload):
        """Run a calculation in the isolated worker: the app's, or one of its own without it."""
        body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        if len(body) > MAX_BYTES:
            raise AnalysisError(
                "needs_narrowing", "The prepared history exceeds the local byte budget."
            )
        if self.compute_worker is not None:
            output = await self.compute_worker.run(body)
        else:
            worker = ComputeWorker()
            try:
                output = await worker.run(body)
            finally:
                await worker.close()
        result = json.loads(output)
        if "status" in result:
            raise AnalysisError(result["status"], result["reason"])
        return result

    def previous_source(self, previous, request, period, targets, kind, metrics):
        if not previous or not previous[1]:
            return None
        meta, data = previous
        if data["computed"]["approximate"] and not request["allow_approximation"]:
            return None
        if (
            meta["period"] == period
            and [t["identity"] for t in meta["targets"]] == [t["identity"] for t in targets]
            and (
                data["kind"] == kind
                or data["kind"] == "segments"
                and set(metrics) <= {"min", "max", "last", "time_mean"}
            )
            and (data["kind"] == "segments" or set(metrics) <= set(data["metrics"]))
            and not (
                request["analysis"].get("bucket") == "5minute" and data["resolution"] != "5minute"
            )
        ):
            return data
        return None

    async def source(
        self, entities, targets, period, analysis, allow_approximation=False, *, force_raw=False
    ):
        first = timestamp(period["start"]) if period["start"] else None
        last = timestamp(period["end"])
        raw = force_raw or source_kind(period, analysis) == "segments"
        kind = "segments" if raw else source_kind(period, analysis)
        metrics = analysis.get("metrics", [])
        resolution = "5minute" if analysis.get("bucket") == "5minute" else "hour"
        if kind == "statistics" and first is None:
            raise AnalysisError(
                "needs_narrowing",
                "All-available is not supported for a series of statistics. "
                "Give an explicit period.",
            )
        step = 300 if resolution == "5minute" else 3600
        edges = []
        if kind == "statistics" and not allow_approximation:
            head, tail = math.ceil(first / step) * step, math.floor(last / step) * step
            if head >= tail and first // step == (last - 0.000001) // step:
                edges = [(first, last)]
            else:
                if head > first:
                    edges.append((first, min(head, last)))
                if tail < last:
                    edges.append((max(tail, first), last))
            if edges and "change" in metrics:
                raise AnalysisError(
                    "insufficient_data",
                    "A change series requires completed statistics intervals. "
                    "Choose hour-aligned dates; raw meter values cannot replace accumulated sums.",
                )
        estimate = (
            1001 * len(entities)
            if raw
            else (math.ceil((last - first) / step) + 2 + 1001 * len(edges)) * len(entities)
            if kind == "statistics"
            else 0
        )
        if estimate > min(MAX_ROWS, self.remaining):
            raise AnalysisError(
                "needs_narrowing",
                f"The source estimate is {estimate} records, over the "
                "interactive budget. Reduce targets or the period. A coarser output bucket "
                "does not reduce HA's hourly source scan.",
            )
        if self.fetches + len(entities) + 3 > 12:
            raise AnalysisError(
                "needs_narrowing", "The turn's Home Assistant query budget is exhausted."
            )
        self.remaining -= estimate
        self.fetches += len(entities) + 3
        gate = self.home.recorder_gate
        async with asyncio.timeout(SOURCE_SECONDS), gate.lock:
            if gate.resting():
                raise AnalysisError(
                    "insufficient_data",
                    "Home Assistant just failed to read its history. Try again in half a minute.",
                )
            if raw:
                records = self.segments(await self.home.analysis_segments(
                    entities, period["start"] or EVER, period["end"]))
            else:
                read_start, read_end = period["start"], period["end"]
                if kind == "statistics":
                    read_start = datetime.fromtimestamp(
                        (math.floor if allow_approximation else math.ceil)(first / step) * step, UTC
                    ).isoformat()
                    read_end = datetime.fromtimestamp(
                        (math.ceil if allow_approximation else math.floor)(last / step) * step, UTC
                    ).isoformat()
                if kind == "statistics" and timestamp(read_start) >= timestamp(read_end):
                    body = {
                        "rows": [],
                        "metadata": [{"entity_id": e.id, "unit": e.unit} for e in entities],
                    }
                else:
                    body = await self.home.analysis_statistics(
                        entities,
                        read_start,
                        read_end,
                        metrics,
                        resolution=resolution if kind == "statistics" else None,
                    )
                for target in targets:
                    target["unit"] = next(
                        row["unit"]
                        for row in body["metadata"]
                        if row["entity_id"] == target["entity_id"]
                    )
                records = body["rows"]
                if kind == "summary" and any(
                    not any(row.get(m) is not None for m in metrics) for row in records
                ):
                    raise AnalysisError(
                        "insufficient_data",
                        "Compiled statistics are missing for a requested "
                        "target. Recent states alone cannot establish all-time extrema.",
                    )
                if kind == "statistics":
                    records = [
                        {
                            **row,
                            "start": number(row["start"]) / 1000,
                            "end": number(row["end"]) / 1000,
                        }
                        for row in records
                    ]
                    for edge_first, edge_last in edges:
                        boundary = self.segments(
                            await self.home.analysis_segments(
                                entities,
                                datetime.fromtimestamp(edge_first, UTC).isoformat(),
                                datetime.fromtimestamp(edge_last, UTC).isoformat(),
                            )
                        )
                        for segment in boundary:
                            target = next(
                                t for t in targets if t["entity_id"] == segment["entity_id"]
                            )
                            entity = next(e for e in entities if e.id == segment["entity_id"])
                            if target["unit"] != entity.unit:
                                raise AnalysisError(
                                    "insufficient_data",
                                    "Boundary history and statistics use different units.",
                                )
                            value = state_number(segment["state"])
                            records.append(
                                {
                                    **segment,
                                    "source_kind": "segments",
                                    "min": value,
                                    "max": value,
                                    "mean": value,
                                }
                            )
                # Fresh states can add an extreme; means/changes remain compiled statistics.
                if kind == "summary" and set(metrics) & {"min", "max"}:
                    recent_start = datetime.fromtimestamp(
                        max(first or last - 3600, last - 3600), UTC
                    ).isoformat()
                    recent = self.segments(
                        await self.home.analysis_segments(entities, recent_start, period["end"])
                    )
                    for row in records:
                        target = next(t for t in targets if t["entity_id"] == row["entity_id"])
                        current = next(e for e in entities if e.id == row["entity_id"])
                        if target["unit"] != current.unit:
                            raise AnalysisError(
                                "insufficient_data",
                                "Recent history and statistics have different units.",
                            )
                        values = [
                            value for segment in recent
                            if segment["entity_id"] == row["entity_id"]
                            and (value := state_number(segment["state"])) is not None
                        ]
                        for metric, choose in (("min", min), ("max", max)):
                            if metric in metrics and values:
                                old = number(row.get(metric))
                                row[metric] = choose([old, *values] if old is not None else values)
        if len(records) > MAX_ROWS or len(json.dumps(records).encode()) > MAX_BYTES:
            raise AnalysisError(
                "needs_narrowing", "The source exceeded its admitted record or byte budget."
            )
        for row in records:
            if row["entity_id"] not in {e.id for e in entities}:
                raise AnalysisError("insufficient_data", "A source returned an unrelated entity.")
            for metric in metrics:
                number(row.get(metric))
            if (
                kind == "statistics"
                and row.get("source_kind") != "segments"
                and (not 0 < row["end"] - row["start"] <= step + 0.001 or row["start"] % step)
            ):
                raise AnalysisError(
                    "insufficient_data",
                    "HA returned intervals incompatible with the requested source resolution.",
                )
        return {
            "kind": kind,
            "records": records,
            "metrics": metrics,
            "resolution": "states"
            if raw
            else resolution
            if kind == "statistics"
            else "HA statistics",
            "estimated_source_rows": estimate if kind != "summary" else None,
        }

    @staticmethod
    def segments(body):
        records = []
        for entity_id, points in body.items():
            if not isinstance(points, list) or len(points) > 1001:
                raise AnalysisError(
                    "needs_narrowing", "Raw history exceeded its bounded source limit."
                )
            previous = None
            for point in points:
                begin, end = timestamp(point["start"]), timestamp(point["end"])
                state = point["state"]
                if (
                    not isinstance(state, str)
                    or len(state) > 255
                    or begin >= end
                    or previous is not None
                    and begin < previous
                ):
                    raise AnalysisError(
                        "insufficient_data", "Invalid or overlapping raw history intervals."
                    )
                previous = end
                records.append({"entity_id": entity_id, "start": begin, "end": end, "state": state})
        return records

    @staticmethod
    def resolve_targets(request: dict, catalog: dict) -> tuple[list, list[dict]]:
        """The entities a request names, by handle or entity_id, and their target records."""
        entities, targets = [], []
        for handle in request["targets"]:
            entity = catalog.get(handle)
            if entity is None:
                entity = next((e for e in catalog.values() if e.id == handle), None)
            if entity is None:
                raise AnalysisError(
                    "unsupported",
                    "The target identifier does not match the supplied catalog. Use "
                    "find_entities and "
                    "copy its handle or exact entity_id. This argument error does not "
                    "establish "
                    "that the sensor or its history is unavailable.",
                )
            handle = next(
                key
                for key, candidate in catalog.items()
                if candidate.identity == entity.identity
            )
            entities.append(entity)
            targets.append(
                {
                    "handle": handle,
                    "identity": entity.identity,
                    "entity_id": entity.id,
                    "name": entity.name,
                    "unit": entity.unit,
                }
            )
        request["targets"] = [target["handle"] for target in targets]
        if len(set(request["targets"])) != len(request["targets"]):
            raise AnalysisError(
                "unsupported", "The target list contains two identifiers for the same entity."
            )
        return entities, targets

    async def analyze(self, arguments, catalog):
        started = time.monotonic()
        previous = (
            self.load(arguments["previous_result"]) if arguments.get("previous_result") else None
        )
        old = previous[0]["request"] if previous else {}
        request = {
            key: arguments.get(key) if arguments.get(key) is not None else old.get(key)
            for key in ("targets", "period", "analysis", "transforms", "allow_approximation")
        }
        request["transforms"] = request["transforms"] or []
        request["allow_approximation"] = (
            request["allow_approximation"] if request["allow_approximation"] is not None else False
        )
        meta = None
        try:
            validate_request(request, arguments)
            analysis = request["analysis"]
            entities, targets = self.resolve_targets(request, catalog)
            saved_targets = {t["handle"]: t for t in previous[0]["targets"]} if previous else {}
            timezone = self.home.clock_context()["timezone"]
            period = (
                previous[0]["period"]
                if previous and arguments.get("period") is None and not arguments.get("refresh")
                else resolve_period(request["period"], timezone)
            )
            meta = {
                "status": "ok",
                "request": request,
                "period": period,
                "targets": targets,
                "limitations": [],
                "execution": {"cache_hit": False},
            }
            unchanged = (
                previous
                and previous[1]
                and all(request[k] == old.get(k) for k in ("targets", "analysis"))
            )
            unchanged = (
                unchanged and period == previous[0]["period"] and not arguments.get("refresh")
            )
            unchanged = unchanged and not (
                previous[0].get("accuracy", {}).get("approximation_used")
                and not request["allow_approximation"]
            )
            if unchanged:
                keep_units(targets, saved_targets)
                self.check_predicate(analysis, targets)
                data = previous[1]
                computed = await self.calculate(
                    {
                        "kind": "base",
                        "records": data["computed"]["base_rows"],
                        "targets": targets,
                        "period": period,
                        "request": request,
                        "coverage": previous[0]["coverage"],
                        "approximate": previous[0]["accuracy"]["approximation_used"],
                    }
                )
                source = saved_source(data)
                meta["limitations"] = list(previous[0]["limitations"])
                meta["execution"]["cache_hit"] = True
            else:
                kind = source_kind(period, analysis)
                source = (
                    None
                    if arguments.get("refresh")
                    else self.previous_source(
                        previous, request, period, targets, kind, analysis.get("metrics", [])
                    )
                )
                if source is None:
                    self.check_predicate(analysis, targets)
                    try:
                        source = await self.source(
                            entities, targets, period, analysis, request["allow_approximation"]
                        )
                    except AppError as error:
                        if (
                            error.status not in {404, 422}
                            or period["start"] is None
                            or not set(analysis.get("metrics", [])) <= {"min", "max"}
                            or not analysis.get("metrics")
                        ):
                            raise
                        # A second admitted read uses the same row/call/deadline limits.
                        source = await self.source(
                            entities, targets, period, analysis, force_raw=True
                        )
                        meta["limitations"].append(
                            "Compiled extrema unavailable; using bounded retained raw states."
                        )
                else:
                    source = saved_source(source)
                    keep_units(targets, saved_targets)
                    self.check_predicate(analysis, targets)
                    meta["execution"]["cache_hit"] = True
                if (
                    not source["records"]
                    or source["kind"] == "summary"
                    and not any(
                        row.get(metric) is not None
                        for row in source["records"]
                        for metric in analysis["metrics"]
                    )
                ):
                    raise AnalysisError(
                        "insufficient_data",
                        "No applicable records were returned. This does not "
                        "establish absence of other history or finer statistics outside "
                        "this query.",
                    )
                computed = await self.calculate(
                    {**source, "targets": targets, "period": period, "request": request}
                )
            meta["coverage"] = computed["coverage"]
            coverage_targets = computed["coverage"].get("targets", [])
            meta["effective_period"] = {
                "start": min(
                    (t["first_interval"] for t in coverage_targets if t["first_interval"]),
                    key=timestamp,
                    default=None,
                ),
                "end": max(
                    (t["last_interval_end"] for t in coverage_targets if t["last_interval_end"]),
                    key=timestamp,
                    default=None,
                ),
            }
            meta["accuracy"] = {
                "approximation_used": computed["approximate"],
                "source_resolution": source["resolution"],
                "mean_semantics": "mean is the duration-weighted mean of represented HA "
                "interval means; time_mean integrates available raw numeric state durations",
                "occurrence_times": "interval only"
                if source["kind"] != "segments"
                else "exact: occurrences lists them",
            }
            if source["kind"] == "summary":
                meta["limitations"].append(
                    "HA scalar statistics do not expose their first record or gaps. "
                    "Means and changes cover compiled statistics; fresh raw values "
                    "supplement extrema only."
                )
            elif source["kind"] == "segments":
                meta["limitations"].append(
                    "Raw numeric values use the current display unit; this HA action "
                    "does not expose past unit attributes. Unknown/unavailable states "
                    "are excluded, not zero."
                )
            meta["execution"].update(
                estimated_source_rows=source["estimated_source_rows"],
                prepared_rows=len(source["records"]),
                elapsed_ms=round((time.monotonic() - started) * 1000),
            )
            data = {**source, "computed": computed}
            ref = self.save(meta, data)
            return self.page(ref, meta, data)
        except (AnalysisError, AppError, TimeoutError, ValueError, TypeError, KeyError) as error:
            if (
                isinstance(error, TimeoutError)
                or isinstance(error, AppError)
                and error.status == 503
            ):
                self.home.recorder_gate.rest()
            if isinstance(error, AppError) and error.status == 403:
                raise
            status = (
                error.status
                if isinstance(error, AnalysisError)
                else "needs_narrowing"
                if isinstance(error, TimeoutError)
                or isinstance(error, AppError)
                and error.status == 413
                else "insufficient_data"
                if isinstance(error, AppError) and error.status in {404, 502, 503}
                else "unsupported"
            )
            reason = (
                str(error)
                if isinstance(error, (AnalysisError, AppError))
                else "Home Assistant took too long to read this history."
                if isinstance(error, TimeoutError)
                else "Invalid history arguments or source data."
            )
            if meta:
                meta.update(status=status, reason=reason)
                ref = self.save(meta, None)
                return self.page(ref, meta, None)
            return {
                "status": status,
                "reason": reason,
                "result_ref": None,
                "input_truncated": False,
            }

    @staticmethod
    def check_predicate(analysis, targets):
        predicate = analysis.get("predicate")
        if predicate and type(predicate["value"]) in (int, float):
            if any(predicate["unit"] != target["unit"] for target in targets):
                raise AnalysisError(
                    "unsupported", "Numeric predicates must specify each target's display unit."
                )
