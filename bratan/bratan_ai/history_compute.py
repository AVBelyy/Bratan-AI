"""Closed, bounded history operations. Also runs as the app's stdlib-only worker process."""

import json
import math
import re
import sys
from collections import defaultdict, deque
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

MAX_ROWS = 8192
MAX_BYTES = 2_000_000
CPU_SECONDS = 2  # Each calculation's CPU budget in the worker, matching the app's time budget.
FRAME = 4  # Requests and results are framed by their length as 4 big-endian bytes.
METRICS = {"min", "max", "mean", "time_mean", "change", "last"}
MISSING = {"unknown", "unavailable", "", None}  # Empty while an entity does not exist.
RESERVED = {"target", "name", "unit", "start", "end", "recorded_intervals"}


class AnalysisError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def number(value):
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise AnalysisError("insufficient_data", "A source returned an invalid numeric value.")
    return value


def timestamp(value):
    point = datetime.fromisoformat(value)
    if not point.tzinfo:
        raise ValueError("Dates must have a timezone.")
    return point.timestamp()


def bounds(ts, size, timezone):
    if size in {"5minute", "hour"}:
        seconds = 300 if size == "5minute" else 3600
        first = math.floor(ts / seconds) * seconds
        return first, first + seconds
    local = datetime.fromtimestamp(ts, ZoneInfo(timezone)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    if size == "day":
        last = local + timedelta(days=1)
    elif size == "week":
        local -= timedelta(days=local.weekday())
        last = local + timedelta(days=7)
    elif size == "month":
        local = local.replace(day=1)
        last = local.replace(year=local.year + (local.month == 12), month=local.month % 12 + 1)
    else:
        raise AnalysisError("unsupported", "Choose a 5minute, hour, day, week or month bucket.")
    return local.timestamp(), last.timestamp()


def matches(state, predicate):
    expected = predicate["value"]
    if isinstance(expected, str):
        value = state
    else:
        try:
            value = float(state)
        except TypeError, ValueError:
            return None
        if not math.isfinite(value):
            return None
    op = predicate["op"]
    return {
        "eq": lambda: value == expected,
        "ne": lambda: value != expected,
        "lt": lambda: value < expected,
        "lte": lambda: value <= expected,
        "gt": lambda: value > expected,
        "gte": lambda: value >= expected,
    }[op]()


def occurrences(spans, joined):
    """The times when something held for one target, from its states in their order: (first, last,
    state, held), where held is None for a missing state. With `joined`, what held before and after
    that is one occurrence: devices are missing for a moment whenever the home restarts."""
    found, current, until = [], None, None
    for begin, end, state, held in spans:
        if held is None:
            continue
        gap = round(begin - until) if until is not None else None
        if held and current and joined:
            current["duration_seconds"] += end - begin
            current["end"] = end
            if gap:
                current["unknown_seconds"] = current.get("unknown_seconds", 0) + gap
            if state != current.get("state"):
                current.pop("state", None)
        elif held:
            current = {"state": state, "start": begin, "end": end, "duration_seconds": end - begin}
            if gap != 0:
                current["may_have_begun_earlier"] = True
            found.append(current)
        else:
            if current and gap:
                current["may_have_ended_later"] = True
            current = None
        until = end
    if current:
        current["continues" if until == spans[-1][1] else "may_have_ended_later"] = True
    return found


def transform(rows, operations):
    rows = [dict(row) for row in rows]
    for operation in operations:
        op = operation["op"]
        column = operation.get("column") or operation.get("by")
        alias = operation.get("as")
        if alias and (not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", alias) or alias in RESERVED):
            raise AnalysisError("unsupported", "Use a short new numeric column name for as.")
        if alias and any(alias in row for row in rows):
            raise AnalysisError(
                "unsupported", "Derived columns must not overwrite an existing result column."
            )
        required = [column] if column else []
        if op == "subtract":
            required = [operation["left"], operation["right"]]
        if rows and any(not any(key in row for row in rows) for key in required):
            raise AnalysisError(
                "unsupported", "The requested column is absent from the saved base result."
            )
        if op == "subtract":
            for row in rows:
                a, b = (number(row.get(key)) for key in required)
                row[alias] = a - b if a is not None and b is not None else None
        elif op in {"sort", "top_k"}:
            if (
                column not in {"start", "end", "name", "target"}
                and len({r.get("unit") for r in rows}) > 1
            ):
                raise AnalysisError("unsupported", "Numeric ranking requires comparable units.")
            present = [row for row in rows if row.get(column) is not None]
            absent = [row for row in rows if row.get(column) is None]
            present.sort(
                key=lambda row: (
                    timestamp(row[column]) if column in {"start", "end"} else row[column]
                ),
                reverse=operation["order"] == "descending",
            )
            rows = present[: operation["k"]] if op == "top_k" else present + absent
        elif op == "filter":
            if (type(operation["value"]) in (int, float)
                    and len({r.get("unit") for r in rows}) > 1):
                raise AnalysisError("unsupported", "A numeric filter requires comparable units.")
            predicate = {"op": operation["op_compare"], "value": operation["value"]}
            rows = [
                row
                for row in rows
                if row.get(column) is not None and matches(row[column], predicate)
            ]
        elif op in {"rolling_mean", "difference"}:
            groups = defaultdict(list)
            for row in rows:
                if row.get("start") is None:
                    raise AnalysisError(
                        "unsupported", "Rolling calculations require a time series."
                    )
                groups[row["target"]].append(row)
            for group in groups.values():
                window, previous, previous_end = deque(), None, None
                for row in sorted(group, key=lambda r: timestamp(r["start"])):
                    start, end = timestamp(row["start"]), timestamp(row["end"])
                    if previous_end is not None and abs(start - previous_end) > 0.001:
                        window.clear()
                        previous = None
                    value = number(row.get(column))
                    if op == "difference":
                        row[alias] = (
                            value - previous if value is not None and previous is not None else None
                        )
                    else:
                        window.append(value)
                        if len(window) > operation["window"]:
                            window.popleft()
                        row[alias] = (
                            sum(window) / len(window)
                            if len(window) == operation["window"] and None not in window
                            else None
                        )
                    previous, previous_end = value, end
        elif op == "compare":
            left = [r for r in rows if r["target"] == operation["left"]]
            right = [r for r in rows if r["target"] == operation["right"]]
            if not left or not right or len({r["unit"] for r in left + right}) != 1:
                raise AnalysisError(
                    "unsupported", "Compare requires two present targets with identical units."
                )
            left = {(r.get("start"), r.get("end")): r for r in left}
            right = {(r.get("start"), r.get("end")): r for r in right}
            combined = []
            for key in sorted(left.keys() | right.keys(), key=lambda k: k[0] or ""):
                a, b = number(left.get(key, {}).get(column)), number(right.get(key, {}).get(column))
                combined.append(
                    {
                        "target": "comparison",
                        "name": "Left minus right",
                        "start": key[0],
                        "end": key[1],
                        "unit": next(iter(left.values()))["unit"],
                        "left": a,
                        "right": b,
                        alias: a - b if a is not None and b is not None else None,
                    }
                )
            rows = combined
        else:
            raise AnalysisError("unsupported", "Unsupported history transformation.")
    return rows


def compute(payload):
    records, targets = payload["records"], payload["targets"]
    if len(records) > MAX_ROWS or len(targets) > 4:
        raise AnalysisError(
            "needs_narrowing", "The local history computation exceeds its record budget."
        )
    request, period = payload["request"], payload["period"]
    analysis, kind = request["analysis"], payload["kind"]
    metrics = analysis.get("metrics", [])
    predicate = analysis.get("predicate")
    first = timestamp(period["start"]) if period["start"] else None
    if first is None and kind == "segments":
        first = min(record["start"] for record in records)
    last, timezone = timestamp(period["end"]), period["timezone"]
    tz = ZoneInfo(timezone)

    def iso(ts, precision="auto"):
        if ts is not None:
            return datetime.fromtimestamp(ts, tz).isoformat(timespec=precision)

    if kind == "base":
        base = records
        coverage = payload["coverage"]
        approximate = payload.get("approximate", False)
    elif kind == "summary":
        base = [
            {
                "target": target["handle"],
                "name": target["name"],
                "unit": target["unit"],
                "start": period["start"],
                "end": period["end"],
                **{key: number(row.get(key)) for key in metrics},
            }
            for target in targets
            for row in records
            if row["entity_id"] == target["entity_id"]
        ]
        coverage, approximate = (
            {"status": "unknown", "reason": "Scalar HA statistics do not report gaps."},
            False,
        )
    else:
        series = analysis["type"] == "series"
        cells, intervals, approximate = {}, defaultdict(list), False
        listed, spans = analysis["type"] == "occurrences", defaultdict(list)
        for target in () if listed else targets:
            # Fill missing buckets explicitly so rolling operations never bridge missing data.
            cursor = first
            while cursor < last:
                begin, end = (
                    bounds(cursor, analysis["bucket"], timezone) if series else (first, last)
                )
                begin, end = max(begin, first), min(end, last)
                cells[(target["handle"], begin)] = {
                    "target": target["handle"],
                    "name": target["name"],
                    "unit": "seconds"
                    if analysis["type"] == "duration"
                    else ("transitions" if analysis["type"] == "transitions" else target["unit"]),
                    "start": iso(begin),
                    "end": iso(end),
                    "_first": begin,
                    "_last": end,
                    "_min": [],
                    "_max": [],
                    "_mean": 0.0,
                    "_weight": 0.0,
                    "_change": [],
                    "_final_value": None,
                    "_final_until": None,
                    "recorded_intervals": 0,
                    "duration_seconds": 0.0,
                    "count": 0,
                }
                cursor = end
                if len(cells) > MAX_ROWS:
                    raise AnalysisError(
                        "needs_narrowing", "Too many output buckets; use a coarser bucket."
                    )
        selected = {t["entity_id"]: t for t in targets}
        previous, previous_end_by_target = {}, {}
        for record in sorted(records, key=lambda r: (r["entity_id"], r["start"])):
            target = selected[record["entity_id"]]
            begin, end = max(first, record["start"]), min(last, record["end"])
            if begin >= end:
                continue
            if begin < previous_end_by_target.get(target["handle"], begin):
                raise AnalysisError(
                    "insufficient_data", "Source intervals overlap; the calculation was not used."
                )
            previous_end_by_target[target["handle"]] = end
            if (
                kind == "statistics"
                and record.get("source_kind") != "segments"
                and (begin != record["start"] or end != record["end"])
            ):
                if not request["allow_approximation"]:
                    raise AnalysisError(
                        "insufficient_data",
                        "Requested boundaries cut a retained statistics "
                        "interval. Align the dates or allow approximation explicitly.",
                    )
                approximate = True
            state = record.get("state")
            known = (
                state not in MISSING
                if kind == "segments"
                else any(record.get(key) is not None for key in metrics)
            )
            value = None
            if kind == "segments" and known:
                try:
                    value = float(state)
                    if not math.isfinite(value):
                        value = None
                except TypeError, ValueError:
                    pass
                if (
                    analysis["type"] in {"aggregate", "series"}
                    or predicate
                    and type(predicate["value"]) in (int, float)
                ):
                    known = value is not None
            if known:
                intervals[target["handle"]].append((begin, end))
            if listed:
                held = predicate is None or (
                    matches(state, predicate) if known or predicate["value"] in MISSING else None)
                spans[target["handle"]].append((begin, end, state, held))
                continue
            cursor = begin
            while cursor < end:
                bucket_start, bucket_end = (
                    bounds(cursor, analysis["bucket"], timezone) if series else (first, last)
                )
                stop = min(end, bucket_end)
                cell = cells[(target["handle"], max(first, bucket_start))]
                if known:
                    cell["recorded_intervals"] += 1
                    if analysis["type"] == "duration":
                        matched = matches(state, predicate)
                        if matched:
                            cell["duration_seconds"] += stop - cursor
                    elif analysis["type"] == "transitions":
                        prev = previous.get(target["handle"])
                        if (
                            prev
                            and abs(prev[1] - begin) < 0.001
                            and begin > first
                            and prev[0] != state
                            and (
                                analysis.get("from_state") is None
                                or prev[0] == analysis["from_state"]
                            )
                            and (analysis.get("to_state") is None or state == analysis["to_state"])
                        ):
                            cell["count"] += 1
                    else:
                        if kind == "segments":
                            cell["_final_value"], cell["_final_until"] = value, stop
                        lo, hi = (
                            (value, value)
                            if kind == "segments"
                            else (number(record.get("min")), number(record.get("max")))
                        )
                        avg = value if kind == "segments" else number(record.get("mean"))
                        if lo is not None:
                            cell["_min"].append(lo)
                        if hi is not None:
                            cell["_max"].append(hi)
                        if avg is not None:
                            cell["_mean"] += avg * (stop - cursor)
                            cell["_weight"] += stop - cursor
                        if kind == "statistics" and record.get("change") is not None:
                            cell["_change"].append(number(record["change"]))
                cursor = stop
            previous[target["handle"]] = (state, end) if known and kind == "segments" else None
        base = [
            {"target": target["handle"], "name": target["name"], **found,
             "start": iso(found["start"], "seconds"), "end": iso(found["end"], "seconds"),
             "duration_seconds": round(found["duration_seconds"], 1)}
            for found, target in sorted(
                ((found, target) for target in targets for found in occurrences(
                    spans[target["handle"]], joined=predicate is not None
                )[-(analysis.get("latest") or 0):]),
                key=lambda item: -item[0]["start"])
        ]
        coverage_details = []
        for target in targets:
            covered, until = 0.0, first
            for begin, end in sorted(intervals[target["handle"]]):
                covered += max(0, end - max(begin, until))
                until = max(until, end)
            coverage_details.append(
                {
                    "target": target["handle"],
                    "represented_seconds": covered,
                    "requested_seconds": last - first,
                    "first_interval": iso(
                        min((a for a, _ in intervals[target["handle"]]), default=None)
                    ),
                    "last_interval_end": iso(
                        max((b for _, b in intervals[target["handle"]]), default=None)
                    ),
                }
            )
        for cell in cells.values():
            row = {key: value for key, value in cell.items() if not key.startswith("_")}
            if analysis["type"] in {"aggregate", "series"}:
                row.pop("duration_seconds")
                row.pop("count")
                for key in metrics:
                    row[key] = {
                        "min": min(cell["_min"]) if cell["_min"] else None,
                        "max": max(cell["_max"]) if cell["_max"] else None,
                        "mean": cell["_mean"] / cell["_weight"] if cell["_weight"] else None,
                        "time_mean": cell["_mean"] / cell["_weight"] if cell["_weight"] else None,
                        "change": sum(cell["_change"]) if cell["_change"] else None,
                        "last": cell["_final_value"]
                        if cell["_final_until"] is not None
                        and abs(cell["_final_until"] - cell["_last"]) < 0.001
                        else None,
                    }[key]
            elif analysis["type"] == "duration":
                row.pop("count")
                if not cell["recorded_intervals"]:
                    row["duration_seconds"] = None
            else:
                row.pop("duration_seconds")
                if not cell["recorded_intervals"]:
                    row["count"] = None
            base.append(row)
        coverage = {
            "status": "complete"
            if all(
                abs(d["represented_seconds"] - d["requested_seconds"]) < 0.01
                for d in coverage_details
            )
            else "partial",
            "targets": coverage_details,
            "meaning": "Coverage of retained source intervals, "
            "not proof of continuous physical observation.",
        }
    rows = transform(base, request["transforms"])
    return {"base_rows": base, "rows": rows, "coverage": coverage, "approximate": approximate}


def answer(raw: bytes) -> bytes:
    """One calculation's result, or its status and reason, as JSON."""
    try:
        result = compute(json.loads(raw))
        body = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
        if len(body) > MAX_BYTES:
            raise AnalysisError("needs_narrowing", "The computed dataset exceeds its byte limit.")
        return body
    except AnalysisError as error:
        return json.dumps({"status": error.status, "reason": str(error)}).encode()
    except ValueError, TypeError, KeyError, OverflowError:
        return json.dumps(
            {
                "status": "unsupported",
                "reason": "Invalid history computation arguments or source data.",
            }
        ).encode()


def serve():
    """Answer framed calculations from stdin one at a time until it closes. Memory is capped for
    the worker's life; each calculation gets CPU_SECONDS past the CPU time used before it, and
    one that overruns ends the worker."""
    import resource

    if sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
    _, hard = resource.getrlimit(resource.RLIMIT_CPU)
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    while len(header := stdin.read(FRAME)) == FRAME:
        size = int.from_bytes(header, "big")
        if size > MAX_BYTES:
            return
        raw = stdin.read(size)
        usage = resource.getrusage(resource.RUSAGE_SELF)
        budget = math.ceil(usage.ru_utime + usage.ru_stime + CPU_SECONDS)
        if hard != resource.RLIM_INFINITY:
            budget = min(budget, hard)
        resource.setrlimit(resource.RLIMIT_CPU, (budget, hard))
        body = answer(raw)
        stdout.write(len(body).to_bytes(FRAME, "big") + body)
        stdout.flush()


if __name__ == "__main__":
    serve()
