# Historical analysis

`analyze_history` operates on discovered entity handles or exact discovered entity IDs, normalized to stable handles. It uses HA recorder statistics or bounded recorded-state intervals, never SQL against HA's database. The new bounded raw-history action requires Home Assistant 2026.12 or later.

## Queries

Supply `targets`, `period` and `analysis` for a new request. Unused `previous_result`, `transforms` and `allow_approximation` may be null; `refresh` is false by default. Tool schemas enumerate each operation and its fields.

Periods are explicit:

- `all_available`: scalar statistics over all retained time, with no invented lower bound.
- `interval`: timezone-aware `start` and optional `end` (now when null).
- `rolling`: elapsed `hours`, ending now.
- `calendar`: `unit` (hour/day/week/month/year), `offset` (0 current, -1 previous), and optional IANA `timezone` (null or `home` uses HA time). Current calendar periods end at now. Weeks start Monday. Calendar days and months respect daylight saving time.

Every resolved interval is half-open: start is included and end is excluded.

| Analysis | Parameters and meaning |
|---|---|
| `aggregate` | `metrics`: min, max, mean, time_mean, change, last |
| `series` | The same metrics, grouped into `bucket`: 5minute/hour/day/week/month |
| `duration` | `predicate`: op eq/ne/lt/lte/gt/gte, value and unit; returns matching seconds |
| `transitions` | Optional from_state/to_state; counts observed changes, excluding the initial state |

`min` and `max` retain interval extrema, rather than extrema of sampled graph points. `mean` uses HA statistics: represented interval means weighted by their represented lengths. `time_mean` integrates available raw numeric state durations and requires raw history. `change` uses HA's accumulated sums, including recorder's reset handling; it is not the sum of meter readings. Exact change series require aligned, completed statistics intervals.

`last` reads the numeric raw state immediately before each requested interval ends.
It returns null if the final state is unknown or the raw coverage does not reach
that boundary. For a daily/resetting counter, a maximum can include the previous
day's value before a delayed reset; the final value and reset behavior must be
checked instead. `last` needs an explicit bounded period. Analyze raw-state metrics
separately from compiled `mean`/`change` to preserve their semantics.

If compiled min/max are unavailable, a bounded request can fall back to retained
raw state intervals under the same source admission limits. The result labels the
source resolution and limitation. It never turns missing statistics into a claim
that raw history is absent, or silently replaces compiled means or accumulated sums.

Numeric duration predicates must use the target's current display unit. Unknown, unavailable and nonnumeric states never become zero or observed threshold time. The bounded raw action omits historical unit attributes, so the result reports that unit consistency across historical changes cannot be verified from this source.

Supported transforms run in order after the base calculation:

- `subtract`: left/right columns, with a new `as` column.
- `compare`: left/right target handles and a column; aligns buckets, checks units and preserves missing values.
- `difference`: adjacent values of a column within each target.
- `rolling_mean`: a column and a window in consecutive buckets, within each target.
- `filter`: a column, op_compare and value.
- `sort` and `top_k`: by column, ascending/descending order, and k for top_k.

Missing buckets remain explicit nulls. Rolling calculations require full windows and do not bridge gaps. Numeric ranking and comparisons reject incompatible units. Derived columns cannot overwrite existing columns.

## Follow-ups

Each valid query, including a budget refusal or insufficient-data response, receives a `result_ref`. The saved record contains the canonical request, resolved dates, target identities/units, source records, full base rows, transformed rows, coverage and accuracy.

For a correction, call `analyze_history` with `previous_result` set to that reference:

- Null targets/period/analysis/transforms inherit their previous values.
- A supplied analysis replaces the complete analysis specification.
- A supplied transforms array replaces the entire pipeline over **full base rows**, not the displayed page or a previous top-k subset. An empty array clears it.
- Dates remain frozen. Replacing period resolves another interval; `refresh=true` resolves the original relative period again and reads fresh data.
- Compatible source records can support a changed bucket or calculation without another HA read. Finer data is fetched when needed; hourly records cannot fabricate five-minute results.

For example, replace a top two with a top seven by reusing the reference and supplying the subtract/top_k pipeline again with k=7. Earlier days are still available even though the first response showed only two rows.

`read_history_result(result_ref, offset)` reads pages without contacting HA. `next_offset` indexes the complete computed result. Recent references and query metadata enter conversation context through ordinary saved observations; `recall_context` retrieves older observations. This works independently of Debug mode and after app restarts. Private and household references obey the same thread access checks as their conversations, including soft deletion and restoration.

When household voice recording is disabled, voice results and their query evidence stay in bounded session memory and disappear when the session ends. They are not written to conversation storage.

## Accuracy and coverage

Responses distinguish:

- status: ok, needs_narrowing, insufficient_data, unsupported; expired when cached rows have been evicted.
- requested_period: the exact resolved query bounds and timezone.
- effective_period: first/last represented source intervals when known; null for scalar statistics that do not expose them.
- coverage: retained interval coverage per target, including partial and unknown. This does not prove uninterrupted physical observation.
- accuracy: source resolution, approximation flag, mean semantics and occurrence-time precision.
- input_truncated: false; incomplete budget-limited input is never presented as a finished calculation.
- output_truncated: whether the displayed page omits computed rows.

Statistics do not preserve exact occurrence times. Source precision is never silently changed. Partial statistics boundaries use bounded raw edge intervals when available; approximation requires explicit opt-in. Missing raw edges are reflected in coverage. All-time scalar statistics cannot report first-record dates or gaps; fresh states supplement min/max while mean/change cover compiled statistics.

## Resource limits

The server owns the limits; model arguments cannot raise them:

- At most four targets, eight transforms, 8,192 prepared records per calculation and 16,384 estimated source records per turn.
- Series admission accounts for hourly/five-minute source work and bounded raw edge reads, not just returned day/month buckets.
- Raw reads use recorder.get_history with allow_truncation=false and its SQL-backed 1,000-record-per-entity limit. No fallback to an unbounded REST history fetch occurs.
- One heavy history read at a time, with source-call limits per turn and a 10-second client deadline. A failed/timed-out HA read enters a cooldown because cancelling the client cannot guarantee cancellation of HA's database executor.
- Computation runs in a separate worker process that the app keeps between calculations and uses for one at a time. Each calculation has a two-second wall deadline and a two-second CPU budget; Linux additionally limits the worker's address space to 256 MiB. A calculation that overruns, fails or is cancelled ends the worker, and the next calculation starts a new one. Worker input/output is capped at 2 MB each.
- Responses contain at most 40 rows and 10 KB. Full rows remain available by reference.
- Cached datasets are capped at 48 MB on disk or 12 MB per unrecorded speaker session. Eviction preserves the canonical request so a follow-up can rerun the original period, subject to current data availability.

All-time native scalar queries avoid transferring the source series; HA does not expose their scan size or a server-side execution deadline. The tool reports an unknown source-row estimate for this path rather than inventing one. These limits are admission controls, not a guarantee that every HA database query completes within a particular latency.

Oversized requests return needs_narrowing before expensive source loading. No unrestricted background jobs are launched. A smaller period or fewer targets requires an explicit revised query; the tool never changes them silently.
