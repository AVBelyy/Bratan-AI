# History analysis

Bratan answers questions about the past from Home Assistant's recorder, such as "how much
electricity did we use this week compared to last week?" or "how long was the heater on
yesterday?". It reads the recorder's statistics and recorded states through Home Assistant's own
API, never its database. Recorded states need Home Assistant 2026.12 or newer, which added the
bounded `recorder.get_history` action.

## Queries

The model calls `analyze_history` with up to four targets (entities from the catalog), a period,
an analysis and optional transforms. Every period includes its start and excludes its end.

| Period | Meaning |
| --- | --- |
| `all_available` | Everything the recorder kept, but no series of statistics |
| `interval` | A time-zone-aware start, and an end that defaults to now |
| `rolling` | The last so many hours |
| `calendar` | This or an earlier hour, day, week, month or year, in Home Assistant's time zone or another one. A current period ends now. Weeks start on Monday, and days and months follow daylight saving time. |

| Analysis | Result |
| --- | --- |
| `aggregate` | Metrics over the period: `min`, `max`, `mean`, `time_mean`, `change`, `last` |
| `series` | The same metrics per `5minute`, `hour`, `day`, `week` or `month` |
| `duration` | How many seconds a condition held, such as "on" or "above 25" |
| `occurrences` | When a condition held, or each state, from the latest: start, end and duration |
| `transitions` | How many times the state changed, optionally from and to given states |

- `min` and `max` come from every recorded value, not from sampled graph points.
- `mean` is Home Assistant's statistics mean, weighted by the time each value covers.
- `time_mean` integrates the recorded states over time, so it needs recorded states.
- `change` comes from the recorder's running sums, which handle meter resets. It is not the sum
  of the readings.
- `last` is the last numeric state before each period ends, or null when it is unknown or the
  recorded states don't reach that point. For a counter that resets daily, use it rather than
  `max`: a late reset can leave the previous day's value in the maximum.

A condition uses the entity's current unit. Unknown, unavailable and non-numeric states never
count as zero or as time in the condition, and don't end an occurrence that goes on after them.
If the statistics have no minimum or maximum, a bounded request can use recorded states instead.

Transforms run in order after the calculation: `subtract` (one column from another),
`compare` (two targets, with matching buckets and units), `difference` (between neighboring
values), `rolling_mean`, `filter`, `sort` and `top_k`. Missing buckets stay empty, a rolling mean
needs full windows, numbers in different units are never compared, and a new column can't
replace an existing one.

## Follow-ups

Every query, even a refused one, returns a `result_ref`. The saved result holds the request, its
resolved dates, the targets and units, the source data, all rows, and its coverage and accuracy.
A follow-up passes it as `previous_result`:

- Fields left null keep their earlier values. A new analysis or list of transforms replaces the
  old one, and transforms run over all rows, not only the ones shown. So asking for the top 7
  after the top 2 still sees every row.
- The dates stay fixed. A new period resolves another interval, and `refresh=true` resolves the
  original period again with fresh data.
- Source data that fits the new request is reused without asking Home Assistant again. Finer data
  is fetched when needed: hourly records can't give five-minute results.

`read_history_result` pages through the full result without asking Home Assistant. Saved results
follow their chat's access rules, including Trash, and survive restarts. In a speaker call that
isn't saved, results stay in memory and disappear when the call ends.

## Accuracy and coverage

Each result states its `status` (`ok`, `needs_narrowing`, `insufficient_data`, `unsupported`, or
`expired` once the saved data was evicted), the requested and covered periods, the coverage for
each target, and its accuracy: the source's resolution, whether it was approximated, and how
precise event times are. Statistics don't keep the exact time of an event. Partial statistics at
the edges of a period are filled from recorded states when available; approximating them needs
the model to ask for it. Coverage shows what was recorded, which doesn't prove the device was
observed without gaps. A result never presents incomplete input as finished, and says when the
answer shows only some of its rows.

## Limits

Bratan sets these limits; the model can't raise them.

- At most 4 targets, 8 transforms, 8,192 records per calculation and an estimated 16,384 source
  records per turn.
- Recorded states are read with `recorder.get_history` without truncation.
- History reads run one after another, each within 10 seconds including its wait. After one fails
  or times out, reads pause for 30 seconds, because Home Assistant may still be running the query.
- Calculations run in a separate worker process, each with 2 seconds of time and CPU, 256 MiB of
  memory on Linux, and 2 MB of input and output.
- An answer holds at most 40 rows and 10 KB; the rest stay available by reference.
- Saved results take at most 48 MB on disk, or 12 MB per unsaved speaker call. An evicted result
  keeps its request, so a follow-up can run it again.

A request over these limits returns `needs_narrowing` before any expensive read. Bratan never
narrows a request on its own: a smaller period or fewer targets takes a new query.
