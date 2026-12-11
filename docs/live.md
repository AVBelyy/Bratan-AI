# Dashboard Live voice lifecycle

Live uses the same backend agent and permissions as text and local push-to-talk. Input
transcript deltas are collected into an utterance with a stable ID and original timestamps.
A single backend worker submits the complete collected text after the configured quiet
interval. Both microphone activity and incoming transcript fragments extend the interval;
short thinking pauses and early assistant acknowledgments do not split it. Work starts even
if Live forgets to delegate. Native delegations wait for the same boundary and are correlated
by their timeline offsets; repeated delegations do not replay actions or spoken results.

GPT-Live has no final-transcript or completed-spoken-response event. This is a conservative
application boundary, not a semantic guarantee: a pause longer than the setting or a longer
network/ASR delay can still separate a thought. Increase the setting for longer thinking
pauses. The microphone energy hint is not a full speech detector; background noise can extend
waiting. Do not add Realtime-only audio-commit or turn-detection fields to Live requests.

New input interrupts local playback immediately on transcription, or after 120 ms of sustained
microphone activity before ASR. It starts collecting the next utterance without cancelling
in-flight backend work. Earlier results persist before the next request starts, and superseded
results are sent to Live as silent context. A speech interruption is not a cancellation of an
already dispatched device operation. A changed task is interpreted by the shared backend in
the next request, with the previous action's actual result available.

The dashboard displays the canonical backend result next to its original input, including
errors, even if the voice model says nothing or speech is interrupted. It uses the same text
as saved history. Spoken paraphrases remain separate debug evidence. Unverified early audio
is suppressed; playback opens only after the provider acknowledges the latest result's
correlated commentary event, and closes again on input. Empty thinking updates suppress
native delegation acknowledgments; repeated late delegations get silent results. Transport
acknowledgment does not guarantee correct paraphrasing or finished playback.

Saved requests, results, interrupted outcomes and observations are replayed by the common
journal, including after reconnect/restart. Unsaved sessions keep bounded user/assistant
history and scoped evidence in memory. New input never clears prior context or write receipts.
Stopping while an utterance is still being collected saves it as interrupted without
executing it. A pending backend job is allowed its remaining request deadline to finish.

Models exposes three persisted settings:

| Setting | Default | Allowed range |
| --- | --- | --- |
| Wait through speech pauses | 3 seconds | 0.5–15 seconds |
| End after silence | 15 seconds | 5–300 seconds |
| Maximum call | 10 minutes | 1–30 whole minutes |

The speech pause is independent of the call's inactivity timeout. Listening style and
patience instructions belong in the saved Live system prompt in Models; code preserves
that prompt and adds only the backend protocol contract. A patient prompt complements the
application boundary, while the playback gate and saved history do not depend on following
it perfectly.

The silence clock accounts for input PCM activity, input/output transcripts, queued output
audio and backend work. Silent microphone packets do not extend it. PCM energy is an activity
hint rather than a speech detector; background noise can delay automatic closure, so the
call limit and spending caps remain independent bounds. Pending backend work pauses the idle
test, and completing a request starts a fresh silence interval.

Each backend request has its own 25-second timeout. It reports failure for that request
without ending the call. The call warns 30 seconds before its duration limit. At normal
closure, microphone input stops and an active backend job gets its remaining bounded time
to finish, followed by a graceful provider close. A verified action remains saved even if
voice delivery fails. Results completed during shutdown also appear as text in the dashboard.
A dispatched command must never be inferred to have failed merely because audio disconnected.

The dashboard distinguishes manual stop, silence, call limit, spending cap, provider closure
and connection interruption. Debug traces retain the close reason. Closing Live leaves the
saved thread available for later text or voice follow-ups.

Voice reserves its first minute plus startup/shutdown headroom, then reserves additional
minutes while running. A spending-cap rejection closes the call before another extension;
the initial headroom covers bounded shutdown. Final provider usage settles all reservations,
including unused chunks. Missing final usage leaves conservative unsettled estimates, as for
other interrupted provider calls. Backend model calls retain their own normal accounting.

Official protocol references:

- [Transcript grouping and timing](https://developers.openai.com/api/docs/guides/live-conversations#transcript-deltas)
- [Client delegation and silent acknowledgment suppression](https://developers.openai.com/api/docs/guides/live-delegation#suppress-automatic-acknowledgments-while-tools-run)
- [Patience and interruptions](https://developers.openai.com/api/docs/guides/live-prompting)
