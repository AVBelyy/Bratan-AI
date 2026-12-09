# Live voice lifecycle

Live uses the same backend agent and permissions as text and local push-to-talk. It delegates
the original input transcript, including corrections and spoken confirmations. If the voice
model starts a reply without delegating, the application starts that backend request itself
and suppresses the unverified response while waiting. A late or duplicate delegation joins
the existing job or receives its saved result; it does not restart a device action. This
recovery does not classify device names or parse the assistant's wording.

Transcripts are fragments, not authoritative turn-completion events. The application retains
their timestamps in debug traces. A new input after an assistant reply starts a fresh turn,
including a correction with less than a second's pause. Within a turn, the existing write
guard still prevents repeated actions. ASR and model interpretation can still be wrong;
backend identity, permission, consent and postcondition checks remain mandatory.

Models exposes two persisted settings:

| Setting | Default | Allowed range |
| --- | --- | --- |
| End after silence | 15 seconds | 5–300 seconds |
| Maximum call | 10 minutes | 1–30 whole minutes |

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
