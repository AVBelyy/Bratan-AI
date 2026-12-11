# Voice conversation lifecycle

Dashboard voice and paired speakers use the same turn-based session. The dashboard opens
the selected thread with **Record**. A paired speaker opens a household session with its wake word.

1. Bratan buffers 16 kHz microphone audio until the configured speech pause. It keeps up to
   half a second before speech onset and after the last detected syllable. The end-of-speech
   threshold is more sensitive than the onset threshold so quiet endings stay in the recording.
2. The client pauses capture. Bratan sends the completed recording to `gpt-transcribe` for
   automatic language detection, with Russian and English as hints for ambiguous audio.
   The transcript preserves the speaker's language, including changes of language within a turn.
3. The shared text agent runs the request with the conversation's tools and permissions.
   Bratan saves the transcript, canonical answer, actions and debug trace in the selected thread.
4. `gpt-realtime-2.1-mini` renders the answer as 24 kHz PCM with Cedar. Bratan checks that
   synthesis completed and retries a segment once when the model hits its token limit. The client
   starts playback after receiving all audio. This adds the remaining synthesis time before the
   first word and prevents playback gaps while synthesis is running. The microphone reopens after
   playback finishes or is stopped. Use **Stop reply** in the dashboard or the device's local stop
   word. This keeps the conversation open for a follow-up.

The dashboard uses an expiring, single-use WebSocket ticket tied to the authenticated
Home Assistant user and the open thread. Paired speakers authenticate with their own token.
See [speaker setup and audio protocol](../satellite/README.md) for device-specific details.
When household recording is off, follow-ups use bounded in-memory context.

| Setting | Default | Allowed range |
| --- | --- | --- |
| Wait through speech pauses | 3 seconds | 0.5–15 seconds |
| End after silence | 15 seconds | 5–300 seconds |
| Maximum call | 10 minutes | 1–30 whole minutes |

The idle timer starts when the microphone opens. It waits during recognition, backend work
and playback. The call limit applies across turns. Ending the call preserves the result of an
already dispatched request, subject to its 25-second backend timeout.

Usage reflects transcription duration, text tokens and synthesized audio. Idle follow-up
time uses no provider session. Existing Live usage entries retain their historical amounts.

## Playback diagnostics

Enable the speaker milestones in Home Assistant's `configuration.yaml` by setting
`custom_components.bratan_voice: info` under `logger.logs`.

Read the existing Home Assistant journals with `ha apps logs local_bratan -v` and
`ha core logs -v`. Search both for the same `voice call=<id>`, then match the `turn` number.
The journal timestamps align the two processes. The `ms` field measures time since the call
started in each process. For a paired speaker the Home Assistant side starts at the native wake
request, and the Bratan side starts when it accepts the audio socket.

Bratan records speech detection, transcription, answer and synthesis boundaries, the PCM byte
count, and the client's playback acknowledgment. Home Assistant records the submitted TTS
event, the speaker's HTTP request and response write, reported player state changes, announcement
success, and the follow-up microphone request. The announcement success flag comes from the
device. The HTTP write and the player state alone do not confirm audible playback.

These entries use the host journal's existing rotation and retention. The instrumentation logs
voice milestones and the first three HTTP attempts for each clip. It stores no recordings,
transcript text, credentials or playback URLs.
