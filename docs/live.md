# Voice conversation lifecycle

Dashboard voice and paired speakers use the same turn-based session. The dashboard opens
the selected thread with **Start voice**. A paired speaker opens a household session with its wake word.
Turns stay strictly in order: the assistant never talks over the user, and the microphone is
closed while a reply plays.

1. While the user speaks, Bratan streams the 16 kHz microphone audio to the configured live transcription model (default `gpt-live-transcribe`),
   with the languages from **Settings → Voice** as hints for ambiguous audio. It keeps up to
   half a second before speech onset. The end-of-speech threshold is more sensitive than the onset threshold so quiet
   endings stay in the recording. Both follow the room's background level: the quietest tenth
   of the last three seconds, carried over between turns of a call. Gaps between words keep it
   at the room's level, so steady noise or a microphone's automatic gain does not hold a turn
   open. A speaker's own wake sound at the start of the first turn (`wake_sound_ms`) is kept in
   the recording but neither starts the turn nor counts as background.
2. After 0.6 seconds of quiet (the app option `tentative_pause_ms`), Bratan commits the audio and receives the final transcript about
   half a second later. The shared text agent then starts on it speculatively, with the
   conversation's tools and permissions, and the selected speech model (default `gpt-realtime-2.1-mini`) begins rendering the answer
   sentence by sentence in the reply voice setting (`reply_voice`, Cedar by default; a new
   value is checked with OpenAI when saved). Reads run immediately. Tools that change the home,
   Home Assistant setup or memories wait, and nothing is saved yet. The agent's
   connection to OpenAI is opened when speech starts and kept alive between requests.
3. The configured speech pause (**Wait through a pause**) confirms the turn. If the
   transcript has no words, Bratan keeps listening on the same microphone stream. Otherwise it
   closes the microphone, saves the transcript in the thread, lets waiting home changes run and
   sends the reply audio, which streams to the client while it is still being synthesized. If
   the user starts speaking again before the pause ends, the speculative work is discarded
   without side effects and the whole utterance is transcribed again as one recording.
4. Bratan saves the canonical answer, actions and debug trace in the selected thread. The
   microphone reopens after playback finishes. **Stop reply** in the dashboard ends the reply and
   keeps the conversation open for a follow-up. A speaker's local stop word, during a reply or
   while it listens, ends the conversation, and so does a turn that only says one of the stop
   words from **Settings → Voice**;
   an answer that is still running completes and is saved. A paired speaker reopens its
   microphone itself once the reply has played; if playback failed or it has not reopened within
   1.5 seconds, Home Assistant reopens it with a silent announcement.

The speech pause bounds how quickly a reply can start, and it is what prevents replies to an
unfinished sentence. Shortening it makes replies faster for complete requests and cuts off users
who pause to think.

The configured fallback transcription model (default `gpt-transcribe`) transcribes the whole
utterance as one upload at each tentative end after speech resumed, so a turn that resumes
several times is uploaded several times. It also replaces live transcription when that is
unavailable. Edit model IDs and the reply voice in **Settings → OpenAI**.
If the reply synthesis socket fails before any audio, Bratan renders the reply with separate
requests. Both fallbacks are logged.

The dashboard uses an expiring, single-use WebSocket ticket tied to the authenticated
Home Assistant user and the open thread. Paired speakers authenticate with their own token.
See [speaker setup and audio protocol](../satellite/README.md) for device-specific details.
A new speaker wake starts a fresh conversation once the prior call ends. When household recording is off, context lives in memory for the duration of the call.

| Setting | Default | Allowed range |
| --- | --- | --- |
| Wait through a pause | 3 seconds | 0.5–15 seconds |
| Listen after a reply | 15 seconds | 5–300 seconds |
| Maximum call length | 10 minutes | 1–30 whole minutes |

The idle timer starts when the microphone opens. It waits during recognition, backend work
and playback. The call limit applies across turns. Ending the call preserves the result of an
already confirmed request, subject to its 25-second backend timeout.

Usage reflects streamed transcription time, text tokens and synthesized audio. Speculative work
that is discarded is billed by what it sent. Idle follow-up time uses no provider session.
Existing Live usage entries retain their historical amounts.

## Diagnostics

Each voice milestone is a log line `voice call=<id> turn=<n> side=<side> ms=<since call start>
event=<name>`, without transcript or reply text. Speculative steps carry `gen=<n>`; a later
generation replaces an abandoned one. Each turn ends with one `event=turn_summary` line:

| Field | Meaning |
| --- | --- |
| `outcome` | `answered`, `stopped`, `not_delivered`, `commit_failed`, `no_speech` or `stop_command` |
| `ttfu_ms` | End of the user's speech to the first reply audio sent to the client |
| `stt` | `live`, `upload` (after resumed speech) or `upload_after_live_failure` |
| `speculations`, `cancelled` | Speculative attempts and how many were discarded |
| `uploads`, `uploaded_ms` | Fallback transcription requests of the utterance and the audio they sent, each counted, abandoned ones included; OpenAI bills every one |
| `speech_rms` | Median level of the utterance's loud 20 ms blocks before its first tentative end |
| `*_ms` | Milestones after the end of speech: tentative end, final transcript, first agent text, agent finished, first synthesized audio, confirmation, last audio sent |
| `write_waits` | Home, setup or memory changes that waited for confirmation |

`speech_started rms=… floor=…` gives the level of the sound that started the turn and the
background level then. `speech_resumed rms=… speech_rms=… floor=…` gives the level of the 60 ms
of sound that resumed the turn, the turn's speech level before its first pause and the
background, so resumed noise can be told from resumed speech. An upload abandoned before it
returned still completes and logs `stt_late_result chars=…`; every live transcript logs
`stt_live_result chars=…`. Comparing their lengths shows whether a resume added words.

Other events include `stt_late_start` (the live session opened after speech began and received
the earlier audio at once), `speech_resumed` with `speculation_cancelled stage=<step>`,
`stt_fallback`, `tts_fallback`, `tts_failed_midstream`, `write_gate_wait tool=<name>`,
`client_playback_started` (dashboard) and `waiting_for_previous_answer`. With a custom reply
voice, `tts_opened preopened=True connect_ms=<n>` times the session start on the early
connection; `tts_preopen_failed` and `tts_preopened_stale` mean it connected when the reply
started instead. The same timing summary is saved as the **Voice turn timing** frame in the
turn's debug trace.

Each call ends with one `event=closed` line. It gives the `reason` (`ended`, `stopped`, `idle`,
`session_limit` or an error name) and `outcomes`, each turn's outcome in order, or `none` when
speech never began. `first_onset_ms` is the time from `ready` to the first speech, and a speaker
call adds `speaker=<assist_satellite entity>`. A call without an `answered` or `stopped` turn led
to no request; counted per speaker, these are the candidates for false wakes.

Each speaker election is one line: `speaker election winner=<call> reason=<reason>
decided_ms=<since the first nomination> candidates=[...]`, with every candidate's speaker, score,
arrival offset and whether it could win. A candidate that sent its wake word audio adds the clip's
length (`clip_ms`), when it had arrived (`clip_arrived_ms`) and the word's clarity on each channel
(`ch0_clarity_db`, `ch1_clarity_db`), or `clip=missing` if the audio did not arrive in time; one
with the device's probabilities adds `average` and `peak`, and one that an enforced judge
declined, `rejected_by`. The reason is `clarity`, `probability` or `first_arrival` when every
candidate sent its clip, `highest_confidence` or `first_arrival` otherwise, `only_candidate`, or
`no_eligible_candidate` when none could win. A wake during a call logs `speaker skipped ...
reason=voice_active`.

Each wake word that a speaker described also logs one line from its judges (see [wake word
checks](../satellite/README.md#wake-word-checks)): `wake check call=<id> speaker=<entity>
word="<phrase>" peak=0.97/accept oww=0.98/accept speech=0.91/accept ... decision=shadow
verify_ms=<n>`. Each judge gives its score and verdict at its threshold, or `none/<reason>` when it
abstained (`not_logged`, `no_clip`, `no_model` or `failed`). Further fields give more scores, such as
`oww_clip` (the clip without the audio after it) and `oww_ch1` and `speech_ch1` (the unprocessed
channel). `decision` is `shadow` while no judge is enforced, otherwise `accept` or
`reject:<judges>`. `verify_ms` is the time from the nomination to the verdict, waiting for the
audio included. When the app starts, `wake check models loaded in <n> ms: <models>` reports that the
judges' models are ready.

Enable the speaker milestones in Home Assistant's `configuration.yaml` by setting
`custom_components.bratan_voice: info` under `logger.logs`.

Read the existing Home Assistant journals with `ha apps logs local_bratan -v` and
`ha core logs -v`. Search both for the same `voice call=<id>`, then match the `turn` number.
The journal timestamps align the two processes. For a paired speaker the Home Assistant side
starts at the native wake request, and the Bratan side starts when it accepts the audio socket.

Home Assistant records the submitted TTS event, the reply format chosen for the player
(`clip_published format=flac|wav`), the player's HTTP request, the first streamed bytes,
transport stalls (`stream_stall`), the end of the stream, reported player state changes,
announcement success and how the microphone reopened: `follow_up_native_wait` then
`microphone_reopened` when the device continued itself, `follow_up_announcement
reason=native_timeout|playback_failed`, or `reply_stopped_on_device word=<word>` when a word the
device heard stopped the reply and ended the conversation. A reply that ended over half a second
early without a word logs `reply_cut_short played_ms=… audio_ms=…`; the conversation goes on if
the device continues it, and otherwise ends with `reply_stopped_on_device word=none`. Each turn
also logs `mic_levels ch0=… ch1=…`: the RMS of every half second of each microphone channel,
without the audio.

Home Assistant subscribes to each ESPHome speaker's debug log over its existing connection and
keeps only what the device's wake word models heard. `device_word word="<wake word>" average=…
max=… phase=<phase>` gives the sliding-window average and the peak probability the device logged
for a detection. During a reply, `reply_ms` is the time since the player reported playing. A
detection while the device's voice assistant runs stops it there, along with a reply that is
playing. `device_word_vad_blocked`, at most once a second for each word, means a model predicted
the word and the device's voice activity model vetoed it. A wake word that the device logged up
to two seconds before it started a call adds `word=… average=… max=…` to that call's
`wake_received`.

A speaker call starts on the Home Assistant side with `wake_received speaker=<entity>`, then
`nominated` once the wake request is sent to Bratan, then `app_ready queued_mic_ms=<n>` or `skipped`
with the election's result. `mic_backlog_drained sent_ms=<n>` marks when the audio queued
meanwhile has been sent. Until then Bratan receives the microphone late, so `ttfu_ms` of a turn
confirmed earlier understates the wait by the audio still queued. A device that sends the audio
of its wake word streams to Bratan from the nomination on, so its backlog waits at Bratan
instead and is usually sent before `app_ready`. Such a device adds `wake_audio_ms=<ch0>/<ch1> probability=… cutoff=…` to `wake_received` and
logs `wake_clip` once that audio has arrived. For each channel it gives the wake word's level
(`chN_wake_db`, the 90th percentile of its 20 ms frames in dB of full scale), the background
(`chN_background_db`, the 10th percentile) and their difference (`chN_clarity_db`), the measure
Home Assistant's Voice Support app uses to pick the satellite that heard a wake word best. On Voice
PE, channel 0 has passed automatic gain control and channel 1 has not; from firmware 26.11 the
device amplifies channel 1 sixteenfold, so its levels read 24 dB higher than before. Such a device
waits for a verdict on its word: `wake_word_accepted reason=bratan` when Bratan accepted the call,
`reason=no_verdict` when the bridge accepted it after 1.6 s without one, or `wake_word_rejected
reason=<the skip's reason>`. Home Assistant logs whether each speaker sends its wake word audio
when the bridge attaches to it: `wake word audio on`, `off` (the speaker's `wake_audio` option)
or `unsupported` (the firmware, or Home Assistant until Core restarts after a firmware update,
does not offer it). The announcement success flag comes from the device. The HTTP write and
the player state alone do not confirm audible playback.

These entries use the host journal's existing rotation and retention. The instrumentation logs
voice milestones and the first three HTTP attempts for each clip. It stores no recordings,
transcript text, credentials or playback URLs. Bratan keeps the audio of wake words apart from
the logs, only while **Settings → Voice → Keep wake word clips** is on (see [wake word
checks](../satellite/README.md#wake-word-checks)).
