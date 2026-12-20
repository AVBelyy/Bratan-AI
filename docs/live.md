# Voice conversations

Dashboard voice and room speakers use the same turn-based conversation. **Start voice** in Chat
opens one in the selected chat, and a speaker opens one with its wake word. Bratan never talks
over you: the microphone is closed while a reply plays. The home has one voice conversation at a
time, so a wake on another speaker during a call is ignored.

## A turn, step by step

1. While you speak, Bratan streams the microphone audio to the live transcription model, with the
   **Languages spoken at home** as hints for OpenAI; ElevenLabs Scribe v3 Live uses automatic
   multilingual recognition and returns partial transcripts before the manual commit. It keeps the half second before you started, so the
   first word arrives whole.
2. Bratan finds speech by its loudness against the room's background level: the quietest tenth
   of the last three seconds, carried over from turn to turn. Steady noise doesn't hold a turn
   open. A speaker's wake sound at the start of a call neither starts a turn nor counts as
   background.
3. After 0.6 seconds of quiet (the app option `tentative_pause_ms`), Bratan takes the transcript
   and starts answering speculatively. The agent runs with the chat's tools and permissions, and
   the speech model turns the answer into speech sentence by sentence. Reads run at once.
   Changes to devices, setup, reminders or memories, and web searches, wait. Nothing is saved
   yet.
4. **Wait through a pause** (3 seconds by default) confirms the turn. If the transcript has no
   words, Bratan keeps listening. Otherwise it closes the microphone, saves your words in the
   chat, lets the waiting work run, and streams the reply while it is still being synthesized.
5. If you start speaking again before the pause ends, Bratan drops the speculative answer without
   side effects. At the next pause, the fallback transcription model transcribes the whole
   request again as a whole, using a fresh ElevenLabs session when available or the configured
   OpenAI upload fallback. Each sent request costs money, including abandoned work.
6. After the reply, the microphone reopens for a follow-up, with no wake word needed. **Stop
   reply** in the dashboard stops the reply and listens again. A speaker's stop word during a
   reply, or **Stop words** alone after 0.6 seconds of quiet, end the conversation. An answer
   still running then finishes and is saved.

The pause is a trade-off: a shorter one answers complete requests sooner, but cuts off people
who pause to think.

If the selected STT is unavailable, the OpenAI upload fallback transcribes the buffered request
when enabled. Inworld generates 24 kHz PCM with a continuous context and sentence flushes. If it
fails before any reply audio and fallback is enabled, Bratan retries via OpenAI. Once audio was
generated it does not retry the reply, to avoid repetition. Local notices use OpenAI's ability
to translate into the request's language when fallback is enabled and no audio has started.

## Settings and limits

| Setting in **Settings → Voice** | Default | Range |
| --- | --- | --- |
| Wait through a pause | 3 seconds | 0.5–15 seconds |
| Listen after a reply | 15 seconds | 3–300 seconds |
| Maximum call length | 10 minutes | 1–30 minutes |

A call ends when nobody speaks for **Listen after a reply** after the microphone opens, or at its
maximum length. The dashboard warns 30 seconds before that limit. One request can last up to 25
seconds. Ending a call doesn't cancel a confirmed request: its answer and changes still finish,
within `answer_timeout_seconds` (25 seconds), and are saved.

A speaker conversation is saved in Chat only when **Save conversations from home speakers** is
on. Otherwise its context lives in memory until the call ends. The next wake starts a new
conversation.

The dashboard connects with a single-use ticket for your Home Assistant user and the open chat,
valid for 25 seconds. Speakers use their own pairing tokens: see [room
speakers](../satellite/README.md).

Usage counts live transcription, fallback uploads, text tokens and reply speech. Dropped
speculative work is still billed for what it sent. Waiting for a follow-up costs nothing: no
audio goes to the STT provider until you speak.

## Diagnostics

Bratan logs each step of a call as `voice call=<id> turn=<n> side=<side> ms=<since call start>
event=<name>`, without transcripts or reply text. Its lines are in the app's **Log** tab, or
`ha apps logs <app slug>`. The speaker integration logs its side of the same call in Home
Assistant's log (`ha core logs`) once `custom_components.bratan_voice: info` is set under
`logger.logs` in `configuration.yaml`. Search both for the same call id; the timestamps line them
up.

Each turn ends with one `event=turn_summary` line. The turn's debug trace holds the same numbers
as **Voice turn timing**.

| Field | Meaning |
| --- | --- |
| `outcome` | `answered`, `stopped` (the reply was stopped), `not_delivered`, `commit_failed`, `no_speech` or `stop_command`; for a reminder, `announced`, `announcement_unconfirmed` or `announcement_failed` |
| `ttfu_ms` | From the end of your speech to the first reply audio sent to the device. A speaker's player adds its own delay before you hear it. |
| `stt` | `live`, `eleven_replay` (whole request), `upload` or `upload_after_live_failure` |
| `stt_provider`, `stt_model`, `tts_provider`, `tts_model` | Effective providers and models that served this turn, including fallback |
| `speculations`, `cancelled` | Speculative answers started, and how many were dropped |
| `uploads`, `uploaded_ms` | Fallback transcriptions and the audio they sent, all of them billed |
| `write_waits` | Changes and searches that waited for the turn to be confirmed |
| `speech_max`, `speech_ms` | The speech check's highest probability in the request, and its milliseconds at the threshold or above |
| `*_ms` | Milestones after the end of speech: tentative end, transcript, first agent text, agent done, first speech audio, confirmation, last audio sent |

Each call ends with one `event=closed` line. It gives the `reason` (`ended`, `stopped`, `idle`,
`session_limit` or an error name), each turn's `outcomes` in order (`none` when nobody spoke),
`first_onset_ms` (from `ready` to the first speech), the speech check's CPU time
(`speech_check_ms`, for `speech_audio_ms` of audio) and, for a speaker, `speaker=<entity>`. A
speaker call without an `answered` or `stopped` turn led to no request: counted per speaker,
these point to false wakes.

Other useful events: `speech_started` and `speech_resumed`, with the sound's level (`rms`) and
the background (`floor`); `stt_fallback`, `tts_fallback` and `tts_failed_midstream`;
`write_gate_wait tool=<name>`; and `waiting_for_previous_answer`.
ElevenLabs adds connection time, first partial, commit-to-final time and audio duration/cost
(`stt_usage`). Inworld adds context creation, first PCM and per-segment finish times, audio
duration, processed characters, cost, cancellations and provider error codes (`tts_usage`).

The speech check runs Silero VAD on the microphone audio. Enforced, a sound without speech
neither starts a turn, except the first after a wake word, nor resumes one (`speech_vetoed`).
Each start and resumption gets a `speech_check kind=onset|resume` line: `speech`, the highest
probability from 0.2 s before to 0.5 s after; `first_ms`; `trace`, each 100 ms from 0.5 s before
to 1 s after; and, enforced, `action`. `turn_check_speech` (`off`, `shadow` or `enforce`) sets it.

### Speakers

When several speakers hear a wake word, Bratan logs one line for the
[election](../satellite/README.md#how-a-speaker-is-chosen): `speaker election winner=<call>
reason=<reason> decided_ms=<n> candidates=[...]`. The reason is `clarity`, `probability`,
`first_arrival`, `highest_confidence`, `only_candidate` or `no_eligible_candidate`. Each
candidate shows its speaker, score and arrival, and the clarity of its wake word on each channel
(`ch0_clarity_db`, `ch1_clarity_db`), or `clip=missing` when its audio came too late. A wake
during a call logs `speaker skipped … reason=voice_active`.

Each wake word gets a line from the [wake word
checks](../satellite/README.md#wake-word-checks): `wake check call=<id> speaker=<entity>
word="<phrase>" peak=0.97/accept speech=0.91/accept … decision=accept verify_ms=<n>`;
`decision` is `shadow` while no check is enforced, else `accept` or `reject:<checks>`; a missing
score shows `none/<reason>`. After the call, `wake record … result=won … outcome=answered` adds
every score.

The speaker integration's main events, in the order of a call:

- `wake_received speaker=<entity>`, then `nominated` and `app_ready` (or `skipped`).
- `wake_clip`: the wake word's level, the background and their difference on each channel
  (`ch1_clarity_db` and so on).
- `wake_word_accepted reason=bratan`, `reason=no_verdict` (Bratan didn't answer within 1.6
  seconds) or `wake_word_rejected`.
- `mic_backlog_drained`: the audio queued during the wake-up has been sent to Bratan.
- `clip_published format=flac|wav` and `stream_stall`, for the reply's audio.
- `microphone_reopened` when the device reopened its microphone itself, or `follow_up_announcement
  reason=native_timeout|playback_failed` when Home Assistant had to.
- `reply_stopped_on_device word=<word>` when a word the device heard stopped the reply, and
  `reply_cut_short played_ms=… audio_ms=…` when a reply ended early without one.
- `device_word word=… average=… max=…`: what the device's wake word models heard, taken from its
  debug log.
- `mic_levels ch0=… ch1=…`: the level of each microphone channel every half second, without the
  audio.

When it attaches to a speaker, the integration logs the reply format it chose and whether the
speaker sends its wake word audio: `on`, `off` (the speaker's `wake_audio` option) or
`unsupported`.

The logs keep no audio, transcripts, credentials or playback URLs, and follow the host's usual
log rotation.
