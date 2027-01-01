# Voice conversations

Dashboard voice and room speakers use the same turn-based conversation. **Start voice** in Chat
opens one in the selected chat, and a speaker opens one with its wake word. Bratan never talks
over you: the microphone is closed while a reply plays. The home has one conversation at a time: a
wake word takes it over from another speaker that only waits for a follow-up, or else is ignored.

## A turn, step by step

1. While you speak, Bratan streams the microphone audio to the live transcription model, from half
   a second before you started, so the first word arrives whole. The **Languages spoken at home**
   go along as hints; ElevenLabs gets them when there are two to about five.
2. Bratan finds speech by its loudness against the room's background level: the quietest tenth
   of the last three seconds, carried over from turn to turn. Steady noise doesn't hold a turn
   open. A speaker's wake sound at the start of a call neither starts a turn nor counts as
   background.
3. After 0.6 seconds of quiet (the app option `tentative_pause_ms`), Bratan takes the transcript
   and starts answering speculatively. The agent runs with the chat's tools and permissions, and
   the speech model turns the answer into speech sentence by sentence. Reads and searches run at
   once. Changes to devices, setup, reminders, promises or memories wait.
4. **Wait through a pause** (3 seconds by default) confirms the turn. Without words, Bratan keeps
   listening. Otherwise it closes the microphone, saves your words in the chat, lets the waiting
   work run and streams the reply. It says what the devices are doing without waiting for them,
   and a sentence follows if one of them didn't do it.
5. If you start speaking again before the pause ends, Bratan drops the speculative answer and
   transcribes the whole request again, on a fresh ElevenLabs stream or by OpenAI's upload model.
   Nothing has changed, but a search may have gone out.
6. After the reply, the microphone reopens for a follow-up, with no wake word needed. **Stop
   reply** in the dashboard stops the reply and listens again. A speaker's stop word during a
   reply, or **Stop words** alone after 0.6 seconds of quiet, end the conversation.

A shorter pause answers complete requests sooner, but cuts off people who stop to think.

With a fallback, a slow or failed ElevenLabs request also goes to OpenAI's upload model, and the
first transcript wins. If the speech provider connects late, is silent for 3 seconds or fails
before reply audio, its fallback says the reply: another provider, or the same one again. Once
audio has started, nothing is retried, and 10 seconds of silence end the reply. Only OpenAI says
local notices in the request's language. A refused key, model or voice, or no credits or tariff,
pauses the provider for 10 minutes or until its settings change; **Settings → Models** shows why.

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

Usage counts live transcription, fallback uploads, text tokens, searches and reply speech, also of
dropped speculative work. Waiting for a follow-up costs nothing: no audio goes to the STT provider
until you speak.

## Diagnostics

Bratan logs each step of a call as `voice call=<id> turn=<n> side=<side> ms=<since call start>
event=<name>`, without transcripts or reply text. Its lines are in the app's **Log** tab, or
`ha apps logs <app slug>`. The speaker integration logs its side of the same call in Home
Assistant's log (`ha core logs`) once `custom_components.bratan_voice: info` is set under
`logger.logs` in `configuration.yaml`. Search both for the same call id.

Each turn ends with one `event=turn_summary` line. The turn's debug trace holds the same numbers
as **Voice turn timing**.

| Field | Meaning |
| --- | --- |
| `outcome` | `answered`, `stopped` (the reply was stopped), `not_delivered`, `commit_failed`, `no_speech` or `stop_command`; for a reminder, `announced`, `announcement_unconfirmed` or `announcement_failed` |
| `ttfu_ms`, `playing_ms` | From the end of your speech to the first reply audio sent to the device, and to a speaker's player starting |
| `stt` | `live`, `eleven_replay` (whole request), `upload` or `upload_after_live_failure` |
| `stt_provider`, `stt_model`, `tts_provider`, `tts_model` | Effective providers and models that served this turn, including fallback |
| `speculations`, `cancelled` | Speculative answers started, and how many were dropped |
| `uploads`, `uploaded_ms` | Fallback transcriptions and the audio they sent, all of them billed |
| `write_waits` | Changes that waited for the turn to be confirmed |
| `loop_lag_ms`, `loop_lag_in` | The longest time that something else kept the app from the call, and the function it ran then |
| `speech_max`, `speech_ms` | The speech check's highest probability in the request, and its milliseconds at the threshold or above |
| `*_ms` | Milestones after the end of speech: tentative end, transcript, first agent text, agent done, first speech audio, confirmation, last audio sent |

Each call ends with one `event=closed` line. It gives the `reason` (`ended`, `stopped`, `idle`,
`handed_over`, `session_limit` or an error name), each turn's `outcomes` (`none` when nobody
spoke), `first_onset_ms` (from `ready` to the first speech), the speech check's CPU time
(`speech_check_ms`, for `speech_audio_ms` of audio) and, for a speaker, `speaker=<entity>`.
Speaker calls without an `answered` or `stopped` turn point to false wakes.

Other useful events: `speech_started` and `speech_resumed`, with the sound's level (`rms`) and
the background (`floor`); `agent_round` and `agent_tool`, each model round and tool with its time;
`agent_selection`, what [Jev](guide.md#prompt-selection) picked; `agent_change`, the time that
devices took, and how many `failed` or were `late`; `agent_rerouted`, a round that went over HTTP
because OpenAI's WebSocket did not answer; `stt_hedge`, `stt_deadline`, `stt_fallback`,
`tts_silent`, `tts_fallback` and `tts_failed_midstream`; `second_…`, the speech of a sentence added
after a change; `write_gate_wait tool=<name>`; and `waiting_for_previous_answer`.

Outside of calls too, a provider that fails leaves `provider event=failed provider=<name>` with the
`reason`: `no_money`, `timeout`, `connection`, `bad_answer` or `error`. Losing Home Assistant leaves
`home event=lost`, its return `home event=followed`, and a full disk `database event=failed`.
`voice event=not_listening` means that the port for the speakers did not open.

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
candidate shows its speaker, score and arrival, and the clarity of its wake word: as it measured it
(`clarity_db`) and in its audio (`ch0_clarity_db`, `ch1_clarity_db`), or `clip=missing` before that
came. During a call, a winner then logs `speaker handover`, `speaker keeps` or `speaker skipped`.

Each wake word gets a line from the [wake word
checks](../satellite/README.md#wake-word-checks): `wake check call=<id> speaker=<entity>
word="<phrase>" peak=0.97/accept speech=0.91/accept … decision=accept verify_ms=<n>`;
`decision` is `shadow` while no check is enforced, else `accept` or `reject:<checks>`; a missing
score shows `none/<reason>`; `verify_ms` leaves out the wait for the audio. After the call,
`wake record … result=won … outcome=answered` adds every score.

The speaker integration's main events, in the order of a call:

- `wake_received speaker=<entity>`, then `nominated` and `app_ready` (or `skipped`).
- `wake_clip`: the wake word's level, the background and their difference on each channel.
- `wake_word_accepted reason=bratan`, `reason=no_verdict` (no answer in time) or
  `wake_word_rejected`.
- `mic_backlog_drained`: the audio queued during the wake-up has been sent to Bratan.
- `clip_published format=flac|wav` and `stream_stall`, for the reply's audio.
- `microphone_reopened` when the device reopened its microphone itself, or `follow_up_announcement
  reason=native_timeout|playback_failed` when Home Assistant had to.
- `reply_stopped_on_device word=<word>` when a word the device heard stopped the reply, and
  `reply_cut_short played_ms=… audio_ms=…` when a reply ended early without one.
- `device_word word=… average=… max=…`: what the device's wake word models heard, by its debug log.
- `mic_levels ch0=… ch1=…`: the level of each microphone channel every half second, without the
  audio.

When it attaches to a speaker, the integration logs the reply format it chose and whether the
speaker sends its wake word audio: `on`, `off` (the speaker's `wake_audio` option) or
`unsupported`.

The logs keep no audio, transcripts, credentials or playback URLs, and follow the host's usual
log rotation.
