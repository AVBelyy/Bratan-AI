# Room speakers

The app has a TLS WebSocket listener for satellites. It accepts wake metadata before audio, collects the speakers that call within 220 ms, then opens one turn-based conversation on the speaker that heard the wake word best. When every speaker sends its wake word audio, the clearest word on the unprocessed microphone channel wins; speakers within 1.5 dB of it are ranked by the probability their wake word model gave, then by arrival. The election waits up to 0.8 s from the first call for the audio. Otherwise the highest reported score wins, with first arrival breaking ties. The ESPHome bridge reports a fixed score, so ESPHome speakers without wake word audio are ordered by arrival. The app logs the candidates and the decision, and judges can decline a wake word (see [Wake word checks](#wake-word-checks)). A pairing token grants household voice access. Personal dashboard threads and provider credentials stay on the HA host.

## Try the bridge from Linux

1. Give HA a TLS certificate trusted by the satellite. Place the certificate and key in the HA SSL share as `fullchain.pem` and `privkey.pem`. In the app configuration, enable `satellite_listener` and expose TCP port 8102 on the LAN.
2. Start the app, add an OpenAI API key and create a token under **Devices → Speakers → Standalone clients**. Save it in a mode-0600 file on that device. Enable **Save conversations from home speakers** to see history in Chat.
3. On Linux with ALSA tools installed and the repo’s Python dependencies available, start a test call.

```sh
.venv/bin/python satellite/client.py "wss://${HA_TLS_HOST}:8102/audio" \
  --token-file "$BRATAN_SATELLITE_TOKEN_FILE" --capture default --playback default
```

The reference client starts a call when invoked and closes its ALSA capture during playback. Use the ESPHome integration for the device’s local stop word.

## ESPHome speakers through Home Assistant

The `bratan_voice` integration routes selected local wake words on ESPHome voice speakers, such as Home Assistant Voice Preview Edition, to Bratan's turn-based speaker mode. It uses native ESPHome voice events to close capture and play the response. The device’s local stop word ends the conversation, during a reply or while the device listens; Voice PE needs the [Bratan firmware](#voice-pe-firmware-with-a-bratan-wake-word) to hear it while listening, and hears it from about two seconds into a reply. Each reply asks the device to continue the conversation natively, so it reopens its microphone as soon as the reply has played, after any delay the device is configured to wait. If playback failed or the device has not reopened within 1.5 seconds, the bridge reopens it with a silent announcement. A reply that ends early because the device heard a word ends the conversation. One that ends early without a word, by the button or because the player gave up, ends it unless the device continues it within 1.5 seconds. The bridge learns which word the device heard from the device's debug log (see [Diagnostics](../docs/live.md#diagnostics)). Follow-ups within the open call stay in the same conversation. A new wake after the call ends starts a fresh conversation. Set the pause, idle and call limits in **Settings → Voice**. Other wake words use their configured Assist pipelines.

Install on Home Assistant Core 2026.12 as follows.

1. Pair each speaker with Home Assistant through ESPHome. Select a Bratan MicroWakeWord model on the device page. Voice PE runs only the models compiled into its firmware, so build it with the model as described in [Voice PE firmware](#voice-pe-firmware-with-a-bratan-wake-word). Home Assistant also offers models from `custom_wake_words/` in the Voice PE wake word list, but the stock firmware cannot run them, and selecting one leaves the device without a wake word. If a device offers a **Speech Processing** select, choose **Home Assistant** so it sends microphone audio to HA.
2. Enable `satellite_listener` in the Bratan app, assign host port `8102`, and restart the app. The listener accepts `/ssl/bratan-satellite.pem` and `/ssl/bratan-satellite.key`, or the existing `/ssl/fullchain.pem` and `/ssl/privkey.pem`. For a local self-signed certificate, include `IP:127.0.0.1` as a subject alternative name on HAOS and copy the public certificate to the Core configuration directory. Keep the private key in `/ssl`.
3. In **Bratan AI → Devices → Speakers**, select each speaker by its Home Assistant name and room and create its token. Each token is shown once and only works for the selected `assist_satellite` entity. Store each in a separate entry in `secrets.yaml`. Copy `home_assistant/custom_components/bratan_voice` into the `custom_components` directory under the HA configuration directory. Configure each speaker with its `assist_satellite` entity and native ESPHome media player from the same device. When upgrading an existing bridge, update the app first, then issue the new speaker tokens before restarting Core with the updated bridge.

```yaml
bratan_voice:
  url: wss://127.0.0.1:8102/audio
  ca_file: /config/bratan-satellite-ca.crt
  speakers:
    - satellite: assist_satellite.example_living_room_voice
      player: media_player.example_living_room_voice
      token: !secret bratan_living_room_token
      wake_words: ["Братан"]
      prime_ms: 400
      wake_sound_ms: 700
    - satellite: assist_satellite.example_office_voice
      player: media_player.example_office_voice
      token: !secret bratan_office_token
      wake_words: ["Братан"]
      prime_ms: 400
      wake_sound_ms: 700
```

`wake_words` is required. It lists the wake phrases that go to Bratan, as the `wake_word` in each model's manifest names them, or the model's id for a device that reports only that. `wake_audio` (on by default) asks a device that can send the audio of its wake word, such as Voice PE from firmware 26.11, to send it, for the election and the [wake word checks](#wake-word-checks); set it to `false` to keep such a device's stock wake behavior. `accept_sound_ms` (1000 by default) is how long such a device's wake sound plays once Bratan accepts its word, as the Bratan Voice PE firmware plays it then; set 0 for a device that plays none.

4. Restart Core. Say «Братан», ask a question, and ask a follow-up after the listening indicator returns. Say `stop` to end the conversation. With a publicly trusted certificate, omit `ca_file` and use the certificate's hostname in `url`. The speaker must be able to reach the internal Home Assistant URL for the audio announcement.

Later changes to the `bratan_voice` configuration, such as a new speaker, a new token or other wake words, take effect with the `bratan_voice.reload` action (Developer tools → Actions) instead of a Core restart. A speaker whose settings changed reconnects at once, which ends a call it has open; calls on the other speakers go on. Restart Core after updating the integration's files.

The integration uses private parts of Home Assistant's ESPHome entities, all named in `internals.py`. If a Home Assistant update renames one, the integration logs which one and leaves the speaker with its stock Assist pipeline until the integration is updated.

Assign the speaker's room in Home Assistant to use requests such as “what's the temperature in here?” Bratan uses the `assist_satellite` entity's assigned room, falling back to the device room. Household thread selection remains shared across speakers. Renaming the device or changing its room keeps its pairing. If you change the `assist_satellite` entity ID, issue a token for the new ID and update the bridge configuration.

The integration uses the native ESPHome Assist subscription in Home Assistant Core 2026.12. Check it after a Core or device firmware update. Other ESPHome speakers can use the same path if they expose native TCP microphone audio and a separate announcement player, and report native voice announcement completion. Add each speaker as another entry under `speakers` with its own pairing token.

Home Assistant streams each reply to the player as FLAC while Bratan is still synthesizing it. It hands the URL to the player once `prime_ms` of audio (1.6 seconds by default) is buffered, or when a shorter reply is complete; that much buffered carries a player through a 1.5-second transport stall. Voice PE 26.9.0 started playing 0.4–0.85 seconds after receiving the URL. After an underrun it waited for more audio and finished the reply, and with `prime_ms: 400` it played a reply arriving at real-time speed in full. Players that declare FLAC announcements, such as Voice PE, receive the reply's own 24 kHz mono FLAC and resample it themselves; upsampling it to Voice PE's declared 48 kHz in Home Assistant dulled the speech. Players that declare nothing, and players that only declare other formats, receive the complete reply as a finite WAV file, as does any speaker configured with `stream: wav`. `stream: flac` forces 24 kHz streamed FLAC; a player built on libmpv 0.35.1 with FFmpeg 4.4.4 ended it with an error after the first buffered second and also failed the next announcement, so check a player that declares nothing before forcing it. The device can fetch the URL again while the announcement is active. Home Assistant removes the URL when playback ends or is stopped. The integration logs each speaker's chosen format when it attaches.

Speech is transcribed live while the user talks, and the shared text agent starts speculatively after a short pause. Bratan saves the turn, allows home changes and releases the reply only after the configured speech pause; see the [voice lifecycle](../docs/live.md). The Usage view shows the estimated transcription cost and the reply synthesis charge alongside text. The dashboard uses the same voice session.

[Voice PE firmware](https://github.com/esphome/home-assistant-voice-pe) · [ESPHome voice assistant](https://esphome.io/components/voice_assistant/)

### Reminders on a speaker

To say a due reminder, Bratan calls the integration's `bratan_voice.announce` action with the speaker's `assist_satellite` entity and a one-time announcement id. The integration opens a call to Bratan with that speaker's token and asks for the announcement. The idle device plays it as a native voice announcement that starts a conversation, so the device reopens its microphone afterwards and the reminder can be postponed, marked done or cancelled. A failed announcement hands the reminder back to Bratan, which sends a push instead. Nothing else needs to be configured: update the integration and restart Core. Until then, Bratan sends speaker reminders to the phone.

### Audio at wake-up

Home Assistant starts queuing microphone packets as soon as it receives them after the wake request. It holds up to 24 seconds in memory while the local connection starts, then forwards the oldest queued audio first without imposing a playback-speed delay. A device that sends buffered wake audio starts each channel's stream with the audio up to the detection. The bridge separates that clip from the audio after it, logs how far the wake word stood above the background on each channel (`wake_clip`, see [Diagnostics](../docs/live.md#diagnostics)) and sends the clip to Bratan ahead of the command (see [Wake word checks](#wake-word-checks)). Home Assistant itself asks a device for that audio only when every active wake word can be verified on the server, which does not apply to Bratan's; for a speaker with `wake_audio` on, the bridge asks for it instead. Enable info logging for `custom_components.bratan_voice` to see connection time, queued audio duration and when the queue was sent.

Voice PE starts streaming 300 ms into its 0.95-second wake sound, so the sound is in the first ~0.65 s of the stream despite echo cancellation. Set `wake_sound_ms: 700` for such a speaker: in the first turn Bratan neither starts the turn nor learns the room's background level from that audio, but keeps it, so a question begun over the wake sound is transcribed whole. Leave it at 0 if the wake sound is turned off. A Voice PE that sends its wake word audio lights up at once and, with the Bratan firmware, plays its wake sound only when Bratan accepts its word, about 0.3 s after the word, so only the elected speaker sounds. The bridge then ignores `wake_sound_ms`: Bratan keeps the start of the command up to the end of that sound (`accept_sound_ms`) out of the first turn's speech detection, keeps the audio, and takes the room's background level from the wake word clip.

Bratan hears speech by its loudness against the room's background level, in 20 ms blocks of the microphone stream. Speech starts above `onset_ratio` times the background (4 by default) and at least `onset_floor` RMS (120), and pauses below `quiet_ratio` times it (3) and `quiet_floor` RMS (90). The defaults suit Voice PE. For a microphone that is quieter or noisier, set any of them in an optional `vad` mapping of that speaker's entry, for example `vad: {onset_floor: 100, quiet_floor: 80}`; the others keep their defaults. The `bratan_voice.reload` action applies a change.

### Wake word checks

Voice PE from firmware 26.11 can send the audio of its wake word with the wake request: about two seconds up to the detection on each microphone channel. It then waits up to two seconds for a verdict on the word and shows an error if none comes. For a speaker with `wake_audio` on, the bridge asks for that audio, sends it to Bratan with the nomination and streams the command after it at once. Bratan elects the speaker by it, then judges the word:

- `peak`: the highest probability the device's wake word model gave during the word, from the device's debug log;
- `oww`: an openWakeWord model for the phrase, from `/share/openwakeword/<phrase>.tflite` on the Home Assistant host, named after the phrase in lower case with its spaces as underscores (`hey_example.tflite` for “Hey Example”). It scores the processed channel with the 300 ms after the word;
- `speech`: the highest speech probability that Silero VAD gives the processed channel of the clip.

The app options `wake_check_peak`, `wake_check_oww` and `wake_check_speech` turn each judge `off`, to `shadow` (the default: its verdict is only logged) or to `enforce`. A score below an enforced judge's threshold (`wake_check_peak_threshold` 0.6, `wake_check_oww_threshold` 0.5, `wake_check_speech_threshold` 0.5) declines the word: the device returns to idle, and another speaker that heard the same word can still win. While a judge is enforced, the election waits up to 1.2 s from the first call for the verdicts. A judge without a score, such as `oww` without a model file, abstains. If Bratan has not answered within 1.6 s, the bridge accepts the word itself before the device shows its error.

While it sends its wake word audio, Voice PE turns off its own voice activity check on detections, so words that the stock behavior would veto reach Bratan. `wake_check_speech: enforce` puts a speech check in its place. The models load when the app starts, so the first check is as quick as the others.

**Settings → Voice → Keep wake word clips**, on by default, keeps each wake word for `wake_clip_ttl` (30 days) in the app's data, excluded from backups. Each takes about 70–100 KB: an xz-compressed stereo WAV, with the processed channel and the 300 ms after the word on the left and the unprocessed channel on the right, and a JSON record of the device's probabilities, the levels, the election, the judges' scores and how the call went. The link under the setting downloads them as a zip. `scripts/wake_eval.py` reads it and prints, for each judge and threshold, how many real wake words the judge would keep and how many false ones it would reject. A wake word counts as real when its call heard words and as false when it heard none; a CSV of labels overrides that. `--wav` writes the clips as WAV files to listen to.

```sh
python3 scripts/wake_eval.py ~/Downloads/wake-clips.zip --wav wake-wavs
```

### Voice PE firmware with a Bratan wake word

`voice_pe/build.sh` builds the official Voice PE release with one extra microWakeWord model and can flash it over the network. Pass the model's `.json` manifest with its `.tflite` next to it. The script needs `uv`, `curl` and `python3`, and caches the toolchain in `~/.cache/bratan-voice-pe`.

```sh
satellite/voice_pe/build.sh path/to/model.json --upload home-assistant-voice-abcdef
```

Use the exact ESPHome node name of the Voice PE, with its device-specific suffix and without `.local`. The script uploads only to that node's `.local` hostname. To update another Voice PE on the same Home Assistant instance, use its own node name. Omit `--upload` to build an image for later use.

`VOICE_PE_TAG` selects the release (default `26.11.0`, the first that can send its wake word audio), and the release's build workflow names the ESPHome version. The script pins the release's `dev` references to that tag. The firmware keeps the device name, Wi-Fi and the encryption key that Home Assistant set, so the device stays paired. On the first connection after flashing it makes the Bratan model the active wake word. The stock firmware hears `stop` only while it speaks, from about two seconds into a reply. This build also hears it while listening and while the answer is prepared, from a second after listening starts, and hands it back to the stock timing when a reply starts: left on from listening, the English `stop` model stopped replies within their first second. After that, changes made in Home Assistant persist. The model keeps its manifest cutoff, and **Wake word sensitivity** applies to the stock models only. The build removes the stock firmware update entity, because installing Nabu Casa's build would remove the Bratan wake word. Rebuild with a newer `VOICE_PE_TAG` instead. To return to stock firmware, flash the release's `home-assistant-voice-esp32s3.ota.bin` with ESPHome OTA.

`ESPHOME_VERSION` builds the release with another ESPHome version than its workflow names. A Voice PE prerelease can be built on an ESPHome beta and take some components from an ESPHome commit until a release includes them: 26.11.0 takes `api`, `micro_wake_word` and `voice_assistant` from the commit of the wake word audio change. With `ESPHOME_VERSION` the script drops such sources, so those components come from the chosen release. If that release lacks a feature the configuration uses, the build fails validation. `ESP_IDF_VERSION` pins the ESP-IDF framework instead of the version the chosen ESPHome release recommends, such as 5.5.6, which 26.11.0 was built with. ESPHome 2026.12 and newer keep ESP-IDF in a cache shared by every project on the machine; `ESPHOME_ESP_IDF_PREFIX` moves it. The script prints where the image is.

```sh
ESPHOME_VERSION=2026.12.1 ESP_IDF_VERSION=5.5.6 satellite/voice_pe/build.sh path/to/model.json
```

The Bratan build keeps two seconds of wake word audio instead of the stock 1.5 s, which an openWakeWord check needs. With wake word audio, the stock firmware plays no wake sound; the Bratan build plays it when Bratan accepts the word, unless **Wake sound** is off.

## Satellite audio protocol

| Step | Wire format |
| --- | --- |
| Connect | `wss://<host>:8102/audio`, subprotocol `bratan-satellite.v2`, header `Authorization: Bearer <pairing token>` |
| Nominate | One JSON text frame `{"type":"wake","confidence":720}`. Confidence is an integer 0–1000. For a Home Assistant speaker, include `speaker_entity` set to the `assist_satellite` entity tied to its token. Optional: `wake_sound_ms` (0–3000); `vad`, an object with any of `onset_ratio`, `quiet_ratio`, `onset_floor` and `quiet_floor`, where a value that is missing or out of range keeps Bratan's default; and `wake`, what the speaker knows of its wake word: `word` (the phrase), `average` and `peak` (its model's sliding-average and highest probability, 0–1), `cutoff` (the model's threshold), `clip` (`true` when the wake word clip follows) and `sound_ms` (how long the device's wake sound plays once its word is accepted, 0–3000). |
| Wake clip | A speaker that nominated with `clip: true` starts sending without waiting for `ready`: one text frame `{"type":"wake_clip","bytes":[<channel 0>,<channel 1>]}` with the clip's size on each channel (even, at most 5 s; 0 without a second channel), then binary frames of at most 8 KiB with channel 0's clip, channel 1's clip and the command as in Listen. A frame may hold the end of one part and the start of the next. Bratan reads them while it chooses a speaker. |
| Announce | Instead of nominating, a Home Assistant speaker that Bratan asked to say a reminder sends `{"type":"announce","announcement":"<id>","speaker_entity":"<entity>"}`. After `ready`, a `reply` with its audio follows at once. Send `playback_started` when the device starts playing it and `playback_failed` if it cannot; then the call continues as after any reply. |
| Wait | `skip` means close silently; its `reason` says why: `election` (another speaker heard the word better), `wake_check` (an enforced judge declined the word), `voice_active` (a conversation is under way) or another reason. `ready` means begin sending audio. Keep a short post-wake buffer on device and flush it only after `ready`, unless the wake word clip is being sent. |
| Listen | Send mono 16 kHz signed PCM16 little-endian. Prefer 20–40 ms per frame. On `processing`, stop sending microphone audio. |
| Reply | After `reply`, mono 24 kHz signed PCM16 little-endian frames arrive while the reply is synthesized. Playback may start before `audio_end`, which marks the end of the reply. |
| Resume | Send `playback_finished` when the device reports completion or local stop, then `listen` when capture actually reopens. |
| Close | `error` and `closed` end the call; an `error` may carry a `code` such as `spending_cap`. A `stop` text frame closes the conversation. |

The app and Home Assistant bridge use the same protocol version and should be upgraded together.
