# Room speakers

Bratan talks through ESPHome voice speakers such as Home Assistant Voice PE. The `bratan_voice` integration in Home Assistant routes the speaker's Bratan wake words to the app, and the app listens for speakers on a TLS port. A speaker's pairing token grants household voice access only: personal chats and the OpenAI keys stay with the app.

## How a speaker is chosen

Every speaker that hears the wake word calls in. Of those that call in the first 0.22 seconds, the one that heard the word best gets the conversation, and the others go back to idle:

- The clearest word on the unprocessed microphone channel wins. The Bratan firmware measures it; other Voice PE firmware (from 26.11) sends the word's audio, which takes up to 0.8 seconds. Speakers within 1.5 dB of it are ranked by their wake word model's probability, then by arrival. An enforced [check](#wake-word-checks) takes up to 1.2 seconds in all.
- If a speaker offers neither, the highest reported confidence wins, then the first to arrive.

A wake word takes the conversation over from another speaker that only waits for a follow-up, unless that one heard it better; otherwise it is ignored.

## Set up an ESPHome speaker

The integration needs Home Assistant 2026.12 or newer.

1. Pair the speaker with Home Assistant through ESPHome, and choose a Bratan wake word on its device page. Voice PE runs only the wake word models built into its firmware, so build it with yours first: see [Voice PE firmware](#voice-pe-firmware-with-a-bratan-wake-word). Home Assistant also lists models from `custom_wake_words/` for Voice PE, but its firmware can't run them, and choosing one leaves it without a wake word. If the device has a **Speech Processing** select, choose **Home Assistant**.
2. Give the app a TLS certificate: `/ssl/bratan-satellite.pem` and `/ssl/bratan-satellite.key`, or else `/ssl/fullchain.pem` and `/ssl/privkey.pem`. For a self-signed certificate, include `IP:127.0.0.1` as a subject alternative name and copy the public certificate into Home Assistant's configuration directory; keep the private key in `/ssl`. Then turn on `satellite_listener` in the app's configuration, map host port 8102 to it, and restart the app. A renewed certificate is used within an hour.
3. In **Bratan AI → Devices → Speakers**, find the speaker and choose **Create pairing token**. The token is shown once and works only for that speaker. Save it as its own entry in `secrets.yaml`, named after the device rather than the room, so that it still fits when the speaker moves.
4. Copy `home_assistant/custom_components/bratan_voice` into the `custom_components` folder of your Home Assistant configuration, and add each speaker to `configuration.yaml` with its `assist_satellite` entity and the ESPHome media player of the same device:

   ```yaml
   bratan_voice:
     url: wss://127.0.0.1:8102/audio
     ca_file: /config/bratan-satellite-ca.crt
     speakers:
       - satellite: assist_satellite.example_voice_abcdef
         player: media_player.example_voice_abcdef
         token: !secret bratan_speaker_voice_pe_abcdef
         wake_words: ["Братан"]
         prime_ms: 400
   ```

   With a publicly trusted certificate, leave out `ca_file` and use the certificate's host name in `url`.
5. Restart Home Assistant. Say the wake word, ask a question, and ask a follow-up when the listening light comes back. Say "stop" during a reply to end the conversation.

The speaker must be able to reach Home Assistant's internal URL, because it fetches replies from there.

Each speaker entry takes these options:

| Option | Default | What it sets |
| --- | --- | --- |
| `satellite` | required | The speaker's `assist_satellite` entity, the one its token was made for |
| `player` | required | The ESPHome media player of the same device |
| `token` | required | The speaker's pairing token |
| `wake_words` | required | The wake words that go to Bratan, as each model's manifest names them (`wake_word`), or the model's id for a device that reports only that. Other wake words keep their Assist pipelines. |
| `wake_audio` | `true` | Ask a device that can send the audio of its wake word, such as Voice PE from firmware 26.11, to send it. Set `false` to keep the device's stock wake behavior. |
| `accept_sound_ms` | `1000` | With wake word audio: how long the wake sound plays once Bratan accepts the word, as the Bratan Voice PE firmware does. `0` for a device that plays none. |
| `wake_sound_ms` | `0` | Without wake word audio: how long the wake sound covers the start of the microphone stream. Use `700` for Voice PE with its wake sound on. |
| `prime_ms` | `1600` | How much reply audio Home Assistant buffers before the player starts. Voice PE recovers from gaps, and `400` suits it. |
| `early_stream` | `false` | Connect the player while the reply is still being written: it starts sooner, and during a web or place search the speaker says what Bratan is looking up. For players that wait for the audio, as Voice PE's does from ESPHome 2026.12. |
| `stream` | `auto` | The reply format: `auto`, `flac` to always stream, or `wav` to send the finished reply |
| `vad` | | Speech detection levels: see [Speech detection](#speech-detection) |

The `bratan_voice.reload` action applies changed settings without a restart; a speaker whose settings changed reconnects, which ends its open call. Restart Home Assistant after updating the integration's files.

Bratan answers "what's the temperature in here?" for the room of the speaker's `assist_satellite` entity, or else of its device, and prefers that room when you name none: set it in Home Assistant. Renaming the device or moving it to another room keeps its pairing. A new `assist_satellite` entity ID needs a new token.

Other ESPHome speakers work if they send microphone audio over the ESPHome API, have a separate announcement media player, and report when an announcement has finished.

The integration uses private parts of Home Assistant's ESPHome integration, all named in `internals.py`. If a Home Assistant update renames one, the integration logs which and leaves the speaker on its stock Assist pipeline.

## During a conversation

After each reply, the device reopens its microphone; if it hasn't within 1.5 seconds, the integration does. The device's stop word ends the conversation. A reply cut short by the button or a player error also ends it. See [voice conversations](../docs/live.md) for how turns work and how to read the logs.

Home Assistant streams each reply as 24 kHz FLAC while Bratan synthesizes it. Players without FLAC announcements get the finished reply as WAV.

After the wake word, Home Assistant holds up to 24 seconds of microphone audio while the connection to Bratan opens, so nothing said after it is lost. With `wake_audio` on, the integration also asks the device for the audio of its wake word and sends it to Bratan first, for the election and the wake word checks. A Voice PE that sends it lights up at once.

## Speech detection

Bratan hears speech by its loudness against the room's background level, in 20 ms blocks. Speech starts above `onset_ratio` times the background (4 by default) and at least `onset_floor` RMS (120), and pauses below `quiet_ratio` times it (3) and `quiet_floor` RMS (90). The defaults suit Voice PE. For a quieter or noisier microphone, set any of them in the speaker's `vad`, for example `vad: {onset_floor: 100, quiet_floor: 80}`; the others keep their defaults.

## Wake word checks

Voice PE from firmware 26.11 can send about two seconds of audio up to its wake word, on both microphone channels, and then waits up to two seconds for a verdict. Bratan uses that audio for the election and gives the word two checks:

- `peak`: the device's wake word model's highest probability during the word, from its debug log, or the same model's over the processed channel, if higher, when its `.json` and `.tflite` are in `/share/microwakeword/` on the Home Assistant host.
- `speech`: the highest speech probability that Silero VAD finds in the processed channel.

The app options `wake_check_peak` and `wake_check_speech` set each check to `off`, `shadow` (the default: only logged) or `enforce`. A score below an enforced check's threshold (0.5 by default) declines the word, and the next speaker's audio is checked. Once one passes, the word counts for every speaker that measured it. The rest is checked after the election, for the record. A check without a score abstains, unless the promised audio never came: then an enforced check declines. If Bratan hasn't answered within 1.6 seconds, the integration accepts the word itself.

While it sends wake word audio, Voice PE skips its own voice activity check, so words that the stock firmware would drop reach Bratan; `wake_check_speech: enforce` puts a speech check in its place.

**Settings → Voice → Keep wake word clips**, on by default, keeps each wake word's audio, with the device's probabilities, the election, the check scores and how the call went, for `wake_clip_ttl` (30 days), outside backups. **Download clips** gets them as a zip file, and `scripts/wake_eval.py` counts the checks' right and wrong decisions and how many real and false wake words each threshold would keep. A wake word counts as real when its call heard words; a declined one needs `--labels`. `--wav` writes the clips as WAV files.

```sh
python3 scripts/wake_eval.py ~/Downloads/wake-clips.zip --wav wake-wavs
```

## Voice PE firmware with a Bratan wake word

`voice_pe/build.sh` builds the official Voice PE firmware with your microWakeWord model added, and can flash it over the network. Pass the model's `.json` manifest, with its `.tflite` beside it. The script needs `uv`, `curl` and `python3`, and caches its tools in `~/.cache/bratan-voice-pe`.

```sh
satellite/voice_pe/build.sh path/to/model.json --upload home-assistant-voice-abcdef
```

`--upload` takes the device's exact ESPHome node name, without `.local`, and flashes only that device. Without it, the script only builds the image and prints where it is.

The firmware keeps the device's name, Wi-Fi and encryption key, so the device stays paired. Compared with the stock firmware, it:

- makes your model the active wake word on its first connection after flashing. Later choices in Home Assistant stick, and **Wake word sensitivity** applies to the stock models only.
- carries the LED ring's rotation through the voice phases. A clockwise arc grows during synthesis and closes as the reply starts.
- keeps two seconds of wake word audio instead of 1.5, and tells Bratan at once how clearly it heard the word.
- keeps its Wi-Fi radio awake during a conversation, so that audio and replies arrive sooner.
- plays the wake sound when Bratan accepts the word, unless **Wake sound** is off.
- has no firmware update entity, because installing Nabu Casa's build would remove your wake word. Rebuild with a newer `VOICE_PE_TAG` instead.

To return to the stock firmware, flash the release's `home-assistant-voice-esp32s3.ota.bin` with ESPHome OTA.

Environment variables choose what to build:

- `VOICE_PE_TAG`: the Voice PE release, `26.11.0` by default, the first that can send wake word audio.
- `ESPHOME_VERSION`: another ESPHome release than the one the Voice PE release names. The build fails if it lacks a feature the firmware uses.
- `ESP_IDF_VERSION`: an ESP-IDF version instead of the one ESPHome recommends, such as 5.5.6, which 26.11.0 was built with.
- `ESPHOME_ESP_IDF_PREFIX`: where ESPHome 2026.12 and newer keep ESP-IDF, by default a cache shared by every ESPHome project on the machine.

```sh
ESPHOME_VERSION=2026.12.1 ESP_IDF_VERSION=5.5.6 satellite/voice_pe/build.sh path/to/model.json
```

## Reminders on a speaker

To say a due reminder, Bratan has the integration play it on the idle speaker, through its `bratan_voice.announce` action, as an announcement that starts a conversation. So you can postpone the reminder, mark it done or cancel it. If that fails, Bratan sends a push instead. There is nothing to set up.

## Test from a Linux computer

`satellite/client.py` is a reference client that calls Bratan from a Linux computer with ALSA:

1. Give the app a certificate and turn on the listener (step 2 above), with port 8102 open on your network. If the computer doesn't trust the certificate, pass its CA with `--ca-file`.
2. Under **Devices → Speakers → Standalone clients**, create a token and save it in a file only you can read (mode 0600).
3. With the repository's Python dependencies installed, start a call:

```sh
.venv/bin/python satellite/client.py "wss://${HA_TLS_HOST}:8102/audio" \
  --token-file "$BRATAN_SATELLITE_TOKEN_FILE" --capture default --playback default
```

The client calls in when it starts and closes its microphone during replies. It has no stop word. **Save conversations from home speakers** shows its calls in Chat.

## Satellite audio protocol

The app and the integration speak the same protocol version; update them together.

| Step | Wire format |
| --- | --- |
| Connect | `wss://<host>:8102/audio`, subprotocol `bratan-satellite.v2`, header `Authorization: Bearer <pairing token>` |
| Nominate | One JSON text frame `{"type":"wake","confidence":720}`, with an integer confidence from 0 to 1000. A Home Assistant speaker adds `speaker_entity`, the `assist_satellite` entity of its token. Optional: `wake_sound_ms` (0–3000); `vad`, with any of `onset_ratio`, `quiet_ratio`, `onset_floor` and `quiet_floor` (a missing or out-of-range value keeps Bratan's default); and `wake`, what the speaker knows of its wake word: `word` (the phrase), `average` and `peak` (its model's sliding-average and highest probability, 0–1), `cutoff` (the model's threshold), `clarity` (how far the word rose over the background, in dB), `clip` (`true` when the wake word audio follows) and `sound_ms` (how long the wake sound plays once the word is accepted, 0–3000). `asides: true` asks for `aside` events. |
| Wake clip | A speaker that nominated with `clip: true` sends at once, without waiting for `ready`: a text frame `{"type":"wake_clip","bytes":[<channel 0>,<channel 1>]}` with the size of each channel's clip (even, at most 5 seconds; 0 without a second channel), then binary frames of at most 8 KiB: channel 0's clip, channel 1's clip, then the command as in Listen. A frame may hold the end of one part and the start of the next. |
| Announce | Instead of nominating, a Home Assistant speaker that Bratan asked to say a reminder sends `{"type":"announce","announcement":"<id>","speaker_entity":"<entity>"}`. After `ready`, a `reply` with its audio follows at once. Send `playback_started` when the device starts playing it, or `playback_failed` if it can't; the call then goes on as after any reply. |
| Wait | `skip` means close quietly. Its `reason` says why: `election` (another speaker heard the word better), `wake_check` (an enforced check declined the word), `voice_active` (a conversation is under way) or another reason. `ready` means start sending audio. Keep a short buffer of what follows the wake word on the device, and send it only after `ready`, unless the wake word audio is being sent. |
| Listen | Send mono 16 kHz signed 16-bit little-endian PCM, preferably 20–40 ms per frame. On `processing`, stop sending microphone audio. |
| Reply | After `reply`, mono 24 kHz signed 16-bit little-endian PCM frames arrive as they are synthesized. Playback may start before `audio_end`, the end of the reply. |
| Reply progress | Between `reply` and its audio: `synthesizing` when synthesis starts, and at most one `aside`, base64 PCM to play while Bratan searches. |
| Resume | Send `playback_finished` when the device reports that playback finished or was stopped, then `listen` when the microphone has actually reopened. |
| Close | `error` and `closed` end the call; an `error` may carry a `code` such as `spending_cap`. Send a `stop` text frame to end the conversation. |
