# Room speakers

The app has a TLS WebSocket listener for satellites. It accepts wake metadata before audio, picks one speaker in a 220 ms window, then opens one turn-based conversation. A pairing token grants household voice access. Personal dashboard threads and provider credentials stay on the HA host.

## Try the bridge from Linux

1. Give HA a TLS certificate trusted by the satellite. Place the certificate and key in the HA SSL share as `fullchain.pem` and `privkey.pem`. In the app configuration, enable `satellite_listener` and expose TCP port 8102 on the LAN.
2. Start the app, add an OpenAI API key and create a speaker token under **Secrets → Voice satellites**. Save it in a mode-0600 file on that device. Enable **Save household satellite conversations** to share thread history across rooms.
3. On Linux with ALSA tools installed and the repo’s Python dependencies available, start a test call.

```sh
.venv/bin/python satellite/client.py "wss://${HA_TLS_HOST}:8102/audio" \
  --token-file "$BRATAN_SATELLITE_TOKEN_FILE" --capture default --playback default
```

The reference client starts a call when invoked and closes its ALSA capture during playback. Use the ESPHome integration for the device’s local stop word.

## ESPHome speakers through Home Assistant

The `bratan_voice` integration routes selected local wake words on ThirdReality V&M Assistant Dev Edition and Home Assistant Voice Preview Edition to Bratan's turn-based speaker mode. It uses native ESPHome voice events to close capture and play the response. The device’s local stop word ends playback. The bridge waits for native playback completion, then opens a follow-up in the same conversation. It uses the pause, idle and call limits from **Models** and the household voice history setting. Other wake words use their configured Assist pipelines.

Install on Home Assistant Core 2026.12 as follows.

1. Pair each speaker with Home Assistant through ESPHome. Select a Bratan MicroWakeWord model on the device page. On Voice PE versions that accept custom wake words, place the MicroWakeWord `.json` and matching `.tflite` files in `custom_wake_words/` under the Home Assistant configuration directory, restart Core, and select the model. ThirdReality can also load a model installed on the device. If ThirdReality offers a **Speech Processing** select, choose **Home Assistant** so it sends microphone audio to HA.
2. Enable `satellite_listener` in the Bratan app, assign host port `8102`, and restart the app. The listener accepts `/ssl/bratan-satellite.pem` and `/ssl/bratan-satellite.key`, or the existing `/ssl/fullchain.pem` and `/ssl/privkey.pem`. For a local self-signed certificate, include `IP:127.0.0.1` as a subject alternative name on HAOS and copy the public certificate to the Core configuration directory. Keep the private key in `/ssl`.
3. Create a token for each device under **Bratan AI → Secrets → Voice satellites**. Copy `home_assistant/custom_components/bratan_voice` from this directory into the `custom_components` directory under the HA configuration directory. Configure the paired speaker with its `assist_satellite` entity and native ESPHome media player from the same device. Store the token in `secrets.yaml`.

```yaml
bratan_voice:
  url: wss://127.0.0.1:8102/audio
  ca_file: /config/bratan-satellite-ca.crt
  speakers:
    - satellite: assist_satellite.example_room
      player: media_player.example_room
      token: !secret bratan_room_token
      wake_words: [Братан, ru_bratan_mww]
      # stream: auto  # auto (default), flac or wav
```

4. Restart Core. Say «Братан», ask a question, then say `stop` during the answer. Ask a follow-up after the listening indicator returns. With a publicly trusted certificate, omit `ca_file` and use the certificate's hostname in `url`. The speaker must be able to reach the internal Home Assistant URL for the audio announcement.

The integration uses the native ESPHome Assist subscription in Home Assistant Core 2026.12. Check it after a Core or device firmware update. Other ESPHome speakers can use the same path if they expose native TCP microphone audio and a separate announcement player, and report native voice announcement completion. Add each speaker as another entry under `speakers` with its own pairing token.

Home Assistant streams each reply to the player as FLAC while Bratan is still synthesizing it. It hands the URL to the player once 1.6 seconds of audio are buffered, or when a shorter reply is complete; the stock ThirdReality player played through a 1.5-second transport stall with that much buffered. The format follows the announcement format the player declares to Home Assistant: Voice PE declares 48 kHz FLAC. Players that declare nothing, such as the ThirdReality, and players that only declare other formats receive the complete reply as a finite WAV file, as does any speaker configured with `stream: wav`. `stream: flac` forces 24 kHz streamed FLAC; on the stock ThirdReality player (libmpv 0.35.1 with FFmpeg 4.4.4) it ended with an error after the first buffered second and also failed the next announcement. Avoid streamed CAF on the ThirdReality: larger CAF replies failed to play. The device can fetch the URL again while the announcement is active. Home Assistant removes the URL when playback ends or is stopped. The integration logs each speaker's chosen format when it attaches.

Speech is transcribed live while the user talks, and the shared text agent starts speculatively after a short pause. Bratan saves the turn, allows home changes and releases the reply only after the configured speech pause; see the [voice lifecycle](../docs/live.md). The Usage view shows the estimated transcription cost and the reply synthesis charge alongside text. The dashboard uses the same voice session.

[ThirdReality firmware](https://github.com/thirdreality/voice-music-assistant) · [Voice PE firmware](https://github.com/esphome/home-assistant-voice-pe) · [ESPHome voice assistant](https://esphome.io/components/voice_assistant/)

### Audio at wake-up

Home Assistant starts queuing microphone packets as soon as it receives them after the wake request. It holds up to 24 seconds in memory while the local connection starts, then forwards the oldest queued audio first without imposing a playback-speed delay. On ESPHome devices that supply buffered wake audio, the bridge accepts the trigger immediately and strips the tagged wake-word prefix while keeping subsequent audio. Enable debug logging for `custom_components.bratan_voice` to see connection time and queued audio duration.

ThirdReality firmware v1.2.6 starts its native stream after the wake chime and the player's drain interval. Home Assistant receives microphone audio from that point forward. The Bratan integration works with the stock firmware.

## Satellite audio protocol

| Step | Wire format |
| --- | --- |
| Connect | `wss://<host>:8102/audio`, subprotocol `bratan-satellite.v2`, header `Authorization: Bearer <pairing token>` |
| Nominate | One JSON text frame `{"type":"wake","confidence":720}`. Confidence is an integer 0–1000. |
| Wait | `skip` means close silently. `ready` means begin sending audio. Keep a short post-wake buffer on device and flush it only after `ready`. |
| Listen | Send mono 16 kHz signed PCM16 little-endian. Prefer 20–40 ms per frame. On `processing`, stop sending microphone audio. |
| Reply | After `reply`, mono 24 kHz signed PCM16 little-endian frames arrive while the reply is synthesized. Playback may start before `audio_end`, which marks the end of the reply. |
| Resume | Send `playback_finished` when the device reports completion or local stop, then `listen` when capture actually reopens. On `no_speech`, reopen capture and send `listen`. |
| Close | `error` and `closed` end the call. A `stop` text frame closes the conversation. |

The app and Home Assistant bridge use the same protocol version and should be upgraded together.
