# Room speakers

The app has a TLS WebSocket listener for satellites. It accepts wake metadata before audio, picks one speaker in a 220 ms window, then opens a single GPT‑Live session. A pairing token grants household voice access. Personal dashboard threads and provider credentials stay on the HA host.

## Try the bridge from Linux

1. Give HA a TLS certificate trusted by the satellite. Place the certificate and key in the HA SSL share as `fullchain.pem` and `privkey.pem`. In the app configuration, enable `satellite_listener` and expose TCP port 8102 on the LAN.
2. Start the app, enable a Live model under **Models** and create a speaker token under **Secrets → Voice satellites**. Save it in a mode-0600 file on that device. Enable **Save household satellite conversations** to share thread history across rooms.
3. On Linux with ALSA tools installed and the repo’s Python dependencies available, start a test call.

```sh
.venv/bin/python satellite/client.py "wss://${HA_TLS_HOST}:8102/audio" \
  --token-file "$BRATAN_SATELLITE_TOKEN_FILE" --capture default --playback default
```

Use an echo-cancelled capture device for full duplex. The reference client starts a call when invoked. Connect it to a local trigger during development.

## ESPHome speakers through Home Assistant

The `bratan_voice` integration routes selected local wake words on ThirdReality V&M Assistant Dev Edition and Home Assistant Voice Preview Edition to the same Live session as the dashboard. It uses the native ESPHome microphone stream and a separate announcement stream so the enhanced microphone stays open during playback. It uses the Live pause, idle and call limits from **Models** and the household voice history setting. Other wake words use their configured Assist pipelines.

Install on Home Assistant Core 2026.12.1 as follows.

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
```

4. Restart Core. Say «Братан», ask a question, then interrupt the reply with a follow-up in the same call. With a publicly trusted certificate, omit `ca_file` and use the certificate's hostname in `url`. The speaker must be able to reach the internal Home Assistant URL for the audio announcement.

The integration uses the native ESPHome Assist subscription in Home Assistant Core 2026.12.1. Check it after a Core or device firmware update. Other ESPHome speakers can use the same path if they expose native TCP microphone audio and a separate announcement player, and deliver echo-cancelled microphone audio during playback.

[ThirdReality firmware](https://github.com/thirdreality/voice-music-assistant) · [Voice PE firmware](https://github.com/esphome/home-assistant-voice-pe) · [ESPHome voice assistant](https://esphome.io/components/voice_assistant/)

### Audio at wake-up

Home Assistant starts queuing microphone packets as soon as it receives them after the wake request. It holds up to 24 seconds in memory while the local connection and GPT-Live session start, then forwards the oldest queued audio first without imposing a playback-speed delay. On ESPHome devices that supply buffered wake audio, the bridge accepts the trigger immediately and strips the tagged wake-word prefix while keeping subsequent audio. Enable debug logging for `custom_components.bratan_voice` to see connection time and queued audio duration.

ThirdReality firmware v1.2.6 starts the native stream after the wake chime and clears the mic ring at that point. On stock firmware, pause until the end of the chime so the start of the request reaches Home Assistant. To capture speech during that interval, apply the [immediate wake audio patch](thirdreality/immediate-wake-audio.patch) to the vendor source at `v1.2.6` and rebuild its `linux-voice-assistant-cpp` package using the vendor Buildroot instructions. The patch uses the listening LED for the selected phrase, keeps a 200 ms ring on the speaker, and sends that audio only after the wake trigger.

Set `LVA_IMMEDIATE_WAKE_WORD=Братан` in the environment of the device's `linux-voice-assistant-cpp` service when launching the patched binary. Use the exact wake phrase from the model manifest. Back up the original executable and launch configuration before replacing them. Restoring both and restarting the voice service returns the device to stock behavior.

## Satellite audio protocol

| Step | Wire format |
| --- | --- |
| Connect | `wss://<host>:8102/audio`, subprotocol `bratan-satellite.v1`, header `Authorization: Bearer <pairing token>` |
| Nominate | One JSON text frame `{"type":"wake","confidence":720}`. Confidence is an integer 0–1000. |
| Wait | `skip` means close silently. `ready` means begin sending audio. Keep a short post-wake buffer on device and flush it only after `ready`. |
| Duplex | Binary frames contain mono, 24 kHz, signed PCM16 little-endian. Prefer 20–40 ms per uplink frame. Server sends audio in the same format. |
| Control | JSON events have `type` and `value`. `interrupt` drops queued playback. `review` is pending in the HA dashboard. `error` and `closed` end the call. A `stop` text frame requests an orderly close. |
