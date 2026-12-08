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

## ThirdReality firmware integration

The Dev Edition vendor firmware handles wake-word inference and echo cancellation on the device. Its stock HA Assist transport sends utterances for STT and plays TTS replies. Native Live uses this repository’s socket protocol. A firmware adapter should route the vendor’s echo-cancelled PCM path to the socket after wake, and route incoming PCM to the playback path that feeds the echo-cancellation reference. Preserve the vendor microphone mute. Install a trained MicroWakeWord model using the vendor’s model directory. The model and the firmware adapter require on-device commissioning. [ThirdReality firmware source](https://github.com/thirdreality/voice-music-assistant/tree/linux-voice-assistant/buildroot/package/thirdreality/linux-voice-assistant-cpp)

| Step | Wire format |
| --- | --- |
| Connect | `wss://<host>:8102/audio`, subprotocol `bratan-satellite.v1`, header `Authorization: Bearer <pairing token>` |
| Nominate | One JSON text frame `{"type":"wake","confidence":720}`. Confidence is an integer 0–1000. |
| Wait | `skip` means close silently. `ready` means begin sending audio. Keep a short post-wake buffer on device and flush it only after `ready`. |
| Duplex | Binary frames contain mono, 24 kHz, signed PCM16 little-endian. Prefer 20–40 ms per uplink frame. Server sends audio in the same format. |
| Control | JSON events have `type` and `value`. `interrupt` drops queued playback. `review` is pending in the HA dashboard. `error` and `closed` end the call. A `stop` text frame requests an orderly close. |
