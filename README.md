# Братан AI

A Home Assistant OS app for text and voice in Russian or English. GPT‑6 Luna streams replies and looks up live entity states. You can save local aliases and approve individual lights and switches for on/off proposals. Each change requires a separate confirmation.

## Try it locally

Run these commands from the repo root with Python 3.12.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r bratan/requirements.txt
PYTHONPATH=bratan .venv/bin/python -m bratan_ai --demo
```

Open [the local demo](http://127.0.0.1:8080). Try “What is the temperature?” or “Turn on the lamp.” Demo mode uses synthetic entities, replies and speech fixtures. It requires zero credentials or paid calls.

Run the integration checks with `PYTHONPATH=bratan .venv/bin/python -m unittest discover -s tests -v`.

## Install on Home Assistant OS

1. Copy the `bratan/` directory into the host's local apps share as `local_apps/bratan`, using Samba or Terminal & SSH. In Home Assistant, open **Settings → Apps → Install app**, check for updates, then install **Bratan AI** under **Local apps**. For another development build, copy the updated folder and choose **Rebuild** in the app controls. [Home Assistant local app instructions](https://contributors.home-assistant.io/apps/guides/testing/#a-real-device)
2. Start the app and open **Web UI**. Turn on **Show in sidebar** if desired. Under **Settings**, enter a project service-account key with Responses access. The key field only supports replacing or removing the key.
3. Try a sensor question. Under **Home**, add a saved alias or grant one specific light or switch the ability to receive on/off proposals.
4. For native full duplex, open HA over HTTPS and select **GPT-Live 1.1** in **Settings → Full-duplex Live model**. Make sure the OpenAI project allows this model. In **Chat**, choose **Start Live**. The browser sends microphone audio to OpenAI during the call. GPT‑Live generates speech directly. Calls end automatically after 45 seconds.
5. For push-to-talk with audio processed on your HA host, configure a local Whisper and Piper Assist pipeline and choose it under **Settings → Local voice pipeline**. [Home Assistant local voice setup](https://www.home-assistant.io/voice_control/voice_remote_local_assistant/)

## Data and limits

The app runs behind HA ingress and verifies an active administrator for each API request. The Supervisor gives it administrative API access. The assistant can only invoke its defined entity tools, and hardware control requires an installation-local grant plus a one-time browser confirmation.

Aliases, settings and estimates are stored under the app’s private `/data` mount. The key is a separate file readable by its owner and is sensitive if included in a backup. Audio and chat are transient in this app. Spoken audio for **Live** and selected text and entity readings for inference go to OpenAI.

Local caps default to $1 daily and $10 monthly, in UTC. The app reserves estimated spend before a provider request and keeps the reservation when final usage is missing. The limits page in your OpenAI project controls the provider-side cap.

## Publish

GitHub Actions verifies changes and builds a multi-architecture GHCR image on a matching version tag such as `v0.1.0`. Set the published package to public and add its image name to `bratan/config.yaml` when ready to distribute prebuilt installations. Keep the local development copy without an `image` key.

Generate a working **Install Bratan AI** badge after choosing the public GitHub URL. The release job also prints it in its summary.

```sh
python3 scripts/install_link.py https://github.com/OWNER/REPO
```

The prototype has fixture coverage for the browser API, HA speech framing and Live audio relay. Native audio latency and HA Green deployment need an on-device test.
