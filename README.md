# Братан AI

A Home Assistant OS app for Russian and English chat, local push-to-talk and full-duplex voice. It discovers your home automatically and asks before changing a device.

## Try it on your computer

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from the repo root.

```sh
uv venv --python 3.15
uv pip install -r requirements-dev.in
.venv/bin/python -m pytest -q
PYTHONPATH=bratan .venv/bin/python -m bratan_ai --demo
```

Open [the local demo](http://127.0.0.1:8080). Ask “What is the temperature?” or “Turn on the lamp.” The demo uses synthetic devices, replies, and speech. It needs no OpenAI key and makes no paid calls.

## Install on Home Assistant OS

Use **Install Bratan AI** from a published release. For local development, copy `bratan/` into the HA host’s `local_apps/bratan` directory and install it under **Settings → Apps → Install app → Local apps**. To update a local build, replace those sources and choose **Rebuild**. [Home Assistant local app instructions](https://contributors.home-assistant.io/apps/guides/testing/#a-real-device)

1. Start the app and open **Web UI** as a Home Assistant administrator. The **Inventory** page fills automatically, even before you add an OpenAI key.
2. Open **Secrets** and save an OpenAI project service-account key with access to your chosen models. Enable Responses for the text agent and Live sessions for direct audio. **Models** selects the reasoning effort and sets the local spending limits.
3. Open **Chat** for text. To test direct audio, open Home Assistant over HTTPS, select a Live model, and choose **Start Live**. Use an Assist pipeline with local Wyoming speech engines such as Whisper and Piper for push-to-talk. [Home Assistant local voice setup](https://www.home-assistant.io/voice_control/voice_remote_local_assistant/)
4. In **Inventory**, allow on/off proposals for individual lights or switches. An administrator confirms each proposed change in Chat. Camera analysis has a separate button that sends one frame from an available camera to OpenAI.

## Inventory and conversations

The HA app creates `/data/bratan.sqlite3` and `/data/inventory.toml` on startup. No setup script is needed. Home Assistant registry events refresh the inventory after devices are added, moved, renamed, or removed. **Inventory** shows the current catalog, downloads the private TOML, and lets you change labels, areas, notes and aliases. Edits follow a registered entity through renames. Removed entities disappear from results, and their edits remain available to clear.

Chat reads recent turns from SQLite as needed. **Private chat** keeps its transcript in the browser session. **Knowledge** manages free-form memories, user-supplied `SKILL.md` files and the tools’ input/output schemas. The agent matches entity names and natural-language measurements locally and asks for clarification when several candidates are equally plausible.

**Models** controls the household voice follow-up window. When household voice history is enabled, a short follow-up can resume one recent conversation across speakers. Say “new conversation” to start fresh or “resume” followed by the thread title. [Satellite setup and protocol](satellite/README.md)

## Data and usage

The installation stores the encrypted API key and its separate master key in the HA app data directory. Treat full backups as sensitive. Audio and camera frames pass through memory during their requests. OpenAI receives audio during Live, the confirmed camera frame during camera analysis, and selected conversation context and tool results for model calls.

The **Usage** page shows rolling 1-, 7-, and 30-day estimates, cache hits, and Live audio seconds. Local caps default to $1 per UTC day and $10 per UTC month. Unsettled provider calls count at their reserved estimate.

GitHub Actions checks the public history, runs tests, and builds a multi-architecture image. A matching version tag publishes the image and includes a one-click installation link in the GitHub release. For a local Git check, run `.venv/bin/python scripts/check_public.py --history`.
