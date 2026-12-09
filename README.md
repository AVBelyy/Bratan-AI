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
3. Open **Chat** and use **Record** over HTTPS to start the selected Live model. If you also configure a local Wyoming Assist pipeline, the voice picker offers local push-to-talk. [Home Assistant local voice setup](https://www.home-assistant.io/voice_control/voice_remote_local_assistant/)
4. **Inventory → Control permissions** lists device types discovered from HA's service and entity registries. Ordinary explicit commands run immediately by default. Change a type or a room to **Ask first** or **Disabled** to override that behavior. **Default devices or groups** sets the target for commands that name a device type without a room. Camera reviews always ask before sending one frame to OpenAI and say when the camera must be turned on.

## Inventory and conversations

The HA app creates `/data/bratan.sqlite3` and `/data/inventory.toml` on startup. No setup script is needed. Home Assistant registry events refresh the inventory after devices are added, moved, renamed, or removed. **Inventory** shows the current catalog, downloads the private TOML, and lets you change labels, areas, notes and aliases. Edits follow a registered entity through renames. Removed entities disappear from results, and their edits remain available to clear.

Bratan prepares a local discovery profile from HA services, areas, entity metadata, device links and dashboard cards. It saves the profile in SQLite and refreshes it as the inventory changes. Common room commands, battery summaries and some current climate readings use the local profile. Other requests get a short list of likely entities when the profile finds a match. Each thread retains references to previously retrieved memories and skills and reloads their current contents within its context budget.

Custom dashboard measurements are included in the model's catalog, including counters without a standard device class. Entity search covers identifiers, labels, devices, integrations and dashboard paths, with optional room, type, class and device filters. Period-specific counters use their current readings. History accepts timezone-aware calendar ranges and returns first/last/min/max from all recorded states before sampling the graph.

Threads retain timestamped tool results and confirmed camera frames separately from debug traces. Recent evidence is included automatically; `recall_context` retrieves older or larger observations from the same conversation. Read references survive turns and refresh the entity's current state. Follow-ups can inspect a saved image; `request_camera` asks for confirmation when a new frame is needed. Deleted threads can be restored from **Deleted**.

`read_history` reads raw states for an explicit period of up to seven days per request. Its sample array may be downsampled; the summary uses every returned state. A requested window does not describe the recorder's full retention range. For numeric minimum/maximum over longer periods, `read_statistics` uses Home Assistant's retained hourly and five-minute statistics and supplements the last hour with raw history. Its `all_available` scope has no lookback limit. Results report their sources and limitations, including unavailable recent history and interval precision; they do not provide exact occurrence times or imply that older raw history is absent. No direct database access or extra recorder retention is required.

Chat records model requests and responses, tool calls and results, and requests handled locally in SQLite. **Debug mode** shows those records for new and saved turns. **Models → System prompts and tools** edits the text and Live instructions and the parallel tool setting. Parallel reads are bounded. **Knowledge** manages free-form memories, user-supplied `SKILL.md` files and tool access.

Assistant replies support Markdown in streaming chat, saved threads, voice captions and camera descriptions. The parser is bundled locally; raw HTML is displayed as text, image URLs do not load automatically, and links open in a separate tab. User messages and debug traces remain literal text. Run `node --test tests/*.test.cjs` for the renderer's formatting and security checks.

**Models** controls the household voice follow-up window. When household voice history is enabled, a short follow-up can resume one recent conversation across speakers. Say “new conversation” to start fresh or “resume” followed by the thread title. [Satellite setup and protocol](satellite/README.md)

## Data and usage

The installation stores the encrypted API key and its separate master key in the HA app data directory. Treat full backups as sensitive. Audio passes through memory during requests. Confirmed camera frames and tool observations remain in the thread's SQLite data, including after a recoverable deletion. OpenAI receives audio during Live, confirmed frames during camera analysis and visual follow-ups, and selected conversation context and tool results for model calls.

The **Usage** page shows rolling 1-, 7-, and 30-day estimates, cache hits, and Live audio seconds. Local caps default to $1 per UTC day and $10 per UTC month. Unsettled provider calls count at their reserved estimate.

GitHub Actions checks the public history, runs tests, and builds a multi-architecture image. A matching version tag publishes the image and includes a one-click installation link in the GitHub release. For a local Git check, run `.venv/bin/python scripts/check_public.py --history`.
