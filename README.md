# Братан AI

A Home Assistant OS app for chat and turn-based voice in the dashboard and on home speakers, in the languages your household speaks. It discovers your home automatically and follows your control permissions.

## Try it on your computer

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from the repo root.

```sh
uv venv --python 3.15
uv pip install -r requirements-dev.in
.venv/bin/python -m pytest -q
PYTHONPATH=bratan .venv/bin/python -m bratan_ai --demo
```

Open [the local demo](http://127.0.0.1:8080). Ask “What is the temperature?” or “Turn on the lamp.” The demo uses synthetic devices, replies, and speech. It needs no OpenAI key and makes no paid calls. `tests/test_live_model.py` checks the agent and the consent reviewer on the real model; it is skipped unless `BRATAN_LIVE_KEY_FILE` names a file that holds an OpenAI API key, and a run costs a few cents.

## Install on Home Assistant OS

Use **Install Bratan AI** from a published release. For local development, copy `bratan/` into the HA host’s `local_apps/bratan` directory and install it under **Settings → Apps → Install app → Local apps**. To update a local build, replace those sources and choose **Rebuild**. [Home Assistant local app instructions](https://contributors.home-assistant.io/apps/guides/testing/#a-real-device)

1. Start the app and open **Web UI** as a Home Assistant administrator. **Devices → Inventory** fills automatically, even before you add an OpenAI key.
2. Open **Settings → OpenAI** to save your API key, enter model IDs, and set reasoning effort. The text model defaults to `gpt-6-luna`. Choose models compatible with Responses for text, Realtime for streamed audio, and Audio Transcriptions for fallback recognition. Edit the local spending limits in **Usage**.
3. Add an OpenAI Admin key under **Settings → OpenAI** as well, so that **Usage** shows what OpenAI charged. An organization owner creates it on the OpenAI platform under **Settings → Organization → Admin keys**: choose **Restricted** permissions, set **Usage API** to **Read**, and leave every other permission at **None**. Bratan checks the key with OpenAI before it saves it.
4. Open **Chat** and use **Start voice** over HTTPS to start a voice conversation in the selected thread. [Voice lifecycle](docs/live.md)
5. **Devices → Permissions** lists device types discovered from HA's service and entity registries. Ordinary explicit commands run immediately by default. **Accept explicit consent in chat or voice** independently checks the user's message against the exact plan; **Require a button in Chat** requires a click, and **Block** prevents changes. Existing Ask first rules keep requiring a button. Cameras default to accepting explicit consent for one frame sent to OpenAI; enabling a camera also needs permission. Expand a camera in Inventory to bind its **Camera power control**, including a template switch. **Default devices or groups** sets the target for commands that name a device type without a room. [Consent and camera binding details](docs/consent.md)

## Inventory and conversations

The HA app creates `/data/bratan.sqlite3` and `/data/inventory.toml` on startup. No setup script is needed. Home Assistant registry events refresh the inventory after devices are added, moved, renamed, or removed. **Inventory** shows the current catalog, downloads the private TOML, and lets you change labels, areas and notes. Edits follow a registered entity through renames. Removed entities disappear from results, and their edits remain available to clear.

Bratan gives the model a compact catalog from HA services, areas, entity metadata, device links and dashboard cards. The model resolves language and selects exact targets. Approved memories are shared across text and voice and included without keyword filtering. Save nicknames, preferences and routines in Memories; extra memory pages load on demand. `control_home` validates exact device plans, permissions and capabilities before execution. [Context and tool architecture](docs/agent-context.md)

Custom dashboard measurements are included in the model's catalog, including counters without a standard device class. Entity search covers identifiers, labels, devices, integrations and dashboard paths, with optional room, type, class and device filters. Period-specific counters use their current readings. History accepts timezone-aware calendar ranges and returns first/last/min/max from all recorded states before sampling the graph.

Threads retain timestamped tool results and approved camera frames separately from debug traces. Recent evidence is included automatically; `recall_context` retrieves older or larger observations from the same conversation. Read references survive turns and refresh the entity's current state. Follow-ups can inspect a saved image; `request_camera` checks consent when a new frame is needed. Short spoken or typed approvals can confirm a recent pending plan in the same conversation. Deleted threads can be restored from **Trash**. A turn is kept for 30 days together with everything saved for it: observations, camera frames, action reviews and debug traces. A thread, including one in **Trash**, is deleted 30 days after its last turn. Finished reminders are kept for 30 days and spending receipts for 365 days.

`analyze_history` supports aggregates, calendar series, state durations, transition counts and bounded transformations. It estimates source work before reading HA, preserves coverage and precision, and saves the full base result with its query. Follow-ups reuse `previous_result` to correct an analysis, change periods or replace top-k without losing omitted rows. Saved threads survive restarts; unrecorded speaker sessions keep their results in session memory only. [History analysis contract and limits](docs/history.md)

Chat records model requests and responses and tool calls and results in SQLite for every saved turn. Parts that repeat from turn to turn, such as the instructions, tools and home catalog, are stored once. The app option `trace_ttl` (default `30d`; days or hours, such as `12h`) sets how long these traces are kept, at most as long as their turn. **Chat → Conversation options → Show debug traces** shows a timeline of model rounds, tool calls and results for new and saved turns. Conversation context and tool definitions stay collapsed; repeated input prefixes are grouped separately. Expand individual system, developer and conversation messages, browse structured results, filter events, or open syntax-highlighted full JSON and copy a message or the complete trace. Saved action failures include their reason. **Settings → Prompt and tools** edits the shared agent instructions and the parallel tool setting. Parallel reads are bounded. **Settings → Memories** manages saved memories. **Settings → Prompt and tools → Tools and schemas** shows each tool’s input and output schemas and controls its availability.

Assistant replies support Markdown in streaming chat, saved threads, voice captions and camera descriptions. The parser is bundled locally; raw HTML is displayed as text, image URLs do not load automatically, and links open in a separate tab. User messages and debug traces remain literal text. Run `node --test tests/*.test.cjs` for the renderer's formatting and security checks.

A speaker keeps its context while the call stays open. Once the call ends, the next wake starts a new conversation. **Settings → Voice** controls the listening timeout and whether to save speaker conversations in Chat. It also lists the languages spoken at home, as codes such as `en`, `es` or `zh`, which speech recognition favors when the audio is unclear, and the stop words: a turn that says only one of them ends the conversation. Both lists start empty; OpenAI checks the language codes when you save them. [Satellite setup and protocol](satellite/README.md)

Optional HA MCP supplies exposed-entity summaries through `read_home`; exact readings and device execution retain their registry-backed paths. Enable HA's MCP integration with Device control and Read-only. Bratan uses its existing app access and falls back to registry reads if MCP is unavailable.

With the native MCP integration on Home Assistant 2026.12 or newer, administrators in Chat and dashboard voice can move or rename devices, add existing labels, and create, rename or add aliases to rooms. Setup changes require an explicit request and update the shared catalog. Automation diagnostics read configuration and retained traces. These operations use a limited selection of tools from HA's administrative MCP endpoint. Home-speaker sessions have their existing household tools.

## Reminders

Ask in Chat or on a speaker, for example “remind me tomorrow evening to go to the store”. Bratan schedules the reminder in Home Assistant's time zone and sends it as a push to the recipient's phones through the Home Assistant Companion app. In Chat, “me” is the person linked to your Home Assistant user. A speaker cannot tell who is talking, so its reminders go to the only person with a phone, or Bratan asks whom to remind. Bratan finds a person's phones through their device trackers and uses each phone's `notify.mobile_app_*` service, or its notify entity, which carries only the title and text.

A reminder plays on a speaker only when you name the room to say it in (“remind me in the study …”) or ask for the speaker (“… on the speaker”); on a speaker, that means the speaker you are talking to. If the room has no paired speaker, Bratan asks for another room and creates nothing. For a speaker reminder the agent also writes the sentence to say, in the language of the conversation. When the reminder is due, the speaker plays a chime and that sentence in its reply voice, then listens, so you can postpone the reminder, say it is done or cancel it. The phone also gets a quiet push as a record. A reminder that is an hour late, a speaker that is offline or busy for two minutes, a recipient who is away from home, or failed speech synthesis sends a push with sound instead.

The agent marks a push quiet, normal or urgent (time-sensitive on iOS) and can pick an MDI icon. A push adds no words of its own: a late one shows ⏰ and the time it was due, and the one after a speaker reminder shows 🔊 and the room. **Reminders** lists upcoming reminders and how recent ones were delivered, and cancels them. It also sets the times for “morning”, “afternoon”, “evening” and “night”, the most urgent push the agent may send, and the push that follows a speaker reminder. Speaker reminders need the current `bratan_voice` integration; see [reminders on a speaker](satellite/README.md#reminders-on-a-speaker).

## Data and usage

The installation stores the encrypted API and Admin keys and their separate master key in the HA app data directory. Treat full backups as sensitive. Audio passes through memory during requests. Confirmed camera frames and tool observations remain in the thread's SQLite data, including after a recoverable deletion. OpenAI receives microphone audio for transcription from detected speech onset (with half a second of lead-in) until the end of each utterance, including speech that is later discarded, confirmed frames during camera analysis and visual follow-ups, and selected conversation context and tool results for model calls.

The **Usage** page shows daily and monthly spending, including transcription and reply audio. Bratan has no prices of its own. Every hour it reads the organization's charges from OpenAI's Costs API with the Admin key, and it divides each charge by the quantity OpenAI billed. It keeps only the resulting prices per model and kind of usage. Each call is priced from the usage that OpenAI reported for it, and later price changes leave that cost unchanged. Its receipt keeps the model, those quantities, and the conversation and turn it served, so each turn's tokens and cost can be totalled. A call to a model that OpenAI has not billed yet waits for its price. Local caps default to $1 per UTC day and $10 per UTC month. Unsettled provider calls, and calls still waiting for a price, count at their reserved amount.

GitHub Actions checks the public history, runs tests, and builds a multi-architecture image. A matching version tag publishes the image and includes a one-click installation link in the GitHub release. For a local Git check, run `.venv/bin/python scripts/check_public.py --history`.
