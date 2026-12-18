# Bratan AI guide

How to install, set up and run Bratan on Home Assistant OS. The [README](../README.md) gives the
overview. These documents go deeper: [voice conversations](live.md), [room
speakers](../satellite/README.md), [explicit consent](consent.md), [history analysis](history.md)
and [agent context](agent-context.md).

## Install

Add this repository to Home Assistant with the **Add app repository** button in the README,
then install **Bratan AI**. Each published GitHub release carries the same **Install Bratan AI**
button. To run your own changes, see [Install a local build](#install-a-local-build).

Some features need Home Assistant 2026.12 or newer: setup changes and automation diagnostics
through [MCP](#home-assistant-mcp), the bounded raw history behind [history
analysis](history.md), and the [speaker integration](../satellite/README.md).

## First start

1. Start the app and open **Web UI** as a Home Assistant administrator. **Devices → Inventory**
   fills automatically, even before you add an OpenAI key.
2. Open **Settings → OpenAI** to save your API key, enter model IDs, and set reasoning effort
   and the reply limit (the most tokens one model call may write, reasoning included). The text
   model defaults to `gpt-6-luna`. Choose models compatible with Responses for text, Realtime for
   streamed audio, and Audio Transcriptions for fallback recognition. Edit the local spending
   limits in **Usage**.
3. Add an OpenAI Admin key under **Settings → OpenAI** as well, so that **Usage** shows what
   OpenAI charged. An organization owner creates it on the OpenAI platform under **Settings →
   Organization → Admin keys**: choose **Restricted** permissions, set **Usage API** to
   **Read**, and leave every other permission at **None**. Bratan checks the key with OpenAI
   before it saves it.
4. Open **Chat** and use **Start voice** over HTTPS to start a voice conversation in the
   selected thread. See the [voice lifecycle](live.md).
5. To talk to Bratan from speakers around the house, set up [room
   speakers](../satellite/README.md).

## Permissions and cameras

**Devices → Permissions** lists the device types discovered from Home Assistant's service and
entity registries. Ordinary explicit commands run immediately by default. Each type can instead
use one of these rules:

- **Accept explicit consent in chat or voice** independently checks the user's message against
  the exact plan.
- **Require a button in Chat** requires a click.
- **Block** prevents changes.

Existing **Ask first** rules keep requiring a button. **Room exceptions** give a device type a
different rule in one room. **Default devices or groups** sets the target for commands that
name a device type without a room.

Cameras default to accepting explicit consent for one frame sent to OpenAI; switching a camera
on also needs permission. Expand a camera in **Inventory** to bind its **Camera power
control**, including a template switch. See [explicit consent and camera
binding](consent.md).

Bratan never operates locks, alarm panels, sirens, buttons, updates, scripts, scenes,
automations, or covers that are garage doors, doors or gates.

## The home catalog

The app creates `/data/bratan.sqlite3` and `/data/inventory.toml` on startup. No setup script
is needed. Home Assistant registry events refresh the inventory after devices are added, moved,
renamed or removed. **Devices → Inventory** shows the current catalog, downloads the private
TOML, and lets you change labels, areas and notes. Edits follow a registered entity through
renames. Removed entities disappear from results, and their edits remain available to clear.

Bratan gives the model a compact catalog from Home Assistant's services, areas, entity
metadata, device links and dashboard cards. Custom dashboard measurements are included,
including counters without a standard device class. The model resolves language and selects
exact targets. Entity search covers identifiers, labels, devices, integrations and dashboard
paths, with optional room, type, class and device filters. Period-specific counters use their
current readings. `control_home` validates exact device plans, permissions and capabilities
before execution. See [agent context and tools](agent-context.md).

## Conversations

Text and voice share one agent. Threads retain timestamped tool results and approved camera
frames separately from debug traces. Recent evidence is included automatically;
`recall_context` retrieves older or larger observations from the same conversation. Read
references survive turns and refresh the entity's current state. Follow-ups can inspect a saved
image; `request_camera` checks consent when a new frame is needed. Short spoken or typed
approvals can confirm a recent pending plan in the same conversation. Deleted threads can be
restored from **Trash**. How long all of this is kept is under [Data and
privacy](#data-and-privacy).

`analyze_history` answers questions about the past with aggregates, calendar series, state
durations, transition counts and bounded transformations. It accepts timezone-aware calendar
ranges, and its minimum and maximum come from all recorded states rather than sampled graph
points. It estimates source work before reading Home Assistant, preserves coverage and
precision, and saves the full base result with its query. Follow-ups reuse `previous_result` to
correct an analysis, change periods or replace top-k without losing omitted rows. Saved threads
survive restarts; unrecorded speaker sessions keep their results in session memory only. See
[history analysis](history.md).

## Memories, instructions and tools

Approved memories are shared across chat, dashboard voice and home speakers, and included
without keyword filtering. Save nicknames, preferences and routines in **Settings → Memories**;
extra memory pages load on demand.

**Settings → Prompt and tools** edits the shared agent instructions and the parallel tool
setting. Parallel reads are bounded. **Tools and schemas** on the same page shows each tool's
input and output schemas and controls its availability.

## Web search location

**Settings → Location** sets the place for local web searches that name none, such as the
weather or places nearby: **Off** (Bratan asks where to search), the **Home Assistant home
zone**, or a **Manual location** with a city and a public landmark. A search that names a place
uses that place. [Data and privacy](#data-and-privacy) lists what a search sends.

## Voice

A speaker keeps its context while the call stays open. Once the call ends, the next wake starts
a new conversation. **Settings → Voice** controls the listening timeout and whether to save
speaker conversations in Chat. It also lists the languages spoken at home, as codes such as
`en`, `es` or `zh`, which speech recognition favors when the audio is unclear, and the stop
words: a turn that says only one of them ends the conversation. Both lists start empty; OpenAI
checks the language codes when you save them. See the [voice lifecycle](live.md) and [room
speakers](../satellite/README.md).

## Replies and debug traces

Assistant replies support Markdown in streaming chat, saved threads, voice captions and camera
descriptions. The parser is bundled locally; raw HTML is displayed as text, image URLs do not
load automatically, and links open in a separate tab. User messages and debug traces remain
literal text.

Chat records model requests and responses and tool calls and results in SQLite for every saved
turn. Parts that repeat from turn to turn, such as the instructions, tools and home catalog,
are stored once. The app option `trace_ttl` sets how long these traces are kept. **Chat →
Conversation options → Show debug traces** shows a timeline of model rounds, tool calls and
results for new and saved turns. Conversation context and tool definitions stay collapsed;
repeated input prefixes are grouped separately. Expand individual system, developer and
conversation messages, browse structured results, filter events, or open syntax-highlighted
full JSON and copy a message or the complete trace. Saved action failures include their reason.

## Home Assistant MCP

Optional Home Assistant MCP supplies exposed-entity summaries through `read_home`; exact
readings and device execution retain their registry-backed paths. Enable Home Assistant's MCP
integration with **Device control** and **Read-only**. Bratan uses its existing app access and
falls back to registry reads if MCP is unavailable. See the [MCP
backend](agent-context.md#mcp-backend).

With the native MCP integration on Home Assistant 2026.12 or newer, administrators in Chat and
dashboard voice can move or rename devices, add existing labels, and create, rename or add
aliases to rooms. Setup changes require an explicit request and update the shared catalog.
Automation diagnostics read configuration and retained traces. These operations use a limited
selection of tools from Home Assistant's administrative MCP endpoint. Home-speaker sessions
have their existing household tools.

## Reminders

Ask in Chat or on a speaker, for example “remind me tomorrow evening to go to the store”.
Bratan schedules the reminder in Home Assistant's time zone and sends it as a push to the
recipient's phones through the Home Assistant Companion app. In Chat, “me” is the person linked
to your Home Assistant user. A speaker cannot tell who is talking, so its reminders go to the
only person with a phone, or Bratan asks whom to remind. Bratan finds a person's phones through
their device trackers and uses each phone's `notify.mobile_app_*` service, or its notify entity,
which carries only the title and text.

A reminder plays on a speaker only when you name the room to say it in (“remind me in the
study …”) or ask for the speaker (“… on the speaker”); on a speaker, that means the speaker you
are talking to. If the room has no paired speaker, Bratan asks for another room and creates
nothing. For a speaker reminder the agent also writes the sentence to say, in the language of
the conversation. When the reminder is due, the speaker plays a chime and that sentence in its
reply voice, then listens, so you can postpone the reminder, say it is done or cancel it. The
phone also gets a quiet push as a record. A reminder that is an hour late, a speaker that is
offline or busy for two minutes, a recipient who is away from home, or failed speech synthesis
sends a push with sound instead.

The agent marks a push quiet, normal or urgent (time-sensitive on iOS) and can pick an MDI
icon. A push adds no words of its own: a late one shows ⏰ and the time it was due, and the one
after a speaker reminder shows 🔊 and the room. **Reminders** lists upcoming reminders and how
recent ones were delivered, and cancels them. It also sets the times for “morning”,
“afternoon”, “evening” and “night”, the most urgent push the agent may send, and the push that
follows a speaker reminder. Speaker reminders need the current `bratan_voice` integration; see
[reminders on a speaker](../satellite/README.md#reminders-on-a-speaker).

## Data and privacy

The installation stores the encrypted API and Admin keys and their separate master key in the
Home Assistant app data directory. Treat full backups as sensitive. Audio passes through memory
during requests. Confirmed camera frames and tool observations remain in the thread's SQLite
data, including after a recoverable deletion.

OpenAI receives microphone audio for transcription from detected speech onset (with half a
second of lead-in) until the end of each utterance, including speech that is later discarded;
confirmed frames during camera analysis and visual follow-ups; and selected conversation context
and tool results for model calls. A local web search also sends OpenAI the configured search
location: the manual city and landmark, or the Home zone coordinates with the area found for
them. To find that area, Bratan sends the Home zone, rounded to about 100 m, to the public
Photon geocoder (photon.komoot.io) and keeps the result until the Home zone moves.

A turn is kept for 30 days together with everything saved for it: observations, camera frames,
action reviews and debug traces. A thread, including one in **Trash**, is deleted 30 days after
its last turn. Finished reminders are kept for 30 days and spending receipts for 365 days. The
app options `conversation_ttl` (turns, threads and finished reminders), `usage_ttl` (spending
receipts) and `trace_ttl` (debug traces, at most as long as their turn) change these periods.

## Spending

The **Usage** page shows daily and monthly spending, including transcription and reply audio.
Bratan has no prices of its own. Every hour it reads the organization's charges from OpenAI's
Costs API with the Admin key, and it divides each charge by the quantity OpenAI billed. It
keeps only the resulting prices per model and kind of usage. Each call is priced from the
usage that OpenAI reported for it, and later price changes leave that cost unchanged. Its
receipt keeps the model, those quantities, and the conversation and turn it served, so each
turn's tokens and cost can be totalled. A call to a model that OpenAI has not billed yet waits
for its price.

Local caps default to $1 per UTC day and $10 per UTC month. Unsettled provider calls, and calls
still waiting for a price, count at their reserved amount.

## App options

The app's **Configuration** tab in Home Assistant holds rarely changed options, each with a
default. A value out of range keeps its default and is logged.

| Option | Default | What it sets |
| --- | --- | --- |
| `satellite_listener` | `false` | The TLS listener for [room speakers](../satellite/README.md) |
| `trace_ttl` | `30d` | How long debug traces are kept, in days or hours such as `12h`; at most as long as their turn |
| `conversation_ttl` | `30d` | How long turns, threads and finished reminders are kept |
| `usage_ttl` | `365d` | How long spending receipts are kept, in days; at least `32d` |
| `reply_speech_seconds` | `100` | The longest spoken reply, in seconds |
| `tentative_pause_ms` | `600` | The pause after which a voice answer is prepared, before the pause in **Settings → Voice** confirms it |
| `answer_timeout_seconds` | `25` | How long a spoken answer may take |
| `snooze_minutes` | `10` | How long a reminder is postponed when no time is named |
| `wake_check_peak`, `wake_check_oww`, `wake_check_speech` | `shadow` | The speaker [wake word checks](../satellite/README.md#wake-word-checks): `off`, `shadow` or `enforce` |
| `wake_check_peak_threshold`, `wake_check_oww_threshold`, `wake_check_speech_threshold` | `0.6`, `0.5`, `0.5` | The score each wake word check accepts from |
| `wake_clip_ttl` | `30d` | How long wake word clips are kept |

## Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then set up, lint and
test from the repository root:

```sh
uv venv --python 3.15
uv pip install -r requirements-dev.in
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
node --test tests/*.test.cjs
```

The Node tests include the Markdown renderer's formatting and security checks. The
[demo](../README.md#try-it-without-home-assistant) uses synthetic devices, replies and speech.
It needs no OpenAI key and makes no paid calls.

`tests/test_live_model.py` checks the agent and the consent reviewer on the real model. It is
skipped unless `BRATAN_LIVE_KEY_FILE` names a file that holds an OpenAI API key, and a run
costs a few cents.

### Install a local build

Copy `bratan/` into the Home Assistant host's `local_apps/bratan` directory and install it
under **Settings → Apps → Install app → Local apps**. To update a local build, replace those
sources and choose **Rebuild**. See Home Assistant's [local app
instructions](https://contributors.home-assistant.io/apps/guides/testing/#a-real-device).

### Checks and releases

GitHub Actions checks the public history, lints and tests the code, and builds a
multi-architecture image. A matching version tag publishes the image and includes a one-click
installation link in the GitHub release. For a local Git check, run
`.venv/bin/python scripts/check_public.py --history`.
