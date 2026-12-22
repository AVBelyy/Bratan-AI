# Bratan AI guide

How to install, set up and use Bratan on Home Assistant OS. The [README](../README.md) gives the
overview. These docs go deeper: [voice conversations](live.md), [room
speakers](../satellite/README.md), [explicit consent](consent.md), [history analysis](history.md)
and [agent context](agent-context.md).

## Install

Add this repository to Home Assistant with the **Add app repository** button in the README, then
install **Bratan AI**. Each GitHub release has the same button. To run your own changes, see
[Install a local build](#install-a-local-build).

Some features need Home Assistant 2026.12 or newer: setup changes and automation diagnostics
through [MCP](#home-assistant-mcp), raw history in [history analysis](history.md), and the
[speaker integration](../satellite/README.md).

## First start

1. Start the app and open its **Web UI** (administrators only). **Devices → Inventory** fills in
   by itself, even before you add an OpenAI key.
2. In **Settings → Models & keys**, save your OpenAI API key. The same page picks the models, reasoning
   effort, reply limit and prompt cache time. For speech, choose the STT and TTS providers independently:
   - ElevenLabs STT: create a restricted API key with Speech to Text access, save it in the
     ElevenLabs key panel and choose ElevenLabs with model ID `scribe_v3_live`.
   - Inworld TTS: in Manage → API Keys, create a Standard key (no Voice or Router write
     permissions needed), copy its Base64 credential as-is, save it in the Inworld key panel
     and choose Inworld with model ID `inworld-tts-2` and a voice ID such as `Lev`.
   - Keep the OpenAI fallback toggles enabled for reliability. Both OpenAI speech model IDs
     and its reply voice remain saved when another provider is selected.
   - Credentials are encrypted at rest; configured tariff changes apply to future calls.
3. Add an OpenAI Admin key there too, so that **Usage** shows what OpenAI charged. An
   organization owner creates it on the OpenAI platform under **Settings → Organization → Admin
   keys**, with **Restricted** permissions: **Read** for **Usage API**, **None** for the rest.
4. Open **Chat** and ask away. Over HTTPS, **Start voice** starts a voice conversation.
5. To talk to Bratan from speakers around the house, set up [room
   speakers](../satellite/README.md).

## Permissions and cameras

**Devices → Permissions** sets what Bratan may change, for each type of device:

- **Run immediately** (the default).
- **Accept explicit consent in chat or voice**: the change runs only if your message clearly asks
  for it; otherwise a confirmation card appears. See [explicit consent](consent.md).
- **Require a button in Chat**: every change waits for a click on its card.
- **Block**: Bratan can't change it.

**Room exceptions** give a type a different rule in one room, and a device without a room follows
its type's strictest rule. **Default devices or groups** picks what "turn on the lamp" means when
you name no room. Cards for requests made on a speaker appear in Chat for 90 seconds.

Cameras can't be set to **Run immediately**. By default, a clear request sends one frame to
OpenAI, and a less clear one brings a card. Switching a camera on is a separate change with its
own permission; choose the switch under **Camera power control** in **Devices → Inventory**.

Bratan never operates locks, alarm panels, sirens, buttons, updates, scripts, scenes,
automations, or garage doors, doors and gates.

## The home catalog

Bratan reads Home Assistant's registries, services and dashboards when it starts, and again
whenever entities, devices, rooms or dashboards change. Nothing needs to be exposed to Assist.
Each turn, the model gets a compact catalog of the home without states, and reads states with
tools. See [agent context](agent-context.md).

**Devices → Inventory** shows the catalog. There you can give an entity your own label, room and
note for Bratan without changing Home Assistant, and your edits follow it through renames.
**Download TOML** exports the catalog with your edits; keep that file private.

## Conversations

Chat and voice use the same agent. A chat keeps its turns, tool results and camera frames, so
follow-ups can build on them. Deleted chats go to **Trash**, where you can restore them until
they expire.

Memories hold nicknames, preferences and routines, shared by Chat and voice. Ask Bratan to
remember something, or edit memories in **Settings → Memories**. **Settings → Prompt and tools**
edits the system prompt and turns tools on or off.

## Web search

When its home tools can't answer, Bratan can search the web through OpenAI, once per turn. The
agent can rephrase, translate and correct the query. It is instructed to keep private context
out of public searches; this is a model instruction, not a guaranteed data-loss prevention
filter. Intentional disclosure requires explicit permission in the current user request;
the search agent applies that rule without a separate consent-evaluation call.
After a search, the turn can't change anything.

In **Settings → Models & keys**, **Web search output limit** sets the token budget for the search,
including reasoning. It shares the reasoning effort setting with chat and voice replies.

**Settings → Location** sets where local searches look, as for the weather: **Off** (the default:
Bratan asks), the **Home Assistant home zone**, or a **manual location**. A search that names a
place uses that place.

## Voice

A voice conversation keeps its context until the call ends. **Settings → Voice** sets the pause
that ends your turn, how long Bratan listens after a reply and the longest call (see [voice
conversations](live.md)), and:

- **Languages spoken at home**: codes such as `en`, `es` or `zh` that speech recognition favors
  when the audio is unclear.
- **Stop words**: a turn that says only one of them ends the conversation.
- **Save conversations from home speakers** in Chat, off by default.
- **Keep wake word clips**, on by default (see [wake word
  checks](../satellite/README.md#wake-word-checks)).

## Reminders

Ask in Chat or on a speaker, for example "remind me tomorrow evening to go to the store".
Reminders fire once; there are no repeating ones.

A reminder arrives as a push on the recipient's phones, through the Home Assistant Companion app.
In Chat, "me" is the person linked to your Home Assistant user. A speaker can't tell who is
talking, so its reminders go to the only person with a phone, or Bratan asks whom to remind.

A speaker says the reminder instead when you name its room ("remind me in the study…") or ask
for "the speaker". When it's due, the speaker chimes, says it and listens, so you can postpone it
(by 10 minutes unless you name a time), mark it done or cancel it; the phone gets a quiet push as
a record. If the reminder is over an hour late, the speaker is offline or busy for two minutes,
the recipient is away, or speech fails, the phone gets a push with sound instead.

The **Reminders** page lists upcoming reminders, which you can cancel, and the last 7 days'
deliveries. Its **Delivery** settings set the times for "morning", "afternoon", "evening" and
"night", the most urgent push the agent may send, and the push after a speaker reminder.

## Home Assistant MCP

Home Assistant's MCP server (the **Model Context Protocol** integration) is optional. Bratan
reaches it with its own app access and needs no extra key.

- With the integration's main URL set to **Device control** and **Read-only**, Bratan can ask it
  for a summary of the exposed entities in a room or of a type. Exact readings and all device
  changes go through Bratan's own path.
- On Home Assistant 2026.12 or newer, Chat can also move or rename devices, add existing labels to
  them, and create, rename or add aliases to rooms, when you ask explicitly. It can read an
  automation's configuration and recent runs to explain why it did or didn't run. Speakers can
  do neither.

See [agent context](agent-context.md#home-assistant-mcp) for the tools Bratan uses.

## Debug traces

Each saved turn keeps a debug trace: the model's input and output, and every tool call and
result. To see them, turn on **Show debug traces** under **Conversation options** (⋯) in Chat.

## Data and privacy

The app keeps its data in its Home Assistant data directory: chats with their tool results and
camera frames, debug traces, memories, reminders, spending receipts, the inventory, and the
encrypted API keys with their master key. Full backups hold all of it except wake word clips, so
treat them as sensitive. Bratan doesn't store the audio of your requests. While **Keep wake word
clips** is on, it keeps about two seconds of audio for each wake word.

What leaves your home:

- **The selected STT provider** (OpenAI or ElevenLabs) gets your speech from half a second
  before you start to the end of each request; OpenAI also receives it on STT fallback.
- **Inworld**, when selected for TTS, gets only the text to synthesize.
- **OpenAI** gets, with every model call, the system prompt, home catalog, memories, conversation and tool
  results; the camera frames you allow; and web searches with their location, including the
  Home zone's exact coordinates when searches use it.
- **Photon** (photon.komoot.io), a public geocoder, gets the Home zone rounded to about 100 m
  when searches use the home zone.

Turns, chats, finished reminders, debug traces and wake word clips are kept for 30 days, and
spending receipts for 365 days. The [app options](#app-options) change that.

## Spending

**Usage** shows spending per UTC day and month, by kind of usage, and each chat shows its own
cost under its title, including a by-model breakdown. Every hour Bratan reads your organization's
OpenAI charges with the Admin key and prices OpenAI calls from them. ElevenLabs STT is estimated
from audio seconds sent and its configured USD/hour tariff; Inworld TTS uses the provider's
processed-character count and configured USD/million-character tariff (sent characters are
estimated on interrupted calls without complete usage). A receipt keeps its historical price
when rates change later. These external-provider amounts are estimates of monetary charges, not
a reconciliation with the vendor's invoices.

One shared ledger counts all providers toward the $1 per UTC day and $10 per UTC month defaults.
Change them with **Edit limit** on the Usage page; $0 pauses paid requests. Calls reserve a
budget before sending, then replace that hold with their measured or estimated cost (including
speculation and fallback). OpenAI calls without prices retain their hold: 1¢, or 10¢ with a
camera frame. Already-started work, rate differences and vendor billing rounding can cause
actual bills to differ; use provider-side budgets as a second line of defense.

## App options

The app's **Configuration** tab in Home Assistant holds options you rarely need to change.

| Option | Default | What it sets |
| --- | --- | --- |
| `satellite_listener` | `false` | The TLS listener for [room speakers](../satellite/README.md) |
| `trace_ttl` | `30d` | How long debug traces are kept, in days or hours such as `12h` |
| `conversation_ttl` | `30d` | How long turns, chats and finished reminders are kept, in days or hours |
| `usage_ttl` | `365d` | How long spending receipts are kept, in days; at least `32d` |
| `reply_speech_seconds` | `100` | The longest spoken reply, in seconds |
| `tentative_pause_ms` | `600` | The pause after which Bratan starts preparing a voice answer |
| `answer_timeout_seconds` | `25` | How long a spoken answer may take |
| `snooze_minutes` | `10` | How long a reminder is postponed when no time is named |
| `wake_check_peak`, `wake_check_speech` | `shadow` | The [wake word checks](../satellite/README.md#wake-word-checks): `off`, `shadow` or `enforce` |
| `wake_check_peak_threshold`, `wake_check_speech_threshold` | `0.5` | The lowest score each check accepts |
| `turn_check_speech`, `turn_check_speech_threshold` | `shadow`, `0.5` | The [speech check](live.md#diagnostics) on each turn: `off`, `shadow` or `enforce`; and the probability that counts as speech |
| `wake_clip_ttl` | `30d` | How long wake word clips are kept, in days or hours |

## Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then set up and run the
checks from the repository root:

```sh
uv venv --python 3.15
uv pip install -r requirements-dev.in
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
node --test tests/*.test.cjs
.venv/bin/python scripts/check_public.py --history
```

The last command checks the whole Git history for private data. GitHub Actions runs these checks
on every push to `main` and builds the container. A tag `v<version>` that matches the version in
`bratan/config.yaml` publishes images for `aarch64` and `amd64` and a GitHub release with the
install button.

The [demo](../README.md#try-it-without-home-assistant) runs a synthetic home with scripted
replies, without voice or paid calls. `tests/test_live_model.py` checks the agent and the consent
check on the real model with a synthetic home. It runs only when `BRATAN_LIVE_KEY_FILE` names a
file that holds an OpenAI API key, and costs a few cents a run.

### Install a local build

Copy `bratan/` into the Home Assistant host's `local_apps/bratan` directory and install it under
**Settings → Apps → Install app → Local apps**. To update it, replace those files and choose
**Rebuild**. See Home Assistant's [local app
instructions](https://contributors.home-assistant.io/apps/guides/testing/#a-real-device).
