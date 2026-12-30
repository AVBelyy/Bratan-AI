# Bratan AI guide

How to install, set up and use Bratan on Home Assistant OS. The [README](../README.md) gives the
overview. These docs go deeper: [voice conversations](live.md), [room
speakers](../satellite/README.md), [explicit consent](consent.md), [history
analysis](history.md), [Google Maps](google-maps.md) and [agent context](agent-context.md).

## Install

Add this repository to Home Assistant with the **Add app repository** button in the README, then
install **Bratan AI**. Each GitHub release has the same button. To run your own changes, see
[Install a local build](#install-a-local-build).

Some features need Home Assistant 2026.12 or newer: setup changes and automation diagnostics
through [MCP](#home-assistant-mcp), raw history in [history analysis](history.md), and the
[speaker integration](../satellite/README.md).

## First start

1. Start the app and turn on **Watchdog** on its page: Home Assistant restarts it if it hangs.
   Open its **Web UI** (administrators only): **Devices → Inventory** fills in by itself.
2. In **Settings → Providers**, save your OpenAI API key. The defaults in **Settings → Models**
   are fine to start with.
3. Add an OpenAI Admin key there too, so that **Usage** shows what OpenAI charged. An
   organization owner creates it on the OpenAI platform under **Settings → Organization → Admin
   keys**, with **Restricted** permissions: **Read** for **Usage API**, **None** for the rest.
4. Open **Chat** and ask away. Over HTTPS, **Start voice** starts a voice conversation.
5. To talk to Bratan from speakers around the house, set up [room
   speakers](../satellite/README.md).

### Other speech providers

OpenAI hears you and speaks by default. ElevenLabs can do the hearing, and Inworld or Mistral the
speaking: save the key in **Settings → Providers**, then choose the provider in **Settings →
Models** and enter its price there if Bratan can't read it. Choose a fallback there too, so that a
failure doesn't cost you the answer.

- **ElevenLabs**: a restricted API key with Speech to Text access. If the key can also read your
  workspace's usage analytics, Bratan takes the price from there once you have some usage.
- **Inworld**: a Standard key from Manage → API Keys, without write permissions. Copy its Base64
  credential as it is.
- **Mistral**: an API key that only Bratan uses, with a spending limit from Admin Panel → Limits,
  so that Bratan can check the price against what the key has spent. Voxtral 3.1 is a preview, so
  Mistral may train its models on your replies.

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
Each turn, the model gets a compact catalog without states: see [agent context](agent-context.md).

**Devices → Inventory** shows the catalog. There you can give an entity your own label, room and
note for Bratan without changing Home Assistant, and your edits follow it through renames.
**Download TOML** exports the catalog with your edits; keep that file private.

## Conversations

Chat and voice use the same agent. A chat keeps its turns, tool results and camera frames, so
follow-ups can build on them. Hold the trash icon for a second to move a chat to **Trash**, where
you can restore it until it expires.

Memories hold nicknames and preferences, shared by Chat and voice. Ask Bratan to remember
something, or edit them on the **Memories** page. **Settings → Prompt and tools** edits the system
prompt and turns tools on or off.

## Web search

When its home tools can't answer, Bratan searches the web through OpenAI, once per turn. After
that, the turn can't change anything. By voice, a search can go out in a pause, before you finish.
The agent is told to keep private details out unless you ask for it: an instruction, not a filter.
With [Google Maps](google-maps.md) set up, places and weather come from there instead.

**Settings → Location and units** sets where local searches look, as for the weather: **Off** (the
default: Bratan asks), the **Home Assistant home zone**, or a **manual location**. A search that
names a place uses that place. **Units** are those in which Bratan reads devices, their history
and the weather: as Home Assistant shows them, or all in °C or °F, and in metric or US units.

### Answers by Google

With the optional `google_answer` tool, Gemini searches Google and answers one public question, such
as a score or opening hours. Its words are the whole reply: the agent never sees them, and debug
traces leave them out. Follow-ups go to Google with its last five answers in the conversation. If
you ask for something else too, or Google refuses the question, Bratan searches through OpenAI. If
Google hasn't begun to answer within the time limit, Bratan says that search is unavailable.

To turn it on:

1. In a Google Cloud project with billing, enable the [Agent Platform
   API](https://console.cloud.google.com/apis/library/aiplatform.googleapis.com). In [Agent
   Platform Studio](https://console.cloud.google.com/agent-platform/studio/settings/api-keys),
   create a key restricted to that API. A Google Maps key doesn't work.
2. Save the key in **Settings → Providers → Google Gemini**. Bratan tests it for free.
3. For Google's prices, enable the [Cloud Billing
   API](https://console.cloud.google.com/apis/library/cloudbilling.googleapis.com) and allow it on
   your [Google Maps](google-maps.md) key: the Gemini key doesn't work there.
4. Enable `google_answer` in **Settings → Prompt and tools → Tools and schemas**.

**Settings → Models → Google answers** sets the time limit, prices and the model: for example,
`gemini-3.5-flash-lite` is faster than `gemini-3.8-flash`, but more often wrong.

## Prompt selection

For every request, the agent reads the whole home catalog, your memories and the rules of all its
tools. Jev, a small model by TypeSafe, can first pick what the request needs, which makes answers
faster and cheaper. Save a TypeSafe API key in **Settings → Providers** and choose TypeSafe in
**Settings → Models → Prompt selection**. Without its answer in time, the agent reads everything.
With `google_answer` on, Jev can also send a public question straight to Google.

## Voice

A voice conversation keeps its context until the call ends. **Settings → Voice** sets the pause
that ends your turn, how long Bratan listens after a reply and the longest call (see [voice
conversations](live.md)), and:

- **Languages spoken at home**: codes such as `en`, `es` or `zh`. Speech recognition favors them
  when the audio is unclear, and ElevenLabs tells the agent which of them you spoke.
- **Stop words**: a turn that says only one of them ends the conversation.
- **Save conversations from home speakers** in Chat, off by default.
- **Keep wake word clips**, on by default (see [wake word
  checks](../satellite/README.md#wake-word-checks)).

## Reminders

Ask in Chat or on a speaker, for example "remind me tomorrow evening to go to the store" or
"every Tuesday at seven, remind me to take out the bins".

A reminder arrives as a push on the recipient's phones, through the Home Assistant Companion app.
In Chat, "me" is the person linked to your Home Assistant user. A speaker can't tell who is
talking, so its reminders go to the only person with a phone, or Bratan asks whom to remind.

A speaker says the reminder instead when you name its room ("remind me in the study…") or ask
for "the speaker". When it's due, the speaker chimes, says it and listens, so you can postpone it
(by 10 minutes unless you name a time), mark it done or cancel it; the phone gets a quiet push as
a record. If the reminder is over an hour late, the speaker is offline or busy for a minute,
the recipient is away, or speech fails, the phone gets a push with sound instead.

The **Reminders** page lists upcoming reminders, which you can cancel, and the last 7 days'
deliveries. Its **Delivery** settings set the times for "morning", "afternoon", "evening" and
"night", the most urgent push the agent may send, and the push after a speaker reminder.

## Promises

Bratan can also do something later: "turn off the TV in 20 minutes", "when I leave, turn off the
lights", "every morning at eight, tell me the weather", "when I say good night, close the shades".
A promise waits for a time, your words or anything that a Home Assistant condition or trigger can
tell. It changes devices, tells you something, answers a request or makes a further promise. The
**Reminders** page lists promises too, each with its **Program**.

- A promise is kept once, or every time if you ask for that or it waits for your words.
- "All Hue lamps" or "the shades" are those of that moment, new ones included.
- Devices that change only after a "yes" can't be promised. An answer can use a new camera frame if
  you clearly allow that when you make the promise.
- A phone counts as gone after three minutes away, and an unavailable device as unchanged until it
  is back, so a lost connection triggers nothing.
- After a restart, Bratan catches up, except with events such as a button press. What is over an
  hour late is only told, not done.
- If something couldn't be done, or a promise came due so often that it now rests for an hour, your
  phone gets a push with a ⚠️.

## Home Assistant MCP

Home Assistant's MCP server (the **Model Context Protocol** integration) is optional. Bratan
reaches it with its own app access and needs no extra key; it uses [these
tools](agent-context.md#home-assistant-mcp).

- With the integration's main URL set to **Device control** and **Read-only**, Bratan can ask it
  for a summary of a room or a type of device, but never for exact readings or changes.
- On Home Assistant 2026.12 or newer, Bratan can also move or rename devices, add existing labels to
  them, and create, rename or add aliases to rooms, when you ask explicitly. It can read an
  automation's configuration and recent runs to explain why it did or didn't run. On a speaker,
  Bratan says such a change back and waits for your "yes".

## Debug traces

Each saved turn keeps a debug trace: the model's input and output, and every tool call and
result. To see them, turn on **Debug traces**, the bug icon at the top of a chat.

## Data and privacy

The app keeps its data in its Home Assistant data directory: chats with their tool results and
camera frames, debug traces, memories, reminders, promises, spending receipts, the inventory, and
the encrypted API keys with their master key. Full backups hold all of it except wake word clips, so
treat them as sensitive. Bratan doesn't store the audio of your requests. While **Keep wake word
clips** is on, it keeps about two seconds of audio for each wake word.

What leaves your home:

- **OpenAI** gets, with every model call, the system prompt, home catalog, memories, conversation
  and tool results; the camera frames you allow; and web searches with their location, including
  the Home zone's exact coordinates when searches use it.
- **OpenAI or ElevenLabs**, whichever hears you, gets your speech from half a second before you
  start to the end of each request. OpenAI also gets it when ElevenLabs is slow or fails.
- **Inworld or Mistral**, if it speaks for Bratan, gets the text of the replies.
- **Google Maps**, if set up, gets place and weather searches, with the Home zone's exact
  coordinates for those near home.
- **Google Gemini**, while `google_answer` is on, gets the question, its last answers in the
  conversation, the local time, your units and, for local questions, the location set for
  searches, with the Home zone's exact coordinates when they use it. Google may keep its searches
  and this context for up to three days.
- **TypeSafe**, if it selects prompts, gets your request with up to three before it, the names,
  aliases and notes of devices and rooms, your memories, the words that promises wait for and the
  speaker's room, but no states or replies.
- **Photon** (photon.komoot.io), a public geocoder, gets the Home zone rounded to about 100 m
  when searches use the home zone.

Turns, chats, finished reminders and promises, debug traces and wake word clips are kept for 30
days, and spending receipts for 90 days. The [app options](#app-options) change that.

## Spending

**Usage** shows spending per UTC day and month, by model, provider or component. Each chat shows
its own cost under its title. The prices come from different places:

- **OpenAI**: what it charged your organization, read every hour with the Admin key.
- **ElevenLabs**: its usage analytics or the price you entered, per hour of audio sent.
- **Inworld**: the price you entered, per million characters.
- **Mistral** and **TypeSafe**: the price that OpenRouter lists, read every hour, 10% more for a US
  server; for Mistral, what its key has spent, if that says otherwise; or the price you entered.
- **Google Gemini**: Google's list prices, read every hour, or the ones you entered, per million
  tokens. Discounts and the fee for more than 5,000 searches a month aren't counted.

All but OpenAI's are estimates. A new price doesn't change past costs.

OpenAI keeps the agent's prompt cached for 30 minutes after a request. **Keep prompt cache** in
**Settings → Models** keeps it longer with small requests, which **Usage** by component shows as
"Prompt cache renewals". **Auto** does so while the last two weeks show that it saves money.

Everything but [Google Maps](google-maps.md#cost) counts toward two limits, $1 per UTC day and $10
per UTC month by default. **Edit limit** changes them, and $0 pauses paid requests. A call sets some
money aside until its cost is known. A model call without a price yet counts as 1¢, or 10¢ with a
camera frame. The real bill can still differ a little, so set a budget at the providers too.

## App options

The app's **Configuration** tab in Home Assistant holds options you rarely need to change.

| Option | Default | What it sets |
| --- | --- | --- |
| `satellite_listener` | `false` | The TLS listener for [room speakers](../satellite/README.md) |
| `trace_ttl` | `30d` | How long debug traces are kept, in days or hours such as `12h` |
| `conversation_ttl` | `30d` | How long turns, chats and finished reminders and promises are kept, in days or hours |
| `usage_ttl` | `90d` | How long spending receipts are kept, in days; at least `32d` |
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
uv pip install -r bratan/requirements-dev.in
git config core.hooksPath scripts/hooks
.venv/bin/python -m pytest -q --cov
.venv/bin/ruff check .
node --test tests/*.test.cjs
.venv/bin/python scripts/check_public.py --history
```

The hooks stop commits with private data and pushes with lint errors. GitHub Actions runs these
checks on every push to `main`, fails if a line of code has no test, and builds the container. A
tag `v<version>` that matches `bratan/config.yaml` publishes images for `aarch64` and `amd64` and
a GitHub release with the install button.

The [demo](../README.md#try-it-without-home-assistant) runs a synthetic home with scripted
replies, without voice or paid calls. `tests/test_live_model.py` checks the agent and the consent
check on the real model with a synthetic home. It runs only when `BRATAN_LIVE_KEY_FILE` names a
file that holds an OpenAI API key, and costs a few cents a run.

### Install a local build

Copy `bratan/` into the Home Assistant host's `local_apps/bratan` directory and install it under
**Settings → Apps → Install app → Local apps**. To update it, replace those files and choose
**Rebuild**. See Home Assistant's [local app
instructions](https://contributors.home-assistant.io/apps/guides/testing/#a-real-device).
