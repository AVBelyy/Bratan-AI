<h1 align="center">Братан AI</h1>

<p align="center"><b>The AI assistant that already knows your home.</b><br>
Chat with it in Home Assistant, or just talk to it from any room.</p>

<p align="center">
  <a href="https://my.home-assistant.io/redirect/supervisor_add_addon_repository/?repository_url=https%3A%2F%2Fgithub.com%2FAVBelyy%2FBratan-AI"><img src="https://my.home-assistant.io/badges/supervisor_add_addon_repository.svg" alt="Add app repository to My Home Assistant"></a>
</p>

Bratan (Russian for “bro”) is a Home Assistant OS app with an OpenAI agent and configurable speech providers. It reads your
rooms, devices, aliases and dashboards straight from Home Assistant, so there is nothing to
expose and no phrases to teach. Ask it anything about the house in the languages your
household speaks: type in the dashboard, or talk to speakers around the home.

## Why Bratan

- **No setup.** It finds every device, room and dashboard card by itself and keeps up as you
  add, move or rename things.
- **Real answers.** Live readings, statistics from the recorder, a look through a camera and
  web searches, not just on and off.
- **Voice that feels like a conversation.** Bratan transcribes while you talk and drafts its
  answer during your pause. It never talks over you, follow-ups need no wake word, and when
  several speakers hear you, the one that heard you best answers.
- **Safe by design.** Every change is an exact plan, checked against your permissions before it
  runs and verified after. For each kind of device, changes run at once, wait for your explicit
  “yes”, need a button, or are blocked. Locks, alarms, garage doors, scripts and automations
  are out of its reach.
- **Remembers and reminds.** Teach it nicknames, preferences and routines. Reminders arrive on
  your phone, or a speaker says them in the room you named.
- **Honest about cost.** Bratan tracks OpenAI, ElevenLabs and Inworld usage down to each conversation,
  and local caps ($1 a day and $10 a month by default) stop runaway spending.

## Things to ask

| You say | Bratan |
| --- | --- |
| “What's the temperature in here?” | Answers for the room the speaker is in. |
| “Dim the living room lights to 30% and close the blinds.” | Checks the plan, runs it and reports what changed. |
| “How much electricity did we use this week compared to last week?” | Compares the weeks from the recorder's statistics. |
| “Is the car in the driveway?” | Takes one camera frame, with your consent, and looks. |
| “Remind me in the kitchen at six to start dinner.” | The kitchen speaker says it at six. Snooze it by voice. |
| “¿Qué luces están encendidas?” | Answers in Spanish, or in whatever language you ask. |
| “Will it rain tomorrow?” | Searches the web for your area. |
| “Why didn't the porch light come on last night?” | Reads the automation and its recent runs (for administrators). |

## Quick start

### Install on Home Assistant

You need Home Assistant OS and an OpenAI API key.

1. Click the button above to add this repository to Home Assistant, then install **Bratan AI**.
   Start it and open its **Web UI**: **Devices → Inventory** has already filled in.
2. In **Settings → Models & keys**, add your API key. Add an OpenAI Admin key as well if you want
   **Usage** to show what OpenAI charged. Optionally configure ElevenLabs STT and Inworld TTS
   separately, with OpenAI fallback.
3. Open **Chat** and ask away. Over HTTPS, **Start voice** lets you talk to Bratan from the
   browser.

To talk from speakers around the house, pair an ESPHome voice speaker such as Home Assistant
Voice PE: see [room speakers](satellite/README.md). The [guide](docs/guide.md) covers
permissions, settings and options.

### Try it without Home Assistant

The demo runs a synthetic home and a scripted model on your computer: no Home Assistant, no
OpenAI key and no charges. Install [uv](https://docs.astral.sh/uv/getting-started/installation/),
then run from the repository root:

```sh
uv venv --python 3.15
uv pip install -r bratan/requirements-dev.in
PYTHONPATH=bratan .venv/bin/python -m bratan_ai --demo
```

Open http://127.0.0.1:8080 and ask “What is the temperature?” or “Turn on the lamp.”

## Learn more

- [Guide](docs/guide.md): installation, permissions, reminders, data, spending and app options
- [Voice conversations](docs/live.md): how a spoken turn flows, its timing and diagnostics
- [Room speakers](satellite/README.md): ESPHome speakers, wake word firmware and the audio protocol
- [Explicit consent](docs/consent.md): how consent and camera power are checked
- [History analysis](docs/history.md): what questions about the past can do, and their limits
- [Agent context](docs/agent-context.md): what the model sees and which tools it can call

Working on Bratan itself? [Development](docs/guide.md#development) covers tests, checks and
releases.
