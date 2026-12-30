# Agent context and tools

Chat, dashboard voice and speakers use the same agent. The model understands the language,
aliases and names, and picks exact targets itself: there is no keyword matching of entities or
memories, and no command parser that could turn a request for one device into a room-wide action.

```mermaid
flowchart TD
    Request["Chat or voice request"] --> Context["Turn context"]
    Catalog["Prompts and home catalog"] --> Context
    Local["SQLite: chats, memories, reminders, promises"] --> Context
    Context --> Model["OpenAI model"]
    Model -->|Tool call| Checks["Validation and permissions"]
    Checks --> Read["Readings and history"]
    Checks --> Act["Exact device changes and camera frames"]
    Checks --> Other["Memories, reminders, promises, web search"]
    HA["Home Assistant: Core, MCP, recorder"] --> Read
    Act -->|Verified commands| HA
    Read --> Result["Tool results"]
    Act --> Result
    Other --> Result
    Result --> Model
    Result -->|Saved chat| Local
    Model -->|Answer| Request
```

## What every turn includes

The context starts with a part that stays the same from turn to turn, which each request caches
explicitly:

- the enabled tool definitions, ordered identically in every channel;
- the system prompt from **Settings → Prompt and tools**;
- the rules for using the tools, which can't be edited;
- the home catalog: the rooms with their aliases, the configured default devices, and up to 96 KB
  of entity rows;
- your memories, up to 24 KB, and the promises for your words.

Then come the parts that change: a pending action that waits for a missing target, the clock and
time zone, upcoming reminders, other promises that wait or ended lately, the speaker's room, the
conversation with its recent results, the language you spoke if ElevenLabs heard one of the home's,
and a confirmation card that is waiting for an answer.

Each catalog row gives an entity's handle, name, type, room, device, device class, unit, actions
and any aliases, note, dashboards, limits, options, group members and camera power switch. Model
and integration appear once per device; read-only diagnostic entities get a short row. Rows carry
no live states. A large home's catalog says it is incomplete; the model browses the rest with
`find_entities`. Memories over the budget are read in pages with `read_knowledge`. Memories are
data, not permission to act.

Readings carry timestamps in Home Assistant's time zone, with the offset.

With [prompt selection](guide.md#prompt-selection), the model gets only what Jev finds likely to be
needed: tools with their rules, kinds of devices and memories. Readings that the request clearly
asks for are taken before the model starts. An answer to a question or a confirmation card keeps
what that is about, and a promise that comes due gets the whole context.

## Tools

| Tool | What it does |
| --- | --- |
| `find_entities` | Search the full catalog by words, room, type, class or device, including entities not exposed to Assist |
| `read_home` | Fresh, timestamped readings of exact entities, or a summary of exposed entities through [MCP](#home-assistant-mcp) |
| `control_home` | Run one plan of up to 8 changes, on at most 32 devices after expanding groups |
| `request_camera` | Ask for one new camera frame, through the [consent check](consent.md) or a confirmation card |
| `recall_context` | Read this chat's saved results and camera frames |
| `read_knowledge` | Read more memories |
| `propose_memory` | Save a memory the user asked for, or rewrite one |
| `analyze_history`, `read_history_result` | Answer questions about the past: see [history analysis](history.md) |
| `create_reminder`, `update_reminder`, `list_reminders` | Schedule, change and list reminders |
| `create_promise`, `run_promise`, `cancel_promise` | Keep an action for [later](guide.md#promises), do one now that you said its words, or cancel it |
| `web_search` | Search the public web, once per turn |
| `google_answer` | Let [Google answer](guide.md#answers-by-google) in the model's place; off by default |
| `search_places`, `lookup_weather` | Find places and forecasts with [Google Maps](google-maps.md) |
| `more_tools` | Get tools that [prompt selection](guide.md#prompt-selection) left out |
| `find_home_setup`, `update_device_setup`, `update_room_setup`, `inspect_automation` | Find and change devices and rooms, and read automations, through [MCP](#home-assistant-mcp) |

Chat and voice send the same list of tools, so they share OpenAI's prompt cache. Not every tool
works in every turn: saving memories needs a saved chat, and `recall_context` a chat with earlier
turns. After a web or Maps search, the turn can't change anything; an answer by Google ends it.
**Settings → Prompt and tools → Tools and schemas** turns a tool off at once, even in the middle
of a turn.

## Device changes

`control_home` takes a list of changes, each with exact targets, an action and a value: power,
open or close, play or pause; brightness, position, speed, volume, temperature, humidity or color;
a mode or another option. What a device takes, and within what limits, comes from Home Assistant's
services and metadata, never from words in its name.

The model says what the devices are doing while Bratan waits until Home Assistant shows each value,
or the nearest one that the device has. It hears of a device that didn't do it, and adds a sentence.
A device gets its mode before a temperature, and the next command after the last.

When the target is unclear, the model calls `control_home` without targets. Nothing runs: Bratan
keeps the plan, the model asks which device, and a short answer in the next turn completes it.
A new question or a cancellation doesn't run it. Only configured default devices count as defaults.

Before anything runs, Bratan validates every target and value. Groups expand to their member
devices, and missing members, truncated groups, contradictory changes and plans over 32 devices are
refused. A confirmation card keeps that exact list of devices, so a later change to a group can't
add devices to an approved request. A promise finds its devices when it is kept and leaves out what
is gone or can't change. Permissions apply to each device and are checked again just before it
changes, with its identity, availability and features. Changes are not atomic: each device reports
its own result and what it showed before.

There is no tool for arbitrary service calls or code.

## Home Assistant MCP

Turn on Home Assistant's MCP server integration with **Device control** and **Read-only** for its
main URL. Bratan reaches it through the Supervisor with its own app access, so it needs no extra
server or key.

- On the main URL, Bratan calls only the read-only `GetLiveContext` tool. `read_home` with no
  targets uses it for a summary of the exposed entities in a room or of a type, and says that the
  summary covers exposed entities only. Exact readings use the registry and include entities that
  aren't exposed. If MCP is off or failing, or you chose your own units, Bratan reads the
  registry instead.
- The setup tools use a fixed list of Home Assistant's own configuration, automation and trace
  tools on its administrative MCP endpoint, with fewer arguments than Home Assistant allows. Each
  change needs an explicit request and the [consent check](consent.md); on a speaker, also a
  [spoken confirmation](consent.md#short-replies).

Device control never goes through MCP: Home Assistant's own intents pick targets by name and
room, and can't check an exact plan first.
