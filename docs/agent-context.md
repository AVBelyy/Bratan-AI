# Agent context and tools

Chat, dashboard voice and speakers use the same agent. The model understands the language,
aliases and names, and picks exact targets itself: there is no keyword matching of entities or
memories, and no command parser that could turn a request for one device into a room-wide action.

```mermaid
flowchart TD
    Request["Chat or voice request"] --> Context["Turn context"]
    Catalog["Prompts and home catalog"] --> Context
    Local["SQLite: chats, memories, reminders"] --> Context
    Context --> Model["OpenAI model"]
    Model -->|Tool call| Checks["Validation and permissions"]
    Checks --> Read["Readings and history"]
    Checks --> Act["Exact device changes and camera frames"]
    Checks --> Other["Memories, reminders, web search"]
    HA["Home Assistant: Core, MCP, recorder"] --> Read
    Act -->|Verified commands| HA
    Read --> Result["Tool results"]
    Act --> Result
    Other --> Result
    Result --> Model
    Result -->|Saved chat| Local
    Model -->|Answer| Request
```

The model runs on OpenAI. The catalog, permissions, device control, history calculations and
storage all run in the app.

## What every turn includes

The context starts with a part that stays the same from turn to turn, which each request caches
explicitly:

- the enabled tool definitions, ordered identically in every channel;
- the system prompt from **Settings → Prompt and tools**;
- the rules for using the tools, which can't be edited;
- the home catalog: the rooms with their aliases, the configured default devices, and up to 96 KB
  of entity rows;
- your memories, up to 24 KB.

Then come the parts that change: a pending action that waits for a missing target, the clock and
time zone, upcoming reminders, the speaker's room, the conversation with its recent results, and
a confirmation card that is waiting for an answer.

Each catalog row gives an entity's handle, name, type, room, device, device class, unit, actions
and any aliases, note, dashboards, select options, group members and camera power switch. Model
and integration appear once per device; read-only diagnostic entities get a short row. Rows carry
no live states. A large home's catalog says it is incomplete; the model browses the rest with
`find_entities`. Memories over the budget are read in pages with `read_knowledge`. Memories are
data, not permission to act.

Readings carry timestamps in Home Assistant's time zone, with the offset, so the model doesn't
have to convert times from UTC.

## Tools

| Tool | What it does |
| --- | --- |
| `find_entities` | Search the full catalog by words, room, type, class or device, including entities not exposed to Assist |
| `read_home` | Fresh, timestamped readings of exact entities, or a summary of exposed entities through [MCP](#home-assistant-mcp) |
| `control_home` | Run one plan of up to 8 changes, on at most 32 devices after expanding groups |
| `request_camera` | Ask for one new camera frame, through the [consent check](consent.md) or a confirmation card |
| `recall_context` | Read this chat's saved results and camera frames |
| `read_knowledge` | Read more memories |
| `propose_memory` | Save a memory the user explicitly asked for |
| `analyze_history`, `read_history_result` | Answer questions about the past: see [history analysis](history.md) |
| `create_reminder`, `update_reminder`, `list_reminders` | Schedule, change and list reminders |
| `web_search` | Search the public web, once per turn |
| `find_home_setup`, `update_device_setup`, `update_room_setup`, `inspect_automation` | Find and change devices and rooms, and read automations, through [MCP](#home-assistant-mcp) |

All channels share the same enabled tool definitions for prompt caching. Only working, permitted
tools are callable: saving memories needs a saved chat, and `recall_context` a chat with earlier
turns. Turning a tool off in **Settings → Prompt and tools → Tools and schemas** removes its
definition from subsequent model requests and blocks execution, even within an ongoing turn.
Changing the enabled tool set can invalidate the cached prefix.

## Device changes

`control_home` takes a list of changes, each with exact targets, an action and a value. Power and
open or close actions take no value; brightness, position and speed take a whole percentage; a
select takes one of its options exactly. What a device can do comes from Home Assistant's
services, entity metadata and supported features, never from words in its name. The schema lists
the handles that can change, unless the home has more than 512 of them; either way, the backend
checks every handle exactly.

After a change, Bratan waits until Home Assistant shows the exact value, such as the brightness,
not just that the device is on. A moving cover is reported as moving, and a device that still
shows nothing after Home Assistant has carried out its command as not confirmed yet.

When the target is unclear, the model calls `control_home` without targets. Nothing runs: Bratan
keeps the plan, the model asks which device, and a short answer in the next turn completes it.
A new question or a cancellation doesn't run it. Only configured default devices count as
defaults; a memory about using a lamp for reading doesn't make it the default lamp.

Before anything runs, Bratan validates every target and value. Groups expand to their member
devices, and missing members, truncated groups, overlapping targets and plans over 32 devices are
refused. A confirmation card keeps that exact list of devices, so a later change to a group can't
add devices to an approved request. Permissions apply to each device and are checked again just
before it changes, along with its identity, availability and features. Changes to several devices
are not atomic: each device reports its own result, and nothing is retried blindly.

There is no tool for arbitrary service calls or code.

## Home Assistant MCP

Turn on Home Assistant's MCP server integration with **Device control** and **Read-only** for its
main URL. Bratan reaches it through the Supervisor with its own app access, so it needs no extra
server or key.

- On the main URL, Bratan calls only the read-only `GetLiveContext` tool. `read_home` with no
  targets uses it for a summary of the exposed entities in a room or of a type, and says that the
  summary covers exposed entities only. Exact readings use the registry and include entities that
  aren't exposed. If MCP is off or failing, Bratan waits a minute before trying it again and reads
  the registry instead.
- The setup tools use a fixed list of Home Assistant's own configuration, automation and trace
  tools on its administrative MCP endpoint, with fewer arguments than Home Assistant allows. Each
  change needs an explicit request and the [consent check](consent.md). Administrative dashboard
  sessions are authenticated by Home Assistant. Paired household speakers require a separate
  spoken confirmation of the exact proposed change, within that voice session; they do not
  authenticate the person speaking.

Device control never goes through MCP: Home Assistant's own intents pick targets by name and
room, and can't check an exact plan first.

## Debug traces

A turn's debug trace shows the model's actual input, the tools it had, the catalog's size and the
results, so you can see what the model saw without another settings page.
