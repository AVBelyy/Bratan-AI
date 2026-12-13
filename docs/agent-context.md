# Agent context and Home Assistant tools

Text and voice use the same backend agent. The model
resolves language, aliases, names and ambiguity. There is no keyword-based
preselection of entities or memories, and no local command parser that
can expand a specific device into a room-wide action before the model runs.

```mermaid
flowchart TD
    Input["Text or voice delegation"] --> Context["Turn context"]
    Catalog["Prompts and discovered catalog"] --> Context
    Local["SQLite: threads and memories"] --> Context
    Context --> Model["LLM"]
    Model -->|Tool call| Gate["Dispatcher and validation"]
    Gate --> Read["States and bounded history"]
    Gate --> Act["Exact control or camera review"]
    Gate --> Knowledge["Load knowledge or evidence"]
    HA["HA Core, MCP and Recorder"] --> Read
    Act -->|Verified exact commands| HA
    Local --> Knowledge
    Read --> Result["Tool results and observations"]
    Act --> Result
    Knowledge --> Result
    Result --> Model
    Result -->|Saved thread| Local
    Model -->|Final answer| Input
```

The language model runs through the configured OpenAI API. Catalog preparation,
permissions, execution, historical computation and persistence run in the HA app.
Camera capture always waits for its review; ordinary controls follow allow/confirm/block.

## Context

| Included on every turn | Included when needed |
|---|---|
| Configured system prompt and tool-use rules | Fresh states from `read_home` |
| Registry rooms and their registered aliases | More catalog rows through `find_entities` |
| Compact entity metadata, stable handles and supported actions | More memories through `read_knowledge` |
| Configured default targets | Historical analysis and result pages |
| Approved shared memories within budget | Older observations or confirmed camera frames |
| Bounded thread history, recent evidence and pending clarification | Action results and review cards |
| HA clock/timezone | |

The compact catalog uses rows with named columns rather than repeating object
keys. It carries no live states. Names, device/model/integration metadata, classes,
units, aliases, notes, select options, dashboard paths and declared members help
the model distinguish measurements and controls without a house-specific lexicon.
Stable metadata precedes changing time and conversation content for prompt caching.

Fresh readings render aware timestamps in HA's timezone, with the offset and zone
explicitly included. The backend performs DST conversion; the model does not need
to relabel UTC timestamps as local time.

The initial entity-row budget is 96 KB. Small homes receive the complete catalog;
larger catalogs explicitly report `complete=false`, included/total counts and a
continuation instruction. `find_entities` browses all catalog entries with literal
room/type/class/device/name filters and offset pagination. Filters do not infer
translations, rank a keyword subset or authorize a write. The model can broaden
or remove filters when needed. An exact ID/handle is revalidated against discovery.

Approved memories receive 24 KB on every turn. Partial context is labeled;
`read_knowledge(reference=null, offset)` provides omitted items in pages of eight.
A memory can also be read by its stable ID. Memories are data, not authority to
perform unrequested actions.

All approved memories are shared across text chat, dashboard voice and paired home
speakers, including entries saved under the older personal/household model.
Unapproved memories still require approval. Conversation history and action
receipts retain their thread/user access checks; sharing memory does not expose
another user's conversations. Speaker history saving controls only whether those
conversations appear in Chat, independently of access to shared memories.

Old Bratan aliases migrate once to editable memories with stable entity bindings.
Forgetting a migrated entry does not recreate it on restart. Aliases registered in
Home Assistant remain catalog metadata. Skills are no longer imported, loaded or
executed; legacy database tables are retained without being used.

## Tool interface

| Tool | Purpose |
|---|---|
| `find_entities` | Browse registry metadata, including unexposed entities |
| `read_home` | Exact timestamped readings, or exposed-context summary through MCP |
| `control_home` | One validated plan with up to eight changes and 32 resolved devices |
| `read_knowledge` | Read more approved shared memories |
| `analyze_history` / `read_history_result` | Bounded analysis and durable follow-ups |
| `recall_context` | Retrieve older evidence from this thread |
| `request_camera` | Request one new frame through a confirmation card |
| `propose_memory` | Save memory explicitly requested by the current user |

`control_home` accepts `changes`, each with exact `targets`, an `action` and `value`.
Power and open/close actions take `null`; brightness, position and speed take an
integer percentage; select takes one exact discovered option. Writable handles
are enumerated in the model's schema. Dynamic capabilities come from HA service,
entity and feature metadata, not words in device names.

For installations with more than 512 writable entities, the schema uses string
handles with the same exact backend validation, so a huge enum cannot exhaust the
initial context before the model has a chance to browse.

For example, switching on one selected lamp produces `turn_on` with no brightness
parameter. Brightness 40% produces `turn_on(brightness_pct=40)` and verification
checks the brightness attribute, not just whether the lamp is on. Position and
speed likewise verify their own attributes. A moving cover is reported as moving.

When `targets=null`, the backend retains a structured pending plan and executes
nothing. The model asks for the missing target. A short answer in the next turn
can resolve that plan; a new question or cancellation does not automatically run
it. Thread history and pending plans survive restart without an extra compaction
system. The model also receives the explicitly configured defaults; a memory
about using a lamp for reading is not a default for an unspecified lamp.

All targets and values are validated before dispatch. Known HA groups expand to
exact leaf devices; missing members, truncated groups, overlapping targets and
plans over 32 devices are rejected. Reviews save the exact leaf plan, so a later
group edit cannot add devices to a confirmed request. Permissions apply to the
resolved physical targets and are rechecked at dispatch. Registry identity,
availability, feature support and postconditions are checked again by the exact
HA executor. Multi-device execution is not atomic: failures after dispatch are
reported per device and are not retried blindly.

Ordinary controls inherit the rules in **Devices → Permissions**. Security-oriented
domains, scripts/automations and garage/door/gate covers are outside this facade.
HA integrations and user-created automations can themselves have effects beyond
the service target; the agent does not analyze their implementation.

Camera capture always requires confirmation. An optional power switch must be
registered to the same camera device and obey control permissions. Captured frames
remain evidence for visual follow-ups. No administrative MCP tool is exposed to
the model and no arbitrary service-call or code-execution tool is added.

## MCP backend

Enable HA's Model Context Protocol integration with **Device control**, **Require
admin**, and **Read-only** for its main URL. Bratan uses its existing app permission
and token through the internal Supervisor/Core proxy. No extra server or key is
needed. Individual HA MCP URLs have separate catalogs; the production client only
uses the configured main URL and the explicitly read-only `GetLiveContext` tool.

`read_home(targets=null, room, entity_type)` uses MCP for an exposed-entity summary.
The result explicitly states that coverage. It does not claim to cover every
registered sensor. Exact target requests use the registry-backed state path and
include unexposed entities and observation timestamps. If MCP is disabled or
unavailable, structured registry reads continue; broad requests may need narrowing.
Discovery is cached and failures have a cooldown and bounded network deadlines.

Control execution stays on exact entity IDs because native MCP intents choose
targets by names/areas and do not offer the required exact-target preflight.
`analyze_history`, stable result references and confirmed camera capture remain
separate responsibilities. The isolated [MCP probe](mcp-prototype.md) can still be
used for diagnostics.

## Upgrade and debugging

Existing saved observations and the read-only `read_state`, `read_history` and
`read_statistics` backend calls remain compatible. They are not extra model-visible
tools; new requests use `read_home` and `analyze_history`. Existing opt-outs for old
control tools or `read_state` migrate conservatively to the corresponding facade.
Only an edited system prompt is stored; otherwise the shipped default applies, so it
updates with Bratan. Saving the default text again removes the edit.
Data, notes, default targets and household details remain installation-local.

Debug traces include the actual model input, active tools, catalog count and
context bytes. This makes the default and conditionally loaded context inspectable
without another settings system. The existing bounded evidence replay and recall
mechanism remains in place; there is no new summarization service or vector store.
