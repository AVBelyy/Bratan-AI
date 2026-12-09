# HA MCP feasibility prototype

The isolated `/mcp-prototype` page tests the HA MCP integration from inside the
Bratan app. It does not change the tools or routing used by normal conversations.
Both the page and its POST endpoint use the existing ingress administrator checks
and request-origin protection.

## Run

1. Enable HA's Model Context Protocol integration under System → AI.
2. Configure the main URL with Device control only, require an administrator and
   enable Read-only. Individual API URLs ignore these main-URL options.
3. Open `/mcp-prototype` relative to Bratan's ingress root.
4. Run the probe. The optional checkbox runs synthetic cases using the selected
   model and the existing API spending accounting.

The app uses its existing `homeassistant_api` permission and `SUPERVISOR_TOKEN`
through the internal Core proxy. A Terminal app without that permission cannot
test this route using its own token.

## What is exercised

- MCP initialization and protocol-version negotiation over HA's stateless JSON
  HTTP transport; initialized notification; bounded, paginated tool discovery.
- Catalogs for the configured main URL, Device control and the administrative
  API. Administrative tools are discovered, not executed.
- Explicitly read-only live context, filters, resource snapshots and timings.
- A real model → native date/time tool → model round trip.
- Six synthetic routing cases for exact targets, Russian/English, saved routines,
  memories, ambient versus equipment temperature, and ambiguity.
- Four dry runs using real native control schemas and synthetic targets. Their
  generated calls are inspected and never dispatched.
- The same four requests using one strict `control_home` contract, with stable
  synthetic target IDs and separate power, brightness, position and speed actions.
- A separate synthetic home exercised through the production agent loop, including
  shared memories, saved routines, ambiguity and a clarification follow-up.
  Its executor has no HA connection; changes affect fixture objects only.

The routing experiment's second revision constrains entity IDs with a JSON Schema
enum and distinguishes saved routines, memory facts and configured default targets. The initial looser contract is not evidence of release quality;
the updated cases are development cases too, not an independent held-out suite.

In the original development runs (before the memory-only simplification), the revised selector passed six of six cases. Native
control schemas passed three of four: a request to turn on one lamp generated a
brightness change to 100%. The unified contract passed all four in one run. This
supports keeping an explicit action contract in front of native tools; it is not
a measured general accuracy rate. No device-changing call was executed.

## Limits and invariants

This module is a narrow feasibility client, not a general-purpose MCP client.
It accepts at most 1 MB per response and eight catalog pages / 512 tools. Requests
have connection/read timeouts and the overall endpoint has a 90-second deadline.
Redirects and environment proxies are disabled. Unknown protocol versions and
response IDs fail closed. MCP error details are not reflected to the caller.

Every `tools/call`, including direct RPC use, checks that the discovered tool has
`readOnlyHint` equal to the boolean `true`. No write tool is executed by either
model experiment. Annotations do not replace the production action policy: this
client only connects to the trusted local HA service.

Native input schemas retain their optional fields and omission semantics.
The provider accepts explicit definitions, with `strict=false` for unchanged
native schemas. An explicitly empty definition list remains empty. Normal calls
continue to use the existing Bratan tool definitions.

Full results contain installation data and remain in the private app data
directory as `mcp-prototype.json`; one previous result is retained separately.
Do not commit these files, screenshots or native catalogs to the public repo.

## Implications for implementation

`homeassistant__GetLiveContext` can combine `name`, `domain` and `area` filters;
`domain` accepts one type or a list. This makes it a candidate for replacing some
custom state-reading and search code. Its snapshot is scoped to exposed entities
and does not provide the stable read handles used by historical analysis. Keep a
registry-backed identity bridge and verify measurement coverage before migrating.

Native commands accept names/areas/types rather than Bratan's validated action
handles. Exact physical scope, review cards and postcondition verification need
an adapter. Do not delete the existing executor merely because a native schema
was accepted by the model. History analysis, scoped memory and confirmed camera
frames remain Bratan responsibilities.

The prototype's `control_home` contract only tests four actions. It does not yet
implement capability validation, ambiguous-target clarification, policy checks or
an MCP execution adapter. The [production facade](agent-context.md) separately
implements capability validation, exact execution and durable clarification.
Production discovers capabilities from HA and retains
stable identity and verify that a requested exact target cannot expand into a
larger name/area match. Use the trusted exact-entity executor when that guarantee
cannot be provided by native intents.

Measured timings are local samples, not end-to-end latency guarantees. Synthetic
model successes do not prove safe device execution or generalization to new homes.

## References

- [HA MCP integration](https://www.home-assistant.io/integrations/mcp_server/)
- [HA AI tools](https://www.home-assistant.io/integrations/llm/)
- [App communication](https://contributors.home-assistant.io/apps/guides/communication/)
