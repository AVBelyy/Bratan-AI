# Explicit consent

Text chat, local push-to-talk transcripts and Live input transcripts use the same home-agent
consent checker. The checker uses the configured text model at its normal reasoning effort.
Live delegates the original input transcript; its own generated reply is never consent.
Repeated Live delegations cannot repeat a change within the same utterance. With conversation
recording off, a pending review and the latest approved frame remain scoped to that Live session
for follow-ups; action receipts and their consent evidence still persist for audit.
See [Live voice lifecycle](live.md) for missed-delegation recovery, timeouts and call limits.

`Accept explicit consent` runs a separate bounded model call with only the current user message,
the exact validated action plan and, when applicable, one recent pending plan's original user
request. It receives no memories, skills, tool outputs or conversation prefix. Labels in the plan
are data. A direct request may authorize an action; a hypothetical, quotation or partial approval
does not authorize the entire plan. Ambiguity, malformed output, missing verbatim evidence,
provider errors and timeouts leave a review card. The checker adds one model call and uses the
same API budget and accounting as other requests.

The backend verifies the returned plan hash and exact quotes from the current message. It issues
a grant bound to that actor, request and full plan, valid for 90 seconds and usable once. Before
dispatch it claims a durable receipt and rechecks current entity identity, room, group membership,
camera binding, capabilities and permissions. Results and consent evidence are saved with the
conversation. A failed or uncertain execution cannot reuse the grant or receipt.

Short replies such as “yes, I approve” can refer only to the single unexpired pending review from
the preceding turn of that thread and actor. An intervening turn, changed plan, expired review or
archived conversation prevents that reuse. A new review supersedes previous pending reviews in
the same thread. Older user requests alone never provide new consent. Consent classification is
model-based; exact quote/hash validation does not prove that its semantic interpretation is correct.

`Always ask with a button` keeps manual confirmation mandatory and existing `confirm` rules retain
that behavior. `Disabled` blocks execution. Ordinary controls still default to `Run immediately`;
cameras default to `Accept explicit consent`. Camera capture and power-on are separate actions:
asking to describe a new frame authorizes one frame to OpenAI, while switching on the camera also
needs permission. A switch already on contributes no power change to the plan.

## Camera power controls

In Inventory, expand a camera and select **Camera power control**, then save. The binding stores
the switch's stable registry identity in the installation's SQLite data and private TOML export.
It supports template switches and switches from another HA integration without code changes.
Execution still requires a registered, enabled individual switch with a supported turn-on action.
Unavailable or changed bindings fail closed. Without a binding, only a switch on the same HA
device is accepted. A device relationship alone never supplies user permission.

The diagnostic `/mcp-prototype` page has an optional consent check with synthetic plans only.
It exercises Russian/English commands, partial permission, pending replies, negation, quotations
and reviewer-injection attempts using the configured model, with zero physical device calls.
