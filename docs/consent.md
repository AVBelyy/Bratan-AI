# Explicit consent

Some actions run only when the message that asks for them clearly consents:

- changes to a type of device set to **Accept explicit consent in chat or voice** in **Devices →
  Permissions**;
- a new camera frame, by default, and switching a camera on;
- Home Assistant setup changes;
- a web search that would share private details from your home.

## How the check works

A separate model call checks your current message against the exact plan, for text and voice
alike. When you answer a waiting confirmation card, it also sees that card's plan and request, and
for "here" it gets the speaker's room. It sees no memories, tool results or earlier conversation.
A direct request counts as consent; a question, a hypothetical, a quotation, a refusal or a
partial approval doesn't.

The check must quote your message word for word. Bratan verifies the quotes and the plan's hash,
then issues a single-use grant for you and this exact plan, valid for 90 seconds. Just before the
plan runs, Bratan checks again that its devices and permissions haven't changed. The consent
evidence is saved with the conversation.

If the check is unsure, fails or takes more than 12 seconds, a device or camera change gets a
confirmation card instead, and a setup change or private search isn't made. The check is one more
model call, counted in the spending caps. It is a model's judgment: the quotes and the hash prove
what it approved, not that it understood you.

## Short replies

"Yes, go ahead" can approve only the single confirmation card from your previous turn in the same
chat, within its 90 seconds. Earlier requests never count as new consent.

On a paired household speaker, a setup write first proposes the exact change and asks for a
separate spoken confirmation. The next utterance in the same voice session must authorize that
unchanged plan within 90 seconds. A changed target or configuration requires a new proposal;
an interrupted response or unrelated turn clears it. This verifies consent, not speaker identity.

## Cameras

Looking through a camera and switching it on are separate actions, each with its own permission.
A clear request for a new frame allows sending one frame to OpenAI.

To choose a camera's power switch, expand the camera in **Devices → Inventory** and set **Camera
power control**. Any single switch that can turn on works, including a template switch. Without
one, Bratan only uses a switch on the camera's own device. If the switch becomes unavailable or
changes, the capture fails safely.

`tests/test_live_model.py` tests the check on the real model, with synthetic plans only.
