# Explicit consent

Some actions run only when the message that asks for them clearly consents:

- changes to a type of device set to **Accept explicit consent in chat or voice** in **Devices →
  Permissions**;
- a new camera frame, by default, and switching a camera on;
- Home Assistant setup changes.

## How the check works

A separate model call checks your current message against the exact plan, for text and voice
alike. When you answer a waiting confirmation card, it also sees that card's plan and request, and
for "here" it gets the speaker's room. Your memories only tell it what your words mean, such as
which camera "the camera" is. It sees no tool results or earlier conversation.
A direct request counts as consent; a question, a hypothetical, a quotation, a refusal or a
partial approval doesn't.

The check must quote your message. Bratan verifies the quotes and the plan's hash, then issues a
single-use grant for you and this exact plan, valid for 90 seconds. Just before the plan runs, it
checks the devices and permissions again. The consent evidence is saved with the conversation.

If the check is unsure, fails or takes more than 12 seconds, a device or camera change gets a
confirmation card instead, and a setup change isn't made. The check is one more model call,
counted in the spending caps. It is a model's judgment: the quotes and the hash prove
what it approved, not that it understood you.

## Short replies

"Yes, go ahead" can approve only the single confirmation card, or the look that a promise needs,
from your previous turn in the same chat, within 90 seconds. Earlier requests never count.

On a speaker, Bratan first says the exact setup change and asks you to confirm it. Your next
words in the same conversation must approve that same change within 90 seconds; anything else
drops it. This checks consent, not who is speaking.

## Cameras

Looking through a camera and switching it on are separate actions, each with its own permission.
A clear request for a new frame allows sending one frame to OpenAI. A promise settles both when
you make it: if you haven't clearly allowed the look, Bratan asks and promises nothing yet.

To choose a camera's power switch, expand the camera in **Devices → Inventory** and set **Camera
power control** to any single switch. Without one, Bratan only uses a switch on the camera's own
device. If the switch becomes unavailable or changes, the capture fails safely.

`tests/test_live_model.py` tests the check on the real model, with synthetic plans only.
