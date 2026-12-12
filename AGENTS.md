# Bratan AI

For tasks involving this installation, read `.local/project-memory.md` if it exists. Keep deployment addresses and other installation-specific details in that Git-ignored file.

When commissioning an ESPHome voice speaker, select its own Home Assistant entity under **Bratan AI → Secrets → Home speakers** and create a dedicated pairing token. Use that token only for the matching `bratan_voice.speakers` entry, via a separate `!secret`. Assign or change the room in Home Assistant. Verify the speaker connects with the new pairing after configuration reload.
