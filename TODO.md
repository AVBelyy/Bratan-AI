# TODO

- Walk-test the speaker election with known speaker distances: does the nearest speaker win, and how fast (`decided_ms`)? Election and timing telemetry already work; validate nearest-speaker accuracy across rooms.
- Monitor native Inworld sentence streaming in normal use, especially estimated charges on interrupted replies. The optional model flag has been implemented and listening samples approved.
- Evaluate the optional ElevenLabs background speech filtering flag with ambient speech/noise, quiet/distant requests and short replies. Check missed requests, false transcript/agent calls, latency and cost on real home requests.
