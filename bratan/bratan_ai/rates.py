"""Shared model price identity and metering helpers."""

import math
import re

SOURCE_ORDER = {
    "manual": 0, "openai_costs": 1, "eleven_usage": 1, "legacy_configured": 3,
}
# Maps list rates per request (micro-USD), and monthly no-cost caps per SKU.
# https://developers.google.com/maps/billing-and-pricing/pricing
MAPS_RATES = {
    "Maps Grounding Essentials": (10_000, 7_000),
    "Maps Grounding Pro": (5_000, 14_000),
}
SPEECH_METERS = {
    ("elevenlabs", "stt"): ("seconds", 3600),
    ("inworld", "tts"): ("characters", 1_000_000),
}


def component_for(billing: str | None) -> str:
    if billing == "google-maps":
        return "maps"
    if billing == "web-search":
        return "web_search"
    for prefix, component in (("transcription", "stt"), ("speech", "tts"), ("voice", "audio_llm")):
        if (billing or "").startswith(prefix):
            return component
    return "llm"


def dated_alias(model: str) -> str:
    return re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model)


def valid_rate(rate) -> bool:
    return (type(rate) in (float, int) and math.isfinite(rate) and 0 <= rate <= 10_000_000_000)


def price_row(provider, component, model, kind, source, micro_usd, observed, *,
              scope="", line_item=None):
    if not valid_rate(micro_usd):
        raise ValueError("Invalid unit price.")
    return dict(provider=provider, component=component, model=model, kind=kind, source=source,
                scope=scope, micro_usd=micro_usd, observed=observed, line_item=line_item or model)
