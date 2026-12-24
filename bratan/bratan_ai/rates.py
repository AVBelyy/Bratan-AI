"""Shared model price identity and metering helpers."""

import math
import re

# Which of a model's prices counts: one entered by hand, then one read from its provider.
SOURCE_ORDER = {"manual": 0, "legacy_configured": 2}
READ_FROM_PROVIDER = 1
# Maps list rates per request (micro-USD), and monthly no-cost caps per SKU.
# https://developers.google.com/maps/billing-and-pricing/pricing
MAPS_RATES = {
    "Maps Grounding Essentials": (10_000, 7_000),
    "Maps Grounding Pro": (5_000, 14_000),
}
# What an external model is billed by: how many of them its tariff is for, in these words.
METERS = {"seconds": (3600, "audio hour"), "characters": (1_000_000, "1M characters"),
          "input": (1_000_000, "1M input tokens"), "output": (1_000_000, "1M output tokens")}


def component_for(billing: str | None) -> str:
    if billing == "google-maps":
        return "maps"
    if billing in ("web-search", "google-answer"):
        return billing.replace("-", "_")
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
