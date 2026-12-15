"""OpenAI's prices for tests, as Bratan keeps them from the Costs API: micro-USD per token, second
or character. The amounts are OpenAI's list prices in December 2026."""

PRICES = {
    "gpt-6-luna": {"input": 0.1, "input_cached": 0.01, "input_cache_write_30m": 0.125,
                   "output": 0.5},
    "gpt-realtime-2.1-mini": {
        "text_input": 0.6, "text_input_cached": 0.06, "audio_input": 10, "audio_input_cached": 0.3,
        "text_output": 2.4, "audio_output": 20,
    },
    "gpt-live-transcribe": {"seconds": 17_000 / 60},
    "gpt-transcribe": {"seconds": 75},
}


def price(store, prices=PRICES, observed="2026-12-14") -> int:
    """Give the store OpenAI's prices; return how many waiting receipts they priced."""
    return store.save_prices([
        {"model": model, "kind": kind, "micro_usd": value, "line_item": f"{model}, {kind}",
         "observed": observed}
        for model, kinds in prices.items() for kind, value in kinds.items()
    ], f"{observed}T00:00:00+00:00")
