"""Read-only rate adapters. Never fetch prices on a speech or text request's critical path."""

import re
from collections import defaultdict
from datetime import datetime, timedelta

import requests

from .rates import price_row, valid_rate

ELEVEN_API = "https://api.elevenlabs.io/v1/"
ELEVEN_ANALYTICS = "workspace/analytics/query/usage-by-product-over-time"
TIMEOUT = (5, 20)
# Google Cloud's price API. Its group of Gemini models has an entry for each endpoint and kind of
# processing. Bratan uses those like "Gemini 3.8 Flash Global Text Input - Predictions".
GOOGLE_PRICES = "https://cloudbilling.googleapis.com/v1beta/"
GEMINI_GROUP = "skuGroups/5d5c5e81-0f88-48bc-9bbb-bf7edc9c8d6a/skus"
GEMINI_ENTRY = re.compile(r"(Gemini .+) Global Text (Input|Output) - (?:Online )?Predictions")
GOOGLE_PRICE_KEY = "Google's prices need a Google Maps key that allows the Cloud Billing API."


class RateError(Exception):
    """Sanitized provider price/metadata failure."""


def json_response(response, label):
    if response.status_code != 200:
        raise RateError(f"{label} returned HTTP {response.status_code}.")
    return response.json()


def eleven_rates(body, now):
    """USD value divided by metered audio duration, from the latest billed days per model."""
    columns, units = body["columns"], body["column_units"]
    if len(columns) != len(units) or len(set(columns)) != len(columns):
        raise RateError("ElevenLabs analytics columns are ambiguous.")
    unit = dict(zip(columns, units, strict=True))
    required = {"product_type", "model", "timestamp", "total_cost", "total_minutes"}
    if not required <= unit.keys() or unit["total_cost"] != "usd" or unit["total_minutes"] != "min":
        raise RateError("ElevenLabs analytics did not return USD and audio minutes.")
    groups = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    for raw in body["rows"]:
        row = dict(zip(columns, raw, strict=True))
        model, product = row["model"], row["product_type"]
        amount, minutes = row["total_cost"], row["total_minutes"]
        # Free credits and empty buckets are not evidence of a zero unit tariff.
        if (product != "STT" or not isinstance(model, str) or not model
                or not valid_rate(amount) or not valid_rate(minutes)
                or amount <= 0 or minutes <= 0):
            continue
        day = datetime.fromisoformat(row["timestamp"]).date().isoformat()
        group = groups[model][day]
        group[0] += amount
        group[1] += minutes * 60
    result = []
    for model, days in groups.items():
        recent = sorted(days, reverse=True)[:7]
        cost = sum(days[day][0] for day in recent)
        seconds = sum(days[day][1] for day in recent)
        result.append(price_row("elevenlabs", "stt", model, "seconds", "eleven_usage",
                                cost * 1e6 / seconds, recent[0], line_item=model))
    return result


def fetch_eleven(store, now):
    headers = {"xi-api-key": store.speech_key("elevenlabs")}
    params = {
        "start_time": int((now - timedelta(days=31)).timestamp() * 1000),
        "end_time": int(now.timestamp() * 1000),
        "interval_seconds": 86400, "group_by": ["product_type", "model"],
    }
    response = requests.post(ELEVEN_API + ELEVEN_ANALYTICS, headers=headers, json=params,
                             timeout=TIMEOUT, allow_redirects=False)
    # Cost-billed workspaces use the other documented endpoint.
    if response.status_code in (400, 422):
        response = requests.post(ELEVEN_API + "workspace/analytics/usage", headers=headers,
                                 json=params, timeout=TIMEOUT, allow_redirects=False)
    prices = eleven_rates(json_response(response, "ElevenLabs analytics"), now)
    metadata = {}
    for endpoint, name, permission in (("models", "models", "models_read"),
                                       ("user/subscription", "subscription", "user_read")):
        try:
            response = requests.get(ELEVEN_API + endpoint, headers=headers, timeout=TIMEOUT,
                                    allow_redirects=False)
            data = json_response(response, "ElevenLabs metadata")
            if name == "models":
                metadata["model_count"] = len(data)
            else:
                metadata["plan"] = str(data.get("tier") or "")[:50]
                metadata["currency"] = str(data.get("currency") or "")[:10]
        except (RateError, requests.RequestException, ValueError, TypeError, AttributeError):
            # Model/subscription access is optional and must not prevent analytics pricing.
            metadata[name + "_status"] = f"Could not read {name}; check {permission} access."
    metadata["observed_models"] = len(prices)
    return prices, metadata


def google_prices(key, path, **params):
    response = requests.get(GOOGLE_PRICES + path, headers={"x-goog-api-key": key}, params=params,
                            timeout=TIMEOUT, allow_redirects=False)
    if response.status_code in (400, 401, 403):
        raise RateError(GOOGLE_PRICE_KEY)
    return json_response(response, "Google's price API")


def fetch_gemini(store, now):
    """The list prices of the model in use. Google's price API refuses the Gemini key."""
    key, model = store.maps_key(), store.settings()["google_answer_model"]
    if not key:
        raise RateError(GOOGLE_PRICE_KEY)
    entries, page = {}, None
    while page != "":
        listed = google_prices(key, GEMINI_GROUP, pageSize=1000, pageToken=page)
        for entry in listed["skuGroupSkus"]:
            name = GEMINI_ENTRY.fullmatch(entry["displayName"])
            if name and name[1].lower().replace(" ", "-") == model:
                entries[name[2].lower()] = entry["skuId"]
        page = listed.get("nextPageToken", "")
    if entries.keys() != {"input", "output"}:
        raise RateError(f"Google lists no prices for {model}: enter them in Settings → Models.")
    prices = []
    for kind, sku in entries.items():
        rate = google_prices(key, f"skus/{sku}/price", currencyCode="USD")["rate"]
        price = rate["tiers"][0]["listPrice"]
        usd = int(price.get("units", 0)) + price.get("nanos", 0) / 1e9
        prices.append(price_row("gemini", "google_answer", model, kind, "price_list",
                                usd * 1e6 / int(rate["unitInfo"]["unitQuantity"]["value"]),
                                now.date().isoformat()))
    return prices, {"observed_models": 1}


# The external providers whose prices are read, not entered: (store, now) -> price rows, metadata.
RATE_SOURCES = {"elevenlabs": fetch_eleven, "gemini": fetch_gemini}
