"""Read-only rate adapters. Never fetch prices on a speech or text request's critical path."""

import logging
import re
from collections import defaultdict
from datetime import datetime, timedelta

import requests

from .context import in_america
from .rates import price_row, valid_rate

# Uvicorn's logger is the one the app log shows.
LOGGER = logging.getLogger("uvicorn.error").getChild("costs")

ELEVEN_API = "https://api.elevenlabs.io/v1/"
ELEVEN_ANALYTICS = "workspace/analytics/query/usage-by-product-over-time"
TIMEOUT = (5, 20)
# Google Cloud's price API. Its group of Gemini models has an entry for each endpoint and kind of
# processing. Bratan uses those like "Gemini 3.8 Flash Global Text Input - Predictions".
GOOGLE_PRICES = "https://cloudbilling.googleapis.com/v1beta/"
GEMINI_GROUP = "skuGroups/5d5c5e81-0f88-48bc-9bbb-bf7edc9c8d6a/skus"
GEMINI_ENTRY = re.compile(r"(Gemini .+) Global Text (Input|Output) - (?:Online )?Predictions")
GOOGLE_PRICE_KEY = "Google's prices need a Google Maps key that allows the Cloud Billing API."
# Mistral tells its prices to Enterprise plans only. OpenRouter tells everyone what Mistral asks at
# its general address; one in a region costs a tenth more (docs.mistral.ai, Regional inference).
# TypeSafe has no price API at all: there it is OpenRouter's list as well.
OPENROUTER = "https://openrouter.ai/api/v1/models/"
MISTRAL_REGIONAL = TYPESAFE_REGIONAL = 1.1
PATCHED = re.compile(r"(\d+\.\d+)\.\d+")  # The end of jev-1.16.0, which is jev-1.16 there.
# Mistral does tell what an API key has spent, a second after each reply and to the cent, if the
# key has a spending limit.
MISTRAL_SPENDING = "https://api.mistral.ai/v1/billing/spending-limits/me"
MISTRAL_LIMIT = ("Mistral tells what a key has spent only if the key has a spending limit. Add one "
                 "in its Admin Panel, under Limits.")
# How far off a price from that may be: the first one, known after about 20 replies, and one that
# is good enough, after about 50.
FIRST_PRICE_ERROR, PRICE_ERROR = 0.1, 0.03
# A list price further off than this from one that is good enough is wrong. Mistral leaves about one
# reply in a hundred out of the spending: at 6% that disproves a right price in 1 month of 100.
LIST_PRICE_ERROR = 0.06


class RateError(Exception):
    """Sanitized provider price/metadata failure."""


# Whatever may go wrong with a provider's answer, such as a list that is suddenly empty.
PRICE_ERRORS = (RateError, OSError, ValueError, LookupError, ArithmeticError, TypeError,
                AttributeError)


def reason(error) -> str:
    return str(error) if isinstance(error, RateError) else type(error).__name__ + "."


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


def fetch_eleven(store, now, _timezone=""):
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


def fetch_gemini(store, now, _timezone=""):
    """The list prices of the model in use, and of others whose answers still wait for a price.
    Google's price API refuses the Gemini key."""
    key, model = store.maps_key(), store.settings()["google_answer_model"]
    if not key:
        raise RateError(GOOGLE_PRICE_KEY)
    entries, page = defaultdict(dict), None
    while page != "":
        listed = google_prices(key, GEMINI_GROUP, pageSize=1000, pageToken=page)
        for entry in listed["skuGroupSkus"]:
            if name := GEMINI_ENTRY.fullmatch(entry["displayName"]):
                entries[name[1].lower().replace(" ", "-")][name[2].lower()] = entry["skuId"]
        page = listed.get("nextPageToken", "")
    if entries[model].keys() != {"input", "output"}:
        raise RateError(f"Google lists no prices for {model}: enter them in Settings → Models.")
    prices = []
    for name in {model} | store.waiting_models("gemini"):
        for kind, sku in entries[name].items():
            rate = google_prices(key, f"skus/{sku}/price", currencyCode="USD")["rate"]
            price = rate["tiers"][0]["listPrice"]
            usd = int(price.get("units", 0)) + price.get("nanos", 0) / 1e9
            prices.append(price_row("gemini", "google_answer", name, kind, "price_list",
                                    usd * 1e6 / int(rate["unitInfo"]["unitQuantity"]["value"]),
                                    now.date().isoformat()))
    return prices, {"observed_models": 1}


def price_from_cents(seen, spent, characters) -> float | None:
    """What a character costs in micro-USD, if that is now known better, or well enough.
    seen has the last reading of the spending and of the characters sent so far, and how far off
    the price may be; it is renewed here.

    The spending comes in whole cents, so it is known best when it goes up. The characters sent by
    then lie between those of two readings: halfway, give or take half of the difference. The price
    is what was spent between the first such moment and the latest."""
    price = None
    if spent > seen["spent"]:
        half = (characters - seen["characters"]) / 2
        first = seen.setdefault("first", [spent, characters - half, half])
        sent = characters - half - first[1]
        if sent and first[2] + half <= sent * max(seen["error"], PRICE_ERROR):
            price, seen["error"] = (spent - first[0]) * 1e6 / sent, (first[2] + half) / sent
    seen.update(spent=spent, characters=characters)
    return price


def listed_price(model, author="mistralai", provider="Mistral") -> float:
    """What OpenRouter says a provider asks at its general address for a character or a token of
    input, in micro-USD."""
    response = requests.get(OPENROUTER + f"{author}/{model}/endpoints", timeout=TIMEOUT,
                            allow_redirects=False)
    listed = [] if response.status_code == 404 else (
        json_response(response, "OpenRouter")["data"]["endpoints"])
    prices = [float(endpoint["pricing"]["prompt"]) * 1e6 for endpoint in listed
              if endpoint["provider_name"] == provider]
    if not prices or not valid_rate(min(prices)) or not min(prices):
        raise RateError(f"OpenRouter lists no price of {provider}'s for {model}.")
    return min(prices)


def mistral_spending(store):
    """The key's id, and its spending limit with what it has spent."""
    response = requests.get(
        MISTRAL_SPENDING, headers={"Authorization": "Bearer " + store.speech_key("mistral")},
        timeout=TIMEOUT, allow_redirects=False)
    limits = [(key["api_key_id"], limit) for key in
              json_response(response, "Mistral's spending API")["api_keys"]
              for limit in key["limits"] if "api" in limit["products"]]
    if not limits:
        raise RateError(MISTRAL_LIMIT)
    # The one that counts the longest, if there are more: null never starts again.
    key, limit = max(limits, key=lambda row: row[1]["resets_at"] or "never")
    if limit["currency"] != "USD":
        raise RateError(f"Mistral bills this key in {limit['currency']}: enter a price in USD.")
    return key, limit


def fetch_mistral(store, now, timezone):
    """The price of the model in use: the list price, unless what the key has spent on the
    characters it was sent disproves it. Without a list price the spending alone tells it.
    Other models whose replies still wait for a price get their list price."""
    model = store.settings()["mistral_tts_model"]
    seen = store.provider_prices()["mistral"]["metadata"]
    known = store.rate_rows("mistral", "tts", model, manual=False)
    regional = MISTRAL_REGIONAL if in_america(timezone) else 1
    found, note = None, ""
    try:
        price = listed_price(model) * regional
    except PRICE_ERRORS as error:
        price = next((row["micro_usd"] for row in known if row["source"] == "openrouter"), None)
        note = "OpenRouter's list price could not be read" + ("; the last one counts." if price
                                                             else ".")
        LOGGER.warning("%s %s", note, reason(error))
    try:
        key, limit = mistral_spending(store)
        spent = float(limit["used"])
        counted = [key, limit["id"], limit["resets_at"], model, price]
        if seen.get("counted") != counted or spent < seen["spent"]:
            # Another key, month, model or list price is counted from now on.
            seen = {"counted": counted, "since": now.isoformat(), "spent": spent, "characters": 0,
                    "error": PRICE_ERROR if known or price else FIRST_PRICE_ERROR,
                    "disproved": seen.get("disproved")}
        found = price_from_cents(
            seen, spent, store.metered("mistral", model, "characters", seen["since"]))
    except PRICE_ERRORS as error:
        if not price:
            raise
        unchecked = "The list price is not checked against the key's spending. " + reason(error)
        LOGGER.warning("mistral: %s", unchecked)
        note = note or unchecked
    source = "key_spending"
    if price:
        if found:
            wrong = abs(found / price - 1) > LIST_PRICE_ERROR
            seen["disproved"] = [model, price, found] if wrong else None
        found, source = price, "openrouter"
        if (seen.get("disproved") or [])[:2] == [model, price]:
            found, source = seen["disproved"][2], "key_spending"
            note = f"OpenRouter lists ${price:.2f}, but the key was charged ${found:.2f}."
            LOGGER.warning("Mistral's price per 1M characters: %s", note)
    rates = [] if found is None else [(model, source, found)]
    for other in store.waiting_models("mistral") - {model}:
        try:
            rates.append((other, "openrouter", listed_price(other) * regional))
        except PRICE_ERRORS as error:
            note = note or "Earlier replies wait for a price. " + reason(error)
    prices = [price_row("mistral", "tts", name, "characters", origin, rate, now.date().isoformat())
              for name, origin, rate in rates]
    rough = not price and seen["error"] > PRICE_ERROR
    status = ("" if not rough else
              "The price is approximate until about 50 replies." if known or found else
              "The price shows after about 20 replies.")
    return prices, {**seen, "price_status": status, "check_status": note, "observed_models": 1}


def fetch_typesafe(store, now, _timezone=""):
    """The list prices of the model in use, and of others whose answers still wait for a price."""
    settings = store.settings()
    regional = TYPESAFE_REGIONAL if settings["jev_server"] == "us" else 1
    return [price_row("typesafe", "selection", model, "input", "openrouter",
                      listed_price(PATCHED.sub(r"\1", model), "typesafe", "TypeSafe") * regional,
                      now.date().isoformat())
            for model in {settings["jev_model"]} | store.waiting_models("typesafe")
            ], {"observed_models": 1}


# The external providers whose prices are read, not entered:
# (store, now, the home's time zone) -> price rows, metadata.
RATE_SOURCES = {"elevenlabs": fetch_eleven, "gemini": fetch_gemini, "mistral": fetch_mistral,
                "typesafe": fetch_typesafe}
REGIONAL = {"mistral"}  # Those whose price depends on where the home is.
# Those asked only for the prices of the model in use, by the settings that these depend on besides
# it: a change of either needs a reading.
MODEL_IN_USE = {"gemini": (), "mistral": (), "typesafe": ("jev_server",)}
