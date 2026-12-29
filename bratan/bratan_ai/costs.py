"""OpenAI's prices, taken from what it charged: the organization Costs API, read with an Admin key.

Each charge OpenAI reports names its model, the kind of usage ("cached input", "audio, output",
seconds of transcribed audio …), the quantity it billed and the amount. A price is the amount
divided by the quantity, over the latest days on which OpenAI billed that kind. Bratan keeps no
rates of its own."""

import asyncio
import logging
import re
from collections import defaultdict
from datetime import UTC, datetime, timedelta

import requests

from .errors import AppError
from .external_costs import PRICE_ERRORS, RATE_SOURCES, REGIONAL, RateError
from .provider import get_openai
from .web_search import WEB_SEARCH_MODEL

# Uvicorn's logger is the one the app log shows.
LOGGER = logging.getLogger("uvicorn.error").getChild("costs")

COSTS = "https://api.openai.com/v1/organization/costs"
SEARCH_USAGE = "https://api.openai.com/v1/organization/usage/web_search_calls"
# Prices are read again every hour; a receipt OpenAI has not priced yet waits for that.
REFRESH_SECONDS = 3600
# Each refresh reads this many days of charges. A price averages the latest days among them that
# billed its kind.
WINDOW_DAYS = 31
PRICE_DAYS = 7
# The units OpenAI bills in: which receipt quantity each prices, and how much of it one unit is.
UNITS = {
    "tokens": ("tokens", 1), "1000_tokens": ("tokens", 1000),
    "duration_seconds": ("seconds", 1), "duration_minutes": ("seconds", 60),
    "duration_hours": ("seconds", 3600), "characters": ("characters", 1),
}
CALL_UNITS = {unit: factor for name in ("requests", "calls", "searches", "tool_calls", "queries")
              for unit, factor in ((name, 1), ("1000_" + name, 1000))}
TOKEN_TYPES = {"input", "output", "input_cached", "input_cache_write_30m", "input_cache_write_12h"}
MODALITIES = {"text", "audio", "image"}
# Bratan sends standard requests. Charges for other processing tiers price nothing it uses.
FLEX_WINDOWS = {"2h", "8h"}
OTHER_TIERS = ("batch", "flex", "priority")
SECRET = re.compile(r"sk-[A-Za-z0-9_*\-]+(?:\.+[A-Za-z0-9_*\-]+)*")


class CostsError(Exception):
    """OpenAI did not return its charges; the message says why, in OpenAI's words."""


def openai_message(response: requests.Response) -> str:
    try:
        message = (response.json().get("error") or {}).get("message")
    except (AttributeError, ValueError):
        message = None
    # OpenAI quotes part of a rejected key; keep it out of logs and the dashboard.
    detail = SECRET.sub("the key", str(message or response.reason or "no details"))
    return f"OpenAI's Costs API answered {response.status_code}: {detail}"


def daily_results(url: str, key: str, start: datetime, **params) -> list[tuple[str, dict]]:
    params = {"start_time": int(start.timestamp()), "bucket_width": "1d", "limit": 31, **params}
    results, page = [], None
    for _ in range(50):
        response = get_openai(url, key, params={**params, "page": page} if page else params,
                              timeout=(5, 30))
        if response.status_code != 200:
            raise CostsError(openai_message(response))
        body = response.json()
        for bucket in body.get("data") or []:
            day = datetime.fromtimestamp(bucket["start_time"], UTC).date().isoformat()
            results.extend((day, result) for result in bucket.get("results") or [])
        page = body.get("next_page")
        if not body.get("has_more") or not page:
            return results
    raise CostsError("OpenAI's Usage API returned more pages than expected.")


def fetch_costs(key: str, start: datetime) -> list[tuple[str, dict]]:
    """Every charge OpenAI reported since start, as (UTC day, result) pairs."""
    return daily_results(COSTS, key, start, group_by=["line_item", "completion_window"])


def search_fee(result: dict) -> bool:
    line = re.sub(r"[-_]", " ", (result.get("line_item") or "").lower())
    unit = result.get("quantity_unit")
    # Costs can label the quantity on this exact line "tokens" even though it counts calls.
    if line == "web search tool calls" and unit == "tokens":
        return not result.get("token_type")
    return ("web search" in line and not result.get("token_type")
            and (unit is None or unit in CALL_UNITS)
            and not any(word in line for word in ("preview", "image", "discount", "token")))


def search_fee_quantity(result: dict) -> int | float:
    """Count the calls on a recognized fee line, or return zero if its quantity is unknown."""
    quantity, unit = result.get("quantity"), result.get("quantity_unit")
    if not isinstance(quantity, int | float) or quantity <= 0:
        return 0
    return quantity * (1 if unit == "tokens" else CALL_UNITS.get(unit, 0))


def fetch_search_counts(key: str, start: datetime) -> dict[str, int]:
    """The daily billed call counts used when Costs omits the fee's quantity or unit."""
    counts = defaultdict(int)
    for day, result in daily_results(SEARCH_USAGE, key, start):
        if type(count := result.get("num_requests")) is int and count > 0:
            counts[day] += count
    return counts


def charge_kind(result: dict) -> tuple[str, str, int] | None:
    """The model a charge prices, the kind of receipt quantity, and how much of that quantity one
    billed unit is; None for a charge that prices nothing Bratan records."""
    unit = UNITS.get(result.get("quantity_unit") or "")
    line = result.get("line_item") or ""
    head = line.partition(",")[0].split()
    model = result.get("model") or (head[0] if head else "")
    if unit is None or not model:
        return None
    quantity, factor = unit
    if quantity != "tokens":
        return model, quantity, factor
    token_type = result.get("token_type")
    if token_type not in TOKEN_TYPES:
        return None
    # "gpt-x audio, output" bills audio apart from text; "gpt-x, output" bills them alike.
    modality = head[-1] if len(head) > 1 and head[-1] in MODALITIES else ""
    return model, f"{modality}_{token_type}" if modality else token_type, factor


def prices_from(charges: list[tuple[str, dict]], search_counts=None) -> list[dict]:
    """OpenAI's price per unit for each model and kind, in micro-USD: what it charged on the
    latest days it billed that kind, divided by the quantity it billed."""
    days = defaultdict(dict)
    fee_days = defaultdict(list)
    for day, result in charges:
        line = result.get("line_item") or ""
        if result.get("completion_window") in FLEX_WINDOWS or any(
            tier in line.lower() for tier in OTHER_TIERS
        ):
            continue
        amount = result.get("amount") or {}
        value, quantity = amount.get("value"), result.get("quantity")
        if (str(amount.get("currency") or "usd").lower() != "usd"
                or not isinstance(value, int | float) or value < 0):
            continue
        if search_fee(result):
            fee_days[day].append((value, search_fee_quantity(result), line))
            continue
        if not isinstance(quantity, int | float) or quantity <= 0:
            continue
        kind = charge_kind(result)
        if kind is None:
            continue
        model, name, factor = kind
        entry = days[model, name].setdefault(day, [0.0, 0.0, line])
        entry[0] += value
        entry[1] += quantity * factor
    # Costs can report the charge with a null quantity/unit. Match its whole day to the
    # organization's call count rather than treating each such line as a single search.
    mixed_days = {day for day, result in charges
                  if "web search" in re.sub(r"[-_]", " ", (result.get("line_item") or "").lower())
                  and any(word in (result.get("line_item") or "").lower()
                          for word in ("preview", "image"))}
    for day, results in fee_days.items():
        counts = [quantity for _, quantity, _ in results]
        count = sum(counts) if all(counts) else None
        if count is None and day not in mixed_days:
            count = (search_counts or {}).get(day)
        if count:
            days[WEB_SEARCH_MODEL, "calls"][day] = [sum(value for value, _, _ in results), count,
                                                     results[0][2]]
    prices = []
    for (model, kind), billed in days.items():
        latest = sorted(billed, reverse=True)[:PRICE_DAYS]
        usd = sum(billed[day][0] for day in latest)
        units = sum(billed[day][1] for day in latest)
        prices.append({"model": model, "kind": kind, "micro_usd": usd * 1_000_000 / units,
                       "line_item": billed[latest[0]][2], "observed": latest[0]})
    return sorted(prices, key=lambda price: (price["model"], price["kind"]))


def check_key(key: str) -> None:
    """Raise CostsError unless the key can read the organization's charges."""
    fetch_costs(key, datetime.now(UTC) - timedelta(days=1))


class Costs:
    """Keeps OpenAI's prices current: on start, every hour, and when the Admin key changes."""

    def __init__(self, store, home):
        self.store, self.home = store, home
        self.lock = asyncio.Lock()
        self.external_locks = {provider: asyncio.Lock() for provider in RATE_SOURCES}
        self.readings = set()  # Refreshes that a reply has asked for.

    def key(self) -> str:
        return self.store.admin_key()

    async def refresh(self) -> None:
        key = self.key()
        if not key:
            return
        async with self.lock:
            now = datetime.now(UTC)
            start = (now - timedelta(days=WINDOW_DAYS)).replace(
                hour=0, minute=0, second=0, microsecond=0)
            try:
                charges = await asyncio.to_thread(fetch_costs, key, start)
            except CostsError as error:
                self.store.costs_failed(str(error))
                LOGGER.warning("OpenAI prices were not refreshed: %s", error)
                return
            except PRICE_ERRORS as error:
                self.store.costs_failed("OpenAI's Costs API could not be read.")
                LOGGER.warning("OpenAI prices were not refreshed: %s", type(error).__name__)
                return
            counts = {}
            if any(search_fee(result) and not search_fee_quantity(result)
                   for _, result in charges):
                try:
                    counts = await asyncio.to_thread(fetch_search_counts, key, start)
                except (CostsError, *PRICE_ERRORS):
                    LOGGER.warning("OpenAI web search counts could not be read.")
            try:
                prices = prices_from(charges, counts)
                priced = self.store.save_prices(prices, now.isoformat(timespec="seconds"))
            except PRICE_ERRORS:
                self.store.costs_failed("OpenAI returned invalid price data; cached rates kept.")
                LOGGER.warning("OpenAI returned invalid price data")
                return
            LOGGER.info("OpenAI prices refreshed: %d prices, %d waiting receipts priced",
                        len(prices), priced)

    async def refresh_provider(self, provider) -> None:
        """Refresh adapters independently; the last good price stays cached on any failure."""
        if provider == "openai":
            await self.refresh()
            return
        if provider not in RATE_SOURCES or not self.store.has_speech_key(provider):
            return
        async with self.external_locks[provider]:
            now = datetime.now(UTC)
            try:
                if provider in REGIONAL:  # Right after a start its place is not known yet.
                    await self.home.refresh()
                prices, metadata = await asyncio.to_thread(
                    RATE_SOURCES[provider], self.store, now, self.home.clock_context()["timezone"])
                self.store.save_provider_prices(
                    provider, prices, now.isoformat(timespec="seconds"), metadata=metadata)
                LOGGER.info("%s prices refreshed: %d rates", provider, len(prices))
            except (AppError, RateError) as error:
                self.store.pricing_failed(provider, str(error))
                LOGGER.warning("%s prices not refreshed: %s", provider, error)
            except PRICE_ERRORS as error:
                self.store.pricing_failed(
                    provider, "Price data could not be read; cached rates kept.")
                LOGGER.warning("%s prices not refreshed: %s", provider, type(error).__name__)

    def spoken(self, voice) -> None:
        """A provider has said a reply. While its price is not known, or not well, what that came
        to may tell it better."""
        provider = voice.provider
        if provider in RATE_SOURCES and (
                self.store.provider_prices()[provider]["metadata"].get("price_status")
                or self.store.speech_tariff(provider, "tts", voice.model) is None):
            task = asyncio.create_task(self.refresh_provider(provider))
            self.readings.add(task)
            task.add_done_callback(self.readings.discard)

    async def run(self) -> None:
        """Refresh the prices hourly; saving an Admin key refreshes them at once."""
        providers = ("openai", *RATE_SOURCES)
        while True:
            errors = await asyncio.gather(*map(self.refresh_provider, providers),
                                          return_exceptions=True)
            for provider, error in zip(providers, errors, strict=True):
                if error:  # Nothing that goes wrong with one may end the reading of them all.
                    LOGGER.error("%s prices not refreshed", provider, exc_info=error)
            await asyncio.sleep(REFRESH_SECONDS)
