"""OpenAI's prices, taken from what it charged: the organization Costs API, read with an Admin key.

Each charge OpenAI reports names its model, the kind of usage ("cached input", "audio, output",
seconds of transcribed audio …), the quantity it billed and the amount. A price is the amount
divided by the quantity, over the latest days on which OpenAI billed that kind. Bratan keeps no
rates of its own."""

import asyncio
import logging
import os
import re
from collections import defaultdict
from contextlib import suppress
from datetime import UTC, datetime, timedelta

import requests

from .provider import get_openai

# Uvicorn's logger is the one the app log shows.
LOGGER = logging.getLogger("uvicorn.error").getChild("costs")

COSTS = "https://api.openai.com/v1/organization/costs"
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


def fetch_costs(key: str, start: datetime) -> list[tuple[str, dict]]:
    """Every charge OpenAI reported since start, as (UTC day, result) pairs."""
    params = {"start_time": int(start.timestamp()), "bucket_width": "1d",
              "limit": WINDOW_DAYS + 1, "group_by": ["line_item", "completion_window"]}
    charges, page = [], None
    for _ in range(50):
        response = get_openai(COSTS, key, params={**params, "page": page} if page else params,
                              timeout=(5, 30))
        if response.status_code != 200:
            raise CostsError(openai_message(response))
        body = response.json()
        for bucket in body.get("data") or []:
            day = datetime.fromtimestamp(bucket["start_time"], UTC).date().isoformat()
            charges.extend((day, result) for result in bucket.get("results") or [])
        page = body.get("next_page")
        if not body.get("has_more") or not page:
            return charges
    raise CostsError("OpenAI's Costs API returned more pages than expected.")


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


def prices_from(charges: list[tuple[str, dict]]) -> list[dict]:
    """OpenAI's price per unit for each model and kind, in micro-USD: what it charged on the
    latest days it billed that kind, divided by the quantity it billed."""
    days = defaultdict(dict)
    for day, result in charges:
        line = result.get("line_item") or ""
        if result.get("completion_window") in FLEX_WINDOWS or any(
            tier in line.lower() for tier in OTHER_TIERS
        ):
            continue
        amount = result.get("amount") or {}
        value, quantity = amount.get("value"), result.get("quantity")
        if (str(amount.get("currency") or "usd").lower() != "usd"
                or not isinstance(value, int | float) or not isinstance(quantity, int | float)
                or quantity <= 0 or value < 0):
            continue
        kind = charge_kind(result)
        if kind is None:
            continue
        model, name, factor = kind
        entry = days[model, name].setdefault(day, [0.0, 0.0, line])
        entry[0] += value
        entry[1] += quantity * factor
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

    def __init__(self, store):
        self.store = store
        self.wake = asyncio.Event()
        self.lock = asyncio.Lock()

    def key(self) -> str:
        return self.store.read_admin_key() or os.getenv("OPENAI_ADMIN_KEY", "")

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
            except (requests.RequestException, ValueError, KeyError, TypeError) as error:
                self.store.costs_failed("OpenAI's Costs API could not be read.")
                LOGGER.warning("OpenAI prices were not refreshed: %s", type(error).__name__)
                return
            prices = prices_from(charges)
            priced = self.store.save_prices(prices, now.isoformat(timespec="seconds"))
            LOGGER.info("OpenAI prices refreshed: %d prices, %d waiting receipts priced",
                        len(prices), priced)

    async def run(self) -> None:
        while True:
            await self.refresh()
            with suppress(TimeoutError):
                await asyncio.wait_for(self.wake.wait(), REFRESH_SECONDS)
            self.wake.clear()

    def poke(self) -> None:
        """Refresh the prices now, for example after the Admin key changed."""
        self.wake.set()
