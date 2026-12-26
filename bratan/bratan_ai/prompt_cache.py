"""Keep the agent's cached prompt prefix for a while after the last request.

OpenAI keeps an explicit prompt cache for 30 minutes after it was last used, and each use
renews it. Settings → Models can keep it longer: a small request on the latest request's prefix
renews it shortly before it would expire, until the set time after the last agent request has
passed, give or take the margin. A renewal reads the cache; it never writes one that has already
expired. A restart forgets the prefix, and with it the renewals, until the next request.

Auto, the default, keeps the cache as long as that has been saving money: see estimate().
"""

import asyncio
import contextvars
import logging
import math
from time import monotonic

from .settings import SETTINGS

LOGGER = logging.getLogger("uvicorn.error").getChild("prompt_cache")
CACHE_SECONDS = 30 * 60  # OpenAI keeps an explicit prompt cache this long after its last use.
MARGIN_SECONDS = 5 * 60  # A renewal goes out this long before the cache would expire.
RETRY_SECONDS = 60
RENEWAL_OUTPUT_TOKENS = 16  # The most a renewal may answer.

AUTO, *KEEP_MINUTES = SETTINGS["prompt_cache_minutes"].choices
HISTORY_DAYS = 14  # Whole weeks: a weekend differs from a working day.
ENOUGH_PAUSES = 30  # Fewer tell too little about when the next request comes.
# Auto takes the shortest time that saves this share of the most: times that save nearly the same
# would otherwise take turns with every new pause.
NEARLY = 0.8


def cached_items(body: dict) -> int:
    """How many of a request's first items its explicit prompt cache covers."""
    if "prompt_cache_options" not in body:
        return 0
    return max((number for number, item in enumerate(body["input"], 1)
                if isinstance(item.get("content"), list)
                and any("prompt_cache_breakpoint" in part for part in item["content"]
                        if isinstance(part, dict))), default=0)


def renewal_body(body: dict) -> dict | None:
    """The request that renews a request's cached prefix: everything up to its last cache
    breakpoint, then one short message, with a minimal output. Its tool choice stays "auto":
    with "none", OpenAI reads all but the last 72 tokens of a 29.6k prefix (Dec 22 probe)."""
    if not (count := cached_items(body)):
        return None
    return {**body, "input": [*body["input"][:count], {"role": "user", "content": "."}],
            "tool_choice": "auto", "max_output_tokens": RENEWAL_OUTPUT_TOKENS}


def renewals(minutes: int) -> int:
    """How many renewals keep the cache this long after the last request (CacheKeeper.keep)."""
    left = minutes * 60 - CACHE_SECONDS - MARGIN_SECONDS
    return max(0, math.ceil(left / (CACHE_SECONDS - MARGIN_SECONDS)))


def savings(pauses, saved, renewal) -> dict[int, float]:
    """What keeping the cache for each time would have saved over these pauses between requests:
    each one's seconds, and whether the prompt was still the same after it. A cache that is alive
    and still fits spares the next request writing it again, which saves `saved`; the renewals
    until then, or until the time is over, cost `renewal` each."""
    step = CACHE_SECONDS - MARGIN_SECONDS
    result = {}
    for minutes in KEEP_MINUTES:
        count = renewals(minutes)
        lives = CACHE_SECONDS + count * step
        result[minutes] = sum(
            (saved if same and CACHE_SECONDS <= pause < lives else 0)
            - renewal * min(count, pause // step) for pause, same in pauses)
    return result


def estimate(store) -> dict:
    """What keeping the cache for each time saves a month, in micro-USD, and the time Auto takes.

    It replays the pauses between the agent's requests of the last weeks at today's prices and
    prompt size, so the estimate follows the household, OpenAI and the prompt without a copy to
    keep current. A prompt that often changes between requests saves little here too. Until there
    are enough pauses (`needs` more) and prices, nothing is known, and Auto renews nothing."""
    pauses, days, tokens = store.prompt_pauses(HISTORY_DAYS, CACHE_SECONDS - MARGIN_SECONDS)
    needs = max(0, ENOUGH_PAUSES - sum(pause >= CACHE_SECONDS for pause, _ in pauses))
    result = {"days": HISTORY_DAYS, "needs": needs, "monthly": None, "auto": KEEP_MINUTES[0]}
    if needs:
        return result
    model = store.settings()["model"]
    write, read, renewal = (store.quote("openai", "llm", model, used)[0] for used in (
        {"input_cache_write": tokens}, {"input_cached": tokens},
        {"input_cached": tokens, "output": RENEWAL_OUTPUT_TOKENS}))
    if None in (write, read, renewal):
        return result
    monthly = {minutes: round(amount * 30 / days)
               for minutes, amount in savings(pauses, write - read, renewal).items()}
    most = max(monthly.values())
    return {**result, "monthly": monthly, "auto": next(
        minutes for minutes, amount in monthly.items() if amount >= NEARLY * most)}


class CacheKeeper:
    def __init__(self, renew, minutes):
        """renew(body) sends one renewal; minutes(body) tells how long to keep a request's cache.
        It may read the database, so a thread asks it, and only once a renewal is due."""
        self.renew, self.minutes = renew, minutes
        self.body: dict | None = None
        self.requested = self.used = 0.0  # The last agent request, and the cache's last use.
        self.timer: asyncio.TimerHandle | None = None
        self.task: asyncio.Task | None = None

    def note(self, body: dict) -> None:
        """An agent request finished and used its prefix."""
        renewal = renewal_body(body)
        if renewal is None:
            return
        self.body, self.requested = renewal, monotonic()
        self.used = self.requested
        self.after(CACHE_SECONDS - MARGIN_SECONDS)

    def after(self, seconds: float) -> None:
        """See then whether to renew the cache. It puts off what was to happen before."""
        if self.timer is not None:
            self.timer.cancel()
        # A fresh context: renewals are charged to no conversation.
        self.timer = asyncio.get_running_loop().call_later(
            seconds, self.start, context=contextvars.Context())

    def start(self) -> None:
        self.task = asyncio.create_task(self.keep(self.body))

    async def keep(self, body: dict) -> None:
        """Renew this request's cache if it is still wanted, and see to the next renewal. A
        request that comes meanwhile sees to its own."""
        if monotonic() >= self.used + CACHE_SECONDS:
            return  # It has expired.
        try:
            minutes = await asyncio.to_thread(self.minutes, body)
            # A last stretch that is no longer than the margin is not worth a renewal.
            enough = self.requested + minutes * 60 - MARGIN_SECONDS
            if body is not self.body or self.used + CACHE_SECONDS >= enough:
                return
            await self.renew(body)
            used, wait = monotonic(), CACHE_SECONDS - MARGIN_SECONDS
        except Exception as error:  # noqa: BLE001 - a failed renewal only costs a cache write
            LOGGER.warning("prompt cache renewal failed: %s", error)
            used, wait = self.used, RETRY_SECONDS
        if body is self.body:
            self.used = used
            self.after(wait)

    def close(self) -> None:
        for pending in (self.timer, self.task):
            if pending is not None:
                pending.cancel()
