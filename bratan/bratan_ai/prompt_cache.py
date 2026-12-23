"""Keep the agent's cached prompt prefix for a set time after the last request.

OpenAI keeps an explicit prompt cache for 30 minutes after it was last used, and each use
renews it. When Settings → Models asks to keep it longer, a small request on the latest
request's prefix renews it shortly before it would expire, until the set time after the last
agent request has passed. The default, 30 minutes, sends nothing extra. A renewal reads the
cache; it never writes a cache that has already expired.
"""

import asyncio
import contextvars
import logging
from time import monotonic

LOGGER = logging.getLogger("uvicorn.error").getChild("prompt_cache")
CACHE_SECONDS = 30 * 60  # OpenAI keeps an explicit prompt cache this long after its last use.
MARGIN_SECONDS = 5 * 60  # A renewal goes out this long before the cache would expire.
RETRY_SECONDS = 60
CHECK_SECONDS = 60  # How often a waiting keeper rereads the setting.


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
            "tool_choice": "auto", "max_output_tokens": 16}


class CacheKeeper:
    def __init__(self, renew, minutes):
        """renew(body) sends one renewal; minutes() reads how long to keep the cache."""
        self.renew, self.minutes = renew, minutes
        self.body: dict | None = None
        self.requested = self.used = 0.0  # The last agent request, and the cache's last use.
        self.task: asyncio.Task | None = None

    def due(self, now: float) -> float | None:
        """When the next renewal goes out, or None when none is needed or it is too late."""
        expires = self.used + CACHE_SECONDS
        if self.body is None or now >= expires:
            return None
        if expires >= self.requested + self.minutes() * 60:
            return None
        return expires - MARGIN_SECONDS

    def note(self, body: dict) -> None:
        """An agent request finished and used its prefix."""
        renewal = renewal_body(body)
        if renewal is None:
            return
        self.body, self.requested = renewal, monotonic()
        self.used = self.requested
        if self.due(self.used) is not None and (self.task is None or self.task.done()):
            # A fresh context: renewals are charged to no conversation.
            self.task = asyncio.get_running_loop().create_task(
                self.run(), context=contextvars.Context())

    async def run(self) -> None:
        while (at := self.due(monotonic())) is not None:
            if (wait := at - monotonic()) > 0:
                await asyncio.sleep(min(wait, CHECK_SECONDS))
                continue
            body = self.body
            try:
                await self.renew(body)
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001 - a failed renewal only costs a cache write
                LOGGER.warning("prompt cache renewal failed: %s", error)
                await asyncio.sleep(RETRY_SECONDS)
                continue
            if body is self.body:
                self.used = monotonic()
