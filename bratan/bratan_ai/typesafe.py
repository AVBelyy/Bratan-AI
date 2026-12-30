"""TypeSafe's Jev: short questions about a request, each answered with probabilities.

It writes nothing itself. selection.py makes the questions and decides what the answers mean. A
turn waits for it only as long as Settings allows, and does without it after that."""

import asyncio
import json
import logging
import threading
from time import monotonic

import requests
from urllib3.exceptions import ProtocolError

from .errors import AppError

PROVIDER = "typesafe"
COMPONENT = "selection"
SERVERS = {"general": "https://api.typesafe.ai", "us": "https://api.us.typesafe.ai"}
ANSWERS = "/v1/systemone"
MODELS = "/v1/models"
IDLE_SECONDS = 50  # A connection idle for longer may have been dropped: it is replaced.
WARM_SECONDS = 20
CHECK_SECONDS = 10  # For a new key or model in Settings.
# After failures in a row, turns do without it for this long, then twice as long, and so on.
FAILURES, PAUSE, LONGEST_PAUSE = 2, 30, 600
BUSY = frozenset((408, 409, 425, 429))  # Refusals that pass by themselves, unlike other 4xx.
LOGGER = logging.getLogger("uvicorn.error").getChild("selection")


def refusal(status: int, model: str, body) -> str:
    """Why TypeSafe refused a request. What it says itself is about the model or the questions."""
    known = {401: "TypeSafe rejected the API key.", 403: "TypeSafe does not let this key use Jev.",
             429: "TypeSafe reached a rate or spending limit.", 529: "TypeSafe is overloaded."}
    if status in known:
        return known[status]
    told = body.get("detail") if isinstance(body, dict) else None
    told = told[0] if told and isinstance(told, list) else told  # One for each field it refuses.
    told = told.get("message", told.get("msg")) if isinstance(told, dict) else told
    return f"TypeSafe answered {model} with HTTP {status}." + (
        f" {' '.join(told.split())[:200]}" if isinstance(told, str) else "")


def likely(question: dict, answer: dict) -> float | dict[str, float]:
    """How likely the yes is, or for a choice each of its options."""
    if question["type"] == "choice":
        return {option: float(answer["probabilities"][option]) for option in question["criteria"]}
    return float(answer["noul"])


class Refused(AppError):
    """TypeSafe would refuse every request like that: something in Settings is wrong."""


class Jev:
    def __init__(self, store, health=None):
        self.store, self.health = store, health  # health: ProviderHealth, which Settings shows.
        self.http = requests.Session()
        self.http.trust_env = False
        self.used = self.warmed = -IDLE_SECONDS
        self.resume()

    def ready(self) -> bool:
        """Whether a turn may ask it now."""
        return (self.store.settings()["selection_provider"] == PROVIDER
                and self.store.has_speech_key(PROVIDER) and monotonic() >= self.paused
                and not (self.health and self.health.blocked(PROVIDER)))

    def warm(self) -> None:
        """Open the connection in the background, before a request needs it."""
        if not self.ready() or monotonic() - max(self.used, self.warmed) < WARM_SECONDS:
            return
        self.warmed = monotonic()
        address = SERVERS[self.store.settings()["jev_server"]] + MODELS

        def head():
            try:  # Without the key: the answer does not matter, the connection stays open.
                self.send("HEAD", address, timeout=5).close()
            except requests.RequestException:
                pass

        threading.Thread(target=head, name="typesafe-warm", daemon=True).start()

    def send(self, method: str, address: str, **options) -> requests.Response:
        if monotonic() - self.used > IDLE_SECONDS:
            self.http.close()
        self.used = monotonic()
        for attempt in range(2):
            try:
                return self.http.request(method, address, allow_redirects=False, **options)
            except requests.ConnectionError as error:
                # A kept connection that the server has closed fails before the request reaches it.
                if attempt or not (error.args and isinstance(error.args[0], ProtocolError)):
                    raise

    async def ask(self, state: dict, questions: dict) -> tuple[dict, dict]:
        """How likely each question's yes is, or each option of a choice, and what the trace tells
        of the request. An AppError if that is not known in time."""
        settings, started = self.store.settings(), monotonic()
        seconds = settings["jev_ms"] / 1000
        facts = {"model": settings["jev_model"], "questions": len(questions)}
        try:
            async with asyncio.timeout(seconds):
                answers, tokens = await asyncio.to_thread(
                    self.request, self.store.speech_key(PROVIDER), settings, state, questions,
                    seconds)
        except TimeoutError as error:
            self.failed("timeout")
            raise AppError("TypeSafe did not answer in time.", 504, code="timeout") from error
        except Refused as error:
            if self.health:
                self.health.block(PROVIDER, error.code, str(error))
            raise
        except AppError as error:
            if error.code != "spending_cap" and self.ready():  # Else it is paused already.
                self.failed(error.code)
            raise
        self.failures = 0
        return answers, {**facts, "tokens": tokens, "ms": round((monotonic() - started) * 1000)}

    def resume(self) -> None:
        self.failures, self.paused = 0, 0.0

    def failed(self, reason) -> None:
        self.failures += 1
        if self.failures >= FAILURES:
            pause = min(LONGEST_PAUSE, PAUSE * 2 ** (self.failures - FAILURES))
            self.paused = monotonic() + pause
            LOGGER.warning("selection event=paused reason=%s seconds=%d", reason, pause)

    def request(self, key: str, settings: dict, state: dict, questions: dict,
                seconds: float) -> tuple[dict, int]:
        """One request, in a thread: it settles what the request cost even if nobody waits."""
        model = settings["jev_model"]
        body = json.dumps({"model": model, "state": state, "questions": questions},
                          ensure_ascii=False, separators=(",", ":")).encode()
        receipt = self.store.reserve(billing=COMPONENT, provider=PROVIDER, model=model)
        tokens = 0
        try:
            response = self.send("POST", SERVERS[settings["jev_server"]] + ANSWERS, data=body,
                                 headers={"Authorization": f"Bearer {key}",
                                          "Content-Type": "application/json"},
                                 timeout=(seconds, seconds))
            try:
                told = response.json()
            except ValueError:
                told = None
            if response.status_code != 200:
                status = response.status_code
                if (wait := response.headers.get("retry-after", "")).isdigit():
                    self.paused = monotonic() + min(int(wait), LONGEST_PAUSE)
                raise (Refused if 400 <= status < 500 and status not in BUSY else AppError)(
                    refusal(status, model, told), 502, code=f"http_{status}")
            tokens = told["usage"]["input_tokens"]
            return {name: likely(question, told["answers"][name])
                    for name, question in questions.items()}, tokens
        except requests.RequestException as error:
            tokens = len(body) // 4  # It may have been read, and only the answer says how much.
            raise AppError("The connection to TypeSafe was interrupted.", 502,
                           code="connection") from error
        except (KeyError, TypeError, ValueError) as error:
            raise AppError("TypeSafe's answer cannot be read.", 502, code="answer") from error
        finally:
            self.store.settle_usage(receipt, model, {"input": tokens}, tokens=(tokens, 0, 0, 0),
                                    provider=PROVIDER)

    async def check(self, settings: dict, key: str) -> None:
        """An AppError unless TypeSafe takes the key and has the model: it gets a tiny question."""
        await asyncio.to_thread(self.request, key, settings, {"message": "Hello"}, {
            "greeting0": {"type": "noul", "instructions": "Is `message` a greeting?"}},
            CHECK_SECONDS)
