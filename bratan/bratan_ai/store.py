import json
import os
import sqlite3
import threading
import weakref
from contextlib import asynccontextmanager, contextmanager, nullcontext, suppress
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .errors import AppError
from .prompts import TEXT_PROMPT
from .schema import migrate
from .settings import DEFAULT_MODELS, SETTINGS
from .vault import Vault

NO_KEY = "Add an OpenAI API key in Settings → OpenAI first."

# What a call holds toward the spending caps while it runs, and afterwards until OpenAI's price
# for what it used is known: one cent, or ten for a call that sends images. A hold is not a price:
# once the call is priced, its cost replaces the hold.
CALL_HOLD = 10_000
IMAGE_CALL_HOLD = 100_000


# The category of a receipt, from how it was billed. Usage and each conversation's cost both
# total receipts by it, so the two agree.
CATEGORY = """CASE
    WHEN settled = 0 AND billing = 'voice-reserved' THEN 'live_reserved'
    WHEN settled = 0 AND billing = 'speech-reserved' THEN 'speech_reserved'
    WHEN settled = 0 AND billing = 'transcription-reserved' THEN 'transcription_reserved'
    WHEN settled = 0 AND billing = 'web-search' THEN 'web_search_reserved'
    WHEN settled = 0 THEN 'text_reserved'
    WHEN price_source IS NULL AND billing = 'web-search' THEN 'web_search_unpriced'
    WHEN price_source IS NULL THEN 'unpriced'
    WHEN billing = 'voice-estimate' THEN 'live_estimated'
    WHEN billing = 'speech' THEN 'speech_reported'
    WHEN billing = 'speech-estimate' THEN 'speech_estimated'
    WHEN billing = 'transcription' THEN 'transcription_reported'
    WHEN billing = 'transcription-estimate' THEN 'transcription_estimated'
    WHEN billing = 'text-estimate' THEN 'text_estimated'
    WHEN billing = 'web-search' THEN 'web_search_reported'
    WHEN voice_seconds IS NOT NULL THEN 'live_reported'
    ELSE 'text_reported'
END"""


MODALITIES = ("text_", "audio_", "image_")


def price_kinds(kind: str) -> list[str]:
    """The kinds of OpenAI price that can price a quantity of this kind, most specific first.

    A model that bills modalities apart has prices such as "audio_output"; one that does not has
    one price for all ("output"). Cache writes of unstated retention are the default 30-minute
    ones."""
    modality = next((prefix for prefix in MODALITIES if kind.startswith(prefix)), "")
    base = kind.removeprefix(modality)
    bases = [base, base + "_30m", base + "_12h"] if base == "input_cache_write" else [base]
    prefixes = [modality, ""] if modality else ["", "text_"]
    return [prefix + name for name in bases for prefix in prefixes]


class SpendingTab:
    """What one conversation, or one turn of it, spends on OpenAI.

    While a tab is current (see SPENDING), every receipt the store reserves is charged to the
    tab's thread and turn. A voice call transcribes and answers each utterance speculatively,
    before its turn is recorded and, for a speaker call, before its thread exists. Those
    receipts wait here until Store.assign() names the thread and the turn."""

    def __init__(self, thread_id: str | None = None, turn_id: int | None = None, *,
                 awaits_turn: bool = False):
        self.thread_id, self.turn_id = thread_id, turn_id
        # The tab of one turn that is not recorded yet: its receipts wait for the turn too.
        self.awaits_turn = awaits_turn and turn_id is None
        self.waiting: list[int] = []
        # Upload transcription reserves from a worker thread.
        self.lock = threading.Lock()

    def waits(self) -> bool:
        return self.thread_id is None or self.awaits_turn


# The tab of the conversation being served. Tasks and worker threads started while it is set
# inherit it, so the transcription, model rounds, consent checks and reply speech of a
# conversation are all charged to it without passing it along.
SPENDING: ContextVar[SpendingTab | None] = ContextVar("spending", default=None)


@asynccontextmanager
async def charged_to(tab: SpendingTab | None):
    """Charge what the block reserves, including in tasks it starts, to a conversation's tab.
    None charges no conversation."""
    token = SPENDING.set(tab)
    try:
        yield tab
    finally:
        with suppress(ValueError):  # A stream its client abandoned closes in another context.
            SPENDING.reset(token)


def default_prompt(text: str) -> bool:
    """Whether a prompt is the default, which is never stored, so that it updates with Bratan."""
    return text.strip() == TEXT_PROMPT.strip()


class Store:
    def __init__(self, directory: Path):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = directory / "bratan.sqlite3"
        self.vault = Vault(directory)
        self.speech_vaults = {
            "elevenlabs": Vault(directory, "elevenlabs", prefix="", label="an ElevenLabs API key"),
            "inworld": Vault(directory, "inworld", prefix="", label="an Inworld API key"),
        }
        # Read-only access to the organization's Costs API, the source of every price.
        self.admin_vault = Vault(directory, "openai-admin", prefix="sk-admin-",
                                 label="an OpenAI Admin key")
        # Settings and permissions change rarely and are read on every model round.
        # Writers below clear the copy after their transaction commits.
        self._lock = threading.Lock()
        self._cache = {}
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            migrate(db)
        self.path.chmod(0o600)
        # SQLite checkpoints and deletes the WAL whenever its last connection closes. One idle
        # connection keeps it open, so each short-lived connection below costs no file I/O.
        keeper = sqlite3.connect(self.path, check_same_thread=False)
        self._keeper = keeper
        weakref.finalize(self, keeper.close)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=2)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        # In WAL mode NORMAL never corrupts the database; a power cut may lose the last commits.
        db.execute("PRAGMA synchronous=NORMAL")
        try:
            with db:
                yield db
        finally:
            db.close()

    def _cached(self, name, load):
        with self._lock:
            if name not in self._cache:
                self._cache[name] = load()
            return self._cache[name]

    def _changed(self, *names) -> None:
        with self._lock:
            for name in names:
                self._cache.pop(name, None)

    def _values(self) -> dict:
        def load():
            with self.connect() as db:
                return dict(db.execute("SELECT name, value FROM setting"))

        return self._cached("setting", load)

    def settings(self) -> dict:
        values = self._values()
        return {name: setting.load(values.get(name)) for name, setting in SETTINGS.items()}

    def save_settings(self, **changes) -> None:
        prompt = changes.pop("text_prompt", None)
        with self.connect() as db:
            if prompt is not None and default_prompt(prompt):
                db.execute("DELETE FROM setting WHERE name='text_prompt'")
            elif prompt is not None:
                changes["text_prompt"] = prompt
            db.executemany(
                "INSERT OR REPLACE INTO setting VALUES (?, ?)",
                ((name, str(value)) for name, value in changes.items() if value is not None),
            )
        self._changed("setting")

    def search_geocode(self, position: tuple) -> dict:
        cached = json.loads(self._values().get("search_geocode", "{}"))
        return cached["place"] if cached.get("position") == list(position) else {}

    def save_search_geocode(self, position: tuple, place: dict) -> None:
        self.save_settings(search_geocode=json.dumps({"position": position, "place": place}))

    def control_permissions(self):
        def load():
            with self.connect() as db:
                return {(row["domain"], row["area"]): row["mode"] for row in db.execute(
                    "SELECT domain, area, mode FROM control_permission ORDER BY domain, area"
                )}

        return dict(self._cached("control_permission", load))

    def save_control_permission(self, domain: str, area: str, mode: str) -> None:
        with self.connect() as db:
            if mode == "inherit":
                db.execute("DELETE FROM control_permission WHERE domain=? AND area=?",
                           (domain, area))
            else:
                db.execute("INSERT OR REPLACE INTO control_permission VALUES (?,?,?)",
                           (domain, area, mode))
        self._changed("control_permission")

    def default_targets(self):
        return {name.removeprefix("control_target."): value
                for name, value in sorted(self._values().items())
                if name.startswith("control_target.")}

    def save_default_target(self, domain: str, identity: str):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO setting VALUES (?, ?)",
                       (f"control_target.{domain}", identity))
        self._changed("setting")

    def read_key(self) -> str:
        return self.vault.read()

    def api_key(self) -> str:
        """The saved OpenAI key, else OPENAI_API_KEY. Decrypted once, until it changes."""
        return self._cached("api_key", lambda: self.read_key() or os.getenv("OPENAI_API_KEY", ""))

    def has_key(self) -> bool:
        """Whether an OpenAI key is saved or set, without decrypting it."""
        return self.vault.exists() or bool(os.getenv("OPENAI_API_KEY"))

    def require_key(self) -> str:
        if key := self.api_key():
            return key
        raise AppError(NO_KEY)

    def replace_key(self, key: str) -> None:
        self.vault.save(key)
        self._changed("api_key")

    def clear_key(self) -> None:
        self.vault.clear()
        self._changed("api_key")

    def speech_key(self, provider: str) -> str:
        vault = self.speech_vaults[provider]
        return self._cached(
            f"{provider}_key", lambda: vault.read() or os.getenv(f"{provider.upper()}_API_KEY", "")
        )

    def has_speech_key(self, provider: str) -> bool:
        return (self.speech_vaults[provider].exists()
                or bool(os.getenv(f"{provider.upper()}_API_KEY")))

    def replace_speech_key(self, provider: str, key: str) -> None:
        self.speech_vaults[provider].save(key)
        self._changed(f"{provider}_key")

    def clear_speech_key(self, provider: str) -> None:
        self.speech_vaults[provider].clear()
        self._changed(f"{provider}_key")

    def read_admin_key(self) -> str:
        return self.admin_vault.read()

    def has_admin_key(self) -> bool:
        return self.admin_vault.exists() or bool(os.getenv("OPENAI_ADMIN_KEY"))

    def admin_key(self) -> str:
        """The saved Admin key, else OPENAI_ADMIN_KEY. Decrypted once, until it changes."""
        return self._cached(
            "admin_key", lambda: self.read_admin_key() or os.getenv("OPENAI_ADMIN_KEY", "")
        )

    def replace_admin_key(self, key: str) -> None:
        self.admin_vault.save(key)
        self._changed("admin_key")

    def clear_admin_key(self) -> None:
        self.admin_vault.clear()
        with self.connect() as db:
            db.execute("DELETE FROM setting WHERE name='costs_error'")
        self._changed("setting", "admin_key")

    def _price_book(self) -> dict:
        def load():
            book = {}
            with self.connect() as db:
                for model, kind, micro_usd, observed in db.execute(
                    "SELECT model, kind, micro_usd, observed FROM price"
                ):
                    book.setdefault(model, {})[kind] = (micro_usd, observed)
            return book

        return self._cached("price", load)

    def _billed_as(self, model: str) -> str | None:
        """The model whose charges price this one: itself, or the latest billed of its dated
        snapshots or alias, since a snapshot and its alias are one product."""
        book = self._price_book()
        if model in book:
            return model
        related = [name for name in book
                   if name.startswith(model + "-") or model.startswith(name + "-")]
        return max(related, key=lambda name: max(seen for _, seen in book[name].values()),
                   default=None)

    def _rates(self, model: str) -> dict[str, float]:
        """OpenAI's price per unit for each kind a model bills, in micro-USD."""
        billed = self._billed_as(model)
        return {kind: micro_usd for kind, (micro_usd, _) in self._price_book()[billed].items()} \
            if billed else {}

    def cost(self, model: str | None, quantities: dict | list[dict]) -> int | None:
        """What a call used, at OpenAI's prices, in micro-USD; None until OpenAI has priced it.

        `quantities` maps kinds ("input", "audio_output", "seconds" …) to amounts. A call that
        OpenAI may bill in more than one way (by tokens or by duration) lists one map per way,
        preferred first: the first that OpenAI's prices cover in full counts."""
        options = quantities if isinstance(quantities, list) else [quantities]
        rates = self._rates(model) if model else {}
        for option in options:
            total = 0.0
            for kind, amount in option.items():
                if not amount:
                    continue
                rate = next((rates[name] for name in price_kinds(kind) if name in rates), None)
                if rate is None:
                    break
                total += amount * rate
            else:
                return round(total)
        return None if options else 0

    def save_prices(self, prices: list[dict], synced: str) -> int:
        """Keep OpenAI's latest prices and price the receipts that waited for them; return how
        many were priced. A model OpenAI has not billed lately keeps its last price."""
        with self.connect() as db:
            db.executemany(
                "INSERT OR REPLACE INTO price "
                "VALUES (:model, :kind, :micro_usd, :line_item, :observed)",
                prices,
            )
            db.executemany("INSERT OR REPLACE INTO setting VALUES (?, ?)",
                           (("costs_synced", synced), ("costs_error", "")))
        self._changed("price", "setting")
        return self.reprice()

    def costs_failed(self, message: str) -> None:
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO setting VALUES ('costs_error', ?)", (message,))
        self._changed("setting")

    def reprice(self) -> int:
        """Price the receipts that waited for OpenAI's prices; return how many were priced."""
        with self.connect() as db:
            waiting = db.execute("""
                SELECT id, model, quantities FROM usage
                WHERE settled=1 AND price_source IS NULL AND quantities IS NOT NULL
            """).fetchall()
            costs = ((self.cost(row["model"], json.loads(row["quantities"])), row["id"])
                     for row in waiting)
            priced = [(cost, receipt) for cost, receipt in costs if cost is not None]
            db.executemany(
                "UPDATE usage SET micro_usd=?, price_source='openai' "
                "WHERE id=? AND price_source IS NULL",
                priced,
            )
        return len(priced)

    def prices(self) -> dict:
        """OpenAI's prices as last read, when, and how many receipts still wait for one.

        `prices` holds every model OpenAI billed the organization for lately; `models` lists the
        models Bratan is set to use, each with the prices that apply to it, if any."""
        values = self._values()
        with self.connect() as db:
            rows = [dict(row) for row in db.execute(
                "SELECT model, kind, micro_usd, line_item, observed FROM price ORDER BY model, kind"
            )]
            unpriced = db.execute(
                "SELECT COUNT(*) FROM usage WHERE settled=1 AND price_source IS NULL"
            ).fetchone()[0]
        current = self.settings()
        models = []
        for setting in DEFAULT_MODELS:
            model = current[setting]
            billed = self._billed_as(model)
            models.append({"setting": setting, "model": model, "billed_as": billed,
                           "prices": [row for row in rows if row["model"] == billed]})
        return {"synced": values.get("costs_synced") or None,
                "error": values.get("costs_error") or None, "prices": rows, "models": models,
                "unpriced": unpriced}

    def usage(self) -> dict:
        now = datetime.now(UTC)
        with self.connect() as db:
            daily = self._total(db, *self._day(now))
            monthly = self._total(db, *self._month(now))
            totals = db.execute("""
                SELECT COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0),
                    COUNT(*) FILTER (WHERE settled = 0)
                FROM usage WHERE created >= ?
            """, (now.strftime("%Y-%m"),)).fetchone()
            trends = {}
            for days in (1, 7, 30):
                row = db.execute("""
                    SELECT COALESCE(SUM(micro_usd), 0), COALESCE(SUM(input_tokens), 0),
                        COALESCE(SUM(output_tokens), 0), COALESCE(SUM(voice_seconds), 0),
                        COALESCE(SUM(cache_read_tokens), 0), COALESCE(SUM(cache_write_tokens), 0)
                    FROM usage WHERE created >= ?
                """, ((now - timedelta(days=days)).isoformat(),)).fetchone()
                fields = ("cost", "input", "output", "voice", "cache_read", "cache_write")
                trends[str(days)] = dict(zip(fields, row, strict=True))
        return {
            "daily": daily, "monthly": monthly, "input": totals[0],
            "output": totals[1], "unsettled": totals[2], "trends": trends,
        }

    def spending_history(self) -> dict:
        now = datetime.now(UTC)
        day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        next_day = day + timedelta(days=1)
        month = day.replace(day=1)
        next_month = (month + timedelta(days=32)).replace(day=1)
        with self.connect() as db:
            db.execute("BEGIN")  # Read the receipts and caps from the same snapshot.
            caps = dict(db.execute(
                "SELECT name, value FROM setting WHERE name IN ('daily', 'monthly')"
            ))
            receipts = [tuple(row) for row in db.execute(f"""
                SELECT created, micro_usd, input_tokens, output_tokens, {CATEGORY}, model FROM usage
                WHERE created >= ? AND created < ?
                ORDER BY created, id
            """, (month.isoformat(), next_month.isoformat()))]
            breakdown = db.execute(f"""
                SELECT {CATEGORY} AS category,
                    SUM(micro_usd) FILTER (WHERE created >= ? AND created < ?),
                    SUM(micro_usd)
                FROM usage WHERE created >= ? AND created < ? GROUP BY category
            """, (day.isoformat(), next_day.isoformat(), month.isoformat(),
                  next_month.isoformat())).fetchall()
        return {
            "as_of": now.isoformat(),
            "daily_breakdown": {
                category: daily for category, daily, _ in breakdown if daily is not None
            },
            "monthly_breakdown": {category: monthly for category, _, monthly in breakdown},
            "daily": {
                "start": day.isoformat(), "end": next_day.isoformat(),
                "limit": SETTINGS["daily"].load(caps.get("daily")),
            },
            "monthly": {
                "start": month.isoformat(), "end": next_month.isoformat(),
                "limit": SETTINGS["monthly"].load(caps.get("monthly")),
            },
            "receipts": receipts,
        }

    def reserve(self, amount: int = CALL_HOLD, *, billing: str = "") -> int:
        """Hold an amount within the caps, charged to the current conversation (SPENDING)."""
        return self.reserve_together((amount, billing))[0]

    def reserve_together(self, *holds: tuple[int, str]) -> list[int]:
        """Reserve all the components of one API request or leave no outstanding hold."""
        now = datetime.now(UTC)
        amount = sum(hold for hold, _ in holds)
        caps = self._values()
        tab = SPENDING.get()
        # The tab's lock outlasts the commit, so assign() updates only receipts that exist.
        with tab.lock if tab else nullcontext(), self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for name, (start, end) in (("daily", self._day(now)), ("monthly", self._month(now))):
                if self._total(db, start, end) + amount > SETTINGS[name].load(caps.get(name)):
                    raise AppError(f"The {name} spending cap was reached.", 429,
                                   code="spending_cap")
            receipts = []
            for hold, billing in holds:
                receipt = db.execute(
                    "INSERT INTO usage (created, micro_usd, billing, thread_id, turn_id) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (now.isoformat(), hold, billing, tab and tab.thread_id, tab and tab.turn_id),
                ).lastrowid
                assert receipt is not None
                receipts.append(receipt)
            if tab and tab.waits():
                tab.waiting.extend(receipts)
        return receipts

    def assign(self, tab: SpendingTab, thread_id: str, turn_id: int | None = None) -> None:
        """Charge a tab, and the receipts waiting on it, to its thread and, once it is recorded,
        to its turn."""
        with tab.lock:
            tab.thread_id = thread_id
            if turn_id is not None:
                tab.turn_id, tab.awaits_turn = turn_id, False
            turn_id, waiting = tab.turn_id, list(tab.waiting)
            if not tab.waits():
                tab.waiting = []
        if waiting:
            with self.connect() as db:
                db.executemany("UPDATE usage SET thread_id=?, turn_id=? WHERE id=?",
                               ((thread_id, turn_id, receipt) for receipt in waiting))

    @staticmethod
    def thread_spending(db: sqlite3.Connection, threads: list[dict]) -> list[dict]:
        """The conversations, each with what it has spent so far by category (`spending`).

        A conversation older than charging receipts to conversations also gets the time charging
        began (`spending_since`): its spending leaves out its earlier turns."""
        if not threads:
            return []
        row = db.execute("SELECT value FROM setting WHERE name='thread_spending_since'").fetchone()
        since = row[0] if row else ""
        ids = [thread["id"] for thread in threads]
        spent = {}
        for thread_id, category, amount in db.execute(f"""
            SELECT thread_id, {CATEGORY} AS category, SUM(micro_usd) FROM usage
            WHERE thread_id IN ({",".join("?" * len(ids))}) GROUP BY thread_id, category
        """, ids):
            spent.setdefault(thread_id, {})[category] = amount
        models = {}
        for thread_id, model, source, amount in db.execute(f"""
            SELECT thread_id, model, price_source, SUM(micro_usd) FROM usage
            WHERE thread_id IN ({",".join("?" * len(ids))})
                AND settled=1 AND price_source IS NOT NULL AND model IS NOT NULL
            GROUP BY thread_id, model, price_source
        """, ids):
            provider = source if source in ("elevenlabs", "inworld") else "openai"
            name = f"{provider}/{model}"
            group = models.setdefault(thread_id, {})
            group[name] = group.get(name, 0) + amount
        return [{**thread, "spending": spent.get(thread["id"], {}),
                 "spending_models": models.get(thread["id"], {}),
                 "spending_since": since if thread["created"] < since else None}
                for thread in threads]

    def prune_usage(self, retention: timedelta) -> int:
        """Delete spending receipts created before the retention."""
        cutoff = (datetime.now(UTC) - retention).isoformat()
        with self.connect() as db:
            return db.execute("DELETE FROM usage WHERE created<?", (cutoff,)).rowcount

    def settle_usage(self, receipt: int, model: str, quantities: dict | list[dict], *,
                     billing: str | None = None, tokens: tuple | None = None,
                     unpriced_hold: int | None = None) -> None:
        """Record what a call used, as OpenAI reported it, and price it at OpenAI's prices.

        A call OpenAI has not priced yet keeps its hold toward the caps until a later refresh of
        the prices covers it (see reprice)."""
        options = quantities if isinstance(quantities, list) else [quantities]
        options = [{kind: amount for kind, amount in option.items() if amount}
                   for option in options]
        cost = self.cost(model, options)
        input_tokens, output_tokens, cache_read, cache_write = tokens or (None, None, 0, 0)
        with self.connect() as db:
            db.execute("""
                UPDATE usage SET settled=1, model=?, quantities=?, billing=COALESCE(?, billing),
                    micro_usd=COALESCE(?, ?, micro_usd), price_source=?,
                    input_tokens=COALESCE(?, input_tokens),
                    output_tokens=COALESCE(?, output_tokens),
                    cache_read_tokens=?, cache_write_tokens=?
                WHERE id=? AND settled=0
            """, (model, json.dumps(options), billing, cost, unpriced_hold,
                  None if cost is None else "openai", input_tokens, output_tokens,
                  cache_read, cache_write, receipt))

    def settle_external(self, receipt: int, provider: str, model: str, quantity: dict,
                        cost: int, *, billing: str) -> None:
        """Price external speech at its configured tariff, never at OpenAI's prices."""
        with self.connect() as db:
            db.execute("""
                UPDATE usage SET settled=1, model=?, quantities=?, billing=?, micro_usd=?,
                    price_source=? WHERE id=? AND settled=0
            """, (model, json.dumps([quantity]), billing, cost, provider, receipt))

    def settle(self, receipt: int, input_tokens: int, output_tokens: int,
               cache_read: int | None = None, cache_write: int | None = None,
               model: str = DEFAULT_MODELS["model"], *, estimated: bool = False) -> None:
        """Record a text model call's tokens as OpenAI reported them, or, for a call abandoned
        before OpenAI reported them, as estimated from what it sent."""
        cache_read = max(0, min(input_tokens, cache_read or 0))
        cache_write = max(0, min(input_tokens - cache_read, cache_write or 0))
        self.settle_usage(receipt, model, {
            "input": input_tokens - cache_read - cache_write, "input_cached": cache_read,
            "input_cache_write": cache_write, "output": output_tokens,
        }, tokens=(input_tokens, output_tokens, cache_read, cache_write),
            billing="text-estimate" if estimated else None)

    def settle_transcription(self, receipt: int, model: str, quantities: dict | list[dict], *,
                             estimated: bool) -> None:
        """Record a transcription. Without OpenAI's report it is its measured audio duration."""
        self.settle_usage(receipt, model, quantities,
                          billing="transcription-estimate" if estimated else "transcription")

    def settle_speech(self, receipt: int, model: str, quantities: dict | list[dict], *,
                      estimated: bool) -> None:
        """Record a spoken segment. Without OpenAI's report it is estimated from its audio."""
        self.settle_usage(receipt, model, quantities,
                          billing="speech-estimate" if estimated else "speech")

    # `created` is a UTC ISO timestamp, so a UTC day or month is a range of strings that the
    # index on it can serve.
    @staticmethod
    def _day(now: datetime) -> tuple[str, str]:
        return now.strftime("%Y-%m-%d"), (now + timedelta(days=1)).strftime("%Y-%m-%d")

    @staticmethod
    def _month(now: datetime) -> tuple[str, str]:
        following = (now.replace(day=1) + timedelta(days=32)).replace(day=1)
        return now.strftime("%Y-%m"), following.strftime("%Y-%m")

    @staticmethod
    def _total(db: sqlite3.Connection, start: str, end: str) -> int:
        return db.execute(
            "SELECT COALESCE(SUM(micro_usd), 0) FROM usage WHERE created >= ? AND created < ?",
            (start, end),
        ).fetchone()[0]
