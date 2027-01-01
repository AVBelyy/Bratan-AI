import asyncio
import json
import logging
import os
import sqlite3
import threading
import weakref
from contextlib import asynccontextmanager, closing, contextmanager, nullcontext, suppress
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .errors import AppError
from .model_registry import EXTERNAL, PROVIDERS
from .prompts import TEXT_PROMPT
from .rates import (
    METERS,
    READ_FROM_PROVIDER,
    SOURCE_ORDER,
    component_for,
    dated_alias,
    price_row,
    valid_rate,
)
from .schema import migrate
from .settings import DEFAULT_MODELS, SETTINGS
from .vault import Vault

LOGGER = logging.getLogger("uvicorn.error").getChild("store")
NO_KEY = "Add an OpenAI API key in Settings → Providers first."

# What a call holds toward the spending caps while it runs, and afterwards until OpenAI's price
# for what it used is known: one cent, or ten for a call that sends images. A hold is not a price:
# once the call is priced, its cost replaces the hold.
CALL_HOLD = 10_000
IMAGE_CALL_HOLD = 100_000
# The log may hold this much (40 MB) before a commit itself has to move it into the database.
LOG_PAGES = 10_000
BACKING_UP = Path("/tmp/backing-up")  # It is there while Home Assistant backs the app up.

# The category of a receipt, from how it was billed. Usage and each conversation's cost both
# total receipts by it, so the two agree.
CATEGORY = """CASE
    WHEN settled = 0 AND billing = 'voice-reserved' THEN 'live_reserved'
    WHEN settled = 0 AND billing = 'speech-reserved' THEN 'speech_reserved'
    WHEN settled = 0 AND billing = 'transcription-reserved' THEN 'transcription_reserved'
    WHEN settled = 0 AND billing = 'web-search' THEN 'web_search_reserved'
    WHEN settled = 0 AND billing = 'google-answer' THEN 'google_answer_reserved'
    WHEN settled = 0 AND billing = 'selection' THEN 'selection_reserved'
    WHEN settled = 0 THEN 'text_reserved'
    WHEN price_source IS NULL AND billing = 'web-search' THEN 'web_search_unpriced'
    WHEN price_source IS NULL AND billing = 'google-answer' THEN 'google_answer_unpriced'
    WHEN price_source IS NULL AND billing = 'selection' THEN 'selection_unpriced'
    WHEN price_source IS NULL THEN 'unpriced'
    WHEN billing = 'voice-estimate' THEN 'live_estimated'
    WHEN billing = 'speech' THEN 'speech_reported'
    WHEN billing = 'speech-estimate' THEN 'speech_estimated'
    WHEN billing = 'transcription' THEN 'transcription_reported'
    WHEN billing = 'transcription-estimate' THEN 'transcription_estimated'
    WHEN billing = 'text-estimate' THEN 'text_estimated'
    WHEN billing = 'web-search' THEN 'web_search_reported'
    WHEN billing = 'google-answer' THEN 'google_answer_reported'
    WHEN billing = 'selection' THEN 'selection_reported'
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


async def insist(write, *arguments, pause: float):
    """Do a write that the app's own work depends on. While the database fails, try it again."""
    while True:
        try:
            return write(*arguments)
        except AppError:
            await asyncio.sleep(pause)


def default_prompt(text: str) -> bool:
    """Whether a prompt is the default, which is never stored, so that it updates with Bratan."""
    return text.strip() == TEXT_PROMPT.strip()


class Store:
    def __init__(self, directory: Path):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = directory / "bratan.sqlite3"
        self.vault = Vault(directory)
        self.speech_vaults = {name: Vault(directory, name, prefix="", label=provider["key"])
                              for name, provider in PROVIDERS.items() if "key" in provider}
        self.maps_vault = Vault(directory, "google-maps", prefix="", label="a Google Maps API key")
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
        # connection keeps it open, so each short-lived connection below costs no file I/O. It
        # does so only once it has read something.
        keeper = sqlite3.connect(self.path, check_same_thread=False)
        keeper.execute("PRAGMA user_version").fetchone()
        self._keeper = keeper
        weakref.finalize(self, keeper.close)

    @contextmanager
    def connect(self):
        """A connection for one transaction. If the database fails, as on a full disk, that is an
        error to tell the user of like any other."""
        try:
            with closing(sqlite3.connect(self.path, timeout=2)) as db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA foreign_keys=ON")
                # In WAL mode NORMAL never corrupts the database; a power cut may lose the last
                # commits.
                db.execute("PRAGMA synchronous=NORMAL")
                db.execute(f"PRAGMA wal_autocheckpoint={LOG_PAGES}")
                with db:
                    yield db
        except sqlite3.IntegrityError:
            raise  # What was asked for conflicts with what is there.
        except sqlite3.Error as error:
            name = getattr(error, "sqlite_errorname", type(error).__name__)
            # A full disk explains itself. A query with a defect must be found.
            defect = name == "SQLITE_ERROR" or not isinstance(error, sqlite3.OperationalError)
            LOGGER.warning("database event=failed error=%s", name, exc_info=defect)
            failure = AppError("Bratan's database is not available. Try again in a moment.", 503)
            failure.in_log = True  # So no provider is blamed for it (diagnostics).
            raise failure from error

    def checkpoint(self) -> None:
        """Move the log into the database. This waits for the disk, as no commit should. If it
        happened between a backup's copies of the two, they would not fit together."""
        if BACKING_UP.exists():
            return
        with self.connect() as db:
            db.execute("PRAGMA wal_checkpoint").fetchone()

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
        with self.connect() as db:  # Whether this key may read the prices is not known yet.
            db.execute("DELETE FROM setting WHERE name=?", (f"price_sync.{provider}",))
        self._changed(f"{provider}_key", "setting")

    def clear_speech_key(self, provider: str) -> None:
        self.speech_vaults[provider].clear()
        self.pricing_failed(provider, "")  # Without a key no reading would clear an old error.
        self._changed(f"{provider}_key")

    def maps_key(self) -> str:
        return self._cached("maps_key", self.maps_vault.read)

    def has_maps_key(self) -> bool:
        return self.maps_vault.exists()

    def replace_maps_key(self, key: str) -> None:
        self.maps_vault.save(key)
        self._changed("maps_key")

    def clear_maps_key(self) -> None:
        self.maps_vault.clear()
        self._changed("maps_key")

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
            db.execute("DELETE FROM setting WHERE name IN ('costs_error', 'price_error.openai')")
        self._changed("setting", "admin_key")

    def _price_book(self) -> list[dict]:
        def load():
            with self.connect() as db:
                return [dict(row) for row in db.execute("SELECT * FROM model_price")]
        return self._cached("model_price", load)

    def plan(self, provider: str) -> str | None:
        """The billing plan in Settings that a provider's tariffs belong to, if it has plans."""
        setting = PROVIDERS.get(provider, {}).get("plan")
        return self.settings()[setting] if setting else None

    def rate_rows(self, provider: str, component: str, model: str, *, plan=None,
                  manual=True) -> list[dict]:
        """Select rates for the actual billing provider, component, model and account plan.
        Only OpenAI dated snapshots may share a price with their exact alias. manual=False
        leaves out those entered by hand."""
        if not model:
            return []
        if plan is None:
            plan = self.plan(provider)
        candidates = [
            row for row in self._price_book()
            if row["provider"] == provider and row["component"] in (component, "*")
            and (not row["scope"] or row["scope"] == plan)
            and (manual or row["source"] != "manual")
            and (row["model"] == model or (provider == "openai"
                 and dated_alias(row["model"]) == dated_alias(model)))
        ]
        # Never combine the prices of unrelated model variants, or mix different dated
        # snapshots. Use an exact model when present, otherwise the latest billed alias.
        if candidates and not any(row["model"] == model for row in candidates):
            billed = max(candidates, key=lambda row: row["observed"])["model"]
        else:
            billed = model
        by_kind = {}
        for row in sorted(candidates, key=lambda row: (
            SOURCE_ORDER.get(row["source"], READ_FROM_PROVIDER), row["component"] == "*",
            row["model"] != model,
        )):
            if row["model"] == billed:
                by_kind.setdefault(row["kind"], row)
        return list(by_kind.values())

    def quote(self, provider, component, model, quantities):
        """Return (micro-USD, immutable price evidence) for the first fully priced meter set."""
        rows = {row["kind"]: row for row in self.rate_rows(provider, component, model)}
        options = quantities if isinstance(quantities, list) else [quantities]
        for option in options:
            total, applied = 0.0, {}
            for kind, amount in option.items():
                if not amount:
                    continue
                kinds = price_kinds(kind) if provider == "openai" else [kind]
                row = next((rows[name] for name in kinds if name in rows), None)
                if row is None:
                    break
                total += amount * row["micro_usd"]
                applied[kind] = row
            else:
                return round(total), applied
        return (None, {}) if options else (0, {})

    def cost(self, model: str | None, quantities: dict | list[dict]) -> int | None:
        """Compatibility helper for OpenAI's model/tool quotes."""
        return self.quote("openai", "*", model, quantities)[0]

    def speech_tariff(self, provider, component, model, *, plan=None):
        """A snapshot selected once per call, including the exact unit rate and provenance."""
        [kind] = EXTERNAL[provider, component]["meters"]
        return next((dict(row) for row in self.rate_rows(provider, component, model, plan=plan)
                     if row["kind"] == kind), None)

    def save_provider_prices(self, provider, prices, synced=None, *, metadata=None):
        """Refresh only this source's rates. Existing settled receipts are immutable."""
        rows = list(prices)
        if any(row["provider"] != provider or not valid_rate(row["micro_usd"]) for row in rows):
            raise ValueError("Invalid provider prices.")
        with self.connect() as db:
            # A price that is read takes the place of one read from another source.
            db.executemany("""DELETE FROM model_price WHERE provider=:provider
                AND component=:component AND model=:model AND kind=:kind AND scope=:scope
                AND source NOT IN ('manual', 'legacy_configured') AND :source!='manual'""", rows)
            db.executemany("""INSERT OR REPLACE INTO model_price VALUES (
                :provider,:component,:model,:kind,:source,:scope,:micro_usd,:line_item,:observed
            )""", rows)
            if synced is not None:
                db.executemany("INSERT OR REPLACE INTO setting VALUES (?,?)", (
                    (f"price_sync.{provider}", synced), (f"price_error.{provider}", ""),
                    (f"price_metadata.{provider}", json.dumps(metadata or {})),
                ))
        self._changed("model_price", "setting")
        return self.reprice(provider)

    def manual_price(self, provider, component, model, amount=None, kind=None):
        """A manual override belongs to exactly one model and meter, by default the first of its
        adapter. None restores automatic."""
        kind = kind or EXTERNAL[provider, component]["meters"][0]
        scope = self.plan(provider) or ""
        if amount is not None:
            return self.save_provider_prices(provider, [price_row(
                provider, component, model, kind, "manual", amount / METERS[kind][0],
                datetime.now(UTC).isoformat(timespec="seconds"), scope=scope,
            )])
        with self.connect() as db:
            db.execute("""DELETE FROM model_price WHERE provider=? AND component=?
                AND model=? AND kind=? AND scope=? AND source='manual'""",
                       (provider, component, model, kind, scope))
        self._changed("model_price")

    def save_prices(self, prices: list[dict], synced: str) -> int:
        """Import the OpenAI Costs adapter's prices into the shared rate book."""
        # Keep the old table current for a possible source rollback.
        with self.connect() as db:
            db.executemany("INSERT OR REPLACE INTO price VALUES "
                           "(:model,:kind,:micro_usd,:line_item,:observed)", prices)
            db.executemany("INSERT OR REPLACE INTO setting VALUES (?, ?)",
                           (("costs_synced", synced), ("costs_error", "")))
        self._changed("setting")
        return self.save_provider_prices("openai", [
            {**row, "provider": "openai", "component": "*", "source": "openai_costs", "scope": ""}
            for row in prices
        ], synced)

    def costs_failed(self, message: str) -> None:
        self.save_settings(costs_error=message, **{"price_error.openai": message})

    def pricing_failed(self, provider, message):
        self.save_settings(**{f"price_error.{provider}": message})

    def awaits_price(self, provider) -> bool:
        """Whether receipts can wait for this provider's price: its key has let Bratan read it, so
        nobody has to enter one."""
        return f"price_sync.{provider}" in self._values()

    def metered(self, provider, model, kind, since) -> int:
        """How much of a meter the provider's receipts from then on add up to."""
        with self.connect() as db:
            return db.execute("""
                SELECT COALESCE(SUM(json_extract(quantities, '$[0].' || ?)), 0) FROM usage
                WHERE created>=? AND provider=? AND model=?
            """, (kind, since, provider, model)).fetchone()[0]

    def waiting(self, provider) -> list[sqlite3.Row]:
        """The provider's receipts that wait for a price."""
        with self.connect() as db:
            return db.execute("""
                SELECT id, model, component, quantities FROM usage
                WHERE settled=1 AND price_source IS NULL AND quantities IS NOT NULL
                AND provider=?
            """, (provider,)).fetchall()

    def waiting_models(self, provider) -> set[str]:
        """The models they are for. Some may no longer be in use."""
        return {row["model"] for row in self.waiting(provider)}

    def reprice(self, provider="openai") -> int:
        """Price only waiting receipts for this provider, not historic settled charges."""
        priced = []
        for row in self.waiting(provider):
            cost, snapshot = self.quote(provider, row["component"] or "*",
                                        row["model"], json.loads(row["quantities"]))
            if cost is not None:
                source = next(iter(snapshot.values()), {}).get("source", "no_usage")
                priced.append((cost, source, json.dumps(snapshot), row["id"]))
        with self.connect() as db:
            db.executemany("""UPDATE usage SET micro_usd=?, price_source=?, rate_snapshot=?
                WHERE id=? AND price_source IS NULL""", priced)
        return len(priced)

    def provider_prices(self) -> dict:
        """Price evidence and independent refresh status, with no credentials."""
        values = self._values()
        rows = self._price_book()
        return {provider: {
            "synced": values.get(f"price_sync.{provider}") or (
                values.get("costs_synced") if provider == "openai" else None),
            "error": values.get(f"price_error.{provider}") or (
                (values.get("costs_error") or None) if provider == "openai" else None),
            "metadata": json.loads(values.get(f"price_metadata.{provider}", "{}")),
            "awaited": self.awaits_price(provider),
            "prices": [row for row in rows if row["provider"] == provider],
        } for provider in PROVIDERS}

    def prices(self) -> dict:
        """Legacy OpenAI view plus the shared provider rate book."""
        providers = self.provider_prices()
        current = self.settings()
        rows = providers["openai"]["prices"]
        models = []
        for setting in DEFAULT_MODELS:
            model = current[setting]
            matches = self.rate_rows("openai", "*", model)
            models.append({"setting": setting, "model": model,
                           "billed_as": matches[0]["model"] if matches else None,
                           "prices": matches})
        with self.connect() as db:
            unpriced = db.execute(
                "SELECT COUNT(*) FROM usage WHERE settled=1 AND price_source IS NULL "
                "AND provider='openai'").fetchone()[0]
        return {"synced": providers["openai"]["synced"], "error": providers["openai"]["error"],
                "prices": rows, "models": models, "unpriced": unpriced, "providers": providers}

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

    def prompt_pauses(self, days: int, at_least: float) -> tuple[list[tuple], float, int]:
        """The pauses between the agent's requests of the last days that took at least so many
        seconds: each one's seconds, and whether the cached prompt was still the same after it, by
        its size. Then the days since the first of these requests, and that size now."""
        since = (datetime.now(UTC) - timedelta(days=days)).isoformat()
        requests = """WITH request AS (
            SELECT created, julianday(created) AS day,
                cache_read_tokens + cache_write_tokens AS tokens
            FROM usage WHERE created>=? AND component='llm' AND billing!='text-other'
                AND cache_read_tokens + cache_write_tokens > 0)"""
        with self.connect() as db:
            pauses = db.execute(f"""{requests} SELECT seconds, same FROM (
                SELECT (day - LAG(day) OVER earlier) * 86400 AS seconds,
                    tokens = LAG(tokens) OVER earlier AS same
                FROM request WINDOW earlier AS (ORDER BY created)
            ) WHERE seconds>=?""", (since, at_least)).fetchall()
            passed, tokens = db.execute(f"""{requests}
                SELECT julianday('now') - MIN(day),
                    (SELECT tokens FROM request ORDER BY created DESC LIMIT 1)
                FROM request""", (since,)).fetchone()
        return [(seconds, bool(same)) for seconds, same in pauses], passed or 0.0, tokens or 0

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
                SELECT created, micro_usd, input_tokens, output_tokens, {CATEGORY}, model,
                    provider, component, price_source FROM usage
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
            "receipts": [row[:6] for row in receipts],
            "metered_receipts": receipts,
        }

    def reserve(self, amount: int = CALL_HOLD, *, billing: str = "", provider="openai",
                model=None, component=None) -> int:
        """Hold an amount within the caps, charged to the current conversation (SPENDING)."""
        return self.reserve_together((amount, billing, provider, model, component))[0]

    def reserve_together(self, *holds: tuple) -> list[int]:
        """Reserve all the components of one API request or leave no outstanding hold."""
        now = datetime.now(UTC)
        caps = self._values()
        tab = SPENDING.get()
        # The tab's lock outlasts the commit, so assign() updates only receipts that exist.
        with tab.lock if tab else nullcontext(), self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            amount = sum(hold[0] for hold in holds)
            for name, (start, end) in (("daily", self._day(now)), ("monthly", self._month(now))):
                if self._total(db, start, end) + amount > SETTINGS[name].load(caps.get(name)):
                    raise AppError(f"The {name} spending cap was reached.", 429,
                                   code="spending_cap")
            receipts = []
            for hold, billing, *identity in holds:
                provider, model, component = identity or ("openai", None, None)
                receipt = db.execute(
                    "INSERT INTO usage (created, micro_usd, billing, thread_id, turn_id, "
                    "provider, model, component) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (now.isoformat(), hold, billing, tab and tab.thread_id, tab and tab.turn_id,
                     provider, model, component or component_for(billing)),
                ).lastrowid
                assert receipt is not None
                receipts.append(receipt)
            if tab and tab.waits():
                tab.waiting.extend(receipts)
        return receipts

    @staticmethod
    def _maps_month(now: datetime) -> str:
        """The start of Google's month, which gives its free requests at midnight Pacific time."""
        return now.astimezone(ZoneInfo("America/Los_Angeles")).replace(
            day=1, hour=0, minute=0, second=0, microsecond=0).astimezone(UTC).isoformat()

    def count_maps_call(self, sku: str) -> None:
        """Count a request to Google Maps. What it costs is not known here, so it has no price."""
        with self.connect() as db:
            db.execute("""INSERT INTO usage
                (created, micro_usd, settled, billing, provider, model, component, price_source)
                VALUES (?, 0, 1, 'google-maps', 'google_maps', ?, 'maps', 'no_price')""",
                       (datetime.now(UTC).isoformat(), sku))

    def maps_usage(self) -> dict:
        """How many requests of each SKU Google Maps got this month."""
        month = self._maps_month(datetime.now(UTC))
        with self.connect() as db:
            return dict(db.execute("""SELECT model, COUNT(*) FROM usage
                WHERE provider='google_maps' AND created>=? GROUP BY model""", (month,)))

    def grow_reservation(self, receipt: int, amount: int) -> None:
        """Increase an unsettled call's hold before sending more metered input.

        The existing receipt keeps its original thread, turn and accounting period.
        Check and update under one write transaction, including other active holds.
        """
        caps = self._values()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT created, micro_usd FROM usage WHERE id=? AND settled=0",
                               (receipt,)).fetchone()
            if prior is None:
                raise AppError("The spending reservation is no longer available.", 409)
            increase = amount - prior["micro_usd"]
            if increase <= 0:
                return
            created = datetime.fromisoformat(prior["created"])
            for name, (start, end) in (("daily", self._day(created)),
                                       ("monthly", self._month(created))):
                if self._total(db, start, end) + increase > SETTINGS[name].load(caps.get(name)):
                    raise AppError(f"The {name} spending cap was reached.", 429,
                                   code="spending_cap")
            db.execute("UPDATE usage SET micro_usd=? WHERE id=? AND settled=0", (amount, receipt))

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
        for thread_id, model, provider, amount in db.execute(f"""
            SELECT thread_id, model, provider, SUM(micro_usd) FROM usage
            WHERE thread_id IN ({",".join("?" * len(ids))})
                AND settled=1 AND price_source IS NOT NULL AND model IS NOT NULL
            GROUP BY thread_id, model, provider
        """, ids):
            name = f"{provider or 'unknown'}/{model}"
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
                     unpriced_hold: int | None = None, provider="openai",
                     component=None) -> int | None:
        """Settle normalized measurements with the correct provider's prices; returns the cost
        in micro-USD, or None when they have no price."""
        options = quantities if isinstance(quantities, list) else [quantities]
        options = [{kind: amount for kind, amount in option.items() if amount}
                   for option in options]
        input_tokens, output_tokens, cache_read, cache_write = tokens or (None, None, 0, 0)
        with self.connect() as db:
            prior = db.execute("SELECT billing,component FROM usage WHERE id=?",
                               (receipt,)).fetchone()
            if not prior:
                return None
            component = component or (component_for(billing) if billing else prior["component"])
            component = component or component_for(prior["billing"])
            # These remain what they were reserved for, even on an estimated token report.
            if prior["component"] in ("web_search", "prompt_cache"):
                component = prior["component"]
            cost, snapshot = self.quote(provider, component, model, options)
            source = next(iter(snapshot.values()), {}).get("source", "no_usage")
            db.execute("""
                UPDATE usage SET settled=1, model=?, quantities=?, billing=COALESCE(?, billing),
                    micro_usd=COALESCE(?, ?, micro_usd), price_source=?, provider=?, component=?,
                    rate_snapshot=?, input_tokens=COALESCE(?, input_tokens),
                    output_tokens=COALESCE(?, output_tokens),
                    cache_read_tokens=?, cache_write_tokens=?
                WHERE id=? AND settled=0
            """, (model, json.dumps(options), billing, cost, unpriced_hold,
                  None if cost is None else source, provider, component, json.dumps(snapshot),
                  input_tokens, output_tokens, cache_read, cache_write, receipt))
        return cost

    def settle_external(self, receipt: int, provider: str, model: str, quantity: dict,
                        cost: int | None, *, billing: str, snapshot=None) -> None:
        """Settle external speech at the snapshot selected when the request was dispatched, or at
        a price that has become known since."""
        component = component_for(billing)
        rates = {snapshot["kind"]: snapshot} if snapshot else {}
        if cost is None:
            cost, rates = self.quote(provider, component, model, quantity)
        source = next(iter(rates.values()), {}).get("source", "no_usage")
        with self.connect() as db:
            db.execute("""
                UPDATE usage SET settled=1, model=?, quantities=?, billing=?,
                    micro_usd=COALESCE(?,micro_usd), price_source=?, provider=?, component=?,
                    rate_snapshot=? WHERE id=? AND settled=0
            """, (model, json.dumps([quantity]), billing, cost, None if cost is None else source,
                  provider, component, json.dumps(rates) if rates else None, receipt))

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
                             estimated: bool) -> int | None:
        """Record a transcription. Without OpenAI's report it is its measured audio duration."""
        return self.settle_usage(receipt, model, quantities,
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
