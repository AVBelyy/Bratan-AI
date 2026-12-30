"""The routes behind Settings and Usage: settings, OpenAI keys, prices and spending."""

import asyncio
import re

from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from .costs import CostsError, check_key
from .errors import AppError
from .external_costs import MODEL_IN_USE, RATE_SOURCES
from .google_answer import check_access
from .model_registry import EXTERNAL, PROVIDERS, ROUTES, model_registry
from .prompt_cache import estimate
from .rates import METERS
from .runtime import Runtime, json_body, runtime
from .settings import CHECKED, EFFORTS, SETTINGS, Setting, bounds
from .speech import check_voice
from .speech_providers import ADAPTERS, home_languages
from .store import NO_KEY
from .streaming import check_languages

LANGUAGE_CODE = re.compile(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})*")
# The Web search location form: saving any of these resolves the location again.
SEARCH_LOCATION = frozenset(f"web_search_{field}" for field in (
    "location", "city", "region", "country", "landmark",
    "home_landmark", "home_city", "home_region",
))
[GOOGLE] = ROUTES["google_answer"]["adapters"]  # Writes the replies of the google_answer tool.
# Who selects the prompt's parts, and the settings that decide whether it answers, besides its key.
SELECTION = ROUTES["selection"]
[(SELECTOR, ITS)] = SELECTION["adapters"].items()
SELECTED_BY = (SELECTION["selector"], ITS["model"], *MODEL_IN_USE[SELECTOR])


def resume_selection(app: Runtime) -> None:
    """Ask it again after a change that may cure what paused it."""
    app.speech_health.clear(SELECTOR)
    if jev := getattr(app.provider, "jev", None):  # Not in the demo.
        jev.resume()


async def overview(request: Request) -> Response:
    app = runtime(request)
    current = app.store.settings()
    location = app.home.search_location.cached(app.store)
    clips = app.satellites.clips
    # A month of clips is thousands of files: a voice conversation does not wait for the list.
    kept_clips = await asyncio.to_thread(clips.count) if clips else 0
    return JSONResponse({
        "demo": app.demo, "model": current["model"],
        "efforts": EFFORTS, "settings": current, "limits": bounds(),
        "model_registry": model_registry(),
        "web_search_location": location.preview() if location else None,
        "has_key": app.store.has_key(),
        "has_maps_key": app.store.has_maps_key(),
        "maps_usage": app.store.maps_usage(),
        "speech_keys": {provider: app.store.has_speech_key(provider)
                        for provider in app.store.speech_vaults},
        "speech_health": app.speech_health.view(),
        "call_failures": app.call_failures.view(),
        "usage": app.store.usage(),
        "costs": costs_view(app),
        "cache_savings": await asyncio.to_thread(estimate, app.store),
        "wake_clips": kept_clips,
    })


def providers_in_use(component, values) -> list[str]:
    """Who serves a route with these settings: its provider, then its fallback."""
    route = ROUTES[component]
    if route["selector"] is None:
        return list(route["adapters"])
    return [values[part["selector"]] for part in (route, route.get("fallback")) if part]


def speech_changes(prior, proposed):
    """The external speech adapters that the proposed settings put to use or change, flags aside."""
    for (provider, component), adapter in EXTERNAL.items():
        if component not in ADAPTERS or provider not in providers_in_use(component, proposed):
            continue
        keys = [key for key in (adapter["model"], *adapter.get("fields", []))
                if SETTINGS[key].kind != "flag"]
        if (provider not in providers_in_use(component, prior)
                or any(proposed[key] != prior[key] for key in keys)):
            yield provider, component, adapter


async def check_speech_routes(app: Runtime, prior: dict, changed: dict) -> None:
    """A newly chosen external provider, also a fallback, and a new model or voice of one in use
    must have a key and a tariff and be accepted by the provider: otherwise every call would do
    without it. A change of the billing plan alone is not checked: tariffs are entered for the plan
    in use."""
    proposed = {**prior, **changed}
    for provider, component, adapter in speech_changes(prior, proposed):
        if not app.store.has_speech_key(provider):
            raise AppError(f"Add the {provider} API key before selecting this provider.")
        model, plan = proposed[adapter["model"]], PROVIDERS[provider].get("plan")
        if (adapter.get("rate") not in changed and not app.store.awaits_price(provider)
                and app.store.speech_tariff(provider, component, model,
                                            plan=proposed[plan] if plan else None) is None):
            raise AppError(f"Set a tariff for {model} in this card before selecting it.")
        # Nothing is synthesized or transcribed, so the check costs nothing.
        if reason := await ADAPTERS[component][provider](app, proposed).check():
            raise AppError(f"{PROVIDERS[provider]['label']} refused these settings: {reason}")


async def check_google(app: Runtime, model: str, *, key: str | None = None) -> None:
    """Google must offer the model to the key: every answer would fail otherwise, and the search
    would go to OpenAI. Without a key there is nothing to ask yet."""
    if key or app.store.has_speech_key(GOOGLE):
        await asyncio.to_thread(check_access, key or app.store.speech_key(GOOGLE), model)


async def check_selection(app: Runtime, prior: dict, proposed: dict) -> None:
    """Once chosen, and with a new model or address, the provider must take the key and answer."""
    if proposed[SELECTION["selector"]] != SELECTOR or all(
            proposed[name] == prior[name] for name in SELECTED_BY):
        return
    if not app.store.has_speech_key(SELECTOR):
        raise AppError(f"Add the {PROVIDERS[SELECTOR]['label']} API key before selecting this "
                       "provider.")
    await app.provider.jev.check(proposed, app.store.speech_key(SELECTOR))


def costs_view(app: Runtime) -> dict:
    """Where prices come from: whether an Admin key reads them, when, and the prices."""
    return {"admin_key": app.store.has_admin_key(), **app.store.prices()}


async def spending_history(request: Request) -> Response:
    app = runtime(request)
    return JSONResponse(app.store.spending_history())


def language_codes(value) -> list[str]:
    """The household's languages from the Voice settings: lowercase codes, in the given order."""
    message = SETTINGS["languages"].message
    if not isinstance(value, str) or len(value) > 200:
        raise AppError(message)
    codes = list(dict.fromkeys(code.lower() for code in re.split(r"[\s,;]+", value) if code))
    if len(codes) > 10 or not all(LANGUAGE_CODE.fullmatch(code) for code in codes):
        raise AppError(message)
    return codes


def stop_word_list(value) -> list[str]:
    """Stop words from the Voice settings, without repeats; each may have several words."""
    message = SETTINGS["stop_words"].message
    if not isinstance(value, str) or len(value) > 500:
        raise AppError(message)
    words = {}
    for item in value.split(","):
        word = " ".join(item.split())
        if word:
            words.setdefault(word.casefold(), word)
    if len(words) > 10 or any(len(word) > 40 or not re.search(r"\w", word)
                              for word in words.values()):
        raise AppError(message)
    return list(words.values())


async def settings(request: Request) -> Response:
    app = runtime(request)
    body = await json_body(request, maximum=64_000)
    prior = app.store.settings()
    changed = {name: SETTINGS[name].check(body[name]) for name in CHECKED & body.keys()}

    update_location = bool(SEARCH_LOCATION & changed.keys())
    if update_location:
        if "web_search_country" in changed:
            country = changed["web_search_country"].upper()
            if country and not re.fullmatch(r"[A-Z]{2}", country):
                raise AppError(SETTINGS["web_search_country"].message)
            changed["web_search_country"] = country
        proposed = {**prior, **changed}
        if (proposed["web_search_location"] == "manual"
                and not (proposed["web_search_city"] or proposed["web_search_landmark"])):
            raise AppError("Enter a city or a public landmark for manual web search location.")

    if "languages" in body:
        languages = language_codes(body["languages"])
        if languages and languages != prior["languages"] and not app.demo:
            # An unsupported code would make every transcription fail, so OpenAI checks them.
            if reason := await check_languages(app.store.require_key(), languages):
                raise AppError(f"OpenAI speech recognition cannot use these languages: {reason}")
        changed["languages"] = ",".join(languages)
    if "stop_words" in body:
        changed["stop_words"] = ",".join(stop_word_list(body["stop_words"]))

    if "text_prompt" in body:
        prompt = body["text_prompt"]
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 6000:
            raise AppError(SETTINGS["text_prompt"].message)
        changed["text_prompt"] = prompt

    if "reply_voice" in body or "tts_model" in changed:
        reply_voice = body.get("reply_voice", prior["reply_voice"])
        if (not isinstance(reply_voice, str)
                or not re.fullmatch(r"[\w.-]{1,64}", reply_voice.strip())):
            raise AppError(SETTINGS["reply_voice"].message)
        reply_voice = reply_voice.strip().lower()
        tts_model = changed.get("tts_model", prior["tts_model"])
        if (reply_voice, tts_model) != (prior["reply_voice"], prior["tts_model"]) and not app.demo:
            if key := app.store.api_key():
                if reason := await check_voice(key, reply_voice, model=tts_model):
                    raise AppError(f"OpenAI cannot speak replies with {tts_model} and voice "
                                   f"“{reply_voice}”: {reason}")
            elif reply_voice != prior["reply_voice"]:
                raise AppError(NO_KEY)
            changed.update(reply_voice=reply_voice, tts_model=tts_model)
        else:
            if "reply_voice" in body:
                changed["reply_voice"] = reply_voice
    if not app.demo:
        await check_speech_routes(app, prior, changed)
    google_model = changed.get("google_answer_model", prior["google_answer_model"])
    if not app.demo and google_model != prior["google_answer_model"]:
        await check_google(app, google_model)
    if not app.demo:
        await check_selection(app, prior, {**prior, **changed})
    if "model" in changed and changed["model"] != prior["model"]:
        changed["maps_llm_verified"] = 0
    app.store.save_settings(**changed)
    current = app.store.settings()
    renewed = {provider for provider, *_ in speech_changes(prior, current)}
    for component in ADAPTERS:
        if (serving := providers_in_use(component, current)) != providers_in_use(component, prior):
            renewed.update(serving)
    for provider, facts in PROVIDERS.items():
        plan = facts.get("plan")  # Its tariffs belong to one.
        if provider in renewed or plan and current[plan] != prior[plan]:
            app.speech_health.clear(provider)  # Calls try it again with its new settings or place.
    if any(current[name] != prior[name] for name in SELECTED_BY):
        resume_selection(app)
    # Old clients can still edit tariffs; record them against the selected model only.
    for (provider, component), adapter in EXTERNAL.items():
        if adapter.get("rate") in changed:
            app.store.manual_price(provider, component, current[adapter["model"]],
                                   changed[adapter["rate"]])
    app.home.use_units(current)
    if update_location:
        await app.home.search_location.resolve(app.store)
    for (provider, _), adapter in EXTERNAL.items():
        if provider in MODEL_IN_USE and not app.demo and any(
                current[name] != prior[name]
                for name in (adapter["model"], *MODEL_IN_USE[provider])):
            await app.costs.refresh_provider(provider)
    return await overview(request)


async def api_key(request: Request) -> Response:
    app = runtime(request)
    if app.demo:
        raise AppError("The demo uses a fixture model and does not accept credentials.", 403)
    body = await json_body(request)
    if body.get("clear") is True:
        app.store.clear_key()
    elif isinstance(key := body.get("key"), str):
        app.store.replace_key(key.strip())
    else:
        raise AppError("Enter an OpenAI API key.")
    return JSONResponse({"has_key": bool(app.store.api_key())})


async def speech_key(request: Request) -> Response:
    app = runtime(request)
    if app.demo:
        raise AppError("The demo does not accept credentials.", 403)
    provider = request.path_params["provider"]
    if provider not in app.store.speech_vaults:
        raise AppError("Unknown speech provider.", 404)
    body = await json_body(request)
    if body.get("clear") is True:
        app.store.clear_speech_key(provider)
    elif isinstance(key := body.get("key"), str):
        key = key.strip()
        app.store.speech_vaults[provider].check(key)
        if provider == GOOGLE:
            await check_google(app, app.store.settings()["google_answer_model"], key=key)
        elif provider == SELECTOR:
            await app.provider.jev.check(app.store.settings(), key)
        app.store.replace_speech_key(provider, key)
        await app.costs.refresh_provider(provider)
    else:
        raise AppError("Enter an API key.")
    app.speech_health.clear(provider)
    if provider == SELECTOR:
        resume_selection(app)
    return JSONResponse({"has_key": app.store.has_speech_key(provider)})


async def speech_voices(request: Request) -> Response:
    """The voices a provider's saved key may use, by name. Those that speak the home's languages
    come first."""
    app = runtime(request)
    provider = request.path_params["provider"]
    adapter = ADAPTERS["tts"].get(provider)
    if not hasattr(adapter, "voices"):
        raise AppError("This provider has no voice list.", 404)
    if app.demo or not app.store.has_speech_key(provider):
        return JSONResponse({"values": []})
    settings = app.store.settings()
    home = list(home_languages(settings["languages"]))

    def order(voice):
        spoken = [re.split("[-_]", code)[0].lower() for code in voice["languages"]]
        nearest = min((home.index(code) for code in spoken if code in home), default=len(home))
        return nearest, spoken, voice["name"].casefold()

    voices = await asyncio.to_thread(adapter(app, settings).voices)
    return JSONResponse({"values": [
        {"id": voice["id"], "label": " · ".join(filter(None, (voice["name"],
                                                              ", ".join(voice["languages"]))))}
        for voice in sorted(voices, key=order)]})


async def maps_key(request: Request) -> Response:
    app = runtime(request)
    if app.demo:
        raise AppError("The demo does not accept credentials.", 403)
    body = await json_body(request)
    if body.get("clear") is True:
        app.store.clear_maps_key()
    elif isinstance(key := body.get("key"), str):
        app.store.replace_maps_key(key.strip())
        await app.costs.refresh_provider(GOOGLE)  # This key reads Google's prices.
    else:
        raise AppError("Enter a Google Maps API key.")
    return JSONResponse({"has_key": app.store.has_maps_key()})


async def admin_key(request: Request) -> Response:
    """Save or remove the Admin key that reads OpenAI's prices. A key is saved only once it has
    read the organization's charges."""
    app = runtime(request)
    if app.demo:
        raise AppError("The demo uses a fixture model and does not accept credentials.", 403)
    body = await json_body(request)
    if body.get("clear") is True:
        app.store.clear_admin_key()
    elif isinstance(key := body.get("key"), str):
        key = key.strip()
        app.store.admin_vault.check(key)
        try:
            await asyncio.to_thread(check_key, key)
        except CostsError as error:
            raise AppError(str(error), 400) from error
        except (OSError, ValueError) as error:
            raise AppError("OpenAI's Costs API could not be reached. Try again.", 502) from error
        app.store.replace_admin_key(key)
        await app.costs.refresh()
    else:
        raise AppError("Enter an OpenAI Admin key.")
    return JSONResponse(costs_view(app))


async def provider_prices(request: Request) -> Response:
    """Manual model tariffs and explicit refresh of supported automatic sources."""
    app = runtime(request)
    provider = request.path_params["provider"]
    body = await json_body(request)
    if body.get("refresh") is True:
        if provider not in ("openai", *RATE_SOURCES) or app.costs is None:
            raise AppError("This provider has no automatic price source.")
        await app.costs.refresh_provider(provider)
    else:
        component = body.get("component")
        if not isinstance(component, str) or (provider, component) not in EXTERNAL:
            raise AppError("Unknown provider meter.")
        adapter, label = EXTERNAL[provider, component], PROVIDERS[provider]["label"]
        if (kind := body.get("kind", adapter["meters"][0])) not in adapter["meters"]:
            raise AppError("Unknown provider meter.")
        model = SETTINGS[adapter["model"]].check(body.get("model"))
        rate = Setting("rate", 0, f"Enter the {label} USD per {METERS[kind][1]}.",
                       0, 10_000_000_000)
        amount = None if body.get("clear") is True else rate.check(body.get("amount"))
        if amount is None and provider not in RATE_SOURCES:
            raise AppError(f"{label} needs an explicit model tariff.")
        current = app.store.settings()
        in_use = (provider in providers_in_use(component, current)
                  and current[adapter["model"]] == model)
        automatic = {row["kind"] for row in app.store.rate_rows(
            provider, component, model, manual=False)}
        if amount is None and in_use and kind not in automatic:
            raise AppError(f"There is no automatic rate for {model} yet: keep this tariff.")
        app.store.manual_price(provider, component, model, amount, kind)
        app.speech_health.clear(provider)
    return JSONResponse(costs_view(app))
