"""The routes behind Settings and Usage: settings, OpenAI keys, prices and spending."""

import asyncio
import re

from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from .costs import CostsError, check_key
from .errors import AppError
from .model_registry import PROVIDERS, ROUTES, model_registry
from .rates import SPEECH_METERS
from .runtime import Runtime, json_body, runtime
from .settings import CHECKED, EFFORTS, SETTINGS, bounds
from .speech import check_voice
from .speech_providers import check_eleven, check_inworld, inworld_voices
from .store import NO_KEY
from .streaming import check_languages

LANGUAGE_CODE = re.compile(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})*")
# The Web search location form: saving any of these resolves the location again.
SEARCH_LOCATION = frozenset(f"web_search_{field}" for field in (
    "location", "city", "region", "country", "landmark",
    "home_landmark", "home_city", "home_region",
))
# Tariff settings older dashboards still send with the model they price.
LEGACY_RATES = {"elevenlabs": "eleven_stt_rate", "inworld": "inworld_tts_rate"}
# Each external speech adapter's check of its key, model and voice. Nothing is synthesized or
# transcribed, so it costs nothing.
SPEECH_CHECKS = {
    "elevenlabs": lambda key, values: check_eleven(key, values["eleven_stt_model"]),
    "inworld": lambda key, values: check_inworld(key, values["inworld_tts_model"],
                                                 values["inworld_voice"]),
}


async def overview(request: Request) -> Response:
    app = runtime(request)
    current = app.store.settings()
    location = app.home.search_location.cached(app.store)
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
        "wake_clips": app.satellites.clips.count() if app.satellites.clips else 0,
    })


def speech_routes(values) -> dict:
    """Each route's selected external speech adapter: (provider, the setting IDs its check
    covers: the selector, the model and its other values, flags aside)."""
    selected = {}
    for component, route in ROUTES.items():
        provider = values.get(route["selector"]) if route["selector"] else None
        if provider in SPEECH_CHECKS:
            adapter = route["adapters"][provider]
            selected[component] = provider, {
                key for key in (route["selector"], adapter["model"], *adapter.get("fields", []))
                if SETTINGS[key].kind != "flag"}
    return selected


async def check_speech_routes(app: Runtime, prior: dict, changed: dict) -> None:
    """A newly chosen ElevenLabs or Inworld model, or Inworld voice, must have a tariff and be
    accepted by the provider: otherwise every call would go to the fallback. A change of the
    Inworld plan alone is not checked: tariffs are entered for the plan in use."""
    proposed = {**prior, **changed}
    for component, (provider, keys) in speech_routes(proposed).items():
        if all(proposed[key] == prior[key] for key in keys):
            continue
        model = proposed[ROUTES[component]["adapters"][provider]["model"]]
        plan = proposed["inworld_plan"] if provider == "inworld" else None
        if (LEGACY_RATES[provider] not in changed
                and app.store.speech_tariff(provider, component, model, plan=plan) is None):
            raise AppError(f"Set a tariff for {model} in this card before selecting it.")
        if reason := await SPEECH_CHECKS[provider](app.store.speech_key(provider), proposed):
            raise AppError(f"{PROVIDERS[provider]['label']} refused these settings: {reason}")


def costs_view(app: Runtime) -> dict:
    """Where prices come from: whether an Admin key reads them, when, and the prices."""
    return {"admin_key": app.store.has_admin_key(), **app.store.prices()}


async def spending_history(request: Request) -> Response:
    app = runtime(request)
    return JSONResponse({**app.store.spending_history(), "costs": costs_view(app)})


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
        for route in ROUTES.values():
            field = route["selector"]
            provider = changed.get(field)
            if (provider and provider != "openai" and provider != prior[field]
                    and not app.store.has_speech_key(provider)):
                raise AppError(f"Add the {provider} API key before selecting this provider.")
    if not app.demo:
        await check_speech_routes(app, prior, changed)
    if "model" in changed and changed["model"] != prior["model"]:
        changed["maps_llm_verified"] = 0
    app.store.save_settings(**changed)
    for provider, keys in speech_routes({**prior, **changed}).values():
        if provider == "inworld":
            keys = {*keys, "inworld_plan"}  # Its tariffs belong to a plan.
        if any(changed.get(key, prior[key]) != prior[key] for key in keys):
            app.speech_health.clear(provider)  # The settings it refused have changed.
    # Old clients can still edit tariffs; record them against the selected model only.
    current = app.store.settings()
    for provider, component, model_key in (
        ("elevenlabs", "stt", "eleven_stt_model"), ("inworld", "tts", "inworld_tts_model"),
    ):
        if LEGACY_RATES[provider] in changed:
            app.store.manual_price(provider, component, current[model_key],
                                   changed[LEGACY_RATES[provider]])
    if update_location:
        await app.home.search_location.resolve(app.store)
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
        app.store.replace_speech_key(provider, key.strip())
    else:
        raise AppError("Enter an API key.")
    app.speech_health.clear(provider)
    return JSONResponse({"has_key": app.store.has_speech_key(provider)})


async def speech_voices(request: Request) -> Response:
    """The voices the saved Inworld key may use, as suggestions for the voice field."""
    app = runtime(request)
    if request.path_params["provider"] != "inworld":
        raise AppError("This provider has no voice list.", 404)
    if app.demo or not app.store.has_speech_key("inworld"):
        return JSONResponse({"values": []})
    voices = await asyncio.to_thread(inworld_voices, app.store.speech_key("inworld"))
    return JSONResponse({"values": [
        {"id": voice["id"], "label": " · ".join(filter(None, (voice["name"],
                                                              ", ".join(voice["languages"]))))}
        for voice in voices]})


async def maps_key(request: Request) -> Response:
    app = runtime(request)
    if app.demo:
        raise AppError("The demo does not accept credentials.", 403)
    body = await json_body(request)
    if body.get("clear") is True:
        app.store.clear_maps_key()
    elif isinstance(key := body.get("key"), str):
        app.store.replace_maps_key(key.strip())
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
        if provider not in ("openai", "elevenlabs") or app.costs is None:
            raise AppError("This provider has no automatic price source.")
        await app.costs.refresh_provider(provider)
    else:
        component = body.get("component")
        if not isinstance(component, str) or (provider, component) not in SPEECH_METERS:
            raise AppError("Unknown provider meter.")
        model = SETTINGS["eleven_stt_model"].check(body.get("model"))
        rate_key = "eleven_stt_rate" if provider == "elevenlabs" else "inworld_tts_rate"
        amount = None if body.get("clear") is True else SETTINGS[rate_key].check(body.get("amount"))
        if amount is None and provider == "inworld":
            raise AppError("Inworld needs an explicit model tariff.")
        current = app.store.settings()
        in_use = (current[ROUTES[component]["selector"]] == provider
                  and current[ROUTES[component]["adapters"][provider]["model"]] == model)
        sources = {row["source"] for row in app.store.rate_rows(provider, component, model)}
        if amount is None and in_use and sources == {"manual"}:
            raise AppError(f"There is no automatic rate for {model} yet: keep this tariff.")
        app.store.manual_price(provider, component, model, amount)
        app.speech_health.clear(provider)
    return JSONResponse(costs_view(app))
