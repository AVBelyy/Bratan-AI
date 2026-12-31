"""A search of the log for reason=no_money finds the provider whose credits are gone, whichever it
is: each has its own way to say so, over HTTP or on a WebSocket."""

import asyncio
import json
from contextlib import suppress
from datetime import UTC, datetime
from unittest.mock import patch
from urllib.parse import urlsplit

import pytest
import requests
from bratan_ai import reminders
from bratan_ai.errors import AppError
from bratan_ai.google_answer import GoogleAnswers
from bratan_ai.google_maps import GoogleMaps
from bratan_ai.provider import OpenAIProvider
from bratan_ai.speech import transcribe
from bratan_ai.speech_providers import ElevenTranscriber
from bratan_ai.streaming import LiveTranscriber
from bratan_ai.typesafe import Jev
from bratan_ai.units import Units
from test_any_fallback import home
from test_speech_providers import greeting, http_error
from test_streaming import Socket
from test_voice import uploaded

OPENAI = {"error": {"type": "insufficient_quota", "code": "credit_balance_exhausted"}}
GOOGLE = {"error": {"code": 403, "status": "PERMISSION_DENIED",
                    "details": [{"reason": "BILLING_DISABLED", "domain": "googleapis.com"}]}}
MISTRAL = {"type": "billing_wallet_depleted", "message": "Out of credits.", "code": "2308"}
OVER_HTTP = {"api.openai.com": (429, OPENAI), "api.typesafe.ai": (402, {"detail": "Top up."}),
             "aiplatform.googleapis.com": (403, GOOGLE), "mapstools.googleapis.com": (403, GOOGLE)}
OPENAI_HTTP = "status=429 code=credit_balance_exhausted"
GOOGLE_HTTP = "status=403 code=BILLING_DISABLED"


async def connect(url, **options):
    """What each provider does with a WebSocket."""
    host = urlsplit(url).hostname
    if "inworld" in host:
        raise http_error(402, b'{"error": {"code": "insufficient_credits"}}')
    if "mistral" in host:
        raise http_error(402, json.dumps(MISTRAL).encode())
    if "elevenlabs" in host:
        return greeting({"message_type": "quota_exceeded", "error": "You have used it up."})
    return Socket(lambda event: [] if "session" in event else [{"type": "error", **OPENAI}])


async def think(app):
    async for _ in OpenAIProvider(app.store).stream([], definitions=[]):
        pass


def search(app):
    return OpenAIProvider(app.store).search_web("News")


def renew(app):
    return OpenAIProvider(app.store).renew_cache({"model": "gpt-6-luna", "input": []})


def upload(app):
    return transcribe(app.store, "fixture", bytes(32_000), 16_000)


async def hear(app):
    live = LiveTranscriber(app.store, "fixture", lambda event, **fields: None)
    await live.open()
    with suppress(AppError):
        await live.commit()
    await live.close()


async def eleven(app):
    stt = ElevenTranscriber(app.store, "fixture", lambda event, **fields: None,
                            model="scribe_v3_live", tariff=220_000)
    await stt.open()
    await stt.close()


def say(provider):
    def said(app):
        app.store.save_settings(tts_provider=provider)
        return reminders.synthesize(app, "The oven is on.")
    return said


def ask_google(app):
    return GoogleAnswers(app.store).begin("Who won?", now=datetime.now(UTC), units=Units("°C"))


async def look_up(app):
    GoogleMaps(app.store)._post("searchText", {}, "Maps Grounding Essentials")


def choose(app):
    return Jev(app.store).ask({"message": "Lights off"}, {})


CALLS = {
    "openai component=llm model=gpt-6-luna": (think, OPENAI_HTTP),
    "openai component=web_search model=gpt-6-luna": (search, OPENAI_HTTP),
    "openai component=prompt_cache model=gpt-6-luna": (renew, OPENAI_HTTP),
    "openai component=stt model=gpt-transcribe": (upload, OPENAI_HTTP),
    "openai component=stt model=gpt-live-transcribe": (hear, "code=credit_balance_exhausted"),
    "openai component=tts model=gpt-realtime-2.1-mini": (
        say("openai"), "code=credit_balance_exhausted"),
    "elevenlabs component=stt model=scribe_v3_live": (eleven, "code=quota_exceeded"),
    "inworld component=tts model=inworld-tts-2": (
        say("inworld"), "status=402 code=insufficient_credits"),
    "mistral component=tts model=voxtral-mini-tts-3-1": (
        say("mistral"), "status=402 code=billing_wallet_depleted"),
    "gemini component=google_answer model=gemini-3.8-flash": (ask_google, GOOGLE_HTTP),
    "google_maps component=maps": (look_up, GOOGLE_HTTP),
    "typesafe component=selection model=jev-1.16.0": (choose, "status=402"),
}


@pytest.mark.parametrize("provider", CALLS)
def test_whoever_has_no_money_is_found_by_one_search_of_the_log(
        tmp_path, monkeypatch, caplog, provider):
    call, said = CALLS[provider]
    app = home(tmp_path, "openai", "none", False)
    for name in ("gemini", "typesafe"):
        app.store.replace_speech_key(name, f"fixture-{name}-" + "k" * 32)
    app.store.replace_maps_key("fixture-maps-" + "k" * 32)
    monkeypatch.setattr(requests.Session, "send", lambda session, request, **options: uploaded(
        *OVER_HTTP[urlsplit(request.url).hostname]))

    async def scenario():
        with suppress(AppError):
            await call(app)

    with (patch("bratan_ai.speech.connect", connect), patch("bratan_ai.streaming.connect", connect),
          patch("bratan_ai.speech_providers.connect", connect)):
        asyncio.run(scenario())
    assert [record.getMessage() for record in caplog.records
            if "event=failed" in record.getMessage()
            ] == [f"provider event=failed provider={provider} reason=no_money {said}"]
