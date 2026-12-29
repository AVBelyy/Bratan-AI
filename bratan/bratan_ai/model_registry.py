"""Installed inference adapters and their dashboard configuration schema.

The settings keys are stable storage IDs (including those from older installations). The UI
does not know these IDs or provider-specific form layouts: it renders this registry. An adapter
owns its parameters, and a route selects a supported adapter, not an arbitrary executable URL.

Another speech provider is a row in PROVIDERS and ROUTES here, its settings in settings.py and its
adapter in speech_providers.py. The calls, reminders, prices and Settings know none by name.
Gemini writes the replies of one tool (google_answer.py).
"""

from .external_costs import RATE_SOURCES
from .rates import METERS
from .settings import SETTINGS

# key: what Settings calls an external provider's own API key. plan: the setting that holds the
# billing plan its tariffs belong to.
PROVIDERS = {
    "openai": {"label": "OpenAI"},
    "elevenlabs": {"label": "ElevenLabs", "key": "an ElevenLabs API key",
                   "use": "Streaming speech recognition (STT)."},
    "inworld": {"label": "Inworld", "key": "an Inworld API key",
                "use": "Streaming reply speech (TTS).",
                "plan": "inworld_plan", "pricing_url": "https://inworld.ai/pricing"},
    "mistral": {"label": "Mistral", "key": "a Mistral API key",
                "use": "Streaming reply speech (TTS).",
                "pricing_url": "https://mistral.ai/pricing"},
    "gemini": {"label": "Google Gemini",
               "key": "a Google Cloud API key for the Agent Platform API",
               "use": "Replies from Google Search. Takes a Google Cloud API key for the Agent "
                      "Platform API."},
}


# component -> installed adapter -> stable setting IDs. Keep dormant adapter parameters when
# switching. OpenAI's STT upload is a separate, buffered fallback, not its streaming model.
# An external adapter names its meters, and the setting older dashboards still send its rate in.
ROUTES = {
    "stt": {
        "label": "Speech recognition (STT)", "selector": "stt_provider",
        "adapters": {
            "openai": {"model": "live_stt_model"},
            "elevenlabs": {"model": "eleven_stt_model", "meters": ["seconds"],
                           "rate": "eleven_stt_rate"},
        },
        "fallback": {
            "provider": "openai", "model": "upload_stt_model", "enabled": "stt_openai_fallback",
            "always_for": ["openai"], "note": "Transcribe buffered audio if live STT fails.",
        },
    },
    "llm": {
        "label": "Text LLM", "selector": None,
        "adapters": {
            "openai": {"model": "model",
                       "fields": ["effort", "max_output_tokens", "prompt_cache_minutes"]},
        },
    },
    "tts": {
        "label": "Reply speech (TTS)", "selector": "tts_provider",
        "adapters": {
            "openai": {"model": "tts_model", "fields": ["reply_voice"]},
            "inworld": {
                "model": "inworld_tts_model",
                "fields": ["inworld_voice", "inworld_native_streaming"],
                "meters": ["characters"], "rate": "inworld_tts_rate",
            },
            "mistral": {
                "model": "mistral_tts_model",
                "fields": ["mistral_voice", "mistral_expressiveness"],
                "meters": ["characters"],
            },
        },
        "fallback": {
            "provider": "openai", "model": "tts_model", "fields": ["reply_voice"],
            "enabled": "tts_openai_fallback",
            "note": "Use OpenAI before reply audio starts; local error notices also use it.",
            "hide_for": ["openai"],
        },
    },
    "web_search": {
        "label": "Web search", "selector": None,
        "adapters": {
            "openai": {"model": "web_search_model",
                       "fields": ["web_search_effort", "web_search_max_output_tokens"]},
        },
    },
    "google_answer": {
        "label": "Google answers", "selector": None,
        "note": "For the google_answer tool, which Prompt and tools turns on.",
        "adapters": {
            "gemini": {"model": "google_answer_model", "fields": ["google_answer_seconds"],
                       "meters": ["input", "output"]},
        },
    },
}

# (provider, component) -> its external adapter.
EXTERNAL = {(provider, component): adapter for component, route in ROUTES.items()
            for provider, adapter in route["adapters"].items() if "meters" in adapter}

FIELDS = {
    "effort": ("Reasoning effort", "Provider default lets the model choose."),
    "max_output_tokens": ("Reply limit (tokens)", "Includes reasoning tokens."),
    "reply_voice": ("Voice ID", "OpenAI voice name."),
    "inworld_voice": ("Voice ID", "Case-sensitive Inworld voice ID."),
    "inworld_native_streaming": (
        "Native sentence streaming",
        "TTS-2 / TTS-2 Flash detect sentence boundaries; other models use manual chunking.",
    ),
    "mistral_voice": ("Voice ID", "One of Mistral's voices, or one saved in your workspace."),
    "mistral_expressiveness": ("Expressiveness", "From 1 to 4: livelier, but less steady."),
    "web_search_effort": ("Reasoning effort", "Independent of the primary Text LLM."),
    "web_search_max_output_tokens": ("Output limit (tokens)", "Includes reasoning tokens."),
    "google_answer_seconds": (
        "Time limit (seconds)",
        "If Google has not begun to answer by then, Bratan says that search is unavailable.",
    ),
    "prompt_cache_minutes": ("Keep prompt cache", ""),  # The dashboard tells what each saves.
}


# Fields whose values the provider can list: the dashboard route that suggests them.
SUGGESTIONS = {"inworld_voice": "speech-voices/inworld",
               "mistral_voice": "speech-voices/mistral"}


def field(name: str) -> dict:
    setting = SETTINGS[name]
    label, help_text = FIELDS.get(name, ("Model ID", ""))
    return {"key": name, "label": label, "help": help_text, "kind": setting.kind,
            "choices": setting.choices, "min": setting.minimum, "max": setting.maximum,
            "step": setting.step, "suggest": SUGGESTIONS.get(name)}


def model_registry() -> dict:
    """Schema delivered to the browser, without secrets or installation-specific defaults."""
    def describe(adapter):
        return {**adapter, "fields": [field(name) for name in
                                     [adapter["model"], *adapter.get("fields", [])]]}
    return {
        "providers": {name: {
            **provider, "synced": name == "openai" or name in RATE_SOURCES,
            **({"plan": field(provider["plan"])} if "plan" in provider else {}),
        } for name, provider in PROVIDERS.items()},
        "meters": {name: {"amount": amount, "unit": unit}
                   for name, (amount, unit) in METERS.items()},
        "routes": {name: {
            **route, "adapters": {provider: describe(adapter)
                                 for provider, adapter in route["adapters"].items()},
            "fallback": describe(route["fallback"]) if "fallback" in route else None,
        } for name, route in ROUTES.items()},
    }
