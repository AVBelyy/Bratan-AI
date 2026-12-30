"""Every user setting: its default, how it is stored, and which values it accepts.

One table serves the Store (defaults and stored text), the settings API (validation) and the
dashboard (input bounds, sent with the status). The languages, stop words, system prompt and
reply voice are checked by the settings API itself, which may also ask OpenAI about them.
"""

import re
from dataclasses import dataclass
from decimal import Decimal

from .errors import AppError
from .prompts import TEXT_PROMPT
from .units import CELSIUS, FAHRENHEIT, SYSTEMS

EFFORTS = ("low", "medium", "high", "default")
PARTS_OF_DAY = ("morning", "afternoon", "evening", "night")
URGENCIES = ("quiet", "normal", "urgent")
AFTER_SPEAKER = ("quiet", "normal", "none")
DEFAULT_MODELS = {
    "model": "gpt-6-luna",
    "live_stt_model": "gpt-live-transcribe",
    "upload_stt_model": "gpt-transcribe",
    "tts_model": "gpt-realtime-2.1-mini",
}
MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,199}")
CLOCK = re.compile(r"(?:[01]\d|2[0-3]):[0-5]\d")
USD = re.compile(r"[0-9]{1,5}(?:\.[0-9]{1,2})?")
RATE = re.compile(r"[0-9]{1,5}(?:\.[0-9]{1,4})?")


@dataclass(frozen=True)
class Setting:
    """kind is one of: model, choice, flag, number, clock, usd (stored in micro-USD), rate (the
    same, with more decimals), list (stored comma-separated), label or text. Numbers, amounts and
    labels have bounds; a number may have choices instead."""

    kind: str
    default: object
    message: str  # Why a value was rejected, and what to choose instead.
    minimum: int | None = None
    maximum: int | None = None
    step: int = 1
    choices: tuple = ()

    def load(self, stored: str | None):
        """The setting's value from its stored text, or its default when none is stored."""
        if stored is None:
            return self.default
        if self.kind == "flag":
            return stored == "1"
        if self.kind in ("number", "usd"):
            number = int(stored)
            if self.choices:  # One saved before the choices were these becomes the next of them.
                return next((choice for choice in self.choices if choice >= number),
                            self.choices[-1])
            return number
        if self.kind == "list":
            return [item.strip() for item in stored.split(",") if item.strip()]
        return stored

    def check(self, value):
        """A value from the settings form as it is stored; AppError if it is not allowed."""
        match self.kind:
            case "model" if isinstance(value, str) and MODEL_ID.fullmatch(value.strip()):
                return value.strip()
            case "choice" if value in self.choices:
                return value
            case "flag" if type(value) is bool:
                return int(value)
            case "number" if self.choices:
                if type(value) is int and value in self.choices:
                    return value
            case "number" if (type(value) is int and self.minimum <= value <= self.maximum
                              and value % self.step == 0):
                return value
            case "clock" if isinstance(value, str) and CLOCK.fullmatch(value):
                return value
            case "label" if isinstance(value, str):
                label = value.strip()
                if not label or (label.isprintable() and len(label) <= self.maximum):
                    return label
            case "usd" | "rate" if isinstance(value, str) and (
                    USD if self.kind == "usd" else RATE).fullmatch(value):
                amount = int(Decimal(value) * 1_000_000)
                if self.minimum <= amount <= self.maximum:
                    return amount
        raise AppError(self.message)


MODEL_LABELS = {
    "model": "text",
    "live_stt_model": "live transcription",
    "upload_stt_model": "fallback transcription",
    "tts_model": "reply speech",
}
SPENDING_CAP = "Enter a USD amount between 0 and 10,000 with up to two decimals."

SETTINGS = {
    **{name: Setting("model", DEFAULT_MODELS[name], f"Enter a valid {label} model ID.")
       for name, label in MODEL_LABELS.items()},
    "stt_provider": Setting("choice", "openai", "Choose a transcription provider.",
                            choices=("openai", "elevenlabs")),
    "tts_provider": Setting("choice", "openai", "Choose a speech provider.",
                            choices=("openai", "inworld", "mistral")),
    "eleven_stt_model": Setting("model", "scribe_v3_live", "Enter an ElevenLabs STT model ID."),
    "inworld_tts_model": Setting("model", "inworld-tts-2", "Enter an Inworld TTS model ID."),
    "inworld_voice": Setting("model", "Lev", "Enter an Inworld voice ID."),
    "inworld_native_streaming": Setting("flag", False,
                                       "Choose whether Inworld detects sentence boundaries."),
    "mistral_tts_model": Setting("model", "voxtral-mini-tts-3-1", "Enter a Mistral TTS model ID."),
    "mistral_voice": Setting("model", "voice_3156", "Enter a Mistral voice ID."),
    "mistral_expressiveness": Setting("number", 3, "Choose an expressiveness from 1 to 4.", 1, 4),
    # Who takes over when the provider is slow or fails. The provider itself then tries once more.
    "stt_fallback": Setting("choice", "openai", "Choose a transcription fallback, or none.",
                            choices=("none", "openai")),
    "tts_fallback": Setting("choice", "openai", "Choose a speech fallback, or none.",
                            choices=("none", "openai", "inworld", "mistral")),
    # Provider tariffs are separate from OpenAI's organization Costs API.
    "eleven_stt_rate": Setting("usd", 220_000, "Enter the ElevenLabs USD per audio hour.",
                               0, 10_000_000_000),
    "inworld_tts_rate": Setting("usd", 20_000_000, "Enter the Inworld USD per million characters.",
                                0, 10_000_000_000),
    "effort": Setting("choice", "low", "Choose a supported reasoning effort.", choices=EFFORTS),
    # The most tokens one model call may produce, reasoning included.
    "max_output_tokens": Setting("number", 800, "Choose a reply limit from 100 to 16,000 tokens.",
                                 100, 16_000),
    # OpenAI keeps the agent's cached prompt 30 minutes after its last use; longer renews it, and
    # 0, Auto, renews it as long as that saves money (prompt_cache.py).
    "prompt_cache_minutes": Setting(
        "number", 0, "Choose how long to keep the prompt cache.",
        choices=(0, 30, 60, 180, 360, 720, 1440)),
    # Existing installations inherit the text model until this separate route is saved.
    "web_search_model": Setting("model", "inherit", "Enter a web search model ID."),
    "web_search_effort": Setting("choice", "inherit", "Choose a web search reasoning effort.",
                                 choices=("inherit", *EFFORTS)),
    "inworld_plan": Setting("choice", "on_demand", "Choose your Inworld billing plan.",
                             choices=("on_demand", "creator", "builder", "developer", "growth",
                                      "enterprise")),
    "web_search_max_output_tokens": Setting(
        "number", 2_000, "Choose a web search output limit from 100 to 16,000 tokens.",
        100, 16_000),
    # For the google_answer tool, which is off until Prompt and tools turns it on.
    "google_answer_model": Setting("model", "gemini-3.8-flash", "Enter a Gemini model ID."),
    "google_answer_seconds": Setting("number", 10, "Choose a time limit from 2 to 20 seconds.",
                                     2, 20),
    # Who chooses what each request needs of the Text LLM's prompt (selection.py), if anyone does.
    # A model with its patch number stays the same until another one is entered.
    "selection_provider": Setting("choice", "none", "Choose who selects the prompt, or none.",
                                  choices=("none", "typesafe")),
    "jev_model": Setting("model", "jev-1.16.0", "Enter a Jev model ID."),
    "jev_server": Setting("choice", "general", "Choose a TypeSafe server.",
                          choices=("general", "us")),
    "jev_ms": Setting("number", 700, "Choose a time limit from 200 to 3,000 milliseconds.",
                      200, 3_000, 50),
    "jev_google": Setting("flag", True, "Choose whether public questions go to Google at once."),
    "maps_llm_verified": Setting("flag", False, "Confirm compliant Maps data handling by the LLM."),
    "parallel_tools": Setting("flag", True, "Choose whether to enable parallel read tools."),
    "web_search_location": Setting("choice", "off", "Choose a location source for web search.",
                                   choices=("off", "home", "manual")),
    "web_search_city": Setting("label", "", "Enter a city of up to 120 characters.", maximum=120),
    "web_search_region": Setting("label", "", "Enter a region of up to 120 characters.",
                                 maximum=120),
    "web_search_country": Setting("label", "", "Enter a two-letter country code.", maximum=2),
    "web_search_landmark": Setting("label", "", "Enter a public landmark of up to 120 characters.",
                                   maximum=120),
    "web_search_home_landmark": Setting(
        "label", "", "Enter a public landmark of up to 120 characters.", maximum=120),
    "web_search_home_city": Setting("label", "", "Enter a city of up to 120 characters.",
                                    maximum=120),
    "web_search_home_region": Setting("label", "", "Enter a region of up to 120 characters.",
                                      maximum=120),
    # What the agent is told measurements in (units.py).
    "temperature_unit": Setting("choice", "home", "Choose a temperature unit.",
                                choices=("home", CELSIUS, FAHRENHEIT)),
    "unit_system": Setting("choice", "home", "Choose a system of units.",
                           choices=("home", *SYSTEMS)),
    "text_prompt": Setting("text", TEXT_PROMPT,
                           "The system prompt must contain 1–6,000 characters."),
    "save_household_voice": Setting("flag", False,
                                    "Choose whether to save home speaker conversations."),
    # Each wake word's audio and how its call went, for checking wake word detection.
    "save_wake_clips": Setting("flag", True, "Choose whether to keep wake word clips."),
    "live_pause_ms": Setting("number", 3000, "Choose a voice speech pause from 0.5 to 15 seconds.",
                             500, 15_000),
    "live_idle_seconds": Setting(
        "number", 15, "Choose a voice inactivity timeout from 3 to 300 seconds.", 3, 300),
    "live_max_seconds": Setting(
        "number", 600, "Choose a voice call limit from 1 to 30 whole minutes.", 60, 1800, 60),
    "reply_voice": Setting("text", "cedar",
                           "Enter the name of an OpenAI voice for spoken replies."),
    # The household's languages (codes) and stop words. Nothing is assumed by default.
    "languages": Setting("list", [], "List languages as codes such as en, es or zh, "
                                     "separated by commas."),
    "stop_words": Setting("list", [], "List up to 10 stop words of at most 40 characters, "
                                      "separated by commas."),
    **{f"reminder_{part}": Setting("clock", time, "Choose reminder times as HH:MM.")
       for part, time in zip(PARTS_OF_DAY, ("09:00", "13:00", "19:00", "22:00"), strict=True)},
    "reminder_urgency_limit": Setting("choice", "urgent", "Choose quiet, normal or urgent.",
                                      choices=URGENCIES),
    "reminder_after_speaker": Setting("choice", "quiet", "Choose quiet, normal or no push.",
                                      choices=AFTER_SPEAKER),
    "daily": Setting("usd", 1_000_000, SPENDING_CAP, 0, 10_000_000_000),
    "monthly": Setting("usd", 10_000_000, SPENDING_CAP, 0, 10_000_000_000),
}
# Settings whose own checks are all there is to it; the others are checked by the settings API.
CHECKED = frozenset(name for name, setting in SETTINGS.items()
                    if setting.kind not in ("list", "text"))


def bounds() -> dict:
    """The range of each number and amount, for the dashboard's inputs."""
    return {name: {"min": setting.minimum, "max": setting.maximum, "step": setting.step}
            for name, setting in SETTINGS.items()
            if setting.kind in ("number", "usd") and not setting.choices}
