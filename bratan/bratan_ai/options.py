"""The app's options, set on its Configuration tab in Home Assistant (see config.yaml).

Every option has a default here. An option that is missing or invalid keeps its default, with a
warning in the log, so a mistyped value never stops the app from starting.
"""

import logging
from dataclasses import dataclass, fields
from datetime import timedelta

LOGGER = logging.getLogger(__name__)


def period(text) -> timedelta:
    """A period such as "30d" or "12h"."""
    value = str(text).strip().lower()
    if len(value) >= 2 and value[:-1].isdigit() and int(value[:-1]) > 0 and value[-1] in "dh":
        amount = int(value[:-1])
        return timedelta(days=amount) if value[-1] == "d" else timedelta(hours=amount)
    raise ValueError("Use a number of days or hours, such as 30d or 12h.")


@dataclass(frozen=True)
class Options:
    # Whether paired speakers can reach the app on its TLS port.
    satellite_listener: bool = False
    # How long debug traces are kept; a turn with everything saved for it, a conversation
    # after its last turn and a reminder after it finished; and spending receipts.
    trace_ttl: timedelta = timedelta(days=30)
    conversation_ttl: timedelta = timedelta(days=30)
    usage_ttl: timedelta = timedelta(days=365)
    # The longest spoken reply, in seconds of audio.
    reply_speech_seconds: int = 100
    # A pause this long starts answering speculatively; the voice pause setting confirms the turn.
    tentative_pause_ms: int = 600
    # How long the agent may take to answer a spoken request.
    answer_timeout_seconds: int = 25
    # How long a reminder is postponed when the user asks to postpone it without naming a time.
    snooze_minutes: int = 10
    # Second opinions on each wake word (wake_check.py): off, shadow (only logged) or enforce
    # (a rejection declines the wake word), and the score each one accepts from.
    wake_check_peak: str = "shadow"
    wake_check_peak_threshold: float = 0.5
    wake_check_speech: str = "shadow"
    wake_check_speech_threshold: float = 0.5
    # Silero's speech probability on each turn's audio (speech_check.py): off, shadow (logged
    # around each start and resumption of speech) or enforce (a sound without speech neither
    # starts a turn nor resumes one), and the probability that counts as speech.
    turn_check_speech: str = "shadow"
    turn_check_speech_threshold: float = 0.5
    # How long wake word clips are kept when the save_wake_clips setting keeps them.
    wake_clip_ttl: timedelta = timedelta(days=30)

    @classmethod
    def load(cls, values: dict) -> Options:
        defaults, chosen = cls(), {}
        for item in fields(cls):
            if item.name not in values:
                continue
            raw, default = values[item.name], getattr(defaults, item.name)
            try:
                value = period(raw) if isinstance(default, timedelta) else raw
                if type(default) is float and type(value) is int:
                    value = float(value)
                low, high = RANGES.get(item.name, (None, None))
                if (type(value) is not type(default) or low is not None and value < low
                        or high is not None and value > high
                        or item.name in CHOICES and value not in CHOICES[item.name]):
                    raise ValueError
            except ValueError:
                LOGGER.warning("Option %s=%r is invalid; using %s", item.name, raw, default)
                continue
            chosen[item.name] = value
        return cls(**chosen)


RANGES = {
    "usage_ttl": (timedelta(days=32), None),  # The spending caps count the current month.
    "reply_speech_seconds": (10, 100),  # The most reply audio a room speaker takes.
    "tentative_pause_ms": (200, 3000),
    "answer_timeout_seconds": (5, 120),
    "snooze_minutes": (1, 240),
    **{f"wake_check_{judge}_threshold": (0.0, 1.0) for judge in ("peak", "speech")},
    "turn_check_speech_threshold": (0.0, 1.0),
}
CHOICES = {name: ("off", "shadow", "enforce")
           for name in ("wake_check_peak", "wake_check_speech", "turn_check_speech")}
