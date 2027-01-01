"""Every ESPHome internal the bridge relies on, in one place.

Home Assistant's ESPHome entities offer no public way to take over a satellite's voice
assistant subscription or to send an announcement through its media player, so the bridge uses
their private attributes. Each one is named here and nowhere else. When a Home Assistant update
renames one, `missing` names it, and the speaker stays with stock Assist instead of failing in the
middle of a call. Checked against Home Assistant Core 2026.12.4 and 2027.1.0b0.
"""

from functools import partial

SATELLITE_INTERNALS = (
    "cli", "_pipeline_task", "_unsubscribe_voice_assistant",
    "_async_subscribe_voice_assistant", "_async_unsubscribe_voice_assistant",
    "handle_pipeline_start", "handle_pipeline_stop", "handle_audio",
    "handle_announcement_finished",
)
PLAYER_INTERNALS = ("_client", "_key", "_static_info")
# Wake word audio: a device whose firmware can send it (ESPHome 2026.12) buffers the audio before
# each detection and sends it when the subscription asks. Home Assistant asks only when its Voice
# Support app verifies every active wake word; the bridge asks for its own words. Without these
# internals the bridge still attaches, without wake word audio.
WAKE_AUDIO_INTERNALS = (
    "_device_can_send_wake_word_audio", "_wake_word_audio_subscribed",
    "_async_wake_word_audio_wanted_changed",
)


def missing(native, player) -> list[str]:
    """The internals this Home Assistant version lacks, such as satellite._pipeline_task."""
    return ([f"satellite.{name}" for name in SATELLITE_INTERNALS if not hasattr(native, name)]
            + [f"player.{name}" for name in PLAYER_INTERNALS if not hasattr(player, name)])


def same_device(native, player) -> bool:
    """Whether the satellite and the player share one ESPHome API connection."""
    return native.cli is player._client


def subscribed(native) -> bool:
    """Whether Home Assistant has subscribed to the device's voice assistant."""
    return native._unsubscribe_voice_assistant is not None


def pipeline_running(native) -> bool:
    """Whether a stock Assist run or an announcement owns the device's microphone."""
    task = native._pipeline_task
    return task is not None and not task.done()


def voice_handlers(native) -> tuple:
    """The satellite's handlers for pipeline start, stop, audio and announcement finished."""
    return (native.handle_pipeline_start, native.handle_pipeline_stop, native.handle_audio,
            native.handle_announcement_finished)


def wake_audio_supported(native) -> bool:
    """Whether Home Assistant and the device's firmware let the bridge ask for wake word audio."""
    return (all(hasattr(native, name) for name in WAKE_AUDIO_INTERNALS)
            and bool(native._device_can_send_wake_word_audio))


def route_voice(native, handlers, *, wake_audio=False) -> None:
    """Send the device's voice assistant events to these handlers, in voice_handlers order, and
    ask for wake word audio, or leave that to Home Assistant again.

    The subscription binds the handlers when it is made, so the satellite subscribes again.
    Home Assistant subscribes again too, through the same method, whenever its own answer to
    whether it wants the audio changes; the bridge's answer stands while it is attached."""
    native._async_unsubscribe_voice_assistant()
    (native.handle_pipeline_start, native.handle_pipeline_stop, native.handle_audio,
     native.handle_announcement_finished) = handlers
    attributes = vars(native)
    if wake_audio:
        attributes["_async_subscribe_voice_assistant"] = partial(_subscribe_with_wake_audio, native)
        attributes["_async_wake_word_audio_wanted_changed"] = _unchanged
    else:
        attributes.pop("_async_subscribe_voice_assistant", None)
        attributes.pop("_async_wake_word_audio_wanted_changed", None)
    if native.available:
        native._async_subscribe_voice_assistant()


def _subscribe_with_wake_audio(native) -> None:
    native._wake_word_audio_subscribed = True
    native._unsubscribe_voice_assistant = native.cli.subscribe_voice_assistant(
        handle_start=native.handle_pipeline_start,
        handle_stop=native.handle_pipeline_stop,
        handle_audio=native.handle_audio,
        handle_announcement_finished=native.handle_announcement_finished,
        wake_word_audio=True,
    )


def _unchanged() -> None:
    """Keep the subscription the bridge made when Home Assistant's own answer changes."""


def player_formats(player):
    """The announcement formats the player declares, or None."""
    return getattr(player._static_info, "supported_formats", None)


def player_command(native, player, **options) -> None:
    """Send a media player command, such as an announcement or stop, to the device."""
    native.cli.media_player_command(
        player._key, device_id=player._static_info.device_id, **options,
    )
