"""Every ESPHome internal the bridge relies on, in one place.

Home Assistant's ESPHome entities offer no public way to take over a satellite's voice
assistant subscription or to send an announcement through its media player, so the bridge uses
their private attributes. Each one is named here and nowhere else. When a Home Assistant update
renames one, `missing` names it, and the speaker stays with stock Assist instead of failing in the
middle of a call. Checked against Home Assistant Core 2026.12.2.
"""

SATELLITE_INTERNALS = (
    "cli", "_pipeline_task", "_unsubscribe_voice_assistant",
    "_async_subscribe_voice_assistant", "_async_unsubscribe_voice_assistant",
    "handle_pipeline_start", "handle_pipeline_stop", "handle_audio",
    "handle_announcement_finished",
)
PLAYER_INTERNALS = ("_client", "_key", "_static_info")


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


def route_voice(native, handlers) -> None:
    """Send the device's voice assistant events to these handlers, in voice_handlers order.

    The subscription binds the handlers when it is made, so the satellite subscribes again."""
    native._async_unsubscribe_voice_assistant()
    (native.handle_pipeline_start, native.handle_pipeline_stop, native.handle_audio,
     native.handle_announcement_finished) = handlers
    if native.available:
        native._async_subscribe_voice_assistant()


def player_formats(player):
    """The announcement formats the player declares, or None."""
    return getattr(player._static_info, "supported_formats", None)


def player_command(native, player, **options) -> None:
    """Send a media player command, such as an announcement or stop, to the device."""
    native.cli.media_player_command(
        player._key, device_id=player._static_info.device_id, **options,
    )
