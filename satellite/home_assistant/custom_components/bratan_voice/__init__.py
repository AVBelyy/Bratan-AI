"""Keep ESPHome's native wake detection and route selected calls to Bratan.

`bratan_voice.reload` applies configuration.yaml changes without restarting Home Assistant."""

import logging
import ssl
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from secrets import token_urlsafe
from time import monotonic
from urllib.parse import urlsplit

import homeassistant.helpers.config_validation as cv
import voluptuous as vol
from aioesphomeapi import (
    APIConnectionError,
    LogLevel,
    MediaPlayerCommand,
    VoiceAssistantEventType,
)
from aiohttp import web
from homeassistant.components.assist_satellite.const import DATA_COMPONENT as SATELLITES
from homeassistant.components.esphome.assist_satellite import EsphomeAssistSatellite
from homeassistant.components.esphome.media_player import EsphomeMediaPlayer
from homeassistant.components.http import HomeAssistantView
from homeassistant.components.media_player.const import DATA_COMPONENT as PLAYERS
from homeassistant.const import EVENT_HOMEASSISTANT_STOP, SERVICE_RELOAD
from homeassistant.core import callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.event import async_track_state_change_event, async_track_time_interval
from homeassistant.helpers.network import NoURLAvailableError, get_url
from homeassistant.helpers.reload import async_integration_yaml_config
from homeassistant.helpers.service import async_register_admin_service
from homeassistant.helpers.start import async_at_started

from . import internals
from .audio import (
    LIVE_RATE,
    SAMPLE_BYTES,
    SILENCE,
    FlacEncoder,
    Playback,
    StreamingPlayback,
    announcement_format,
)
from .bridge import (
    NATIVE_FOLLOW_UP_SECONDS,
    BridgeCall,
    device_detection,
    heard_wake_word,
    with_clarity,
)

DOMAIN = "bratan_voice"
_LOGGER = logging.getLogger(__name__)
EVENT = VoiceAssistantEventType
PLAYBACK_PATH = "/api/bratan_voice/playback"
# Publish a streamed reply once this much audio is buffered (or the reply is complete): 1.6 s
# carries a player through a 1.5 s transport stall. Voice PE waits through an underrun and
# resumes, so it can start from a smaller buffer (prime_ms).
PRIME_MS = 1600
STALL_LOG_MS = 500
STALL_ABANDON_SECONDS = 30
# What a player that waits for a reply's audio gets when none comes: long enough for ESPHome to
# notice that it played, so that the device ends the reply itself.
HUSH = bytes(LIVE_RATE * SAMPLE_BYTES // 4)
# A reminder announcement reports its end once it has played; reminders are short.
ANNOUNCE_TIMEOUT = 60


def _url(value):
    value = cv.string(value)
    url = urlsplit(value)
    if (url.scheme != "wss" or not url.hostname or url.path != "/audio"
            or url.username or url.password or url.query or url.fragment):
        raise vol.Invalid("expected a wss:// address ending in /audio")
    return value


def _entity(domain):
    return vol.All(cv.entity_id, vol.Match(rf"^{domain}\."))


CONFIG_SCHEMA = vol.Schema({DOMAIN: vol.Schema({
    vol.Required("url"): _url,
    vol.Optional("ca_file"): cv.string,
    vol.Required("speakers"): vol.All(cv.ensure_list, vol.Length(min=1), [vol.Schema({
        vol.Required("satellite"): _entity("assist_satellite"),
        vol.Required("player"): _entity("media_player"),
        vol.Required("token"): vol.Match(r"^[A-Za-z0-9_-]{43}$"),
        # The phrases each household's own wake word models report; there is no default.
        vol.Required("wake_words"): vol.All(
            cv.ensure_list, vol.Length(min=1), [vol.All(cv.string, vol.Length(min=1))],
        ),
        # auto: FLAC streaming in the player's announcement format, or a finite WAV reply if the
        # player only declares other formats. wav always waits for the complete reply.
        vol.Optional("stream", default="auto"): vol.In(["auto", "flac", "wav"]),
        # Streamed replies only: how much audio to buffer before handing the URL to the player.
        vol.Optional("prime_ms", default=PRIME_MS): vol.All(cv.positive_int, vol.Range(max=10_000)),
        # Streamed replies only: hand over the URL as soon as the reply's speech is on its way, so
        # that the player has connected by its first audio. The player must wait for that audio.
        vol.Optional("early_stream", default=False): cv.boolean,
        # How long the device's wake sound plays over the start of the microphone stream.
        vol.Optional("wake_sound_ms", default=0): vol.All(cv.positive_int, vol.Range(max=3000)),
        # Ask a device that can (ESPHome 2026.12) for the audio of each wake word, so Bratan can
        # choose the speaker that heard it best and check the word. The device then plays no
        # wake sound and waits for a verdict on the word.
        vol.Optional("wake_audio", default=True): cv.boolean,
        # How long such a device's wake sound plays once Bratan accepts its wake word: the Bratan
        # Voice PE firmware plays its 0.95 s wake sound then. Bratan keeps it out of the request.
        vol.Optional("accept_sound_ms", default=1000): vol.All(cv.positive_int,
                                                               vol.Range(max=3000)),
        # Speech detection for this speaker's microphone; Bratan's defaults suit Voice PE.
        vol.Optional("vad", default={}): vol.Schema({
            vol.Optional("onset_ratio"): vol.All(vol.Coerce(float), vol.Range(min=1.5, max=20)),
            vol.Optional("quiet_ratio"): vol.All(vol.Coerce(float), vol.Range(min=1.2, max=20)),
            vol.Optional("onset_floor"): vol.All(cv.positive_int, vol.Range(max=10_000)),
            vol.Optional("quiet_floor"): vol.All(cv.positive_int, vol.Range(max=10_000)),
        }),
    })]),
})}, extra=vol.ALLOW_EXTRA)


@dataclass(slots=True)
class AudioClip:
    body: bytes
    mark: Callable
    requests: int = 0
    playback: StreamingPlayback | None = None
    rate: int = LIVE_RATE
    channels: int = 1
    published: float = 0.0


class AudioResponse(web.Response):
    def __init__(self, clip, mark):
        super().__init__(body=clip.body, content_type="audio/wav",
                         headers={"Cache-Control": "no-store"})
        self.mark = mark

    async def write_eof(self, data=b""):
        mark, self.mark = self.mark, None
        try:
            await super().write_eof(data)
        except OSError as error:
            if mark:
                mark("http_write_failed", error=type(error).__name__)
            raise
        if mark:
            mark("http_written")


class AudioView(HomeAssistantView):
    """Serve a per-announcement capability URL to the native speaker player."""

    url = PLAYBACK_PATH + "/{name}"
    name = "api:bratan_voice:playback"
    requires_auth = False

    def __init__(self):
        self.streams = {}

    async def get(self, request, name):
        key, _, extension = name.rpartition(".")
        clip = self.streams.get(key)
        if clip is None or extension != ("flac" if clip.playback is not None else "wav"):
            raise web.HTTPNotFound()
        clip.requests += 1
        # A player can make multiple requests. Keep the first few and the final count.
        mark = partial(clip.mark, attempt=clip.requests) if clip.requests <= 3 else None
        if mark:
            mark("http_request", status=200, range_request="Range" in request.headers)
        if clip.playback is not None:
            return await self.stream(request, clip, mark)
        return AudioResponse(clip, mark)

    async def stream(self, request, clip, mark):
        """Chunked FLAC that follows the reply while it is still being synthesized, once there is
        enough of it to play. An aside goes out before that."""
        playback = clip.playback
        response = web.StreamResponse(headers={"Content-Type": "audio/flac",
                                               "Cache-Control": "no-store"})
        response.enable_chunked_encoding()
        await response.prepare(request)
        encoder = FlacEncoder(clip.rate, clip.channels)
        offset, sent, stalls, stalled_ms = 0, 0, 0, 0
        connected, begun = monotonic(), False
        try:
            await response.write(encoder.header())
            while True:
                waiting, primed = monotonic(), playback.primed
                try:
                    pcm = await playback.read(offset, STALL_ABANDON_SECONDS)
                except TimeoutError:
                    if mark:
                        mark("stream_abandoned", reason="no_audio", sent_ms=self.ms(offset))
                    break
                waited = round((monotonic() - waiting) * 1000)
                if waited >= STALL_LOG_MS and primed:
                    stalls += 1
                    stalled_ms += waited
                    if mark and stalls <= 3:
                        mark("stream_stall", ms=waited, sent_ms=self.ms(offset))
                if not pcm:
                    break
                offset += len(pcm)
                data = encoder.encode(pcm)
                if data:
                    await response.write(data)
                    sent += len(data)
                    now = monotonic()
                    if mark and offset <= playback.aside_bytes:
                        mark("stream_aside", audio_ms=self.ms(offset),
                             ms_after_publish=round((now - clip.published) * 1000))
                    elif mark and not begun:
                        begun = True
                        mark("stream_first_bytes",
                             ms_after_publish=round((now - clip.published) * 1000),
                             waited_ms=round((now - connected) * 1000),
                             buffered_ms=self.ms(len(playback.buffer) - playback.aside_bytes))
            await response.write(encoder.encode(b"", final=True))
            await response.write_eof()
        except (ConnectionError, OSError) as error:
            if mark:
                mark("stream_aborted", error=type(error).__name__, sent_ms=self.ms(offset))
            return response
        if mark:
            mark("stream_finished", audio_ms=self.ms(offset), bytes=sent, stalls=stalls,
                 stalled_ms=stalled_ms)
        return response

    @staticmethod
    def ms(pcm_bytes):
        return pcm_bytes * 1000 // (LIVE_RATE * SAMPLE_BYTES)


class Speaker:
    def __init__(self, hass, native, player, view, stream="auto", prime_ms=PRIME_MS,
                 early_stream=False):
        self.hass = hass
        self.native = native
        self.player = player
        self.view = view
        self.prime_ms = prime_ms
        self.base_url = get_url(hass, allow_external=False).rstrip("/")
        self.format, self.rate, self.channels = announcement_format(
            internals.player_formats(player), stream)
        self.early = early_stream and self.format == "flac"
        self.playback = None
        self.text = ""
        self.key = None
        self.errored = False
        self.replaced = False
        self.rejected = False
        self.follow_up = None
        self.announcing = None

    def event(self, event, data=None):
        try:
            self.native.cli.send_voice_assistant_event(event, data)
        except APIConnectionError:
            return False
        return True

    def start(self, verdict_pending=False):
        """Start the device's run; one that sent its wake word audio waits for a verdict."""
        self.event(EVENT.VOICE_ASSISTANT_RUN_START)
        if not verdict_pending:
            self.event(EVENT.VOICE_ASSISTANT_STT_START)

    def accept_wake_word(self):
        self.event(EVENT.VOICE_ASSISTANT_WAKE_WORD_END)
        self.event(EVENT.VOICE_ASSISTANT_STT_START)

    def reject_wake_word(self):
        """The device stops listening and returns to idle."""
        self.rejected = True
        self.event(EVENT.VOICE_ASSISTANT_WAKE_WORD_REJECTED)

    def command(self, **kwargs):
        internals.player_command(self.native, self.player, announcement=True, **kwargs)

    def url(self, key, extension="wav"):
        return f"{self.base_url}{PLAYBACK_PATH}/{key}.{extension}"

    def speech_started(self):
        self.event(EVENT.VOICE_ASSISTANT_STT_VAD_START)

    def processing(self):
        self.event(EVENT.VOICE_ASSISTANT_STT_VAD_END)

    def synthesizing(self):
        # With no streaming flag or URL this only invokes the device's progress callback.
        self.event(EVENT.VOICE_ASSISTANT_INTENT_PROGRESS)

    def play(self, text):
        self.text = text
        self.playback = (StreamingPlayback(self.prime_ms) if self.format == "flac"
                         else Playback())

    @property
    def receiving(self):
        return self.playback is not None and not getattr(self.playback, "finished", False)

    def append(self, pcm):
        if self.playback is not None:
            self.playback.append(pcm)

    def aside(self, pcm):
        return self.playback.aside(pcm)

    def ready(self):
        """A streamed reply can start before it is complete."""
        return (self.playback is not None and self.playback.streaming
                and self.playback.primed)

    @property
    def opened(self):
        """Whether the device has the reply's URL."""
        return self.key is not None

    def end_reply(self):
        if self.playback is not None and self.playback.streaming:
            self.playback.finish()

    def release(self):
        if self.key is not None:
            clip = self.view.streams.pop(self.key)
            if clip.playback is not None:
                clip.playback.finish()
            clip.mark("clip_released", requests=clip.requests)
        self.key = self.playback = None

    def request_follow_up(self, mark):
        async def announce():
            key = token_urlsafe(24)
            clip = AudioClip(SILENCE, partial(mark, clip="follow_up"))
            self.view.streams[key] = clip
            mark("follow_up_requested")
            try:
                response = await self.native.cli.send_voice_assistant_announcement_await_response(
                    self.url(key), timeout=6, start_conversation=True,
                )
                mark("follow_up_ack", success=response.success)
            except (APIConnectionError, TimeoutError) as error:
                mark("follow_up_failed", error=type(error).__name__)
            finally:
                self.view.streams.pop(key, None)
                clip.mark("clip_released", requests=clip.requests)

        self.follow_up = self.hass.async_create_task(announce(), "Bratan speaker follow-up")

    def handover(self, mark):
        """Serve the reply at a capability URL: streamed FLAC early, or a complete WAV."""
        if self.playback is None or self.key is not None:
            raise ValueError("Bratan published a reply without audio")
        playback = self.playback
        pcm_bytes = len(playback.buffer)
        if playback.streaming:
            clip = AudioClip(b"", partial(mark, clip="reply"), playback=playback,
                             rate=self.rate, channels=self.channels, published=monotonic())
            extension = "flac"
        else:
            clip = AudioClip(playback.complete(), partial(mark, clip="reply"),
                             published=monotonic())
            extension = "wav"
        self.key = token_urlsafe(24)
        self.view.streams[self.key] = clip
        mark("clip_published", format=extension, rate=clip.rate, channels=clip.channels,
             buffered_ms=pcm_bytes * 1000 // (LIVE_RATE * SAMPLE_BYTES),
             complete=not playback.streaming or playback.finished)
        return self.url(self.key, extension)

    def publish(self, mark, *, early=False):
        """Hand the reply to the device's voice assistant run. Early, before its audio is there,
        the player only connects, and the device goes on showing that it thinks until begin()."""
        url = self.handover(mark)
        # The device reopens its microphone itself once the reply has played.
        self.event(EVENT.VOICE_ASSISTANT_INTENT_END, {"continue_conversation": "1"})
        if not early:
            self.show_reply()
        sent = self.event(EVENT.VOICE_ASSISTANT_TTS_END, {"url": url})
        mark("tts_event_sent", queued=sent)
        if not early:
            self.event(EVENT.VOICE_ASSISTANT_RUN_END)

    def begin(self):
        """The audio of a reply handed over early is there."""
        self.show_reply()
        # The run ends only now: a reply without audio ends it with an error the device can show.
        self.event(EVENT.VOICE_ASSISTANT_RUN_END)

    def show_reply(self):
        # ESPHome ignores TTS_START without text, and with it the reply's stop word and LEDs.
        # Streamed reply audio can start before the reply text reached the bridge.
        self.event(EVENT.VOICE_ASSISTANT_TTS_START, {"text": self.text or "…"})

    def hush(self):
        """The player waits for audio that will not come. Let it play a moment of silence to the
        end: a player stopped before it has connected would keep the device waiting for 15 s."""
        self.event(EVENT.VOICE_ASSISTANT_INTENT_END, {"continue_conversation": "0"})
        self.playback.hush(HUSH)

    def announce(self, mark, failed):
        """Play a reminder on the idle device, which then opens its microphone for an answer.

        The end of playback arrives as for a reply, through announcement_finished."""
        url = self.handover(mark)

        async def send():
            try:
                response = await self.native.cli.send_voice_assistant_announcement_await_response(
                    url, timeout=ANNOUNCE_TIMEOUT, text=self.text or "…",
                    start_conversation=True,
                )
                mark("announcement_ack", success=response.success)
            except (APIConnectionError, TimeoutError) as error:
                mark("announcement_not_sent", error=type(error).__name__)
                failed(type(error).__name__)

        self.announcing = self.hass.async_create_task(send(), "Bratan reminder announcement")

    def error(self):
        self.errored = True

    def finish(self):
        playing = self.key is not None
        self.release()
        for task in (self.follow_up, self.announcing):
            if task is not None:
                task.cancel()
        if self.replaced:
            return
        if self.rejected:
            self.event(EVENT.VOICE_ASSISTANT_RUN_END)
            return
        # Withdraw the native continuation so a reply still playing does not reopen the mic.
        self.event(EVENT.VOICE_ASSISTANT_INTENT_END, {"continue_conversation": "0"})
        if playing:
            with suppress(APIConnectionError):
                self.command(command=MediaPlayerCommand.STOP)
        if self.errored:
            self.event(EVENT.VOICE_ASSISTANT_ERROR, {
                "code": "bratan-live-unavailable", "message": "Bratan Live is unavailable",
            })
        self.event(EVENT.VOICE_ASSISTANT_RUN_END)


class Binding:
    """Wrap only the configured native entity and preserve its other Assist routes."""

    def __init__(self, hass, native, player, speakers, options, view):
        self.hass = hass
        self.native = native
        self.player = player
        self.speakers = speakers
        self.options = options
        self.view = view
        self.wake_words = {value.strip().casefold() for value in options["wake_words"]}
        self.call = None
        self.stale_follow_up_until = 0.0
        # When the device last logged a word outside a call, and which: usually the wake word of
        # the call it is about to start.
        self.heard = None
        self.stock = internals.voice_handlers(native)
        self.handlers = (self.start, self.stop, self.capture, self.announcement_finished)
        self.wake_audio = options["wake_audio"] and internals.wake_audio_supported(native)
        self.rewire(self.handlers)
        self.unsubscribe_player = async_track_state_change_event(
            hass, [options["player"]], self.player_state_changed,
        )
        # The device's debug log says which word its wake word models heard, and how surely.
        try:
            self.unsubscribe_logs = native.cli.subscribe_logs(
                self.device_log, LogLevel.LOG_LEVEL_DEBUG, dump_config=False,
            )
        except APIConnectionError:
            self.unsubscribe_logs = None

    def rewire(self, handlers):
        """Route the device's voice assistant to these handlers; the bridge's own ask for wake
        word audio, the stock ones leave that to Home Assistant."""
        internals.route_voice(self.native, handlers,
                              wake_audio=self.wake_audio and handlers is self.handlers)

    def decline(self, wake_audio, reason):
        """Leave a wake word unanswered; a device waiting for a verdict on it is told no."""
        _LOGGER.info("Bratan Live rejected a wake word on %s: %s",
                     self.options["satellite"], reason)
        if wake_audio is not None:
            with suppress(APIConnectionError):
                self.native.cli.send_voice_assistant_event(
                    EVENT.VOICE_ASSISTANT_WAKE_WORD_REJECTED, None)
                self.native.cli.send_voice_assistant_event(EVENT.VOICE_ASSISTANT_RUN_END, None)
        return 0

    async def start(self, conversation, flags, audio_settings, wake_word, wake_audio=None):
        phrase = wake_word or (wake_audio.wake_word_id if wake_audio is not None else "")
        matched = phrase.strip().casefold() in self.wake_words
        heard, self.heard = self.heard, None
        if self.call is not None:
            # Native follow-ups have no fresh wake audio. Some devices repeat
            # the original phrase, whereas Voice PE can omit it.
            if (not phrase or matched) and wake_audio is None and self.call.resume():
                return 0
            if matched:
                return self.decline(wake_audio, "call_active")
            if not phrase:
                return None
            self.call.speaker.replaced = True
            self.call.stopped.set()
            await self.task
        elif ((not phrase or matched) and wake_audio is None
              and monotonic() < self.stale_follow_up_until):
            # The device is reopening its microphone for a conversation that already ended.
            self.hass.loop.call_later(0.1, self.call_ended_event)
            return 0
        if not matched:
            return await self.stock[0](
                conversation, flags, audio_settings, wake_word, wake_audio,
            )
        # An announcement or ordinary Assist run on the same device still owns the mic.
        if internals.pipeline_running(self.native):
            return self.decline(wake_audio, "pipeline_running")
        opened = self.open_call(
            "Bratan Live satellite", listening=True, verdict_pending=wake_audio is not None,
            # A device that sends its wake word audio plays its wake sound only once accepted.
            wake_sound_ms=0 if wake_audio is not None else self.options["wake_sound_ms"],
            accept_sound_ms=self.options["accept_sound_ms"], wake_word=phrase,
            wake_audio=wake_audio, wake_detection=heard_wake_word(heard, phrase),
        )
        return 0 if opened else None

    def announce(self, announcement):
        """Open a call that says a due reminder Bratan asked for; False if the speaker is busy."""
        if self.call is not None or internals.pipeline_running(self.native):
            return False
        return self.open_call("Bratan Live reminder", announcement=announcement)

    def open_call(self, name, *, listening=False, verdict_pending=False, **options):
        """Call Bratan from this speaker; False without an internal URL to play replies from.

        A call after a wake word starts listening; a reminder's starts by speaking."""
        try:
            speaker = Speaker(self.hass, self.native, self.player, self.view,
                              self.options["stream"], self.options["prime_ms"],
                              self.options["early_stream"])
        except NoURLAvailableError:
            _LOGGER.warning("Bratan Live requires an internal Home Assistant URL for playback")
            return False
        client, url, tls = self.speakers.endpoint
        self.call = BridgeCall(client, url, self.options["token"], tls, speaker,
                               speaker_entity=self.options["satellite"], vad=self.options["vad"],
                               **options)
        if listening:
            speaker.start(verdict_pending=verdict_pending)
        self.task = self.hass.async_create_task(self.run(self.call), name)
        return True

    async def run(self, call):
        try:
            await call.run()
        finally:
            self.call = None
            if call.phase in ("playing", "follow_up") and not call.speaker.replaced:
                self.stale_follow_up_until = monotonic() + NATIVE_FOLLOW_UP_SECONDS

    def call_ended_event(self):
        with suppress(APIConnectionError):
            self.native.cli.send_voice_assistant_event(EVENT.VOICE_ASSISTANT_RUN_END, None)

    async def stop(self, abort):
        if self.call is None:
            await self.stock[1](abort)
        else:
            self.call.mark("device_stop_received", abort=abort, phase=self.call.phase)
            # A stop word while the answer is prepared or buffered ends the call as well.
            if self.call.phase == "listening" or (
                    abort and self.call.phase in ("processing", "buffering")):
                self.call.stopped.set()

    def device_log(self, message):
        detection = device_detection(message.message)
        if detection is None:
            if self.heard is not None:
                logged, word = self.heard
                self.heard = logged, with_clarity(word, message.message)
            return
        if self.call is not None:
            self.call.device_word(detection)
        elif not detection.vad_blocked:
            self.heard = monotonic(), detection

    @callback
    def player_state_changed(self, event):
        if self.call is None:
            return
        old, new = event.data["old_state"], event.data["new_state"]
        if new is not None and (old is None or old.state != new.state):
            self.call.player_state(new.state)

    async def announcement_finished(self, message):
        if self.call is None:
            await self.stock[3](message)
        else:
            self.call.playback_finished(message.success)

    async def capture(self, pcm, other=None):
        if self.call is not None:
            self.call.feed(pcm, other)
        else:
            await self.stock[2](pcm, other)

    def close(self):
        """Detach, and hand the device back to stock Assist through its current entity.

        Home Assistant removes the satellite entity when the device disconnects and adds a new one
        when it reconnects. After a quick reboot both happen before the bridge looks again. The
        removed entity must not subscribe: its stock Assist would answer every wake word beside
        the bridge on the new connection."""
        self.unsubscribe_player()
        if self.unsubscribe_logs is not None:
            self.unsubscribe_logs()
        if self.call is not None:
            self.call.hushed.set()  # The device reports to someone else from now on.
            self.call.stopped.set()
        satellites = self.hass.data.get(SATELLITES)
        current = satellites and satellites.get_entity(self.options["satellite"])
        if current is not self.native:
            return
        with suppress(APIConnectionError):
            self.rewire(self.stock)


class Speakers:
    """The configured speakers and the bindings attached to them.

    A reload applies a new configuration. A speaker whose options changed, or that was removed,
    is detached at once and attaches again with its new options; calls on the others go on.
    New calls use the new address and CA file."""

    def __init__(self, hass, view):
        self.hass = hass
        self.view = view
        self.options = {}
        self.endpoint = None
        self.bindings = {}
        self.unsupported = {}

    async def configure(self, settings):
        speakers = {item["satellite"]: item for item in settings["speakers"]}
        if len(speakers) != len(settings["speakers"]):
            raise HomeAssistantError("Configure each Bratan Live satellite once")
        if len({item["token"] for item in speakers.values()}) != len(speakers):
            raise HomeAssistantError(
                "Pair each Bratan speaker with its own token in Secrets → Home speakers")
        try:
            tls = await self.hass.async_add_executor_job(
                partial(ssl.create_default_context, cafile=settings.get("ca_file")))
        except OSError as error:
            raise HomeAssistantError(f"Bratan Live cannot load its CA file: {error}") from error
        self.endpoint = async_get_clientsession(self.hass), settings["url"], tls
        for name in [name for name, binding in self.bindings.items()
                     if speakers.get(name) != binding.options]:
            self.bindings.pop(name).close()
        self.options = speakers
        self.unsupported.clear()

    async def reconcile(self, _=None):
        satellites, players = self.hass.data.get(SATELLITES), self.hass.data.get(PLAYERS)
        for name, options in self.options.items():
            native = satellites and satellites.get_entity(name)
            player = players and players.get_entity(options["player"])
            binding = self.bindings.get(name)
            if binding and (binding.native is not native or binding.player is not player
                            or not native.available or not player.available):
                binding.close()
                del self.bindings[name]
            if (name in self.bindings or not isinstance(native, EsphomeAssistSatellite)
                    or not isinstance(player, EsphomeMediaPlayer)
                    or not native.available or not player.available):
                continue
            if absent := internals.missing(native, player):
                if self.unsupported.get(name) != absent:
                    self.unsupported[name] = absent
                    _LOGGER.error(
                        "Bratan Live cannot attach to %s: this Home Assistant version changed "
                        "the ESPHome internals it uses (%s). Update bratan_voice; the speaker "
                        "keeps its stock Assist meanwhile", name, ", ".join(absent))
                continue
            if not internals.same_device(native, player) or not internals.subscribed(native):
                continue
            try:
                binding = self.bindings[name] = Binding(
                    self.hass, native, player, self, options, self.view)
            except APIConnectionError:
                continue
            formats = internals.player_formats(player)
            kind, rate, channels = announcement_format(formats, options["stream"])
            declared = [
                f"{getattr(item, 'format', '?')}/{getattr(item, 'sample_rate', 0)}/"
                f"{getattr(item, 'num_channels', 0)}/{getattr(item, 'purpose', '?')}"
                for item in formats or []
            ]
            streamed = (f", streamed after {options['prime_ms']} ms"
                        + (" to a player that waits" if options["early_stream"] else "")
                        if kind == "flac" else "")
            wake_audio = ("on" if binding.wake_audio
                          else "off" if not options["wake_audio"] else "unsupported")
            _LOGGER.info("Bratan Live attached to %s: replies as %s %d Hz %d ch%s "
                         "(declared formats: %s), wake word audio %s", name, kind, rate,
                         channels, streamed, ", ".join(declared) or "none", wake_audio)

    def close(self):
        for binding in self.bindings.values():
            binding.close()
        self.bindings.clear()


async def async_setup(hass, config):
    view = AudioView()
    speakers = Speakers(hass, view)
    try:
        await speakers.configure(config[DOMAIN])
    except HomeAssistantError as error:
        _LOGGER.error("%s", error)
        return False
    hass.http.register_view(view)

    async def announce(call):
        binding = speakers.bindings.get(call.data["satellite"])
        if binding is None:
            raise HomeAssistantError("Bratan Live is not attached to this speaker")
        if not binding.announce(call.data["announcement"]):
            raise HomeAssistantError("The speaker is busy")

    # Bratan calls this to say a due reminder; the speaker then calls Bratan to fetch it.
    hass.services.async_register(DOMAIN, "announce", announce, schema=vol.Schema({
        vol.Required("satellite"): _entity("assist_satellite"),
        vol.Required("announcement"): vol.Match(r"^[a-f0-9]{16}$"),
    }))

    async def reload(_call):
        # Raises with the validation errors and keeps the running configuration.
        latest = await async_integration_yaml_config(hass, DOMAIN, raise_on_failure=True)
        if DOMAIN not in latest:
            raise HomeAssistantError("bratan_voice is no longer configured; restart to remove it")
        await speakers.configure(latest[DOMAIN])
        await speakers.reconcile()
        _LOGGER.info("Bratan Live reloaded: %d speakers configured, %d attached",
                     len(speakers.options), len(speakers.bindings))

    async_register_admin_service(hass, DOMAIN, SERVICE_RELOAD, reload)

    async def started(_event):
        await speakers.reconcile()
        unsubscribe = async_track_time_interval(hass, speakers.reconcile, timedelta(seconds=5))

        async def shutdown(_):
            unsubscribe()
            speakers.close()

        hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STOP, shutdown)

    async_at_started(hass, started)
    return True
