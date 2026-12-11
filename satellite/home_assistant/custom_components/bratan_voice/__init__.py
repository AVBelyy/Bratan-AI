"""Keep ESPHome's native wake detection and route selected calls to Bratan."""

import logging
import ssl
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from secrets import token_urlsafe
from urllib.parse import urlsplit

import homeassistant.helpers.config_validation as cv
import voluptuous as vol
from aioesphomeapi import APIConnectionError, MediaPlayerCommand, VoiceAssistantEventType
from aiohttp import web
from homeassistant.components.assist_satellite.const import DATA_COMPONENT as SATELLITES
from homeassistant.components.esphome.assist_satellite import EsphomeAssistSatellite
from homeassistant.components.esphome.media_player import EsphomeMediaPlayer
from homeassistant.components.http import HomeAssistantView
from homeassistant.components.media_player.const import DATA_COMPONENT as PLAYERS
from homeassistant.const import EVENT_HOMEASSISTANT_STOP
from homeassistant.core import callback
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.event import async_track_state_change_event, async_track_time_interval
from homeassistant.helpers.network import NoURLAvailableError, get_url
from homeassistant.helpers.start import async_at_started

from .audio import LIVE_RATE, SAMPLE_BYTES, SILENCE, Playback
from .bridge import BridgeCall

DOMAIN = "bratan_voice"
_LOGGER = logging.getLogger(__name__)
EVENT = VoiceAssistantEventType
PLAYBACK_PATH = "/api/bratan_voice/playback"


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
        vol.Optional("wake_words", default=["Братан", "ru_bratan_mww"]): vol.All(
            cv.ensure_list, vol.Length(min=1), [vol.All(cv.string, vol.Length(min=1))],
        ),
    })]),
})}, extra=vol.ALLOW_EXTRA)


@dataclass(slots=True)
class AudioClip:
    body: bytes
    mark: Callable
    requests: int = 0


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

    url = PLAYBACK_PATH + "/{key}.wav"
    name = "api:bratan_voice:playback"
    requires_auth = False

    def __init__(self):
        self.streams = {}

    async def get(self, request, key):
        clip = self.streams.get(key)
        if clip is None:
            raise web.HTTPNotFound()
        clip.requests += 1
        # A player can make multiple requests. Keep the first few and the final count.
        mark = partial(clip.mark, attempt=clip.requests) if clip.requests <= 3 else None
        if mark:
            mark("http_request", status=200, range_request="Range" in request.headers)
        return AudioResponse(clip, mark)


class Speaker:
    def __init__(self, hass, native, player, view):
        self.hass = hass
        self.native = native
        self.player = player
        self.view = view
        self.base_url = get_url(hass, allow_external=False).rstrip("/")
        self.playback = None
        self.text = ""
        self.key = None
        self.errored = False
        self.replaced = False
        self.follow_up = None

    def event(self, event, data=None):
        try:
            self.native.cli.send_voice_assistant_event(event, data)
        except APIConnectionError:
            return False
        return True

    def start(self, buffered_wake):
        self.event(EVENT.VOICE_ASSISTANT_RUN_START)
        if buffered_wake:
            # ESPHome can already be streaming, with a short timeout for the verdict.
            self.event(EVENT.VOICE_ASSISTANT_WAKE_WORD_END)
        self.event(EVENT.VOICE_ASSISTANT_STT_START)

    def command(self, **kwargs):
        self.native.cli.media_player_command(
            self.player._key, device_id=self.player._static_info.device_id,
            announcement=True, **kwargs,
        )

    def url(self, key):
        return f"{self.base_url}{PLAYBACK_PATH}/{key}.wav"

    def speech_started(self):
        self.event(EVENT.VOICE_ASSISTANT_STT_VAD_START)

    def processing(self):
        self.event(EVENT.VOICE_ASSISTANT_STT_VAD_END)

    def play(self, text):
        self.text = text
        self.playback = Playback()

    def append(self, pcm):
        if self.playback is not None:
            self.playback.append(pcm)

    def release(self):
        if self.key is not None:
            clip = self.view.streams.pop(self.key)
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

    def complete(self, mark):
        if self.playback is None:
            raise ValueError("Bratan completed a reply without audio")
        pcm_bytes = len(self.playback.buffer)
        audio = self.playback.complete()
        self.playback = None
        self.key = token_urlsafe(24)
        self.view.streams[self.key] = AudioClip(audio, partial(mark, clip="reply"))
        mark("clip_published", format="wav", pcm_bytes=pcm_bytes,
             audio_ms=pcm_bytes * 1000 // (LIVE_RATE * SAMPLE_BYTES))
        self.event(EVENT.VOICE_ASSISTANT_INTENT_END, {"continue_conversation": "0"})
        self.event(EVENT.VOICE_ASSISTANT_TTS_START, {"text": self.text})
        sent = self.event(EVENT.VOICE_ASSISTANT_TTS_END, {
            "url": self.url(self.key),
        })
        mark("tts_event_sent", queued=sent)
        self.event(EVENT.VOICE_ASSISTANT_RUN_END)

    def error(self):
        self.errored = True

    def finish(self):
        playing = self.key is not None
        self.release()
        if self.follow_up is not None:
            self.follow_up.cancel()
        if self.replaced:
            return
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

    def __init__(self, hass, native, player, endpoint, options, view):
        self.hass = hass
        self.native = native
        self.player = player
        self.endpoint = endpoint
        self.options = options
        self.view = view
        self.wake_words = {value.strip().casefold() for value in options["wake_words"]}
        self.call = None
        self.preroll = 0
        self.stock = (
            native.handle_pipeline_start, native.handle_pipeline_stop, native.handle_audio,
            native.handle_announcement_finished,
        )
        self.handlers = (self.start, self.stop, self.capture, self.announcement_finished)
        self.rewire(self.handlers)
        self.unsubscribe_player = async_track_state_change_event(
            hass, [options["player"]], self.player_state_changed,
        )

    def rewire(self, handlers):
        native = self.native
        native._async_unsubscribe_voice_assistant()
        (native.handle_pipeline_start, native.handle_pipeline_stop, native.handle_audio,
         native.handle_announcement_finished) = handlers
        if native.available:
            native._async_subscribe_voice_assistant()

    async def start(self, conversation, flags, audio_settings, wake_word, wake_audio=None):
        phrase = wake_word or (wake_audio.wake_word_id if wake_audio is not None else "")
        matched = phrase.strip().casefold() in self.wake_words
        if self.call is not None:
            # Native follow-ups have no fresh wake audio. ThirdReality can
            # repeat the original phrase, whereas Voice PE can omit it.
            if (not phrase or matched) and wake_audio is None and self.call.resume():
                return 0
            if matched:
                return 0
            if not phrase:
                return None
            self.call.speaker.replaced = True
            self.call.stopped.set()
            await self.task
        if not matched:
            return await self.stock[0](
                conversation, flags, audio_settings, wake_word, wake_audio,
            )
        # An announcement or ordinary Assist run on the same device still owns the mic.
        if self.native._pipeline_task and not self.native._pipeline_task.done():
            return 0
        try:
            speaker = Speaker(self.hass, self.native, self.player, self.view)
        except NoURLAvailableError:
            _LOGGER.warning("Bratan Live requires an internal Home Assistant URL for playback")
            return None
        client, url, tls = self.endpoint
        self.preroll = wake_audio.audio_bytes if wake_audio is not None else 0
        self.call = BridgeCall(client, url, self.options["token"], tls, speaker)
        speaker.start(buffered_wake=wake_audio is not None)
        self.task = self.hass.async_create_task(self.run(self.call), "Bratan Live satellite")
        return 0

    async def run(self, call):
        try:
            await call.run()
        finally:
            self.call = None

    async def stop(self, abort):
        if self.call is None:
            await self.stock[1](abort)
        else:
            self.call.mark("device_stop_received", abort=abort, phase=self.call.phase)
            if self.call.phase == "listening" or (abort and self.call.phase == "processing"):
                self.call.stopped.set()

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
            skip = min(self.preroll, len(pcm))
            self.preroll -= skip
            pcm = pcm[skip:]
            self.call.feed(pcm)  # Channel 0 is the satellite's enhanced microphone.
        else:
            await self.stock[2](pcm, other)

    def close(self):
        self.unsubscribe_player()
        if self.call is not None:
            self.call.stopped.set()
        with suppress(APIConnectionError):
            self.rewire(self.stock)


async def async_setup(hass, config):
    settings = config[DOMAIN]
    speakers = {item["satellite"]: item for item in settings["speakers"]}
    if len(speakers) != len(settings["speakers"]):
        _LOGGER.error("Configure each Bratan Live satellite once")
        return False
    tls = await hass.async_add_executor_job(
        lambda: ssl.create_default_context(cafile=settings.get("ca_file")),
    )
    endpoint = async_get_clientsession(hass), settings["url"], tls
    view = AudioView()
    hass.http.register_view(view)
    bindings = {}

    async def reconcile(_):
        satellites, players = hass.data.get(SATELLITES), hass.data.get(PLAYERS)
        for name, options in speakers.items():
            native = satellites and satellites.get_entity(name)
            player = players and players.get_entity(options["player"])
            binding = bindings.get(name)
            if binding and (binding.native is not native or binding.player is not player
                            or not native.available or not player.available):
                binding.close()
                del bindings[name]
            if (name not in bindings and isinstance(native, EsphomeAssistSatellite)
                    and isinstance(player, EsphomeMediaPlayer) and native.available
                    and player.available and native.cli is player._client
                    and native._unsubscribe_voice_assistant is not None):
                try:
                    bindings[name] = Binding(hass, native, player, endpoint, options, view)
                except APIConnectionError:
                    continue
                _LOGGER.info("Bratan Live attached to %s", name)

    async def started(event):
        await reconcile(event)
        unsubscribe = async_track_time_interval(hass, reconcile, timedelta(seconds=5))

        async def shutdown(_):
            unsubscribe()
            for binding in bindings.values():
                binding.close()

        hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STOP, shutdown)

    async_at_started(hass, started)
    return True
