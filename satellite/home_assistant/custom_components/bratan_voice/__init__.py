"""Keep ESPHome's native wake detection and route selected calls to Bratan Live."""

import asyncio
import logging
import ssl
from contextlib import suppress
from datetime import timedelta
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
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.helpers.network import NoURLAvailableError, get_url
from homeassistant.helpers.start import async_at_started

from .audio import SILENCE, Playback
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


class AudioView(HomeAssistantView):
    """Serve a per-announcement capability URL to the native speaker player."""

    url = PLAYBACK_PATH + "/{key}.wav"
    name = "api:bratan_voice:playback"
    requires_auth = False

    def __init__(self):
        self.streams = {}

    async def get(self, request, key):
        if key not in self.streams:
            raise web.HTTPNotFound()
        playback = self.streams[key]
        headers = {"Cache-Control": "no-store", "Content-Type": "audio/wav"}
        if playback is None:
            return web.Response(body=SILENCE, headers=headers)
        if playback.claimed or playback.ended.is_set():
            raise web.HTTPGone()
        playback.claimed = True
        response = web.StreamResponse(headers=headers)
        try:
            await response.prepare(request)
            async for frame in playback.frames():
                await response.write(frame)
            await response.write_eof()
        except (ConnectionError, OSError):
            pass
        finally:
            playback.finish()
        return response


class Speaker:
    def __init__(self, hass, native, player, view):
        self.hass = hass
        self.native = native
        self.player = player
        self.view = view
        self.base_url = get_url(hass, allow_external=False).rstrip("/")
        self.playback = None
        self.key = None
        self.errored = False
        self.replaced = False
        info = native.config_entry.runtime_data.device_info
        self.thirdreality = bool(info and "thirdreality" in info.project_name.casefold())

    def event(self, event, data=None):
        with suppress(APIConnectionError):
            self.native.cli.send_voice_assistant_event(event, data)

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

    def play(self, pcm):
        if not pcm:
            return
        if self.playback is None:
            self.key = token_urlsafe(24)
            self.playback = self.view.streams[self.key] = Playback()
            self.command(media_url=self.url(self.key))
        self.playback.append(pcm)

    def interrupt(self):
        if self.playback is None:
            return
        active = not self.playback.ended.is_set()
        self.playback.finish()
        self.view.streams.pop(self.key, None)
        self.key = self.playback = None
        if not active:
            return
        with suppress(APIConnectionError):
            if self.thirdreality:
                # ThirdReality directs STOP to the music player while the voice
                # pipeline owns the announcement player. Replacement flushes it.
                key = token_urlsafe(24)
                self.view.streams[key] = None
                self.hass.loop.call_later(5, self.view.streams.pop, key, None)
                self.command(media_url=self.url(key))
            else:
                self.command(command=MediaPlayerCommand.STOP)

    def error(self):
        self.errored = True

    def finish(self):
        self.interrupt()
        if self.replaced:
            return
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
        )
        self.handlers = (self.start, self.stop, self.capture)
        self.rewire(self.handlers)

    def rewire(self, handlers):
        native = self.native
        native._async_unsubscribe_voice_assistant()
        native.handle_pipeline_start, native.handle_pipeline_stop, native.handle_audio = handlers
        if native.available:
            native._async_subscribe_voice_assistant()

    async def start(self, conversation, flags, audio_settings, wake_word, wake_audio=None):
        phrase = wake_word or (wake_audio.wake_word_id if wake_audio is not None else "")
        if phrase.strip().casefold() not in self.wake_words:
            if self.call is not None:
                self.call.speaker.replaced = True
                self.call.stopped.set()
                await self.task
            return await self.stock[0](
                conversation, flags, audio_settings, wake_word, wake_audio,
            )
        if self.call is not None:
            return 0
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
        async def heartbeat():
            while True:
                await asyncio.sleep(25)
                # This event keeps the native transport alive without ending STT.
                call.speaker.event(EVENT.VOICE_ASSISTANT_WAKE_WORD_START)

        keepalive = asyncio.create_task(heartbeat())
        try:
            await call.run()
        finally:
            self.call = None
            keepalive.cancel()
            await asyncio.gather(keepalive, return_exceptions=True)

    async def stop(self, abort):
        if self.call is not None:
            self.call.stopped.set()
        else:
            await self.stock[1](abort)

    async def capture(self, pcm, other=None):
        if self.call is not None:
            skip = min(self.preroll, len(pcm))
            self.preroll -= skip
            pcm = pcm[skip:]
            self.call.feed(pcm)  # Channel 0 is the satellite's enhanced microphone.
        else:
            await self.stock[2](pcm, other)

    def close(self):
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
