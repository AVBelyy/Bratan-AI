"""Saying a reply while it is still being written, by the provider that Settings chose, with its
fallback behind it when the provider is slow or fails before the reply's audio starts."""

import asyncio
from time import monotonic

from websockets.exceptions import WebSocketException

from .diagnostics import provider_failed
from .errors import AppError
from .speech import CONNECT_TIMEOUT, SPEECH_RATE, Notice, SpeechText, speech_parts
from .speech_providers import can_fallback
from .streaming import SentenceChunker

SPEECH_ERRORS = (AppError, OSError, ValueError, TimeoutError, WebSocketException)
# A provider still connecting this long after the reply's first text gets its fallback beside it,
# and the first connection to open says the reply.
TTS_HEDGE = 0.3
# One that is connected and gives no sound for this long gets its fallback beside it too, which says
# the reply if it connects before the first sound. The slowest first sound of 608 replies (measured
# in December 2026) came after 2.9 s.
SILENCE_HEDGE = 3


class ReplySpeech:
    """One reply's speech. Its connection opens at once, long before the reply's first text;
    start() begins to wait for that text. add() and write() give it text and end() closes it;
    its PCM goes to `pcm`, with None after the last. A native provider gets the text as it is
    written, any other a sentence or more at a time. After pause() it says what it has, and
    another speech may go on with the reply on the same `pcm`."""

    def __init__(self, session, mark, pcm=None):
        self.session, self.mark = session, mark
        # Who says the reply, the fallback once it has taken over, and who that is, if anyone.
        self.voice, self.backup = session.voice, session.backup_voice
        if (blocked := self.voice.blocked()) and not self.backup.blocked():
            # Its key, voice, model or tariff was refused: the fallback says it as it streams.
            mark("tts_provider_skipped", provider=self.voice.provider, model=self.voice.model,
                 reason=blocked["code"], target=self.backup.provider)
            self.voice = self.backup
        self.native = self.voice.native
        self.filter = SpeechText()  # Both kinds of provider get the same links and citations.
        self.chunker = None if self.native else SentenceChunker()
        self.segments = asyncio.Queue()
        self.pcm = asyncio.Queue() if pcm is None else pcm
        self.paused = False
        self.pcm_bytes = 0
        self.sound = asyncio.get_running_loop().create_future()  # Done at the reply's first sound.
        self.spoken_text = []
        self.failure = None
        self.task = None
        self.streams = []  # Every connection made for the reply: they are closed with it.
        self.stream = self.connect(self.voice, "primary")
        self.opening = asyncio.create_task(self.open())

    def connect(self, voice, attempt, **options):
        """A stream of this voice, for an attempt that its events name: they may come when another
        voice has already taken over."""
        def mark(event, **fields):
            self.mark(event, **{"attempt": attempt, "provider": voice.provider,
                                "model": voice.model, **fields})

        self.streams.append(voice.stream(mark, **options))
        return self.streams[-1]

    def mark_tts(self, event, **fields):
        """An event of the attempt that began the reply."""
        self.mark(event, attempt="primary", provider=self.voice.provider, model=self.voice.model,
                  **fields)

    async def open(self):
        try:
            await self.stream.open()
        except SPEECH_ERRORS as error:
            self.mark_tts("tts_unavailable", error=type(error).__name__)
            raise

    def start(self, after=None):
        """Say the text as it comes, once the task of the speech before this one is done."""
        self.task = asyncio.create_task(self.speak(self.segments, after))

    def idle(self) -> bool:
        """Whether the provider that Settings chose is connected and has nothing to say yet."""
        return (self.voice is self.session.voice and not self.spoken_text
                and self.opening.done() and not self.opening.cancelled()
                and self.opening.exception() is None)

    def write(self, text: str):
        """More of the reply as the agent writes it."""
        self.enqueue(self.filter.feed(text))

    def flush(self):
        """What write() still holds back: the agent has finished."""
        self.enqueue(self.filter.flush(), done=True)

    def enqueue(self, text, *, done=False):
        parts = (([text] if text else []) if self.chunker is None else
                 self.chunker.feed(text) + (self.chunker.flush() if done else []))
        for part in parts:
            self.segments.put_nowait(part)

    def add(self, script: str):
        """A whole script, such as a notice from the app."""
        self.segments.put_nowait(script)

    def pause(self):
        self.flush()
        self.paused = True
        self.segments.put_nowait(None)

    def end(self):
        if self.paused and self.task.done():
            self.pcm.put_nowait(None)
        self.paused = False
        self.segments.put_nowait(None)

    async def speak(self, segments, after=None):
        ended, backup, segment, rest, code = False, None, None, [], None
        try:
            if after is not None:
                await asyncio.wait({after})
            try:
                segment = await self.first_text(segments)
                backup = await self.connected(segment)
                if backup is not None:
                    # The fallback opened first: it says the reply from its first text on.
                    self.note_spoken(segment)
                while backup is None and segment is not None:
                    self.note_spoken(segment)
                    if self.foreign(segment):
                        raise AppError("Local notice requires language-aware rendering.",
                                       502, code="notice_translation")
                    speaking = self.stream.speak(segment, self.emit)
                    if self.native:
                        await speaking  # It only sends the text.
                        segment = await self.stream.next_segment(segments)
                    elif (backup := await self.heard(speaking)) is None:
                        segment = await segments.get()
                if backup is None:
                    ended = True
                    if self.spoken_text:
                        backup = await self.heard(self.stream.finish())
                    if backup is None:
                        return
                rest = self.unheard()
            except SPEECH_ERRORS as error:
                provider_failed(self.voice.provider, "tts", self.voice.model, error)
                code = getattr(error, "code", None)
                if self.pcm_bytes:
                    self.failure = "midstream"
                    self.mark_tts("tts_failed_midstream", error=type(error).__name__)
                    return
                if (not can_fallback(error) or code == "no_speech_connection"
                        or self.backup is None):
                    self.failure = (str(error) if isinstance(error, AppError)
                                    else "The voice service could not finish the reply.")
                    self.mark_tts("tts_failed", error=type(error).__name__)
                    return
                self.mark_tts("tts_fallback", error=type(error).__name__, reason=code,
                              target=self.backup.provider)
                if segment is not None and not self.spoken_text:
                    self.note_spoken(segment)  # The connection failed after the reply's first text.
                rest = (self.spoken_text[-1:] if code == "notice_translation"
                        else self.unheard())
            self.voice = self.backup
            try:
                try:
                    await self.speak_fallback(rest, None if ended else segments, backup)
                except SPEECH_ERRORS:
                    if code != "notice_translation" or self.pcm_bytes:
                        raise
                    # The provider still can say the notice, which ends the reply, as it is written.
                    self.voice = self.session.voice
                    await self.speak_fallback(rest, None, attempt="untranslated")
            except SPEECH_ERRORS as fallback:
                provider_failed(self.voice.provider, "tts", self.voice.model, fallback)
                self.failure = (
                    str(fallback) if isinstance(fallback, AppError)
                    else "The voice service could not finish the reply."
                )
                self.mark("tts_failed", error=type(fallback).__name__)
        finally:
            if not self.opening.done():
                self.opening.cancel()  # Nothing is left for it to say.
                await asyncio.gather(self.opening, return_exceptions=True)
            await self.hang_up()
            if not self.paused:
                self.pcm.put_nowait(None)

    def foreign(self, segment) -> bool:
        """Whether this is a notice of the app's that the fallback can say in the listener's
        language, but not the provider. Once the provider is heard, it goes on as it can."""
        return (isinstance(segment, Notice) and bool(segment.sample) and not self.pcm_bytes
                and self.voice.literal and self.backup is not None and not self.backup.literal)

    def unheard(self) -> list:
        """The text of a reply without a sound yet, for the fallback. A native provider may have got
        much of it, all of which is kept as it was written. Any other gets a part at a time: those
        before the last had nothing to say."""
        return list(self.spoken_text) if self.native else self.spoken_text[-1:]

    def note_spoken(self, segment):
        if not self.spoken_text:
            self.note_synthesis_start()
        self.spoken_text.append(segment)

    async def first_text(self, segments):
        """The reply's first text, or None for a reply without any. A speech connection that
        fails before it raises at once, so the fallback opens while the agent still writes."""
        text = asyncio.ensure_future(segments.get())
        try:
            await asyncio.wait({text, self.opening}, return_when=asyncio.FIRST_COMPLETED)
            if not text.done():
                self.opening.result()  # Its failure; an open connection waits for the text.
            return await text
        finally:
            if not text.done():
                text.cancel()  # The queue keeps a segment that a cancelled get did not take.
                await asyncio.gather(text, return_exceptions=True)

    async def connected(self, text):
        """Wait for the reply's speech connection once its first text is ready. The provider has
        its open_limit from then to open. Another one behind it opens beside it after TTS_HEDGE,
        and the first to open says the reply: the fallback's open stream is returned when it was
        first, None when the provider's connection is ready."""
        if text is None:
            return None  # Nothing to say: finish() and close() need no open connection.
        limit = self.voice.open_limit
        if self.opening.done():
            await self.opening
            return None
        if self.backup is not None and self.backup.provider != self.voice.provider:
            deadline = asyncio.get_running_loop().time() + limit
            done, _ = await asyncio.wait({self.opening}, timeout=TTS_HEDGE)
            if done:
                self.opening.result()
                return None
            self.mark_tts("tts_hedge", after_ms=round(TTS_HEDGE * 1000),
                          target=self.backup.provider)
            return await self.race({self.opening}, deadline)
        done, _ = await asyncio.wait({self.opening}, timeout=limit)
        if not done:
            raise await self.give_up_opening()
        self.opening.result()
        return None

    async def give_up_opening(self) -> TimeoutError:
        self.opening.cancel()
        await asyncio.gather(self.opening, return_exceptions=True)
        self.mark_tts("tts_connect_limit", after_ms=round(self.voice.open_limit * 1000))
        error = TimeoutError("The speech provider did not connect after the first text.")
        provider_failed(self.voice.provider, "tts", self.voice.model, error)
        return error

    async def heard(self, saying):
        """Wait until the provider has said this. Before the reply's first sound it has
        SILENCE_HEDGE to give one; then its fallback opens beside it, and takes the reply over if
        it connects before that sound: its open stream is returned, and None otherwise."""
        if self.backup is None or self.sound.done():
            await saying
            return None
        saying, backup = asyncio.ensure_future(saying), None
        try:
            done, _ = await asyncio.wait({saying, self.sound}, timeout=SILENCE_HEDGE,
                                         return_when=asyncio.FIRST_COMPLETED)
            if not done:
                self.mark_tts("tts_silent", after_ms=round(SILENCE_HEDGE * 1000),
                              target=self.backup.provider)
                backup = await self.race({saying, self.sound})
            if backup is None:
                await saying
            else:
                saying.cancel()
                await self.stream.close()  # At once, or a sound of it now would still be heard.
            return backup
        finally:
            saying.cancel()
            await asyncio.gather(saying, return_exceptions=True)

    async def race(self, ready, deadline=None):
        """The provider against its fallback, opened beside it now. The provider wins when one of
        `ready` is done, and is out when one of them fails or at its deadline, if it has one. The
        fallback wins when it is connected: its open stream is returned, and None otherwise."""
        loop = asyncio.get_running_loop()
        started = monotonic()
        backup = self.connect(self.backup, "hedge", connect_timeout=CONNECT_TIMEOUT)
        opening_backup = asyncio.ensure_future(backup.open())
        waiting, winner = {*ready, opening_backup}, None
        try:
            while waiting and winner is None:
                timeout = (None if deadline is None or not ready <= waiting
                           else max(0, deadline - loop.time()))
                done, waiting = await asyncio.wait(waiting, timeout=timeout,
                                                   return_when=asyncio.FIRST_COMPLETED)
                if not done:  # The provider's limit passed; the fallback may still open.
                    waiting -= ready
                    await self.give_up_opening()
                # The provider first when both are ready at once: it is the voice the home chose.
                for voice, tasks, stream in ((self.voice, ready, self.stream),
                                             (self.backup, {opening_backup}, backup)):
                    if done & tasks:
                        waiting -= tasks
                        failures = [task.exception() for task in done & tasks]
                        if None in failures:
                            winner = stream
                            break
                        provider_failed(voice.provider, "tts", voice.model, failures[0])
            beside = winner is backup
            if beside and ready <= waiting:
                provider_failed(self.voice.provider, "tts", self.voice.model, TimeoutError())
            voice = self.backup if beside else self.voice
            self.mark_tts("tts_hedge_result", winner=voice.provider if winner else "none",
                          beside=beside, ms=round((monotonic() - started) * 1000))
            if winner is None:
                raise AppError("The voice service could not connect.", 502,
                               code="no_speech_connection")
            self.voice = voice
            return backup if beside else None
        finally:
            if winner is not backup:
                opening_backup.cancel()
                await asyncio.gather(opening_backup, return_exceptions=True)
                await backup.close()
            elif not self.opening.done():
                self.opening.cancel()
                await asyncio.gather(self.opening, return_exceptions=True)

    async def speak_fallback(self, rest, segments, stream=None, *, attempt="retry"):
        """The voice that takes over says the parts left unsaid, then the rest of the reply as it
        streams in, without waiting for its end. A native one gets the text as it was written, any
        other in sentences again; the app's notices stay whole. A stream that already opened beside
        the provider's is used as it is."""
        native = self.voice.native
        chunker = SentenceChunker() if self.native and not native else None
        await self.stream.close()
        self.stream = stream or self.connect(self.voice, attempt, connect_timeout=CONNECT_TIMEOUT)
        if stream is None:
            await self.stream.open()  # While the agent is still writing.

        async def say(pieces):
            for piece in pieces:
                for script in speech_parts(piece):
                    if isinstance(piece, Notice):
                        script = Notice(script, piece.sample)
                    await self.stream.speak(script, self.emit)

        async def add(part):
            if native:  # Sentences come without the space between them.
                await self.stream.speak(part if self.native else part + " ", self.emit)
            elif chunker is None:
                await say([part])
            elif isinstance(part, Notice):
                await say([*chunker.flush(), part])
            else:
                await say(chunker.feed(part))

        for part in rest:
            await add(part)
        while segments is not None and (segment := (
                await self.stream.next_segment(segments) if native
                else await segments.get())) is not None:
            self.note_spoken(segment)
            await add(segment)
        await say(chunker.flush() if chunker is not None else [])
        if self.spoken_text:
            await self.stream.finish()

    def note_synthesis_start(self):
        # Queue the marker with this reply's audio. An abandoned attempt never advances the
        # speaker's ring, and synthesis proceeds without waiting for the speaker.
        if self.session.household:
            self.pcm.put_nowait(b"")

    async def emit(self, pcm: bytes):
        if self.pcm_bytes + len(pcm) > SPEECH_RATE * 2 * self.session.options.reply_speech_seconds:
            raise AppError("The reply is too long to play. Ask for a shorter answer.", 502,
                           code="reply_limit")
        self.pcm_bytes += len(pcm)
        self.pcm.put_nowait(pcm)
        if not self.sound.done():
            self.sound.set_result(None)

    def speaking(self) -> bool:
        return self.task is not None and not self.task.done()

    async def stop(self):
        """Say no more; the PCM so far stays, and its end is marked."""
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)

    async def close(self):
        """Give the reply up, with its connection."""
        tasks = [task for task in (self.opening, self.task) if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.hang_up()

    async def hang_up(self):
        await asyncio.gather(*(stream.close() for stream in self.streams))
