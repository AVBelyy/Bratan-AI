"""Any speech provider can stand behind any other: the real adapters against providers that say the
text they get, so that a reply can be read back from its audio. On a clock that skips every wait,
so the limits are the real ones."""

import asyncio
import base64
import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from bratan_ai import reminders, speech_providers
from bratan_ai.options import Options
from bratan_ai.reply_speech import ReplySpeech
from bratan_ai.speech import Notice
from bratan_ai.speech_providers import ProviderHealth, backup_voice, speech_route
from bratan_ai.store import Store
from test_prompt_cache import Clock
from test_speech_providers import RealtimeSocket

PROVIDERS = ("openai", "inworld", "mistral")
PAIRS = [(chosen, behind, native) for chosen in PROVIDERS for behind in PROVIDERS
         for native in ((False, True) if "inworld" in (chosen, behind) else (False,))]
every_pair = pytest.mark.parametrize(("chosen", "behind", "native"), PAIRS, ids=[
    f"{chosen}, then {behind}{', native Inworld' if native else ''}"
    for chosen, behind, native in PAIRS])
PARTS = ["Свет в спальне ", "выключен. ", "На улице 3", ".5 °C и ясно, ветра почти нет, ",
         "а к вечеру обещают снег. ", "Закрыть окно", "?"]
REPLY = "".join(PARTS)
NOTICE = Notice("The request timed out.", "Привет")
WHY = {"refuses": "connection", "hangs": "timeout", "dies": "connection", "is mute": "bad_answer",
       "is silent": "timeout",
       "makes no sense": "bad_answer"}  # What the log tells of each fault.


def base64ed(audio):
    return base64.b64encode(audio).decode()


def now():
    return asyncio.get_running_loop().time()


def run(scenario):
    return asyncio.run(scenario, loop_factory=Clock)


class Server(RealtimeSocket):
    """One connection to any of the providers. Its audio is the text that it was given, in two
    pieces. A number for its fault is the seconds before it says anything."""

    def __init__(self, provider, fault):
        super().__init__(self.answer)
        self.provider, self.fault, self.text, self.opened = provider, fault, "", False
        self.kept = []  # What a silent provider would have said.

    async def ping(self):
        pong = asyncio.get_running_loop().create_future()
        pong.set_result(0.01)
        return pong

    async def close(self):
        self.tell(self.kept)  # Its audio comes after all, too late.
        await asyncio.sleep(0.001)  # Given up before the other end confirms it, it is not closed.
        await super().close()

    def tell(self, events):
        for event in events:
            self.events.put_nowait(json.dumps(event))

    def answer(self, event):
        if self.fault == "dies" and {"response", "sendText", "text"} & event.keys():
            raise OSError("The connection was lost.")
        events = getattr(self, self.provider)(event)
        if "audio" not in str(events[:1]):
            return events
        if self.fault == "is silent":
            self.kept = events
            return []
        if self.fault == "keeps one waiting":
            for number, piece in enumerate(events):
                asyncio.get_running_loop().call_later(number * 9, self.tell, [piece])
            return []
        if isinstance(self.fault, float):
            asyncio.get_running_loop().call_later(self.fault, self.tell, events)
            return []
        return {"is mute": events[2:], "falls silent": events[:1], "makes no sense": [["busy"]],
                "breaks off": [events[0], {"type": "error", "error": {}}]}.get(self.fault, events)

    def spoken(self, header=b""):
        pcm, self.text = self.text.encode("utf-16-le"), ""
        return base64ed(header + pcm[:20]), base64ed(pcm[20:])

    def openai(self, event):
        # Each response is a sentence or more of its own. A notice is in the instructions.
        response = event["response"]
        self.text = response["input"][0]["content"][0]["text"] + " "
        if NOTICE in response["instructions"]:
            self.text = "По-русски: " + NOTICE
        return [*({"type": "response.output_audio.delta", "delta": pcm} for pcm in self.spoken()),
                {"type": "response.done", "response": {"status": "completed"}}]

    def inworld(self, event):
        if "create" in event:
            return [{"result": {"contextCreated": {}}}]
        if "sendText" in event:
            self.text += event["sendText"]["text"]
            return []
        said = [*({"result": {"audioChunk": {"audioContent": pcm}}} for pcm in self.spoken()),
                {"result": {"flushCompleted": {}}}] if self.text else []
        return said + ([] if "flushContext" in event else [{"result": {"contextClosed": {}}}])

    def mistral(self, event):
        if event["type"] == "session.update":
            return [{"type": "session.created"}, {"type": "session.updated"}]
        if event["type"] == "input_text.append":
            self.text += event["text"]
            return []
        return [*({"type": "speech.audio.delta", "audio_data": pcm}
                  for pcm in self.spoken(b"RIFF....data....")), {"type": "speech.audio.done"}]


def home(tmp_path, chosen, behind, native):
    app = SimpleNamespace(store=Store(tmp_path), options=Options(), speech_health=ProviderHealth(),
                          home=SimpleNamespace(clock_context=lambda: {"timezone": "Etc/UTC"}))
    app.store.replace_key("sk-fixture-" + "a" * 40)
    for provider in ("inworld", "mistral"):
        app.store.replace_speech_key(provider, f"fixture-{provider}-" + "b" * 24)
    app.store.manual_price("mistral", "tts", "voxtral-mini-tts-3-1", 14_300_000)
    app.store.manual_price("inworld", "tts", "inworld-tts-2", 20_000_000)
    app.store.save_settings(tts_provider=chosen, tts_fallback=behind,
                            inworld_native_streaming=native)
    return app


@contextmanager
def providers(faulty, fault, others="none"):
    """The connections made to the providers. Only the first to the faulty one has the fault, or
    every connection, for None."""
    made = []

    async def connect(url, **options):
        provider = next(name for name in PROVIDERS if name in url)
        first = provider == faulty and faulty not in [server.provider for server in made]
        server = Server(provider, fault if first or faulty is None else others)
        made.append(server)
        if server.fault == "refuses":
            raise OSError("No connection.")
        if server.fault == "hangs":
            await asyncio.Event().wait()
        server.opened = True
        return server

    patches = [patch.object(speech_providers, "louder", lambda pcm: pcm),
               patch.object(speech_providers, "monotonic", now),
               *(patch(f"bratan_ai.{module}.connect", connect)
                 for module in ("speech", "speech_providers"))]
    try:
        for item in patches:
            item.start()
        yield made
    finally:
        for item in patches:
            item.stop()


def reply(app, mark=lambda event, **fields: None):
    settings = app.store.settings()
    return ReplySpeech(SimpleNamespace(
        household=False, options=app.options, voice=speech_route("tts", app, settings),
        backup_voice=backup_voice(app, settings)), mark)


async def write(speech, parts=PARTS, pause=0):
    """What the agent does with a reply's speech."""
    speech.start()
    for part in parts:
        speech.write(part)
        await asyncio.sleep(pause)
    speech.flush()
    speech.end()


async def heard(speech):
    pcm = b""
    async with asyncio.timeout(60):
        while (chunk := await speech.pcm.get()) is not None:
            pcm += chunk
    return " ".join(pcm.decode("utf-16-le").split())


def failures(caplog):
    """The voices that failed, and why, as the log tells it."""
    return [(line["provider"], line["component"], line["reason"]) for line in (
        dict(field.split("=") for field in record.getMessage().split()[1:])
        for record in caplog.records if record.name.endswith(".provider"))
        if line["event"] == "failed"]


def left(app, made):
    """What a reply that is over has left behind."""
    return ([server for server in made if server.opened and not server.closed],
            [task for task in asyncio.all_tasks() if task is not asyncio.current_task()],
            app.store.usage()["unsettled"])


NOTHING = [], [], 0


@pytest.mark.parametrize("pause", [0.01, 1], ids=["", "slowly written"])
@pytest.mark.parametrize("fault", [
    "none", "refuses", "hangs", "dies", "is mute", "is silent", "makes no sense", "is paused"])
@every_pair
def test_the_fallback_says_the_whole_reply(
        tmp_path, caplog, chosen, behind, native, fault, pause):
    async def scenario():
        app, voices = home(tmp_path, chosen, behind, native), {}
        if fault == "is paused":
            app.speech_health.block(chosen, "http_401", "Check the key.")

        def mark(event, *, provider, attempt=None, **fields):
            voices.setdefault(attempt, set()).add(provider)

        with providers(chosen, fault) as made:
            speech = reply(app, mark)
            writing = asyncio.create_task(write(speech, pause=pause))
            assert await heard(speech) == REPLY
            await writing
            await speech.close()
        # A paused provider's fallback says the reply from the start. OpenAI has no pause.
        first = behind if fault == "is paused" and chosen != "openai" else chosen
        last = first if fault in ("none", "is paused") else behind
        assert speech.failure is None and speech.voice.provider == last
        assert ("hedge" in voices) is (
            fault == "hangs" and chosen != behind or fault == "is silent")
        # Each event names its own provider, also a late one of a connection that lost.
        assert voices.pop("primary") == {first} and voices.pop(None, {chosen}) == {chosen}
        assert all(names == {behind} for names in voices.values())
        assert left(app, made) == NOTHING

    run(scenario())
    assert failures(caplog) == ([(chosen, "tts", WHY[fault])] if fault in WHY else [])


@pytest.mark.parametrize(("fault", "others"), [
    *((fault, fault) for fault in (
        "refuses", "hangs", "dies", "is mute", "is silent", "makes no sense")),
    ("is silent", "refuses"), ("is silent", "hangs")])
@every_pair
def test_a_reply_that_nobody_can_say_ends(
        tmp_path, caplog, chosen, behind, native, fault, others):
    async def scenario():
        app = home(tmp_path, chosen, behind, native)
        with providers(chosen, fault, others) as made:
            speech = reply(app)
            writing = asyncio.create_task(write(speech))
            assert await heard(speech) == "" and speech.failure
            # The fallback begins 3 s later at most and has 10 s to give a sound.
            assert now() < 13.1
            await writing
            await speech.close()
        assert {server.provider for server in made} == {chosen, behind}
        assert left(app, made) == NOTHING

    run(scenario())
    assert sorted(failures(caplog)) == sorted([(chosen, "tts", WHY[fault]),
                                               (behind, "tts", WHY[others])])


@pytest.mark.parametrize(("fault", "said"), [
    ("none", REPLY), (9.5, REPLY), ("is silent", ""), ("dies", "")])
@pytest.mark.parametrize(("chosen", "native"), [
    *((provider, False) for provider in PROVIDERS), ("inworld", True)])
def test_a_provider_with_nobody_behind_it_has_longer(tmp_path, chosen, native, fault, said):
    async def scenario():
        app = home(tmp_path, chosen, "none", native)
        with providers(chosen, fault) as made:
            speech = reply(app)
            await write(speech)
            assert await heard(speech) == said and bool(speech.failure) == (not said)
            assert said or now() < 10.1
            await speech.close()
        assert len(made) == 1 and left(app, made) == NOTHING

    run(scenario())


@pytest.mark.parametrize("fault", ["refuses", "hangs", "dies", "is mute", "is silent"])
@every_pair
def test_the_fallback_of_a_paused_provider_has_a_second_try(
        tmp_path, chosen, behind, native, fault):
    async def scenario():
        app = home(tmp_path, chosen, behind, native)
        app.speech_health.block(chosen, "http_401", "Check the key.")
        with providers(behind, fault) as made:
            speech = reply(app)
            await write(speech)
            assert await heard(speech) == REPLY
            # As long as it may take to connect, or to begin.
            assert now() < {"hangs": 5.1, "is silent": 3.1}.get(fault, 0.1)
            await speech.close()
        assert left(app, made) == NOTHING

    run(scenario())


@pytest.mark.parametrize("fault", ["breaks off", "falls silent"])
@every_pair
def test_a_provider_that_has_begun_is_not_said_again(tmp_path, chosen, behind, native, fault):
    async def scenario():
        app = home(tmp_path, chosen, behind, native)
        with providers(chosen, fault) as made:
            speech = reply(app)
            await write(speech)
            begun = await heard(speech)
            assert now() < 10.1  # As long as a voice may be silent.
            await speech.close()
        assert begun and REPLY.startswith(begun)
        assert speech.failure == "midstream" and len(made) == 1
        assert left(app, made) == NOTHING

    run(scenario())


@pytest.mark.parametrize("fault", ["none", "refuses", "hangs", "dies", "is silent"])
@every_pair
def test_a_slow_provider_is_heard_if_its_fallback_is_no_sooner(
        tmp_path, chosen, behind, native, fault):
    """Its first sound comes after 3.5 s, when the fallback has had half a second to connect."""
    async def scenario():
        app = home(tmp_path, chosen, behind, native)
        with providers(chosen, 3.5, fault) as made:
            speech = reply(app)
            await write(speech)
            said = await heard(speech)
            await speech.close()
        ready = fault not in ("refuses", "hangs")
        assert speech.voice.provider == (behind if ready else chosen)
        assert said == ("" if fault in ("dies", "is silent") else REPLY)
        assert left(app, made) == NOTHING

    run(scenario())


@every_pair
def test_a_sound_as_the_fallback_takes_over_is_not_heard_beside_it(
        tmp_path, chosen, behind, native):
    """Whoever wins says all of the reply, and nobody else a word."""
    app = home(tmp_path, chosen, behind, native)

    async def scenario(moment):
        """The silent provider begins so many turns of the loop after its time was over. Returns
        whether it says the reply."""
        begun = []

        async def begin():
            for _ in range(moment):
                await asyncio.sleep(0)
            made[0].fault = "none"
            made[0].tell(made[0].kept)

        def mark(event, **fields):
            if event == "tts_silent":
                begun.append(asyncio.create_task(begin()))

        with providers(chosen, "is silent") as made:
            speech = reply(app, mark)
            await write(speech)
            assert await heard(speech) == REPLY and len(begun) == 1
            await speech.close()
            await begun[0]
        assert left(app, made) == NOTHING
        return len(speech.streams) == 2 and speech.stream is speech.streams[0]

    # Early enough it says all of the reply, then the fallback does, and never both.
    assert {run(scenario(moment)) for moment in range(30)} == {True, False}


@every_pair
def test_a_reply_is_not_cut_while_its_sound_keeps_coming(tmp_path, chosen, behind, native):
    """However long a slow connection takes to bring all of it."""
    async def scenario():
        app = home(tmp_path, chosen, behind, native)
        with providers(None, "keeps one waiting") as made:
            speech = reply(app)
            await write(speech)
            assert await heard(speech) == REPLY and now() >= 18
            await speech.close()
        assert len(made) == 1 and left(app, made) == NOTHING

    run(scenario())


@every_pair
def test_providers_that_are_both_paused_are_tried_all_the_same(tmp_path, chosen, behind, native):
    async def scenario():
        app = home(tmp_path, chosen, behind, native)
        for provider in {chosen, behind} - {"openai"}:
            app.speech_health.block(provider, "http_401", "Check the key.")
        with providers(None, "none") as made:
            speech = reply(app)
            await write(speech)
            assert await heard(speech) == REPLY
            await speech.close()
        assert made[0].provider == ("openai" if "openai" in (chosen, behind) else chosen)
        assert left(app, made) == NOTHING

    run(scenario())


@pytest.mark.parametrize("fault", ["none", "hangs", "dies", "is silent"])
@every_pair
def test_a_reply_given_up_at_any_moment_leaves_nothing(tmp_path, chosen, behind, native, fault):
    app = home(tmp_path, chosen, behind, native)

    async def scenario(moment):
        """Give the reply up at this event; returns how many events it had."""
        events, due = 0, asyncio.Event()

        def mark(event, **fields):
            nonlocal events
            events += 1
            if events == moment:
                due.set()

        with providers(chosen, fault) as made:
            speech = reply(app, mark)
            writing = asyncio.create_task(write(speech))
            over = asyncio.create_task(heard(speech) if moment is None else due.wait())
            await over
            await speech.close()
            await writing
        assert left(app, made) == NOTHING
        return events

    for moment in range(1, run(scenario(None))):
        run(scenario(moment))


@pytest.mark.parametrize("fault", ["none", "refuses", "dies", "is silent"],
                         ids=lambda fault: f"OpenAI {fault}")
@every_pair
def test_a_notice_is_said_by_whoever_can(tmp_path, chosen, behind, native, fault):
    """Only OpenAI can put it into the listener's language. Without it a notice is said as it is."""
    async def scenario():
        app = home(tmp_path, chosen, behind, native)
        with providers("openai", fault) as made:
            speech = reply(app)
            speech.start()
            speech.add(NOTICE)
            speech.end()
            said = await heard(speech)
            await speech.close()
        whole = fault == "none" or chosen == behind == "openai"
        translated = behind == "openai" and whole or chosen == "openai" and fault == "none"
        assert said == ("По-русски: " if translated else "") + NOTICE and speech.failure is None
        assert left(app, made) == NOTHING

    run(scenario())


@pytest.mark.parametrize("faulty", ["nobody", "the chosen one", "both"])
@pytest.mark.parametrize("fault", ["refuses", "dies", "is silent", "makes no sense"])
@every_pair
def test_a_reminder_is_said_too(tmp_path, caplog, chosen, behind, native, fault, faulty):
    async def scenario():
        app = home(tmp_path, chosen, behind, native)
        said = reminders.synthesize(app, "Пора выключить духовку.")
        with providers(*{"nobody": (None, "none"), "the chosen one": (chosen, fault),
                         "both": (None, fault)}[faulty]) as made:
            if faulty == "both":
                with pytest.raises(AttributeError if fault == "makes no sense" else OSError):
                    await said
            else:
                assert (await said).decode("utf-16-le").strip() == "Пора выключить духовку."
        assert [server.provider for server in made] == (
            [chosen] if faulty == "nobody" else [chosen, behind])
        assert left(app, made) == NOTHING

    run(scenario())
    assert failures(caplog) == [(voice, "tts", WHY[fault]) for voice in {
        "nobody": [], "the chosen one": [chosen], "both": [chosen, behind]}[faulty]]
