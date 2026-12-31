"""A turn whose prompt has only what its request seems to need: what the agent gets, what is done
before it reads anything, and what happens when the choice was wrong, late or not made at all."""

import asyncio
import json
import logging
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from bratan_ai import prompts
from bratan_ai.assistant import HomeTools, entity_handle, reply
from bratan_ai.context import catalog_context
from bratan_ai.demo import DemoHome
from bratan_ai.errors import AppError
from bratan_ai.journal import HOUSEHOLD
from bratan_ai.knowledge import Knowledge
from bratan_ai.promises import Promises
from bratan_ai.reminders import Reminders
from bratan_ai.selection import NONE
from bratan_ai.store import Store
from bratan_ai.toolkit import LOOKUP, TRANSCRIPT
from bratan_ai.tools import REGISTRY
from core_socket import Core, device, lamp, shade
from test_google_answer import ANSWER, REPLY, Luna, google, paid  # noqa: F401 - a fixture
from test_home_changes import call, change
from test_speaker import logged

WARMTH = device("sensor", "warmth", "21.5", device_class="temperature", unit_of_measurement="°C")
DAMP = device("sensor", "damp", "40", device_class="humidity", unit_of_measurement="%")
SHOWS = {"show at this moment": .95, "Example warmth": .9, "temperature": .9}
CHANGES = {"controlling devices now": .95, "light": .9, "show at this moment": .06}
PUBLIC = {"only for public information": .9, "search the web": .9, LOOKUP: .9}
CLOCK = {"now": "2026-12-30T12:00:00+00:00", "weekday": "Wednesday", "timezone": "UTC"}


class Chooser:
    """TypeSafe's part: how likely the yes to each question is, by words of the question, and how
    likely each option of a choice is, by its own."""

    def __init__(self, likely, *, chosen=True, trouble=None, error=None):
        self.likely, self.error, self.asked = likely, error, []
        self.chosen, self.trouble = lambda: chosen, lambda: trouble

    async def ask(self, state, questions):
        self.asked.append(SimpleNamespace(state=state, questions=questions))
        if self.error:
            raise self.error
        return {name: self.answer(question) for name, question in questions.items()}, {
            "questions": len(questions), "ms": 5}

    def answer(self, question):
        if question["type"] == "choice":
            shares = {option: self.likely.get(option, 0) for option in question["criteria"]}
            return {**shares, NONE: max(0, 1 - sum(shares.values()))}
        return next((how for part, how in self.likely.items()
                     if part in question["instructions"]), .01)


class Agent(Luna):
    """The agent's model beside such a chooser. It keeps what it was offered."""

    def __init__(self, store, likely=None, *calls, chooser=None, **options):
        super().__init__(store, *calls, **options)
        if chooser or likely is not None:
            self.jev = chooser or Chooser(likely)
        self.offered, self.whole, self.systems = [], [], []

    async def stream(self, items, allowed=(), *, definitions, whole=True, system_prompt=None,
                     **options):
        self.offered.append({tool["name"]: tool for tool in definitions})
        self.whole.append(whole)
        self.systems.append(system_prompt)
        async for event in super().stream(items, allowed, definitions=definitions, **options):
            yield event


def turn_tools(store, home, *, text="request", google_on=False, **options):
    knowledge = Knowledge(store)
    knowledge.set_tool("google_answer", google_on)
    home.clock_context = lambda: CLOCK
    return HomeTools(home, store, HOUSEHOLD, request_text=text, knowledge=knowledge, **options)


async def answered(model, tools, *before, text="request"):
    """The reply, and the data of its trace by label."""
    words, frames = "", {}
    async for kind, value in reply(model, tools, [*before, {"role": "user", "content": text}],
                                   debug=True):
        if kind == "delta":
            words += value
        else:
            frames.setdefault(value["label"], value["data"])
    return words, frames


def done(*words):
    return lambda items, number: list(words)


def parts(items):
    """The prompt's items as (role, text, whether the cached part ends there), without the note
    about what this home does not have."""
    found = []
    for item in items:
        content = item.get("content", "")
        found.append((item.get("role", item.get("type")), content if isinstance(content, str) else
                      content[0]["text"], "prompt_cache_breakpoint" in str(content)))
    return [part for part in found if not part[1].startswith("Unavailable tools: ")]


def rules_about(tools):
    """The rules of a short prompt with these tools: speech errors are in it without the web."""
    return f"{prompts.rules_for(tools)}\n{TRANSCRIPT}"


def told(items, prefix):
    """The data that the prompt has after these words, or None."""
    return next((json.loads(text.removeprefix(prefix)) for _, text, _ in parts(items)
                 if text.startswith(prefix)), None)


def remember(store, *texts):
    with store.connect() as db:
        db.executemany(
            "INSERT INTO memory(id,owner,body,source,created,updated,approved) "
            "VALUES(?,?,?,'manual','2026','2026',1)",
            [(f"m{number}", HOUSEHOLD, text) for number, text in enumerate(texts)])


def with_promise(store, home, said="good night"):
    """Promises, one of which waits for these words."""
    promises = Promises(store, home, Reminders(store, home))
    promises.words = lambda: [{"id": "p_1", "said": [said], "does": "Lamps off."}]
    promises.context = lambda: "Promises: p_1."
    return promises


# Without a choice.

@pytest.mark.parametrize(("chooser", "outcome", "why"), [
    (Chooser(CHANGES, chosen=False), None, None),
    (Chooser(CHANGES, trouble="No credits."), "paused", "Paused: No credits."),
    (Chooser(CHANGES, error=AppError("Late.", 504, code="timeout")), "timeout", "Late.")],
    ids=["nobody chooses", "paused", "too late"])
def test_without_a_choice_the_agent_gets_what_it_always_got(
        tmp_path, caplog, chooser, outcome, why):
    async def requests(name, **options):
        core, store = Core(lamp("on"), WARMTH), Store(tmp_path / name)
        remember(store, "The study is upstairs.")
        tools = turn_tools(store, core.home, promises=with_promise(store, core.home))
        model = Agent(store, None, change(([lamp()], "turn_off", None)), **options)
        words, frames = await answered(model, tools)
        core.home.stop()
        return words, frames, model, core.sent

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        before, now = asyncio.run(requests("before")), asyncio.run(requests("now", chooser=chooser))
    assert now[0] == before[0] and now[3] == before[3] != []
    first, second = before[2], now[2]
    assert [vars(request) for request in second.requests] == [
        vars(request) for request in first.requests]
    assert second.offered == first.offered and "more_tools" not in second.offered[0]
    assert second.whole == [True, True]
    assert parts(second.requests[0].items)[0][1] == prompts.AGENT_RULES
    assert [end for *_, end in parts(second.requests[0].items)][:5] == [
        False, False, False, True, False]  # The rules, catalog, memories and promises are cached.
    # The trace and the log tell why, and the trace also what was asked in vain.
    assert len(logged(caplog, "selection", outcome=outcome)) == bool(why)
    shown = now[1].pop("Prompt selection", {})
    assert (shown.get("model"), shown.get("error")) == ("jev-1.16.0" if why else None, why)
    assert [shown[part] for part in ("input",) if part in shown] == [
        vars(asked) for asked in chooser.asked]
    assert now[1].keys() == before[1].keys()


@pytest.mark.parametrize("options", [{"unattended": True}, {"text": ""}],
                         ids=["a promise that comes due", "no words"])
def test_nothing_is_chosen_where_nobody_asks(tmp_path, options):
    store = Store(tmp_path)
    tools = turn_tools(store, DemoHome(), text=options.get("text", "request"),
                       unattended=options.get("unattended", False))
    model = Agent(store, CHANGES, "Done.")
    asyncio.run(answered(model, tools))
    assert not model.jev.asked and tools.selection is None and model.whole == [True]


def test_without_the_catalog_nothing_is_chosen(tmp_path):
    store, home = Store(tmp_path), DemoHome()
    home.catalog = AsyncMock(side_effect=AppError("Home Assistant is away."))
    model = Agent(store, CHANGES, "Not now.")
    asyncio.run(answered(model, turn_tools(store, home)))
    assert not model.jev.asked
    assert parts(model.requests[0].items)[1][1] == (
        prompts.CATALOG_MISSING + "Home Assistant is away.")


# What the agent gets.

def test_a_request_gets_the_tools_and_devices_that_it_needs(tmp_path, caplog):
    async def scenario():
        core, store = Core(lamp("on", "desk"), lamp("on", "ceiling"), shade("open"), WARMTH,
                           device("switch", "dock", "on")), Store(tmp_path)
        remember(store, "Be brief.", "The study is upstairs.")
        store.save_default_target("light", "example_ceiling")
        store.save_default_target("cover", "example_shade")
        tools = turn_tools(store, core.home, promises=with_promise(store, core.home))
        model = Agent(store, {**CHANGES, "Example dock": .4},
                      change(([lamp("on", "desk")], "turn_off", None)))
        words, frames = await answered(
            model, tools, {"role": "user", "content": "Is it dark?"},
            {"role": "assistant", "content": "No."})
        assert words == "Example desk in_progress."
        [asked] = model.jev.asked
        assert asked.state == {"message": "request", "before": ["Is it dark?"]}
        assert '["good night"]' in str(asked.questions) and "public" not in str(asked.questions)

        first, second = model.requests
        assert first.allowed == {"control_home", "find_entities", "more_tools"}
        assert model.whole == [False, False]
        assert model.offered[0].keys() == first.allowed
        control, more = model.offered[0]["control_home"], model.offered[0]["more_tools"]
        # A strict list of some handles would make the agent take a wrong one.
        assert control == REGISTRY["control_home"].definition and "entity_" not in str(control)
        others = more["parameters"]["properties"]["names"]["items"]["enum"]
        assert "read_home" in others and not first.allowed & {*others}

        rules, catalog, memories, clock, *talk = parts(first.items)
        assert rules == ("developer", rules_about({"control_home"}), True)
        assert clock[2] and not any(end for *_, end in (catalog, memories, *talk))
        assert [text for _, text, _ in talk] == ["Is it dark?", "No.", "request"]
        assert [row["text"] for row in told(first.items, prompts.KNOWN)["memories"]] == [
            "Be brief.", "The study is upstairs."]
        home = told(first.items, prompts.CATALOG)
        assert {row[1] for row in home["entities"]} == {
            "Example desk", "Example ceiling", "Example dock"}
        assert home["defaults"] == {
            "light": entity_handle(SimpleNamespace(identity="example_ceiling"))}
        assert home["all_here"] == ["light", "switch"]
        assert home["left_out"] == {"cover": 1, "temperature": 1}
        assert not {"total", "complete", "continuation", "entity_types"} & home.keys()
        assert second.items[:len(first.items)] == first.items
        shown = frames["Prompt selection"]
        assert shown["input"] == vars(asked)
        assert (shown["model"], shown["tools"], shown["devices"]) == ("jev-1.16.0", 2, 3)
        assert shown["offered"] == ["control_home", "find_entities"]
        assert shown["others"] == sorted(others)
        assert {*shown["listed"]} == {"Example desk", "Example ceiling", "Example dock"}
        assert [*shown["likely"].items()][:4] == [
            ("control_home", .95), ("kind: light", .9), ("name: Example dock", .4),
            ("read_home", .06)]
        core.home.stop()

    with caplog.at_level(logging.INFO, "uvicorn.error"):
        asyncio.run(scenario())
    assert logged(caplog, "selection", outcome="ok", tools=2, devices=3, ahead=0, google=False)


@pytest.mark.parametrize("likely", [None, CHANGES], ids=["the whole prompt", "a choice"])
def test_a_request_without_a_room_is_about_the_speakers(tmp_path, likely):
    """The agent is told where the speaker is, whoever chooses the prompt. Who chooses is not: it is
    asked which room the request names. If none, the devices of all rooms stay, those around the
    speaker first."""
    async def scenario():
        core, store = Core(lamp("off", "one"), lamp("off", "two"),
                           device("assist_satellite", "speaker", "idle")), Store(tmp_path)
        core.home._areas = {room: {"area_id": room, "name": room.title()}
                            for room in ("attic", "study")}
        for entity_id, room in (("light.example_one", "attic"), ("light.example_two", "study"),
                                ("assist_satellite.example_speaker", "study")):
            core.home._registry[entity_id]["area_id"] = room
        model = Agent(store, likely, "Which one?")
        _, frames = await answered(model, turn_tools(
            store, core.home, speaker_entity="assist_satellite.example_speaker"))
        items = model.requests[0].items
        assert told(items, prompts.SPEAKER_ROOM) == "Study"
        rooms = [row[3] for row in told(items, prompts.CATALOG)["entities"] if row[2] == "light"]
        assert rooms == (["Study", "Attic"] if likely else ["Attic", "Study"])
        if likely:
            assert [asked.state for asked in model.jev.asked] == [{"message": "request"}]
            assert frames["Prompt selection"]["listed"] == [
                "Example two · Study", "Example one · Attic"]
        core.home.stop()

    asyncio.run(scenario())


def test_a_chat_gets_the_rules_and_the_memories(tmp_path):
    store = Store(tmp_path)
    remember(store, "The study is upstairs.")
    model, home = Agent(store, {}, "Hello!"), DemoHome()
    words, frames = asyncio.run(answered(model, turn_tools(
        store, home, promises=with_promise(store, home))))
    assert words == "Hello!" and not model.offered[0]
    assert [text.partition("\n")[0][:9] for _, text, _ in parts(model.requests[0].items)] == [
        "Reply in ", "Approved ", "Home Assi", "request"]  # The third one is the clock.
    assert not any(end for *_, end in parts(model.requests[0].items))  # It reads this only once.
    assert frames["Prompt selection"]["devices"] == 0


@pytest.mark.parametrize(("likely", "seen", "unseen"), [
    ({"good night": .9}, [prompts.WORDS, prompts.CATALOG], ["Promises: p_1.", prompts.MEMORIES]),
    ({"by itself at a later time": .9}, [prompts.WORDS, "Promises: p_1."], [prompts.MEMORIES]),
    ({"remembered for good": .9}, [prompts.MEMORIES], [prompts.WORDS, prompts.CATALOG])],
    ids=["its words", "promises", "memories"])
def test_what_a_tool_needs_to_know_comes_with_it(tmp_path, likely, seen, unseen):
    store, home = Store(tmp_path), DemoHome()
    remember(store, "The study is upstairs.")
    model = Agent(store, likely, "Fine.")
    asyncio.run(answered(model, turn_tools(store, home, promises=with_promise(store, home))))
    prompt = "\n".join(text for _, text, _ in parts(model.requests[0].items))
    assert all(part in prompt for part in seen) and not any(part in prompt for part in unseen)


def test_a_catalog_of_a_part_tells_what_it_leaves_out(tmp_path):
    async def scenario():
        core = Core(lamp("on", "desk"), lamp("on", "ceiling"), WARMTH, DAMP)
        entities, store = await core.home.catalog(), Store(tmp_path)
        chosen = [next(item for item in entities if item.name == name)
                  for name in ("Example desk", "Example damp")]
        part = catalog_context(chosen, store, home=entities)
        assert [row[1] for row in part["entities"]] == ["Example desk", "Example damp"]
        part = catalog_context(chosen[::-1], store, home=entities)
        assert [row[1] for row in part["entities"]] == ["Example damp", "Example desk"]
        assert part["all_here"] == ["humidity"]
        assert part["left_out"] == {"light": 1, "temperature": 1} and "left_out" in part["note"]
        core.home.stop()

    asyncio.run(scenario())


# When the choice was wrong.

def test_the_agent_can_have_the_tools_that_it_misses(tmp_path):
    async def scenario():
        core, store = Core(lamp("on"), WARMTH), Store(tmp_path)
        steps = [[call("more_tools", "nothing", names=["read_home"])],
                 [call("more_tools", "wrong", names="control_home")],
                 [change(([lamp()], "turn_off", None), call_id="off")], ["Off."]]
        model = Agent(store, SHOWS | {"Example warmth": .3, "temperature": .2,
                                      "controlling devices now": .1, "camera": .1},
                      call("more_tools", "more", names=["control_home", "read_home", "?"]),
                      answer=lambda items, number: steps[number - 1])
        tools = turn_tools(store, core.home)
        words, _ = await answered(model, tools)
        assert words == "Off." and core.sent
        first, second = model.requests[:2]
        assert "control_home" not in first.allowed and "control_home" in second.allowed
        assert second.allowed == first.allowed | {"control_home", "find_entities"}
        assert parts(second.items)[0][1] == rules_about(second.allowed)
        asked, given = second.items[-2:]  # The conversation of the turn goes on.
        assert asked["call_id"] == given["call_id"] == "more"
        assert json.loads(given["output"]) == {"status": "added", "tools": ["control_home"]}
        again, wrong = [json.loads(model.requests[number].items[-1]["output"])
                        for number in (2, 3)]
        assert again == wrong and "do not have yet" in again["error"]
        assert not [item for item in tools.observations if item["source"] == "more_tools"]
        assert len(model.jev.asked) == 1  # The choice is made once in a turn.
        core.home.stop()

    asyncio.run(scenario())


def test_the_way_out_closes_when_there_is_nothing_more(tmp_path):
    async def scenario():
        core, store = Core(lamp("on")), Store(tmp_path)
        everything = dict.fromkeys({tool.purpose for tool in REGISTRY.values() if tool.purpose}, .9)
        model = Agent(store, everything, "Fine.")
        await answered(model, turn_tools(store, core.home, google_on=True))
        assert "more_tools" not in model.offered[0]
        assert "read_home" in model.requests[0].allowed
        core.home.stop()

    asyncio.run(scenario())


# What waits for the user's word.

def waiting_change(tools, lamp_handle):
    tools.pending_clarification = {"question": "Which?", "targets": [lamp_handle]}


def waiting_setup(tools, lamp_handle):
    tools.pending_setup = SimpleNamespace(
        tool="update_device_setup", claimed_request_id=None, expires=float("inf"),
        context=lambda: {"device": lamp_handle})


@pytest.mark.parametrize(("wait", "tool"), [
    (waiting_change, "control_home"), (waiting_setup, "update_device_setup")])
def test_an_answer_to_a_question_keeps_what_it_is_about(tmp_path, wait, tool):
    async def scenario():
        core, store = Core(lamp("on"), WARMTH), Store(tmp_path)
        core.home.setup_mcp = object()
        tools = turn_tools(store, core.home, household_setup=True)
        wait(tools, entity_handle(SimpleNamespace(identity="example_lamp")))
        model = Agent(store, {}, "Which one?")
        await answered(model, tools)
        assert tool in model.requests[0].allowed
        assert [row[1] for row in told(model.requests[0].items, prompts.CATALOG)["entities"]] == [
            "Example lamp"]
        core.home.stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("camera", [False, True])
def test_a_card_that_waits_keeps_its_tool_and_its_devices(tmp_path, monkeypatch, camera):
    async def scenario():
        core, store = Core(lamp("on"), lamp("on", "other"), WARMTH), Store(tmp_path)
        one, other, _ = sorted(await core.home.catalog(), key=lambda item: item.domain)
        monkeypatch.setattr(
            "bratan_ai.assistant.proposal_from_receipt", lambda receipt: SimpleNamespace(
                camera=camera, entity=one, power=None, batch=((other, "off"),)))
        tools = turn_tools(store, core.home)
        tools.pending_review = {"entity": "{}"}
        await tools.catalog()
        names, handles = tools.awaited()
        assert names == {"request_camera" if camera else "control_home"}
        assert set(handles) == {entity_handle(one), entity_handle(other)}
        core.home.stop()

    asyncio.run(scenario())


# What is done before the agent reads anything.

def test_a_reading_is_in_the_prompt_already(tmp_path):
    async def scenario():
        core, store = Core(lamp("on"), WARMTH), Store(tmp_path)
        model, tools = Agent(store, SHOWS, "It is 21.5 degrees."), turn_tools(store, core.home)
        words, frames = await answered(model, tools)
        assert words == "It is 21.5 degrees."
        [request] = model.requests
        asked, given = request.items[-2:]
        assert (asked["name"], json.loads(asked["arguments"])["targets"]) == (
            "read_home", [entity_handle(SimpleNamespace(identity="example_warmth"))])
        assert asked["call_id"] == given["call_id"] and "21.5" in given["output"]
        assert not any(end for *_, end in parts(request.items[:-2]))  # One round is all it takes.
        assert [item["source"] for item in tools.observations] == ["read_home"]
        assert frames["Calls made ahead"] == [asked] and frames["Home Assistant tool results"]
        core.home.stop()

    asyncio.run(scenario())


class Speaker:
    """What a speaker would say meanwhile."""

    def __init__(self):
        self.said, self.begun = asyncio.Queue(), 0

    def prepare(self, text):
        if text:
            self.said.put_nowait(text)

    def begin(self):
        self.begun += 1

    def end(self):
        pass


@pytest.mark.parametrize("near", [False, True])
def test_a_public_question_goes_to_google_as_it_is(tmp_path, google, near):  # noqa: F811
    google.replies, store = [REPLY], paid(tmp_path)
    if near:
        store.save_settings(web_search_location="manual", web_search_city="Lyon")
    model = Agent(store, PUBLIC | {"near them": .9 * near})
    tools = turn_tools(store, DemoHome(), text="Who won?", google_on=True)
    words, frames = asyncio.run(answered(model, tools, text="Who won?"))
    assert words == ANSWER and not model.requests  # The agent has nothing to do.
    [asked] = google.requests
    assert "Who won?" in str(asked.json)
    assert ("Lyon" in str(asked.json)) is near
    assert [item["source"] for item in tools.observations] == ["google_answer"]
    assert frames["Google answer timing"] and frames["Prompt selection"]["offered"] == [
        "google_answer", "web_search"]


def test_what_google_does_not_answer_is_the_agents_again(tmp_path, google):  # noqa: F811
    google.replies, store = [503], paid(tmp_path)
    model = Agent(store, PUBLIC, call("web_search", query="won", use_default_location=False),
                  answer=done("They did."))
    tools = turn_tools(store, DemoHome(), text="Who won?", google_on=True)
    words, _ = asyncio.run(answered(model, tools))
    assert words == "They did."
    assert model.requests[0].allowed == {"web_search"}
    assert "503" in model.requests[0].items[-1]["output"]
    model.search_web.assert_awaited_once()


def test_google_gets_no_question_itself_if_settings_say_so(tmp_path):
    store = paid(tmp_path)
    store.save_settings(jev_google=False)
    model = Agent(store, PUBLIC, "Let me see.")
    tools = turn_tools(store, DemoHome(), google_on=True)
    assert asyncio.run(answered(model, tools))[0] == "Let me see."
    assert "google_answer" in model.requests[0].allowed
    assert "public information" not in str(model.jev.asked[0].questions)


@pytest.mark.parametrize("fails", [False, True])
def test_a_speaker_says_meanwhile_what_is_looked_up(tmp_path, monkeypatch, fails):
    async def scenario():
        store, speaker = paid(tmp_path), Speaker()
        written = AppError("Busy.") if fails else "Looking up the match."
        model = Agent(store, PUBLIC, "Looking up ", *([written] if fails else ["the match."]))
        tools = turn_tools(store, DemoHome(), text="Who won?", google_on=True)
        tools.aside = speaker

        async def begin(question, **options):
            """Google answers once the speaker has its words, or once there will be none."""
            if fails:
                while model.running or not model.requests:
                    await asyncio.sleep(.001)
            else:
                assert await speaker.said.get() == written
            return SimpleNamespace(stream=stream, view=lambda: {})

        async def stream():
            yield "They did."

        model.google = SimpleNamespace(begin=begin, ready=lambda: True)
        assert (await answered(model, tools, text="Who won?"))[0] == "They did."
        assert model.systems == [prompts.ANNOUNCEMENT] and model.offered == [{}]
        assert model.requests[0].items == [{"role": "user", "content": "Who won?"}]
        assert speaker.said.empty() and model.whole == [False]

    asyncio.run(asyncio.wait_for(scenario(), 20))


def test_the_words_meanwhile_are_given_up_with_the_reply(tmp_path):
    async def scenario():
        store, waiting = paid(tmp_path), asyncio.Event()
        model = Agent(store, PUBLIC, asyncio.Event())  # It never finds the words.
        tools = turn_tools(store, DemoHome(), text="Who won?", google_on=True)
        tools.aside = speaker = Speaker()

        async def begin(question, **options):
            waiting.set()
            await asyncio.Event().wait()

        model.google = SimpleNamespace(begin=begin, ready=lambda: True)
        running = asyncio.create_task(answered(model, tools))
        await waiting.wait()
        while not model.running:
            await asyncio.sleep(.001)
        running.cancel()
        with suppress(asyncio.CancelledError):
            await running
        while model.running:
            await asyncio.sleep(.001)
        assert speaker.begun and speaker.said.empty()

    asyncio.run(asyncio.wait_for(scenario(), 20))
