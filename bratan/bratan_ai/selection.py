"""What a request needs of the agent's prompt, chosen before the agent reads it.

The whole prompt names every tool, rule and device, and most requests need little of that. A model
that only says how likely a statement is (typesafe.py) reads the request first: does it need these
tools, does it mean this thing at home, is it about this kind of device. The agent then gets a
short prompt with what is likely, the doubtful included. It still decides and acts by itself, and
it can ask for what is missing: more_tools for a tool, find_entities for a device.

No device, room, language or phrase is known here. The questions are made of what the tools say
they are for (Tool.purpose) and of the names in Home Assistant."""

import json
import re
from collections import Counter
from dataclasses import dataclass, field, replace

from .context import entity_handle, secondary
from .toolkit import LOOKUP, Tool

# How likely a tool, or a promise for words, has to be needed to come along: a wrong one makes the
# prompt longer, a missing one costs another round of the agent. It would not miss a memory.
LIKELY, LIKELY_MEMORY = 0.3, 0.1
# The same for devices (Questions.rows): KIND for a kind of them, THING for one whose kind is at
# least RELATED, and REPORTS for a sensor that only tells about its device, such as its battery.
KIND, THING, RELATED, REPORTS = 0.5, 0.2, 0.1, 0.4
# Besides the things that it may mean, a request gets all others of the kinds that it is about, so
# that the agent need not look for more: up to so many of each kind, and so many rows in all.
ROWS, MOST_ROWS = 40, 100
MOST_THINGS = 300  # A home with more is asked about in larger parts (things).
CLEAR, SURE = 0.7, 0.8  # What the agent is not asked about has to be clear.
AHEAD, MOST_AHEAD = 0.6, 6  # The readings that are taken before the agent asks for them.
EARLIER, LONGEST, LONGEST_EARLIER = 3, 4_000, 300  # Requests, and characters of each.
SHOWN = 0.1  # The trace leaves out what is less likely.
# Types and classes that do not tell what an entity is for: only its name does.
PLAIN = frozenset((
    "ai_task", "assist_satellite", "automation", "binary_sensor", "button", "conversation", "date",
    "datetime", "device_tracker", "duration", "enum", "event", "firmware", "identify", "image",
    "input_boolean", "input_button", "input_datetime", "input_number", "input_select",
    "input_text", "notify", "number", "problem", "remote", "restart", "running", "scene",
    "script", "select", "sensor", "stt", "switch", "tag", "text", "time", "timestamp", "todo",
    "tts", "update", "wake_word"))
FINDER = "find_entities"  # For a home tool, if the catalog may lack what the request means.
RUN_PROMISE = "run_promise"  # Also for a request that says a promise's words, without the others.
PROMISES = {"create_promise", RUN_PROMISE, "cancel_promise"}
MEMORIES = {"read_knowledge", "propose_memory"}
HANDLE = re.compile(r"entity_[0-9a-f]{20}")
SOURCE = re.compile(r'"source": "(\w+)"')


@dataclass(frozen=True)
class Selection:
    """The part of the prompt that a request needs."""

    tools: frozenset[str]
    others: frozenset[str] = frozenset()  # Those that the turn could use besides.
    entities: tuple = ()  # The rows of the catalog.
    memories: frozenset[str] = frozenset()  # Their ids.
    ahead: tuple[str, ...] = ()  # The handles of what to read before the agent starts.
    rounds: bool = True  # Whether it will likely call a tool, and then read its prompt again.
    question: bool = False  # Whether all of it is one question for a public search,
    nearby: bool = False  # and whether its answer depends on where the user is.
    likely: dict = field(default_factory=dict)  # What the model said, for the trace.

    def with_tools(self, names) -> Selection:
        """With tools that the agent asked for, and a way to the devices left out."""
        tools = self.tools | {*names, FINDER}
        return replace(self, tools=tools, others=self.others - tools, rounds=True)


@dataclass(frozen=True)
class Request:
    """The user's words, their requests before, and what the answer to the last one used: a
    follow-up may mean that."""

    text: str
    before: tuple[str, ...] = ()
    tools: frozenset[str] = frozenset()
    handles: tuple[str, ...] = ()

    def state(self, room: str | None) -> dict:
        """What the questions are about. The agent's own replies are not needed for that, and may
        hold what only its provider may get."""
        return {"message": self.text[:LONGEST],
                **({"before": list(self.before)} if self.before else {}),
                **({"speaker_room": room} if room else {})}


def read_request(text: str, messages: list[dict], observations=()) -> Request:
    """The request in its conversation: `messages`, as the agent reads them, and what the last
    turn observed, where the messages do not keep that."""
    before, last = [], ""
    for message in messages[:-1]:
        content = message["content"]
        if message["role"] == "user" and isinstance(content, str):
            before.append(content[:LONGEST_EARLIER])
            last = ""
        elif message["role"] == "user":  # An observation that the conversation keeps.
            last += " ".join(part.get("text", "") for part in content)
        elif message.get("google"):
            last += json.dumps({"source": "google_answer"})
    last += json.dumps(observations)
    return Request(text, tuple(before[-EARLIER:]), frozenset(SOURCE.findall(last)),
                   tuple(dict.fromkeys(HANDLE.findall(last))))


def related(tools, names) -> set[str]:
    """Of these tools the named ones, all with the same purposes, and what the rules of any of
    them name."""
    purposes = {tool.purpose for tool in tools if tool.name in names} - {""}
    found = [tool for tool in tools if tool.name in names or tool.purpose in purposes]
    return {tool.name for tool in tools} & {tool.name for tool in found}.union(
        *(tool.brings for tool in found))


def kind_of(entity) -> str:
    """What kind of device or measurement it is, or "" if nothing tells."""
    return next((kind.replace("_", " ") for kind in (entity.device_class, entity.domain)
                 if kind and kind not in PLAIN), "")


def things(entities) -> list[tuple[str, list]]:
    """The home as few things, each with its entities: the devices, and the entities that belong
    to none. In a home with very many of them it is what each room has of each type, or if those
    are still too many, the rooms."""
    for key in (lambda entity: (entity.area, entity.device or entity.name),
                lambda entity: (entity.area, entity.domain),
                lambda entity: (entity.area, "" if entity.area else entity.domain)):
        found = {}
        for entity in entities:
            found.setdefault(key(entity), []).append(entity)
        if len(found) <= MOST_THINGS:
            break
    return [(told(room, [name] if any(name == (entity.device or entity.name) for entity in group)
                  else [entity.name for entity in group], group), group)
            for (room, name), group in found.items()]


def told(room: str, names: list[str], group: list) -> str:
    """A thing in a few words: its names, what it is or shows, its room and its notes."""
    shown = [entity for entity in group if not secondary(entity)] or group
    called = dict.fromkeys((*names[:8], *(
        alias for entity in shown for alias in entity.aliases)))
    kinds = dict.fromkeys(
        kind_of(entity) or entity.name.removeprefix(names[0]).strip()
        or entity.domain.replace("_", " ") for entity in shown)
    facts = [("group of " if any(entity.members for entity in shown) else "")
             + ", ".join([*kinds][:6]), room,
             *dict.fromkeys(entity.note[:80] for entity in shown if entity.note)]
    return f"{', '.join(f'"{name}"' for name in called)} ({'; '.join(filter(None, facts))})"


class Questions:
    """The questions about one request, and what their answers select."""

    def __init__(self, tools: list[Tool], entities: list, *, words=(), memories=(),
                 follow_up=False, search=False):
        """`tools` are those that the turn may use, `words` what the user says for each promise
        that waits for words, `memories` rows with an id and a text. With `follow_up` there are
        earlier requests, and with `search` a public search could answer by itself."""
        self.tools, self.entities, self.memories = tools, entities, memories
        self.asked, self.about = {}, {}
        self.purposes = [*dict.fromkeys(tool.purpose for tool in tools if tool.purpose)]
        self.things = things(entities)
        self.kinds = sorted({*map(kind_of, entities)} - {""})
        self.ask("need", self.purposes,
                 "Is this necessary to do what the user asks in `message`: {}?")
        self.ask("thing", [text for text, _ in self.things],
                 "Does the user mean {} in `message`, alone or with others?")
        self.ask("kind", self.kinds,
                 "Does `message` concern this kind of device or measurement: {}?")
        self.ask("words", words,
                 "Does the user say one of these in `message`, or the same in other words: {}?")
        self.ask("memory", [memory["text"] for memory in memories],
                 "Does this matter for how to answer `message`: {}")
        self.ask("clear", [""] * follow_up,
                 "Is it clear what the user means in `message` without knowing `before`?")
        self.ask("public", [""] * search,
                 "Does `message` ask only for public information, such as news, weather, places, "
                 "products or facts, and nothing about the user's home or this assistant?")
        self.ask("lookup", [""] * search,
                 "Must an assistant who knows the current time and common facts search the web to "
                 "answer `message`?")
        self.ask("nearby", [""] * search,
                 "Does the user want this near them, or where they are now, without naming a "
                 "place?")

    def ask(self, name: str, items, text: str) -> None:
        for number, item in enumerate(items):
            self.asked[f"{name}{number}"] = {"type": "noul", "instructions": text.format(item)}
            self.about[f"{name}{number}"] = item or name

    def rows(self, answers: dict, kinds: dict, states: float) -> list[tuple]:
        """The entities that the request may mean, the likeliest first, as (score, how likely the
        thing itself is meant, entity). A thing that is meant brings its own ones, but for kinds
        that the request is not about; a kind that it is about brings all of that kind. What only
        reports on a device itself counts if the request asks what something shows, which is as
        likely as `states`."""
        found = []
        for number, (_, group) in enumerate(self.things):
            thing = answers[f"thing{number}"]
            for entity in group:
                kind = kinds.get(kind_of(entity), thing)
                score = (thing + kind) / 2
                if (kind >= KIND or thing >= THING and kind >= RELATED) and not (
                        secondary(entity) and (states < LIKELY or max(thing, kind) < REPORTS)):
                    found.append((score, thing, entity))
        found.sort(key=lambda row: -row[0])
        rows, taken = [], Counter()
        for score, thing, entity in found:
            taken[kind_of(entity)] += 1
            if thing >= THING or taken[kind_of(entity)] <= ROWS:
                rows.append((score, thing, entity))
        return rows[:MOST_ROWS]

    def complete(self, kinds: dict, rows) -> bool:
        """Whether the rows have every device of the kinds that the request surely is about."""
        about = {kind for kind, how in kinds.items() if how >= CLEAR}
        listed = {entity.identity for entity in rows}
        return bool(about) and all(
            entity.identity in listed or secondary(entity)
            for entity in self.entities if kind_of(entity) in about)

    def ahead(self, ranked, kinds: dict) -> tuple[str, ...]:
        """The handles of what the request surely asks the state of, if that is only a little: the
        things that it means, or if none of them is clear, the likeliest ones."""
        about = {kind for kind, how in kinds.items() if how >= KIND}
        likely = [(thing, entity) for score, thing, entity in ranked
                  if score >= AHEAD and (not about or kind_of(entity) in about)]
        first = [entity for thing, entity in likely if thing >= KIND] or [
            entity for _, entity in likely]
        return tuple(map(entity_handle, first)) if len(first) <= MOST_AHEAD else ()

    def select(self, answers: dict, request: Request, *, wanted=frozenset(),
               handles=()) -> Selection:
        """What to give the agent. `wanted` and `handles` are the tools and devices of something
        that already waits for the user's word: they come along whatever the answers are."""
        need = {tool.name: answers[f"need{self.purposes.index(tool.purpose)}"]
                for tool in self.tools if tool.purpose}

        def most(fact) -> float:
            """How likely the request needs one of the tools with this fact."""
            return max((need[tool.name] for tool in self.tools
                        if tool.name in need and fact(tool)), default=0)

        waits, clear = bool(wanted), answers.get("clear0", 1) >= SURE
        if not clear:  # It may go on with what the last answer was about.
            wanted, handles = wanted | request.tools, (*handles, *request.handles)
        tools = related(self.tools, wanted | {
            name for name, how in need.items() if how >= LIKELY})
        if any(how >= LIKELY for name, how in answers.items() if name.startswith("words")):
            tools |= {RUN_PROMISE} & {tool.name for tool in self.tools}
        question = (
            not waits and min(answers.get("public0", 0), answers.get("lookup0", 0)) >= CLEAR
            and (clear or "google_answer" in request.tools)
            and most(lambda tool: tool.purpose != LOOKUP) < LIKELY)
        if question:
            tools |= {tool.name for tool in self.tools if tool.purpose == LOOKUP}
        kinds = {kind: answers[f"kind{number}"] for number, kind in enumerate(self.kinds)}
        ranked = self.rows(answers, kinds, most(lambda tool: tool.home and not tool.writes))
        known = {entity_handle(entity): entity for entity in self.entities}
        entities = tuple({entity.identity: entity for entity in (
            *(known[handle] for handle in handles if handle in known),
            *(entity for _, _, entity in ranked))}.values())
        if any(tool.home for tool in self.tools if tool.name in tools) and not (
                self.complete(kinds, entities)):
            tools.add(FINDER)
        first = self.ahead(ranked, kinds) if (
            KIND <= need.get("read_home", 0) == max(need.values())) else ()
        likely = {name for name, how in need.items() if how >= KIND}
        return Selection(
            frozenset(tools), frozenset(tool.name for tool in self.tools) - tools, entities,
            frozenset(memory["id"] for number, memory in enumerate(self.memories)
                      if answers[f"memory{number}"] >= LIKELY_MEMORY),
            first, bool(tools) and not (first and likely == {"read_home"}),
            question, question and answers["nearby0"] >= KIND,
            {self.about[name]: how for name, how in sorted(
                answers.items(), key=lambda answer: -answer[1]) if how >= SHOWN})
