"""What a request needs of the agent's prompt, chosen before the agent reads it.

The whole prompt names every tool, rule and device, and most requests need little of that. A model
that only says how likely an answer is (typesafe.py) reads the request first: does it need these
tools, and which kinds of devices, which names and which rooms does it mean. The agent then gets a
short prompt with what is likely, the doubtful included. It still decides and acts by itself, and
it can ask for what is missing: more_tools for a tool, find_entities for a device.

No device, room, language or phrase is known here. The questions are made of what the tools say
they are for (Tool.purpose) and of the names and types in Home Assistant. A large home has more
names, but hardly more kinds and few more rooms, and the lamps of twenty rooms share a name."""

import json
import re
from dataclasses import dataclass, field, replace
from functools import lru_cache

from .context import entity_handle, secondary
from .toolkit import LOOKUP, Tool

# How likely a tool, or a promise for words, has to be needed to come along: a wrong one makes the
# prompt longer, a missing one costs another round of the agent.
LIKELY = 0.3
POSSIBLE = 0.05  # It can still ask for these: the names of all others only distract it.
PROBABLY, CLEAR, SURE = 0.5, 0.7, 0.8  # What the agent is not asked about has to be clear.
# The options of a choice share one whole, so each of several that are meant gets less, some very
# little. They count from MEANT, and from NOTABLE what only reports on its device, such as its
# battery. With "everything in the study", a room counts from ROOM.
MEANT, NOTABLE, ROOM = 0.02, 0.1, 0.2
MOST_OPTIONS = 250  # Of one choice: TypeSafe allows 255. More of them are more choices.
MOST_NAMES = 1_000
MOST_ROWS = 100  # Of the catalog.
MOST_AHEAD = 6  # The readings that are taken before the agent asks for them.
EARLIER, LONGEST, LONGEST_EARLIER = 3, 4_000, 300  # Requests, and characters of each,
LONGEST_FACTS = 200  # and of what is told about an option.
NONE = "none of these"
READ, CHANGE = "read_home", "control_home"  # What a request can want of a device that it means.
FINDER = "find_entities"  # With every home tool: the catalog may lack what the request means.
RUN_PROMISE = "run_promise"  # Also for a request that says a promise's words, without the others.
PROMISES = {"create_promise", RUN_PROMISE, "cancel_promise"}
MEMORIES = {"read_knowledge", "propose_memory"}
HANDLE = re.compile(r"entity_[0-9a-f]{20}")
SOURCE = re.compile(r'"source": "(\w+)"')


@dataclass(frozen=True)
class Selection:
    """The part of the prompt that a request needs."""

    tools: frozenset[str]
    others: frozenset[str] = frozenset()  # Those that the agent can still ask for.
    entities: tuple = ()  # The rows of the catalog, the likeliest first.
    ahead: tuple[str, ...] = ()  # The handles of what to read before the agent starts.
    rounds: bool = True  # Whether it will likely call a tool, and then read its prompt again.
    question: bool = False  # Whether all of it is one question for a public search,
    nearby: bool = False  # and whether its answer depends on where the user is.
    likely: dict = field(default_factory=dict)  # What the model said, for the trace.

    def with_tools(self, names) -> Selection:
        """With tools that the agent asked for."""
        tools = self.tools | {*names}
        return replace(self, tools=tools, others=self.others - tools, rounds=True)


@dataclass(frozen=True)
class Request:
    """The user's words, their requests before, and what the answer to the last one used: a
    follow-up may mean that."""

    text: str
    before: tuple[str, ...] = ()
    tools: frozenset[str] = frozenset()
    handles: tuple[str, ...] = ()

    def state(self) -> dict:
        """What the questions are about. The agent's own replies are not needed for that, and may
        hold what only its provider may get."""
        return {"message": self.text[:LONGEST],
                **({"before": list(self.before)} if self.before else {})}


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
    """Of these tools the named ones, all with the same purposes, what the rules of any of them
    name, and for devices a way to those that the catalog lacks."""
    purposes = {tool.purpose for tool in tools if tool.name in names} - {""}
    found = [tool for tool in tools if tool.name in names or tool.purpose in purposes]
    return {tool.name for tool in tools} & {tool.name for tool in found}.union(
        *(tool.brings for tool in found), [FINDER] * any(tool.home for tool in found))


def with_controls(found, entities) -> list:
    """These entities, each that cannot be changed itself, such as a scene, with what can be on the
    same device."""
    beside = {}
    for entity in entities:
        if entity.actions and entity.device_id:
            beside.setdefault(entity.device_id, []).append(entity)
    return [one for entity in found for one in (entity, *(
        () if entity.actions or secondary(entity) else beside.get(entity.device_id, ())))]


def kind_of(entity) -> str:
    """What kind of device or measurement it is."""
    return (entity.device_class or entity.domain).replace("_", " ")


def name_of(entity) -> str:
    """What it is called without its room, which another choice asks for: the device, or the entity
    if it belongs to none."""
    name = entity.device or entity.name
    return without(entity.area, name) if entity.area else name


@lru_cache(4_096)
def without(room: str, name: str) -> str:
    rest = re.sub(rf"(?<!\w){re.escape(room)}(?!\w)", " ", name, flags=re.IGNORECASE)
    rest = " ".join(rest.split()).strip(" -–—_,.:|/")
    return rest if sum(map(str.isalpha, rest)) > 2 else name


def options(entities, of, about) -> dict[str, tuple[str, str]]:
    """The options that a choice has for these entities: what `of` makes of each, in the spelling of
    the first, and what `about` tells of them besides."""
    found = {}
    for entity in entities:
        if option := of(entity):
            found.setdefault(option.casefold(), (option, {}))[1].update(
                dict.fromkeys(about(entity)))
    return {key: (option, ", ".join(filter(None, facts))[:LONGEST_FACTS])
            for key, (option, facts) in found.items()}


def units(entity) -> tuple:
    return (entity.unit or "",)


def other_names(entity) -> tuple:
    """How else a device is called: by names of its entities, and in the user's words."""
    if secondary(entity):
        return ()
    own = entity.name.casefold().startswith(entity.device.casefold())
    return (*(() if own else (entity.name,)), *entity.aliases, entity.note)


class Questions:
    """The questions about one request, and what their answers select."""

    def __init__(self, tools: list[Tool], entities: list, *, words=(), follow_up=False,
                 search=False):
        """`tools` are those that the turn may use, and `words` what the user says for each promise
        that waits for words. With `follow_up` there are earlier requests, and with `search` a
        public search could answer by itself."""
        self.tools, self.entities = tools, entities
        self.asked, self.about = {}, {}
        self.purposes = [*dict.fromkeys(tool.purpose for tool in tools if tool.purpose)]
        self.ask("need", self.purposes,
                 "Is this necessary to do what the user asks in `message`: {}?")
        self.choose("kind", options(entities, kind_of, units), "Which of these kinds of devices "
                    "and measurements does the user mean in `message`?")
        self.choose("name", options(sorted(entities, key=secondary), name_of, other_names),
                    "Which of these does the user mean in `message`?")
        self.choose("room", options(entities, lambda entity: entity.area,
                                    lambda entity: entity.area_aliases),
                    "Which room does the user name in `message`, in whatever words?")
        self.ask("elsewhere", [""] * bool(entities),
                 "Does the user mean other rooms in `message` than those that they name?")
        self.ask("everything", [""] * bool(entities),
                 "Is `message` about all devices in a room or at home, whatever their kind, or "
                 "about all but some?")
        self.ask("words", words,
                 "Does the user say one of these in `message`, or the same in other words: {}?")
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
        """A yes or no about each item."""
        for number, item in enumerate(items):
            self.asked[f"{name}{number}"] = {"type": "noul", "instructions": text.format(item)}
            self.about[f"{name}{number}"] = item or name

    def choose(self, name: str, options: dict, text: str) -> None:
        """One of the options, or none: of very many, the first ones."""
        self.about[name] = options
        told = [*options.values()][:MOST_NAMES]
        for number, start in enumerate(range(0, len(told), MOST_OPTIONS)):
            part = {option: facts or None for option, facts in told[start:start + MOST_OPTIONS]}
            self.asked[f"{name}{number}"] = {
                "type": "choice", "instructions": text, "criteria": {**part, NONE: None}}

    def shares(self, answers: dict, name: str) -> dict[str, float]:
        """How likely each option of a choice is meant, and that none of them is."""
        parts = [answers[asked] for asked, question in self.asked.items()
                 if question["type"] == "choice" and asked.rstrip("0123456789") == name]
        return {**{option.casefold(): share for part in parts for option, share in part.items()},
                NONE: min((part.get(NONE, 0) for part in parts), default=1)}

    def rows(self, answers: dict, states: float, room: str | None, defaults) -> list[tuple]:
        """The entities that the request may mean, the likeliest first, as (how likely its kind is
        meant, its name, and how well its room fits, the entity). A likely kind or name that the
        room lacks does not have to fit it. Among equals the user's `defaults` come first, then
        what is in the `room` where they speak. What only reports on a device itself counts if the
        request asks what something shows, which is as likely as `states`, or if there is nothing
        else."""
        kinds, names, rooms = (self.shares(answers, name) for name in ("kind", "name", "room"))
        if answers.get("elsewhere0", 0) >= PROBABLY:  # Everywhere but in the room that they name.
            rooms = {NONE: 1}
        everything = answers.get("everything0", 0) >= CLEAR
        found, best = [], {}
        for entity in self.entities:
            ways = (("kind", kind_of(entity).casefold()), ("name", name_of(entity).casefold()))
            kind, name = kinds.get(ways[0][1], 0), names.get(ways[1][1], 0)
            near = rooms[NONE] + (rooms.get(entity.area.casefold(), 0) if entity.area else 0)
            for way in ways:
                best[way] = max(best.get(way, 0), near)
            if everything and near >= ROOM and entity.actions and not secondary(entity):
                kind = max(kind, PROBABLY)
            if max(kind, name) >= (NOTABLE if secondary(entity) else MEANT):
                found.append((kind, name, near, entity, ways))
        if states < LIKELY:
            found = [row for row in found if not secondary(row[3])] or found
        rows = [(kind, name, max(near if how < LIKELY else near / best[way] if best[way] else 1
                                 for way, how in zip(ways, (kind, name), strict=True)
                                 if how >= MEANT), entity)
                for kind, name, near, entity, ways in found]
        # What the request tells neither the kind nor the name of counts by the other alone.
        rows.sort(key=lambda row: (-(row[0] + kinds[NONE]) * (row[1] + names[NONE]) * row[2],
                                   row[3].identity not in defaults, row[3].area != room))
        return [row for row in rows if row[2] >= MEANT][:MOST_ROWS]

    def ahead(self, ranked, answers: dict) -> tuple[str, ...]:
        """The handles of what the request surely asks the state of, if that is only a little: all
        of the kinds that it means, or what it names, or if that is too much, what is both."""
        kinds, names = (1 - self.shares(answers, name)[NONE] >= CLEAR for name in ("kind", "name"))
        here = [row for row in ranked if row[2] >= PROBABLY]
        by_kind, by_name = ([row[3] for row in here if row[number] >= NOTABLE]
                            for number in (0, 1))
        both = [entity for entity in by_kind if entity in by_name]
        for sure, found in ((kinds, by_kind), (names, by_name), (kinds and names, both)):
            if sure and 0 < len(found) <= MOST_AHEAD:
                return tuple(map(entity_handle, found))
        return ()

    def select(self, answers: dict, request: Request, *, room=None, defaults=(),
               wanted=frozenset(), handles=()) -> Selection:
        """What to give the agent. `room` is the one that the user speaks in, if that is known, and
        `defaults` the identities of their default targets. `wanted` and `handles` are the tools
        and devices of something that already waits for the user's word: they come along whatever
        the answers are."""
        need = {tool.name: answers[f"need{self.purposes.index(tool.purpose)}"]
                for tool in self.tools if tool.purpose}

        def most(fact) -> float:
            """How likely the request needs one of the tools with this fact."""
            return max((need[tool.name] for tool in self.tools
                        if tool.name in need and fact(tool)), default=0)

        waits, clear = bool(wanted), answers.get("clear0", 1) >= SURE
        if not clear:  # It may go on with what the last answer was about.
            wanted, handles = wanted | request.tools, (*handles, *request.handles)
        typed, named = (1 - self.shares(answers, name)[NONE] >= CLEAR for name in ("kind", "name"))
        unclear = (typed or named) and most(lambda tool: tool.home) < PROBABLY
        states = 1 if unclear else most(lambda tool: tool.home and not tool.writes)
        ranked = self.rows(answers, states, room, [*defaults])
        meant = [row[3] for row in ranked]
        if unclear or need.get(CHANGE, 0) >= PROBABLY:
            meant = with_controls(meant, self.entities)
        if unclear:  # It means a device, but what does it want of it?
            wanted |= {READ, *[CHANGE] * any(entity.actions for entity in meant)}
        tools = related(self.tools, wanted | {
            name for name, how in need.items() if how >= LIKELY})
        if any(how >= LIKELY for name, how in answers.items() if name.startswith("words")):
            tools |= {RUN_PROMISE} & {tool.name for tool in self.tools}
        question = (
            not waits and not named and (clear or "google_answer" in request.tools)
            and min(answers.get("public0", 0), answers.get("lookup0", 0)) >= CLEAR
            and most(lambda tool: tool.purpose != LOOKUP) < LIKELY)
        if question:
            tools |= {tool.name for tool in self.tools if tool.purpose == LOOKUP}
        possible = related(self.tools, tools | {
            name for name, how in need.items() if how >= POSSIBLE})
        known = {entity_handle(entity): entity for entity in self.entities}
        entities = tuple({entity.identity: entity for entity in (
            *(known[handle] for handle in handles if handle in known), *meant,
            *(entity for entity in self.entities if entity.domain == "person"))}.values())
        first = self.ahead(ranked, answers) if (
            PROBABLY <= need.get(READ, 0) == most(bool)) else ()
        likely = {name for name, how in need.items() if how >= PROBABLY}
        return Selection(
            frozenset(tools), frozenset(possible - tools), entities,
            first, bool(tools) and not (first and likely == {READ}),
            question, question and answers["nearby0"] >= CLEAR, self.likely(answers))

    def likely(self, answers: dict) -> dict[str, float]:
        """What the model said, for the trace, the likeliest first: tools by their names, and of a
        choice only the options that count."""
        names = {purpose: ", ".join(tool.name for tool in self.tools if tool.purpose == purpose)
                 for purpose in self.purposes}
        said = {names.get(self.about[name], self.about[name]): how
                for name, how in answers.items() if not isinstance(how, dict)}
        for name in ("kind", "name", "room"):
            said |= {f"{name}: {self.about[name][option][0]}": how
                     for option, how in self.shares(answers, name).items()
                     if option != NONE and how >= MEANT}
        return {what: round(how, 3) for what, how in sorted(said.items(),
                                                            key=lambda row: -row[1])}
