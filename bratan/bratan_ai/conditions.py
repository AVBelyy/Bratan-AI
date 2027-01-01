"""Home Assistant's own conditions and triggers: as the agent writes them, and as Home Assistant
takes them.

The agent writes JSON text with the catalog's handles. They are kept as well, since they stay with
a device when it is renamed. Home Assistant accepts a condition on any state, also one that the
device never has, so its states are compared here with those that it can have or has had.

Home Assistant evaluates every condition on a device; and, or and not are put together here. So a
sensor with an empty battery makes its own part unclear and not the rest of "any window is open".
"""

import json
import re
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from math import inf

from .context import entity_handle
from .controls import UNAVAILABLE, action_label, service_for
from .entities import THERMAL
from .errors import AppError
from .units import convert

HANDLE = re.compile(r"entity_[0-9a-f]{20}")
# An entity ID in a program or, maybe after "states.", in a template.
ENTITY = re.compile(r"(?<![\w.])(states\.)?([a-z0-9_]+\.[a-z0-9_]+)")
TEMPLATE = ("{{", "{%")
# How a template reads one device, such as states['…'].state or is_state('…', and what in the rest
# of it reads a value. Before a dot or a bracket, "states" only finds a device.
READ = re.compile(rf"\w+[\s.(\['\"]+({HANDLE.pattern})['\"\]\s]*(?:\.\w+)?")
VALUE = re.compile(r"state(?!s\s*[.\[]|\.last_)|attributes")
LONGEST = 4000
EXAMPLES = {"event": '{"trigger": "state", "entity_id": "entity_…"}'}
EXAMPLE = '{"condition": "state", "entity_id": "entity_…", "state": "on"}'
PLACES = {"person", "device_tracker"}  # Their states are zones, by name.
PLAYER_ON = ("on", "playing", "paused", "idle", "buffering")  # What it calls on of a player.
RESTING = ("off", "open", "closed")  # States that a device keeps without power.
LOGIC = ("and", "or", "not")
ELSEWHERE = {"area_id", "device_id", "floor_id", "label_id"}  # Targets the agent does not know.
# Triggers on what a state shows as well. A state is still there after a restart, an event is not.
STATEFUL = {"numeric_state", "sun", "template", "time", "zone"}
HISTORY = timedelta(days=10)  # What Home Assistant's recorder keeps unless told otherwise.


def listed(value) -> list:
    return value if isinstance(value, list) else [] if value is None else [value]


def nodes(program):
    """Every object in a program, however deep."""
    if isinstance(program, dict):
        yield program
        program = list(program.values())
    if isinstance(program, list):
        for item in program:
            yield from nodes(item)


def kind(node) -> str | None:
    """What a condition or trigger is, such as state or numeric_state."""
    return next((node[key] for key in ("condition", "trigger", "platform")
                 if isinstance(node.get(key), str)), None) if isinstance(node, dict) else "template"


def parse(text, what: str) -> dict:
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= LONGEST:
        raise AppError(f"Write {what} as JSON text of at most {LONGEST:,} characters.")
    if text.lstrip().startswith(TEMPLATE):
        return {"condition": "template", "value_template": text.strip()}
    program = None
    with suppress(ValueError):
        program = json.loads(text)
    if isinstance(program, list) and len(program) == 1:
        [program] = program
    if not isinstance(program, dict) or None in map(
            kind, [program] if what == "event" else split(program)[1]) or any(
            isinstance(value, (dict, list)) for node in nodes(program) if kind(node)
            for name in ("entity_id", "state", "to", "from") for value in listed(node.get(name))):
        raise AppError(f"Write {what} as Home Assistant's JSON, each part with its type, such as "
                       f"{EXAMPLES.get(what, EXAMPLE)}.")
    return program


def numeric(value) -> bool:
    try:
        float(value)
    except TypeError, ValueError:
        return False
    return True


def changed_at(entity) -> float:
    """When an entity's state changed last, as far as Home Assistant told."""
    return datetime.fromisoformat(entity.changed).timestamp() if entity.changed else 0.0


def limits(condition) -> tuple[float, float] | None:
    """The numbers between which a condition holds, if it has both."""
    if kind(condition) != "numeric_state" or "value_template" in condition:
        return None
    ends = condition.get("above"), condition.get("below")
    return (float(ends[0]), float(ends[1])) if all(map(numeric, ends)) else None


def about_absence(program) -> bool:
    """Whether a program asks if a device is there at all."""
    return any(UNAVAILABLE.intersection(map(str, listed(node.get(key))))
               for node in nodes(program) for key in ("state", "to", "from"))


def branches(node) -> tuple[str, list] | None:
    """What a condition puts together, with its logic, written in any of Home Assistant's ways;
    None for one that Home Assistant evaluates."""
    if isinstance(node, list):
        return "and", node
    if not isinstance(node, dict) or "enabled" in node:
        return None
    if isinstance(node.get("condition"), list):
        return "and", node["condition"]
    for logic in LOGIC:
        if node.get("condition") == logic:
            return logic, listed(node.get("conditions"))
        if logic in node:
            return logic, listed(node[logic])
    devices = node.get("entity_id")
    if isinstance(devices, list):
        return ("or" if node.get("match") == "any" else "and",
                [{**node, "entity_id": device} for device in devices])
    return None


def split(condition) -> tuple:
    """A condition as (logic, parts), each part the same or a number, and what the numbers stand
    for: the conditions that Home Assistant evaluates."""
    leaves = []

    def part(node):
        if (found := branches(node)) is None:
            leaves.append(node)
            return len(leaves) - 1
        logic, parts = found
        if not parts:
            raise AppError(f"Give {logic} its conditions.")
        return logic, [part(item) for item in parts]

    return part(condition), leaves


def truth(tree, values: list) -> bool | None:
    """What the parts make together, None for unclear."""
    if isinstance(tree, int):
        return values[tree]
    logic, parts = tree
    found = {truth(part, values) for part in parts}
    decisive = logic != "and"  # One false part settles an and, one true part the others.
    result = decisive if decisive in found else None if None in found else not decisive
    return result if logic != "not" or result is None else not result


def alternatives(tree, programs: list) -> list:
    """What counts by itself each time it turns true: the parts of an "or" that say the same kind
    of thing about different devices, such as any window, or else the whole condition."""
    if isinstance(tree, int) or tree[0] != "or":
        return [tree]

    def leaves(part):
        return [programs[part]] if isinstance(part, int) else [
            leaf for item in part[1] for leaf in leaves(item)]

    parts = [leaves(part) for part in tree[1]]
    kinds = {tuple(map(kind, part)) for part in parts}
    devices = {frozenset(HANDLE.findall(json.dumps(part))) for part in parts}
    return tree[1] if len(kinds) == 1 and len(devices) == len(parts) else [tree]


class Conditions:
    """A home's conditions and triggers, by its catalog."""

    def __init__(self, home, entities):
        self.home = home
        self.entities = {entity_handle(entity): entity for entity in entities}
        self.handles = {entity.id: handle for handle, entity in self.entities.items()}
        self.past = {}  # What the recorder told of an entity, by its ID.

    def handles_in(self, program) -> list[str]:
        return list(dict.fromkeys(HANDLE.findall(json.dumps(program))))

    def entity_id(self, handle: str) -> str:
        """A device that is gone keeps its handle, which Home Assistant does not know."""
        return self.entities[handle].id if handle in self.entities else handle

    def native(self, program) -> dict:
        """The program with entity IDs, as Home Assistant takes it."""
        return json.loads(HANDLE.sub(lambda match: self.entity_id(match[0]), json.dumps(program)))

    async def written(self, text, what: str) -> tuple[dict | None, dict | None]:
        """What the agent wrote, as it is kept: with handles, and with thresholds in the units
        that Home Assistant uses. Or None and what the agent must correct."""
        program = parse(text, what)
        if what == "becomes_true" and any("for" in node for node in nodes(program)):
            raise AppError("Give lasting, not for, for how long it must stay true.")
        if what == "event" and self.stateful(program):
            raise AppError("Use becomes_true or at for this: they also work after a restart.")
        if any(kind(part) in ("time", "sun") and "after" in part and "before" not in part
               and (what == "only_if" or part is not program) for part in split(program)[1]):
            raise AppError("after alone ends at midnight. Give before too, such as the morning.")
        program = json.loads(ENTITY.sub(
            lambda match: (match[1] or "") + self.handles.get(match[2], match[2]),
            json.dumps(program, ensure_ascii=False)))
        for node in nodes(program):
            if ELSEWHERE & node.keys():
                raise AppError(f"In {what}, name devices by entity_id with catalog handles.")
            for entity in listed(node.get("entity_id")):
                if entity not in self.entities:
                    raise AppError(f"In {what}, {str(entity)[:80]} is not in the catalog. Use its "
                                   "exact handles.")
        if any(handle not in self.entities for handle in self.handles_in(program)):
            raise AppError(f"In {what}, a handle is not in the catalog.")
        if what == "event" and kind(program) == "state" and not program.keys() & {
                "to", "from", "attribute"}:
            program["to"] = None  # A change of the state, not of an attribute alone.
        self.use_home_units(program)
        answer = self.other_event(program, what) or await self.never(program)
        self.widen(program)
        return program, answer

    @staticmethod
    def stateful(trigger: dict) -> bool:
        """Whether a condition can say the same."""
        return kind(trigger) in STATEFUL or (
            kind(trigger) == "state" and "attribute" not in trigger
            and (trigger.get("to") is None) != (trigger.get("from") is None))

    def as_written(self, program) -> str:
        """A program that is kept, as the agent would write it."""
        program = json.loads(json.dumps(program))
        self.use_home_units(program, back=True)
        return json.dumps(program, ensure_ascii=False)

    def use_home_units(self, program, *, back=False) -> None:
        """The agent knows measurements in the units of Settings, Home Assistant in its own.
        `back` turns what is kept into the agent's again, without a device that is gone."""
        for node in nodes(program):
            texts = [value for value in node.values()
                     if isinstance(value, str) and any(mark in value for mark in TEMPLATE)]
            compared = [handle for handle in listed(node.get("entity_id"))
                        if handle in self.entities]
            for handle in () if back else self.valued(" ".join(texts), compared):
                if shown := self.entities[handle].shown_unit:
                    raise AppError(f"A template reads {self.entities[handle].name} in {shown}. "
                                   "Use numeric_state, which takes the catalog's unit.")
            if texts or kind(node) != "numeric_state":
                continue
            changes = {self.conversion(self.entities[handle], node.get("attribute"))
                       for handle in compared}
            if len(changes) > 1:
                raise AppError("Compare devices with different units in separate conditions.")
            for unit, to, device_class in changes:
                unit, to = (to, unit) if back else (unit, to)
                for name in ("above", "below"):
                    if unit != to and numeric(node.get(name)):
                        node[name] = convert(float(node[name]), unit, to, device_class)

    def valued(self, template: str, compared: list) -> list[str]:
        """The devices of which a template may read the value, for which the unit counts. It does
        not for since when a device is as it is, nor for one whose unit is the agent's too."""
        rest = READ.sub(lambda read: read[0] if self.entities[read[1]].shown_unit else "",
                        template)
        return [*HANDLE.findall(rest), *compared] if VALUE.search(rest) else []

    def widen(self, program) -> None:
        """What people call one state can be several: who is at work is not at home either, and a
        television that is playing is on."""
        zones = [zone.name for zone in self.entities.values()
                 if zone.domain == "zone" and zone.id != "zone.home"]
        for node in nodes(program):
            wanted, more = listed(node.get("state")), ()
            domains = {self.entities[handle].domain for handle in listed(node.get("entity_id"))}
            if kind(node) != "state" or node.get("attribute"):
                continue
            if "not_home" in wanted and domains <= PLACES:
                more = zones
            elif "on" in wanted and domains == {"media_player"}:
                more = PLAYER_ON
            if set(more) - {*wanted}:
                node["state"] = [*dict.fromkeys([*wanted, *more])]

    def conversion(self, entity, attribute) -> tuple:
        """The unit of a value for the agent, that for Home Assistant, and its device class."""
        if attribute is None:
            return ((entity.unit, entity.shown_unit, entity.device_class) if entity.shown_unit
                    else (None, None, None))
        units = self.home.units
        if entity.domain in THERMAL and "temperature" in str(attribute):
            shown = units.home_temperature
            if units.told(shown) != shown:
                return units.told(shown), shown, "temperature"
        return None, None, None

    def other_event(self, program, what: str) -> dict | None:
        """What to tell the agent of a kind of event that an event entity, such as a button, does
        not have. It shows when its last event was, and the kind in an attribute, which stays the
        same when an event of that kind follows: Home Assistant's own trigger knows that."""
        for node in nodes(program):
            for handle in listed(node.get("entity_id")):
                entity = self.entities[handle]
                if entity.domain != "event":
                    continue
                if what != "event" or node.keys() & {"from", "attribute"}:
                    raise AppError(f"{entity.name} is an event. Give event the trigger "
                                   "event.received with its target and options.event_type.")
                wanted = listed((program.get("options") or {}).get("event_type"))
                if entity.options and not {*map(str, wanted)} <= {*entity.options}:
                    return self.unknown(entity, entity.options)
        return None

    @staticmethod
    def unknown(entity, states) -> dict:
        return {"status": "unknown_state", "device": entity.name, "states": sorted(states)[:20],
                "note": "Nothing was created: the device never had this state. Use one of these, "
                "or ask. A template condition takes any other."}

    async def never(self, program) -> dict | None:
        """What to tell the agent of a state that its device never has."""
        for node in nodes(program):
            if kind(node) != "state" or node.get("attribute"):
                continue
            wanted = {value for key in ("state", "to", "from")
                      for value in map(str, listed(node.get(key)))
                      if not value.lstrip().startswith(TEMPLATE)}
            for handle in listed(node.get("entity_id")):
                entity = self.entities[handle]
                known = await self.known_states(entity, wanted)
                if known is not None:
                    return self.unknown(entity, known)
        return None

    async def known_states(self, entity, wanted: set) -> set | None:
        """The states that an entity can have or has had, if one of those wanted is not among
        them: from its options, Home Assistant's list for its type, the zones and the recorder."""
        known = {*entity.options, entity.state} | UNAVAILABLE
        if entity.domain in PLACES:
            known |= {zone.name for zone in self.entities.values() if zone.domain == "zone"}
        if wanted <= known or numeric(entity.state) and all(map(numeric, wanted)):
            return None
        known |= await self.named_states(entity.domain)
        if wanted <= known:
            return None
        known.update(state for state, _ in await self.recorded(entity))
        return None if wanted <= known else known - UNAVAILABLE

    async def named_states(self, domain: str) -> set[str]:
        """The states that Home Assistant has a name for, such as open and closed."""
        names = await self.ask("frontend/get_translations", language="en",
                               category="entity_component", integration=[domain])
        return {name.rpartition(".")[2] for name in names.get("resources") or {}
                if ".state." in name and ".state_attributes." not in name}

    async def changing_back(self, trigger) -> list:
        """The devices in a trigger on any change that change between named states: such as a
        door, for which it comes due when it opens and when it closes. A count has no names."""
        if kind(trigger) != "state" or any(map(trigger.get, ("to", "from", "attribute"))):
            return []
        devices = [self.entities[handle] for handle in listed(trigger.get("entity_id"))]
        return [device for device in devices if device.domain != "event" and (
            device.options or device.state in await self.named_states(device.domain))]

    async def recorded(self, entity, *others) -> list[tuple[str, float]]:
        """The states that an entity has had, and since when, as far as the recorder tells. It is
        asked for the others at the same time."""
        if wanted := [item.id for item in (entity, *others) if item.id not in self.past]:
            rows = await self.ask(
                "history/history_during_period", entity_ids=wanted,
                start_time=(datetime.now(UTC) - HISTORY).isoformat(), minimal_response=True,
                no_attributes=True, significant_changes_only=False)
            for entity_id in wanted:
                self.past[entity_id] = [(str(row.get("s"))[:100], row.get("lu", 0.0))
                                        for row in rows.get(entity_id) or []]
        return self.past[entity.id]

    async def often_away(self, entity) -> bool:
        """Whether a device goes away for hours and comes back, as a television that is off."""
        times, since = 0, None
        for state, moment in await self.recorded(entity):
            if state == "unavailable":
                since = since or moment
            elif since:
                times, since = times + (moment - since > 3600), None
        return times > 1

    def told_by(self, condition):
        """The one device whose state alone decides a condition, if there is one."""
        handles = self.handles_in(condition)
        alone = (kind(condition) in ("state", "numeric_state") and len(handles) == 1
                 and not condition.keys() & {"attribute", "value_template"})
        return self.entities[handles[0]] if alone else None

    async def last_word(self, entity) -> tuple[str | None, float]:
        """What a device that is away now told last, and since when it is away. The recorder is some
        seconds behind: until it has the present state too, there may have been another word."""
        word, gone, heard = None, inf, 0.0
        for state, heard in await self.recorded(entity):
            word, gone = (word, min(gone, heard)) if state in UNAVAILABLE else (state, inf)
        return word if heard > changed_at(entity) - 0.001 else None, gone

    async def is_already(self, entity, desired) -> bool:
        """Whether a device that is away is what it shall become, by its last word: a television
        may be away while it is off. That does not hold for what needs power, such as light."""
        return (entity.state in UNAVAILABLE and desired in RESTING
                and (await self.last_word(entity))[0] == desired)

    async def held_before(self, condition, since: float) -> bool | None:
        """Whether a condition held when its device, which is away now, last told. None if it is
        not away or nobody knows, and if it went away before this moment: its battery may be
        empty. But one that is often away, such as a television that is off, is believed."""
        device = self.told_by(condition)
        if device is None or device.state not in UNAVAILABLE or about_absence(condition):
            return None
        word, gone = await self.last_word(device)
        if word is None or gone < since and not await self.often_away(device):
            return None
        if kind(condition) == "state":
            return word in map(str, listed(condition.get("state")))
        ends = condition.get("above", "-inf"), condition.get("below", "inf")
        return (float(ends[0]) < float(word) < float(ends[1])
                if all(map(numeric, (word, *ends))) else None)

    async def as_told(self, conditions: list, values: list, since=-inf) -> list[bool | None]:
        """The values, but of a device that is away, what it told last."""
        before = [await self.held_before(condition, since) for condition in conditions]
        return [value if told is None else told
                for value, told in zip(values, before, strict=True)]

    async def unseen(self, condition) -> str | None:
        """What to tell the agent of a device that has long not been in the state it shall wait
        for: it may be the wrong one of two, or have another word for it. People can be away for
        long."""
        entity, wanted = self.told_by(condition), {*map(str, listed(condition.get("state")))}
        if (entity is None or entity.domain in PLACES or entity.state in wanted
                or kind(condition) != "state"):
            return None
        seen = {state for state, _ in await self.recorded(entity)}
        if not seen or seen & wanted:
            return None
        return (f"{entity.name} has only been {', '.join(sorted(seen)[:20])} in the last "
                f"{HISTORY.days} days. If another device or state fits better, correct it with "
                "replaces.")

    async def used(self, entity, desired, *others) -> bool:
        """Whether a device, as far as is known, has lately been anything else than away and what
        it shall become."""
        same = UNAVAILABLE | {action_label(desired)}
        if entity.state not in same:
            return True
        seen = {state for state, _ in await self.recorded(entity, *others)}
        return not seen or not seen <= same

    async def instead(self, entity, desired) -> list:
        """The devices like this one in its room that people use, if they do not use this one: a
        television may have two entities, one of them dead."""
        if not entity.area or await self.used(entity, desired):
            return []
        alike = []
        for other in self.entities.values():
            if (other.domain, other.area) == (entity.domain, entity.area) and other != entity:
                with suppress(AppError):
                    service_for(other, desired)
                    alike.append(other)
        return [other for other in alike if await self.used(other, desired, *alike)]

    async def ask(self, command: str, **fields) -> dict:
        """The result of one command, empty if Home Assistant has none, as without a recorder."""
        [answer] = await self.home.questions([{"type": command, **fields}])
        return answer.get("result") or {}

    async def values(self, conditions: list) -> list[bool | None]:
        """Whether each condition holds now, None where a device is not there to tell. An AppError
        has Home Assistant's words for why it does not take one."""
        answers = await self.home.questions([
            {"type": "test_condition", "condition": self.native(condition)}
            for condition in conditions])
        values = []
        for condition, answer in zip(conditions, answers, strict=True):
            result = answer.get("result") or {}
            problem = (answer.get("error") or {}).get("message") or "; ".join(
                map(str, result.get("template_errors") or ()))
            absent = any(self.entities[handle].state in UNAVAILABLE
                         for handle in self.handles_in(condition) if handle in self.entities)
            if problem and not (absent and self.valid(answer)):
                raise self.refusal(problem)
            values.append(None if problem else result.get("result") is True)
        return values

    @staticmethod
    def valid(answer: dict) -> bool:
        """Whether only the present state of a device is in the way of an answer."""
        return (answer.get("error") or {}).get("code") != "invalid_format"

    async def holds(self, condition) -> bool:
        """Whether a condition holds now, as far as its devices tell."""
        tree, leaves = split(condition)
        return truth(tree, await self.as_told(leaves, await self.values(leaves))) is True

    async def check_trigger(self, trigger) -> None:
        verdict = await self.ask("validate_config", triggers=[self.native(trigger)])
        verdict = verdict.get("triggers") or {}
        if not verdict.get("valid"):
            raise self.refusal(verdict.get("error") or "It is not a trigger.")

    @staticmethod
    def refusal(problem: str) -> AppError:
        return AppError(f"Home Assistant does not take this: {problem[:500]}")
