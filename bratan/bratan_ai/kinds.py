"""Devices by what they have in common, such as every Sonos speaker in the kitchen.

A promise keeps that and not a list: the devices are looked up each time it is kept, so one that is
added later belongs to it by itself. The fields are those of the catalog, which come from Home
Assistant, and they are compared with what is there: no brand, room or device is known here."""

import re
from collections import Counter
from contextlib import suppress

from .context import entity_handle
from .controls import capabilities, contradictory, desired_value
from .errors import AppError
from .toolkit import NULL_STRING, STRING, object_schema

LONGEST = 160
LISTED = 20  # Names in an answer to the agent.
TEMPLATE = "template"  # Home Assistant's integration for entities made out of others.
SOME = {"type": ["array", "null"], "items": STRING, "minItems": 1, "maxItems": 32}
KIND = {
    **object_schema({
        "type": {**STRING, "description": "As in the catalog, such as light or cover."},
        "integration": {**NULL_STRING, "description": "That of the devices themselves, for a brand "
                        "or a system."},
        "device_class": NULL_STRING,
        "name": {**NULL_STRING, "description": "What only these devices have in their names or "
                 "models, such as 'desk', if nothing else tells them apart."},
        "rooms": {**SOME, "description": "Null for the whole home."},
        "except": {**SOME, "description": "Rooms, types and handles of the catalog to leave out."},
    }),
    "description": "All devices that fit this at that moment, for what the user names by its kind: "
    "'all Sonos speakers', 'the lights in the kitchen', 'the shades'. One that is added later then "
    "belongs to it by itself. Null does not narrow it: give only what the user's words say.",
}
# What to leave out of a promise once: each item is all that fits it.
PART = {"type": ["array", "null"], "minItems": 1, "maxItems": 32, "items": object_schema({
    "type": NULL_STRING, "room": NULL_STRING, "device": NULL_STRING})}


def affected_entities(entity, catalog, *, strict=True) -> list:
    """An entity and, if it is a group, all that it stands for. What of that is gone or cannot be
    changed is an AppError, or without strict left out."""
    if not entity.members:
        return [entity]  # Only a group needs the index of the whole home.
    by_id = {item.id: item for item in catalog}
    found, pending = {}, [entity]
    while pending:
        item = pending.pop()
        if item.identity in found:
            continue
        found[item.identity] = item
        for key in item.members:
            child = by_id.get(key)
            if child is not None and capabilities(child):
                pending.append(child)
            elif strict:
                raise AppError(
                    "A group's full device scope is unavailable. Choose individual devices.", 409
                )
    return list(found.values())


def single(entity, catalog) -> list:
    """The devices that an entity stands for: itself, or those of a group that are there."""
    return [item for item in affected_entities(entity, catalog, strict=False) if not item.members]


class Rooms:
    """The rooms as they are now. One that was renamed since a promise was made is known by its
    area ID."""

    def __init__(self, entities, known=()):
        self.names, self.known = {entity.area for entity in entities}, dict(known)

    def has(self, room: str, entity) -> bool:
        if room in self.names:
            return entity.area == room
        return entity.area_id == self.known.get(room)


def stands_for(items, entities, known_rooms=()) -> set[str]:
    """The identities of the devices that these rooms, types and handles stand for."""
    rooms, found = Rooms(entities, known_rooms), set()
    for entity in entities if items else ():
        if any(item == entity.domain or rooms.has(item, entity) for item in items):
            found.add(entity.identity)
        if not {entity_handle(entity), entity.id}.isdisjoint(items):
            found.update(device.identity for device in single(entity, entities))
    return found


def chosen(kind: dict, entities, known_rooms=()) -> list:
    """The devices of a kind, each by its own entity. Groups stand for others, and so does a
    template without a room, such as one switch for all lamps: it counts only if nothing else
    fits."""
    rooms, out = Rooms(entities, known_rooms), stands_for(kind.get("except"), entities, known_rooms)
    name, wanted = (kind.get("name") or "").casefold(), kind.get("rooms")
    exact = [(field, kind[field]) for field in ("integration", "device_class") if kind.get(field)]
    found = [
        entity for entity in entities
        if entity.domain == kind["type"] and not entity.members and capabilities(entity)
        and all(getattr(entity, field) == value for field, value in exact)
        and any(name in text.casefold() for text in (
            entity.name, *entity.aliases, entity.device, entity.model))
        and (not wanted or any(rooms.has(room, entity) for room in wanted))
        and entity.identity not in out
    ]
    return [entity for entity in found if entity.area or entity.integration != TEMPLATE] or found


def unclassed(kind: dict, entities, known_rooms=()) -> list:
    """What a kind with a device class leaves out only because Home Assistant tells no class of
    it, as of many speakers and covers."""
    return [entity for entity in chosen({**kind, "device_class": None}, entities, known_rooms)
            if not entity.device_class] if kind.get("device_class") else []


def checked_items(items, entities, what: str, *, only_rooms=False) -> tuple[list, dict]:
    """Rooms, types and handles as the catalog has them, with the area IDs of the rooms, or else an
    AppError with the rooms that there are."""
    if not isinstance(items, list) or not items or not all(
            isinstance(item, str) and item.strip() for item in items):
        raise AppError(f"Give {what} as a list, or null.")
    known = set() if only_rooms else {
        text for entity in entities for text in (entity.domain, entity.id, entity_handle(entity))}
    placed = Counter((entity.area, entity.area_id, entity.area_aliases)
                     for entity in entities if entity.area)
    # Inventory can put a single device into another room: that of most of its devices is meant.
    ids = {name: area_id for (name, area_id, _), _ in reversed(placed.most_common())}
    rooms = {alias.casefold(): name for name, _, aliases in placed for alias in aliases}
    rooms |= {name.casefold(): name for name in ids}
    found = []
    for item in map(str.strip, items):
        if (room := rooms.get(item.casefold())) is None and item not in known:
            raise AppError(f"{item[:80]} is not in the catalog. In {what}, give " + (
                "rooms" if only_rooms else "rooms, types or handles")
                + f" as they are there. Its rooms: {', '.join(sorted(ids)) or 'none'}.")
        found.append(room or item)
    return found, {room: ids[room] for room in found if ids.get(room)}


def checked_part(items, entities, what: str) -> set[str]:
    """The identities of the devices that these items mean, each by its type, room and handle
    together; or else an AppError."""
    if not isinstance(items, list) or not items or not all(
            isinstance(item, dict) and any(item.values()) for item in items):
        raise AppError(f"Give {what} as a list of types, rooms and devices, or null.")
    part = set()
    for item in items:
        given = [value for value in item.values() if value]
        words, ids = checked_items(given, entities, what)
        found = set.intersection(*(stands_for([word], entities, ids) for word in words))
        if not found:
            raise AppError(f"In {what}, no device is all of this: {', '.join(words)}.")
        part |= found
    return part


def checked_kind(kind: dict, entities) -> tuple[dict, dict]:
    """A kind as a promise keeps it, without what does not narrow it, and the area IDs of its
    rooms; or else an AppError that says what there is."""
    texts = {key: kind.get(key) for key in ("type", "integration", "device_class", "name")}
    if any(not isinstance(text, str) or len(text) > LONGEST
           for key, text in texts.items() if text is not None or key == "type"):
        raise AppError("Give a kind by its type, and its integration, device_class and name as "
                       "short text or null.")
    domain = texts.pop("type").strip().casefold()
    if not (alike := chosen({"type": domain}, entities)):
        types = sorted({entity.domain for entity in entities
                        if capabilities(entity) and not entity.members})
        raise AppError(f"No device of the type {domain} can be changed. There are "
                       f"{', '.join(types) or 'none'}.")
    result, ids, name = {"type": domain}, {}, " ".join((texts.pop("name") or "").split())
    for field, text in texts.items():
        if text and text.strip():
            there = {getattr(entity, field) for entity in alike} - {""}
            same = [value for value in there if value.casefold() == text.strip().casefold()]
            if not same:
                raise AppError(f"No {domain} that can be changed by itself has the {field} {text}. "
                               f"There are {', '.join(sorted(there)) or 'none'}; null takes all.")
            result[field] = same[0]
    if name:
        result["name"] = name
    for field in ("rooms", "except"):
        if kind.get(field) is not None:
            result[field], more = checked_items(kind[field], entities, field,
                                                only_rooms=field == "rooms")
            ids |= more
    if not chosen(result, entities, ids) and "except" in result:
        # A group is no device of a kind. Whoever leaves out all of them means the groups alone.
        groups = {text for entity in entities if entity.members
                  for text in (entity.id, entity_handle(entity))}
        result["except"] = [item for item in result["except"] if item not in groups]
        if not result["except"]:
            del result["except"]
    if not chosen(result, entities, ids):
        hints = [f"Without {field} there are: {', '.join(names[:LISTED])}." for field in result
                 if (names := [entity.name for entity in chosen(
                     {**result, field: None}, entities, ids)])]
        raise AppError(" ".join(["No device fits all of this now.", *(
            hints or ["Set to null what the user did not say."])]))
    return result, ids


def as_of_now(changes, entities, plan: dict, may_change) -> tuple[list, dict]:
    """What the home changes of a promise are now: (devices with what each becomes, the names of
    those that it leaves out, by the reason). One that is gone, does not take its change or may not
    change does not hold up the others. Of changes of a device that contradict each other, the one
    for the fewest devices counts, such as that of one lamp beside that of all lights, or else the
    later one."""
    known = {key: entity for entity in entities for key in (entity.id, entity_handle(entity))}
    found, asked, left = [], {}, {}
    for change in changes:
        targets, devices = change["targets"], []
        if of_a_kind := isinstance(targets, dict):
            devices = chosen(targets, entities, plan.get("rooms", ()))
            if not devices:
                left.setdefault("nothing_fits", []).append(targets.get("name") or targets["type"])
        for handle in () if of_a_kind else targets:
            there = single(known[handle], entities) if handle in known else []
            if not there:
                left.setdefault("gone", []).append(plan.get("names", {}).get(handle, handle))
            devices += there
        found.append((not of_a_kind, -len(devices), devices, change))
    for by_name, _, devices, change in sorted(found, key=lambda item: item[:2]):
        action, value = change["action"], change["value"]
        for device in devices:
            reason, desired = "cannot_do_it" if may_change(device) else "not_allowed", None
            if reason == "cannot_do_it":
                with suppress(AppError):
                    reason, desired = None, desired_value(device, action, value)
            if reason and by_name:  # Of a kind, not every device can do the same.
                left.setdefault(reason, []).append(device.name)
            if reason:
                continue
            _, actions = asked.setdefault(device.identity, (device, {}))
            for other in [*actions]:
                if other != (action, value) and contradictory([other, (action, value)]):
                    del actions[other]
            actions[action, value] = desired
    return [(device, desired) for device, actions in asked.values()
            for desired in actions.values()], {
                reason: list(dict.fromkeys(names)) for reason, names in left.items()}


def shared_start(texts: list[str]) -> str:
    """How all of these texts begin."""
    first, last = min(texts), max(texts)
    return next((first[:place] for place, (one, other) in enumerate(
        zip(first, last, strict=False)) if one != other), first)


def in_common(devices, action: str, entities) -> tuple[list[dict], list[str]] | None:
    """The largest kind of which these devices have all that there are now, if it has more than
    one, and their names: whoever named them one by one may have meant that kind. Another that is
    the same today comes with it, such as a brand beside a device class: only the user's words
    tell which of them a device that is added later belongs to."""
    named, kinds, most = {device.identity for device in devices}, [], {}
    for domain in dict.fromkeys(device.domain for device in devices):
        own = [device for device in devices if device.domain == domain]
        names = [device.name.casefold() for device in own]
        words = Counter(word for name in names for word in {*re.findall(r"\w+", name)})
        # Not every script and language parts its words: also how all these names begin and end.
        ends = shared_start(names), shared_start([name[::-1] for name in names])[::-1]
        parts = {word for word, times in words.items() if times > 1} | {
            part for end in ends if len(part := end.strip()) > 1}
        brands, classes, rooms = (sorted({*values} - {"", TEMPLATE}) for values in zip(*(
            (device.integration, device.device_class, device.area) for device in own),
            strict=True))
        for narrower in (
            {}, *({"device_class": measured} for measured in classes),
            *({"integration": brand} for brand in brands),
            *({"rooms": [room]} for room in rooms),
            *({"integration": brand, "rooms": [room]} for brand in brands for room in rooms),
            *({"name": part} for part in sorted(parts, key=lambda part: (-len(part), part))),
        ):
            kind = {"type": domain, **narrower}
            found = {entity.identity: entity.name for entity in chosen(kind, entities)
                     if action in capabilities(entity)}
            if len(found) > max(len(most), 1) and found.keys() <= named:
                kinds, most = [kind], found
            elif kinds and found.keys() == most.keys() and "name" not in kind:
                kinds.append(kind)
    return (kinds, [*most.values()]) if kinds else None
