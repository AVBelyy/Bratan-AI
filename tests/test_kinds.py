"""Devices by what they have in common, in invented homes that have little in common themselves."""

from dataclasses import replace

import pytest
from bratan_ai.errors import AppError
from bratan_ai.kinds import as_of_now, checked_kind, chosen, in_common, unclassed
from promise_home import SWITCHED, device, handle

DIMMED = (*SWITCHED, ("brightness", "turn_on"))
COVERED = (("open", "open_cover"), ("closed", "close_cover"))
PLAYED = (("playing", "media_play"), ("paused", "media_pause"))


def named(domain, key) -> str:
    return f"{domain}.example_{key}"


def lamp(key, room="", integration="hue", **fields):
    return device(named("light", key), **{
        "name": key, "area": room, "area_id": room.lower(), "integration": integration,
        "actions": DIMMED, **fields})


def cover(key, room, device_class="shade", **fields):
    return device(named("cover", key), **{
        "name": key, "area": room, "area_id": room.lower(), "device_class": device_class,
        "actions": COVERED, **fields})


# A bridge that also shows its rooms, helpers beside it, and what no kind has: things that cannot
# be changed at all, or not from here.
BRIDGE = [
    lamp("desk", "Study"), lamp("sofa", "Lounge"), lamp("bed", "Attic", actions=SWITCHED),
    lamp("study_room", "Study", members=("light.example_desk",)),
    lamp("all_lamps", integration="group", members=(
        "light.example_study_room", "light.example_sofa")),
    lamp("evening", integration="template", name="Hue evening"),
    lamp("ceiling", "Study", "bond"), lamp("printer", "Study", "bambu", actions=()),
    device("switch.example_kettle", area="Lounge", integration="zha"),
    device("lock.example_door", area="Lounge"),
    cover("garage", "Lounge", "garage"), cover("dark_left", "Lounge", name="Dark shade left"),
    cover("dark_right", "Study", name="Dark shade right"), cover("sheer", "Study", name="Sheer"),
]
# Everything speaks one protocol: only names and models tell the things apart.
MESH = [
    lamp("eg_1", "Küche", "mqtt", name="Küchenlampe", model="TRADFRI bulb E27",
         area_aliases=("Kochecke",)),
    lamp("eg_2", "Flur", "mqtt", name="Flurlampe", model="Hue white ambiance"),
    lamp("og_1", "Büro", "mqtt", name="Schreibtischlampe", model="TRADFRI bulb GU10"),
    cover("og_2", "Büro", "shutter", name="Rollladen", device="Fenster Süd", integration="mqtt"),
    cover("eg_3", "Küche", "curtain", name="Vorhang", integration="mqtt"),
]
# Names in a script without spaces, and rooms that nobody has given.
PLAIN = [
    lamp("a", integration="switchbot", name="寝室照明"),
    lamp("b", integration="wiz", name="書斎照明"),
    lamp("c", integration="wiz", name="玄関", aliases=("入口ライト",)),
]
# A home of templates alone, as for receivers that Home Assistant knows no integration for.
RADIO = [lamp(name, integration="template") for name in ("hall", "porch")]
# In a room, a template is a device like others. The name of one room is the alias of another.
MIXED = [*RADIO, lamp("reading", "Den", "template", area_aliases=("Lounge",)),
         lamp("star", "Lounge")]
MUSIC = [device(named("media_player", name), name=name, area=room, area_id=room, integration=brand,
                actions=PLAYED, device_class=sort)
         for name, room, brand, sort in (
             ("one", "Lounge", "sonos", "speaker"), ("two", "Study", "sonos", "speaker"),
             ("tv", "Lounge", "cast", "tv"), ("pod", "Attic", "apple_tv", ""))]

HUE = {"type": "light", "integration": "hue"}
FITTING = [
    (BRIDGE, {"type": "light", "integration": "hue"}, "desk sofa bed"),
    (BRIDGE, {"type": "light", "integration": "Hue", "rooms": None, "name": None}, "desk sofa bed"),
    (BRIDGE, {"type": "light"}, "desk sofa bed ceiling"),
    (BRIDGE, {"type": "light", "name": "HUE"}, "evening"),  # If no other has it in its name.
    (BRIDGE, {"type": "light", "rooms": ["study"]}, "desk ceiling"),
    (BRIDGE, {"type": "light", "rooms": ["Study", "Attic"], "integration": "hue"}, "desk bed"),
    (BRIDGE, {"type": "light", "except": ["Study"]}, "sofa bed"),
    (BRIDGE, {"type": "light", "except": [handle("light.example_sofa"), "Attic"]}, "desk ceiling"),
    (BRIDGE, {"type": "light", "except": [handle("light.example_all_lamps")]}, "bed ceiling"),
    (BRIDGE, {"type": "light", "except": ["light.example_desk", "cover"]}, "sofa bed ceiling"),
    (BRIDGE, {"type": "cover"}, "dark_left dark_right sheer"),
    (BRIDGE, {"type": "cover", "name": " dark  SHADE "}, "dark_left dark_right"),
    (BRIDGE, {"type": "cover", "device_class": "shade", "rooms": ["Study"]}, "dark_right sheer"),
    (BRIDGE, {"type": " Switch"}, "kettle"),
    (MESH, {"type": "light", "name": "tradfri"}, "eg_1 og_1"),
    (MESH, {"type": "light", "name": "Hue"}, "eg_2"),
    (MESH, {"type": "light", "rooms": ["Kochecke", "Flur"]}, "eg_1 eg_2"),
    (MESH, {"type": "cover", "name": "süd"}, "og_2"),
    (MESH, {"type": "cover", "device_class": "curtain", "integration": "mqtt"}, "eg_3"),
    (PLAIN, {"type": "light", "name": "照明"}, "a b"),
    (PLAIN, {"type": "light", "name": "入口"}, "c"),
    (PLAIN, {"type": "light", "integration": "wiz"}, "b c"),
    (RADIO, {"type": "light", "integration": "template"}, "hall porch"),
    (MIXED, {"type": "light"}, "reading star"),
    (MIXED, {"type": "light", "rooms": ["lounge"]}, "star"),
    (MUSIC, {"type": "media_player", "integration": "sonos"}, "one two"),
    (MUSIC, {"type": "media_player", "except": ["Lounge"]}, "two pod"),
]


def names(entities) -> str:
    return " ".join(entity.id.partition(".example_")[2] for entity in entities)


@pytest.mark.parametrize(("home", "asked", "found"), FITTING)
def test_a_kind_has_the_devices_that_fit_it(home, asked, found):
    kind, rooms = checked_kind(asked, home)
    assert names(chosen(kind, home, rooms)) == found
    # Only what narrows it is kept, as the catalog writes it.
    assert None not in kind.values() and kind["type"] in {entity.domain for entity in home}
    assert not set(kind.get("rooms", ())) - {entity.area for entity in home}


@pytest.mark.parametrize(("asked", "new", "belongs"), [
    ({"type": "light", "integration": "hue"}, lamp("new", "Pantry"), True),  # In a new room too.
    ({"type": "light", "integration": "hue"}, lamp("new", "Study", "zha"), False),
    ({"type": "light", "rooms": ["Study"]}, lamp("new", "Study", "zha"), True),
    ({"type": "light", "except": ["Study"]}, lamp("new", "Study"), False),
    ({"type": "cover", "name": "dark"}, cover("new", "Attic", name="Dark blind"), True),
    ({"type": "cover", "name": "dark"}, cover("new", "Attic", name="Blind"), False),
])
def test_a_device_that_is_added_later_belongs_by_itself(asked, new, belongs):
    kind, rooms = checked_kind(asked, BRIDGE)
    before = chosen(kind, BRIDGE, rooms)
    assert chosen(kind, [*BRIDGE, new], rooms) == before + [new] * belongs


def moved(home, room, **fields):
    """The home after a change of one of its rooms."""
    return [replace(entity, **fields) if entity.area == room else entity for entity in home]


def test_a_room_keeps_its_devices_under_another_name():
    kind, rooms = checked_kind({"type": "light", "rooms": ["Study"], "except": None}, BRIDGE)
    assert rooms == {"Study": "study"}
    renamed = moved(BRIDGE, "Study", area="Den")
    assert names(chosen(kind, renamed, rooms)) == "desk ceiling"
    # Another room that has its old name since then is the one that the words mean now.
    assert names(chosen(kind, [*renamed, lamp("new", "Study", area_id="study_2")], rooms)) == "new"
    # Without the room there is nothing, also if other devices have no room at all.
    assert not chosen(kind, moved(BRIDGE, "Study", area="", area_id=""), rooms)
    spared, rooms = checked_kind({"type": "light", "except": ["Study"]}, BRIDGE)
    assert names(chosen(spared, moved(BRIDGE, "Study", area="Den"), rooms)) == "sofa bed"


def test_a_room_is_that_of_most_of_its_devices():
    """Inventory shows a single device in another room, which it keeps in Home Assistant."""
    home = [lamp("guest", "Study", area_id="attic"), *BRIDGE]
    kind, rooms = checked_kind({"type": "light", "rooms": ["Study"]}, home)
    assert rooms == {"Study": "study"} and names(chosen(kind, home, rooms)) == "guest desk ceiling"


@pytest.mark.parametrize(("asked", "problem"), [
    ({}, "Give a kind by its type"),
    ({"type": "light", "name": 5}, "Give a kind by its type"),
    ({"type": "x" * 161}, "Give a kind by its type"),
    ({"type": "climate"}, "No device of the type climate can be changed. There are cover, light, "
                          "switch."),
    ({"type": "lock"}, "No device of the type lock can be changed"),
    *[({"type": "light", "integration": helper}, "No light that can be changed by itself has the "
       f"integration {helper}. There are bond, hue; null takes all.")
      for helper in ("group", "template")],
    ({"type": "switch", "device_class": "outlet"}, "has the device_class outlet. There are none"),
    ({"type": "light", "rooms": ["Cellar"]}, "Cellar is not in the catalog. In rooms, give rooms "
     "as they are there. Its rooms: Attic, Lounge, Study."),
    ({"type": "light", "rooms": ["light"]}, "light is not in the catalog"),
    ({"type": "light", "except": ["desk"]}, "In except, give rooms, types or handles"),
    ({"type": "light", "rooms": []}, "Give rooms as a list, or null"),
    ({"type": "light", "except": "Study"}, "Give except as a list, or null"),
    ({"type": "light", "except": [" "]}, "Give except as a list, or null"),
    ({"type": "cover", "name": "roller"}, "No device fits all of this now. Without name there are: "
     "Dark shade left, Dark shade right, Sheer."),
    ({"type": "cover", "name": "sheer", "rooms": ["Lounge"]}, "No device fits all of this now. "
     "Without name there are: Dark shade left. Without rooms there are: Sheer."),
    ({"type": "cover", "rooms": ["Attic"]}, "Without rooms there are: Dark shade left"),
    ({"type": "cover", "except": ["cover"]}, "Without except there are: Dark shade left"),
    ({"type": "light", "rooms": ["Attic"], "integration": "bond"}, "Without rooms there are: "
     "ceiling."),
    ({"type": "light", "rooms": ["Attic"], "integration": "bond", "name": "desk"},
     "Set to null what the user did not say."),
])
def test_what_no_device_has_is_refused_with_what_there_is(asked, problem):
    with pytest.raises(AppError) as raised:
        checked_kind(asked, BRIDGE)
    assert problem in str(raised.value)


@pytest.mark.parametrize(("rooms", "left_out", "kept", "found"), [
    (None, "study_room", "study_room", "sofa bed"),  # «All Hue lamps, but not those of the study».
    # Without its groups there would be none: they are meant themselves, and belong to no kind.
    (["Study"], "study_room", "", "desk"),
    (["Study", "Lounge"], "all_lamps study_room", "", "desk sofa"),
    (["Study", "Lounge"], "all_lamps sofa", "sofa", "desk"),
])
def test_a_group_can_be_left_out_as_itself(rooms, left_out, kept, found):
    left_out, kept = ([handle(named("light", key)) for key in keys.split()]
                      for keys in (left_out, kept))
    kind, ids = checked_kind({**HUE, "rooms": rooms, "except": left_out}, BRIDGE)
    assert names(chosen(kind, BRIDGE, ids)) == found
    assert kind.get("except") == (kept or None)


def test_a_home_with_nothing_to_change_says_so():
    with pytest.raises(AppError, match="There are none"):
        checked_kind({"type": "light"}, [device("sensor.example_door")])
    with pytest.raises(AppError, match="Its rooms: none"):
        checked_kind({"type": "light", "rooms": ["Study"]}, RADIO)


# What a plan means now.


DOMAINS = {names([entity]): entity.domain for entity in BRIDGE}


def step(targets, action="turn_on", value=None) -> dict:
    """A change of a kind, or of the devices with these names in their entity IDs."""
    if isinstance(targets, str):
        targets = [handle(named(DOMAINS.get(key, "light"), key)) for key in targets.split()]
    return {"targets": targets, "action": action, "value": value}


ALL = {"type": "light"}
DARK, LOW = {"type": "cover", "name": "dark"}, ("brightness", 1)


def now(*steps, home=BRIDGE, blocked="", **plan) -> tuple:
    """What each device becomes, and what is left out."""
    batch, left = as_of_now(steps, home, plan, lambda entity: names([entity]) != blocked)
    found = {}
    for entity, desired in batch:
        found.setdefault(names([entity]), []).append(
            desired if isinstance(desired, str) else desired["value"])
    return found, left


@pytest.mark.parametrize(("steps", "found"), [
    # One lamp is named beside all of them, before or after.
    ([step(ALL, "turn_off"), step("desk", *LOW)],
     {"desk": [1], "sofa": ["off"], "bed": ["off"], "ceiling": ["off"]}),
    ([step("desk", *LOW), step(ALL, "turn_off")],
     {"desk": [1], "sofa": ["off"], "bed": ["off"], "ceiling": ["off"]}),
    # A smaller kind within a larger one, before or after.
    ([step(DARK, "close"), step({"type": "cover"}, "open")],
     {"dark_left": ["closed"], "dark_right": ["closed"], "sheer": ["open"]}),
    ([step({"type": "cover"}, "open"), step(DARK, "close")],
     {"dark_left": ["closed"], "dark_right": ["closed"], "sheer": ["open"]}),
    # Two that are as large: the later one.
    ([step(DARK, "close"), step(DARK, "open")], {"dark_left": ["open"], "dark_right": ["open"]}),
    # What does not contradict goes together, and the same is asked once.
    ([step("desk sofa"), step("desk", *LOW), step("desk")],
     {"desk": ["on", 1], "sofa": ["on"]}),
    # A group is its devices now, and so are the kind and a device in it.
    ([step("all_lamps", "turn_off"), step("sofa")], {"desk": ["off"], "sofa": ["on"]}),
    # An older promise may name a device by its entity ID.
    ([{"targets": ["light.example_desk"], "action": "turn_off", "value": None}], {"desk": ["off"]}),
    # Not every lamp of a kind can be dimmed.
    ([step(HUE, *LOW)], {"desk": [1], "sofa": [1]}),
])
def test_a_plan_is_worked_out_as_the_home_is_now(steps, found):
    assert now(*steps) == (found, {})


@pytest.mark.parametrize(("steps", "changed", "blocked", "left"), [
    ([step("desk gone")], "desk", "", {"gone": ["Old lamp"]}),
    ([step("desk lost lost")], "desk", "", {"gone": [handle("light.example_lost")]}),
    ([step("desk bed", *LOW)], "desk", "", {"cannot_do_it": ["bed"]}),
    ([step("desk sofa")], "sofa", "desk", {"not_allowed": ["desk"]}),
    # Of a kind, that is nothing to tell each time.
    ([step(HUE, *LOW)], "sofa", "desk", {}),
    ([step(HUE), step({"type": "cover", "name": "roller"}, "open")], "desk sofa bed", "",
     {"nothing_fits": ["roller"]}),
    ([step({"type": "fan"}), step("sofa")], "sofa", "", {"nothing_fits": ["fan"]}),
])
def test_one_device_does_not_hold_up_the_others(steps, changed, blocked, left):
    found, told = now(*steps, blocked=blocked, names={handle("light.example_gone"): "Old lamp"})
    assert (" ".join(found), told) == (changed, left)


def test_a_group_goes_on_without_a_device_that_is_gone():
    home = [entity for entity in BRIDGE if entity.id != "light.example_sofa"]
    assert now(step("all_lamps"), home=home) == ({"desk": ["on"]}, {})
    home = [entity for entity in home if entity.id != "light.example_desk"]
    everything = {handle("light.example_all_lamps"): "All"}
    assert now(step("all_lamps"), home=home, names=everything) == ({}, {"gone": ["All"]})


def test_a_large_home_is_no_exception():
    home = [lamp(f"lamp_{number}", f"Room {number % 30}") for number in range(400)]
    kind, rooms = checked_kind(HUE, home)
    found, left = now(step(kind, "turn_off"), home=home, rooms=rooms)
    assert len(found) == 400 and not left


# Devices that were named one by one.


@pytest.mark.parametrize(("home", "listed", "action", "kinds"), [
    (BRIDGE, "desk sofa bed", "turn_off", [HUE]),
    (BRIDGE, "desk sofa", "turn_off", ()),  # The third lamp is not meant.
    (BRIDGE, "desk sofa", "brightness", [HUE]),  # It cannot be dimmed.
    (BRIDGE, "desk sofa bed kettle", "turn_off", [HUE]),
    (BRIDGE, "desk sofa bed ceiling", "turn_off", [ALL]),
    (BRIDGE, "desk ceiling", "turn_off", [{"type": "light", "rooms": ["Study"]}]),
    (BRIDGE, "dark_left dark_right", "close",
     [{"type": "cover", "name": "dark shade"}]),
    (BRIDGE, "dark_left sheer", "close", ()),
    (BRIDGE, "desk", "turn_off", ()), (BRIDGE, "kettle", "turn_off", ()),
    # What a helper shows once more is no brand, but may have a name of its own.
    ([*RADIO, lamp("star"), *(lamp(f"{room}_mode", integration="template", name=f"{room} mode")
                              for room in ("lounge", "study"))],
     "lounge_mode study_mode", "turn_on", [{"type": "light", "name": "mode"}]),
    (RADIO, "hall porch", "turn_on", [ALL]),
    # One letter is no name.
    ([lamp("ava"), lamp("axel", integration="wiz"), lamp("bob")], "ava axel", "turn_on", ()),
    (PLAIN, "a b", "turn_on", [{"type": "light", "name": "照明"}]),
    (PLAIN, "b c", "turn_on", [{"type": "light", "integration": "wiz"}]),
    (MUSIC, "one tv", "pause",
     [{"type": "media_player", "rooms": ["Lounge"]}]),
    # What is the same today may part when a device is added: the user's words tell which it is.
    (MESH, "eg_1 eg_2 og_1", "turn_off",
     [{"type": "light"}, {"type": "light", "integration": "mqtt"}]),
    (MESH, "og_2 eg_3", "open",
     [{"type": "cover"}, {"type": "cover", "integration": "mqtt"}]),
    (MUSIC, "one two", "pause",
     [{"type": "media_player", "device_class": "speaker"},
      {"type": "media_player", "integration": "sonos"}]),
])
def test_a_list_may_be_all_that_there_is_of_a_kind(home, listed, action, kinds):
    devices = [entity for entity in home if names([entity]) in listed.split()]
    found, told = in_common(devices, action, home) or ((), [])
    assert len(devices) == len(listed.split()) and found == kinds
    assert set(told) <= {entity.name for entity in devices}
    assert all(len(told) == len(chosen(kind, devices)) for kind in kinds)


@pytest.mark.parametrize(("kind", "others"), [
    ({"type": "media_player", "device_class": "speaker"}, "pod"),
    ({"type": "media_player", "device_class": "speaker", "integration": "sonos"}, ""),
    ({"type": "media_player", "device_class": "tv", "except": ["Attic"]}, ""),
    ({"type": "media_player"}, ""),
])
def test_a_device_class_leaves_out_what_has_none(kind, others):
    assert [entity.name for entity in unclassed(kind, MUSIC)] == others.split()
