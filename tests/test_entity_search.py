import asyncio
import json

import pytest
from bratan_ai.assistant import HomeTools
from bratan_ai.context import SECONDARY_NOTE, catalog_context, entity_handle
from bratan_ai.entities import Entity, entity_from_state
from bratan_ai.entity_search import same_word
from bratan_ai.store import Store
from test_discovery import Home


def sensor(suffix, name, device_class="", **fields):
    entity_id = ".".join(("sensor", "example_" + suffix))
    return Entity(entity_id, suffix, name, "1", area="Bedroom", area_id="bedroom",
                  device_class=device_class, **fields)


def shade(suffix="lounge_shade", name="Lounge shade", area="Living Room", **fields):
    entity_id = ".".join(("cover", "example_" + suffix))
    return Entity(entity_id, suffix, name, "open", area=area, device=name, model="S-100",
                  integration="zha", device_class="shade",
                  actions=(("open", "open_cover"), ("closed", "close_cover")), **fields)


def found(tmp_path, entities, **arguments):
    tools = HomeTools(Home(*entities), Store(tmp_path), "reader")
    query = {"query": None, "room": None, "entity_type": None, "device_class": None,
             "device": None, "offset": None, **arguments}
    return asyncio.run(tools.run("find_entities", query))


def test_registry_category_reaches_the_entity():
    state = {"entity_id": "sensor.example_shade_battery", "state": "80", "attributes": {}}
    entity = entity_from_state(state, {"id": "r1", "entity_category": "diagnostic"})
    assert entity.category == "diagnostic" and entity.actions == ()
    plain = entity_from_state(state, {"id": "r1"})
    assert plain.category == ""


@pytest.mark.parametrize(("device", "via"), [
    ({"via_device_id": "hub"}, "Hall bridge"),
    ({"via_device_id": "named hub"}, "My bridge"),  # As the user calls it.
    ({"via_device_id": "gone"}, ""),
    ({"via_device_id": None}, ""),
    ({}, ""),
])
def test_an_entity_knows_what_its_device_is_connected_through(device, via):
    devices = {"d1": {"name": "Shade", **device}, "hub": {"name": "Hall bridge"},
               "named hub": {"name": "Bridge 0815", "name_by_user": "My bridge"}}
    state = {"entity_id": "cover.example_shade", "state": "open", "attributes": {}}
    entity = entity_from_state(state, {"id": "r1", "device_id": "d1"}, devices)
    assert (entity.device, entity.via) == ("Shade", via)


def test_catalog_lists_device_details_once_and_shortens_read_only_diagnostics(tmp_path):
    cover = shade()
    battery = Entity("sensor.example_lounge_battery", "battery", "Lounge shade Battery", "80",
                     unit="%", area="Living Room", device="Lounge shade", model="S-100",
                     integration="zha", device_class="battery", dashboard=("home/shades",),
                     category="diagnostic")
    named = Entity("sensor.example_lounge_signal", "signal", "Lounge shade Signal", "-60",
                   device="Lounge shade", model="S-100", integration="zha",
                   aliases=("Blind signal",), category="diagnostic")
    siren = sensor("siren", "Siren heard", device="Siren heard", integration="matter",
                   via="Hall camera")
    data = catalog_context([cover, battery, named, siren], Store(tmp_path))
    assert data["devices_columns"] == ["model", "integration", "connected_via"]
    assert data["devices"] == {"Lounge shade": ["S-100", "zha", ""],
                               "Siren heard": ["", "matter", "Hall camera"]}
    rows = {row[0]: row for row in data["entities"]}
    assert rows[entity_handle(cover)] == [
        entity_handle(cover), "Lounge shade", "cover", "Living Room", "Lounge shade",
        "shade", None, ["open", "close"]]
    # Someone named it: an annotated entity keeps its full row.
    assert rows[entity_handle(named)][8] == {"aliases": ["Blind signal"]}
    assert data["secondary_columns"] == ["handle", "name", "device", "device_class"]
    assert data["secondary"] == [
        [entity_handle(battery), "Lounge shade Battery", "Lounge shade", "battery"]]
    assert data["secondary_note"] == SECONDARY_NOTE
    assert data["complete"] and data["included"] == data["total"] == 4
    assert list(data)[-5:] == ["devices", "entities", "secondary_columns", "secondary",
                              "secondary_note"]


def test_devices_that_disagree_keep_details_on_each_row(tmp_path):
    hub = Entity("light.example_hub", "hub", "Hub light", "on", device="Hub", model="H1",
                 integration="hue", via="Router")
    other = Entity("sensor.example_hub", "hub-sensor", "Hub sensor", "1", device="Hub", model="H1",
                   integration="matter")
    data = catalog_context([hub, other], Store(tmp_path))
    assert "devices" not in data and "secondary" not in data
    assert [row[8] for row in data["entities"]] == [
        {"model": "H1", "integration": "hue", "connected_via": "Router"},
        {"model": "H1", "integration": "matter"}]


def test_search_returns_full_metadata_for_short_catalog_rows(tmp_path):
    battery = sensor("shade_battery", "Lounge shade Battery", "battery", unit="%",
                     device="Lounge shade", category="diagnostic")
    result = found(tmp_path, [battery], query="battery")
    assert result["query_match"] == "all"
    assert result["matches"][0]["unit"] == "%"
    assert result["matches"][0]["matched_words"] == ["battery"]


@pytest.mark.parametrize(("query", "first", "how"), [
    ("siren hall camera", "Siren heard", "all"),
    ("hall camera", "Hall camera", "all"),  # The camera itself, before what hangs on it.
    ("siren porch camera", "Siren heard", "some"),
])
def test_a_device_is_found_by_the_hub_it_is_connected_through(tmp_path, query, first, how):
    siren = sensor("siren", "Siren heard", device="Siren heard", via="Hall camera")
    camera = Entity("camera.example_hall", "hall", "Hall camera", "idle", device="Hall camera")
    result = found(tmp_path, [siren, camera, sensor("clock", "Clock")], query=query)
    assert (result["matches"][0]["name"], result["query_match"]) == (first, how)
    assert {row["name"]: row["connected_via"] for row in result["matches"]} == {
        "Siren heard": "Hall camera", "Hall camera": ""}


def test_every_listed_word_finds_its_entities_and_both_rank_first(tmp_path):
    temperature = sensor("room_temperature", "Room Temperature", "temperature")
    humidity = sensor("room_humidity", "Room Humidity", "humidity")
    both = sensor("climate", "Temperature and humidity", "")
    other = sensor("pressure", "Pressure", "pressure")
    result = found(tmp_path, [other, temperature, humidity, both], query="temperature humidity")
    names = [match["name"] for match in result["matches"]]
    assert result["query_match"] == "all" and result["total"] == 3
    assert names[0] == "Temperature and humidity"
    assert set(names[1:]) == {"Room Temperature", "Room Humidity"}


def test_plurals_and_inflections_match_without_language_rules():
    for query, word in (("curtains", "curtain"), ("lights", "light"), ("temp", "temperature"),
                        ("batteries", "battery"), ("fans", "fan"), ("шторы", "штора")):
        assert same_word(query, word) and same_word(word, query)
    for query, word in (("the", "thermostat"), ("hum", "humidity"), ("in", "living"),
                        ("lamp", "camera")):
        assert not same_word(query, word)


def test_rare_words_and_own_names_outrank_shared_context(tmp_path):
    lights = [Entity(".".join(("light", f"example_{i}")), f"l{i}", f"Bulb {i}", "off", area="Study",
                     device="Ceiling fan") for i in range(5)]
    fan = Entity("fan.example_ceiling", "fan", "Ceiling fan", "off", area="Study",
                 device="Ceiling fan")
    result = found(tmp_path, [*lights, fan], query="fan")
    assert result["matches"][0]["name"] == "Ceiling fan"
    assert result["total"] == 6


def test_unmatched_words_fall_back_to_the_filters_only(tmp_path):
    living, study = shade(), shade("study_shade", "Study shade", area="Study")
    result = found(tmp_path, [living, study], query="Rollo", room="Living Room",
                   entity_type="cover")
    assert result["query_match"] == "none" and result["total"] == 1
    assert "matched_words" not in result["matches"][0]
    # Without filters an unmatched query lists nothing rather than the whole home.
    assert found(tmp_path, [living, study], query="Rollo")["total"] == 0


def test_single_letters_are_not_searched_but_digits_are(tmp_path):
    first, second = sensor("bulb_1", "Bulb 1"), sensor("bulb_2", "Bulb 2")
    tagged = sensor("glance", "Lamp", dashboard=("home-at-a-glance",))
    result = found(tmp_path, [first, second, tagged], query="a bulb 2")
    assert result["matches"][0]["name"] == "Bulb 2"
    assert result["matches"][0]["matched_words"] == ["bulb", "2"]
    assert "Lamp" not in [match["name"] for match in result["matches"]]


def test_found_entities_schema_lists_the_query_match():
    from bratan_ai.tools import FOUND_ENTITIES
    assert FOUND_ENTITIES["properties"]["query_match"]["enum"] == ["all", "some", "none", None]
    assert json.dumps(FOUND_ENTITIES)
