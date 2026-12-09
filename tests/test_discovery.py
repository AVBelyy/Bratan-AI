import asyncio
import json

import pytest

from bratan_ai.assistant import HomeTools, reply
from bratan_ai.discovery import DiscoveryProfile, dashboard_entities
from bratan_ai.home import Entity
from bratan_ai.provider import ModelResult
from bratan_ai.store import Store


def entity(key, name, state="off", **fields):
    domain = key.split(".")[0]
    if domain in {"switch", "light", "fan", "humidifier"}:
        fields["actions"] = (("on", "turn_on"), ("off", "turn_off"))
    elif domain == "cover":
        fields["actions"] = (("open", "open_cover"), ("closed", "close_cover"))
    elif domain == "select":
        fields["actions"] = tuple((value, "select_option") for value in fields["options"])
    return Entity(key, key, name, state, **fields)


def fixture():
    dashboard = ("main/home",)
    return [
        entity("light.example_ceiling", "Fan light", area="Bedroom", dashboard=dashboard),
        entity("fan.ceiling", "Ceiling fan", area="Bedroom", dashboard=dashboard),
        entity("light.example_small", "Night light", area="Bedroom"),
        entity("light.example_bath", "Primary bathroom", area="Primary bathroom", dashboard=dashboard,
               members=("light.example_bulb",)),
        entity("light.example_bulb", "Bulb A", area="Primary bathroom"),
        entity("select.study_shade_mode", "Study shade mode", "Off", options=("Off", "Light filter", "Blackout"),
               dashboard=dashboard),
        entity("select.den_shade_mode", "Den shade mode", "Off", options=("Off", "Blackout"), dashboard=dashboard),
        entity("cover.den_filter", "Den light filter", "open"),
        entity("cover.study_blackout", "Study blackout", "open"),
        entity("cover.den_blackout", "Den blackout", "open"),
        entity("camera.example_entry", "Entry camera", "idle", dashboard=("main/camera",)),
        entity("switch.example_entry", "Entry camera", dashboard=("main/camera",)),
        entity("camera.example_other", "Machine camera", "idle"),
        entity("sensor.example_shade_battery", "Shade battery", "64", area="Study", unit="%", device_class="battery",
               dashboard=dashboard),
        entity("sensor.example_sensor_battery", "Sensor battery", "99", area="Entrance", unit="%", device_class="battery",
               dashboard=dashboard),
        entity("sensor.example_phone_battery", "Phone battery", "45", unit="%", device_class="battery",
               integration="mobile_app"),
    ]


@pytest.mark.parametrize("query, keys, values", [
    ("включи весь свет", ["light.example_ceiling", "light.example_bath"], ["on", "on"]),
    ("выключи весь свет", ["light.example_ceiling", "light.example_bath"], ["off", "off"]),
    ("включи свет в моей спальне", ["light.example_ceiling"], ["on"]),
    ("включи свет в туалете", ["light.example_bath"], ["on"]),
    ("закрой все шторы", ["select.study_shade_mode", "select.den_shade_mode"], ["Blackout", "Blackout"]),
    ("выключи вентилятор в спальне", ["fan.ceiling"], ["off"]),
])
def test_room_and_whole_home_commands(query, keys, values):
    match = DiscoveryProfile(fixture()).match(query)
    assert [item.id for item in match.entities] == keys
    assert list(match.values) == values


def test_battery_and_camera_are_dashboard_scoped():
    profile = DiscoveryProfile(fixture())
    battery = profile.match("какой сейчас заряд у батарей")
    assert [item.id for item in battery.entities] == ["sensor.example_shade_battery", "sensor.example_sensor_battery"]
    camera = profile.match("что сейчас видно в камере")
    assert camera.entities[0].id == "camera.example_entry"
    assert camera.needs_power and camera.power.id == "switch.example_entry"
    assert profile.match("выключи весь свет, кроме спальни") is None
    assert profile.match("не закрывай все шторы") is None


def test_dashboard_references_include_controls_and_graphs():
    config = {"views": [{"path": "rooms", "sections": [{"cards": [
        {"type": "tile", "entity": "light.example_a", "visibility": [{"entity": "binary_sensor.example_b"}]},
        {"type": "history-graph", "entities": ["sensor.example_a", {"entity": "sensor.example_b"}]},
        {"type": "conditional", "conditions": [{"entity": "switch.example_hidden"}],
         "card": {"type": "picture-entity", "camera_entity": "camera.example_a"}},
    ]}]}]}
    assert set(dashboard_entities(config, "main")) == {"light.example_a", "sensor.example_a", "sensor.example_b", "camera.example_a"}


def test_local_commands_and_battery_summary_use_no_provider(tmp_path):
    class Home:
        async def catalog(self):
            return fixture()

    async def run(query):
        tools = HomeTools(Home(), Store(tmp_path), "fixture", reconsidering=False, request_text=query)
        parts = [event async for event in reply(object(), tools, [], False, debug=True)]
        return tools, parts

    camera, parts = asyncio.run(run("что сейчас видно в камере"))
    assert camera.proposal.camera and camera.proposal.power.id == "switch.example_entry"
    assert "Включить" in parts[-1][1]
    batteries, parts = asyncio.run(run("какой сейчас заряд у батарей"))
    assert batteries.proposal is None
    assert "64–99%" in parts[-1][1]
    assert parts[0][0] == "debug"


def test_defaults_and_permissions_use_discovered_domains_and_stable_area_ids(tmp_path):
    from bratan_ai.assistant import control_mode

    setup = fixture()
    setup.append(entity("light.example_online", "Smart group"))
    setup.append(entity("light.example_upper", "Upper light", area="Upper room", area_id="stable_room",
                        area_aliases=("bedroom",)))
    profile = DiscoveryProfile(setup)
    assert profile.resolve("Можешь включить свет, пожалуйста?", {"light": "light.example_online"}).entities[0].id == "light.example_online"
    assert profile.resolve("Turn on all fans", {"fan": "fan.ceiling"}).entities[0].id == "fan.ceiling"
    assert profile.resolve("закрой шторы", {"cover": "select.den_shade_mode"}).values == ("Blackout",)
    assert profile.match("как включить свет в спальне") is None
    assert profile.match("включи свет в upper room").entities[0].id == "light.example_upper"

    store = Store(tmp_path)
    store.save_control_permission("light", "", "allow")
    store.save_control_permission("light", "stable_room", "block")
    assert control_mode(store, [(setup[-1], "on")]) == ("block", ["Upper light"])
    assert control_mode(store, [(setup[-2], "on")]) == ("block", ["Smart group"])
    assert control_mode(store, [(setup[0], "on")]) == ("allow", [])


def test_trace_is_durable_and_scoped(tmp_path):
    from bratan_ai.errors import AppError
    from bratan_ai.journal import Journal

    database = Store(tmp_path)
    journal = Journal(database)
    thread_id = journal.create("person")["id"]
    turn, _ = journal.start(thread_id, "person", "text", "fixture request", "idempotency-key")
    journal.append_trace(turn, {"label": "Provider request", "data": {"model": "fixture"}})
    journal.finish(turn, "fixture response", completed=True)

    reopened = Journal(Store(tmp_path))
    assert reopened.page(thread_id, "person")["turns"][0]["debug_events"] == 1
    assert reopened.trace(thread_id, turn, "person")[0]["label"] == "Provider request"
    with pytest.raises(AppError):
        reopened.trace(thread_id, turn, "other")


def test_registry_adds_a_new_device_type_and_follow_up_preserves_targets(tmp_path):
    from bratan_ai.home import entity_from_state

    appliance = entity_from_state(
        {"entity_id": "air_mixer.zone_one", "state": "off", "attributes": {"friendly_name": "Appliance"}},
        {"id": "appliance"}, services={"air_mixer": {"turn_on": {}, "turn_off": {}}},
    )
    profile = DiscoveryProfile([appliance])
    assert profile.match("Turn on all air mixers").entities == (appliance,)

    class Home:
        async def discovery_request(self, text, *, defaults):
            return profile.resolve(text, defaults)

    async def ask():
        store = Store(tmp_path)
        store.save_control_permission("air_mixer", "", "confirm")
        tools = HomeTools(Home(), store, "fixture", reconsidering=False,
                          request_text="теперьб выключи")
        await tools.prepare([{"role": "user", "content": "Turn on all air mixers"},
                             {"role": "user", "content": "теперьб выключи"}])
        await tools.run_home_request()
        return tools.proposal

    assert asyncio.run(ask()).batch == ((appliance, "off"),)


@pytest.mark.parametrize("answer", ["study", "в моём кабинете", "study shade mode"])
def test_shade_clarification_preserves_the_requested_action(tmp_path, answer):
    profile = DiscoveryProfile(fixture())

    class Home:
        async def discovery_request(self, text, *, defaults=None, clarification=None):
            return (profile.clarify(clarification["domain"], clarification["target"], text)
                    if clarification else profile.resolve(text, defaults))

    async def ask():
        store = Store(tmp_path)
        store.save_control_permission("cover", "", "confirm")
        home = Home()
        initial = HomeTools(home, store, "fixture", False, request_text="подними шторы")
        history = [{"role": "user", "content": initial.request_text}]
        parts = [event async for event in reply(object(), initial, history, False)]
        assert initial.proposal is None
        assert parts[-1][1] == "Уточни комнату или устройство."

        history.extend(({"role": "assistant", "content": parts[-1][1]},
                        {"role": "user", "content": answer}))
        follow_up = HomeTools(home, store, "fixture", False, request_text=answer)
        follow_up.pending_clarification = initial.clarification
        await follow_up.prepare(history)
        await follow_up.run_home_request()
        return follow_up.proposal.batch

    ((shade, target),) = asyncio.run(ask())
    assert (shade.id, target) == ("select.study_shade_mode", "Off")


def test_a_new_question_does_not_dispatch_a_pending_room_command():
    profile = DiscoveryProfile(fixture())
    assert profile.clarify("cover", "open", "какая температура в кабинете?") is None


def test_model_maps_an_unrecognized_room_to_a_discovered_target(tmp_path):
    profile = DiscoveryProfile(fixture(), areas=[{"name": "Empty room"}])

    class Home:
        async def discovery_profile(self):
            return profile

        async def catalog(self):
            return fixture()

    class Model:
        async def stream(self, context, deep, allowed, *, debug):
            details = next(m["content"] for m in context
                           if str(m.get("content", "")).startswith("Home Assistant catalog."))
            catalog = json.loads(details[details.index("{"):])
            assert {"name": "Empty room", "aliases": []} in catalog["rooms"]
            assert catalog["pending_home_action"]["target"] == "open"
            assert "resolve_home_target" in allowed
            given = next(r for r in catalog["eligible_targets"]["rooms"] if r["name"] == "Study")
            yield ModelResult([{"type": "function_call", "name": "resolve_home_target",
                                "call_id": "selection", "arguments": json.dumps({"handle": given["handle"]})}])

    async def ask():
        store = Store(tmp_path)
        store.save_control_permission("cover", "", "confirm")
        tools = HomeTools(Home(), store, "fixture", False, request_text="стади")
        tools.pending_clarification = {"domain": "cover", "target": "open", "request": "подними шторы"}
        parts = [event async for event in reply(Model(), tools, [{"role": "user", "content": "стади"}], False)]
        assert parts[-1][1] == "Подтверди действие в карточке."
        ((shade, target),) = tools.proposal.batch
        assert (shade.id, target) == ("select.study_shade_mode", "Off")

    asyncio.run(ask())


def test_structured_search_finds_measurement_by_room_and_class(tmp_path):
    items = [
        entity("sensor.example_sn01", "SN01", "21", area="Sunroom", unit="°C", device_class="temperature"),
        entity("sensor.example_sn02", "SN02", "45", area="Sunroom", unit="%", device_class="humidity"),
        entity("sensor.example_sn03", "SN03", "18", area="Bedroom", unit="°C", device_class="temperature"),
    ]

    class Home:
        async def catalog(self):
            return items

    tools = HomeTools(Home(), Store(tmp_path), "fixture", False)
    result = asyncio.run(tools.run("find_entities", {
        "room": "Sunroom", "entity_type": "sensor", "device_class": "temperature",
    }))
    assert result["total"] == 1
    assert result["matches"][0]["name"] == "SN01"
    assert result["matches"][0]["unit"] == "°C"
    assert result["action_candidate"] is None


def test_explicit_request_uses_the_configured_room_control(tmp_path):
    devices = [e for e in fixture() if e.id != "cover.study_blackout"]
    devices.extend((
        entity("cover.study_blackout", "Study blackout", "open", area="Study", device_class="shade"),
        entity("cover.study_filter", "Study light filter", "open", area="Study", device_class="shade"),
    ))
    profile = DiscoveryProfile(devices)
    applied = []

    class Home:
        async def catalog(self):
            return profile.entities

        async def discovery_profile(self):
            return profile

        async def change(self, item, target, is_allowed):
            assert is_allowed()
            applied.append((item.id, target))
            return {"outcome": "verified", "state": target}

    class Model:
        async def stream(self, context, deep, allowed, *, debug):
            output = next((row for row in reversed(context) if row.get("type") == "function_call_output"), None)
            if output:
                assert "apply_home_action" in allowed
                candidate = json.loads(output["output"])["action_candidate"]
                assert candidate["targets"] == ["Study shade mode"]
                name, arguments = "apply_home_action", {"handle": candidate["handle"]}
            else:
                details = next(m["content"] for m in context
                               if str(m.get("content", "")).startswith("Home Assistant catalog."))
                catalog = json.loads(details[details.index("{"):])
                assert "battery" in catalog["entity_types"]["sensor"]
                assert "closed" in catalog["control_types"]["cover"]
                assert "Study" in {area["name"] for area in catalog["rooms"]}
                name, arguments = "find_entities", {
                    "room": "Study", "entity_type": "cover", "device_class": "shade", "action": "closed",
                }
            yield ModelResult([{"type": "function_call", "name": name, "call_id": name,
                                "arguments": json.dumps(arguments)}])

    question = "опусти шторы в рабочей комнате"
    tools = HomeTools(Home(), Store(tmp_path), "fixture", False, request_text=question)

    async def ask():
        return [event async for event in reply(Model(), tools, [{"role": "user", "content": question}], False)]

    assert asyncio.run(ask())[-1][1] == "Готово. Home Assistant подтвердил команду."
    assert applied == [("select.study_shade_mode", "Blackout")]


def test_a_narrower_device_class_does_not_apply_a_room_wide_action():
    items = [
        entity("cover.study_blackout", "Study blackout", "open", area="Study", device_class="shade"),
        entity("cover.study_awning", "Study awning", "open", area="Study", device_class="awning"),
        entity("select.study_shade_mode", "Study shade mode", "Off", area="Study",
               options=("Off", "Blackout"), dashboard=("home/shades",)),
    ]
    profile = DiscoveryProfile(items)
    assert profile.room_action("study", "cover", "closed", "shade") is None


def test_search_cannot_issue_an_unrequested_action(tmp_path):
    profile = DiscoveryProfile(fixture())

    class Home:
        async def catalog(self):
            return profile.entities

    tools = HomeTools(Home(), Store(tmp_path), "fixture", False, request_text="какие шторы в кабинете?")
    result = asyncio.run(tools.run("find_entities", {
        "room": "Study", "entity_type": "cover", "action": "closed",
    }))
    assert result["matches"]
    assert result["action_candidate"] is None


def test_pending_home_action_survives_a_restart(tmp_path):
    from bratan_ai.journal import Journal

    store = Store(tmp_path)
    journal = Journal(store)
    owner = "fixture"
    thread = journal.create(owner)["id"]
    first, _ = journal.start(thread, owner, "text", "raise the shades", "command")
    action = {"domain": "cover", "target": "open", "request": "raise the shades"}
    journal.finish(first, "Which room?", completed=True, clarification=(owner, action))
    reopened = Journal(Store(tmp_path))
    second, context = reopened.start(thread, owner, "live", "study", "clarification")
    assert context[0] == {"role": "user", "content": "raise the shades"}
    assert reopened.pending_home_clarification(second, owner) == action
    assert reopened.pending_home_clarification(second, "other") is None
    reopened.finish(second, "Done.", completed=True)
    third, _ = reopened.start(thread, owner, "text", "thanks", "next")
    assert reopened.pending_home_clarification(third, owner) is None


def test_thread_retains_relevant_knowledge_after_topic_words_disappear(tmp_path):
    from bratan_ai.journal import Journal
    from bratan_ai.knowledge import Knowledge

    store = Store(tmp_path)
    thread = Journal(store).create("fixture")["id"]
    knowledge = Knowledge(store)
    knowledge.save("Example lamps are paired to the hall.", "fixture", "requested")
    first = knowledge.for_turn("example lamps", "fixture", thread)
    assert first["memories"]
    restarted = Knowledge(Store(tmp_path))
    assert restarted.for_turn("okay then", "fixture", thread) == first
    assert restarted.for_turn("okay then", "other", thread)["memories"] == []
