"""What thermostats, players, fans and lights can be told, by Home Assistant's metadata alone, and
how their state shows that they did it."""

import asyncio
import json
from dataclasses import replace

import pytest
from bratan_ai.assistant import HomeTools, change_batch, proposal_from_receipt
from bratan_ai.context import catalog_context, entity_handle, entity_summary
from bratan_ai.controls import (
    ACTIONS,
    action_label,
    capabilities,
    checked,
    contradictory,
    desired_value,
    in_order,
    native_value,
    service_for,
)
from bratan_ai.entities import entity_from_state
from bratan_ai.errors import AppError
from bratan_ai.home_control import NOT_NOW, NOT_REACHED, NOT_SENT
from bratan_ai.journal import Journal
from bratan_ai.store import Store
from bratan_ai.tools import TOOLS
from bratan_ai.units import CELSIUS, FAHRENHEIT, Units
from core_socket import SERVICES, Core, Refused, device, lamp, shade
from test_model_socket import until

COLORS = {"supported_color_modes": ["color_temp", "xy"], "min_color_temp_kelvin": 2000,
          "max_color_temp_kelvin": 6500}
PLAYER = 1 | 4 | 128 | 256 | 16384


def cooler(state="off", name="ac", unit="°F", **attributes):
    """An air conditioner in a home with °F, though it counts in whole °C itself."""
    limits = {"min_temp": 61, "max_temp": 88} if unit == "°F" else {"min_temp": 16, "max_temp": 31}
    return device("climate", name, state, **{
        "supported_features": 1 | 128 | 256, "hvac_modes": ["off", "cool", "heat"],
        "temperature_unit": unit, "target_temp_step": 1, "temperature": 75 if unit == "°F" else 24,
        **limits, **attributes})


def player(state="idle", name="player", features=PLAYER, **attributes):
    return device("media_player", name, state, supported_features=features, **attributes)


def fan(state="on", percentage=33, features=1 | 8 | 16 | 32, **attributes):
    return device("fan", "fan", state, supported_features=features, percentage=percentage,
                  percentage_step=100 / 6, preset_modes=["Breeze"], **attributes)


def light(state="on", name="light", **attributes):
    return device("light", name, state, **{**COLORS, **attributes})


def heater(**attributes):
    return device("water_heater", "boiler", "eco", **{
        "supported_features": 1 | 2 | 8, "operation_list": ["eco", "performance"],
        "operation_mode": "eco", "min_temp": 30, "max_temp": 65, "temperature": 50, **attributes})


def humidifier(**attributes):
    return device("humidifier", "humidifier", "on", **{
        "supported_features": 1, "available_modes": ["auto", "sleep"], "mode": "auto",
        "min_humidity": 30, "max_humidity": 80, "humidity": 40, **attributes})


def entity(row, units=None, **registry):
    return entity_from_state(row, {"id": "fixture", **registry}, services=SERVICES,
                             units=units or Units())


def to(action, value, unit=None):
    return {"action": action, "value": value, **({"unit": unit} if unit else {})}


ON_OFF = ["turn_on", "turn_off"]


@pytest.mark.parametrize(("row", "actions"), [
    (cooler(), [*ON_OFF, "temperature", "mode"]),
    # Home Assistant refuses what the features of a device leave out.
    (cooler(supported_features=1), ["temperature", "mode"]),
    (cooler(supported_features=2 | 128 | 256, min_humidity=30, max_humidity=70),
     [*ON_OFF, "mode"]),  # A range of temperatures only.
    (cooler(supported_features=4 | 128, min_humidity=30, max_humidity=70),
     ["turn_off", "humidity", "mode"]),
    (cooler(hvac_modes=[], min_temp=None), ON_OFF),
    (cooler(supported_features=None), ["mode"]),
    (heater(), [*ON_OFF, "temperature", "mode"]),
    (heater(supported_features=1), ["temperature"]),
    (humidifier(), [*ON_OFF, "humidity", "mode"]),
    (humidifier(supported_features=0), [*ON_OFF, "humidity"]),
    (player(), [*ON_OFF, "play", "pause", "volume"]),
    (player(features=4 | 256), ["turn_off", "volume"]),  # A TV that cannot be woken up.
    (player(features=0), []),
    (player(features="all"), []),
    (fan(), [*ON_OFF, "speed", "mode"]),
    (fan(features=1), ["speed"]),
    (light(), [*ON_OFF, "brightness", "color", "color_temperature"]),
    (light(supported_color_modes=["color_temp"]), [*ON_OFF, "brightness", "color_temperature"]),
    (light(supported_color_modes=["rgbw"]), [*ON_OFF, "brightness", "color"]),
    (light(supported_color_modes=["white", "brightness"]), [*ON_OFF, "brightness"]),
    (light(supported_color_modes=["onoff"]), ON_OFF),
    (light(min_color_temp_kelvin="warm"), [*ON_OFF, "brightness", "color"]),
    (shade("open", 50), ["open", "close", "position"]),
    (device("select", "mode", "Day", options=["Day", "Night"]), ["select"]),
    (device("input_select", "mode", "Day", options=["Day"]), ["select"]),
    (device("select", "mode", "unknown", options=[]), []),
    (device("sensor", "mode", "Day", options=["Day", "Night"]), []),
    (device("scene", "movie", "unknown"), []),
])
def test_a_device_offers_what_home_assistant_says_it_takes(row, actions):
    item = entity(row)
    assert capabilities(item) == actions and item.writable == bool(actions)
    # What a device offers, a plan can ask of it, and its limits are those of its own actions.
    for action in actions:
        value = {"mode": item.options[:1], "select": item.options[:1], "color": ["#FF0000"],
                 "temperature": [40 if row["entity_id"].startswith("water") else 70],
                 "color_temperature": [2700]}.get(action, [50])[0]
        value = None if action in {"turn_on", "turn_off", "open", "close", "play", "pause"} else (
            value)
        assert service_for(item, desired_value(item, action, value)) in SERVICES[item.domain]
    assert {action for action, *_ in item.ranges} == set(actions) & {
        "temperature", "humidity", "color_temperature"}


def test_a_setting_of_the_device_itself_is_not_changed():
    """The ring of a voice speaker is a light, but a configuration entity."""
    ring = entity(light(), entity_category="config")
    assert not capabilities(ring) and not ring.ranges
    assert entity(device("sensor", "stage", "rinse", options=["wash", "rinse"])).options == (
        "wash", "rinse")


@pytest.mark.parametrize(("row", "units", "limits"), [
    (cooler(), Units(), (61, 88, "°F")),
    # Home Assistant shows 16 and 31 °C as 61 and 88 °F.
    (cooler(), Units(CELSIUS), (16, 31, "°C")),
    (cooler(unit="°C"), Units(FAHRENHEIT), (61, 88, "°F")),
    (cooler(unit="°C", min_temp=7, max_temp=35), Units(FAHRENHEIT), (45, 95, "°F")),
    (cooler(min_temp=60.8, max_temp=88.5), Units(), (60.8, 88.5, "°F")),
    (cooler(min_temp=45, max_temp=87), Units(CELSIUS), (7, 30.5, "°C")),
    # An older Home Assistant names no unit: they are in that of its own system.
    (cooler(temperature_unit=None), Units(CELSIUS, home_temperature="°F"), (16, 31, "°C")),
])
def test_the_limits_of_a_thermostat_are_told_in_the_chosen_unit(row, units, limits):
    assert entity(row, units).ranges == (("temperature", *limits),)


@pytest.mark.parametrize(("row", "action", "value", "expected"), [
    (cooler(), "temperature", 22, to("temperature", 22, "°C")),
    (cooler(), "temperature", 22.0, to("temperature", 22, "°C")),
    (cooler(), "temperature", 21.5, to("temperature", 21.5, "°C")),
    (cooler(), "temperature", 16, to("temperature", 16, "°C")),
    (cooler(), "temperature", 31, to("temperature", 31, "°C")),
    (cooler(), "temperature", 15.5, "Choose a temperature from 16 to 31 °C."),
    (cooler(), "temperature", 72, "Choose a temperature from 16 to 31 °C."),
    (cooler(), "temperature", "22", "Choose a number."),
    (cooler(), "temperature", True, "Choose a number."),
    (cooler(), "temperature", None, "Choose a number."),
    (cooler(), "temperature", float("nan"), "Choose a number."),
    (cooler(), "mode", "cool", to("mode", "cool")),
    (cooler(), "mode", "Cool", "Choose an exact discovered option."),
    (cooler(), "mode", 1, "Choose an exact discovered option."),
    (cooler(), "volume", 30, "This entity does not support that action."),
    (humidifier(), "humidity", 45, to("humidity", 45)),
    (humidifier(), "humidity", 90, "Choose a humidity from 30 to 80%."),
    (humidifier(), "humidity", 45.1, to("humidity", 45)),
    (player(), "volume", 30.0, to("volume", 30)),
    (player(), "volume", 101, "Choose an integer percentage from 0 to 100."),
    (player(), "volume", 100.4, "Choose an integer percentage from 0 to 100."),
    (player(), "volume", "30", "Choose an integer percentage from 0 to 100."),
    (light(), "brightness", 0.4, to("brightness", 1)),
    (light(), "brightness", 0, to("brightness", 0)),
    (player(), "pause", None, "paused"),
    (player(), "play", 1, "This action takes value=null; other settings stay unchanged."),
    (light(), "color", "#ff8800", to("color", "#FF8800")),
    (light(), "color", "red", "Choose a color as #RRGGBB."),
    (light(), "color", "#ff8800\n", "Choose a color as #RRGGBB."),
    (light(), "color_temperature", 2700.4, to("color_temperature", 2700, "K")),
    # As warm or as cold as this lamp gets.
    (light(), "color_temperature", 1800, to("color_temperature", 2000, "K")),
    (light(), "color_temperature", 9000.4, to("color_temperature", 6500, "K")),
])
def test_a_value_is_one_that_the_device_takes(row, action, value, expected):
    item = entity(row, Units(CELSIUS))
    if isinstance(expected, str) and " " in expected:
        with pytest.raises(AppError) as error:
            desired_value(item, action, value)
        assert str(error.value) == expected
    else:
        assert desired_value(item, action, value) == expected


def test_a_plan_without_a_target_keeps_no_endless_value():
    assert checked("select", "x" * 160) and checked("mode", "x" * 160)
    for action in ("select", "mode"):
        with pytest.raises(AppError, match="exact discovered option"):
            checked(action, "x" * 161)


def test_labels_name_the_value_with_its_unit():
    assert [action_label(desired) for desired in (
        to("temperature", 21.5, "°C"), to("volume", 30), to("mode", "cool"), "paused",
        to("color", "#FF8800"), to("color_temperature", 2700, "K"))] == [
        "temperature 21.5 °C", "volume 30%", "mode cool", "paused", "color #FF8800",
        "color temperature 2700 K"]


def test_a_plan_made_in_other_units_or_for_other_limits_is_not_carried_out():
    item = entity(cooler(), Units(CELSIUS))
    desired = desired_value(item, "temperature", 22)
    assert service_for(item, desired) == "set_temperature"
    for changed in (entity(cooler()), entity(cooler(max_temp=70), Units(CELSIUS))):
        with pytest.raises(AppError):
            service_for(changed, desired)
    warm = desired_value(entity(light()), "color_temperature", 2000)
    with pytest.raises(AppError, match="changed"):
        service_for(entity(light(min_color_temp_kelvin=2200)), warm)


def test_a_temperature_arrives_as_it_was_asked():
    """Home Assistant converts 71.6 °F back into 21.999999999999996 °C, and an integration that
    cuts the fraction off would set 21."""
    def native(asked, unit, row):
        return native_value(to("temperature", asked, unit), row, "°F")["value"]

    def home_assistant(value):
        return (value - 32.0) / 1.8

    assert home_assistant(71.6) < 22
    for half in range(32, 63):
        value = native(half / 2, "°C", cooler())
        assert 61 <= value <= 88
        assert half / 2 <= home_assistant(value) < half / 2 + 0.12
        assert half in {32, 62} or home_assistant(value) - half / 2 < 1e-12
    # Below zero as well, where cutting off a fraction makes it warmer.
    for tenth in range(-399, 100):
        value = home_assistant(native(tenth / 10, "°C", cooler(min_temp=-40, max_temp=50)))
        assert abs(tenth / 10) <= abs(value) < abs(tenth / 10) + 1e-12
    # A limit that was rounded for the agent is not exceeded.
    assert native(31.5, "°C", cooler(max_temp=88.5)) == 88.5
    assert native(7, "°C", cooler(min_temp=45)) == 45
    # In a home with °C the agent may be told °F.
    assert native(72, "°F", cooler(unit="°C")) * 1.8 + 32 == pytest.approx(72)
    assert native(72, "°F", cooler(unit="°C")) * 1.8 + 32 >= 72
    # In the same unit nothing is converted, and an older Home Assistant names none.
    assert native(72, "°F", cooler()) == 72
    assert native(22, "°C", cooler(temperature_unit=None)) == pytest.approx(71.6)


async def change(core, *changes, is_allowed=lambda: True):
    """What became of each change, given as (the device's row, action, value)."""
    items = {item.id: item for item in core.home.catalog_snapshot()}
    try:
        return await core.home.change([
            (items[row["entity_id"]], desired_value(items[row["entity_id"]], action, value))
            for row, action, value in changes], is_allowed)
    finally:
        assert not core.home._waiters
        core.home.stop()


def one(row, action, value, *, units=CELSIUS, report=...):
    """What becomes of one change, and the command that Home Assistant got for it."""
    async def scenario():
        core = Core(row, reports={} if report is ... else {row["entity_id"]: report})
        core.home.units = replace(core.home.units, temperature=units)
        core.home.REPORT_SECONDS = 0.1
        [result] = await change(core, (row, action, value))
        return result, [(service, data) for _, service, data in core.sent]

    return asyncio.run(scenario())


VERIFIED, SENT, SET = ({"outcome": outcome} for outcome in ("verified", "sent", "already_set"))


@pytest.mark.parametrize(("row", "action", "value", "command", "state"), [
    (cooler("cool", unit="°C"), "temperature", 22, ("set_temperature", {"temperature": 22}),
     "cool"),
    (heater(), "temperature", 55.5, ("set_temperature", {"temperature": 55.5}), "eco"),
    (cooler(), "mode", "cool", ("set_hvac_mode", {"hvac_mode": "cool"}), "cool"),
    (heater(), "mode", "performance", ("set_operation_mode", {"operation_mode": "performance"}),
     "performance"),
    (humidifier(), "mode", "sleep", ("set_mode", {"mode": "sleep"}), "on"),
    (humidifier(), "humidity", 55, ("set_humidity", {"humidity": 55}), "on"),
    (fan("off", 0), "mode", "Breeze", ("set_preset_mode", {"preset_mode": "Breeze"}), "on"),
    (player(volume_level=0.2), "volume", 57, ("volume_set", {"volume_level": 0.57}), "idle"),
    (player("standby"), "turn_on", None, ("turn_on", {}), "on"),
    (player(), "play", None, ("media_play", {}), "playing"),
    (player("playing"), "pause", None, ("media_pause", {}), "paused"),
    (light("off"), "color", "#FF8800", ("turn_on", {"rgb_color": [255, 136, 0]}), "on"),
    (light(), "color_temperature", 2700, ("turn_on", {"color_temp_kelvin": 2700}), "on"),
])
def test_a_setting_goes_out_as_home_assistant_takes_it(row, action, value, command, state):
    assert one(row, action, value) == ({**VERIFIED, "state": state}, [command])


@pytest.mark.parametrize(("row", "action", "value"), [
    (cooler("cool", unit="°C"), "temperature", 24),
    (cooler(temperature=72), "temperature", 22),  # 71.6 °F, which it shows as 72.
    (cooler("cool"), "mode", "cool"),
    (heater(), "mode", "eco"),
    (humidifier(), "mode", "auto"),
    (humidifier(), "humidity", 41),
    (fan(preset_mode="Breeze"), "mode", "Breeze"),
    (player(volume_level=0.3), "volume", 30),
    (player("buffering"), "play", None),
    # A player that does nothing has nothing to pause, though it offers to only while it plays.
    (player("idle"), "pause", None),
    (player("off"), "pause", None),
    (player("standby"), "pause", None),
    (light(color_mode="xy", rgb_color=[255, 134, 2]), "color", "#FF8800"),
    (light(color_mode="hs", rgb_color=[128, 68, 0]), "color", "#FF8800"),  # Dimmed, the same.
    (light(color_mode="color_temp", color_temp_kelvin=2732), "color_temperature", 2700),
])
def test_what_a_device_shows_already_is_not_sent(row, action, value):
    assert one(row, action, value) == ({**SET, "state": row["state"]}, [])


@pytest.mark.parametrize(("row", "action", "value", "sent"), [
    # Half a degree away is another temperature, unless the steps are whole degrees.
    (cooler("cool", unit="°C", target_temp_step=0.5, temperature=22), "temperature", 22.5, 22.5),
    (cooler("cool", unit="°C", target_temp_step=None, temperature=22), "temperature", 22.3, 22.3),
    (cooler("cool", unit="°C", target_temp_step=0.1, temperature=22), "temperature", 22.1, 22.1),
    (cooler("cool", unit="°C", temperature=22), "temperature", 23, 23),
    (cooler("cool", temperature=72), "temperature", 22.5, 72.5),
    (light(color_mode="color_temp", rgb_color=[255, 136, 0]), "color", "#FF8800", [255, 136, 0]),
    (light(color_mode="xy", rgb_color=[255, 160, 0]), "color", "#FF8800", [255, 136, 0]),
    (light(color_mode="xy", rgb_color=[1, 2]), "color", "#FF8800", [255, 136, 0]),
    (light(color_mode="xy", rgb_color=None), "color", "#FF8800", [255, 136, 0]),
    (light(color_mode="color_temp", color_temp_kelvin=2800), "color_temperature", 2700, 2700),
    (light(brightness=2), "brightness", 0, 0),  # As good as off is still on.
])
def test_what_a_device_shows_almost_is_sent(row, action, value, sent):
    result, [(_, data)] = one(row, action, value)
    [value] = data.values()
    assert result["outcome"] == "verified" and value == pytest.approx(sent)


@pytest.mark.parametrize(("row", "action", "value", "report", "result"), [
    # A fan with six speeds goes to the next one, and a thermostat has whole degrees.
    (fan(), "speed", 40, ("on", {"percentage": 50}), {**VERIFIED, "shows": "50%"}),
    (cooler("cool"), "temperature", 21.5, ("cool", {"temperature": 72}),
     {**VERIFIED, "shows": "22 °C"}),
    (cooler("cool", unit="°C"), "temperature", 21.5, ("cool", {"temperature": 21}),
     {**VERIFIED, "shows": "21 °C"}),
    (cooler("cool", unit="°C", target_temp_step=0.5), "temperature", 21.5,
     ("cool", {"temperature": 21}), {**VERIFIED, "shows": "21 °C"}),
    (humidifier(target_humidity_step=5), "humidity", 57, ("on", {"humidity": 55}),
     {**VERIFIED, "shows": "55%"}),
    # An integration that cuts off fractions has set one degree less.
    (cooler("cool"), "temperature", 22, ("cool", {"temperature": 70}),
     {**VERIFIED, "shows": "21 °C"}),
    # A lamp shows the nearest color that it has.
    (light(color_mode="xy", rgb_color=[255, 255, 255]), "color", "#00FF00",
     ("on", {"rgb_color": [120, 255, 60]}), VERIFIED),
    (light(color_mode="color_temp", rgb_color=[90, 255, 30]), "color", "#00FF00",
     ("on", {"color_mode": "xy", "rgb_color": [120, 255, 60]}), VERIFIED),
    # What is farther away is not what was asked, and what stays as it was is no answer.
    (fan(), "speed", 40, ("on", {"percentage": 100}), {**SENT, "shows": "100%"}),
    (fan(), "speed", 40, ("on", {"rssi": -60}), {**SENT, "shows": "33%"}),
    (cooler("cool"), "temperature", 22, ("cool", {"temperature": 68}),
     {**SENT, "shows": "20 °C"}),
    (cooler("cool", unit="°C", target_temp_step=None), "temperature", 22,
     ("cool", {"temperature": 25}), {**SENT, "shows": "25 °C"}),
    (cooler("cool"), "temperature", 22, None, {**SENT, "shows": "24 °C"}),
    (cooler("cool", temperature=None), "temperature", 22, None, SENT),
    (cooler("cool"), "mode", "heat", None, SENT),  # The state says what it does.
    (humidifier(), "mode", "sleep", None, {**SENT, "shows": "auto"}),
    (humidifier(), "humidity", 57, ("on", {"humidity": 55}), {**SENT, "shows": "55%"}),
    (light(brightness=192), "brightness", 30, None, {**SENT, "shows": "75%"}),
    (light(color_mode="xy", rgb_color=[255, 0, 0]), "color", "#00FF00",
     ("on", {"rgb_color": [255, 0, 40]}), {**SENT, "shows": "#FF0028"}),
    (light(color_mode="color_temp", color_temp_kelvin=4000), "color_temperature", 2700,
     None, {**SENT, "shows": "4000 K"}),
    (player("on"), "pause", None, None, SENT),  # A TV that does not know whether it plays.
])
def test_a_result_says_what_the_device_shows_instead(row, action, value, report, result):
    assert one(row, action, value, report=report)[0] == {**result, "state": row["state"]}


@pytest.mark.parametrize(("row", "action", "value", "outcome", "state"), [
    (cooler("cool"), "temperature", 22, "verified", "cool"),
    (cooler("off"), "temperature", 22, "verified", "off"),
    (cooler("cool", temperature=72), "temperature", 22, "already_set", "cool"),
    (cooler("off"), "mode", "heat", "verified", "heat"),
    (cooler("cool"), "turn_off", None, "verified", "off"),
    (heater(), "mode", "performance", "verified", "performance"),
    (humidifier(), "mode", "sleep", "verified", "on"),
    (humidifier(), "humidity", 60, "verified", "on"),
    (fan("off", 0), "mode", "Breeze", "verified", "on"),
    (player("playing", volume_level=0.1), "volume", 30, "verified", "playing"),
    (player("idle"), "play", None, "verified", "playing"),
    (player("playing"), "pause", None, "verified", "paused"),
    (light("off"), "color", "#FF0000", "verified", "on"),
    (light("off"), "color_temperature", 2700, "verified", "on"),
])
def test_an_answer_can_be_written_while_a_setting_changes(row, action, value, outcome, state):
    async def scenario():
        core = Core(row)
        core.home.units = replace(core.home.units, temperature=CELSIUS)
        [item] = core.home.catalog_snapshot()
        expected = core.home.expected_change(item, desired_value(item, action, value))
        assert expected == {"outcome": outcome, "state": state} and not core.sent
        assert await change(core, (row, action, value)) == [expected]

    asyncio.run(scenario())


def test_what_a_thermostat_or_player_does_when_it_is_turned_on_is_not_foretold():
    for row in (cooler(), player("off"), device(
            "water_heater", "boiler", "off", supported_features=8)):
        core = Core(row)
        assert core.home.expected_change(core.home.catalog_snapshot()[0], "on") is None


def test_an_answer_waits_for_a_device_that_takes_several_commands(tmp_path):
    async def scenario():
        core, tools, [ac, lit] = tools_for(tmp_path, cooler(), light("off"))

        async def expected(handle, *changes):
            return await tools.expected_result({"name": "control_home", "arguments": json.dumps({
                "changes": [{"targets": [handle], "action": action, "value": value}
                            for action, value in changes]})})

        assert await expected(ac, ("mode", "cool"), ("temperature", 22)) is None
        assert (await expected(ac, ("mode", "cool")))["applied"][0]["state"] == "cool"
        # A lamp gets everything at once.
        assert [change["outcome"] for change in (await expected(
            lit, ("brightness", 30), ("color_temperature", 2700)))["applied"]] == ["verified"] * 2
        core.home.stop()

    asyncio.run(scenario())


def test_a_device_that_cannot_do_it_now_gets_no_command():
    async def scenario():
        rows = player("playing"), player("playing", "tv"), cooler(), cooler(name="odd")
        settings = "paused", "paused", to("mode", "cool"), to("temperature", 22, CELSIUS)
        core = Core(*rows)
        core.home.units = Units(CELSIUS)
        items = {item.id: item for item in core.home.catalog_snapshot()}
        core.show(rows[0]["entity_id"], ("playing", {"supported_features": 4}))
        core.show(rows[1]["entity_id"], "unavailable")
        core.show(rows[2]["entity_id"], ("off", {"hvac_modes": ["off", "heat"]}))
        core.show(rows[3]["entity_id"], ("off", {"min_temp": None}))
        plan = [(items[row["entity_id"]], desired)
                for row, desired in zip(rows, settings, strict=True)]
        expected = [{"outcome": "blocked", "reason": reason}
                    for reason in (NOT_NOW, NOT_SENT, NOT_NOW, NOT_NOW)]
        assert [core.home.expected_change(*change) for change in plan] == expected
        assert await core.home.change(plan, lambda: True) == expected
        assert not core.sent
        core.home.stop()

    asyncio.run(scenario())


def test_the_changes_of_one_device_come_in_the_order_that_they_need():
    power, mode, temperature, humidity = (
        ("on", "turn_on"), (to("mode", "cool"), "set_hvac_mode"),
        (to("temperature", 22, "°C"), "set_temperature"), (to("humidity", 40), "set_humidity"))
    assert in_order({0: temperature, 1: mode, 2: humidity}) == [
        ("set_hvac_mode", [1]), ("set_temperature", [0]), ("set_humidity", [2])]
    assert in_order({5: temperature, 7: power}) == [("turn_on", [7]), ("set_temperature", [5])]
    # A thermostat is on in any mode, and a fan or a boiler not necessarily.
    assert in_order({0: temperature, 1: mode, 2: power}) == [
        ("set_hvac_mode", [1, 2]), ("set_temperature", [0])]
    assert in_order({0: (to("mode", "eco"), "set_operation_mode"), 1: power}) == [
        ("turn_on", [1]), ("set_operation_mode", [0])]
    # What a lamp gets comes in one command.
    assert in_order({0: (to("brightness", 30), "turn_on"), 1: power,
                     2: (to("color_temperature", 2700, "K"), "turn_on")}) == [
        ("turn_on", [1, 0, 2])]
    assert in_order({0: ("playing", "media_play"), 1: (to("volume", 30), "volume_set"),
                     2: power}) == [("turn_on", [2]), ("media_play", [0]), ("volume_set", [1])]


@pytest.mark.parametrize(("actions", "expected"), [
    ([("mode", "cool"), ("temperature", 22), ("humidity", 40), ("turn_on", None)], False),
    ([("turn_on", None), ("brightness", 30), ("color", "#FF0000")], False),
    ([("turn_on", None), ("play", None), ("volume", 30)], False),
    ([("temperature", 22)], False), ([("turn_off", None)], False), ([("mode", "off")], False),
    ([("temperature", 22), ("temperature", 22)], True),
    ([("play", None), ("pause", None)], True),
    ([("color", "#FF0000"), ("color_temperature", 2700)], True),
    ([("speed", 40), ("mode", "Breeze")], True),
    ([("select", "Day"), ("select", "Night")], True),
    ([("turn_off", None), ("temperature", 22)], True),
    ([("temperature", 22), ("mode", "off")], True),
    ([("open", None), ("position", 40)], True),
    ([("turn_on", None), ("turn_off", None)], True),
])
def test_contradictory_changes_of_one_device_are_no_plan(actions, expected):
    assert contradictory(actions) is expected


def test_a_lamp_gets_everything_in_one_command():
    async def scenario():
        row = light(brightness=26, color_mode="xy", rgb_color=[255, 0, 0])
        core = Core(row)
        assert await change(
            core, (row, "color_temperature", 2700), (row, "turn_on", None),
            (row, "brightness", 80)) == [
                {**VERIFIED, "state": "on"}, {**SET, "state": "on"}, {**VERIFIED, "state": "on"}]
        [(_, service, data)] = core.sent
        assert (service, data) == ("turn_on", {"color_temp_kelvin": 2700, "brightness_pct": 80})
        assert core.timeout == 10

    asyncio.run(scenario())


def test_a_thermostat_gets_its_mode_first_and_then_the_temperature():
    async def scenario():
        row, other = cooler("off", temperature=72), lamp()
        core = Core(row, other)
        core.home.units = replace(core.home.units, temperature=CELSIUS)
        core.ready.clear()
        changing = asyncio.create_task(change(
            core, (row, "temperature", 22), (other, "turn_on", None), (row, "mode", "cool"),
            (row, "turn_on", None)))
        await asyncio.sleep(0.01)
        # The lamp does not wait for the thermostat, whose temperature waits for its mode.
        assert [service for _, service, _ in core.sent] == ["set_hvac_mode", "turn_on"]
        core.ready.set()
        results = await changing
        assert results == [{**VERIFIED, "state": "cool"}, {**VERIFIED, "state": "on"},
                           {**VERIFIED, "state": "cool"}, {**VERIFIED, "state": "cool"}]
        # The connection lasts as long as two commands may take.
        assert core.timeout == 10 + core.home.TURN_SECONDS + core.home.REPORT_SECONDS
        # In another mode it showed 72 °F already, which says nothing of the new one.
        [(_, service, data)] = core.sent[2:]
        assert service == "set_temperature" and data["temperature"] == pytest.approx(71.6)

    asyncio.run(scenario())


def test_an_older_home_assistant_takes_a_temperature_in_the_unit_of_its_system():
    async def scenario():
        row = cooler("cool", temperature_unit=None)
        core = Core(row)
        core.home.units = Units(CELSIUS, home_temperature=FAHRENHEIT)
        assert await change(core, (row, "temperature", 22)) == [{**VERIFIED, "state": "cool"}]
        [(_, _, data)] = core.sent
        assert data["temperature"] == pytest.approx(71.6)

    asyncio.run(scenario())


def test_what_a_thermostat_has_already_costs_no_command():
    async def scenario():
        row = cooler("cool", temperature=72)
        core = Core(row)
        assert await change(core, (row, "turn_on", None), (row, "mode", "cool"),
                            (row, "temperature", 70)) == [
            {**SET, "state": "cool"}, {**SET, "state": "cool"}, {**VERIFIED, "state": "cool"}]
        assert [service for _, service, _ in core.sent] == ["set_temperature"]
        row = cooler("cool", temperature=72)
        core = Core(row)
        assert await change(core, (row, "mode", "cool"), (row, "temperature", 72)) == [
            {**SET, "state": "cool"}] * 2
        assert not core.sent

    asyncio.run(scenario())


def test_the_next_command_waits_until_the_device_shows_the_last():
    """A TV that has just been turned on may take the volume only once it shows that it is on."""
    async def scenario():
        row = player("off", features=128 | 256)
        core = Core(row, reports={row["entity_id"]: None})
        core.home.REPORT_SECONDS = 5
        item = replace(core.home.catalog_snapshot()[0], actions=(
            ("on", "turn_on"), ("volume", "volume_set")))
        changing = asyncio.create_task(core.home.change(
            [(item, to("volume", 30)), (item, "on")], lambda: True))
        await until(lambda: core.sent)
        await asyncio.sleep(0.02)
        assert [service for _, service, _ in core.sent] == ["turn_on"]
        core.show(row["entity_id"], ("idle", {"supported_features": 4 | 128 | 256}))
        await until(lambda: len(core.sent) > 1)
        assert [service for _, service, _ in core.sent] == ["turn_on", "volume_set"]
        core.show(row["entity_id"], ("idle", {"volume_level": 0.3}))
        assert await changing == [{**VERIFIED, "state": "idle"}] * 2
        core.home.stop()

    asyncio.run(scenario())


def test_a_device_that_does_not_show_a_command_gets_the_next_one_all_the_same():
    async def scenario():
        row = cooler("off")
        core = Core(row, reports={row["entity_id"]: None})
        core.home.REPORT_SECONDS = 0.05
        assert await change(core, (row, "mode", "cool"), (row, "temperature", 70)) == [
            {**SENT, "state": "off"}, {**SENT, "state": "off", "shows": "75 °F"}]
        assert [service for _, service, _ in core.sent] == ["set_hvac_mode", "set_temperature"]

    asyncio.run(scenario())


REFUSED = {"outcome": "blocked", "reason": NOT_REACHED}


def test_a_device_that_did_not_get_one_change_gets_no_more():
    async def scenario():
        row, other = cooler("heat"), lamp()
        core = Core(row, other, reports={row["entity_id"]: Refused("timeout")})
        async with asyncio.timeout(1):  # Nothing more is waited for.
            results = await change(core, (row, "temperature", 70), (row, "mode", "cool"),
                                   (other, "turn_on", None))
        assert results == [
            REFUSED, {"outcome": "unknown", "state": "heat"}, {**VERIFIED, "state": "on"}]
        assert [service for _, service, _ in core.sent] == ["set_hvac_mode", "turn_on"]

        # The same if the mode cannot be asked for in the first place.
        core = Core(row)
        item = core.home.catalog_snapshot()[0]
        core.show(row["entity_id"], ("heat", {"hvac_modes": ["off", "heat"]}))
        assert await core.home.change([
            (item, to("temperature", 70, "°F")), (item, to("mode", "cool"))], lambda: True) == [
            REFUSED, {"outcome": "blocked", "reason": NOT_NOW}]
        assert not core.sent
        core.home.stop()

    asyncio.run(scenario())


def test_a_command_without_an_answer_is_the_last_one_of_its_device():
    async def scenario():
        row = cooler("off")
        core = Core(row)
        core.home.TURN_SECONDS = 0.05
        core.answering.clear()
        # It shows the mode, but Home Assistant is still busy with it.
        assert await change(core, (row, "mode", "cool"), (row, "temperature", 70)) == [
            {**VERIFIED, "state": "cool"}, REFUSED]
        assert [service for _, service, _ in core.sent] == ["set_hvac_mode"]

    asyncio.run(scenario())


def test_a_slow_device_gets_all_of_its_commands():
    """An air conditioner in a cloud may need seconds for its mode, and still get a temperature."""
    async def scenario():
        row = cooler("off")

        async def slow():
            await asyncio.sleep(0.05)
            return "cool", {"temperature": 70} if len(core.sent) == 2 else {}

        core = Core(row, reports={row["entity_id"]: slow})
        core.home.ANSWER_SECONDS = 0.02
        assert await change(core, (row, "mode", "cool"), (row, "temperature", 70)) == [
            {**VERIFIED, "state": "cool"}, {**SENT, "state": "cool", "shows": "75 °F"}]
        assert [service for _, service, _ in core.sent] == ["set_hvac_mode", "set_temperature"]

    asyncio.run(scenario())


def test_every_command_of_a_device_needs_an_answer_of_its_own():
    async def scenario():
        row = player("off")

        async def report():
            if len(core.sent) == 2:  # It plays, but Home Assistant is still busy with it.
                core.show(row["entity_id"], "playing")
                await asyncio.sleep(9)
            return "idle"

        core = Core(row, reports={row["entity_id"]: report})
        core.home.TURN_SECONDS = 0.05
        assert await change(core, (row, "turn_on", None), (row, "play", None),
                            (row, "volume", 30)) == [
            {**VERIFIED, "state": "idle"}, {**VERIFIED, "state": "playing"}, REFUSED]
        assert [service for _, service, _ in core.sent] == ["turn_on", "media_play"]

    asyncio.run(scenario())


def test_an_answer_that_comes_too_late_does_not_continue_the_plan():
    async def scenario():
        row, other = cooler("off"), lamp()

        async def late():
            await asyncio.sleep(0.1)
            return "cool"

        core = Core(row, other, reports={row["entity_id"]: late, other["entity_id"]: None})
        core.home.TURN_SECONDS = 0.05
        # The lamp is still waited for when the thermostat shows its mode after all.
        assert await change(core, (row, "mode", "cool"), (row, "temperature", 70),
                            (other, "turn_on", None)) == [
            {**VERIFIED, "state": "cool"}, REFUSED, {**SENT, "state": "off"}]
        assert [service for _, service, _ in core.sent] == ["set_hvac_mode", "turn_on"]

    asyncio.run(scenario())


def test_a_refusal_after_the_device_has_shown_the_change_does_not_end_the_plan():
    async def scenario():
        row = cooler("off")
        core = Core(row, reports={row["entity_id"]: Refused("timeout")})
        core.ready.clear()
        changing = asyncio.create_task(change(
            core, (row, "mode", "cool"), (row, "temperature", 70)))
        await asyncio.sleep(0.01)
        core.show(row["entity_id"], "cool")
        await asyncio.sleep(0.01)
        core.ready.set()
        assert await changing == [{**VERIFIED, "state": "cool"},
                                  {"outcome": "unknown", "state": "cool"}]
        assert len(core.sent) == 2

    asyncio.run(scenario())


def tools_for(tmp_path, *rows, units=CELSIUS):
    core = Core(*rows)
    core.home.units = replace(core.home.units, temperature=units)
    items = {item.id: entity_handle(item) for item in core.home.catalog_snapshot()}
    return core, HomeTools(core.home, Store(tmp_path), "reader"), [
        items[row["entity_id"]] for row in rows]


def test_a_plan_can_give_one_device_several_changes(tmp_path):
    async def scenario():
        core, tools, [ac] = tools_for(tmp_path, cooler())
        for wrong, reason in (([("mode", "cool"), ("mode", "heat")], "must not repeat"),
                              ([("temperature", 40)], "from 16 to 31 °C"),
                              ([("mode", "cool"), ("turn_off", None)], "must not repeat")):
            with pytest.raises(AppError, match=reason):
                await tools.control_home({"changes": [
                    {"targets": [ac], "action": action, "value": value}
                    for action, value in wrong]})
        with pytest.raises(AppError, match="Choose a number"):  # Before asking which device.
            await tools.control_home({"changes": [
                {"targets": None, "action": "temperature", "value": "warm"}]})
        assert not core.sent and not tools.action_issued  # The model may correct its call.
        assert await tools.control_home({"changes": [
            {"targets": [ac], "action": "temperature", "value": 22},
            {"targets": [ac], "action": "mode", "value": "cool"}]}) == {"applied": [
                {"name": "Example ac", "area": "", "target": "temperature 22 °C",
                 **VERIFIED, "state": "cool",
                 "before": {"state": "off", "temperature": 24, "temperature_unit": "°C"}},
                {"name": "Example ac", "area": "", "target": "mode cool",
                 **VERIFIED, "state": "cool"}]}
        core.home.stop()

    asyncio.run(scenario())


def test_a_changed_device_can_be_put_back_as_it_was(tmp_path):
    async def scenario():
        orange = light(brightness=115, color_mode="xy", rgb_color=[255, 161, 37])
        core, tools, [lit, ac, damp, gone] = tools_for(
            tmp_path, orange, cooler("cool", current_temperature=80, hvac_action="cooling"),
            humidifier(current_humidity=52), lamp("on", "gone"))

        async def change(*changes):
            tools.action_issued = False
            return (await tools.control_home({"changes": [
                {"targets": [target], "action": action, "value": value}
                for target, action, value in changes]}))["applied"]

        core.show("light.example_gone", "unavailable")
        on, bright, white, off, dry, refused = await change(
            (lit, "turn_on", None), (lit, "brightness", 100), (lit, "color_temperature", 5000),
            (ac, "turn_off", None), (damp, "humidity", 60), (gone, "turn_off", None))
        # The first change that the device had to make tells all of it, without what it measures.
        assert on["outcome"] == "already_set" and "before" not in on and "before" not in white
        assert bright["before"] == {"state": "on", "brightness_pct": 45.1, "color": "#FFA125"}
        assert off["before"] == {"state": "cool", "temperature": 24, "temperature_unit": "°C"}
        assert dry["before"] == {"state": "on", "humidity": 40, "mode": "auto"}
        assert refused["outcome"] == "blocked" and "before" not in refused  # It stays as it is.
        back = await change((lit, "brightness", bright["before"]["brightness_pct"]),
                            (lit, "color", bright["before"]["color"]))
        assert core.sent[-1][2] == {"brightness_pct": 45, "rgb_color": [255, 161, 37]}
        assert back[0]["before"] == {
            "state": "on", "brightness_pct": 100, "color_temp_kelvin": 5000}
        core.home.stop()

    asyncio.run(scenario())


def test_what_is_told_ahead_of_a_device_is_how_it_is_now(tmp_path):
    async def scenario():
        row = light(brightness=115)
        core, tools, [lit] = tools_for(tmp_path, row)
        await tools.catalog()  # The turn has read the home, and then the lamp is dimmed.
        core.show(row["entity_id"], ("on", {"brightness": 51}))
        call = {"changes": [{"targets": [lit], "action": "brightness", "value": 100}]}
        told = await tools.expected_result({"name": "control_home", "arguments": json.dumps(call)})
        assert told["applied"][0]["before"]["brightness_pct"] == 20
        assert told == await tools.control_home(call)
        core.home.stop()

    asyncio.run(scenario())


def test_a_plan_is_the_same_after_a_confirmation_card(tmp_path):
    async def scenario():
        core, tools, [ac] = tools_for(tmp_path, cooler())
        tools.store.save_control_permission("climate", "", "confirm")
        answer = await tools.control_home({"changes": [
            {"targets": [ac], "action": "temperature", "value": 21.5},
            {"targets": [ac], "action": "mode", "value": "cool"}]})
        assert answer["status"] == "waiting_for_user_confirmation" and not core.sent
        journal = Journal(tools.store)
        card = journal.add_review(tools.proposal, None)
        assert [change["target"] for change in card["changes"]] == [
            "temperature 21.5 °C", "mode cool"]
        kept = proposal_from_receipt(journal.pending_receipt(card["id"], "reader"))
        with pytest.raises(AppError, match="permissions changed"):
            await change_batch(core.home, tools.store, kept.batch)
        assert [change["outcome"] for change in await change_batch(
            core.home, tools.store, kept.batch, confirmed=True)] == ["verified"] * 2
        assert [service for _, service, _ in core.sent] == ["set_hvac_mode", "set_temperature"]
        core.home.stop()

    asyncio.run(scenario())


def test_each_lamp_of_a_group_gets_the_color_temperature_that_it_has(tmp_path):
    async def scenario():
        narrow = light(name="narrow", min_color_temp_kelvin=2700)
        wide = light(name="wide", min_color_temp_kelvin=1000)
        group = light(name="group", min_color_temp_kelvin=1000,
                      entity_id=[narrow["entity_id"], wide["entity_id"]])
        core, tools, [_, lone, both] = tools_for(tmp_path, narrow, wide, group)
        warm = {"targets": [both], "action": "color_temperature", "value": 2200}
        result = await tools.control_home({"changes": [
            warm, {"targets": [lone], "action": "brightness", "value": 30}]})
        assert {(change["name"], change["target"]) for change in result["applied"]} == {
            ("Example narrow", "color temperature 2700 K"),
            ("Example wide", "color temperature 2200 K"), ("Example wide", "brightness 30%")}
        assert sorted(data["color_temp_kelvin"] for _, _, data in core.sent) == [2200, 2700]
        with pytest.raises(AppError, match="must not repeat"):  # The group has that lamp.
            await HomeTools(core.home, Store(tmp_path), "reader").control_home({"changes": [
                warm, {"targets": [lone], "action": "color", "value": "#FF0000"}]})
        core.home.stop()

    asyncio.run(scenario())


def test_a_group_with_more_members_than_are_known_is_refused(tmp_path):
    async def scenario():
        members = [light(name=f"light_{number}") for number in range(101)]
        group = light(name="group", entity_id=[row["entity_id"] for row in members])
        core, tools, handles = tools_for(tmp_path, *members, group)
        for action in ({"action": "turn_off", "value": None}, {"action": ["turn_off"]}):
            with pytest.raises(AppError, match="does not support|Choose a supported"):
                await tools.control_home({"changes": [{"targets": handles[-1:], **action}]})
        core.home.stop()

    asyncio.run(scenario())


def test_a_plan_is_limited_by_its_devices_and_not_by_their_changes(tmp_path):
    async def scenario():
        rows = [light(name=f"light_{number}") for number in range(33)]
        core, tools, handles = tools_for(tmp_path, *rows)
        changes = [("brightness", 30), ("color_temperature", 2700)]
        batch, mode, answer = await tools.plan_changes({"changes": [
            {"targets": handles[:32], "action": action, "value": value}
            for action, value in changes]})
        assert (len(batch), mode, answer) == (64, "allow", None)
        with pytest.raises(AppError, match="at most 32"):
            await tools.plan_changes({"changes": [
                {"targets": [handles[0]], "action": "brightness", "value": 30},
                {"targets": handles[1:], "action": "brightness", "value": 30}]})
        core.home.stop()

    asyncio.run(scenario())


def test_the_catalog_names_modes_and_limits(tmp_path):
    items = [entity(row, Units(CELSIUS)) for row in (cooler(), light(), fan())]
    ac, lit, ceiling = items
    rows = {row[2]: row for row in catalog_context(items, Store(tmp_path))["entities"]}
    assert rows["climate"][7:] == [[*ON_OFF, "temperature", "mode"], {
        "ranges": {"temperature": [16, 31, "°C"]}, "options": ["off", "cool", "heat"]}]
    assert rows["fan"][8] == {"options": ["Breeze"]}
    assert len(rows["light"]) == 8  # A lamp gets as close to a color temperature as it can.
    assert entity_summary(lit)["ranges"] == {"color_temperature": [2000, 6500, "K"]}
    assert entity_summary(ac)["ranges"] == {"temperature": [16, 31, "°C"]}
    assert entity_summary(ceiling)["ranges"] == {}


def test_the_catalog_does_not_change_whenever_a_player_plays():
    async def scenario():
        row = player("idle", features=4 | 256)
        core = Core(row)
        home, key = core.home, row["entity_id"]
        home.publish_inventory()

        def actions():
            return capabilities(home.catalog_snapshot()[0])

        assert actions() == ["turn_off", "volume"] and home._inventory_write is None
        core.show(key, ("playing", {"supported_features": 1 | 4 | 256}))
        # The catalog is built anew for the first time that the player can pause, not ever after.
        assert home._inventory_write and actions() == ["turn_off", "pause", "volume"]
        home.publish_inventory()
        for state, features in (("idle", 4 | 256), ("playing", 1 | 4 | 256), ("off", 0)):
            core.show(key, (state, {"supported_features": features}))
            assert home._inventory_write is None
            assert actions() == ["turn_off", "pause", "volume"]
        # Other limits or modes are another device to the model.
        core.show(key, ("off", {"max_temp": 30}))
        assert home._inventory_write
        home.stop()

    asyncio.run(scenario())


def test_what_a_player_offered_when_the_app_started_stays_in_the_catalog():
    async def scenario():
        row = player("playing", features=1 | 4)
        core = Core(row)
        core.home.call = lambda ws, number, command, **fields: call(command)
        key = row["entity_id"]

        async def call(command):
            return {"get_states": [row], "get_services": SERVICES, "get_config": {},
                    "config/entity_registry/list": [{"id": "tv", "entity_id": key}]}.get(
                        command, [])

        await core.home.refresh(force=True)
        core.show(key, ("idle", {"supported_features": 4}))
        [item] = core.home.catalog_snapshot()
        assert capabilities(item) == ["pause", "volume"]
        # It has nothing to pause, so that it does not matter that it cannot now.
        assert core.home.expected_change(item, "paused") == {**SET, "state": "idle"}
        core.home.stop()

    asyncio.run(scenario())


def test_the_limits_in_the_catalog_follow_the_units_that_are_chosen():
    async def scenario():
        core = Core(cooler())
        core.home.publish_inventory()
        for unit, limits in (("home", (61, 88, "°F")), (CELSIUS, (16, 31, "°C")),
                             (FAHRENHEIT, (61, 88, "°F"))):
            core.home.use_units({"temperature_unit": unit, "unit_system": "home"})
            [item] = await core.home.catalog()
            assert item.ranges == (("temperature", *limits),)
        profile = core.home._profile
        core.home.use_units({"temperature_unit": FAHRENHEIT, "unit_system": "home"})
        assert core.home._profile is profile  # Any other setting leaves the catalog.
        core.home.stop()

    asyncio.run(scenario())


def test_a_reading_shows_what_can_be_set():
    def shown(row):
        return dict(entity(row).values)

    assert shown(player(volume_level=0.299))["volume_pct"] == 30
    assert "volume_pct" not in shown(player(volume_level=None))
    assert shown(light(color_mode="xy", rgb_color=[255, 136, 0]))["color"] == "#FF8800"
    white = shown(light(color_mode="color_temp", rgb_color=[255, 200, 150],
                        color_temp_kelvin=2700))
    assert white == {"color_temp_kelvin": 2700}
    for odd in (None, [255, 0], [255, 0, 300], [1.5, 0, 0], "red"):
        assert "color" not in shown(light(color_mode="hs", rgb_color=odd))
    assert shown(humidifier())["mode"] == "auto"
    # An automation has a mode of another kind.
    assert shown(device("automation", "evening", "on", mode="single")) == {}


@pytest.mark.parametrize(("state", "told"), [
    ("Unwind", ("Unwind", True)), ("unknown", (None, True)), ("unavailable", (None, False))])
def test_a_device_whose_state_is_unknown_is_still_there(state, told):
    reading = entity(device("select", "scene", state, options=["Read", "Unwind"])).reading()
    assert (reading["state"], reading["availability"]) == told


def test_the_tool_offers_every_action_and_any_number():
    [tool] = [tool for tool in TOOLS if tool["name"] == "control_home"]
    change = tool["parameters"]["properties"]["changes"]["items"]["properties"]
    assert change["action"]["enum"] == list(ACTIONS)
    assert set(ACTIONS) == {
        "turn_on", "turn_off", "open", "close", "play", "pause", "brightness", "position", "speed",
        "volume", "temperature", "humidity", "mode", "color", "color_temperature", "select"}
    assert change["value"] == {"type": ["number", "string", "null"]}
