"""Measurements reach the agent in the units that Settings chooses."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from bratan_ai.assistant import HomeTools
from bratan_ai.demo import DemoHome
from bratan_ai.entities import entity_from_state
from bratan_ai.google_maps import WEATHER_FIELDS, MapsTurn, weather_value
from bratan_ai.home import HomeAssistant
from bratan_ai.store import Store
from bratan_ai.units import (
    CELSIUS,
    FAHRENHEIT,
    SIZES,
    SYSTEMS,
    Units,
    convert,
    convert_shown,
    in_unit,
)
from bratan_ai.web import create_app
from core_socket import device
from test_app import HTTP
from test_google_maps import HOME_FIXTURE, SOURCE, FixtureMaps, validate_places

METRIC, US = Units(CELSIUS, "metric"), Units(FAHRENHEIT, "us")


def sensor(state, unit, device_class="", name="reading", **attributes):
    return device("sensor", name, state, **attributes, **{
        key: value for key, value in (("unit_of_measurement", unit), ("device_class", device_class))
        if value})


def told(row, units):
    item = entity_from_state(row, {}, units=units)
    return item.state, item.unit


@pytest.mark.parametrize("state, unit, device_class, metric, us", [
    ("71.6", "°F", "temperature", ("22", "°C"), ("71.6", "°F")),
    ("-18.5", "°C", "temperature", ("-18.5", "°C"), ("-1.3", "°F")),
    # A difference has no zero of its own: 9 °F warmer is 5 °C warmer.
    ("9", "°F", "temperature_delta", ("5", "°C"), ("9", "°F")),
    ("5", "°C", "temperature_delta", ("5", "°C"), ("9", "°F")),
    ("9.8", "ft", "distance", ("2.987", "m"), ("9.8", "ft")),
    ("26.2", "mi", "distance", ("42.16", "km"), ("26.2", "mi")),
    ("9.04", "lb", "weight", ("4.1", "kg"), ("9.04", "lb")),
    ("250", "g", "weight", ("250", "g"), ("8.818", "oz")),
    ("1013.2", "hPa", "atmospheric_pressure", ("1013.2", "hPa"), ("29.92", "inHg")),
    ("2.4", "bar", "pressure", ("2.4", "bar"), ("34.81", "psi")),
    ("14.7", "psi", "atmospheric_pressure", ("101.4", "kPa"), ("14.7", "psi")),
    ("5", "m/s", "wind_speed", ("5", "m/s"), ("11.18", "mph")),
    ("12", "mm", "precipitation", ("12", "mm"), ("0.4724", "in")),
    # A counter keeps the digits that tell one reading from the next.
    ("123456.7", "gal", "water", ("467334.4", "L"), ("123456.7", "gal")),
    ("55", "%", "humidity", ("55", "%"), ("55", "%")),
    ("1.5", "kWh", "energy", ("1.5", "kWh"), ("1.5", "kWh")),
    # Without a device class "st" may be pieces, and "m" minutes. Degrees are always degrees.
    ("5", "st", "", ("5", "st"), ("5", "st")),
    ("5", "m", "", ("5", "m"), ("5", "m")),
    ("50", "°F", "", ("10", "°C"), ("50", "°F")),
    ("unavailable", "°F", "temperature", ("unavailable", "°C"), ("unavailable", "°F")),
    ("nan", "°F", "temperature", ("nan", "°C"), ("nan", "°F")),
    ("inf", "km", "distance", ("inf", "km"), ("inf", "mi")),
    ("22.50", None, "", ("22.50", None), ("22.50", None)),
])
def test_a_reading_is_told_in_the_chosen_units(state, unit, device_class, metric, us):
    row = sensor(state, unit, device_class)
    assert told(row, METRIC) == metric
    assert told(row, US) == us
    assert told(row, Units()) == (state, unit)
    item = entity_from_state(row, {}, units=US)
    assert item.shown_unit == (unit if item.unit != unit else None)


def test_each_choice_applies_to_its_own_measurements():
    rows = sensor("50", "°F", "temperature"), sensor("10", "mi", "distance")
    assert [told(row, Units(temperature=CELSIUS)) for row in rows] == [("10", "°C"), ("10", "mi")]
    assert [told(row, Units(system="metric")) for row in rows] == [
        ("50", "°F"), ("16.09", "km")]


def test_every_conversion_has_sizes_and_ends_in_its_system():
    for system, table in SYSTEMS.items():
        other = SYSTEMS["us" if system == "metric" else "metric"]
        for unit, to in table.items():
            assert any(unit in sizes and to in sizes for sizes in SIZES), (unit, to)
            assert to not in table and (to in other or to in other.values()), (unit, to)
            # There and back is the same measurement.
            assert convert(convert(1000.0, unit, to), to, unit) == pytest.approx(1000, rel=1e-3)
    assert len({unit for sizes in SIZES for unit in sizes}) == sum(map(len, SIZES))


def test_a_thermostat_set_to_whole_degrees_is_told_so():
    """Home Assistant shows 22 °C as 72 °F, which would be 22.2 °C."""
    for celsius in range(-30, 101):
        assert str(convert_shown(round(celsius * 1.8 + 32), "°F", CELSIUS)) == str(celsius)
    assert convert_shown(71, "°F", CELSIUS) == 21.5
    assert convert_shown(71.5, "°F", CELSIUS) == 21.9  # Whoever shows tenths means them.
    assert convert_shown(21, CELSIUS, "°F") == 69.8
    assert str(convert_shown(22.0, CELSIUS, CELSIUS)) == "22.0"


@pytest.mark.parametrize("domain", ["climate", "water_heater", "weather"])
def test_a_thermostat_names_the_unit_of_its_temperatures(domain):
    row = device(domain, "device", "cool", temperature_unit="°F", temperature=72,
                 current_temperature=75.2, current_humidity=40, min_temp=61, max_temp=88)
    for units, expected in ((METRIC, (22, 24, "°C")), (US, (72, 75.2, "°F")),
                            (Units(), (72, 75.2, "°F"))):
        values = dict(entity_from_state(row, {}, units=units).values)
        assert (values["temperature"], values["current_temperature"],
                values["temperature_unit"]) == expected
        assert values["current_humidity"] == 40
    # An older Home Assistant names no unit: they are in that of its own system.
    del row["attributes"]["temperature_unit"]
    values = dict(entity_from_state(row, {}, units=Units(home_temperature="°F")).values)
    assert (values["temperature"], values["temperature_unit"]) == (72, "°F")
    units = Units(CELSIUS, home_temperature="°F")
    assert dict(entity_from_state(row, {}, units=units).values)["temperature"] == 22
    # Off, it may show none.
    row["attributes"] |= {"temperature": None, "current_temperature": None}
    assert "temperature_unit" not in dict(entity_from_state(row, {}, units=METRIC).values)
    # Another device's attribute of that name could be anything.
    other = device("light", "lamp", "on", temperature=72)
    assert dict(entity_from_state(other, {}, units=METRIC).values) == {"temperature": 72}


def test_a_choice_applies_at_once_and_home_is_as_home_assistant_shows():
    async def scenario():
        rows = [sensor("50", "°F", "temperature"),
                device("climate", "ac", "cool", temperature=68)]
        home = HomeAssistant("fixture")

        @asynccontextmanager
        async def socket(**_):
            yield None

        async def call(_, number, command, **__):
            return {"get_states": rows, "get_services": {}, "get_config": {
                "unit_system": {"temperature": "°F", "length": "mi"}}}.get(command, [])

        home.socket, home.call, home.discovery_profile = socket, call, AsyncMock()
        await home.refresh(force=True)
        home.discovery_profile.return_value = home._profile

        async def read():
            climate, reading = await home.catalog()
            return (reading.state, reading.unit, dict(climate.values)["temperature"],
                    (await home.read(reading)).state)

        assert await read() == ("50", "°F", 68, "50")
        assert home.units.elsewhere() == Units("°F", "us", "°F", "us")
        home.use_units({"temperature_unit": CELSIUS, "unit_system": "home"})
        assert await read() == ("10", "°C", 20, "10")
        assert home.units.elsewhere() == Units(CELSIUS, "us", "°F", "us")
        # A later snapshot of the home keeps the choice.
        await home.refresh(force=True)
        assert await read() == ("10", "°C", 20, "10")
        home.use_units({"temperature_unit": "home", "unit_system": "metric"})
        assert await read() == ("50", "°F", 68, "50")
        assert home.units.elsewhere() == Units("°F", "metric", "°F", "us")
        home.stop()

    asyncio.run(scenario())


def test_history_is_read_in_the_units_that_the_agent_was_told():
    async def scenario():
        home, calls = HomeAssistant("fixture"), []

        @asynccontextmanager
        async def socket(**_):
            yield None

        items = [entity_from_state(sensor("50", "°F", kind, kind), {}, units=METRIC)
                 for kind in ("temperature", "temperature_delta")]
        metas = [{"statistic_id": item.id, "mean_type": 1, "unit_class": item.device_class,
                  "display_unit_of_measurement": "°F"} for item in items]

        async def call(_, number, command, **fields):
            calls.append(fields)
            if command == "recorder/get_statistics_metadata":
                return metas
            if command == "call_service":
                return {"response": {"history": {item.id: [
                    {"state": "68"}, {"state": "unavailable"}, {"state": "77.9"}]
                    for item in items}}}
            return {"max": 25.5}  # Home Assistant converts its statistics itself.

        home.socket, home.call = socket, call
        body = await home.analysis_statistics(items, None, "2026-01-10T00:00:00+00:00", ["max"])
        assert [row["unit"] for row in body["metadata"]] == ["°C", "°C"]
        assert [fields["units"] for fields in calls[1:]] == [
            {"temperature": "°C"}, {"temperature_delta": "°C"}]
        assert [row["max"] for row in body["rows"]] == [25.5, 25.5]
        points = await home.analysis_segments(items, "2026-01-09", "2026-01-10")
        assert [[point["state"] for point in points[item.id]] for item in items] == [
            ["20", "unavailable", "25.5"], ["37.8", "unavailable", "43.3"]]

        # Without a class Home Assistant cannot convert, and the answer names its own unit.
        for meta in metas:
            del meta["unit_class"]
        body = await home.analysis_statistics(items, None, "2026-01-10T00:00:00+00:00", ["max"])
        assert [row["unit"] for row in body["metadata"]] == ["°F", "°F"]
        assert "units" not in calls[-1]

    asyncio.run(scenario())


def test_the_weather_and_walks_come_in_the_chosen_units():
    def weather(temperature, precipitation, wind):
        return {"temperature": {"degrees": temperature[0], "unit": temperature[1]},
                "precipitation": {"qpf": {"quantity": precipitation[0], "unit": precipitation[1]}},
                "wind": {"speed": {"value": wind[0], "unit": wind[1]}},
                "airPressure": {"meanSeaLevelMillibars": 1013.2}, "relativeHumidity": 40}

    metric = {"temperature_c": 20, "rain_water_equivalent_mm": 25.4, "wind_speed_kmh": 16.09,
              "pressure_hpa": 1013.2, "humidity_pct": 40, "source": None}
    us = {"temperature_f": 68, "rain_water_equivalent_in": 1, "wind_speed_mph": 10,
          "pressure_inhg": 29.919, "humidity_pct": 40}
    us = {name: pytest.approx(value, rel=1e-3) for name, value in us.items()} | {"source": None}
    for body in (weather((20, "CELSIUS"), (25.4, "MILLIMETERS"), (16.09, "KILOMETERS_PER_HOUR")),
                 weather((68, "FAHRENHEIT"), (1, "INCHES"), (10, "MILES_PER_HOUR"))):
        assert weather_value(body, None, METRIC) == metric
        assert weather_value(body, None, US) == us
        mixed = weather_value(body, None, Units(CELSIUS, "us"))
        assert mixed["temperature_c"] == 20 and "wind_speed_mph" in mixed
    assert (metric.keys() | us.keys()) <= WEATHER_FIELDS.keys()

    async def walks():
        search = validate_places({"query": "coffee", "near": "$home", "limit": None,
                                  "extended_details": False, "max_walk_minutes": 10})
        for units, field, distance in ((METRIC, "distance_m", 800), (US, "distance_mi", 0.4971)):
            value = await MapsTurn(FixtureMaps(), 10).places(search, HOME_FIXTURE, units)
            first, _, unknown = [place["reachability"] for place in value["data"]["places"]]
            assert first == {"status": "within_limit", field: distance, "duration_s": 600,
                             "source": SOURCE}
            assert unknown[field] is None and unknown["status"] == "unverified"

    asyncio.run(walks())


def test_the_weather_is_told_as_home_assistant_would_unless_the_settings_choose(tmp_path):
    async def scenario():
        home, store = DemoHome(), Store(tmp_path)
        home.units = replace(home.units, home_temperature="°F", home_system="us")
        store.replace_maps_key("fixture-not-a-real-google-key")
        store.save_settings(maps_llm_verified=1)
        for chosen, expected in (("home", {"temperature_f": 32}), (CELSIUS, {"temperature_c": 0})):
            home.use_units({"temperature_unit": chosen, "unit_system": "home"})
            tools = HomeTools(home, store, "reader")
            tools.maps = MapsTurn(FixtureMaps(), 10)
            result = await tools.run("lookup_weather", {
                "location": "Tokyo", "times": [{"day": None, "hour": None}]})
            [row] = result["data"]["results"]
            assert row["weather"].items() >= expected.items()

    asyncio.run(scenario())


def test_settings_choose_the_units_from_the_next_reading_on(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            http, home = HTTP(app), app.state.runtime.home
            assert isinstance(home, DemoHome)
            assert (await home.catalog())[0].reading()["state"] == "22.5"
            status, body = await http.post("/api/settings", {
                "temperature_unit": FAHRENHEIT, "unit_system": "us"})
            assert status == 200, body
            settings = json.loads(body)["settings"]
            assert (settings["temperature_unit"], settings["unit_system"]) == (FAHRENHEIT, "us")
            reading = (await home.catalog())[0].reading()
            assert (reading["state"], reading["unit"]) == ("72.5", "°F")
            # Another setting leaves them.
            assert (await http.post("/api/settings", {"debug_mode": True}))[0] == 200
            assert home.units.temperature == FAHRENHEIT
            for wrong in ({"temperature_unit": "K"}, {"unit_system": "imperial"}):
                assert (await http.post("/api/settings", wrong))[0] == 400
        # The choice outlives a restart of the app.
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            assert app.state.runtime.home.units.temperature == FAHRENHEIT
        assert Store(tmp_path).settings()["unit_system"] == "us"

    asyncio.run(scenario())


def test_a_state_in_the_same_unit_is_the_very_same_text():
    assert in_unit("22.50", "°C", "°C") == "22.50"
    assert in_unit("0.0", "°F", "°C") == "-17.8"
    assert in_unit("31.99", "°F", "°C") == "0"  # Never "-0.0".
