"""Exercise exact HA service payloads and postconditions without physical devices."""

import asyncio

import pytest
from bratan_ai.controls import state_matches
from core_socket import Core, device


@pytest.mark.parametrize(
    "domain,attrs,desired,service,data,after",
    [
        (
            "light",
            {"supported_color_modes": ["brightness"], "brightness": 64},
            "on",
            "turn_on",
            {},
            {"state": "on", "brightness": 64},
        ),
        (
            "light",
            {"supported_color_modes": ["brightness"], "brightness": 64},
            {"action": "brightness", "value": 40},
            "turn_on",
            {"brightness_pct": 40},
            {"state": "on", "brightness": 102},
        ),
        (
            "cover",
            {"supported_features": 7, "current_position": 0},
            {"action": "position", "value": 40},
            "set_cover_position",
            {"position": 40},
            {"state": "open", "current_position": 40},
        ),
        (
            "fan",
            {"supported_features": 1, "percentage": 0},
            {"action": "speed", "value": 60},
            "set_percentage",
            {"percentage": 60},
            {"state": "on", "percentage": 60},
        ),
        (
            "select",
            {"options": ["Off", "Blackout"]},
            "Blackout",
            "select_option",
            {"option": "Blackout"},
            {"state": "Blackout"},
        ),
    ],
)
def test_exact_service_payload_and_verified_attribute(domain, attrs, desired, service, data, after):
    async def scenario():
        row = device(domain, "device", "off", **attrs)
        shown = after["state"], {key: value for key, value in after.items() if key != "state"}
        core = Core(row, reports={row["entity_id"]: shown})
        [item] = core.home.catalog_snapshot()
        [result] = await core.home.change([(item, desired)], lambda: True)
        assert result == {"outcome": "verified", "state": after["state"]}
        assert core.sent == [(item.id, service, data)]
        core.home.stop()

    asyncio.run(scenario())


def test_percentage_is_not_verified_by_power_state_alone():
    row = {"state": "on", "attributes": {"brightness": 255}}
    assert not state_matches(row, {"action": "brightness", "value": 40}, "turn_on")
    assert not state_matches(
        {"state": "open", "attributes": {}},
        {"action": "position", "value": 40},
        "set_cover_position",
    )
