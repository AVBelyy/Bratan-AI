"""Exercise exact HA service payloads and postconditions without physical devices."""

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest
from bratan_ai.controls import state_matches
from bratan_ai.entities import entity_from_state
from bratan_ai.errors import AppError
from bratan_ai.home import HomeAssistant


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
def test_exact_service_payload_and_verified_attribute(
    tmp_path, domain, attrs, desired, service, data, after
):
    async def scenario():
        home = HomeAssistant("fixture")
        state = {"entity_id": domain + ".example", "state": "off", "attributes": deepcopy(attrs)}
        entry = {"id": "stable-id"}
        home._services = {
            domain: {
                name: {}
                for name in [
                    "turn_on",
                    "turn_off",
                    "open_cover",
                    "close_cover",
                    "set_cover_position",
                    "set_percentage",
                    "select_option",
                ]
            }
        }
        item = entity_from_state(state, entry, services=home._services)
        home.read = AsyncMock(return_value=item)
        sent = []

        @asynccontextmanager
        async def socket():
            yield None

        async def call(_ws, _id, command, **fields):
            if command == "config/entity_registry/get":
                return entry
            if command == "get_states":
                return [state]
            assert command == "call_service"
            sent.append(fields)
            state["state"] = after["state"]
            state["attributes"].update({k: v for k, v in after.items() if k != "state"})
            return {}

        home.socket, home.call = socket, call
        result = await home.change(item, desired, lambda: True)
        assert result["outcome"] == "verified"
        assert sent == [
            {
                "domain": domain,
                "service": service,
                "target": {"entity_id": item.id},
                **({"service_data": data} if data else {}),
            }
        ]

    asyncio.run(scenario())


def test_percentage_is_not_verified_by_power_state_alone():
    row = {"state": "on", "attributes": {"brightness": 255}}
    assert not state_matches(row, {"action": "brightness", "value": 40}, "turn_on")
    assert not state_matches(
        {"state": "open", "attributes": {}},
        {"action": "position", "value": 40},
        "set_cover_position",
    )


@pytest.mark.parametrize("revoked", ["identity", "capability", "permission"])
def test_last_moment_rechecks_prevent_dispatch(revoked):
    async def scenario():
        home = HomeAssistant("fixture")
        state = {
            "entity_id": "light.example",
            "state": "off",
            "attributes": {"supported_color_modes": ["brightness"]},
        }
        entry = {"id": "fixture"}
        home._services = {"light": {"turn_on": {}, "turn_off": {}}}
        item = entity_from_state(state, entry, services=home._services)
        home.read = AsyncMock(return_value=item)
        sent = []

        @asynccontextmanager
        async def socket():
            yield None

        async def call(_ws, _id, command, **fields):
            if command == "config/entity_registry/get":
                return {"id": "replacement"} if revoked == "identity" else entry
            if command == "get_states":
                if revoked == "capability":
                    state["attributes"]["supported_color_modes"] = ["onoff"]
                return [state]
            sent.append(fields)

        home.socket, home.call = socket, call
        with pytest.raises(AppError):
            await home.change(
                item, {"action": "brightness", "value": 40}, lambda: revoked != "permission"
            )
        assert not sent

    asyncio.run(scenario())
