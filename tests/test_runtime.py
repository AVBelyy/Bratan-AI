"""What the routes share, the demo home, and the small checks in front of the database."""

import asyncio
import json
from datetime import UTC

import pytest
from bratan_ai.context import local_reading, time_zone
from bratan_ai.demo import DemoHome, DemoProvider
from bratan_ai.entities import entity_from_state
from bratan_ai.errors import AppError
from bratan_ai.provider import ModelResult
from bratan_ai.runtime import VoiceTickets


def test_only_so_many_calls_wait_to_connect():
    tickets = VoiceTickets()
    for _ in range(20):
        tickets.issue("reader", "thread")
    with pytest.raises(AppError, match="Too many voice sessions"):
        tickets.issue("reader", "thread")


@pytest.mark.parametrize("name", ["Mars/Olympus", "../zone", None])
def test_an_unknown_time_zone_is_utc(name):
    assert time_zone(name) == (UTC, "UTC")


def test_a_time_that_is_none_stays_as_home_assistant_wrote_it():
    reading = local_reading({"last_changed": "yesterday"}, "UTC")
    assert reading["last_changed"] == "yesterday"


@pytest.mark.parametrize(("state", "registry"), [
    ({"entity_id": "not an entity"}, None), ({}, None),
    ({"entity_id": "light.example_lamp"}, {"hidden_by": "user"}),
    ({"entity_id": "light.example_lamp"}, {"disabled_by": "user"})])
def test_a_hidden_or_nameless_device_is_no_entity(state, registry):
    assert entity_from_state(state, registry) is None


def test_the_demo_lamp_obeys_a_revoked_permission():
    with pytest.raises(AppError, match="revoked"):
        asyncio.run(DemoHome().change([(None, "on")], lambda: False))


@pytest.mark.parametrize(("output", "said"), [
    ({"error": "Not today."}, "Not today."), ({"readings": [{}]}, "This device is unavailable.")])
def test_the_demo_says_what_went_wrong(output, said):
    *words, result = DemoProvider().script([
        {"role": "user", "content": "The lamp"},
        {"type": "function_call_output", "output": json.dumps(output)}])
    assert "".join(words) == said and isinstance(result, ModelResult)
