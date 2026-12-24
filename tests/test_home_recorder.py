"""What Home Assistant's recorder may answer to a calculation, and what stops one."""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from bratan_ai.entities import Entity
from bratan_ai.errors import AppError
from bratan_ai.home import HomeAssistant

SENSOR = Entity("sensor.example_energy", "meter", "Meter", "21", "kWh")
START, END = "2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00"
META = {"statistic_id": SENSOR.id, "mean_type": 1, "has_sum": True}


def recorder(*answers):
    """Home Assistant with these answers of its recorder, one after another."""
    home = HomeAssistant("fixture")

    @asynccontextmanager
    async def socket(**_):
        yield None

    home.socket, home.call = socket, AsyncMock(side_effect=answers)
    return home


@pytest.mark.parametrize(("answers", "metrics", "resolution", "refusal"), [
    ([{}], ["max"], None, "Invalid Home Assistant statistics metadata"),
    ([[]], ["max"], None, "Statistics are unavailable for Meter"),
    ([[{**META, "mean_type": 2}]], ["mean"], None, "does not preserve numeric extrema"),
    ([[{**META, "has_sum": False}]], ["change"], None, "only for a statistic with an accumulated"),
    ([[META], []], ["max"], "hour", "Invalid Home Assistant statistics series"),
    ([[META], []], ["max"], None, "Invalid Home Assistant statistic"),
])
def test_statistics_that_cannot_answer_say_why(answers, metrics, resolution, refusal):
    with pytest.raises(AppError, match=refusal):
        asyncio.run(recorder(*answers).analysis_statistics(
            [SENSOR], START, END, metrics, resolution=resolution))


def test_a_statistic_covers_the_period_asked_for():
    home = recorder([META], {"max": 5})
    result = asyncio.run(home.analysis_statistics([SENSOR], START, END, ["max"]))
    assert result["rows"] == [{"max": 5, "entity_id": SENSOR.id}]
    assert home.call.await_args.kwargs["fixed_period"] == {"start_time": START, "end_time": END}


@pytest.mark.parametrize(("answer", "code", "refusal"), [
    (AppError("Refused.", code="service_validation_error"), 413, "exceeded HA's record limit"),
    (AppError("Offline.", 503), 503, "Offline."),
    ({"response": {"history": {SENSOR.id: [{}] * 1002}}}, 413, "exceeded the analysis limit"),
])
def test_raw_history_is_whole_or_refused(answer, code, refusal):
    with pytest.raises(AppError, match=refusal) as refused:
        asyncio.run(recorder(answer).analysis_segments([SENSOR], START, END))
    assert refused.value.status == code


def test_raw_history_needs_the_recorders_action():
    home = recorder()
    home._services = {"recorder": {"purge": {}}}
    with pytest.raises(AppError, match="lacks bounded recorder.get_history"):
        asyncio.run(home.analysis_segments([SENSOR], START, END))
