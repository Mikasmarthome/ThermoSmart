"""A05-10: a restored manual override keeps the schedule period it was set in, so a boundary passed
while Home Assistant was down ends it (it used to be re-anchored to the period at restore time)."""
from __future__ import annotations

import pytest

from custom_components.thermosmart.const import HEATING_MODE_AUTO
from tests.helpers import make_coordinator, make_weather_data

_CFG = {"comfort_temp": 21.0, "temp_sensors": [], "climate_entities": ["climate.test_trv"]}


def test_set_override_keeps_a_given_period_and_defaults_to_the_current_one():
    c = make_coordinator()
    c.set_override(23.0, period="a_period_that_is_over")
    assert c._override_schedule_period == "a_period_that_is_over"
    c.set_override(23.0)
    assert c._override_schedule_period == c._current_schedule_period()
    c.set_override(0.0, period="x")
    assert c._override is None and c._override_schedule_period is None


@pytest.mark.asyncio
async def test_restored_override_from_an_earlier_period_ends_on_the_first_cycle():
    c = make_coordinator()
    c.set_override(25.0, period="a_period_that_is_over")
    result = await c._compute_recommendation(
        {**c.zone_cfg}, make_weather_data(), HEATING_MODE_AUTO)
    assert c._override is None and result["override_active"] is False


@pytest.mark.asyncio
async def test_restored_override_from_the_current_period_is_kept():
    c = make_coordinator()
    c.set_override(25.0, period=c._current_schedule_period())
    result = await c._compute_recommendation(
        {**c.zone_cfg}, make_weather_data(), HEATING_MODE_AUTO)
    assert c._override == 25.0 and result["override_active"] is True
