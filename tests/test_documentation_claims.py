"""What the documentation may claim about wind, forecast and valve position.

The README must say what the code does. These tests pin that behaviour, so a text cannot drift
away from it again.

Run: pytest -p no:homeassistant --asyncio-mode=auto tests/test_documentation_claims.py
"""
from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.thermosmart.const import HEATING_MODE_AUTO
from custom_components.thermosmart.learning.clock import FakeClock
from custom_components.thermosmart.learning.runtime.ha_integration import build_runtime_cycle_input
from tests.helpers import make_state, make_weather_data, set_hass_states
from tests.test_coordinator_integration import _make_testable

_TEMP = "sensor.test_temp"
_TRV = "climate.test_trv"
# Wednesday night, hours before the comfort window opens: preheating must not raise the target.
_NIGHT = datetime(2026, 1, 7, 23, 30, tzinfo=timezone.utc)
_CFG = {"comfort_temp": 21.0, "night_temp": 18.0, "temp_sensors": [_TEMP], "climate_entities": [_TRV]}


def _coord(base_target, *, suppression):
    coord = _make_testable(_CFG)
    coord._clock = FakeClock(_NIGHT)
    coord._mode = HEATING_MODE_AUTO
    coord._is_summer = False
    coord._resolve_base_target = MagicMock(return_value=base_target)
    coord.weather_engine.compute_temperature_offset.return_value = 1.5
    coord.weather_engine.compute_forecast_suppression.return_value = suppression
    return coord


async def _zone(coord, *, outdoor, room, **weather):
    coord.weather_engine.async_get_data = AsyncMock(
        return_value=make_weather_data(outdoor_temp=outdoor, **weather))
    coord._sensor_ema[_TEMP] = room
    coord._sensor_fast_prev_raw.pop(_TEMP, None)
    coord._sensor_fast_dip_pending.pop(_TEMP, None)
    set_hass_states(coord, {_TEMP: make_state(room)})
    return (await coord._async_update_data())["zone"]


async def test_wind_and_solar_do_not_move_the_target():
    """Wind speed and solar radiation are read, but they do not change the room target."""
    calm = await _zone(_coord(21.0, suppression=1.0), outdoor=-5.0, room=19.0,
                       wind_speed=0.0, solar_radiation=0.0)
    storm = await _zone(_coord(21.0, suppression=1.0), outdoor=-5.0, room=19.0,
                        wind_speed=25.0, solar_radiation=900.0)
    assert calm["effective_target"] == storm["effective_target"] == 21.0
    assert calm["weather_offset"] == storm["weather_offset"] == 0.0


async def test_forecast_never_lowers_a_comfort_target():
    """L3: in a comfort window the target is the configured comfort temperature, whatever the forecast."""
    for suppression in (1.0, 0.5, 0.0):
        zone = await _zone(_coord(21.0, suppression=suppression), outdoor=15.0, room=19.0)
        assert zone["effective_target"] == 21.0, suppression


async def test_forecast_changes_nothing_in_the_standard_night_window():
    """L3: at the night temperature the forecast has nothing to pull the target towards."""
    for suppression in (1.0, 0.5, 0.0):
        zone = await _zone(_coord(18.0, suppression=suppression), outdoor=15.0, room=18.0)
        assert zone["effective_target"] == 18.0, suppression


def test_the_valve_position_does_not_reach_learning():
    """Learning is given the room temperature, the controller's demand and the device's
    ``hvac_action``. A reported valve position is not part of its input (it is shown in the
    heating-activity diagnostics only), and the README must not say otherwise."""
    cycle = build_runtime_cycle_input(
        "zone", {"current_temp": 19.0, "effective_target": 21.0, "trv_setpoint": 22.0,
                 "tpi_duty_cycle": 40.0, "_hvac_action": "heating",
                 "heating_activity": {"reported_valve_position_pct": 55.0}},
        ts_iso="2026-01-12T08:00:00+00:00")
    assert cycle.valve_opening is None
    assert cycle.hvac_action == "heating"
