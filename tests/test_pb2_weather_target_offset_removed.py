"""PB2 — remove the hidden outdoor-temperature offset to the room target.

The desired room target is the user's intended/scheduled value. Outdoor temperature
still drives heating EFFORT (the TPI outdoor term) and preheat, but no longer silently
redefines the target. These exercise the real coordinator.

Run: pytest -p no:homeassistant --asyncio-mode=auto tests/test_pb2_weather_target_offset_removed.py
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.thermosmart.const import HEATING_MODE_AUTO, HEATING_MODE_COMFORT
from tests.helpers import make_coordinator, make_state, make_weather_data, set_hass_states
from tests.test_coordinator_integration import _make_testable

_TEMP = "sensor.test_temp"
_TRV = "climate.test_trv"
_CFG = {"comfort_temp": 21.0, "temp_sensors": [_TEMP], "climate_entities": [_TRV]}
_OUTDOORS = [-15.0, -5.0, 0.0, 5.0, 10.0, 12.0, 18.0, 25.0]


def _auto_coord(offset_return=1.5):
    coord = _make_testable(_CFG)
    coord._mode = HEATING_MODE_AUTO
    coord._is_summer = False
    coord._resolve_base_target = MagicMock(return_value=21.0)
    # Simulate the old weather engine still RETURNING an offset — PB2 must ignore it.
    coord.weather_engine.compute_temperature_offset.return_value = offset_return
    coord.weather_engine.compute_forecast_suppression.return_value = 1.0
    return coord


async def _zone_at(coord, outdoor, room):
    coord.weather_engine.async_get_data = AsyncMock(
        return_value=make_weather_data(outdoor_temp=outdoor))
    coord._sensor_ema[_TEMP] = room
    coord._sensor_fast_prev_raw.pop(_TEMP, None)
    coord._sensor_fast_dip_pending.pop(_TEMP, None)
    set_hass_states(coord, {_TEMP: make_state(room)})
    return (await coord._async_update_data())["zone"]


class TestTargetUnaffectedByOutdoor:
    async def test_effective_target_constant_across_outdoor(self):
        """AUTO comfort window: effective_target stays the configured 21.0 at every
        outdoor temperature — the former 22.5/21.5/21.0 ladder (and its oscillation)
        is gone — even though compute_temperature_offset still returns a non-zero value."""
        coord = _auto_coord(offset_return=1.5)
        targets = []
        for outdoor in _OUTDOORS:
            z = await _zone_at(coord, outdoor, room=19.0)
            targets.append(z["effective_target"])
            assert z["weather_offset"] == 0.0
        assert all(t == 21.0 for t in targets), targets

    async def test_negative_offset_does_not_lower_target(self):
        coord = _auto_coord(offset_return=-1.0)
        z = await _zone_at(coord, outdoor=18.0, room=21.5)
        assert z["weather_offset"] == 0.0
        assert z["effective_target"] == 21.0

    async def test_weather_offset_sensor_value_zero(self):
        """The diagnostic weather_offset remains present (compatibility), reporting 0."""
        coord = _auto_coord(offset_return=2.0)
        z = await _zone_at(coord, outdoor=-10.0, room=20.0)
        assert "weather_offset" in z and z["weather_offset"] == 0.0


class TestBoostHoldNotResetByOutdoor:
    async def test_boost_hold_survives_outdoor_change(self):
        """Pre-PB2 the outdoor offset shifted effective_target (e.g. 21→22.5), which
        tripped the H1 target-change hold reset. With the offset gone the target is
        stable, so a latched at-target hold is preserved across an outdoor change."""
        coord = _auto_coord(offset_return=1.5)   # would have pushed target to 22.5
        coord._boost_suppress_hold = True
        coord._boost_hold_target = 21.0
        # Room at target, cold outdoor: target stays 21.0 → no target-change reset.
        await _zone_at(coord, outdoor=-5.0, room=21.0)
        assert coord._boost_suppress_hold is True


class TestOutdoorStillDrivesEffort:
    async def test_tpi_duty_responds_to_outdoor_while_target_constant(self):
        """Outdoor temperature still influences TPI heating EFFORT: colder outdoor →
        higher duty — while effective_target is unchanged."""
        coord = _auto_coord(offset_return=0.0)
        # Room just below target so the TPI duty is partial (not saturated at 100 %),
        # letting the outdoor feed-forward term differentiate the two cases.
        cold = await _zone_at(coord, outdoor=-15.0, room=20.8)
        warm = await _zone_at(coord, outdoor=18.0, room=20.8)
        assert cold["effective_target"] == warm["effective_target"] == 21.0
        assert cold["tpi_duty_cycle"] > warm["tpi_duty_cycle"]


class TestOffsetIgnoredAcrossPresets:
    @pytest.mark.parametrize("mode", [HEATING_MODE_AUTO, HEATING_MODE_COMFORT])
    async def test_offset_ignored(self, mode):
        coord = _make_testable(_CFG)
        coord._mode = mode
        coord._is_summer = False
        coord._resolve_base_target = MagicMock(return_value=21.0)
        coord.weather_engine.compute_temperature_offset.return_value = 1.5
        coord.weather_engine.compute_forecast_suppression.return_value = 1.0
        z = await _zone_at(coord, outdoor=-5.0, room=19.0)
        assert z["weather_offset"] == 0.0
        assert z["effective_target"] == 21.0
