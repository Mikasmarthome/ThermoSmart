"""A05-07: a direct-valve or calibration write that fails is a failure, not a successful dispatch."""
from __future__ import annotations

import pytest

from unittest.mock import AsyncMock

from tests.helpers import make_coordinator, make_state, set_hass_states

_TRV, _VALVE = "climate.test_trv", "number.test_valve"
_CAL = "number.test_cal"
_RANGE = {"min": 0, "max": 100, "step": 1}


def _valve_coord():
    c = make_coordinator({"climate_entities": [_TRV]})
    c._auto_valve_map = {_TRV: _VALVE}
    c._device_profiles = {}
    set_hass_states(c, {_VALVE: make_state("30", _RANGE)})
    c.hass.services.async_call = AsyncMock()
    return c


@pytest.mark.asyncio
async def test_a_rejected_valve_write_is_counted_as_failed():
    c = _valve_coord()

    c.hass.services.async_call = AsyncMock(side_effect=RuntimeError("device rejected the position"))
    stats = await c._async_set_valve_percent(c.zone_cfg, 60.0)
    assert stats.targets_total == 1 and stats.targets_failed == 1 and stats.targets_succeeded == 0


@pytest.mark.asyncio
async def test_a_valve_write_waits_for_the_device_and_succeeds_normally():
    c = _valve_coord()
    stats = await c._async_set_valve_percent(c.zone_cfg, 60.0)
    call = c.hass.services.async_call.call_args
    assert call.kwargs.get("blocking") is True, "the write is awaited, not queued and forgotten"
    assert stats.targets_succeeded == 1 and stats.targets_failed == 0


@pytest.mark.asyncio
async def test_a_rejected_calibration_write_is_logged_and_does_not_raise(caplog):
    c = make_coordinator({"climate_entities": [_TRV], "temp_sensors": ["sensor.test_temp"]})
    c._auto_calibration_map = {_TRV: _CAL}
    c._auto_temp_source_map = {}
    c._device_profiles = {}
    c._calibration_offsets = {}
    c._trv_offline = set()
    set_hass_states(c, {_TRV: make_state("heat", {"current_temperature": 18.0}), _CAL: make_state("0.0")})

    c.hass.services.async_call = AsyncMock(side_effect=RuntimeError("write failed"))
    with caplog.at_level("WARNING"):
        await c._async_calibrate_trvs(c.zone_cfg, {"current_temp": 20.0, "room_reference_available": True})
    assert any("calibration" in r.message and "not accepted" in r.message for r in caplog.records)
