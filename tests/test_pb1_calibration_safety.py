"""PB1 — minimal calibration safety fix (two confirmed defects).

Defect 1: do not auto-calibrate when there is no valid INDEPENDENT room-temperature
          reference (current_temp is the TRV's own current_temperature fallback) —
          calibrating a TRV against its own sensor is circular.
Defect 2: do not calibrate when the EXISTING calibration value cannot be reliably read
          (unavailable / unknown / non-numeric); preserve legitimate zero values.

These call the REAL TRVControlMixin._async_calibrate_trvs (the integration harness stubs
it, so it is otherwise uncovered). Run with:
    pytest -p no:homeassistant --asyncio-mode=auto tests/test_pb1_calibration_safety.py
"""
from __future__ import annotations

import pytest

from custom_components.thermosmart.const import HEATING_MODE_COMFORT
from tests.helpers import make_coordinator, make_state, make_weather_data, set_hass_states

_CLIMATE = "climate.test_trv"
_CAL = "number.test_cal"
_TEMP = "sensor.test_temp"
_CFG = {"climate_entities": [_CLIMATE], "temp_sensors": [_TEMP], "comfort_temp": 21.0}


def _cal_coord():
    """Coordinator wired for a single auto-calibration TRV, real calibration method."""
    coord = make_coordinator(_CFG)
    coord._auto_calibration_map = {_CLIMATE: _CAL}
    coord._auto_temp_source_map = {}
    coord._device_profiles = {}
    coord._calibration_offsets = {}
    coord._trv_offline = set()
    return coord


def _states(*, trv_temp=19.0, cal_value="0.0"):
    return {
        _CLIMATE: make_state("heat", {"current_temperature": trv_temp}),
        _CAL: make_state(cal_value),
    }


def _rec(*, room_temp=20.0, room_reference_available=True):
    rec = {"current_temp": room_temp}
    if room_reference_available is not None:
        rec["room_reference_available"] = room_reference_available
    return rec


async def _calibrate(coord, rec):
    await coord._async_calibrate_trvs(coord.zone_cfg, rec)
    return coord.hass.services.async_call


# ════════════════════════════════════════════════════════════════════════════
# Defect 1 — require an independent room-temperature reference (no TRV fallback)
# ════════════════════════════════════════════════════════════════════════════

class TestDefect1IndependentReference:
    @pytest.mark.asyncio
    async def test_no_calibration_on_trv_fallback(self):
        coord = _cal_coord()
        set_hass_states(coord, _states(trv_temp=19.0, cal_value="0.0"))
        call = await _calibrate(coord, _rec(room_temp=20.0, room_reference_available=False))
        assert not call.called            # TRV fallback → no independent reference → skip

    @pytest.mark.asyncio
    async def test_no_calibration_when_flag_absent(self):
        """Conservative: a recommendation without the flag does not calibrate."""
        coord = _cal_coord()
        set_hass_states(coord, _states(trv_temp=19.0, cal_value="0.0"))
        call = await _calibrate(coord, _rec(room_temp=20.0, room_reference_available=None))
        assert not call.called

    @pytest.mark.asyncio
    async def test_calibration_proceeds_with_independent_reference(self):
        coord = _cal_coord()
        set_hass_states(coord, _states(trv_temp=19.0, cal_value="0.0"))
        call = await _calibrate(coord, _rec(room_temp=20.0, room_reference_available=True))
        assert call.called                # offset 1.0 vs current 0.0 → write
        args, _ = call.call_args
        assert args[0] == "number" and args[1] == "set_value"
        assert args[2]["entity_id"] == _CAL
        assert float(args[2]["value"]) == 1.0


# ════════════════════════════════════════════════════════════════════════════
# Defect 2 — require a reliably-readable existing calibration value (keep zeros)
# ════════════════════════════════════════════════════════════════════════════

class TestDefect2ReadableCalibration:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("cal_value", ["unavailable", "unknown", "None", "n/a", ""])
    async def test_no_calibration_when_value_unreadable(self, cal_value):
        coord = _cal_coord()
        set_hass_states(coord, _states(trv_temp=19.0, cal_value=cal_value))
        call = await _calibrate(coord, _rec(room_temp=20.0))  # offset 1.0 would write
        assert not call.called            # unreadable existing value → skip (not assume 0.0)

    @pytest.mark.asyncio
    async def test_legitimate_zero_is_preserved(self):
        """A real 0.0 calibration value is readable → calibration still proceeds."""
        coord = _cal_coord()
        set_hass_states(coord, _states(trv_temp=19.0, cal_value="0.0"))
        call = await _calibrate(coord, _rec(room_temp=20.0))
        assert call.called
        assert float(call.call_args[0][2]["value"]) == 1.0

    @pytest.mark.asyncio
    async def test_legitimate_zero_int_is_preserved(self):
        coord = _cal_coord()
        set_hass_states(coord, _states(trv_temp=19.0, cal_value="0"))
        call = await _calibrate(coord, _rec(room_temp=20.0))
        assert call.called


# ════════════════════════════════════════════════════════════════════════════
# Existing behavior preserved
# ════════════════════════════════════════════════════════════════════════════

class TestExistingBehaviorPreserved:
    @pytest.mark.asyncio
    async def test_writes_expected_offset_on_divergence(self):
        coord = _cal_coord()
        set_hass_states(coord, _states(trv_temp=18.0, cal_value="0.0"))  # offset 2.0
        call = await _calibrate(coord, _rec(room_temp=20.0))
        assert call.called and float(call.call_args[0][2]["value"]) == 2.0

    @pytest.mark.asyncio
    async def test_no_write_within_threshold(self):
        """A change < 0.5 °C from the current value is still suppressed (unchanged)."""
        coord = _cal_coord()
        set_hass_states(coord, _states(trv_temp=19.0, cal_value="1.0"))  # offset 1.0 == current
        call = await _calibrate(coord, _rec(room_temp=20.0))
        assert not call.called

    @pytest.mark.asyncio
    async def test_implausible_offset_still_skipped(self):
        """The existing plausibility limit still rejects large offsets (unchanged)."""
        coord = _cal_coord()
        set_hass_states(coord, _states(trv_temp=10.0, cal_value="0.0"))  # offset 10.0 > 7.0
        call = await _calibrate(coord, _rec(room_temp=20.0))
        assert not call.called


# ════════════════════════════════════════════════════════════════════════════
# Producer — coordinator exposes room_reference_available correctly
# ════════════════════════════════════════════════════════════════════════════

class TestRoomReferenceFlag:
    @pytest.mark.asyncio
    async def test_flag_true_with_independent_sensor(self):
        coord = make_coordinator(_CFG)
        set_hass_states(coord, {_TEMP: make_state(20.0)})
        res = await coord._compute_recommendation(
            _CFG, make_weather_data(outdoor_temp=10.0), HEATING_MODE_COMFORT)
        assert res["current_temp"] == 20.0
        assert res["room_reference_available"] is True

    @pytest.mark.asyncio
    async def test_flag_false_on_trv_fallback(self):
        cfg = dict(_CFG, temp_sensors=[])     # no independent sensor
        coord = make_coordinator(cfg)
        set_hass_states(coord, {_CLIMATE: make_state("heat", {"current_temperature": 20.0})})
        res = await coord._compute_recommendation(
            cfg, make_weather_data(outdoor_temp=10.0), HEATING_MODE_COMFORT)
        assert res["current_temp"] == 20.0          # TRV fallback value
        assert res["room_reference_available"] is False
