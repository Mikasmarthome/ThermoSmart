"""PB3 — external-temperature transmission threshold reduced 0.5°C → 0.3°C.

Exercises the REAL TRVControlMixin._async_write_external_temp decision (inclusive, with
the epsilon-safe comparator `abs(current_val - room_temp) < 0.3 - 1e-9` as a skip
condition). Asserts actual service-call decisions.

Run: pytest -p no:homeassistant --asyncio-mode=auto tests/test_pb3_external_temp_threshold.py
"""
from __future__ import annotations

import pytest

from tests.helpers import make_coordinator, make_state, set_hass_states

_TRV = "climate.test_trv"
_EXT = "number.ext"
_CFG = {"climate_entities": [_TRV]}


def _coord():
    coord = make_coordinator(_CFG)
    coord._active_control = True
    coord._auto_ext_temp_map = {_TRV: _EXT}
    coord._device_profiles = {}
    return coord


async def _wrote(coord, *, device_val, fast, ext_unit="°C"):
    """Run the real method once; return (did_write, written_value_or_None)."""
    set_hass_states(coord, {_EXT: make_state(device_val, {"unit_of_measurement": ext_unit})})
    await coord._async_write_external_temp(coord.zone_cfg, {"fast_room_temp": fast, "room_reference_available": True})
    call = coord.hass.services.async_call
    if not call.called:
        return False, None
    return True, call.call_args[0][2]["value"]


class TestThresholdBoundary:
    @pytest.mark.asyncio
    async def test_diff_0_2_skips(self):
        did, _ = await _wrote(_coord(), device_val=20.5, fast=20.3)   # |Δ|=0.2
        assert did is False

    @pytest.mark.asyncio
    async def test_diff_exactly_0_3_writes(self):
        did, val = await _wrote(_coord(), device_val=20.5, fast=20.8)  # |Δ|=0.3
        assert did is True and val == 20.8

    @pytest.mark.asyncio
    async def test_diff_0_4_writes(self):
        did, val = await _wrote(_coord(), device_val=20.5, fast=20.9)  # |Δ|=0.4
        assert did is True and val == 20.9

    @pytest.mark.asyncio
    async def test_increasing_and_decreasing(self):
        up, _ = await _wrote(_coord(), device_val=20.0, fast=20.3)     # +0.3 → write
        down, _ = await _wrote(_coord(), device_val=20.3, fast=20.0)   # −0.3 → write
        assert up is True and down is True
        near_up, _ = await _wrote(_coord(), device_val=20.0, fast=20.2)   # +0.2 → skip
        near_down, _ = await _wrote(_coord(), device_val=20.2, fast=20.0) # −0.2 → skip
        assert near_up is False and near_down is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("device_val,fast", [
        (20.0, 20.3), (20.3, 20.6), (20.6, 20.9), (20.9, 21.2),
        (19.4, 19.7), (21.1, 21.4), (20.7, 20.4), (21.5, 21.2),
    ])
    async def test_exact_0_3_boundary_many_decimal_pairs_write(self, device_val, fast):
        """Every genuine 0.3°C step must transmit despite 0.1-quantized float deltas."""
        did, _ = await _wrote(_coord(), device_val=device_val, fast=fast)
        assert did is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("device_val,fast", [
        (20.0, 20.2), (20.3, 20.5), (20.6, 20.8), (21.1, 20.9), (19.7, 19.5),
    ])
    async def test_0_2_pairs_skip(self, device_val, fast):
        did, _ = await _wrote(_coord(), device_val=device_val, fast=fast)
        assert did is False


class TestNoiseAndStability:
    @pytest.mark.asyncio
    async def test_stable_no_write(self):
        did, _ = await _wrote(_coord(), device_val=20.5, fast=20.5)
        assert did is False

    @pytest.mark.asyncio
    async def test_alternating_0_1_noise_no_write(self):
        """±0.1°C around the device value (0.2 peak-to-peak) stays below 0.3 → no write."""
        coord = _coord()
        hi, _ = await _wrote(coord, device_val=20.5, fast=20.6)
        lo, _ = await _wrote(coord, device_val=20.5, fast=20.4)
        assert hi is False and lo is False


class TestUnitConversionPreserved:
    @pytest.mark.asyncio
    async def test_fahrenheit_device_still_converts(self):
        """A °F device: 68.0°F ≈ 20.0°C, fast 20.3°C (|Δ|=0.3) → write, value in °F."""
        did, val = await _wrote(_coord(), device_val=68.0, fast=20.3, ext_unit="°F")
        assert did is True
        assert val == pytest.approx(68.54, abs=0.05)   # 20.3°C → °F

    @pytest.mark.asyncio
    async def test_fahrenheit_small_diff_skips(self):
        """68.0°F ≈ 20.0°C, fast 20.2°C (|Δ|=0.2) → skip even after unit conversion."""
        did, _ = await _wrote(_coord(), device_val=68.0, fast=20.2, ext_unit="°F")
        assert did is False


class TestFailedWriteReattempt:
    @pytest.mark.asyncio
    async def test_failed_write_reattempts_next_cycle(self):
        """Fire-and-forget: a failed write leaves the device value unchanged, so the next
        cycle still sees |Δ|≥0.3 and re-issues the call (unchanged behavior)."""
        coord = _coord()
        # Cycle 1: device 20.0, fast 20.5 → write attempted (service call issued).
        did1, _ = await _wrote(coord, device_val=20.0, fast=20.5)
        assert did1 is True
        # "Failure" = device did not update; cycle 2 re-evaluates against the old value.
        did2, _ = await _wrote(coord, device_val=20.0, fast=20.5)
        assert did2 is True   # re-attempt (|Δ|=0.5 ≥ 0.3)
