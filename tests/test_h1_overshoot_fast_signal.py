"""H1 regression tests: fast room-temperature signal + overshoot boost cap.

Covers the fix in HEATING_CONTROL_AUDIT.md / H1:
  * A validated FAST (unsmoothed) room signal is exposed as ``fast_room_temp``
    while ``current_temp`` stays EMA-smoothed (trend/learning unchanged).
  * TPI heating demand is driven by the fast signal (no EMA lag).
  * Positive setpoint boost is removed once the fast signal reaches/exceeds the
    EFFECTIVE target — never below target, never for the direct-valve path.
  * External-temperature synchronisation writes the fast signal, not the EMA.
  * No-external-sensor fallback feeds the (unsmoothed) TRV temperature to both.

These use the Windows/mock ``make_coordinator`` harness and call the real
coordinator pipeline directly. Run locally with:
    pytest -p no:homeassistant --asyncio-mode=auto tests/test_h1_overshoot_fast_signal.py
"""
from __future__ import annotations

from custom_components.thermosmart.const import (
    HEATING_MODE_COMFORT,
    NOISE_FILTER_EMA_ALPHA,
    TPI_COEF_INT_DEFAULT,
    TPI_COEF_EXT_DEFAULT,
    TPI_MAX_BOOST_CELSIUS,
)
from custom_components.thermosmart.tpi import compute_tpi, duty_to_setpoint

from tests.helpers import make_coordinator, make_state, make_weather_data, set_hass_states
from tests.test_coordinator_integration import _make_testable

_TEMP = "sensor.test_temp"
_TRV = "climate.test_trv"
_CFG = {
    "comfort_temp": 21.0,
    "temp_sensors": [_TEMP],
    "climate_entities": [_TRV],
    "window_sensors": [],
    "temp_tolerance": 0.5,
    "schedule_enabled": True,
}
# outdoor 10°C → small positive outdoor feed-forward term in compute_tpi
_WEATHER = make_weather_data(outdoor_temp=10.0)


def _seed_ema(coord, value: float) -> None:
    """Pre-seed the per-sensor EMA so the next reading diverges ema vs fast."""
    coord._sensor_ema[_TEMP] = value


def _comfort_coord(ema=None, valve=False):
    """Testable coordinator in COMFORT mode (effective_target == 21.0), I/O stubbed.

    The TPI/boost/cap logic lives in _async_update_data, so cap tests drive that
    path and read result["zone"].
    """
    from custom_components.thermosmart.const import HEATING_MODE_COMFORT
    coord = _make_testable()
    coord._mode = HEATING_MODE_COMFORT
    coord._is_summer = False
    if valve:
        coord._auto_valve_map = {_TRV: "number.test_valve"}
    if ema is not None:
        coord._sensor_ema[_TEMP] = ema
    return coord


async def _zone(coord):
    return (await coord._async_update_data())["zone"]


class TestDualSignalExposure:
    async def test_fast_is_unsmoothed_while_current_temp_is_ema(self):
        coord = make_coordinator()
        _seed_ema(coord, 19.0)
        set_hass_states(coord, {_TEMP: make_state(20.0)})  # delta 1.0 < spike(4.0)
        res = await coord._compute_recommendation(_CFG, _WEATHER, HEATING_MODE_COMFORT)
        # EMA lags: 0.2*20 + 0.8*19 = 19.2 ; fast is the raw reading 20.0
        assert res["current_temp"] == round(NOISE_FILTER_EMA_ALPHA * 20.0
                                             + (1 - NOISE_FILTER_EMA_ALPHA) * 19.0, 1)
        assert res["current_temp"] == 19.2
        assert res["fast_room_temp"] == 20.0

    async def test_first_reading_both_equal(self):
        coord = make_coordinator()  # empty EMA → baseline set to raw
        set_hass_states(coord, {_TEMP: make_state(20.3)})
        res = await coord._compute_recommendation(_CFG, _WEATHER, HEATING_MODE_COMFORT)
        assert res["current_temp"] == 20.3
        assert res["fast_room_temp"] == 20.3


class TestBoostCapUsesFastSignal:
    async def test_boost_removed_when_fast_at_target_despite_lagging_ema(self):
        """The decisive H1 case: EMA still below target, fast AT target.

        Old behaviour would boost on the lagging EMA (~28°C); H1 must cap at the
        effective target because the fast signal has reached it.
        """
        coord = _comfort_coord(ema=19.0)             # EMA lags well below target
        set_hass_states(coord, {_TEMP: make_state(21.0)})  # fast == target 21.0
        res = await _zone(coord)

        assert res["effective_target"] == 21.0
        assert res["current_temp"] == 19.4           # EMA (0.2*21+0.8*19) — proves lag exists
        assert res["fast_room_temp"] == 21.0
        # Setpoint capped to target; no positive boost survives.
        assert res["trv_setpoint"] == 21.0
        assert res.get("boost_suppressed_at_target") is True
        # TPI duty was computed on the FAST signal (small), not the lagging EMA
        # (which would have produced ~100% duty / a 28°C boost).
        expected_duty = compute_tpi(21.0, 21.0, 10.0, TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT)
        assert res["tpi_duty_cycle"] == round(expected_duty, 1)
        assert res["tpi_duty_cycle"] < 20.0

    async def test_boost_removed_when_fast_above_target(self):
        # Well above target the TPI duty is already 0 (negative internal error
        # dominates the small outdoor term), so the setpoint equals the target
        # without the cap having to clamp — the key invariant is "no positive
        # boost above target", regardless of whether the cap flag fired.
        coord = _comfort_coord(ema=20.0)
        set_hass_states(coord, {_TEMP: make_state(22.0)})  # fast above target
        res = await _zone(coord)
        assert res["fast_room_temp"] == 22.0
        assert res["trv_setpoint"] == 21.0
        assert res["trv_setpoint"] <= res["effective_target"]

    async def test_below_target_boost_preserved(self):
        coord = _comfort_coord(ema=19.0)
        set_hass_states(coord, {_TEMP: make_state(19.5)})  # fast below target
        res = await _zone(coord)
        assert res["fast_room_temp"] == 19.5
        # Legitimate heat-up boost must be preserved (above target).
        expected = duty_to_setpoint(
            21.0,
            compute_tpi(21.0, 19.5, 10.0, TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT),
            TPI_MAX_BOOST_CELSIUS,
        )
        assert res["trv_setpoint"] == expected
        assert res["trv_setpoint"] > 21.0
        assert res.get("boost_suppressed_at_target") is not True

    async def test_cap_never_lowers_below_target(self):
        coord = _comfort_coord()
        set_hass_states(coord, {_TEMP: make_state(25.0)})  # far above target
        res = await _zone(coord)
        assert res["trv_setpoint"] == 21.0  # exactly target, not lower


class TestDirectValvePathUnaffected:
    async def test_valve_path_sets_target_and_skips_cap(self):
        coord = _comfort_coord(ema=19.0, valve=True)  # direct-valve device
        set_hass_states(coord, {_TEMP: make_state(19.5)})  # below target
        res = await _zone(coord)
        # Valve path always writes the plain target (no boost) and never trips the
        # setpoint-boost cap branch.
        assert res["trv_setpoint"] == 21.0
        assert res["tpi_valve_direct"] is True
        assert res.get("boost_suppressed_at_target") is not True


class TestFastSignalValidation:
    async def test_implausible_sensor_excluded_from_fast(self):
        """Fast signal must keep the plausibility guard — a garbage reading on one
        of two sensors must not enter the fast average."""
        coord = make_coordinator()
        cfg = dict(_CFG, temp_sensors=["sensor.good", "sensor.bad"])
        set_hass_states(coord, {
            "sensor.good": make_state(20.0),
            "sensor.bad": make_state(127.0),  # device sentinel — implausible
        })
        res = await coord._compute_recommendation(cfg, _WEATHER, HEATING_MODE_COMFORT)
        # Only the plausible sensor contributes; 127.0 must never be averaged in.
        assert res["fast_room_temp"] == 20.0
        assert res["current_temp"] == 20.0

    async def test_spike_excluded_from_fast(self):
        """A spike (> NOISE_FILTER_SPIKE_THRESHOLD from EMA) is rejected for both
        signals, so the fast value is not polluted by a single outlier."""
        coord = make_coordinator()
        coord._sensor_ema[_TEMP] = 20.0
        set_hass_states(coord, {_TEMP: make_state(40.0)})  # +20°C spike > 4.0
        res = await coord._compute_recommendation(_CFG, _WEATHER, HEATING_MODE_COMFORT)
        # Spike rejected → no external value this cycle → TRV fallback (none set) → None
        assert res["fast_room_temp"] is None


class TestNoExternalSensorFallback:
    async def test_fast_falls_back_to_trv_temperature(self):
        coord = make_coordinator()
        cfg = dict(_CFG, temp_sensors=[])
        set_hass_states(coord, {_TRV: make_state("heat", {"current_temperature": 20.0})})
        res = await coord._compute_recommendation(cfg, _WEATHER, HEATING_MODE_COMFORT)
        assert res["current_temp"] == 20.0
        assert res["fast_room_temp"] == 20.0


class TestExternalTempWriteUsesFastSignal:
    async def test_external_temp_write_prefers_fast_over_ema(self):
        coord = make_coordinator()
        coord._active_control = True
        coord._auto_ext_temp_map = {_TRV: "number.ext"}
        coord._device_profiles = {}
        # Device currently holds 18.0 (diff vs fast 21.4 > 0.5 → a write occurs).
        set_hass_states(coord, {"number.ext": make_state(18.0, {"unit_of_measurement": "°C"})})
        rec = {"fast_room_temp": 21.4, "current_temp": 19.0, "room_reference_available": True}
        await coord._async_write_external_temp(_CFG, rec)
        assert coord.hass.services.async_call.called
        _args, _kwargs = coord.hass.services.async_call.call_args
        # Called as async_call("number", "set_value", {"entity_id":..., "value":...})
        assert _args[0] == "number" and _args[1] == "set_value"
        # Writes the FAST value, not the EMA-smoothed current_temp (19.0).
        assert float(_args[2]["value"]) == 21.4

    async def test_external_temp_write_fallback_to_current_temp(self):
        coord = make_coordinator()
        coord._active_control = True
        coord._auto_ext_temp_map = {_TRV: "number.ext"}
        coord._device_profiles = {}
        set_hass_states(coord, {"number.ext": make_state(18.0, {"unit_of_measurement": "°C"})})
        rec = {"fast_room_temp": None, "current_temp": 20.6, "room_reference_available": True}
        await coord._async_write_external_temp(_CFG, rec)
        _args, _kwargs = coord.hass.services.async_call.call_args
        assert float(_args[2]["value"]) == 20.6
