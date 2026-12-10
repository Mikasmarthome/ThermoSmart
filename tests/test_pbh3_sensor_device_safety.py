"""PBH3: sensor recovery (F1), numeric safety (F4), external reference (F5), startup window (R6/Audit04).

Pure-Python harness (MagicMock hass, FakeClock): runs on Windows and in Docker.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from homeassistant.core import CoreState

from custom_components.thermosmart.learning.clock import FakeClock
from custom_components.thermosmart.temperature_units import (
    finite_float, is_plausible_temperature_c, to_internal_temperature_c,
)
from tests.helpers import make_coordinator, make_state, set_hass_states

_T0 = datetime(2025, 1, 15, 10, 0, tzinfo=timezone.utc)
_A, _B = "sensor.a", "sensor.b"
_TRV, _CAL, _EXT, _VALVE = "climate.trv", "number.cal", "number.ext", "number.valve_position"


def _sensor(value, reported_at, unit="°C"):
    s = make_state(value, {"unit_of_measurement": unit})
    s.last_reported = reported_at
    s.last_updated = reported_at
    return s


class _Zone:
    """Coordinator with a FakeClock and explicit sensor reports."""

    def __init__(self, *sensors, **cfg):
        self.clock = FakeClock(_T0)
        self.coord = make_coordinator({"temp_sensors": list(sensors), **cfg}, clock=self.clock)
        self.states: dict = {}
        set_hass_states(self.coord, self.states)

    def report(self, sid, value, *, advance=0.0):
        """One NEW report of ``sid`` after ``advance`` seconds."""
        self.clock.advance(advance)
        self.states[sid] = _sensor(value, self.clock.now_utc())

    def reread(self, sid, *, advance=0.0):
        """Coordinator reads the same state again (no new report)."""
        self.clock.advance(advance)

    def drop(self, sid):
        self.states.pop(sid, None)

    def read(self, sensors=None):
        return self.coord._read_room_temps(sensors or self.coord.zone_cfg["temp_sensors"])


# ───────────────────────────── F1 ─────────────────────────────

class TestF1Recovery:
    def test_wrong_initial_baseline_recovers_after_independent_reports(self):
        z = _Zone(_A)
        z.report(_A, 10.0)
        assert z.read() == (10.0, 10.0)
        for i in range(2):
            z.report(_A, 21.0, advance=300)
            assert z.read() == (None, None), f"report {i + 1} must not reseed"
        z.report(_A, 21.1, advance=300)
        assert z.read() == (21.1, 21.1)

    def test_repeated_reads_of_one_report_are_counted_once(self):
        z = _Zone(_A)
        z.report(_A, 10.0)
        z.read()
        z.report(_A, 21.0, advance=300)
        for _ in range(8):  # eight coordinator cycles, still one report
            assert z.read() == (None, None)
            z.reread(_A, advance=60)
        assert z.coord._sensor_ema[_A] == 10.0

    def test_change_only_sensor_recovers_after_hold_time(self):
        z = _Zone(_A)
        z.report(_A, 10.0)
        z.read()
        z.report(_A, 21.0, advance=300)
        assert z.read() == (None, None)
        z.reread(_A, advance=599)
        assert z.read() == (None, None)
        z.reread(_A, advance=2)
        assert z.read() == (21.0, 21.0)

    def test_isolated_spike_is_rejected_and_baseline_untouched(self):
        z = _Zone(_A)
        z.report(_A, 20.0)
        z.read()
        z.report(_A, 35.0, advance=300)
        assert z.read() == (None, None)
        z.report(_A, 20.2, advance=300)
        ema, _ = z.read()
        assert ema == pytest.approx(20.0, abs=0.1)
        assert _A not in z.coord._sensor_candidate  # evidence cleared by a normal reading

    def test_inconsistent_rejected_values_never_accumulate(self):
        z = _Zone(_A)
        z.report(_A, 20.0)
        z.read()
        for value in (30.0, 8.0, 31.0, 7.0, 30.0, 9.0):
            z.report(_A, value, advance=300)
            assert z.read() == (None, None)
        assert z.coord._sensor_ema[_A] == 20.0

    def test_long_outage_then_legitimate_large_change(self):
        z = _Zone(_A)
        z.report(_A, 20.0)
        z.read()
        z.drop(_A)
        z.clock.advance(2 * 3600)
        z.report(_A, 26.0)
        assert z.read() == (26.0, 26.0)

    def test_short_outage_keeps_the_baseline(self):
        z = _Zone(_A)
        z.report(_A, 20.0)
        z.read()
        z.drop(_A)
        z.clock.advance(600)
        z.report(_A, 26.0)
        assert z.read() == (None, None)

    def test_multi_sensor_failed_sensor_is_isolated_and_cannot_reseed_against_peers(self):
        z = _Zone(_A, _B)
        z.report(_A, 20.0)
        z.report(_B, 20.4)
        z.read()
        for i in range(6):  # B sticks at an implausible-for-this-room value
            z.report(_A, 20.0 + 0.1 * (i % 2), advance=300)
            z.report(_B, 35.0, advance=0)
            ema, fast = z.read()
            assert ema == pytest.approx(20.0, abs=0.2)
        assert z.coord._sensor_ema[_B] == 20.4  # never re-seeded

    def test_multi_sensor_recovers_when_peers_agree(self):
        z = _Zone(_A, _B)
        z.report(_A, 20.0)
        z.report(_B, 14.0)  # wrong initial value on B, 6 C away
        z.read()
        for _ in range(3):
            z.report(_A, 20.0, advance=300)
            z.report(_B, 20.5, advance=0)
            z.read()
        assert z.coord._sensor_ema[_B] == 20.5

    def test_sensors_have_isolated_recovery_state(self):
        z = _Zone(_A, _B)
        z.report(_A, 10.0)
        z.report(_B, 20.0)
        z.read()
        z.report(_A, 21.0, advance=300)
        z.report(_B, 20.1, advance=0)
        z.read()
        assert _A in z.coord._sensor_candidate and _B not in z.coord._sensor_candidate

    def test_reseed_restarts_slope_and_fast_guard(self):
        z = _Zone(_A)
        z.report(_A, 10.0)
        z.read()
        z.coord._indoor_temp_prev = (z.clock.now_utc(), 10.0)
        for _ in range(3):
            z.report(_A, 21.0, advance=300)
            z.read()
        assert z.coord._sensor_reseeded is True
        assert z.coord._sensor_fast_dip_pending[_A] is False
        assert z.coord._sensor_fast_prev_raw[_A] == 21.0

    def test_normal_ema_and_fast_behaviour_unchanged(self):
        z = _Zone(_A)
        z.report(_A, 20.0)
        z.read()
        z.report(_A, 21.0, advance=300)
        ema, fast = z.read()
        assert fast == 21.0 and ema == pytest.approx(20.2, abs=0.05)

    def test_unknown_report_identity_only_recovers_by_hold(self):
        z = _Zone(_A)
        z.coord._sensor_ema_step(_A, 10.0)
        for _ in range(5):
            z.clock.advance(60)
            assert z.coord._sensor_ema_step(_A, 21.0) == (None, None)
        z.clock.advance(400)
        assert z.coord._sensor_ema_step(_A, 21.0) == (21.0, 21.0)


# ───────────────────────────── F4 ─────────────────────────────

class TestF4Numeric:
    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), True, False,
                                     "nan", "inf", "-inf", "abc", "", None, "unknown", "unavailable"])
    def test_finite_float_rejects(self, bad):
        assert finite_float(bad) is None
        assert not is_plausible_temperature_c(bad)

    @pytest.mark.parametrize("good", [0, 0.0, "0", "-3.5", 21, "21.5"])
    def test_finite_float_keeps_valid_values_including_zero(self, good):
        assert finite_float(good) == float(good)

    @pytest.mark.parametrize("bad", ["nan", "inf", "-inf", float("nan"), True])
    def test_unit_conversion_rejects_non_finite(self, bad):
        hass = MagicMock()
        hass.config.units.temperature_unit = "°C"
        assert to_internal_temperature_c(hass, bad) is None
        assert to_internal_temperature_c(hass, bad, unit="°F") is None

    def test_non_finite_room_reading_never_poisons_filter(self):
        z = _Zone(_A)
        z.report(_A, 20.0)
        z.read()
        for bad in ("nan", "inf", "-inf"):
            z.report(_A, bad, advance=300)
            assert z.read() == (None, None)
        z.report(_A, 20.3, advance=300)
        assert z.read()[0] is not None and math.isfinite(z.read()[0])

    def test_initial_invalid_then_valid(self):
        z = _Zone(_A)
        z.report(_A, "nan")
        assert z.read() == (None, None)
        z.report(_A, 19.5, advance=300)
        assert z.read() == (19.5, 19.5)

    def test_raw_display_average_ignores_non_finite(self):
        z = _Zone(_A, _B)
        z.report(_A, "nan")
        z.report(_B, 20.0)
        assert z.coord._read_raw_avg_sensor([_A, _B]) == 20.0

    def test_humidity_nan_ignored(self):
        z = _Zone(_A)
        z.states["sensor.h"] = make_state("nan")
        assert z.coord._read_avg_sensor(["sensor.h"]) is None


def _cal_coord():
    coord = make_coordinator({"climate_entities": [_TRV], "temp_sensors": [_A]})
    coord._auto_calibration_map = {_TRV: _CAL}
    coord._auto_temp_source_map = {}
    coord._device_profiles = {}
    coord._calibration_offsets = {}
    coord._trv_offline = set()
    return coord


class TestF4Calibration:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("trv_temp", ["nan", float("nan"), float("inf"), "-inf", True])
    async def test_non_finite_trv_temperature_neither_writes_nor_corrupts_offset(self, trv_temp):
        coord = _cal_coord()
        set_hass_states(coord, {_TRV: make_state("heat", {"current_temperature": trv_temp}),
                                _CAL: make_state("0.0")})
        await coord._async_calibrate_trvs(coord.zone_cfg, {"current_temp": 20.0, "room_reference_available": True})
        assert not coord.hass.services.async_call.called
        assert coord._calibration_offsets == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("room", [float("nan"), float("inf")])
    async def test_non_finite_room_temperature_skips(self, room):
        coord = _cal_coord()
        set_hass_states(coord, {_TRV: make_state("heat", {"current_temperature": 19.0}),
                                _CAL: make_state("0.0")})
        await coord._async_calibrate_trvs(coord.zone_cfg, {"current_temp": room, "room_reference_available": True})
        assert not coord.hass.services.async_call.called and coord._calibration_offsets == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("current", ["nan", "inf", "-inf"])
    async def test_non_finite_existing_calibration_value_skips(self, current):
        coord = _cal_coord()
        set_hass_states(coord, {_TRV: make_state("heat", {"current_temperature": 17.0}),
                                _CAL: make_state(current)})
        await coord._async_calibrate_trvs(coord.zone_cfg, {"current_temp": 20.0, "room_reference_available": True})
        assert not coord.hass.services.async_call.called

    @pytest.mark.asyncio
    async def test_corrupt_retained_offset_is_discarded_and_recovery_works(self):
        coord = _cal_coord()
        coord._calibration_offsets = {_CAL: float("nan")}
        set_hass_states(coord, {_TRV: make_state("heat", {"current_temperature": 17.0}),
                                _CAL: make_state("0.0")})
        await coord._async_calibrate_trvs(coord.zone_cfg, {"current_temp": 20.0, "room_reference_available": True})
        assert math.isfinite(coord._calibration_offsets[_CAL])
        assert coord.hass.services.async_call.called
        assert math.isfinite(coord.hass.services.async_call.call_args[0][2]["value"])

    @pytest.mark.asyncio
    async def test_zero_values_remain_valid(self):
        coord = _cal_coord()
        set_hass_states(coord, {_TRV: make_state("heat", {"current_temperature": 0.0}),
                                _CAL: make_state("0")})
        await coord._async_calibrate_trvs(coord.zone_cfg, {"current_temp": 0.0, "room_reference_available": True})
        assert coord._calibration_offsets[_CAL] == 0.0


_RANGE = {"min": 0, "max": 100, "step": 1}


def _valve_coord():
    coord = make_coordinator({"climate_entities": [_TRV]})
    coord._auto_valve_map = {_TRV: _VALVE}
    coord._device_profiles = {}
    return coord


class TestF4Valve:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("duty", [float("nan"), float("inf"), float("-inf"), None])
    async def test_non_finite_duty_writes_nothing(self, duty):
        coord = _valve_coord()
        set_hass_states(coord, {_VALVE: make_state("50", _RANGE)})
        stats = await coord._async_set_valve_percent(coord.zone_cfg, duty)
        assert not coord.hass.services.async_call.called and stats.targets_total == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fb", ["nan", "inf", "-inf", "abc"])
    async def test_non_finite_valve_feedback_does_not_abort_and_still_writes(self, fb):
        coord = _valve_coord()
        set_hass_states(coord, {_VALVE: make_state(fb, _RANGE)})
        stats = await coord._async_set_valve_percent(coord.zone_cfg, 40.0)
        assert stats.targets_total == 1
        assert coord.hass.services.async_call.call_args[0][2]["value"] == 40

    @pytest.mark.asyncio
    async def test_zero_duty_is_a_valid_command(self):
        coord = _valve_coord()
        set_hass_states(coord, {_VALVE: make_state("30", _RANGE)})
        stats = await coord._async_set_valve_percent(coord.zone_cfg, 0.0)
        assert stats.targets_total == 1


# ───────────────────────────── F5 ─────────────────────────────

class TestF5ExternalReference:
    def _coord(self):
        coord = make_coordinator({"climate_entities": [_TRV]})
        coord._active_control = True
        coord._auto_ext_temp_map = {_TRV: _EXT}
        coord._device_profiles = {}
        set_hass_states(coord, {_EXT: make_state(18.0, {"unit_of_measurement": "°C"})})
        return coord

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rec", [
        {"fast_room_temp": 21.4, "current_temp": 21.4, "room_reference_available": False},
        {"fast_room_temp": 21.4, "current_temp": 21.4},
        {"fast_room_temp": 21.4, "current_temp": 21.4, "room_reference_available": None},
    ])
    async def test_trv_fallback_is_never_written_back(self, rec):
        coord = self._coord()
        await coord._async_write_external_temp(coord.zone_cfg, rec)
        assert not coord.hass.services.async_call.called

    @pytest.mark.asyncio
    async def test_independent_reference_still_synchronises(self):
        coord = self._coord()
        await coord._async_write_external_temp(
            coord.zone_cfg, {"fast_room_temp": 21.4, "current_temp": 21.0, "room_reference_available": True})
        assert coord.hass.services.async_call.call_args[0][2]["value"] == 21.4

    @pytest.mark.asyncio
    async def test_non_finite_value_is_not_written(self):
        coord = self._coord()
        await coord._async_write_external_temp(
            coord.zone_cfg, {"fast_room_temp": float("nan"), "current_temp": float("inf"),
                             "room_reference_available": True})
        assert not coord.hass.services.async_call.called

    def test_rejected_room_reading_reports_no_reference(self):
        """Every room sensor rejected (spike) -> TRV fallback and room_reference_available False."""
        z = _Zone(_A, climate_entities=[_TRV])
        z.report(_A, 20.0)
        z.read()
        z.report(_A, 40.0, advance=300)
        ema, fast = z.read()
        assert ema is None and fast is None  # => recommendation uses the TRV fallback, flag False


# ───────────────────────── R6 / Audit04 ─────────────────────────

_WIN = "binary_sensor.window"


def _win_state(value, changed):
    s = make_state(value)
    s.last_changed = changed
    return s


def _win_coord(hass_state):
    clock = FakeClock(_T0)
    coord = make_coordinator({"window_sensors": [_WIN], "window_open_delay": 5,
                              "window_close_delay": 2}, clock=clock)
    coord.hass.state = hass_state
    return coord, clock


class TestR6StartupWindow:
    def test_closed_with_fresh_timestamp_during_ha_startup_is_closed(self):
        coord, _ = _win_coord(CoreState.starting)
        set_hass_states(coord, {_WIN: _win_state("off", _T0 - timedelta(seconds=30))})
        assert coord._check_window_open(coord.zone_cfg) is False

    def test_not_running_phase_is_also_startup(self):
        coord, _ = _win_coord(CoreState.not_running)
        set_hass_states(coord, {_WIN: _win_state("off", _T0 - timedelta(seconds=30))})
        assert coord._check_window_open(coord.zone_cfg) is False

    def test_reload_while_running_keeps_close_delay_for_a_real_recent_close(self):
        coord, clock = _win_coord(CoreState.running)
        set_hass_states(coord, {_WIN: _win_state("off", _T0 - timedelta(seconds=30))})
        assert coord._check_window_open(coord.zone_cfg) is True
        clock.advance(120)
        assert coord._check_window_open(coord.zone_cfg) is False

    def test_startup_flag_is_decided_at_first_sight_only(self):
        coord, _ = _win_coord(CoreState.starting)
        set_hass_states(coord, {_WIN: _win_state("off", _T0 - timedelta(seconds=30))})
        coord._check_window_open(coord.zone_cfg)
        coord.hass.state = CoreState.running
        assert coord._check_window_open(coord.zone_cfg) is False

    def test_open_window_at_startup_keeps_the_open_delay(self):
        coord, clock = _win_coord(CoreState.starting)
        set_hass_states(coord, {_WIN: _win_state("on", _T0 - timedelta(minutes=1))})
        assert coord._check_window_open(coord.zone_cfg) is False  # 1 of 5 minutes
        clock.advance(4 * 60)
        assert coord._check_window_open(coord.zone_cfg) is True

    def test_long_open_window_at_startup_is_open_at_once(self):
        coord, _ = _win_coord(CoreState.starting)
        set_hass_states(coord, {_WIN: _win_state("on", _T0 - timedelta(hours=1))})
        assert coord._check_window_open(coord.zone_cfg) is True

    def test_multiple_sensors_are_decided_independently(self):
        clock = FakeClock(_T0)
        coord = make_coordinator({"window_sensors": [_WIN, "binary_sensor.w2"],
                                  "window_close_delay": 2}, clock=clock)
        coord.hass.state = CoreState.starting
        set_hass_states(coord, {
            _WIN: _win_state("off", _T0 - timedelta(seconds=10)),
            "binary_sensor.w2": _win_state("on", _T0 - timedelta(hours=2)),
        })
        assert coord._check_window_open(coord.zone_cfg) is True  # only the really open one counts
        set_hass_states(coord, {
            _WIN: _win_state("off", _T0 - timedelta(seconds=10)),
            "binary_sensor.w2": _win_state("off", _T0),
        })
        # W2: the confirmed-open w2 closed -> its configured close delay runs (poll path).
        assert coord._check_window_open(coord.zone_cfg) is True
        clock.advance(2 * 60 + 1)
        assert coord._check_window_open(coord.zone_cfg) is False
