"""Integration tests for ThermoSmart _async_update_data (Welle 3).

Tests the indoor safety bypass (v1.1.1 fix) and the complete update loop
using a testable coordinator subclass that stubs out all TRV/maintenance
side-effects while keeping the coordinator's own logic intact.

Pure Python + MagicMock – runs on Windows without Docker.
"""
from __future__ import annotations

import asyncio

from unittest.mock import AsyncMock, patch

import pytest

from custom_components.thermosmart.coordinator import ThermoSmartCoordinator
from custom_components.thermosmart.const import HEATING_MODE_AUTO

from tests.helpers import make_coordinator, make_state, set_hass_states
from tests.helpers_ha_runtime import attach_shadow, make_dispatching_coordinator


class _TestableCoordinator(ThermoSmartCoordinator):
    """Subclass with TRV/maintenance side-effects removed for integration testing.

    Only overrides external I/O methods; all coordinator logic (mode evaluation,
    recommendation pipeline, indoor safety bypass, etc.) runs unchanged.
    """

    async def _async_apply_quirks(self, cfg: dict) -> None:
        pass

    async def _watchdog_hvac(self, cfg: dict, recommendation: dict) -> None:
        pass

    async def _async_calibrate_trvs(self, cfg: dict, recommendation: dict) -> None:
        pass

    async def _apply_temperature(self, cfg: dict, recommendation: dict) -> None:
        pass

    async def _async_set_valve_percent(self, cfg: dict, duty: float) -> None:
        pass

    async def _apply_frost_protection(self, cfg: dict) -> None:
        pass

    async def _async_valve_maintenance(self, cfg: dict, recommendation: dict) -> None:
        pass

    async def _async_write_external_temp(self, cfg: dict, recommendation: dict) -> None:
        pass

    async def _async_manage_temp_source(self, cfg: dict, recommendation: dict) -> None:
        pass

    async def _async_observe_trv_setpoints(
        self, cfg: dict, recommendation: dict, weather: dict
    ) -> None:
        pass

    def _check_boost_outcome(self, cfg: dict) -> None:
        pass

    def _check_heating_failure(self, recommendation: dict) -> None:
        pass


def _make_testable(zone_cfg_overrides: dict | None = None) -> _TestableCoordinator:
    """Create a _TestableCoordinator with mocked dependencies."""
    from unittest.mock import patch as _patch

    base = make_coordinator(zone_cfg_overrides)
    with _patch("homeassistant.helpers.frame.report_usage"):
        coord = _TestableCoordinator(
            base.hass, base.entry, base.weather_engine
        )
    return coord


# ── TestIndoorSafetyBypass ────────────────────────────────────────────────────


class TestIndoorSafetyBypass:
    async def test_bypass_activates_when_indoor_below_night_temp(self):
        """v1.1.1: effective_summer becomes False when indoor < night_temp."""
        coord = _make_testable()
        coord._is_summer = True
        coord._summer_override = None

        # Indoor below night_temp (18.0)
        set_hass_states(coord, {"sensor.test_temp": make_state("16.0")})

        result = await coord._async_update_data()
        assert result["zone"]["is_summer"] is False

    async def test_bypass_sets_indoor_safety_active_flag(self):
        coord = _make_testable()
        coord._is_summer = True
        coord._summer_override = None
        coord._indoor_safety_active = False

        set_hass_states(coord, {"sensor.test_temp": make_state("16.0")})

        await coord._async_update_data()
        assert coord._indoor_safety_active is True

    async def test_no_bypass_when_indoor_above_night_temp(self):
        """Indoor >= night_temp → effective_summer = True, no bypass."""
        coord = _make_testable()
        coord._is_summer = True
        coord._summer_override = None

        # Indoor above night_temp (18.0)
        set_hass_states(coord, {"sensor.test_temp": make_state("20.0")})

        result = await coord._async_update_data()
        assert result["zone"]["is_summer"] is True

    async def test_bypass_blocked_by_summer_override(self):
        """With _summer_override set (not None), indoor safety check is skipped."""
        coord = _make_testable()
        coord._is_summer = True
        coord._summer_override = True  # forced summer, bypass check skipped

        set_hass_states(coord, {"sensor.test_temp": make_state("15.0")})

        result = await coord._async_update_data()
        assert result["zone"]["is_summer"] is True

    async def test_bypass_not_active_when_not_summer(self):
        coord = _make_testable()
        coord._is_summer = False
        coord._summer_override = None

        set_hass_states(coord, {"sensor.test_temp": make_state("15.0")})

        result = await coord._async_update_data()
        assert result["zone"]["is_summer"] is False
        assert coord._indoor_safety_active is False


# ── TestIndoorSafetyHysteresis ────────────────────────────────────────────────


class TestIndoorSafetyHysteresis:
    async def test_safety_cleared_when_indoor_reaches_threshold_plus_hysteresis(self):
        """indoor >= night_temp + 0.5 → _indoor_safety_active cleared."""
        coord = _make_testable()
        coord._is_summer = True
        coord._summer_override = None
        coord._indoor_safety_active = True  # bypass was active

        night_temp = coord.zone_cfg.get("night_temp", 18.0)
        # Indoor at night_temp + 0.6 (above hysteresis band of +0.5)
        set_hass_states(coord, {"sensor.test_temp": make_state(str(night_temp + 0.6))})

        await coord._async_update_data()
        assert coord._indoor_safety_active is False

    async def test_safety_not_cleared_within_hysteresis_band(self):
        """indoor at night_temp + 0.4 (inside hysteresis) → flag stays True."""
        coord = _make_testable()
        coord._is_summer = True
        coord._summer_override = None
        coord._indoor_safety_active = True

        night_temp = coord.zone_cfg.get("night_temp", 18.0)
        # Just above night_temp but inside hysteresis band (not yet >= +0.5)
        set_hass_states(coord, {"sensor.test_temp": make_state(str(night_temp + 0.4))})

        await coord._async_update_data()
        # indoor (18.4) < night_temp (18.0) + 0.5 → flag not cleared
        # BUT indoor (18.4) >= night_temp (18.0) → no bypass activation either
        # The elif branch: _indoor_safety_active and indoor >= safety+0.5 → NOT met
        # So flag remains True from pre-condition
        assert coord._indoor_safety_active is True

    async def test_safety_active_cleared_when_override_set(self):
        """When _summer_override is not None, _indoor_safety_active is cleared."""
        coord = _make_testable()
        coord._is_summer = True
        coord._summer_override = True
        coord._indoor_safety_active = True

        set_hass_states(coord, {"sensor.test_temp": make_state("15.0")})

        await coord._async_update_data()
        # The else branch (override is not None): clears _indoor_safety_active
        assert coord._indoor_safety_active is False


# ── TestUpdateDataStructure ───────────────────────────────────────────────────


class TestUpdateDataStructure:
    async def test_update_data_returns_required_keys(self):
        coord = _make_testable()
        set_hass_states(coord, {"sensor.test_temp": make_state("20.0")})
        result = await coord._async_update_data()
        assert "weather" in result
        assert "zone" in result
        assert "active_control" in result
        assert "presence" in result

    async def test_presence_structure_in_result(self):
        coord = _make_testable()
        result = await coord._async_update_data()
        presence = result["presence"]
        assert "persons_home" in presence
        assert "all_away" in presence
        assert "vacation" in presence

    async def test_is_summer_field_present_in_zone(self):
        coord = _make_testable()
        result = await coord._async_update_data()
        assert "is_summer" in result["zone"]


# ── TestMaintenanceCancel ─────────────────────────────────────────────────────
# fix regression: async_cancel_maintenance() must reliably stop an in-flight
# valve-maintenance task on unload/reload, never leak a task, and never raise.


class TestMaintenanceCancel:
    @staticmethod
    async def _start_fake_maintenance(coord) -> asyncio.Event:
        """Assign a real, cancellable asyncio Task to coord._maintenance_task.

        make_coordinator() uses a MagicMock hass, so hass.async_create_task()
        would return a MagicMock rather than a real Task — this bypasses that
        and exercises the actual cancel/await semantics of
        async_cancel_maintenance() directly, mirroring how maintenance.py's
        real _run_maintenance() sets/clears _maintenance_running in a finally.
        """
        started = asyncio.Event()

        async def _long_running() -> None:
            coord._maintenance_running = True
            try:
                started.set()
                await asyncio.sleep(10)
            finally:
                coord._maintenance_running = False

        coord._maintenance_task = asyncio.ensure_future(_long_running())
        await started.wait()
        return started

    async def test_cancel_stops_running_task_and_clears_flag(self):
        coord = make_coordinator()
        await self._start_fake_maintenance(coord)

        await coord.async_cancel_maintenance()

        assert coord._maintenance_task.done()
        assert coord._maintenance_task.cancelled()
        assert coord._maintenance_running is False

    async def test_cancel_is_noop_when_no_task(self):
        coord = make_coordinator()
        assert coord._maintenance_task is None

        await coord.async_cancel_maintenance()  # must not raise

    async def test_cancel_is_noop_when_task_already_done(self):
        coord = make_coordinator()

        async def _quick() -> None:
            return None

        coord._maintenance_task = asyncio.ensure_future(_quick())
        await coord._maintenance_task

        await coord.async_cancel_maintenance()  # must not raise; already done()

    async def test_repeated_cancel_call_is_noop_and_does_not_raise(self):
        coord = make_coordinator()
        await self._start_fake_maintenance(coord)

        await coord.async_cancel_maintenance()
        await coord.async_cancel_maintenance()  # second call: task already done

        assert coord._maintenance_task.cancelled()
        assert coord._maintenance_running is False


# ── Learning never stops the heating cycle ────────────────────────────────────


class TestLearningFailuresDoNotStopHeating:
    @pytest.mark.parametrize("method", [
        "enrich_live_decision_pre_dispatch", "observe_safe", "async_save_if_due",
    ])
    async def test_the_setpoint_is_sent_and_the_cycle_ends_normally(self, method):
        coord = make_dispatching_coordinator({"schedule_enabled": False}, indoor="18.0")
        shadow = attach_shadow(coord)
        await shadow.async_setup()
        with patch.object(shadow, method, side_effect=RuntimeError("boom")) as failing:
            result = await coord._async_update_data()
        assert failing.called
        assert result["zone"]["current_temp"] == 18.0
        assert [c["service"] for c in coord._service_calls] == ["set_temperature"]


# ── Sensor and thermostat failures ────────────────────────────────────────────


class TestSensorAndThermostatFailures:
    _TWO = ["climate.trv_a", "climate.trv_b"]

    def _fallback(self, state_a, temp_a):
        coord = make_coordinator({"climate_entities": self._TWO})
        set_hass_states(coord, {
            "climate.trv_a": make_state(state_a, {"current_temperature": temp_a}),
            "climate.trv_b": make_state("heat", {"current_temperature": 20.0}),
        })
        return coord._read_trv_avg_temp(self._TWO)

    def test_the_fallback_averages_all_thermostats(self):
        assert self._fallback("heat", 22.0) == 21.0

    @pytest.mark.parametrize("state, temp", [
        ("unavailable", 30.0), ("unknown", 30.0), ("heat", 127.0), ("heat", None),
        ("heat", float("nan")),
    ])
    def test_the_fallback_ignores_an_unusable_thermostat(self, state, temp):
        assert self._fallback(state, temp) == 20.0

    async def test_no_temperature_at_all_means_no_heating_demand(self):
        coord = make_dispatching_coordinator({"schedule_enabled": False}, indoor="unavailable")
        zone = (await coord._async_update_data())["zone"]
        assert zone["current_temp"] is None
        assert zone["tpi_duty_cycle"] == 0.0
        assert ("set_valve_percent", 0.0) in coord.control_calls

    async def test_an_open_window_closes_the_valve(self):
        coord = make_dispatching_coordinator({"schedule_enabled": False}, indoor="18.0")
        with patch.object(coord, "_check_window_open", return_value=True):
            await coord._async_update_data()
        assert coord.control_calls == [("set_valve_percent", 0.0)]

    async def test_a_failed_thermostat_does_not_affect_the_other_and_is_not_remembered(self):
        def _service(domain, service, data, **kw):
            if data["entity_id"] == "climate.trv_a":
                raise RuntimeError("no answer")
        coord = make_dispatching_coordinator(
            {"schedule_enabled": False}, indoor="18.0", climate_entities=self._TWO,
            service_side_effect=_service)
        await coord._async_update_data()
        sent = [c["data"]["entity_id"] for c in coord._service_calls]
        assert sorted(sent) == self._TWO
        assert list(coord._last_written_setpoints) == ["climate.trv_b"]
