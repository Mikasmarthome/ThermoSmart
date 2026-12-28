"""Command and lifecycle safety with real config entries and services."""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import re

import pytest
from homeassistant.components.climate import HVACMode
from homeassistant.config_entries import ConfigEntryDisabler, ConfigEntryState
from homeassistant.const import EVENT_HOMEASSISTANT_STOP
from homeassistant.core import State
from homeassistant.helpers import device_registry as dr, entity_registry as er
from homeassistant.util import dt as dt_util
from homeassistant.util.unit_system import METRIC_SYSTEM, US_CUSTOMARY_SYSTEM
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    mock_restore_cache,
)

from custom_components.thermosmart import device_commands
from custom_components.thermosmart.activity import DECISION_LOG_ENTRIES, DecisionLog
from custom_components.thermosmart.const import (
    DOMAIN,
    DOMAIN_GLOBAL_SUMMER,
    DOMAIN_GLOBAL_VACATION,
    TEMP_FROST_PROTECTION,
)
from custom_components.thermosmart.coordinator import async_apply_to_all_zones
from custom_components.thermosmart.learning.clock import FakeClock
from custom_components.thermosmart.learning.runtime.ha_integration import LearningShadowController
from tests.helpers_real_ha import (
    add_trvs,
    advance,
    call,
    coordinator_of,
    entity_id,
    set_sensor,
    setup_entry,
    spin,
    zone_entry,
)

WINDOW = "binary_sensor.window_a"
WINDOW_FROST = 5.0
SHORT = 0.2
_RUNTIME_KEY = re.compile(r"^thermosmart_learning__[0-9a-f]{16}$")


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations):
    yield


@pytest.fixture
def short_timeout(monkeypatch):
    monkeypatch.setattr(device_commands, "DEVICE_COMMAND_TIMEOUT_SECONDS", SHORT)


async def _unload_all(hass, *trvs):
    for trv in trvs:
        trv.hang = False
        trv.release.set()
    for entry in hass.config_entries.async_entries(DOMAIN):
        if entry.state is ConfigEntryState.LOADED:
            assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


def _switch(hass, entry):
    return entity_id(hass, "switch", f"{entry.entry_id}_active_control")


def _climate(hass, entry):
    return entity_id(hass, "climate", f"{entry.entry_id}_climate")


async def _activate(hass, entry):
    """Active Control on, comfort mode, one settled cycle, debouncer idle."""
    await call(hass, "switch", "turn_on", _switch(hass, entry))
    coordinator = coordinator_of(hass, entry)
    coordinator.set_mode("comfort")
    await coordinator.async_refresh()
    # Drain the refresh debouncer (a fired cooldown can start another one).
    await advance(hass, 15)
    await advance(hass, 30)
    await spin()
    return coordinator


def _stale(trv, temperature=15.0):
    trv._attr_target_temperature = temperature
    trv.async_write_ha_state()


def _new_target(coordinator):
    """Make a write due in the next explicit refresh without starting a cycle.

    A device state change (``_stale``) starts the manual-change correction, which
    on some Home Assistant versions runs as its own cycle before that refresh.
    """
    coordinator.set_mode("night")


def _window_zone(hass, **overrides):
    hass.states.async_set(WINDOW, "off")
    values = {"window_sensors": [WINDOW], "window_open_delay": 0,
              "window_close_delay": 0}
    values.update(overrides)
    return zone_entry(hass, "a", **values)


class _SlowCycle:
    """Hold one real cycle open after its dispatch; count concurrent cycles."""

    def __init__(self, coordinator):
        self.gate = asyncio.Event()
        self.entered = 0
        self.running = 0
        self.max_running = 0
        self._block = True
        real_update = coordinator._async_run_cycle   # runs under the cycle lock

        async def slow_maintenance(cfg, recommendation):
            if self._block:
                self._block = False
                await self.gate.wait()
            await real_maintenance(cfg, recommendation)

        async def counted():
            self.entered += 1
            self.running += 1
            self.max_running = max(self.max_running, self.running)
            try:
                return await real_update()
            finally:
                self.running -= 1

        real_maintenance = coordinator._async_valve_maintenance
        coordinator._async_valve_maintenance = slow_maintenance
        coordinator._async_run_cycle = counted


# ── bounded device commands ─────────────────────────────────────

async def test_default_timeout_is_ten_seconds():
    assert device_commands.DEVICE_COMMAND_TIMEOUT_SECONDS == 10


async def test_hanging_device_does_not_stop_its_zone(hass, short_timeout):
    bad, good = await add_trvs(hass, "trv_a", "trv_a2")
    entry = zone_entry(hass, "a", trvs=["trv_a", "trv_a2"])
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    previous = coordinator._last_written_setpoints["climate.trv_a"]
    coordinator.set_mode("night")  # a new target, so both devices are written
    bad.hang = True
    before_bad, before_good = len(bad.calls), len(good.calls)

    await asyncio.wait_for(coordinator.async_refresh(), 5)

    assert coordinator.last_update_success
    assert len(bad.calls) == before_bad + 1 and len(good.calls) == before_good + 1
    assert bad.cancelled == 1
    assert coordinator._dispatch_consecutive_failures["climate.trv_a"] == 1
    assert coordinator._dispatch_consecutive_failures.get("climate.trv_a2", 0) == 0
    # A timed-out write is not remembered as delivered.
    assert coordinator._last_written_setpoints["climate.trv_a"] == previous
    assert good.target_temperature != previous

    # Still eligible on the next cycle, and reconciled once the device answers.
    await asyncio.wait_for(coordinator.async_refresh(), 5)
    assert len(bad.calls) == before_bad + 2
    assert coordinator._dispatch_consecutive_failures["climate.trv_a"] == 2
    bad.hang = False
    await coordinator.async_refresh()
    assert bad.target_temperature == good.target_temperature
    assert coordinator._dispatch_consecutive_failures["climate.trv_a"] == 0
    await _unload_all(hass, bad, good)


async def test_handler_ignoring_cancellation_cannot_block(hass, short_timeout):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    release = asyncio.Event()
    entered = []

    async def stubborn(**kwargs):
        entered.append(kwargs)
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass

    trv.async_set_temperature = stubborn
    _new_target(coordinator)
    try:
        await asyncio.wait_for(coordinator.async_refresh(), 5)
        assert len(entered) == 1
        assert coordinator._dispatch_consecutive_failures["climate.trv_a"] == 1
    finally:
        release.set()  # a failed assertion must not hang the teardown
    await _unload_all(hass, trv)


async def test_task_cancellation_is_not_swallowed(hass):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    trv.hang = True
    _new_target(coordinator)
    task = hass.async_create_task(coordinator.async_refresh())
    await spin()
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await spin()
    assert trv.cancelled == 1
    await _unload_all(hass, trv)


async def test_cancelling_a_single_command_raises(hass):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    trv.hang = True
    task = hass.async_create_task(device_commands.async_device_command(
        coordinator_of(hass, entry), "climate", "set_temperature",
        {"entity_id": "climate.trv_a", "temperature": 20}, kind="setpoint"))
    await spin()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await spin()
    assert trv.cancelled == 1
    await _unload_all(hass, trv)


async def test_whole_degrees_fahrenheit_do_not_repeat_the_command_forever(hass):
    """The device takes 21.0 °C exactly, but Home Assistant shows it as 70 °F = 21.1 °C."""
    hass.config.units = US_CUSTOMARY_SYSTEM
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a", schedule_enabled=False, comfort_temp=21.0)
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    set_sensor(hass, "temp_a", 21.1)
    coordinator._clock = clock = FakeClock(dt_util.utcnow())
    trv.calls.clear()
    trv._attr_target_temperature = 18.0
    trv.async_write_ha_state()
    for _ in range(48):
        clock.advance(300)
        await coordinator.async_refresh()
    await hass.async_block_till_done()
    assert trv._attr_target_temperature == pytest.approx(21.0)
    assert hass.states.get("climate.trv_a").attributes["temperature"] == 70
    assert 1 <= len(trv.calls) <= 12
    await _unload_all(hass, trv)


async def _settled_at_21(hass, units):
    """The device holds 21.0 °C; in Fahrenheit Home Assistant shows it as 70 °F."""
    hass.config.units = units
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a", schedule_enabled=False, comfort_temp=21.0)
    set_sensor(hass, "temp_a", 21.1)
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    assert trv._attr_target_temperature == pytest.approx(21.0)
    trv.calls.clear()
    return trv, coordinator


@pytest.mark.parametrize("units", [METRIC_SYSTEM, US_CUSTOMARY_SYSTEM], ids=["C", "F"])
async def test_a_report_without_a_new_setpoint_starts_no_cycle(hass, caplog, units):
    trv, coordinator = await _settled_at_21(hass, units)
    cycles = _SlowCycle(coordinator)
    cycles.gate.set()
    caplog.clear()
    caplog.set_level(logging.INFO, logger="custom_components.thermosmart")
    for temperature in (19.0, 20.0, 22.0):
        trv._attr_current_temperature = temperature
        trv.async_write_ha_state()
        await spin()
        await advance(hass, 15)
    assert "manual TRV change detected" not in caplog.text
    assert cycles.entered == 0 and trv.calls == []
    await _unload_all(hass, trv)


@pytest.mark.parametrize("units", [METRIC_SYSTEM, US_CUSTOMARY_SYSTEM], ids=["C", "F"])
@pytest.mark.parametrize("changed", [18.0, 20.0, 22.0, 25.0])
async def test_a_change_at_the_device_is_corrected_at_once(hass, caplog, units, changed):
    trv, coordinator = await _settled_at_21(hass, units)
    cycles = _SlowCycle(coordinator)
    cycles.gate.set()
    caplog.clear()
    caplog.set_level(logging.INFO, logger="custom_components.thermosmart")
    _stale(trv, changed)
    await spin()
    await advance(hass, 15)
    await spin()
    assert cycles.entered >= 1 and trv.calls == [pytest.approx(21.0)]
    assert trv._attr_target_temperature == pytest.approx(21.0)
    assert coordinator._override is None
    (line,) = [r.getMessage() for r in caplog.records if "manual TRV change detected" in r.getMessage()]
    logged = float(line.split("(")[1].split("°C")[0])
    assert logged == pytest.approx(changed, abs=0.35), "logged in Celsius"
    await _unload_all(hass, trv)


@pytest.mark.parametrize("units", [METRIC_SYSTEM, US_CUSTOMARY_SYSTEM], ids=["C", "F"])
@pytest.mark.parametrize(("changed", "expected"), [(None, 1), (25.0, 2)])
async def test_only_a_changed_setpoint_during_a_cycle_starts_another_one(hass, units, changed, expected):
    trv, coordinator = await _settled_at_21(hass, units)
    slow = _SlowCycle(coordinator)
    running = hass.async_create_task(coordinator.async_refresh())
    await spin()
    trv._attr_current_temperature = 19.0
    if changed is not None:
        trv._attr_target_temperature = changed
    trv.async_write_ha_state()
    await spin()
    slow.gate.set()
    await asyncio.wait_for(running, 5)
    await hass.async_block_till_done()
    assert slow.entered == expected
    assert trv._attr_target_temperature == pytest.approx(21.0)
    await _unload_all(hass, trv)


async def test_hvac_first_sequence_is_bounded_per_step(hass, short_timeout):
    from custom_components.thermosmart.device_profiles.capabilities import (
        SETPOINT_HVAC_FIRST,
        DeviceProfile,
    )

    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    coordinator._device_profiles["climate.trv_a"] = DeviceProfile(
        identifier="t", display_name="t", setpoint_method=SETPOINT_HVAC_FIRST,
        hvac_mode_before_write="heat", hvac_watchdog=False)
    modes = []

    async def hang_mode(hvac_mode):
        modes.append(hvac_mode)
        await asyncio.Event().wait()

    trv.async_set_hvac_mode = hang_mode
    trv._attr_hvac_mode = HVACMode.OFF
    trv.hang = True
    _new_target(coordinator)
    trv.async_write_ha_state()  # report "off"; the unchanged setpoint starts no correction
    writes = len(trv.calls)
    await asyncio.wait_for(coordinator.async_refresh(), 5)
    assert modes == ["heat"] and len(trv.calls) == writes + 1
    assert coordinator._dispatch_consecutive_failures["climate.trv_a"] == 1
    await _unload_all(hass, trv)


async def test_valve_maintenance_writes_are_bounded(hass, short_timeout, monkeypatch):
    from datetime import datetime, timezone

    from custom_components.thermosmart import maintenance

    monkeypatch.setattr(maintenance, "VALVE_MAINTENANCE_CONFIRM_SEC", 1)
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    sunday = datetime(2026, 1, 4, maintenance.VALVE_MAINTENANCE_HOUR, tzinfo=timezone.utc)
    assert sunday.weekday() == maintenance.VALVE_MAINTENANCE_WEEKDAY
    coordinator._now_local = lambda: sunday
    coordinator._is_summer = True
    trv.hang = True
    writes = len(trv.calls)
    await coordinator._async_valve_maintenance(
        coordinator.zone_cfg, {"adjusted_target": 12.0})
    await asyncio.wait_for(coordinator._maintenance_task, 10)
    # The refused open command ends the run; what follows are the ordinary setpoints of the return.
    assert trv.calls[writes] == maintenance.VALVE_MAINTENANCE_BOOST_TEMP
    assert trv.calls[writes + 1:] and set(trv.calls[writes + 1:]) == {TEMP_FROST_PROTECTION}
    assert len(trv.calls) <= writes + 4
    assert not coordinator._maintenance_running

    from custom_components.thermosmart.diagnostics import async_get_config_entry_diagnostics

    async def shown():
        return (await async_get_config_entry_diagnostics(hass, entry))["runtime_state"]["valve_maintenance"]
    run = await shown()
    assert (run["status"], run["reason"], run["failed"]) == ("failed", "open", 1)
    trv.hang = False
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert hass.data["thermosmart"][entry.entry_id]["coordinator"] is not coordinator
    assert await shown() == run, "the last run survives a reload"
    await _unload_all(hass, trv)


async def _maintained_zone(hass, monkeypatch, hold=0.2):
    """A warm zone whose maintenance is due; its thermostat reports every change as a real event."""
    from datetime import datetime, timezone

    from custom_components.thermosmart import maintenance

    monkeypatch.setattr(maintenance, "VALVE_MAINTENANCE_HOLD_SEC", hold)
    monkeypatch.setattr(maintenance, "VALVE_MAINTENANCE_CONFIRM_SEC", 5)
    monkeypatch.setattr(maintenance, "_TICK_SEC", 0.02)
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    set_sensor(hass, "temp_a", 23.0)
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    assert trv.target_temperature == 21.0
    sunday = datetime(2026, 1, 4, maintenance.VALVE_MAINTENANCE_HOUR, tzinfo=timezone.utc)
    coordinator._now_local = lambda: sunday
    monkeypatch.setattr(coordinator, "_last_heat", datetime(2020, 1, 1, tzinfo=timezone.utc))
    return trv, entry, coordinator


async def test_valve_maintenance_is_not_ended_by_its_own_echo(hass, monkeypatch, caplog):
    """The thermostat's report of the open setpoint is no manual change and starts no write."""
    trv, _entry, coordinator = await _maintained_zone(hass, monkeypatch)
    ordinary, writes = trv.target_temperature, len(trv.calls)
    caplog.clear()
    caplog.set_level(logging.INFO, logger="custom_components.thermosmart")
    await coordinator.async_refresh()
    await asyncio.wait_for(coordinator._maintenance_task, 10)
    await spin()
    assert trv.calls[writes:] == [28.0, 5.0, ordinary]
    assert coordinator.maintenance_snapshot()["status"] == "completed"
    assert coordinator._override is None
    assert "valve maintenance started" in caplog.text
    assert "manual TRV change detected" not in caplog.text
    await _unload_all(hass, trv)


@pytest.mark.parametrize("how", ["unload", "stop", "active_control"])
async def test_valve_maintenance_never_leaves_the_valve_open(hass, monkeypatch, how):
    trv, entry, coordinator = await _maintained_zone(hass, monkeypatch, hold=60)
    ordinary = trv.target_temperature
    await coordinator.async_refresh()
    async with asyncio.timeout(5):
        while trv.target_temperature != 28.0:
            await asyncio.sleep(0.01)
    assert coordinator.maintenance_holds()
    if how == "unload":
        assert await hass.config_entries.async_unload(entry.entry_id)
    elif how == "stop":
        hass.bus.async_fire(EVENT_HOMEASSISTANT_STOP)
    else:
        await call(hass, "switch", "turn_off", _switch(hass, entry))
    await spin()
    await advance(hass, 15)
    await spin()
    assert trv.target_temperature == ordinary and trv.calls[-1] == ordinary
    assert not coordinator.maintenance_holds()
    await _unload_all(hass, trv)


def _stubborn_at(trv, setpoint):
    """The command for ``setpoint`` ignores its cancellation and takes effect when released."""
    real, started, release = trv.async_set_temperature, asyncio.Event(), asyncio.Event()

    async def handler(**kwargs):
        if kwargs["temperature"] == setpoint and not started.is_set():
            started.set()
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    pass
        await real(**kwargs)

    trv.async_set_temperature = handler
    return started, release


async def _leave_zone(hass, entry, how):
    if how == "disable":
        await hass.config_entries.async_set_disabled_by(entry.entry_id, ConfigEntryDisabler.USER)
    else:
        await hass.config_entries.async_remove(entry.entry_id)


@pytest.mark.parametrize("how", ["disable", "remove"])
@pytest.mark.parametrize("setpoint", [28.0, 5.0])
async def test_leaving_during_an_unfinished_maintenance_command(hass, monkeypatch, how, setpoint):
    """Nobody controls the thermostat afterwards, so it must not stay fully open or closed."""
    trv, entry, coordinator = await _maintained_zone(hass, monkeypatch)
    ordinary = trv.target_temperature
    started, release = _stubborn_at(trv, setpoint)
    try:
        await coordinator.async_refresh()
        await asyncio.wait_for(started.wait(), 5)
        await asyncio.wait_for(_leave_zone(hass, entry, how), 5)
        assert setpoint not in trv.calls[-1:], "the command is still unfinished"
    finally:
        release.set()
    await spin()
    assert setpoint in trv.calls, "it took effect after the zone had gone"
    assert trv.target_temperature == ordinary and trv.calls[-1] == ordinary


async def test_leaving_long_after_an_unfinished_maintenance_command(
        hass, short_timeout, monkeypatch):
    """The run is over and several cycles have passed, but its command can still take effect."""
    from custom_components.thermosmart import maintenance

    trv, entry, coordinator = await _maintained_zone(hass, monkeypatch)
    monkeypatch.setattr(maintenance, "VALVE_MAINTENANCE_CONFIRM_SEC", 0.1)
    ordinary = trv.target_temperature
    started, release = _stubborn_at(trv, 28.0)
    try:
        await coordinator.async_refresh()
        await asyncio.wait_for(started.wait(), 5)
        await asyncio.wait_for(coordinator._maintenance_task, 5)
        for _ in range(5):
            await asyncio.wait_for(coordinator.async_refresh(), 5)
        await asyncio.wait_for(_leave_zone(hass, entry, "disable"), 5)
    finally:
        release.set()
    await spin()
    assert 28.0 in trv.calls
    assert trv.target_temperature == ordinary and trv.calls[-1] == ordinary


async def test_reload_during_an_unfinished_maintenance_command(hass, monkeypatch):
    """The new session controls the thermostat; the old one must not write over it."""
    trv, entry, coordinator = await _maintained_zone(hass, monkeypatch)
    ordinary = trv.target_temperature
    started, release = _stubborn_at(trv, 28.0)
    try:
        await coordinator.async_refresh()
        await asyncio.wait_for(started.wait(), 5)
        assert await asyncio.wait_for(hass.config_entries.async_reload(entry.entry_id), 5)
        fresh = coordinator_of(hass, entry)
        assert fresh is not coordinator
        fresh.set_mode("night")
        await spin()
    finally:
        release.set()
    await spin()
    await fresh.async_refresh()
    await spin()
    assert trv.target_temperature == 18.0 and ordinary not in trv.calls[trv.calls.index(28.0):]
    await _unload_all(hass, trv)


async def test_hanging_storage_does_not_stop_the_zone_at_a_maintenance(hass, monkeypatch):
    """Without the saved state no valve is moved, and control goes on."""
    from homeassistant.helpers import restore_state

    from custom_components.thermosmart import maintenance

    trv, _entry, coordinator = await _maintained_zone(hass, monkeypatch)
    monkeypatch.setattr(maintenance, "_SAVE_SEC", 0.2, raising=False)
    release = asyncio.Event()
    monkeypatch.setattr(restore_state.async_get(hass), "async_dump_states", release.wait)
    writes = len(trv.calls)
    try:
        await coordinator.async_refresh()
        assert coordinator.maintenance_holds()
        await asyncio.wait({coordinator._maintenance_task}, timeout=3)
        assert not coordinator.maintenance_holds()
        run = coordinator.maintenance_snapshot()
        assert (run["status"], run["reason"]) == ("cancelled", "not_saved")
        assert trv.calls[writes:] == [] and not coordinator.maintenance_open()
        coordinator.set_mode("night")
        await coordinator.async_refresh()
        assert trv.calls[writes:] == [18.0]
    finally:
        release.set()
    await _unload_all(hass, trv)


async def test_summer_frost_write_is_bounded(hass, short_timeout):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    trv.hang = True
    coordinator.set_summer_override(True)
    await asyncio.wait_for(coordinator.async_refresh(), 5)
    assert trv.calls[-1] == TEMP_FROST_PROTECTION and trv.cancelled == 1
    assert coordinator.last_update_success
    await _unload_all(hass, trv)


async def test_window_action_applies_despite_hanging_neighbour(hass, short_timeout):
    bad, good = await add_trvs(hass, "trv_a", "trv_a2")
    hass.states.async_set(WINDOW, "off")
    entry = zone_entry(hass, "a", trvs=["trv_a", "trv_a2"], window_sensors=[WINDOW],
                       window_open_delay=0, window_close_delay=0)
    await setup_entry(hass, entry)
    await _activate(hass, entry)
    bad.hang = True
    hass.states.async_set(WINDOW, "on")
    await advance(hass, 1)
    await asyncio.sleep(SHORT * 3)
    await spin()
    assert good.target_temperature == WINDOW_FROST
    assert bad.calls[-1] == WINDOW_FROST
    await _unload_all(hass, bad, good)


async def test_unload_with_hanging_temp_source_restore_is_bounded(hass, short_timeout):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    coordinator = coordinator_of(hass, entry)
    asked = []

    async def hang(service_call):
        asked.append(service_call.data["option"])
        await asyncio.Event().wait()

    hass.services.async_register("select", "select_option", hang)
    hass.states.async_set("select.sensor_a", "external",
                          {"options": ["internal", "external"]})
    coordinator._auto_temp_source_map = {"climate.trv_a": "select.sensor_a"}
    coordinator._temp_source_owned["select.sensor_a"] = "external"

    assert await asyncio.wait_for(
        hass.config_entries.async_unload(entry.entry_id), 5)
    assert asked == ["internal"]


# ── Global propagation ──────────────────────────────────────────────

async def _two_zones(hass):
    trv_a, trv_b = await add_trvs(hass, "trv_a", "trv_b")
    # Run on a Sunday between 3 and 4, vacation and summer mode would start the valve maintenance here.
    a, b = (zone_entry(hass, zone, valve_maintenance=False) for zone in ("a", "b"))
    await setup_entry(hass, a)
    await setup_entry(hass, b)
    ca = await _activate(hass, a)
    cb = await _activate(hass, b)
    await advance(hass, 45)
    await spin()
    return trv_a, trv_b, ca, cb


async def test_global_vacation_reaches_all_zones_before_slow_device(hass):
    # Real timeout (10 s): everything asserted here happens while zone A hangs.
    trv_a, trv_b, ca, cb = await _two_zones(hass)
    trv_a.hang = True
    vacation = entity_id(hass, "switch", DOMAIN_GLOBAL_VACATION)
    task = hass.async_create_task(call(hass, "switch", "turn_on", vacation))
    await spin()

    assert not task.done()
    assert ca._mode == cb._mode == "vacation"
    assert trv_b.target_temperature == 12.0
    trv_a.hang = False
    trv_a.release.set()
    await asyncio.wait_for(task, 5)
    assert trv_a.target_temperature == 12.0

    await advance(hass, 15)
    await call(hass, "switch", "turn_off", vacation)
    await hass.async_block_till_done()
    assert ca._mode == cb._mode == "comfort"
    assert trv_a.target_temperature == trv_b.target_temperature != 12.0
    await _unload_all(hass, trv_a, trv_b)


async def test_global_summer_reaches_all_zones_and_failures_are_isolated(
        hass, short_timeout):
    trv_a, trv_b, ca, cb = await _two_zones(hass)
    trv_a.hang = True
    summer = entity_id(hass, "select", DOMAIN_GLOBAL_SUMMER)
    await asyncio.wait_for(
        call(hass, "select", "select_option", summer, option="on"), 5)
    assert ca._is_summer and cb._is_summer
    assert trv_b.target_temperature == TEMP_FROST_PROTECTION
    assert trv_a.calls[-1] == TEMP_FROST_PROTECTION
    assert hass.states.get(summer).state == "on"
    await _unload_all(hass, trv_a, trv_b)


async def test_global_change_during_running_cycle_is_not_lost(hass):
    trv_a, trv_b, ca, cb = await _two_zones(hass)
    slow = _SlowCycle(ca)
    running = hass.async_create_task(ca.async_refresh())
    await spin()
    vacation = entity_id(hass, "switch", DOMAIN_GLOBAL_VACATION)
    await asyncio.wait_for(call(hass, "switch", "turn_on", vacation), 5)
    await advance(hass, 12)
    slow.gate.set()
    await asyncio.wait_for(running, 5)
    await hass.async_block_till_done()
    assert trv_a.target_temperature == 12.0
    assert slow.max_running == 1 and slow.entered == 2
    await _unload_all(hass, trv_a, trv_b)


# ── one control-enabled state ───────────────────────────────────

async def test_climate_and_switch_share_one_state_across_reload(hass):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    await _activate(hass, entry)
    switch, climate = _switch(hass, entry), _climate(hass, entry)

    async def check(expected_on):
        await hass.async_block_till_done()
        assert hass.states.get(switch).state == ("on" if expected_on else "off")
        assert hass.states.get(climate).state == (
            HVACMode.HEAT if expected_on else HVACMode.OFF)
        assert coordinator_of(hass, entry)._active_control is expected_on

    async def reload_():
        assert await hass.config_entries.async_reload(entry.entry_id)
        await hass.async_block_till_done()

    await call(hass, "climate", "set_hvac_mode", climate, hvac_mode="off")
    await check(False)
    writes = len(trv.calls)
    _stale(trv)
    await reload_()
    await check(False)
    assert len(trv.calls) == writes, "a restored OFF zone must not command"

    await call(hass, "climate", "turn_on", climate)
    await check(True)
    await reload_()
    await check(True)

    await call(hass, "climate", "turn_off", climate)
    await check(False)
    await call(hass, "switch", "turn_on", switch)
    await check(True)
    await call(hass, "switch", "turn_off", switch)
    await check(False)
    await reload_()
    await check(False)
    await call(hass, "climate", "set_hvac_mode", climate, hvac_mode="heat")
    await check(True)
    await _unload_all(hass, trv)


@pytest.mark.parametrize("stored", ["on", "off"])
async def test_restart_restore_uses_the_persisted_state(hass, stored):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    er.async_get(hass).async_get_or_create(
        "switch", DOMAIN, f"{entry.entry_id}_active_control",
        suggested_object_id="a_active", config_entry=entry)
    mock_restore_cache(hass, [State("switch.a_active", stored)])
    await setup_entry(hass, entry)
    coordinator = coordinator_of(hass, entry)
    assert coordinator._active_control is (stored == "on")
    assert coordinator._active_control_initialized
    assert hass.states.get(_climate(hass, entry)).state == (
        "heat" if stored == "on" else "off")
    if stored == "off":
        await coordinator.async_refresh()
        assert trv.calls == []
    await _unload_all(hass, trv)


# ── shutdown ────────────────────────────────────────────────────

async def test_no_command_after_unload_of_a_cycle_in_flight(hass):
    trv_a, trv_b, ca, cb = await _two_zones(hass)
    gate = asyncio.Event()
    real = ca.weather_engine.async_get_data

    async def slow_weather():
        await gate.wait()
        return await real()

    ca.weather_engine.async_get_data = slow_weather
    observed = []
    shadow = hass.data[DOMAIN]["zone_a"]["learning_shadow"]
    shadow.observe_safe = lambda *a, **k: observed.append(1)
    _stale(trv_a)
    cycle = hass.async_create_task(ca.async_refresh())
    await spin()
    writes = len(trv_a.calls)

    assert await asyncio.wait_for(hass.config_entries.async_unload("zone_a"), 5)
    assert not cycle.done()
    gate.set()
    await asyncio.wait_for(cycle, 5)
    await hass.async_block_till_done()
    assert len(trv_a.calls) == writes and observed == []

    # The other zone keeps controlling, and a reload starts a fresh lifecycle.
    _stale(trv_b)
    await cb.async_refresh()
    assert trv_b.target_temperature != 15.0
    entry = hass.config_entries.async_get_entry("zone_a")
    await setup_entry(hass, entry)
    fresh = coordinator_of(hass, entry)
    assert fresh is not ca and not fresh._shutting_down
    await _activate(hass, entry)
    assert trv_a.target_temperature != 15.0
    await _unload_all(hass, trv_a, trv_b)


async def test_unload_during_dispatch_stops_the_remaining_commands(hass):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    valve = []

    async def set_value(service_call):
        valve.append(dict(service_call.data))

    hass.services.async_register("number", "set_value", set_value)
    hass.states.async_set("number.valve_a", "3", {"min": 0, "max": 100, "step": 1})
    coordinator._auto_valve_map = {"climate.trv_a": "number.valve_a"}
    await coordinator.async_refresh()
    await hass.async_block_till_done()
    assert valve, "precondition: the direct valve path is active"
    valve.clear()

    trv.hang = True
    _stale(trv)
    cycle = hass.async_create_task(coordinator.async_refresh())
    await spin()
    assert await asyncio.wait_for(
        hass.config_entries.async_unload(entry.entry_id), 5)
    # The command already handed to the device is not recalled ...
    assert not cycle.done() and trv.cancelled == 0
    trv.hang = False
    trv.release.set()
    await asyncio.wait_for(cycle, 5)
    await hass.async_block_till_done()
    # ... but nothing further is sent.
    assert valve == []


async def test_no_command_helper_after_shutdown(hass):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    writes = len(trv.calls)
    assert await hass.config_entries.async_unload(entry.entry_id)
    with pytest.raises(device_commands.DeviceCommandRefused):
        await device_commands.async_device_command(
            coordinator, "climate", "set_temperature",
            {"entity_id": "climate.trv_a", "temperature": 20}, kind="setpoint")
    _stale(trv)
    await coordinator._apply_temperature(
        coordinator.zone_cfg, {"adjusted_target": 21.0, "trv_setpoint": 21.0})
    await coordinator.async_refresh()
    assert len(trv.calls) == writes


async def test_failed_unload_resumes_control(hass, monkeypatch):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    real = hass.config_entries.async_unload_platforms

    async def refuse(*args):
        return False

    monkeypatch.setattr(hass.config_entries, "async_unload_platforms", refuse)
    from custom_components.thermosmart import async_unload_entry

    assert not await async_unload_entry(hass, entry)
    assert not coordinator._shutting_down
    monkeypatch.setattr(hass.config_entries, "async_unload_platforms", real)
    await _unload_all(hass, trv)


# ── window events during a slow cycle ───────────────────────────

async def test_window_open_and_close_during_slow_cycle(hass):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = _window_zone(hass)
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    heating = trv.target_temperature
    assert heating != WINDOW_FROST

    for state, expected in (("on", WINDOW_FROST), ("off", heating)):
        await advance(hass, 15)
        slow = _SlowCycle(coordinator)
        running = hass.async_create_task(coordinator.async_refresh())
        await spin()
        before = len(trv.calls)
        hass.states.async_set(WINDOW, state)
        await spin()
        await advance(hass, 1)
        await advance(hass, 12)
        assert len(trv.calls) == before
        slow.gate.set()
        await asyncio.wait_for(running, 5)
        await hass.async_block_till_done()
        # No timer advance past the periodic interval: the follow-up did this.
        assert trv.target_temperature == expected
        assert trv.calls[before:] == [expected]
        assert slow.max_running == 1 and slow.entered == 2
    await _unload_all(hass, trv)


async def test_window_events_are_coalesced_and_latest_state_wins(hass):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = _window_zone(hass)
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    slow = _SlowCycle(coordinator)
    running = hass.async_create_task(coordinator.async_refresh())
    await spin()
    before = len(trv.calls)
    for state in ("on", "off", "on", "off"):
        hass.states.async_set(WINDOW, state)
        await advance(hass, 1)
    slow.gate.set()
    await asyncio.wait_for(running, 5)
    await hass.async_block_till_done()
    assert slow.entered == 2 and slow.max_running == 1
    assert WINDOW_FROST not in trv.calls[before:], "obsolete window command"
    await _unload_all(hass, trv)


async def test_window_delay_is_respected_by_the_follow_up(hass):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = _window_zone(hass, window_open_delay=5)
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    slow = _SlowCycle(coordinator)
    running = hass.async_create_task(coordinator.async_refresh())
    await spin()
    hass.states.async_set(WINDOW, "on")
    await spin()
    slow.gate.set()
    await asyncio.wait_for(running, 5)
    await hass.async_block_till_done()
    assert slow.entered == 2
    assert trv.target_temperature != WINDOW_FROST
    await _unload_all(hass, trv)


async def test_no_follow_up_after_unload_and_timers_cancelled(hass):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = _window_zone(hass, window_open_delay=5)
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    slow = _SlowCycle(coordinator)
    running = hass.async_create_task(coordinator.async_refresh())
    await spin()
    hass.states.async_set(WINDOW, "on")
    await spin()
    assert coordinator._window_delay_cancel
    writes = len(trv.calls)
    assert await hass.config_entries.async_unload(entry.entry_id)
    assert not coordinator._window_delay_cancel
    fired = []
    coordinator._request_window_refresh = lambda: fired.append(1)
    slow.gate.set()
    await asyncio.wait_for(running, 5)
    await advance(hass, 301)
    await hass.async_block_till_done()
    assert slow.entered == 1 and len(trv.calls) == writes
    assert fired == [], "the window delay timer outlived its zone"


# ── global entity ownership ─────────────────────────────────────

def _global_ids(hass):
    return (entity_id(hass, "switch", DOMAIN_GLOBAL_VACATION),
            entity_id(hass, "select", DOMAIN_GLOBAL_SUMMER))


def _available(hass):
    return all(
        (state := hass.states.get(e)) is not None and state.state != "unavailable"
        for e in _global_ids(hass))


async def test_global_entities_survive_owner_reload_without_system_entry(hass):
    trv_a, trv_b = await add_trvs(hass, "trv_a", "trv_b")
    a, b = zone_entry(hass, "a"), zone_entry(hass, "b")
    await setup_entry(hass, a)
    await setup_entry(hass, b)
    coordinator_b = coordinator_of(hass, b)
    assert _available(hass)

    for _ in range(3):
        assert await hass.config_entries.async_reload(a.entry_id)
        await hass.async_block_till_done()
        assert _available(hass)
    registry = er.async_get(hass)
    owned = [e for e in registry.entities.values()
             if e.unique_id in (DOMAIN_GLOBAL_VACATION, DOMAIN_GLOBAL_SUMMER)]
    assert len(owned) == 2
    listeners_after_three = len(coordinator_b._listeners)
    assert await hass.config_entries.async_reload(a.entry_id)
    await hass.async_block_till_done()
    assert len(coordinator_b._listeners) == listeners_after_three

    # Reloading a zone that does not own them leaves them alone.
    assert await hass.config_entries.async_reload(b.entry_id)
    await hass.async_block_till_done()
    assert _available(hass)

    # Removing the owner hands the entities to the remaining zone at once.
    await hass.config_entries.async_remove(a.entry_id)
    await hass.async_block_till_done()
    assert _available(hass)
    assert coordinator_of(hass, b) is not coordinator_b  # only the explicit reload
    # Removing the last zone leaves no stale marker behind.
    await hass.config_entries.async_remove(b.entry_id)
    await hass.async_block_till_done()
    assert "global_switches_created" not in hass.data[DOMAIN]
    assert "global_summer_select_created" not in hass.data[DOMAIN]
    await _unload_all(hass, trv_a, trv_b)


async def test_system_entry_owns_global_entities_once(hass):
    (trv,) = await add_trvs(hass, "trv_a")
    system = MockConfigEntry(
        domain=DOMAIN, data={"entry_type": "system"}, entry_id="system")
    system.add_to_hass(hass)
    a = zone_entry(hass, "a")
    await setup_entry(hass, system)
    await setup_entry(hass, a)
    registry = er.async_get(hass)
    for platform, unique_id in (("switch", DOMAIN_GLOBAL_VACATION),
                                ("select", DOMAIN_GLOBAL_SUMMER)):
        assert registry.async_get(
            entity_id(hass, platform, unique_id)).config_entry_id == "system"
    assert "global_switches_created" not in hass.data[DOMAIN]
    assert await hass.config_entries.async_reload("system")
    await hass.async_block_till_done()
    assert _available(hass)
    await _unload_all(hass, trv)


# ── Setup, removal, options reload ──────────────────────────────────

async def test_setup_removal_recreation_and_options_reload(hass):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    first = coordinator_of(hass, entry)
    hass.config_entries.async_update_entry(entry, options={"comfort_temp": 22.0})
    await hass.async_block_till_done()
    second = coordinator_of(hass, entry)
    assert second is not first and first._shutting_down
    assert second.zone_cfg["comfort_temp"] == 22.0
    await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.entry_id not in hass.data[DOMAIN]
    again = zone_entry(hass, "a")
    await setup_entry(hass, again)
    assert again.state is ConfigEntryState.LOADED
    await _activate(hass, again)
    await _unload_all(hass, trv)


async def test_failed_setup_leaves_no_listeners(hass, monkeypatch):
    await add_trvs(hass, "trv_a")
    entry = _window_zone(hass)
    from custom_components.thermosmart.coordinator import ThermoSmartCoordinator

    async def boom(self):
        raise RuntimeError("detect failed")

    monkeypatch.setattr(ThermoSmartCoordinator, "async_detect_device_entities", boom)
    assert not await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.SETUP_ERROR
    assert _stop_listeners(hass) == 0


# ── stop flush lifecycle ───────────────────────────────────

def _stop_listeners(hass) -> int:
    return sum(
        "_listen_stop" in repr(job)              # Learning flush and valve release
        for job in hass.bus._listeners.get(EVENT_HOMEASSISTANT_STOP, []))


def _runtime_keys(hass_storage):
    return [k for k in hass_storage if _RUNTIME_KEY.match(k)]


async def test_stop_listeners_once_per_runtime_and_none_after_unload(hass, caplog):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    assert _stop_listeners(hass) == 2
    for _ in range(3):
        assert await hass.config_entries.async_reload(entry.entry_id)
        await hass.async_block_till_done()
        assert _stop_listeners(hass) == 2
    assert await hass.config_entries.async_unload(entry.entry_id)
    assert _stop_listeners(hass) == 0


async def test_stop_flushes_dirty_state_and_later_unload_is_clean(
        hass, hass_storage, caplog):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    shadow = hass.data[DOMAIN][entry.entry_id]["learning_shadow"]
    for key in _runtime_keys(hass_storage):
        del hass_storage[key]
    shadow.runtime.mark_dirty(important=True)
    caplog.set_level(logging.ERROR)
    caplog.clear()

    hass.bus.async_fire(EVENT_HOMEASSISTANT_STOP)
    await hass.async_block_till_done()
    assert len(_runtime_keys(hass_storage)) == 1

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert not [r for r in caplog.records
                if r.levelno >= logging.ERROR and "listener" in r.getMessage()]


async def test_stop_does_not_overwrite_blocked_state(hass, hass_storage):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    shadow = hass.data[DOMAIN][entry.entry_id]["learning_shadow"]
    shadow.runtime.mark_dirty(important=True)
    await shadow.async_flush()
    (key,) = _runtime_keys(hass_storage)
    assert await hass.config_entries.async_unload(entry.entry_id)
    incompatible = {"runtime_schema_version": 999, "zones": {"z1": {"keep": 1}}}
    hass_storage[key]["data"] = dict(incompatible)

    await setup_entry(hass, entry)
    shadow = hass.data[DOMAIN][entry.entry_id]["learning_shadow"]
    assert shadow.runtime.health().persistence_writes_blocked
    shadow.runtime.mark_dirty(important=True)
    hass.bus.async_fire(EVENT_HOMEASSISTANT_STOP)
    await hass.async_block_till_done()
    assert hass_storage[key]["data"] == incompatible
    assert await hass.config_entries.async_unload(entry.entry_id)
    assert hass_storage[key]["data"] == incompatible


# ── State and listeners across unload (lifecycle coverage) ──────────

async def test_override_survives_reload(hass):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    await _activate(hass, entry)
    await call(hass, "climate", "set_temperature", _climate(hass, entry),
               temperature=23.0)
    await hass.async_block_till_done()
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert coordinator_of(hass, entry)._override == 23.0
    await coordinator_of(hass, entry).async_refresh()
    await hass.async_block_till_done()
    attributes = hass.states.get(_climate(hass, entry)).attributes
    assert attributes["override_active"] is True
    assert attributes["override_temp"] == 23.0
    await _unload_all(hass, trv)


async def test_unload_removes_listeners_and_flushes_learning(hass, hass_storage):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = _window_zone(hass)
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    shadow = hass.data[DOMAIN][entry.entry_id]["learning_shadow"]
    for key in _runtime_keys(hass_storage):
        del hass_storage[key]
    shadow.runtime.mark_dirty(important=True)

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert len(_runtime_keys(hass_storage)) == 1

    assert coordinator._event_unsub == []
    live = coordinator._live_temp
    hass.states.async_set("sensor.temp_a", "24.5", {"unit_of_measurement": "°C"})
    hass.states.async_set(WINDOW, "on")
    await hass.async_block_till_done()
    assert coordinator._live_temp == live
    assert coordinator._window_open_at == {}


async def test_command_counts_survive_a_restart(hass, hass_storage):
    """Counted per thermostat and day, stored with the daily data, shown in the diagnostics."""
    from custom_components.thermosmart.diagnostics import async_get_config_entry_diagnostics

    def counts(diagnostics):
        (day,) = diagnostics["research_daily"]["daily"]
        assert diagnostics["research_daily"]["summary"]["trv_commands"] == day["trv_commands"]
        return day["trv_commands"]

    trvs = await add_trvs(hass, "trv_a", "trv_a2")
    entry = zone_entry(hass, "a", trvs=["trv_a", "trv_a2"])
    await setup_entry(hass, entry)
    await _activate(hass, entry)
    before = counts(await async_get_config_entry_diagnostics(hass, entry))
    assert before == {f"trv_{i}": {"setpoint": len(t.calls)} for i, t in enumerate(trvs, 1)}
    assert all(t.calls for t in trvs)

    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    after = counts(await async_get_config_entry_diagnostics(hass, entry))
    assert {k: sum(v.values()) for k, v in after.items()} == {
        f"trv_{i}": len(t.calls) for i, t in enumerate(trvs, 1)}
    assert all(after[k]["setpoint"] >= before[k]["setpoint"] for k in before)
    await _unload_all(hass, *trvs)


# ── a new device report is shown at once ─────────────────────────

class _Shown:
    """What the zone shows, and everything a mere display update must not cause."""

    def __init__(self, hass, entry, trvs):
        self.hass, self.entry, self.trvs = hass, entry, trvs
        self.coordinator = coordinator = coordinator_of(hass, entry)
        self.cycles = self.learned = 0
        real_cycle = coordinator._async_run_cycle
        shadow = coordinator._learning_shadow
        real_observe = shadow.observe_safe

        async def cycle():
            self.cycles += 1
            return await real_cycle()

        def observe(*args, **kwargs):
            self.learned += 1
            return real_observe(*args, **kwargs)

        coordinator._async_run_cycle = cycle
        shadow.observe_safe = observe

    def effects(self):
        zone = self.coordinator._learning_shadow._runtime._zone(self.coordinator._learning_shadow._zone)
        return (self.cycles, self.learned, [list(t.calls) for t in self.trvs],
                dict(self.coordinator._last_written_setpoints), copy.deepcopy(zone.serialize()),
                self.coordinator.data["zone"].get("_hvac_action"),
                len(self.hass.states.async_all()))

    def _state(self, platform, name):
        return self.hass.states.get(entity_id(self.hass, platform, f"{self.entry.entry_id}_{name}"))

    @property
    def action(self):
        return self._state("climate", "climate").attributes.get("hvac_action")

    @property
    def activity(self):
        return self._state("climate", "climate").attributes["heating_activity"]

    @property
    def status(self):
        return self._state("sensor", "status").state


def _report(trv, action):
    trv._attr_hvac_action = action
    trv.async_write_ha_state()


def _answers(trv):
    """The device reports with each new setpoint whether it heats."""
    accept = trv.async_set_temperature

    async def set_temperature(**kwargs):
        trv._attr_hvac_action = "heating" if kwargs["temperature"] > 18.0 else "idle"
        await accept(**kwargs)
    trv.async_set_temperature = set_temperature


async def _shown_zone(hass, *names, first="idle", **overrides):
    trvs = await add_trvs(hass, *names)
    entry = _window_zone(hass, trvs=list(names), **overrides)
    for trv in trvs:
        _report(trv, first)
    await setup_entry(hass, entry)
    await _activate(hass, entry)
    return trvs, _Shown(hass, entry, trvs)


@pytest.mark.parametrize(("first", "then", "status"), [
    ("heating", "idle", "heating_demand"), ("idle", "heating", "heating")])
async def test_a_new_report_is_shown_without_a_cycle(hass, first, then, status):
    (trv,), shown = await _shown_zone(hass, "trv_a", first=first)
    assert shown.action == first
    before = shown.effects()
    _report(trv, then)
    await spin()
    assert (shown.action, shown.status) == (then, status)
    assert shown.activity["reported_hvac_action"] == then
    assert shown.activity["heating"] is (then == "heating")
    await advance(hass, 15)                         # a debounced refresh would run now
    await spin()
    assert shown.effects() == before
    await _unload_all(hass, trv)


async def test_the_report_of_several_devices_is_combined(hass):
    (a, b), shown = await _shown_zone(hass, "trv_a", "trv_a2")
    before = shown.effects()
    for trv, action, expected, reporting in (
            (a, "heating", "heating", 2), (b, "heating", "heating", 2), (a, "idle", "heating", 2),
            (b, "idle", "idle", 2), (b, None, "idle", 1), (a, None, None, 0), (b, "heating", "heating", 1)):
        _report(trv, action)
        await spin()
        assert (shown.action, shown.activity["devices_reporting"]) == (expected, reporting)
    # A device that is gone reports nothing.
    b._attr_available = False
    b.async_write_ha_state()
    await spin()
    assert shown.action is None and shown.activity["heating_source"] == "inferred_from_demand"
    assert shown.effects() == before
    await _unload_all(hass, a, b)


async def test_the_answer_to_a_command_is_shown_when_its_cycle_ends(hass):
    """The device answers while the cycle that sent the command still runs."""
    (trv,), shown = await _shown_zone(hass, "trv_a", first="heating")
    _answers(trv)
    for mode, action in (("night", "idle"), ("comfort", "heating")):
        cycles, commands = shown.cycles, len(trv.calls)
        shown.coordinator.set_mode(mode)
        await shown.coordinator.async_refresh()
        assert (shown.cycles, len(trv.calls)) == (cycles + 1, commands + 1)
        assert shown.action == action
    await _unload_all(hass, trv)


async def test_late_answers_to_an_open_and_a_closed_window_are_shown(hass):
    (trv,), shown = await _shown_zone(hass, "trv_a", first="heating")
    for window, old, new, status in (
            ("on", "heating", "idle", "window_open"),
            ("off", "idle", "heating", "heating")):
        await advance(hass, 15)
        hass.states.async_set(WINDOW, window)
        await advance(hass, 1)
        await advance(hass, 12)
        await spin()
        assert (trv.calls[-1] == WINDOW_FROST) is (window == "on") and shown.action == old
        before = shown.effects()
        _report(trv, new)
        await spin()
        assert (shown.action, shown.status) == (new, status)
        assert shown.effects() == before
    await _unload_all(hass, trv)


async def test_a_report_during_a_cycle_is_shown_at_once_and_kept(hass):
    (trv,), shown = await _shown_zone(hass, "trv_a", first="heating")
    slow = _SlowCycle(shown.coordinator)
    running = hass.async_create_task(shown.coordinator.async_refresh())
    await spin()
    _report(trv, "idle")
    await spin()
    assert shown.action == "idle"
    slow.gate.set()
    await asyncio.wait_for(running, 5)
    await hass.async_block_till_done()
    assert shown.action == "idle" and slow.entered == 1
    await _unload_all(hass, trv)


async def test_observation_mode_shows_the_report_and_sends_nothing(hass):
    (trv,), shown = await _shown_zone(hass, "trv_a")
    await call(hass, "switch", "turn_off", _switch(hass, shown.entry))
    await shown.coordinator.async_refresh()
    await advance(hass, 15)
    await advance(hass, 30)
    await spin()
    before = shown.effects()
    _report(trv, "heating")
    await spin()
    assert shown.action == "off" and shown.activity["reported_hvac_action"] == "heating"
    assert shown.effects() == before
    await _unload_all(hass, trv)


async def test_an_unchanged_report_updates_nothing(hass):
    (trv,), shown = await _shown_zone(hass, "trv_a")
    updates = []
    remove = shown.coordinator.async_add_listener(lambda: updates.append(1))
    trv._attr_current_temperature = 18.5
    _report(trv, "idle")
    await spin()
    assert updates == []
    _report(trv, "heating")
    await spin()
    assert updates == [1]
    remove()
    await _unload_all(hass, trv)


# ── diagnostics: PID of the devices, decisions, what started a cycle ─────

async def _diagnostics(hass, entry):
    from custom_components.thermosmart.diagnostics import async_get_config_entry_diagnostics
    return await async_get_config_entry_diagnostics(hass, entry)


def _on_device(hass, owner, trv, *switches):
    """Put a thermostat and switches (object id, original name) on one device."""
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=owner.entry_id, identifiers={("test", trv)}, name="Thermostat of Anna")
    registry = er.async_get(hass)
    registry.async_get_or_create("climate", "test", trv, suggested_object_id=trv, device_id=device.id)
    return [registry.async_get_or_create(
        "switch", "test", object_id, suggested_object_id=object_id, original_name=name,
        device_id=device.id).entity_id for object_id, name in switches]


async def test_the_pid_of_each_device_is_read_and_never_switched(hass):
    owner = MockConfigEntry(domain="test")
    owner.add_to_hass(hass)
    names = ("pid_on", "pid_off", "pid_renamed", "pid_gone", "no_pid", "no_device")
    (on,) = _on_device(hass, owner, "pid_on", ("anna_smart_temperature_control", None))
    (off,) = _on_device(hass, owner, "pid_off", ("anna_pid", None))
    (renamed,) = _on_device(hass, owner, "pid_renamed", ("my_switch", "Smart temperature control"))
    (gone,) = _on_device(hass, owner, "pid_gone", ("gone_smart_temperature_control", None))
    others = _on_device(hass, owner, "no_pid", ("anna_child_lock", None), ("anna_rapid", "Rapid heating"))
    for switch, state in ((on, "on"), (off, "off"), (renamed, "on"), (gone, "unavailable"),
                          *((o, "on") for o in others)):
        hass.states.async_set(switch, state)
    switched = []
    for service in ("turn_on", "turn_off", "toggle"):
        hass.services.async_register("homeassistant", service, switched.append)
    hass.bus.async_listen("call_service", lambda e: switched.append(e)
                          if str(e.data["service_data"].get("entity_id", "")).endswith(
                              tuple(s.split(".")[1] for s in (on, off, renamed, gone))) else None)
    entry = zone_entry(hass, "a", trvs=list(names))
    await setup_entry(hass, entry)
    await _activate(hass, entry)

    result = await _diagnostics(hass, entry)
    assert result["device_pid"] == {"trv_1": "on", "trv_2": "off", "trv_3": "on", "trv_4": "unknown",
                                    "trv_5": "unknown", "trv_6": "unknown"}
    hass.states.async_set(on, "off")                        # read when the export is made
    assert (await _diagnostics(hass, entry))["device_pid"]["trv_1"] == "off"
    assert switched == []
    new = json.dumps([result["device_pid"], result["recent_decisions"]]).lower()
    assert not [w for w in ("anna", "climate.", "switch.", "sensor.", "pid_on", "zone_a") if w in new]
    await _unload_all(hass)


async def test_the_last_decisions_show_target_room_command_and_reason(hass):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = _window_zone(hass)
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    await coordinator.async_refresh()

    async def last():
        return (await _diagnostics(hass, entry))["recent_decisions"][-1]

    decision = await last()
    assert set(decision) == {"time", "trigger", "reason", "target_c", "room_c", "setpoint_c",
                             "trv_setpoints_c", "command"}
    assert decision["reason"] == "selected_mode" and decision["trigger"] == "interval"
    assert decision["target_c"] == coordinator.data["zone"]["effective_target"]
    assert decision["room_c"] == 18.0
    assert decision["trv_setpoints_c"] == [trv.calls[-1]] and decision["command"] == "unchanged"

    coordinator.set_mode("night")
    await coordinator.async_refresh()
    decision = await last()
    assert (decision["command"], decision["trv_setpoints_c"]) == ("sent", [trv.calls[-1]])

    trv.fail = True
    coordinator.set_mode("comfort")
    await coordinator.async_refresh()
    decision = await last()
    assert decision["command"] == "failed"
    assert decision["trv_setpoints_c"] != [trv.calls[-1]]   # what the device last accepted
    trv.fail = False

    hass.states.async_set(WINDOW, "on")
    await spin()
    await advance(hass, 15)
    await coordinator.async_refresh()
    decision = await last()
    assert (decision["reason"], decision["target_c"]) == ("window_open", None)
    assert decision["trv_setpoints_c"] == [WINDOW_FROST]

    for _ in range(DECISION_LOG_ENTRIES + 5):
        await coordinator.async_refresh()
    decisions = (await _diagnostics(hass, entry))["recent_decisions"]
    assert len(decisions) == DECISION_LOG_ENTRIES
    assert [d["time"] for d in decisions] == sorted(d["time"] for d in decisions)
    assert len(json.dumps(decisions, indent=2)) < 10_000    # stays a small part of the export
    await _unload_all(hass, trv)


async def test_what_started_each_cycle_is_counted_per_day_and_kept(hass, hass_storage):
    person = "person.anna"
    hass.states.async_set(person, "home")
    (trv,) = await add_trvs(hass, "trv_a")
    entry = _window_zone(hass, presence_persons=[person])
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    triggers = []
    real_cycle = coordinator._async_run_cycle

    async def cycle():
        try:
            return await real_cycle()
        finally:
            triggers.append(coordinator._cycle_trigger)
    coordinator._async_run_cycle = cycle

    async def counts():
        daily = (await _diagnostics(hass, entry))["research_daily"]
        (day,) = daily["daily"]
        assert daily["summary"]["cycle_triggers"] == day["cycle_triggers"]
        return day["cycle_triggers"]

    async def settle():
        await spin()
        await advance(hass, 15)
        await advance(hass, 30)
        await spin()

    async def manual_change():
        trv._attr_target_temperature = 12.0
        trv.async_write_ha_state()

    async def window(state):
        hass.states.async_set(WINDOW, state)

    async def away():
        hass.states.async_set(person, "not_home")

    async def interval():
        await coordinator.async_refresh()

    async def end_of_maintenance():
        await coordinator._async_maintenance_return({})

    select = entity_id(hass, "select", f"{entry.entry_id}_mode")
    before = await counts()
    assert before["startup"] == 1
    for action, expected in (
            (interval, "interval"),
            (manual_change, "thermostat"),
            (lambda: window("on"), "window"),
            (lambda: window("off"), "window"),
            (away, "presence"),
            (lambda: call(hass, "switch", "turn_off", _switch(hass, entry)), "switch"),
            (lambda: call(hass, "switch", "turn_on", _switch(hass, entry)), "switch"),
            (lambda: call(hass, "select", "select_option", select, option="night"), "mode"),
            (lambda: call(hass, "climate", "set_temperature", _climate(hass, entry),
                          temperature=20.0), "target"),
            (lambda: async_apply_to_all_zones(
                [coordinator], lambda z: z.set_vacation_override(True)), "global_mode"),
            (end_of_maintenance, "maintenance")):
        triggers.clear()
        await action()
        await settle()
        assert triggers and triggers[0] == expected, (expected, triggers)
    after = await counts()
    assert after["interval"] > before.get("interval", 0)
    assert {"thermostat", "window", "presence", "switch", "mode", "target", "global_mode",
            "maintenance"} <= set(after)

    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    kept = await counts()
    assert kept["startup"] == 2 and all(kept[t] >= n for t, n in after.items())
    await _unload_all(hass, trv)


async def test_the_new_diagnostics_cannot_change_the_control(hass, monkeypatch):
    """The same commands when recording fails in every cycle, and the export still works."""
    async def run(zone):
        (trv,) = await add_trvs(hass, f"trv_{zone}")
        entry = zone_entry(hass, zone)
        await setup_entry(hass, entry)
        coordinator = await _activate(hass, entry)
        for mode in ("night", "comfort", "eco", "comfort"):
            coordinator.set_mode(mode)
            await coordinator.async_refresh()
            assert coordinator.last_update_success
        return trv, entry, coordinator

    def broken(*_args, **_kwargs):
        raise RuntimeError("diagnostics broken")

    good, _entry, _coordinator = await run("a")
    monkeypatch.setattr(DecisionLog, "add", broken)
    monkeypatch.setattr(DecisionLog, "snapshot", broken)
    monkeypatch.setattr(LearningShadowController, "record_cycle_trigger_safe", broken)
    bad, entry, _coordinator = await run("b")
    assert good.calls and bad.calls == good.calls
    result = await _diagnostics(hass, entry)
    assert result["recent_decisions"] is None and result["runtime_state"]["active_control"] is True
    await _unload_all(hass, good, bad)
