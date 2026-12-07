"""AL3b: the adaptive setpoint in a real Home Assistant, across a reload and the switches."""
from __future__ import annotations

from datetime import timedelta

import pytest
from homeassistant.config_entries import ConfigEntryDisabler
from homeassistant.util import dt as dt_util

from tests.helpers_pbh2_ha import add_trvs, call, coordinator_of, entity_id, set_sensor, setup_entry, zone_entry
from tests.test_pbh2_ha_real_lifecycle import _activate, _switch


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations):
    yield


def _model(coordinator):
    shadow = coordinator._learning_shadow
    return shadow._runtime._zone(shadow._zone).setpoint_tpi


def _regulation(coordinator):
    return coordinator.learning_status_snapshot()["areas"]["setpoint_regulation"]["state"]


async def test_adaptive_setpoint_survives_a_reload_and_follows_the_switch(hass):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a", outdoor_temp_sensor="sensor.outdoor")
    set_sensor(hass, "outdoor", 1.0)
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    target = coordinator.data["zone"]["effective_target"]
    set_sensor(hass, "temp_a", target)
    coordinator._sensor_ema.clear()
    m, now = _model(coordinator), dt_util.utcnow()
    assert m.devices and not coordinator.data["zone"]["tpi_setpoint_adaptive"]
    assert _regulation(coordinator) != "applying"
    m.trim, m.phase, m.started, m.changed_at = 0.1, "active", now, now
    m.base = {"rms": 0.2, "overshoot": 0.3, "commands": 40.0}
    m.trust.confirmed = [now - timedelta(days=d) for d in (3, 2, 1)]
    coordinator._learning_shadow._runtime.mark_dirty()
    await coordinator.async_refresh()
    raised = trv.target_temperature
    assert coordinator.data["zone"]["tpi_setpoint_adaptive"] and raised > target + 1
    assert _regulation(coordinator) == "applying"

    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    coordinator = await _activate(hass, entry)
    assert _model(coordinator).trim == 0.1
    assert coordinator.data["zone"]["tpi_setpoint_adaptive"] and trv.target_temperature == raised

    await call(hass, "switch", "turn_off", entity_id(hass, "switch", f"{entry.entry_id}_learning"))
    await coordinator.async_refresh()
    await hass.async_block_till_done()
    assert trv.target_temperature == target and _model(coordinator_of(hass, entry)).trim == 0.1
    assert _regulation(coordinator_of(hass, entry)) == "disabled", "stored values are not applied"

    await call(hass, "switch", "turn_off", _switch(hass, entry))
    await coordinator.async_refresh()
    assert trv.target_temperature == target


@pytest.mark.parametrize("how", ["active_control_off", "disabled"])
async def test_a_setpoint_lowered_for_the_end_of_a_recovery_does_not_stay(hass, how):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a", outdoor_temp_sensor="sensor.outdoor")
    set_sensor(hass, "outdoor", 1.0)
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    target = coordinator.data["zone"]["effective_target"]
    set_sensor(hass, "temp_a", target - 0.5)
    coordinator._sensor_ema.clear()
    m, now = _model(coordinator), dt_util.utcnow()
    m.lead, m.lead_trust.confirmed = 20.0, [now - timedelta(days=d) for d in (3, 2, 1)]
    m.rise = lambda *_: 0.05                          # K/min: 1 K still to come
    await coordinator.async_refresh()
    assert coordinator.data["zone"]["tpi_anticipation_c"] == 1.0
    assert trv.target_temperature == target - 1.0

    if how == "active_control_off":
        await call(hass, "switch", "turn_off", _switch(hass, entry))
        await coordinator.async_refresh()
    else:
        await hass.config_entries.async_set_disabled_by(entry.entry_id, ConfigEntryDisabler.USER)
    await hass.async_block_till_done()
    assert trv.target_temperature == target
