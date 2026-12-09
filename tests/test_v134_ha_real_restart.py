"""v1.3.4: reload and restart behaviour of stale-reference detection (Docker only).

A reload of the ThermoSmart entry keeps the sensor's own report time (it belongs to the Home Assistant state
machine) and therefore keeps detecting a silent sensor. A Home Assistant *restart* re-creates every state; an
integration that republishes a cached value at start-up makes a dead sensor look freshly reported, so detection
restarts its 2 h clock. That is a limit of what Home Assistant knows, measured here, not corrected.
"""
from __future__ import annotations

from datetime import timedelta

import pytest
from pytest_homeassistant_custom_component.common import async_fire_time_changed

from custom_components.thermosmart.const import DOMAIN
from tests.helpers_ha_real import (
    add_trvs, call, coordinator_of, entity_id, set_sensor, setup_entry, zone_entry,
)


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations):
    yield


async def _services(hass):
    async def note(call_):
        return None
    hass.services.async_register("persistent_notification", "create", note)
    hass.services.async_register("persistent_notification", "dismiss", note)


async def _arm(hass, entry):
    c = coordinator_of(hass, entry)
    sw = entity_id(hass, "switch", f"{entry.entry_id}_active_control")
    if hass.states.get(sw).state != "on":
        await call(hass, "switch", "turn_on", sw)
    c.set_mode("comfort")
    return c


async def _minutes(hass, freezer, c, minutes, step=5):
    for _ in range(0, minutes, step):
        freezer.tick(timedelta(minutes=step))
        async_fire_time_changed(hass)
        await c.async_refresh()
        await hass.async_block_till_done()


async def _unload(hass):
    from homeassistant.config_entries import ConfigEntryState
    for e in hass.config_entries.async_entries(DOMAIN):
        if e.state is ConfigEntryState.LOADED:
            assert await hass.config_entries.async_unload(e.entry_id)
    await hass.async_block_till_done()


async def _start(hass):
    await _services(hass)
    (trv,) = await add_trvs(hass, "trv_a")
    trv._attr_current_temperature = 24.0
    trv.async_write_ha_state()
    entry = zone_entry(hass, "a", comfort_temp=21.0, night_temp=21.0, schedule_enabled=False)
    await setup_entry(hass, entry)
    set_sensor(hass, "temp_a", 19.0)
    c = await _arm(hass, entry)
    await c.async_refresh()
    await hass.async_block_till_done()
    return trv, entry, c


async def test_reload_of_the_integration_keeps_detecting_the_silent_sensor(hass, freezer):
    trv, entry, c = await _start(hass)
    await _minutes(hass, freezer, c, 3 * 60)
    assert trv._attr_target_temperature == 21.0
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    c = await _arm(hass, entry)
    await c.async_refresh()
    await hass.async_block_till_done()
    assert c.data["zone"]["room_reference_state"] == "stale"
    assert trv._attr_target_temperature == 21.0, "a reload must not hand the old value another 2 hours"
    await _unload(hass)


async def test_restart_with_a_cached_replay_restarts_the_clock_and_each_restart_postpones(hass, freezer):
    trv, entry, c = await _start(hass)
    await _minutes(hass, freezer, c, 3 * 60)
    assert trv._attr_target_temperature == 21.0, "detected before the restart"
    seen = []
    for restart in range(3):                               # a restart every 90 minutes
        await _unload(hass)
        set_sensor(hass, "temp_a", 19.0)                   # cached value republished at start-up
        await setup_entry(hass, entry)
        c = await _arm(hass, entry)
        await _minutes(hass, freezer, c, 90)
        seen.append(trv._attr_target_temperature)
    print(f"PLANT restart_every_90min setpoints_after_each={seen}")
    assert seen == [28.0, 28.0, 28.0], "each replay is a fresh report: detection is postponed"
    await _minutes(hass, freezer, c, 60)                   # no further restart: 2 h after the last replay
    assert c.data["zone"]["room_reference_state"] == "stale"
    assert trv._attr_target_temperature == 21.0
    await _unload(hass)


async def test_restart_without_a_replay_leaves_the_sensor_unavailable_and_safe(hass, freezer):
    trv, entry, c = await _start(hass)
    await _unload(hass)
    hass.states.async_remove("sensor.temp_a")              # an integration that does not republish
    await setup_entry(hass, entry)
    c = await _arm(hass, entry)
    await _minutes(hass, freezer, c, 30)
    assert c.data["zone"]["room_reference_state"] in ("unavailable", "none")
    assert trv._attr_target_temperature == 21.0
    await _unload(hass)
