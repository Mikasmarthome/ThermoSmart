"""Twelve-hour silent-sensor scenario on a real Home Assistant core: a sensor that stops reporting for 12 hours.

v1.3.4 withdrew the elevated setpoint after 2 h of silence. v1.3.5 (owner decision 2026-12-11)
trusts a valid, plausible reading however long it stays unchanged: the 12-hour hold is the
documented limitation, pinned here so that it is a decision, not an accident.
"""
from __future__ import annotations

from datetime import timedelta

import pytest
from pytest_homeassistant_custom_component.common import async_fire_time_changed

from tests.helpers_ha_real import (
    add_trvs, call, coordinator_of, entity_id, set_sensor, setup_entry, zone_entry,
)

async def _unload_all(hass, *trvs):
    from homeassistant.config_entries import ConfigEntryState
    from custom_components.thermosmart.const import DOMAIN
    for entry in hass.config_entries.async_entries(DOMAIN):
        if entry.state is ConfigEntryState.LOADED:
            assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


ATTRS = {"unit_of_measurement": "°C", "device_class": "temperature"}


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations):
    yield


async def _twelve_hours(hass, freezer, *, report_every_minutes):
    created = []

    async def create(call_):
        created.append(dict(call_.data))

    hass.services.async_register("persistent_notification", "create", create)
    hass.services.async_register("persistent_notification", "dismiss", create)
    (trv,) = await add_trvs(hass, "trv_a")
    trv._attr_current_temperature = 24.0
    trv.async_write_ha_state()
    entry = zone_entry(hass, "a", comfort_temp=21.0, night_temp=21.0, schedule_enabled=False)
    await setup_entry(hass, entry)
    set_sensor(hass, "temp_a", 19.0)
    await call(hass, "switch", "turn_on", entity_id(hass, "switch", f"{entry.entry_id}_active_control"))
    c = coordinator_of(hass, entry)
    c.set_mode("comfort")
    await c.async_refresh()
    await hass.async_block_till_done()
    assert trv._attr_target_temperature == 28.0, "precondition: a cold room is heated hard"
    for minute in range(5, 12 * 60 + 1, 5):
        freezer.tick(timedelta(minutes=5))
        async_fire_time_changed(hass)
        if report_every_minutes and minute % report_every_minutes == 0:
            hass.states.async_set("sensor.temp_a", "19.0", ATTRS)
        await c.async_refresh()
        await hass.async_block_till_done()
    result = trv._attr_target_temperature, len(created)
    await _unload_all(hass, trv)
    return result


async def test_silent_sensor_holds_the_setpoint_for_twelve_hours_documented_limitation(hass, freezer):
    setpoint, notifications = await _twelve_hours(hass, freezer, report_every_minutes=None)
    assert setpoint == 28.0, "an unchanged plausible reading is trusted (documented limitation)"
    assert notifications == 0


async def test_healthy_control_keeps_heating_when_the_sensor_keeps_reporting(hass, freezer):
    setpoint, notifications = await _twelve_hours(hass, freezer, report_every_minutes=30)
    assert setpoint == 28.0, "a reporting sensor in a cold room must keep heating"
    assert notifications == 0
