"""A05-11 on a real Home Assistant core (Docker only): removing or disabling a zone that supplies a
user-selected temperature source hands the source back to the device's own sensor; a reload does not;
an unconfirmed hand-back is reported, never treated as complete. In-memory device states, no hardware."""
from __future__ import annotations

from datetime import timedelta

import pytest
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant_custom_component.common import async_fire_time_changed

from custom_components.thermosmart import handover as ho
from custom_components.thermosmart.const import CONF_MANAGE_TEMP_SOURCE
from tests.helpers_pbh2_ha import add_trvs, call, coordinator_of, entity_id, set_sensor, setup_entry, zone_entry
from tests.test_pbh5_device_compatibility import NUM, SEL, TRVZB, Z2M

OWN, EXTERNAL = "local_temperature", "remote_temperature"


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations):
    yield


def _devices(hass, *, accept_select=True):
    created, selects, writes = [], [], []

    async def create(call_):
        created.append(dict(call_.data))

    async def dismiss(call_):
        return None

    async def select_option(call_):
        selects.append(call_.data["option"])
        if accept_select:
            hass.states.async_set(SEL, call_.data["option"], dict(Z2M))

    async def set_value(call_):
        writes.append(call_.data["value"])
        hass.states.async_set(NUM, str(call_.data["value"]),
                              {"min": 0, "max": 99.9, "step": 0.1, "unit_of_measurement": "°C"})

    def register():                                    # after setup: the select/number components re-register their own
        hass.services.async_register("persistent_notification", "create", create)
        hass.services.async_register("persistent_notification", "dismiss", dismiss)
        hass.services.async_register("select", "select_option", select_option)
        hass.services.async_register("number", "set_value", set_value)

    register()
    hass.states.async_set(SEL, EXTERNAL, dict(Z2M))
    hass.states.async_set(NUM, "20.0", {"min": 0, "max": 99.9, "step": 0.1, "unit_of_measurement": "°C"})
    hass.data["_a05r_register"] = register
    return created, selects, writes


async def _zone(hass, **cfg):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a", comfort_temp=21.0, schedule_enabled=False,
                       **{CONF_MANAGE_TEMP_SOURCE: True}, **cfg)
    await setup_entry(hass, entry)
    hass.data["_a05r_register"]()
    set_sensor(hass, "temp_a", 20.5)
    await call(hass, "switch", "turn_on", entity_id(hass, "switch", f"{entry.entry_id}_active_control"))
    c = coordinator_of(hass, entry)
    c._auto_ext_temp_map, c._auto_temp_source_map = {"climate.trv_a": NUM}, {"climate.trv_a": SEL}
    c._device_profiles["climate.trv_a"] = TRVZB
    c.set_mode("comfort")
    for _ in range(3):                                 # ThermoSmart supplies the room value, the device echoes it
        await c.async_refresh()
        await hass.async_block_till_done()
    c._temp_source_owned.clear()                       # the user selected the external source
    assert c.temperature_sources_to_hand_back(), "precondition: ThermoSmart demonstrably supplies the reading"
    return trv, entry, c


async def test_removed_zone_hands_the_source_back(hass):
    created, selects, writes = _devices(hass)
    trv, entry, c = await _zone(hass)
    before = list(writes)
    assert await hass.config_entries.async_remove(entry.entry_id) is not None
    await hass.async_block_till_done()
    assert hass.states.get(SEL).state == OWN
    assert selects == [OWN] and writes == before, "one source command, no temperature written"
    assert created == [], "confirmed: nothing to report"


async def test_reload_keeps_the_users_external_source(hass):
    created, selects, writes = _devices(hass)
    trv, entry, c = await _zone(hass)
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert hass.states.get(SEL).state == EXTERNAL and selects == []
    assert created == []


async def test_disabled_zone_hands_the_source_back(hass):
    from homeassistant.config_entries import ConfigEntryDisabler
    created, selects, writes = _devices(hass)
    trv, entry, c = await _zone(hass)
    await hass.config_entries.async_set_disabled_by(entry.entry_id, ConfigEntryDisabler.USER)
    await hass.async_block_till_done()
    assert hass.states.get(SEL).state == OWN and selects == [OWN]


async def test_unconfirmed_handback_is_reported(hass, monkeypatch):
    monkeypatch.setattr(ho, "SOURCE_HANDBACK_WAIT_SECONDS", 0)
    created, selects, writes = _devices(hass, accept_select=False)
    trv, entry, c = await _zone(hass)
    await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()
    assert hass.states.get(SEL).state == EXTERNAL
    assert len(created) == 1 and SEL in created[0]["message"] and "not proof" in created[0]["message"]


async def test_a_source_the_zone_does_not_supply_is_left(hass):
    created, selects, writes = _devices(hass)
    trv, entry, c = await _zone(hass)
    hass.states.async_set(NUM, "26.4", {"min": 0, "max": 99.9, "step": 0.1, "unit_of_measurement": "°C"})
    await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()
    assert hass.states.get(SEL).state == EXTERNAL and selects == [] and created == []
