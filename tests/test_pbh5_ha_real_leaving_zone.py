"""PBH5: what happens to the devices when a zone or Home Assistant goes away."""
from __future__ import annotations

import asyncio

import pytest
from homeassistant.config_entries import ConfigEntryDisabler
from homeassistant.const import EVENT_HOMEASSISTANT_STOP
from homeassistant.helpers import device_registry as dr, entity_registry as er, restore_state

from tests.helpers_pbh2_ha import add_trvs, coordinator_of, setup_entry, spin, zone_entry
from tests.test_pbh2_ha_real_lifecycle import _activate, _switch, call

VALVE, MODE = "number.trv_a_valve_position", "select.trv_a_trv_mode"


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations):
    yield


async def _boosted_zone(hass):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    ordinary = coordinator.data["zone"]["effective_target"]
    assert trv.target_temperature > ordinary + 1
    trv.calls.clear()
    return trv, entry, ordinary


async def test_removed_zone_takes_its_raised_setpoint_back(hass):
    trv, entry, ordinary = await _boosted_zone(hass)
    await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()
    assert trv.calls == [ordinary]


async def test_disabled_zone_takes_its_raised_setpoint_back(hass):
    trv, entry, ordinary = await _boosted_zone(hass)
    await hass.config_entries.async_set_disabled_by(entry.entry_id, ConfigEntryDisabler.USER)
    await hass.async_block_till_done()
    assert trv.calls == [ordinary]


async def test_unload_alone_sends_nothing(hass):
    trv, entry, _ = await _boosted_zone(hass)
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert trv.calls == []


async def test_observing_zone_leaves_the_device_alone_when_removed(hass):
    trv, entry, _ = await _boosted_zone(hass)
    await call(hass, "switch", "turn_off", _switch(hass, entry))
    await coordinator_of(hass, entry).async_refresh()
    await hass.async_block_till_done()
    trv.calls.clear()
    trv._attr_target_temperature = 26.0          # the user's choice
    trv.async_write_ha_state()
    await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()
    assert trv.calls == []


async def test_dead_device_does_not_block_removal(hass, monkeypatch):
    from custom_components.thermosmart import device_commands
    monkeypatch.setattr(device_commands, "DEVICE_COMMAND_TIMEOUT_SECONDS", 0.1)
    trv, entry, _ = await _boosted_zone(hass)
    trv.hang = True
    await asyncio.wait_for(hass.config_entries.async_remove(entry.entry_id), 5)
    trv.release.set()
    await hass.async_block_till_done()


async def _valve_zone(hass):
    """A TRV with a documented valve entity, found by the real registry based detection."""
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id, identifiers={("test", "a")}, manufacturer="Eurotronic",
        model="Spirit Zigbee wireless heater thermostat", model_id="SPZB0001")
    registry = er.async_get(hass)
    registry.async_get_or_create("climate", "test", "c", suggested_object_id="trv_x")
    if registry.async_get("climate.trv_a") is None:
        registry.async_get_or_create("climate", "test", "a", suggested_object_id="trv_a")
    registry.async_update_entity("climate.trv_a", device_id=device.id)
    registry.async_get_or_create("number", "test", "v", suggested_object_id="trv_a_valve_position",
                                 device_id=device.id, capabilities={"min": 0, "max": 255, "step": 1})
    registry.async_get_or_create("select", "test", "m", suggested_object_id="trv_a_trv_mode",
                                 device_id=device.id, capabilities={"options": ["1", "2"]})
    hass.states.async_set(VALVE, "0", {"min": 0, "max": 255, "step": 1})
    hass.states.async_set(MODE, "1", {"options": ["1", "2"]})
    sent = []

    async def number(c):
        sent.append(c.data["value"])
        hass.states.async_set(VALVE, str(c.data["value"]), {"min": 0, "max": 255, "step": 1})

    async def select(c):
        sent.append("mode " + c.data["option"])
        hass.states.async_set(MODE, c.data["option"], {"options": ["1", "2"]})
    hass.services.async_register("number", "set_value", number)
    await setup_entry(hass, entry)               # sets up the real select component
    hass.services.async_register("select", "select_option", select)
    coordinator = await _activate(hass, entry)
    await hass.async_block_till_done()
    assert coordinator.direct_valves() == ["climate.trv_a"] and sent == [255]
    sent.clear()
    return entry, coordinator, sent


async def test_reload_releases_the_valve_and_takes_it_over_again(hass):
    entry, _, sent = await _valve_zone(hass)
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    coordinator = await _activate(hass, entry)
    await hass.async_block_till_done()
    assert sent[:2] == ["mode 2", "mode 1"] and hass.states.get(MODE).state == "1"
    assert coordinator.direct_valves()


async def test_stopping_home_assistant_releases_the_valve_for_good(hass):
    entry, coordinator, sent = await _valve_zone(hass)
    hass.bus.async_fire(EVENT_HOMEASSISTANT_STOP)
    await hass.async_block_till_done()
    await coordinator.async_refresh()            # a late cycle must not take it back
    await hass.async_block_till_done()
    assert sent == ["mode 2"]
    assert coordinator.handover_persist()["released"] == {MODE: ["2", "1"]}


async def test_handover_is_on_disk_before_a_crash(hass, hass_storage):
    trv, entry, _ = await _boosted_zone(hass)
    trv.fail = True
    await call(hass, "switch", "turn_off", _switch(hass, entry))
    await spin()
    stored = [s for s in hass_storage[restore_state.STORAGE_KEY]["data"]
              if s["state"]["entity_id"] == _switch(hass, entry)]
    assert stored[0]["state"]["state"] == "off" and stored[0]["extra_data"]["open"] is True
    trv.fail = False
