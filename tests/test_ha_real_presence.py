"""Presence on a real Home Assistant core (Docker only): an unknown or unavailable person is not confirmed
absence. The regular schedule/comfort target stays; confirmed absence still lowers the target."""
from __future__ import annotations

from datetime import timedelta

import pytest
from pytest_homeassistant_custom_component.common import async_fire_time_changed

from custom_components.thermosmart.const import PRESENCE_UNKNOWN_RETENTION_SECONDS as RET
from tests.helpers_real_ha import add_trvs, call, coordinator_of, entity_id, set_sensor, setup_entry, zone_entry
from tests.test_ha_real_command_lifecycle import _unload_all

LIMIT = RET
ATTRS = {"unit_of_measurement": "°C", "device_class": "temperature"}


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations):
    yield


async def _zone(hass, person_state, **cfg):
    async def _ignore(call):
        return None

    hass.services.async_register("persistent_notification", "create", _ignore)
    hass.services.async_register("persistent_notification", "dismiss", _ignore)
    hass.states.async_set("person.p", person_state)
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a", comfort_temp=21.0, night_temp=21.0, away_temp=15.0, schedule_enabled=False,
                       presence_persons=["person.p"], **cfg)
    await setup_entry(hass, entry)
    set_sensor(hass, "temp_a", 20.5)
    await call(hass, "switch", "turn_on", entity_id(hass, "switch", f"{entry.entry_id}_active_control"))
    c = coordinator_of(hass, entry)
    c.set_mode("auto")
    await c.async_refresh()
    await hass.async_block_till_done()
    return trv, entry, c


async def _cycle(hass, freezer, c, minutes, person=None):
    freezer.tick(timedelta(minutes=minutes))
    async_fire_time_changed(hass)
    set_sensor(hass, "temp_a", 20.5)                 # the room sensor keeps reporting
    if person is not None:
        hass.states.async_set("person.p", person)
    await c.async_refresh()
    await hass.async_block_till_done()


def _target(c):
    return c.data["zone"]["effective_target"]


async def test_confirmed_absence_still_lowers_the_target(hass, freezer):
    trv, entry, c = await _zone(hass, "not_home")
    assert _target(c) == 15.0
    await _unload_all(hass, trv)


async def test_unavailable_person_after_presence_keeps_the_comfort_target(hass, freezer):
    trv, entry, c = await _zone(hass, "home")
    assert _target(c) == 21.0
    for value in ("unavailable", "unknown"):
        await _cycle(hass, freezer, c, 5, person=value)
        assert _target(c) == 21.0
        assert c.data["presence"]["presence_reliability"] == "retained"
    await _unload_all(hass, trv)


async def test_unavailable_person_after_absence_keeps_the_absence_then_the_schedule(hass, freezer):
    trv, entry, c = await _zone(hass, "not_home")
    await _cycle(hass, freezer, c, 5, person="unavailable")
    assert _target(c) == 15.0, "the confirmed absence is kept for a while"
    await _cycle(hass, freezer, c, 60)
    assert _target(c) == 15.0
    await _cycle(hass, freezer, c, 61)               # 2 h 6 min since the tracker became unusable
    assert _target(c) == 21.0, "after the retention the regular schedule applies"
    assert c.data["presence"]["presence_reliability"] == "unknown"
    await _unload_all(hass, trv)


async def test_start_without_a_usable_person_state_uses_the_schedule(hass, freezer):
    trv, entry, c = await _zone(hass, "unavailable")
    assert _target(c) == 21.0
    await _cycle(hass, freezer, c, 5, person="not_home")
    assert _target(c) == 15.0, "a real state arriving later is adopted"
    await _unload_all(hass, trv)


async def test_reload_while_the_person_is_unavailable_uses_the_schedule(hass, freezer):
    trv, entry, c = await _zone(hass, "not_home")
    assert _target(c) == 15.0
    hass.states.async_set("person.p", "unavailable")
    await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    c = coordinator_of(hass, entry)
    c.set_mode("auto")
    await c.async_refresh()
    await hass.async_block_till_done()
    assert _target(c) == 21.0, "a reload forgets the retained absence; unknown is not absence"
    await _unload_all(hass, trv)


async def test_manual_override_and_vacation_are_not_changed_by_unknown_presence(hass, freezer):
    trv, entry, c = await _zone(hass, "not_home")
    c.set_mode("comfort")
    await _cycle(hass, freezer, c, 5, person="unavailable")
    assert _target(c) == 21.0
    await _unload_all(hass, trv)


@pytest.mark.parametrize("start", ["2027-03-28 00:30:00+00:00", "2026-10-25 00:30:00+00:00"],
                         ids=["spring", "autumn"])
async def test_the_absence_is_kept_equally_long_when_the_clocks_change(hass, freezer, start):
    await hass.config.async_set_time_zone("Europe/Berlin")
    freezer.move_to(start)
    await test_unavailable_person_after_absence_keeps_the_absence_then_the_schedule(hass, freezer)
