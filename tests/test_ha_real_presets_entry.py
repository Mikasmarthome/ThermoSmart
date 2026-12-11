"""Independent presets with a real Home Assistant core (Docker only): real entry, real timers, real unload."""
from __future__ import annotations

import pytest
from homeassistant.config_entries import ConfigEntryState

from tests.helpers_real_ha import (
    add_trvs, advance, coordinator_of, set_sensor, setup_entry, spin, zone_entry,
)
from tests.test_ha_real_command_lifecycle import _unload_all


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations):
    yield


NOON = "2026-12-02 12:00:00+00:00"   # Wednesday, comfort slot (HA default tz in tests is UTC)


async def _zone(hass, freezer, *, delay=30, **extra):
    await hass.config.async_set_time_zone("UTC")
    freezer.move_to(NOON)
    await add_trvs(hass, "trv_a")
    hass.states.async_set("person.a", "home")
    hass.states.async_set("zone.home", "0", {"latitude": 0, "longitude": 0, "radius": 100})
    entry = zone_entry(hass, "a", presence_persons=["person.a"], presence_departure_delay=delay,
                       presence_arrival_delay=0, comfort_temp=20.5, night_temp=18.0, away_temp=19.0,
                       learning_enabled=False, **extra)
    await setup_entry(hass, entry)
    return entry, coordinator_of(hass, entry)


async def test_real_absence_delay_keeps_the_normal_target_then_applies_away(hass, freezer):
    entry, c = await _zone(hass, freezer)
    set_sensor(hass, "temp_a", 19.0)
    await c.async_refresh()
    assert c.data["zone"]["effective_target"] == 20.5
    hass.states.async_set("person.a", "not_home")
    await hass.async_block_till_done()
    await c.async_refresh()
    assert c.data["zone"]["effective_target"] == 20.5            # pending: normal target kept
    assert c._presence_delay_cancel is not None                    # one real HA timer
    freezer.tick(29 * 60)
    await advance(hass, 29 * 60)
    await c.async_refresh()
    assert c.data["zone"]["effective_target"] == 20.5
    freezer.tick(90)
    await advance(hass, 90)                                        # the wake-up fires
    await hass.async_block_till_done()
    assert c._presence_delay_cancel is None                        # the real timer fired
    await c.async_refresh()                                        # the follow-up refresh
    assert c.data["zone"]["effective_target"] == 19.0              # configured away target (> night)
    await _unload_all(hass)


async def test_real_return_before_expiry_cancels_the_pending_transition(hass, freezer):
    entry, c = await _zone(hass, freezer)
    await c.async_refresh()
    hass.states.async_set("person.a", "not_home")
    await hass.async_block_till_done(); await c.async_refresh()
    assert c._presence_delay_cancel is not None
    freezer.tick(10 * 60)
    hass.states.async_set("person.a", "home")
    await hass.async_block_till_done(); await c.async_refresh()
    assert c._presence_delay_cancel is None and c._presence_pending_target is None
    freezer.tick(40 * 60)
    await advance(hass, 40 * 60); await c.async_refresh()
    assert c.data["zone"]["effective_target"] == 20.5
    await _unload_all(hass)


async def test_real_unload_while_pending_cancels_timer_and_issues_no_commands(hass, freezer):
    entry, c = await _zone(hass, freezer)
    trv = hass.data["climate"].get_entity("climate.trv_a")
    await c.async_refresh()
    hass.states.async_set("person.a", "not_home")
    await hass.async_block_till_done(); await c.async_refresh()
    assert c._presence_delay_cancel is not None
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.NOT_LOADED and c._presence_delay_cancel is None
    calls = len(trv.calls)
    freezer.tick(45 * 60)
    await advance(hass, 45 * 60); await hass.async_block_till_done()
    assert len(trv.calls) == calls                                 # nothing after unload


async def test_real_reload_discards_pending_and_adopts_reality(hass, freezer):
    entry, c = await _zone(hass, freezer)
    await c.async_refresh()
    hass.states.async_set("person.a", "not_home")
    await hass.async_block_till_done(); await c.async_refresh()
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    c2 = coordinator_of(hass, entry)
    assert c2 is not c and c._presence_delay_cancel is None
    await c2.async_refresh()
    # restart adopts "away" immediately (no artificial delay after a reload)
    assert c2.data["zone"]["effective_target"] == 19.0
    await _unload_all(hass)


async def test_real_existing_entry_without_delay_keys_behaves_as_before(hass, freezer):
    await hass.config.async_set_time_zone("UTC")
    freezer.move_to(NOON)
    await add_trvs(hass, "trv_a")
    hass.states.async_set("person.a", "home")
    entry = zone_entry(hass, "a", presence_persons=["person.a"], learning_enabled=False)
    await setup_entry(hass, entry)
    c = coordinator_of(hass, entry)
    await c.async_refresh()
    hass.states.async_set("person.a", "not_home")
    await hass.async_block_till_done(); await c.async_refresh()
    assert c.data["zone"]["effective_target"] == 17.0              # away (default), immediately
    await _unload_all(hass)
