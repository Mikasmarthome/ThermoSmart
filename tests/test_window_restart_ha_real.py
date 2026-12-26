"""Window contacts across HA restart / reload with a real Home Assistant core (Docker only).

Companion of ``test_window_restart_state.py``: real state machine, real ``last_changed``, real entity
creation events and a real config-entry reload. Prepared for the combined container regression.
"""
from __future__ import annotations

import pytest
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import CoreState

from custom_components.thermosmart.const import DOMAIN
from custom_components.thermosmart.diagnostics import async_get_config_entry_diagnostics

try:  # stable v1.3.x
    from tests.helpers_ha_real import add_trvs, coordinator_of, setup_entry, zone_entry
except ImportError:  # v1.4.0 beta line
    from tests.helpers_real_ha import add_trvs, coordinator_of, setup_entry, zone_entry

W1, W2 = "binary_sensor.win1", "binary_sensor.win2"


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations):
    yield


async def _unload(hass, *trvs):
    for trv in trvs:
        if hasattr(trv, "release"):
            trv.hang = False
            trv.release.set()
    for e in hass.config_entries.async_entries(DOMAIN):
        if e.state is ConfigEntryState.LOADED:
            assert await hass.config_entries.async_unload(e.entry_id)
    await hass.async_block_till_done()


async def _start(hass, phase, sensors=(W1,), close_delay=2, open_delay=5):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a", window_sensors=list(sensors),
                       window_open_delay=open_delay, window_close_delay=close_delay)
    hass.set_state(phase)
    await setup_entry(hass, entry)
    return trv, entry, coordinator_of(hass, entry)


async def _window_open(hass, c) -> bool:
    await c.async_refresh()
    await hass.async_block_till_done()
    return c.data["zone"]["window_open"]


async def test_restart_with_all_windows_closed_is_not_open(hass, freezer):
    hass.states.async_set(W1, "unavailable")              # registry placeholder at start
    hass.states.async_set(W2, "unavailable")
    trv, _, c = await _start(hass, CoreState.starting, sensors=(W1, W2))
    assert await _window_open(hass, c) is False
    freezer.tick(20)
    hass.states.async_set(W1, "off")                       # contacts initialise at different times
    await hass.async_block_till_done()
    assert await _window_open(hass, c) is False
    hass.set_state(CoreState.running)
    freezer.tick(40)
    hass.states.async_set(W2, "off")
    await hass.async_block_till_done()
    assert await _window_open(hass, c) is False
    await _unload(hass, trv)


async def test_contact_created_only_after_start_is_not_open(hass, freezer):
    trv, _, c = await _start(hass, CoreState.starting)      # does not exist yet
    assert await _window_open(hass, c) is False
    hass.set_state(CoreState.running)
    freezer.tick(60)
    hass.states.async_set(W1, "off")                       # real creation event (old_state None)
    await hass.async_block_till_done()
    freezer.tick(20)
    assert await _window_open(hass, c) is False
    await _unload(hass, trv)


async def test_reload_with_unavailable_or_unknown_contact_is_not_open(hass, freezer):
    hass.states.async_set(W1, "off")
    hass.states.async_set(W2, "off")
    hass.set_state(CoreState.running)
    trv, entry, c = await _start(hass, CoreState.running, sensors=(W1, W2))
    freezer.tick(600)
    hass.states.async_set(W1, "unavailable")
    hass.states.async_set(W2, "unknown")
    await hass.async_block_till_done()
    freezer.tick(30)
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert await _window_open(hass, coordinator_of(hass, entry)) is False
    await _unload(hass, trv)


async def test_reload_inside_a_long_real_close_delay_keeps_it(hass, freezer):
    hass.states.async_set(W1, "off")
    trv, entry, c = await _start(hass, CoreState.running, close_delay=15, open_delay=0)
    freezer.tick(300)
    hass.states.async_set(W1, "on")
    await hass.async_block_till_done()
    freezer.tick(60)
    assert await _window_open(hass, c) is True
    hass.states.async_set(W1, "off")                       # real close
    await hass.async_block_till_done()
    freezer.tick(5 * 60)
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    c2 = coordinator_of(hass, entry)
    assert await _window_open(hass, c2) is True            # 10 of 15 min left
    freezer.tick(9 * 60)
    assert await _window_open(hass, c2) is True
    freezer.tick(70)
    assert await _window_open(hass, c2) is False
    await _unload(hass, trv)


async def test_genuinely_open_window_through_restart_keeps_open_protection(hass, freezer):
    hass.states.async_set(W1, "unavailable")
    trv, _, c = await _start(hass, CoreState.starting)
    assert await _window_open(hass, c) is False
    hass.states.async_set(W1, "on")                        # really open while HA was down
    await hass.async_block_till_done()
    hass.set_state(CoreState.running)
    assert await _window_open(hass, c) is False            # configured open delay
    freezer.tick(5 * 60 + 5)
    assert await _window_open(hass, c) is True
    await _unload(hass, trv)


async def test_live_close_after_confirmed_open_keeps_the_close_delay(hass, freezer):
    hass.states.async_set(W1, "off")
    trv, _, c = await _start(hass, CoreState.running)
    freezer.tick(3600)
    assert await _window_open(hass, c) is False
    hass.states.async_set(W1, "on")
    await hass.async_block_till_done()
    freezer.tick(5 * 60 + 5)
    assert await _window_open(hass, c) is True
    hass.states.async_set(W1, "off")
    await hass.async_block_till_done()
    try:
        assert await _window_open(hass, c) is True         # configured close delay
        freezer.tick(60)
        assert await _window_open(hass, c) is True
        freezer.tick(65)
        assert await _window_open(hass, c) is False
    finally:
        await _unload(hass, trv)


async def _logged(hass, entry):
    zone = await async_get_config_entry_diagnostics(hass, entry)
    return (zone["runtime_state"]["window_pauses"],
            zone["research_daily"]["summary"].get("window_pause_minutes"))


async def test_window_pause_in_the_diagnostics_goes_on_after_a_reload(hass, freezer):
    freezer.move_to("2026-12-10 09:00:00+00:00")
    hass.states.async_set(W1, "off")
    trv, entry, c = await _start(hass, CoreState.running, close_delay=0, open_delay=0)
    freezer.tick(60)
    hass.states.async_set(W1, "on")
    await hass.async_block_till_done()
    assert await _window_open(hass, c) is True
    freezer.tick(300)
    assert await _window_open(hass, c) is True
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    c = coordinator_of(hass, entry)
    freezer.tick(300)
    assert await _window_open(hass, c) is True
    ((pause,), minutes) = await _logged(hass, entry)
    assert pause["end"] is None and pause["duration_min"] == 10.0 and minutes == {"contact": 10.0}
    hass.states.async_set(W1, "off")
    await hass.async_block_till_done()
    freezer.tick(1)
    assert await _window_open(hass, c) is False
    ((pause,), minutes) = await _logged(hass, entry)
    assert (pause["trigger"], pause["duration_min"], pause["ended_by"]) == ("contact", 10.0, "closed")
    assert minutes == {"contact": 10.0} and W1 not in str(pause)
    await _unload(hass, trv)


async def test_window_pause_that_a_restart_ended_is_marked(hass, freezer):
    freezer.move_to("2026-12-10 09:00:00+00:00")
    hass.states.async_set(W1, "off")
    trv, entry, c = await _start(hass, CoreState.running, close_delay=0, open_delay=0)
    freezer.tick(60)
    hass.states.async_set(W1, "on")
    await hass.async_block_till_done()
    assert await _window_open(hass, c) is True
    freezer.tick(300)
    assert await _window_open(hass, c) is True
    assert await hass.config_entries.async_unload(entry.entry_id)
    freezer.tick(60)
    hass.set_state(CoreState.starting)
    hass.states.async_set(W1, "unavailable")              # the contact is not back yet
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    ((pause,), minutes) = await _logged(hass, entry)
    assert (pause["trigger"], pause["duration_min"], pause["ended_by"]) == ("contact", 5.0, "restart")
    assert minutes == {"contact": 5.0}
    hass.set_state(CoreState.running)
    await _unload(hass, trv)
