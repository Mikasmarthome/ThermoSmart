"""Sensor recovery with a real Home Assistant core (Docker only): real state/report semantics."""
from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED
from homeassistant.core import CoreState
from homeassistant.config_entries import ConfigEntryState
from homeassistant.util.async_ import get_scheduled_timer_handles

from custom_components.thermosmart.const import DOMAIN
from tests.helpers_real_ha import (
    add_trvs, advance, call, coordinator_of, entity_id, set_sensor, setup_entry, spin, zone_entry,
)
from tests.test_ha_real_command_lifecycle import _activate, _unload_all


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations):
    yield


def _attrs():
    return {"unit_of_measurement": "°C", "device_class": "temperature"}


async def test_real_last_reported_counts_independent_reports_only(hass, freezer):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    c = coordinator_of(hass, entry)
    sid = "sensor.temp_a"
    set_sensor(hass, "temp_a", 18.0)
    await c.async_refresh()
    assert c.data["zone"]["current_temp"] == 18.0
    # A wrong/large step: state 26.0. Re-reading the SAME report any number of times is no evidence.
    freezer.tick(60)
    hass.states.async_set(sid, "26.0", _attrs())
    for _ in range(6):
        await c.async_refresh()
    assert c._sensor_ema[sid] == 18.0
    assert c.data["zone"]["room_reference_available"] is False       # TRV fallback, no reference
    # The sensor reports the same value again (HA only moves last_reported): independent reports.
    for _ in range(2):
        freezer.tick(60)
        hass.states.async_set(sid, "26.0", _attrs())
        await c.async_refresh()
    assert c._sensor_ema[sid] == 26.0
    assert c.data["zone"]["room_reference_available"] is True
    # The re-seed is a sensor correction, not a heating trend: no slope spike, 1h-EMA restarted.
    assert abs(c._indoor_temp_slope or 0.0) < 0.5
    assert c._ema_1h == pytest.approx(26.0, abs=0.1)
    await _unload_all(hass, trv)


async def test_isolated_real_spike_does_not_move_the_baseline(hass, freezer):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    c = coordinator_of(hass, entry)
    sid = "sensor.temp_a"
    set_sensor(hass, "temp_a", 19.0)
    await c.async_refresh()
    freezer.tick(60)
    hass.states.async_set(sid, "45.0", _attrs())
    await c.async_refresh()
    assert c.data["zone"]["room_reference_available"] is False
    freezer.tick(60)
    hass.states.async_set(sid, "19.2", _attrs())
    await c.async_refresh()
    assert c.data["zone"]["room_reference_available"] is True
    assert c._sensor_ema[sid] == pytest.approx(18.4, abs=0.05)
    await _unload_all(hass, trv)


async def test_rejected_room_sensor_never_feeds_the_trv_back_nor_learning(hass, freezer):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    c = coordinator_of(hass, entry)
    writes = []

    async def set_value(service_call):
        writes.append(dict(service_call.data))

    hass.services.async_register("number", "set_value", set_value)
    hass.states.async_set("number.ext_a", "0.0", {"unit_of_measurement": "°C"})
    c._auto_ext_temp_map = {"climate.trv_a": "number.ext_a"}
    await call(hass, "switch", "turn_on", entity_id(hass, "switch", f"{entry.entry_id}_active_control"))
    sid = "sensor.temp_a"
    set_sensor(hass, "temp_a", 19.0)
    await c.async_refresh()
    await hass.async_block_till_done()
    assert writes, "a trusted room sensor is synchronised"
    writes.clear()
    hass.states.async_set("number.ext_a", "0.0", {"unit_of_measurement": "°C"})
    trv._attr_current_temperature = 24.0       # the TRV's own (radiator-biased) reading
    trv.async_write_ha_state()
    freezer.tick(60)
    hass.states.async_set(sid, "nan", _attrs())  # invalid room reading
    await c.async_refresh()
    await hass.async_block_till_done()
    zone = c.data["zone"]
    assert zone["room_reference_available"] is False and zone["room_reference_degraded"] is True
    assert writes == [], "the TRV fallback must not be written back as external temperature"
    from custom_components.thermosmart.learning.runtime.ha_integration import (
        build_runtime_cycle_input,
    )
    inp = build_runtime_cycle_input("z", zone, ts_iso="2026-01-01T00:00:00+00:00")
    assert inp.indoor_temp.quality.value == "unavailable" and inp.fast_indoor_temp.quality.value == "unavailable"
    await _unload_all(hass, trv)


async def test_closed_window_at_ha_startup_is_not_treated_as_open(hass, freezer):
    (trv,) = await add_trvs(hass, "trv_a")
    hass.states.async_set("binary_sensor.win", "on")
    freezer.tick(1)
    hass.states.async_set("binary_sensor.win", "off")      # fresh last_changed (startup init)
    entry = zone_entry(hass, "a", window_sensors=["binary_sensor.win"],
                       window_open_delay=0, window_close_delay=2)
    hass.set_state(CoreState.starting)
    await setup_entry(hass, entry)
    c = coordinator_of(hass, entry)
    await c.async_refresh()
    assert c.data["zone"]["window_open"] is False
    hass.set_state(CoreState.running)
    await _unload_all(hass, trv)


async def test_real_reload_keeps_a_genuine_recent_close_and_cleans_timers(hass, freezer):
    (trv,) = await add_trvs(hass, "trv_a")
    hass.states.async_set("binary_sensor.win", "off")
    entry = zone_entry(hass, "a", window_sensors=["binary_sensor.win"],
                       window_open_delay=0, window_close_delay=2)
    await setup_entry(hass, entry)
    c = coordinator_of(hass, entry)
    freezer.tick(300)
    hass.states.async_set("binary_sensor.win", "on")
    await hass.async_block_till_done()
    freezer.tick(60)
    await c.async_refresh()
    assert c.data["zone"]["window_open"] is True
    freezer.tick(30)
    hass.states.async_set("binary_sensor.win", "off")      # real close, 30 s before the reload
    await hass.async_block_till_done()
    assert await hass.config_entries.async_unload(entry.entry_id)
    assert not c._window_delay_cancel, "pending window timers must be cleaned on unload"
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    c2 = coordinator_of(hass, entry)
    await c2.async_refresh()
    assert c2.data["zone"]["window_open"] is True          # still inside the 2 min close delay
    freezer.tick(130)
    await c2.async_refresh()
    assert c2.data["zone"]["window_open"] is False
    await _unload_all(hass, trv)


# ── Missing entities are reported only after a wait ──────────────────────────
OUTDOOR, WIN = "sensor.outdoor", "binary_sensor.win"
WAIT = 120                 # seconds after Home Assistant has started, or after a later (re)load


def _missing(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records
            if r.name == "custom_components.thermosmart" and "not found" in r.getMessage()]


def _open_checks(hass) -> int:
    jobs = [h._args[-1] for h in get_scheduled_timer_handles(hass.loop)
            if not h.cancelled() and h._args]
    return sum(getattr(job, "name", None) == "thermosmart missing entity check" for job in jobs)


async def _started(hass) -> None:
    hass.set_state(CoreState.running)
    hass.bus.async_fire(EVENT_HOMEASSISTANT_STARTED)
    await hass.async_block_till_done()


async def test_entities_that_appear_during_the_wait_are_not_reported(hass, caplog):
    hass.set_state(CoreState.starting)
    entry = zone_entry(hass, "a", window_sensors=[WIN], outdoor_temp_sensor=OUTDOOR)
    await setup_entry(hass, entry)                          # nothing but the room sensor exists yet
    (trv,) = await add_trvs(hass, "trv_a")
    await _started(hass)
    await advance(hass, WAIT / 2)
    hass.states.async_set(WIN, "off")
    hass.states.async_set(OUTDOOR, "5.0", _attrs())
    await advance(hass, WAIT + 1)
    assert _missing(caplog) == []
    await _unload_all(hass, trv)


async def test_a_missing_entity_is_reported_once_for_all_zones(hass, caplog):
    trvs = await add_trvs(hass, "trv_a", "trv_b")
    hass.set_state(CoreState.starting)
    entries = [zone_entry(hass, z, outdoor_temp_sensor=OUTDOOR) for z in ("a", "b")]
    for entry in entries:
        await setup_entry(hass, entry)
    await advance(hass, WAIT + 1)                           # a slow start does not use up the wait
    await _started(hass)
    await advance(hass, WAIT / 2)
    assert _missing(caplog) == []
    await advance(hass, WAIT + 1)
    (message,) = _missing(caplog)
    assert OUTDOOR in message and "'a', 'b'" in message
    await advance(hass, 10 * WAIT)
    assert len(_missing(caplog)) == 1
    await _unload_all(hass, *trvs)


async def test_a_reload_reports_a_missing_entity_again(hass, caplog):
    trvs = await add_trvs(hass, "trv_a", "trv_b")
    entries = [zone_entry(hass, z, outdoor_temp_sensor=OUTDOOR) for z in ("a", "b")]
    for entry in entries:
        await setup_entry(hass, entry)
    await advance(hass, WAIT + 1)
    assert len(_missing(caplog)) == 1
    caplog.clear()
    assert await hass.config_entries.async_reload(entries[1].entry_id)
    await hass.async_block_till_done()
    await advance(hass, WAIT + 1)
    (message,) = _missing(caplog)
    assert OUTDOOR in message and "'b'" in message and "'a'" not in message
    await _unload_all(hass, *trvs)


async def test_unload_during_the_wait_leaves_no_timer_and_no_report(hass, caplog):
    trvs = await add_trvs(hass, "trv_a", "trv_b")
    entries = [zone_entry(hass, "a", window_sensors=[WIN]),
               zone_entry(hass, "b", outdoor_temp_sensor=OUTDOOR)]
    for entry in entries:
        await setup_entry(hass, entry)
    assert _open_checks(hass) == 1
    assert await hass.config_entries.async_unload(entries[0].entry_id)
    assert _open_checks(hass) == 1                          # still needed for the other zone
    await advance(hass, WAIT + 1)
    (message,) = _missing(caplog)
    assert OUTDOOR in message
    caplog.clear()
    assert await hass.config_entries.async_reload(entries[1].entry_id)
    await hass.async_block_till_done()
    assert _open_checks(hass) == 1
    assert await hass.config_entries.async_unload(entries[1].entry_id)
    assert _open_checks(hass) == 0
    await advance(hass, WAIT + 1)
    assert _missing(caplog) == []
    await _unload_all(hass, *trvs)


async def test_unload_before_home_assistant_has_started_reports_nothing(hass, caplog):
    (trv,) = await add_trvs(hass, "trv_a")
    hass.set_state(CoreState.starting)
    entry = zone_entry(hass, "a", outdoor_temp_sensor=OUTDOOR)
    await setup_entry(hass, entry)
    assert await hass.config_entries.async_unload(entry.entry_id)
    await _started(hass)
    assert _open_checks(hass) == 0
    await advance(hass, WAIT + 1)
    assert _missing(caplog) == []
    await _unload_all(hass, trv)
