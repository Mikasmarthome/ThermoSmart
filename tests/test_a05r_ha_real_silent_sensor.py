"""A05-01/A05-02 on a real Home Assistant core (Docker only): a room sensor that stays available
with its last value but stops reporting must not hold a TRV at an elevated setpoint, calibrate it or
train Learning, while sensors that do report (also an unchanged value) must never be mistaken for dead.
"""
from __future__ import annotations

from datetime import timedelta

import pytest
from pytest_homeassistant_custom_component.common import async_fire_time_changed

from custom_components.thermosmart.const import ROOM_SENSOR_MAX_REPORT_AGE_SECONDS
from tests.helpers_pbh2_ha import (
    add_trvs, call, coordinator_of, entity_id, set_sensor, setup_entry, zone_entry,
)
from tests.test_pbh2_ha_real_lifecycle import _unload_all

LIMIT = ROOM_SENSOR_MAX_REPORT_AGE_SECONDS
ATTRS = {"unit_of_measurement": "°C", "device_class": "temperature"}


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations):
    yield


def _record(hass):
    created, dismissed = [], []

    async def create(call):
        created.append(dict(call.data))

    async def dismiss(call):
        dismissed.append(dict(call.data))

    hass.services.async_register("persistent_notification", "create", create)
    hass.services.async_register("persistent_notification", "dismiss", dismiss)
    return created, dismissed


async def _zone(hass, sensors=None, **cfg):
    (trv,) = await add_trvs(hass, "trv_a")
    trv._attr_current_temperature = 24.0            # the thermostat's own, radiator-biased reading
    trv.async_write_ha_state()
    entry = zone_entry(hass, "a", comfort_temp=21.0, night_temp=21.0, schedule_enabled=False, **cfg)
    if sensors:
        hass.config_entries.async_update_entry(entry, data={**entry.data, "temp_sensors": sensors})
    await setup_entry(hass, entry)
    set_sensor(hass, "temp_a", 19.0)
    # No asyncio.sleep-based settling here: the frozen clock never lets a sleep end.
    await call(hass, "switch", "turn_on", entity_id(hass, "switch", f"{entry.entry_id}_active_control"))
    c = coordinator_of(hass, entry)
    c.set_mode("comfort")
    await c.async_refresh()
    await hass.async_block_till_done()
    return trv, entry, c


async def _run(hass, freezer, c, minutes, step=5, report=None):
    """Advance time in steps; ``report(minute)`` may refresh sensors before each cycle."""
    for minute in range(step, minutes + 1, step):
        freezer.tick(timedelta(minutes=step))
        async_fire_time_changed(hass)
        if report is not None:
            report(minute)
        await c.async_refresh()
        await hass.async_block_till_done()


async def test_silent_sensor_stops_driving_the_setpoint_and_notifies_once(hass, freezer):
    created, dismissed = _record(hass)
    trv, entry, c = await _zone(hass)
    assert trv._attr_target_temperature == 28.0, "precondition: a cold room is heated hard"
    await _run(hass, freezer, c, 110)
    assert trv._attr_target_temperature == 28.0, "a sensor silent for under the limit is still trusted"
    assert created == []
    await _run(hass, freezer, c, 12 * 60)
    zone = c.data["zone"]
    assert zone["room_reference_state"] == "stale"
    assert zone["room_reference_available"] is False and zone["room_reference_degraded"] is True
    assert trv._attr_target_temperature == 21.0, "the stale 19 degC no longer sustains 28 degC"
    assert len(created) == 1, "one notification per episode, not one per cycle"
    assert dismissed == []
    # The sensor reports again: trusted again, notification dismissed once.
    set_sensor(hass, "temp_a", 19.0)
    await c.async_refresh()
    await hass.async_block_till_done()
    assert c.data["zone"]["room_reference_state"] == "fresh"
    assert len(dismissed) == 1 and len(created) == 1
    await _unload_all(hass, trv)


async def test_repeated_identical_reports_are_not_a_silent_sensor(hass, freezer):
    created, _ = _record(hass)
    trv, entry, c = await _zone(hass)

    def repeat(minute):
        if minute % 30 == 0:
            hass.states.async_set("sensor.temp_a", "19.0", ATTRS)   # same value: only last_reported moves

    await _run(hass, freezer, c, 8 * 60, report=repeat)
    assert c.data["zone"]["room_reference_state"] == "fresh"
    assert trv._attr_target_temperature == 28.0
    assert created == []
    await _unload_all(hass, trv)


async def test_slow_but_regular_reporter_stays_trusted(hass, freezer):
    created, _ = _record(hass)
    trv, entry, c = await _zone(hass)

    def slow(minute):
        if minute % 100 == 0:                     # every 100 min, inside the limit
            hass.states.async_set("sensor.temp_a", "19.0", ATTRS)

    await _run(hass, freezer, c, 10 * 60, report=slow)
    assert c.data["zone"]["room_reference_state"] == "fresh"
    assert created == []
    await _unload_all(hass, trv)


async def test_one_silent_sensor_of_two_does_not_hide_the_working_one(hass, freezer):
    created, _ = _record(hass)
    set_sensor(hass, "temp_b", 19.0)
    trv, entry, c = await _zone(hass, sensors=["sensor.temp_a", "sensor.temp_b"])

    def b_reports(minute):
        hass.states.async_set("sensor.temp_b", "22.5", ATTRS)        # b keeps reporting, a is silent

    await _run(hass, freezer, c, 4 * 60, report=b_reports)
    zone = c.data["zone"]
    assert zone["room_reference_state"] == "fresh" and zone["room_sensors_stale"] == 1
    assert zone["current_temp"] == pytest.approx(22.5, abs=0.3), "only the reporting sensor counts"
    assert created == [], "a working reference needs no warning"
    await _unload_all(hass, trv)


async def test_unavailable_sensor_is_not_reported_as_silent(hass, freezer):
    created, _ = _record(hass)
    trv, entry, c = await _zone(hass)
    hass.states.async_set("sensor.temp_a", "unavailable", ATTRS)
    await _run(hass, freezer, c, 4 * 60)
    assert c.data["zone"]["room_reference_state"] == "unavailable"
    assert trv._attr_target_temperature == 21.0
    assert created == []
    await _unload_all(hass, trv)


async def test_reload_while_stale_does_not_trust_the_old_value_again(hass, freezer):
    created, _ = _record(hass)
    trv, entry, c = await _zone(hass)
    await _run(hass, freezer, c, 3 * 60)
    assert c.data["zone"]["room_reference_state"] == "stale"
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    c2 = coordinator_of(hass, entry)
    await c2.async_refresh()
    await hass.async_block_till_done()
    assert c2.data["zone"]["room_reference_state"] == "stale"
    assert c2.data["zone"]["room_reference_available"] is False
    await _unload_all(hass, trv)


async def test_no_calibration_write_and_no_learning_input_from_a_silent_sensor(hass, freezer):
    """Device without a source selector (A05-02): calibration and Learning gate on the report age."""
    _record(hass)
    writes = []

    async def set_value(call):
        writes.append(dict(call.data))

    hass.services.async_register("number", "set_value", set_value)
    hass.states.async_set("number.cal_a", "0.0", {"min": -5.0, "max": 5.0, "step": 0.5})
    trv, entry, c = await _zone(hass)
    c._auto_calibration_map = {"climate.trv_a": "number.cal_a"}
    await _run(hass, freezer, c, 3 * 60)
    assert c.data["zone"]["room_reference_state"] == "stale"
    writes.clear()
    await _run(hass, freezer, c, 3 * 60)
    assert writes == [], "no offset is derived from a reference nobody refreshes"
    from custom_components.thermosmart.learning.runtime.ha_integration import (
        build_runtime_cycle_input,
    )
    inp = build_runtime_cycle_input("z", c.data["zone"], ts_iso="2026-01-01T00:00:00+00:00")
    assert inp.indoor_temp.quality.value == "unavailable"
    assert inp.fast_indoor_temp.quality.value == "unavailable"
    await _unload_all(hass, trv)


async def test_learning_observation_is_disturbed_while_the_reference_is_silent_on_its_own(hass, freezer):
    """The Learning guard stands on the report-age state itself (A05-13, mutant M04): even if the
    room-reference flag claimed a usable reference, a silent one must disturb the pre-heat observation."""
    _record(hass)
    trv, entry, c = await _zone(hass)
    shadow = c._learning_shadow
    assert shadow is not None, "precondition: the zone has a Learning runtime"
    seen = []
    original = shadow.observe_preheat_timing_safe

    def spy(**kwargs):
        seen.append((c._room_reference_state, kwargs.get("disturbed")))
        return original(**kwargs)

    shadow.observe_preheat_timing_safe = spy
    compute = c._compute_recommendation

    async def claims_a_reference(*args, **kwargs):
        rec = await compute(*args, **kwargs)
        rec["room_reference_available"] = True      # as if another path still vouched for the value
        return rec

    c._compute_recommendation = claims_a_reference

    def reports(minute):
        hass.states.async_set("sensor.temp_a", "19.0", ATTRS)

    await _run(hass, freezer, c, 30, report=reports)
    healthy = [d for state, d in seen if state == "fresh"]
    assert healthy and not any(healthy), "a reporting sensor does not disturb the observation"
    seen.clear()
    await _run(hass, freezer, c, 4 * 60)
    silent = [d for state, d in seen if state == "stale"]
    assert silent and all(silent), "a silent reference disturbs the observation"
    await _unload_all(hass, trv)


async def test_open_window_still_wins_while_the_reference_goes_silent(hass, freezer):
    _record(hass)
    hass.states.async_set("binary_sensor.win", "off")
    trv, entry, c = await _zone(hass, window_sensors=["binary_sensor.win"], window_open_delay=0,
                                window_close_delay=0)
    hass.states.async_set("binary_sensor.win", "on")
    await _run(hass, freezer, c, 20)
    assert c.data["zone"]["window_open"] is True
    window_setpoint = trv._attr_target_temperature
    assert window_setpoint < 21.0
    await _run(hass, freezer, c, 4 * 60)
    # No heating target while the window is open: report silence is expected, nothing is suspected.
    assert c.data["zone"]["room_reference_state"] == "fresh"
    assert trv._attr_target_temperature == window_setpoint, "an open window is not overridden by the fallback"
    # Window closes: elevated demand resumes on the silent 19 degC; 2 h later it is suspected and
    # the hard heating it sustained is withdrawn.
    hass.states.async_set("binary_sensor.win", "off")
    await _run(hass, freezer, c, LIMIT // 60 + 15)
    assert c.data["zone"]["room_reference_state"] == "stale"
    assert trv._attr_target_temperature == 21.0
    await _unload_all(hass, trv)


async def test_summer_mode_still_wins_while_the_reference_goes_silent(hass, freezer):
    _record(hass)
    trv, entry, c = await _zone(hass)
    c.set_summer_override(True)
    await _run(hass, freezer, c, 20)
    assert c.data["zone"]["is_summer"] is True
    summer_setpoint = trv._attr_target_temperature
    assert summer_setpoint < 21.0
    await _run(hass, freezer, c, 4 * 60)
    # Summer suppresses heating: a flat reading is no heating demand, so it is not suspected
    # (Audit 06 D1 correction), and summer keeps the setpoint.
    assert c.data["zone"]["room_reference_state"] == "fresh"
    assert trv._attr_target_temperature == summer_setpoint
    await _unload_all(hass, trv)


async def _steady_zone(hass, comfort, room):
    (trv,) = await add_trvs(hass, "trv_s")
    trv._attr_current_temperature = room + 1.5
    trv.async_write_ha_state()
    entry = zone_entry(hass, "s", comfort_temp=comfort, night_temp=comfort, schedule_enabled=False)
    await setup_entry(hass, entry)
    set_sensor(hass, "temp_s", room)
    await call(hass, "switch", "turn_on", entity_id(hass, "switch", f"{entry.entry_id}_active_control"))
    c = coordinator_of(hass, entry)
    c.set_mode("comfort")
    await c.async_refresh()
    await hass.async_block_till_done()
    return trv, entry, c


@pytest.mark.parametrize("comfort, room", [(21.0, 21.0), (18.0, 19.5)])
async def test_steady_change_only_sensor_is_trusted_for_24h(hass, freezer, comfort, room):
    """Owner report (v1.3.4 / beta 80b5873): a healthy Zigbee2MQTT/ZHA sensor at a steady
    temperature writes no new state, so last_reported does not move. Holding at (or above) the
    target is no evidence of a failure: no suspicion, no notification, the sensor keeps driving
    the zone and keeps being supplied to devices for 24 h."""
    created, _ = _record(hass)
    trv, entry, c = await _steady_zone(hass, comfort, room)
    await _run(hass, freezer, c, 24 * 60)            # no state write at all: the value never changes
    zone = c.data["zone"]
    assert zone["room_reference_state"] == "fresh"
    assert zone["room_reference_available"] is True
    assert zone["current_temp"] == pytest.approx(room, abs=0.05)
    assert c._room_sensors_fresh(c.zone_cfg) is True, "external supply is not withdrawn"
    assert created == [], "a steady room is not a silent sensor"
    await _unload_all(hass, trv)
