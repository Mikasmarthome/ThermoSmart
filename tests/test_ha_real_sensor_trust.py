"""Room sensor trust on a real Home Assistant core (Docker only).

Owner decision 2026-12-11: a valid, plausible reading is trusted however long it stays unchanged;
nothing is inferred from report age, heating demand or expected cooling. An explicitly unusable
sensor (unavailable, unknown, invalid) is not used: the zone regulates on the thermostat's own
temperature, calibration and Learning pause, and the device supply stops until it is usable again.
DOCUMENTED LIMITATION: a sensor frozen at a plausible value is not detected; see
test_frozen_reading_keeps_driving_the_zone_documented_limitation.
"""
from __future__ import annotations

from datetime import timedelta

import pytest
from pytest_homeassistant_custom_component.common import async_fire_time_changed

from tests.helpers_real_ha import (
    add_trvs, call, coordinator_of, entity_id, set_sensor, setup_entry, zone_entry,
)
from tests.test_ha_real_command_lifecycle import _unload_all

ATTRS = {"unit_of_measurement": "°C", "device_class": "temperature"}


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations, freezer):
    """Every test starts on a Wednesday, whenever the suite runs. The longest one simulates 24 h, so
    none reaches the valve maintenance (Sunday 03:00): its pause is an asyncio.sleep, which never
    ends between two steps of the frozen clock, and async_block_till_done would wait for it forever."""
    freezer.move_to("2026-01-07 20:00:00+00:00")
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


async def test_frozen_reading_keeps_driving_the_zone_documented_limitation(hass, freezer):
    created, dismissed = _record(hass)
    trv, entry, c = await _zone(hass)
    assert trv._attr_target_temperature == 28.0, "precondition: a cold room is heated hard"
    await _run(hass, freezer, c, 12 * 60)            # no report at all for 12 h
    zone = c.data["zone"]
    assert zone["room_reference_state"] == "fresh"
    assert zone["room_reference_available"] is True
    assert trv._attr_target_temperature == 28.0, "the unchanged 19 degC is trusted (limitation)"
    assert created == [] and dismissed == []
    await _unload_all(hass, trv)


async def test_repeated_identical_reports_are_trusted(hass, freezer):
    created, _ = _record(hass)
    trv, entry, c = await _zone(hass)

    def repeat(minute):
        if minute % 30 == 0:
            hass.states.async_set("sensor.temp_a", "19.0", ATTRS)

    await _run(hass, freezer, c, 8 * 60, report=repeat)
    assert c.data["zone"]["room_reference_state"] == "fresh"
    assert trv._attr_target_temperature == 28.0
    assert created == []
    await _unload_all(hass, trv)


async def test_slow_reporter_stays_trusted(hass, freezer):
    created, _ = _record(hass)
    trv, entry, c = await _zone(hass)

    def slow(minute):
        if minute % 180 == 0:                     # every 3 h
            hass.states.async_set("sensor.temp_a", "19.0", ATTRS)

    await _run(hass, freezer, c, 10 * 60, report=slow)
    assert c.data["zone"]["room_reference_state"] == "fresh"
    assert created == []
    await _unload_all(hass, trv)


async def test_two_sensors_quiet_and_reporting_are_both_used(hass, freezer):
    created, _ = _record(hass)
    set_sensor(hass, "temp_b", 19.0)
    trv, entry, c = await _zone(hass, sensors=["sensor.temp_a", "sensor.temp_b"])

    def b_reports(minute):
        hass.states.async_set("sensor.temp_b", "21.0", ATTRS)

    await _run(hass, freezer, c, 4 * 60, report=b_reports)
    zone = c.data["zone"]
    assert zone["room_reference_state"] == "fresh"
    assert zone["current_temp"] == pytest.approx(20.0, abs=0.3), "the quiet sensor still counts"
    assert created == []
    await _unload_all(hass, trv)


async def test_unavailable_sensor_falls_back_at_once_and_recovers(hass, freezer):
    created, _ = _record(hass)
    trv, entry, c = await _zone(hass)
    hass.states.async_set("sensor.temp_a", "unavailable", ATTRS)
    await _run(hass, freezer, c, 5)
    assert c.data["zone"]["room_reference_state"] == "unavailable"
    assert c.data["zone"]["room_reference_available"] is False
    assert trv._attr_target_temperature == 21.0, "no hard heating on the thermostat's own 24 degC"
    await _run(hass, freezer, c, 4 * 60)
    assert c.data["zone"]["room_reference_state"] == "unavailable"
    set_sensor(hass, "temp_a", 19.0)
    await _run(hass, freezer, c, 5)
    assert c.data["zone"]["room_reference_state"] == "fresh"
    assert trv._attr_target_temperature == 28.0
    assert created == []
    await _unload_all(hass, trv)


@pytest.mark.parametrize("value", ["unknown", "not_a_number", "127.0"])
async def test_invalid_reading_is_not_used(hass, freezer, value):
    _record(hass)
    trv, entry, c = await _zone(hass)
    hass.states.async_set("sensor.temp_a", value, ATTRS)
    await _run(hass, freezer, c, 10)
    assert c.data["zone"]["room_reference_available"] is False
    assert trv._attr_target_temperature == 21.0
    await _unload_all(hass, trv)


async def test_reload_with_a_steady_sensor_keeps_trusting_it(hass, freezer):
    _record(hass)
    trv, entry, c = await _zone(hass)
    await _run(hass, freezer, c, 3 * 60)
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    c2 = coordinator_of(hass, entry)
    await c2.async_refresh()
    await hass.async_block_till_done()
    assert c2.data["zone"]["room_reference_state"] == "fresh"
    assert c2.data["zone"]["room_reference_available"] is True
    await _unload_all(hass, trv)


async def test_no_calibration_write_and_no_learning_input_from_an_unavailable_sensor(hass, freezer):
    """Device without a source selector: calibration and Learning gate on a usable reading."""
    _record(hass)
    writes = []

    async def set_value(call):
        writes.append(dict(call.data))

    hass.services.async_register("number", "set_value", set_value)
    hass.states.async_set("number.cal_a", "0.0", {"min": -5.0, "max": 5.0, "step": 0.5})
    trv, entry, c = await _zone(hass)
    c._auto_calibration_map = {"climate.trv_a": "number.cal_a"}
    await _run(hass, freezer, c, 3 * 60)
    assert c.data["zone"]["room_reference_state"] == "fresh", "a steady sensor stays trusted"
    hass.states.async_set("sensor.temp_a", "unavailable", ATTRS)
    await _run(hass, freezer, c, 5)
    writes.clear()
    await _run(hass, freezer, c, 3 * 60)
    assert writes == [], "no offset is derived from the thermostat's own reading"
    from custom_components.thermosmart.learning.runtime.ha_integration import (
        build_runtime_cycle_input,
    )
    inp = build_runtime_cycle_input("z", c.data["zone"], ts_iso="2026-01-01T00:00:00+00:00")
    assert inp.indoor_temp.quality.value == "unavailable"
    assert inp.fast_indoor_temp.quality.value == "unavailable"
    await _unload_all(hass, trv)


async def test_learning_observation_is_disturbed_only_by_an_unusable_reference(hass, freezer):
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
    await _run(hass, freezer, c, 4 * 60)                 # steady, no report at all
    quiet = [d for state, d in seen if state == "fresh"]
    assert quiet and not any(quiet), "a steady, quiet sensor does not disturb the observation"
    seen.clear()
    hass.states.async_set("sensor.temp_a", "unavailable", ATTRS)
    await _run(hass, freezer, c, 30)
    gone = [d for state, d in seen if state == "unavailable"]
    assert gone and all(gone), "an unavailable reference disturbs the observation"
    await _unload_all(hass, trv)


async def test_observation_mode_sends_nothing_while_the_reference_is_unavailable(hass, freezer):
    _record(hass)
    trv, entry, c = await _zone(hass)
    await call(hass, "switch", "turn_off", entity_id(hass, "switch", f"{entry.entry_id}_active_control"))
    await hass.async_block_till_done()
    trv.calls.clear()
    hass.states.async_set("sensor.temp_a", "unavailable", ATTRS)
    await _run(hass, freezer, c, 4 * 60)
    assert c.data["zone"]["room_reference_state"] == "unavailable"
    assert trv.calls == [], "Observation Mode never writes to a device"
    await _unload_all(hass, trv)


async def test_open_window_wins_and_heating_resumes_on_the_sensor(hass, freezer):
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
    assert trv._attr_target_temperature == window_setpoint
    hass.states.async_set("binary_sensor.win", "off")
    await _run(hass, freezer, c, 3 * 60)
    assert c.data["zone"]["window_open"] is False
    assert c.data["zone"]["room_reference_state"] == "fresh"
    assert trv._attr_target_temperature == 28.0
    await _unload_all(hass, trv)


async def test_summer_mode_wins_with_a_steady_reference(hass, freezer):
    _record(hass)
    trv, entry, c = await _zone(hass)
    c.set_summer_override(True)
    await _run(hass, freezer, c, 20)
    summer_setpoint = trv._attr_target_temperature
    assert summer_setpoint < 21.0
    await _run(hass, freezer, c, 4 * 60)
    assert c.data["zone"]["room_reference_state"] == "fresh"
    assert trv._attr_target_temperature == summer_setpoint
    await _unload_all(hass, trv)


async def test_frost_protection_floor_is_kept_while_the_reference_is_unavailable(hass, freezer):
    _record(hass)
    trv, entry, c = await _zone(hass)
    hass.states.async_set("sensor.temp_a", "unavailable", ATTRS)
    await _run(hass, freezer, c, 4 * 60)
    assert c.data["zone"]["room_reference_state"] == "unavailable"
    assert trv._attr_target_temperature >= 5.0, "never below the frost floor"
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
    """Owner report (v1.3.4 / beta d82303f): a healthy Zigbee2MQTT/ZHA sensor at a steady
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


@pytest.mark.parametrize("own_reading", [False, True], ids=["room_sensor", "own_whole_degrees"])
@pytest.mark.parametrize("every", [1, 2, 3, 4, 5, 7])
async def test_a_thermostat_that_rounds_down_does_not_look_like_an_open_window(
        hass, freezer, own_reading, every):
    """The device keeps 21 of a commanded 21.5, so each of its reports starts an extra cycle. The
    warm room cools by 1.8 °C/h, far from an open window. Only Home Assistant's timer and the reports
    (every ``every`` half minutes) start the cycles here."""
    trv, entry, c = await _zone(hass)
    if own_reading:
        hass.config_entries.async_update_entry(entry, data={**entry.data, "temp_sensors": []})
        await hass.async_block_till_done()
        c = coordinator_of(hass, entry)
    c.set_override(21.5)

    async def rounds_down(**kwargs):
        trv.calls.append(kwargs["temperature"])
        trv._attr_target_temperature = float(int(kwargs["temperature"]))
        trv.async_write_ha_state()

    trv.async_set_temperature = rounds_down
    started, seen = [], []
    note = c.note_cycle_trigger
    c.note_cycle_trigger = lambda trigger: started.append(trigger) or note(trigger)
    for half_minute in range(2 * 110):
        freezer.tick(timedelta(seconds=30))
        room = 25.9 - 0.015 * half_minute
        if not own_reading:
            set_sensor(hass, "temp_a", round(room, 1))
        if half_minute % every == 0:
            trv._attr_current_temperature = float(int(room)) if own_reading else round(room + 1, 1)
            trv._attr_extra_state_attributes = {"report": half_minute}
            trv.async_write_ha_state()
        async_fire_time_changed(hass)
        await hass.async_block_till_done()
        seen.append(c._slope_window_active)
    assert trv._attr_target_temperature == 21.0 and 21.5 in trv.calls
    assert started.count("thermostat") >= 2, "precondition: the reports start cycles"
    assert not any(seen) and 5.0 not in trv.calls
    await _unload_all(hass, trv)
