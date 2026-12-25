"""A thermal plant behind the real production path (Docker only).

A simulated room (heater power vs. loss) is driven by three device types through the real coordinator,
real config entry and real HA services: a setpoint-regulated thermostat, a direct-valve thermostat and a
thermostat that regulates on an external temperature input. The printed ``PLANT`` lines show the result.
Commanded setpoints are what Home Assistant knows, the plant temperature is the simulated physical
consequence.

Sensor trust: a valid room reading is trusted however long it stays unchanged. A reading that
freezes at a plausible value is therefore NOT detected; the frozen-sensor tests below record that exposure
as a documented limitation. An unavailable reading is still set aside at once (thermostat fallback).
"""
from __future__ import annotations

from datetime import timedelta

import pytest
from pytest_homeassistant_custom_component.common import async_fire_time_changed

from custom_components.thermosmart.const import DOMAIN
from tests.helpers_real_ha import (
    add_trvs, call, coordinator_of, entity_id, set_sensor, setup_entry, zone_entry,
)

ATTRS = {"unit_of_measurement": "°C", "device_class": "temperature"}
TARGET = 21.0
POWER, LOSS, OUTSIDE, BIAS = 4.0, 0.15, 10.0, 3.0   # K/h at full heat, 1/h, degC, TRV reads room+3


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations, monkeypatch):
    # The valve-bump pause is a real asyncio sleep; the frozen test clock would never end it.
    monkeypatch.setattr("custom_components.thermosmart.trv_control.TPI_VALVE_BUMP_DELAY", 0)
    yield


class Plant:
    def __init__(self, t=17.0):
        self.t, self.peak, self.writes = t, t, []

    def step(self, frac, minutes=5):
        self.t += (POWER * frac - LOSS * (self.t - OUTSIDE)) * minutes / 60
        self.peak = max(self.peak, self.t)


async def _services(hass):
    notes = []

    async def note(call_):
        notes.append(call_.service)

    async def set_value(call_):
        hass.states.async_set(call_.data["entity_id"], str(call_.data["value"]),
                              dict(hass.states.get(call_.data["entity_id"]).attributes))

    async def select_option(call_):
        hass.states.async_set(call_.data["entity_id"], call_.data["option"],
                              dict(hass.states.get(call_.data["entity_id"]).attributes))

    hass.services.async_register("persistent_notification", "create", note)
    hass.services.async_register("persistent_notification", "dismiss", note)

    def register_device_services():
        # After the zone setup: ThermoSmart's own number/select platforms register real services.
        hass.services.async_register("number", "set_value", set_value)
        hass.services.async_register("select", "select_option", select_option)

    return notes, register_device_services


async def _setup(hass, kind, **cfg):
    notes, register_device_services = await _services(hass)
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a", comfort_temp=TARGET, night_temp=TARGET, schedule_enabled=False, **cfg)
    await setup_entry(hass, entry)
    register_device_services()
    await call(hass, "switch", "turn_on", entity_id(hass, "switch", f"{entry.entry_id}_active_control"))
    c = coordinator_of(hass, entry)
    c.set_mode("comfort")
    if kind == "valve":
        hass.states.async_set("number.valve_position_a", "0", {"min": 0, "max": 100})
        c._auto_valve_map = {"climate.trv_a": "number.valve_position_a"}
    if kind == "external":
        hass.states.async_set("number.ext_a", "17.0", {"min": 0, "max": 99.9, "unit_of_measurement": "°C"})
        hass.states.async_set("select.src_a", "external", {"options": ["internal", "external"]})
        c._auto_ext_temp_map = {"climate.trv_a": "number.ext_a"}
        c._auto_temp_source_map = {"climate.trv_a": "select.src_a"}
        if cfg.get("manage_temp_source"):
            c._temp_source_owned = {"select.src_a": "external"}
    return trv, entry, c, notes


def _fraction(hass, kind, trv, plant):
    reading = plant.t + BIAS
    if kind == "valve":
        return float(hass.states.get("number.valve_position_a").state) / 100
    if kind == "external":
        src = hass.states.get("select.src_a").state
        reading = float(hass.states.get("number.ext_a").state) if src == "external" else reading
    return max(0.0, min(1.0, (trv._attr_target_temperature - reading) / 1.5))


async def _simulate(hass, freezer, kind, *, hours, silent_from=0, healthy=False, trv, c, plant,
                    active_off_at=None, on_step=None):
    """silent_from = minute at which the room sensor freezes (0 = frozen from the start)."""
    log = {"set": [], "peak": plant.t}
    for minute in range(5, hours * 60 + 1, 5):
        plant.step(_fraction(hass, kind, trv, plant))
        trv._attr_current_temperature = round(plant.t + BIAS, 1)
        trv.async_write_ha_state()
        freezer.tick(timedelta(minutes=5))
        async_fire_time_changed(hass)
        if healthy or minute <= silent_from:
            set_sensor(hass, "temp_a", round(plant.t, 1))
        if on_step:
            await on_step(minute)
        await c.async_refresh()
        await hass.async_block_till_done()
        log["set"].append(trv._attr_target_temperature)
    log["peak"] = plant.peak
    return log


async def _unload(hass):
    from homeassistant.config_entries import ConfigEntryState
    for e in hass.config_entries.async_entries(DOMAIN):
        if e.state is ConfigEntryState.LOADED:
            assert await hass.config_entries.async_unload(e.entry_id)
    await hass.async_block_till_done()


@pytest.mark.parametrize("kind", ["setpoint", "valve"])
async def test_frozen_reading_overheats_the_plant_documented_limitation(hass, freezer, kind):
    """Documented limitation: a reading frozen at the cold 17 degC is trusted for 12 h on the plant.

    ThermoSmart keeps demanding heat and raises no notification. This is the accepted exposure of the
    sensor-trust design (README, "stops reporting" FAQ); the assertion pins it so a change is noticed.
    """
    plant = Plant()
    trv, entry, c, notes = await _setup(hass, kind)
    set_sensor(hass, "temp_a", 17.0)
    await c.async_refresh()
    await hass.async_block_till_done()
    log = await _simulate(hass, freezer, kind, hours=12, trv=trv, c=c, plant=plant)
    print(f"PLANT {kind} frozen12h peak/final/setpoint = {round(plant.peak, 2)}/{round(plant.t, 2)}/{log['set'][-1]}")
    assert c.data["zone"]["room_reference_state"] == "fresh"
    assert "create" not in notes, "no speculative failure notification"
    assert plant.peak > TARGET + 3.0, "known frozen-sensor exposure; update the docs if it changes"
    await _unload(hass)


@pytest.mark.parametrize("kind", ["setpoint", "valve"])
async def test_unavailable_reference_falls_back_on_the_plant(hass, freezer, kind):
    """The explicit failure path: an unavailable room sensor is set aside at once, the zone regulates on
    the thermostat's own reading and the plant does not run away."""
    plant = Plant()
    trv, entry, c, notes = await _setup(hass, kind)
    hass.states.async_set("sensor.temp_a", "unavailable", ATTRS)
    await c.async_refresh()
    await hass.async_block_till_done()
    log = await _simulate(hass, freezer, kind, hours=12, trv=trv, c=c, plant=plant)
    print(f"PLANT {kind} unavailable12h peak/final/setpoint = {round(plant.peak, 2)}/{round(plant.t, 2)}/{log['set'][-1]}")
    assert c.data["zone"]["room_reference_state"] == "unavailable"
    assert plant.peak <= TARGET + 3.0
    await _unload(hass)


@pytest.mark.parametrize("kind", ["setpoint", "valve"])
async def test_healthy_control_on_the_plant(hass, freezer, kind):
    plant = Plant()
    trv, entry, c, notes = await _setup(hass, kind)
    set_sensor(hass, "temp_a", 17.0)
    await c.async_refresh()
    await hass.async_block_till_done()
    log = await _simulate(hass, freezer, kind, hours=12, healthy=True, trv=trv, c=c, plant=plant)
    print(f"PLANT {kind} healthy12h peak/final = {round(plant.peak, 2)}/{round(plant.t, 2)}")
    assert plant.peak <= TARGET + 3.0
    await _unload(hass)


@pytest.mark.parametrize("managed", [False, True])
async def test_external_source_after_the_reference_goes_silent(hass, freezer, managed):
    """A frozen room reading on an external-input thermostat: the value is trusted and kept supplied."""
    plant = Plant()
    trv, entry, c, notes = await _setup(hass, "external", manage_temp_source=managed)
    set_sensor(hass, "temp_a", 17.0)
    await c.async_refresh()
    await hass.async_block_till_done()
    log = await _simulate(hass, freezer, "external", hours=12, silent_from=0, trv=trv, c=c, plant=plant)
    src = hass.states.get("select.src_a").state
    ext = hass.states.get("number.ext_a").state
    print(f"PLANT external managed={managed} peak={round(plant.peak, 2)} final={round(plant.t, 2)} "
          f"commanded_setpoint={log['set'][-1]} source={src} frozen_input={ext}")
    # Documented limitation: a frozen plausible reading is not a sensor failure, so the source stays
    # external (managed or not) and the device regulates on the frozen value.
    assert src == "external"
    assert float(ext) < TARGET, "the device keeps receiving the frozen cold value"
    assert plant.peak > TARGET + 3.0, "known frozen-sensor exposure; update the docs if it changes"
    await _unload(hass)


async def test_active_control_off_and_on_with_a_frozen_reading(hass, freezer):
    """Active Control off after 30 min with a frozen reading, then back on.

    Off hands the device back at the zone target instead of leaving the elevated setpoint; back on, the
    frozen value is trusted again."""
    plant = Plant()
    trv, entry, c, notes = await _setup(hass, "setpoint")
    set_sensor(hass, "temp_a", 17.0)
    await c.async_refresh()
    await hass.async_block_till_done()
    sw = entity_id(hass, "switch", f"{entry.entry_id}_active_control")

    async def off(minute):
        if minute == 30:
            await call(hass, "switch", "turn_off", sw)

    log = await _simulate(hass, freezer, "setpoint", hours=6, silent_from=0, trv=trv, c=c, plant=plant,
                          on_step=off)
    print(f"PLANT active_control_off_at_30min setpoint_after_6h={log['set'][-1]} peak={round(plant.peak, 2)}")
    await call(hass, "switch", "turn_on", sw)
    await c.async_refresh()
    await hass.async_block_till_done()
    print(f"PLANT active_control_back_on setpoint={trv._attr_target_temperature}")
    assert log["set"][-1] == TARGET, "Active Control off hands the device back at the zone target"
    assert plant.peak <= TARGET + 3.0
    assert trv._attr_target_temperature == 28.0, "documented limitation: the frozen reading is still trusted"
    await _unload(hass)
