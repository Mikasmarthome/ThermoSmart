"""A05-11: a zone that is removed or disabled hands a temperature source it supplies back to the device.

Rule (the one of the Active Control handover): the user declared that ThermoSmart manages the source, the
device is on its external source, the reading on it demonstrably is ThermoSmart's, and the device has a
documented source selection. A source someone else supplies is never touched. Success is only the device's
own report of the source; an incomplete outcome is reported, never treated as complete. In-memory devices.
"""
from __future__ import annotations

import asyncio

import pytest

from custom_components.thermosmart import handover as ho
from custom_components.thermosmart.const import CONF_MANAGE_TEMP_SOURCE
from tests.test_al6r_sensor_outage import KINDS, build, settle
from tests.test_pbh5_device_compatibility import NUM, SEL, world  # noqa: F401

KIND = KINDS[0]                                   # SONOFF TRVZB, Zigbee2MQTT select
OWN, EXTERNAL = "local_temperature", "remote_temperature"


async def supplied(world, **cfg):
    """A zone that selected nothing itself but supplies the reading (manage_temp_source declared)."""
    w = build(world, KIND, cfg={CONF_MANAGE_TEMP_SOURCE: True, **cfg})
    await settle(w, cycles=8)
    assert w.states[SEL][0] == EXTERNAL
    w.c._temp_source_owned.clear()                # the user selected the external source
    return w


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    waits = []

    async def sleep(seconds):
        waits.append(seconds)
    monkeypatch.setattr(ho.asyncio, "sleep", sleep)
    return waits


async def test_user_selected_source_that_we_supply_is_handed_back(world):
    w = await supplied(world)
    release = w.c.temperature_sources_to_hand_back()
    assert release == {SEL: {"climate": next(iter(w.c._auto_temp_source_map)), "own": OWN}}
    w.calls.clear()
    assert await ho.async_hand_back_temperature_sources(w.c.hass, release, {}) == []
    assert w.states[SEL][0] == OWN
    assert [c[1] for c in w.calls] == ["select_option"], "one source command, no value, no setpoint"


async def test_a_source_without_the_manage_declaration_is_left(world):
    w = build(world, KIND, cfg={CONF_MANAGE_TEMP_SOURCE: False})
    await settle(w, cycles=8)
    assert w.c.temperature_sources_to_hand_back() == {}


async def test_another_suppliers_value_means_the_source_is_left(world):
    w = await supplied(world)
    w.states[NUM][0] = "23.7"                     # somebody else wrote the input
    assert w.c.temperature_sources_to_hand_back() == {}


async def test_nothing_to_do_when_active_control_is_off(world):
    w = await supplied(world)
    w.c.set_active_control(False)
    assert w.c.temperature_sources_to_hand_back() == {}


async def test_a_source_thermosmart_selected_is_not_in_the_release_list(world):
    w = await supplied(world)
    w.c._temp_source_owned[SEL] = True
    assert w.c.temperature_sources_to_hand_back() == {}


async def test_device_on_its_own_sensor_needs_no_command(world):
    w = await supplied(world)
    w.states[SEL][0] = OWN
    assert w.c.temperature_sources_to_hand_back() == {}
    w.calls.clear()
    assert await ho.async_hand_back_temperature_sources(
        w.c.hass, {}, {SEL: {"own": OWN}}) == []
    assert not w.calls


async def test_unconfirmed_source_is_reported_after_a_bounded_wait(world, _no_sleep):
    w = await supplied(world)
    release = w.c.temperature_sources_to_hand_back()
    w.on_call = lambda domain, service, data: (_ for _ in ()).throw(RuntimeError("refused")) \
        if service == "select_option" else None
    assert await ho.async_hand_back_temperature_sources(w.c.hass, release, {}) == [SEL]
    assert len(_no_sleep) == ho.SOURCE_HANDBACK_WAIT_SECONDS, "bounded"
    assert len([c for c in w.calls if c[1] == "select_option"]) == 1, "one command, no retry loop"


async def test_unavailable_device_is_reported_without_a_command(world):
    w = await supplied(world)
    release = w.c.temperature_sources_to_hand_back()
    w.states[SEL][0] = "unavailable"
    w.calls.clear()
    assert await ho.async_hand_back_temperature_sources(w.c.hass, release, {}) == [SEL]
    assert not w.calls


async def test_a_late_report_still_counts_as_confirmed(world, monkeypatch):
    w = await supplied(world)
    release = w.c.temperature_sources_to_hand_back()
    state = {"n": 0}
    original_set = w.on_call

    def swallow(domain, service, data):                      # the device accepts, reports later
        if service == "select_option":
            w.states[SEL][0] = EXTERNAL
    w.on_call = swallow

    async def late(seconds):
        state["n"] += 1
        if state["n"] == 2:
            w.states[SEL][0] = OWN
    monkeypatch.setattr(ho.asyncio, "sleep", late)
    original = w.c.hass.services.async_call

    async def call(domain, service, data=None, **kw):
        await original(domain, service, data, **kw)
        if service == "select_option":
            w.states[SEL][0] = EXTERNAL                      # report not yet changed
    w.c.hass.services.async_call = call
    assert await ho.async_hand_back_temperature_sources(w.c.hass, release, {}) == []
    assert w.states[SEL][0] == OWN


async def test_returned_but_not_reported_source_gets_one_more_command(world):
    w = await supplied(world)
    w.states[SEL][0] = EXTERNAL                              # unload commanded it, the report never followed
    w.calls.clear()
    out = await ho.async_hand_back_temperature_sources(w.c.hass, {}, {SEL: {"own": OWN}})
    assert out == [] and [c[1] for c in w.calls] == ["select_option"]


async def test_notification_names_the_devices_and_does_not_claim_delivery(world):
    w = await supplied(world)
    tasks = []
    w.c.hass.async_create_task = lambda coro: tasks.append(asyncio.ensure_future(coro))
    created = []

    async def record(domain, service, data=None, **kw):
        created.append(data)
    w.c.hass.services.async_call = record
    ho.notify_sources_unconfirmed(w.c.hass, "entry1", "Wohnzimmer", [SEL])
    await asyncio.gather(*tasks)
    assert created and created[0]["notification_id"] == "thermosmart_source_handback_entry1"
    assert SEL in created[0]["message"] and "not proof" in created[0]["message"]
