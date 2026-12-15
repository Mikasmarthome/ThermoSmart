"""HACS review of ThermoSmart (hacs/default#9081, 2026-12-14): the three findings about what Active Control writes.

1. child lock and frost protection are the user's own protection settings. ThermoSmart never switches
   them and never restores or changes them; only the thermostat's internal window detection and
   weekly schedule are switched off (they compete with ThermoSmart), and they are not switched back on.
2. Without a room sensor reading ThermoSmart neither overwrites the thermostat's calibration nor writes
   the thermostat's own temperature to its external temperature input.
3. A room reading that is not a usable number (unavailable, unknown, missing, non-numeric, NaN, infinity,
   physically implausible such as 127 degC) is set aside at once: the thermostat is returned to its own
   sensor after the grace period and takes the room value again once a valid reading is back. An
   unchanged but plausible reading is still trusted (no time-based staleness).

Host-runnable: pytest -p no:homeassistant -o asyncio_mode=auto tests/test_hacs_review_9081.py
"""
from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.thermosmart import trv_control
from custom_components.thermosmart.const import AUTO_QUIRK_PATTERNS, TEMP_SOURCE_SENSOR_GRACE_SECONDS
from custom_components.thermosmart.device_profiles.profiles import AQARA_TRV
from custom_components.thermosmart.learning.clock import FakeClock
from tests.helpers import make_coordinator, make_weather_data
from tests.test_v135_sensor_trust import (
    EXT, SEL, T, T0, TRV, Sensor, _arun, _coord, _trv_state, run,
)
from custom_components.thermosmart.const import HEATING_MODE_COMFORT

ATTRS = {"unit_of_measurement": "°C"}


# ── Finding 1: the user's protection switches are never touched ─────────────────────────────────

PROTECTED = ("switch.trv_child_lock", "switch.trv_frost_protection")
COMPETING = ("switch.trv_window_detection", "switch.trv_schedule")


class _Registry:
    """Entity registry stand-in: one device with a climate entity and a set of switches."""

    def __init__(self, switches):
        self.entries = [SimpleNamespace(entity_id=e) for e in switches]
        self.entries.append(SimpleNamespace(entity_id="switch.trv_led"))
        self.entries.append(SimpleNamespace(entity_id="number.trv_local_temperature_calibration"))

    def async_get(self, entity_id):
        return SimpleNamespace(device_id="dev1") if entity_id == TRV else None


def _detect_cfg(monkeypatch, switches):
    reg = _Registry(switches)
    monkeypatch.setattr(trv_control.er, "async_get", lambda hass: reg)
    monkeypatch.setattr(trv_control.er, "async_entries_for_device", lambda r, dev: reg.entries)
    monkeypatch.setattr(trv_control.dr, "async_get",
                        lambda hass: SimpleNamespace(async_get=lambda dev: None))
    c = make_coordinator({"climate_entities": [TRV], "temp_sensors": [T]})
    c.hass.states.get = lambda eid: None
    return c


class TestProtectionSwitchesAreUntouched:
    async def test_detection_never_lists_child_lock_or_frost_protection(self, monkeypatch):
        c = _detect_cfg(monkeypatch, PROTECTED + COMPETING)
        await c.async_detect_device_entities()
        assert sorted(c._auto_quirk_entities) == sorted(COMPETING)

    def test_the_automatic_pattern_list_is_window_detection_and_schedule_only(self):
        assert sorted(AUTO_QUIRK_PATTERNS) == ["schedule", "window_detection"]

    @pytest.mark.parametrize("source", ["auto", "manual"])
    async def test_apply_turns_off_only_window_detection_and_schedule(self, source):
        # A protection switch that reaches the list by any route (stale registry, hand-edited options)
        # is still not switched.
        every = list(PROTECTED + COMPETING)
        c = make_coordinator({"climate_entities": [TRV], "temp_sensors": [T],
                              **({"quirk_entities": every} if source == "manual" else {})})
        if source == "auto":
            c._auto_quirk_entities = every
        c.hass.states.get = lambda eid: SimpleNamespace(state="on", attributes={})
        c.hass.services.async_call = AsyncMock()
        await c._async_apply_quirks(c.zone_cfg)
        sent = [(a[0], a[1], a[2]["entity_id"]) for a, _ in c.hass.services.async_call.call_args_list]
        assert sorted(sent) == sorted(("switch", "turn_off", e) for e in COMPETING)

    async def test_nothing_is_ever_switched_on_again(self):
        c = make_coordinator({"climate_entities": [TRV], "temp_sensors": [T]})
        c._auto_quirk_entities = list(COMPETING)
        states = {e: SimpleNamespace(state="off", attributes={}) for e in PROTECTED + COMPETING}
        c.hass.states.get = lambda eid: states.get(eid)
        c.hass.services.async_call = AsyncMock()
        for active in (True, False, True):
            c._active_control = active
            await c._async_apply_quirks(c.zone_cfg)
        assert c.hass.services.async_call.await_count == 0, "off stays off: no turn_on, no turn_off"

    def test_the_aqara_profile_does_not_list_child_lock(self):
        assert "child_lock" not in AQARA_TRV.quirk_entities


# ── Finding 2: no room sensor, no calibration write and no echo of the thermostat's own reading ──

async def _compute(c, room=21.0):
    table = {TRV: _trv_state(room + 2.0, 21.0)}
    c.hass.states.get = lambda eid: table.get(eid)
    c.learning_engine.async_get_base_target = AsyncMock(return_value=21.0)
    return await c._compute_recommendation(
        c.zone_cfg, make_weather_data(outdoor_temp=5.0), HEATING_MODE_COMFORT)


class TestNoRoomSensor:
    async def test_a_zone_without_a_room_sensor_has_no_reference(self):
        c = _coord(sensors=())
        rec = await _compute(c)
        assert rec["room_reference_available"] is False
        assert rec["room_reference_state"] == "none"
        assert rec["current_temp"] is not None, "the thermostat's own reading still drives control"

    async def test_no_calibration_write_without_a_room_sensor(self):
        c = _device(temp_sensors=[], calibration_entities=["number.cal"])
        c._auto_calibration_map = {TRV: "number.cal"}
        trv = MagicMock(state="heat", attributes={"current_temperature": 23.0, "temperature": 21.0})
        cal = MagicMock(state="-2.0", attributes={"min": -5, "max": 5, "step": 0.1})   # the user's own offset
        rec = await _compute(_coord(sensors=()))
        c.hass.states.get = lambda eid: {TRV: trv, "number.cal": cal}.get(eid)
        c._get_trv_state = lambda cid: trv
        c.hass.services.async_call = AsyncMock()
        await c._async_calibrate_trvs(c.zone_cfg, rec)
        await asyncio.sleep(0)
        assert c.hass.services.async_call.await_count == 0, "a user calibration of -2 is not reset to 0"

    async def test_the_thermostats_own_temperature_is_not_written_to_its_external_input(self):
        c = _device(temp_sensors=[])
        c._auto_ext_temp_map = {TRV: EXT}
        rec = await _compute(_coord(sensors=()))
        c.hass.states.get = lambda eid: {EXT: MagicMock(state="15.0", attributes=ATTRS)}.get(eid)
        c.hass.services.async_call = AsyncMock()
        await c._async_write_external_temp(c.zone_cfg, rec)
        await asyncio.sleep(0)
        assert c.hass.services.async_call.await_count == 0

    async def test_with_a_valid_room_sensor_both_writes_still_happen(self):
        c = _device(calibration_entities=["number.cal"])
        c._auto_ext_temp_map = {TRV: EXT}
        c._auto_calibration_map = {TRV: "number.cal"}
        trv = MagicMock(state="heat", attributes={"current_temperature": 24.0, "temperature": 21.0})
        cal = MagicMock(state="0.0", attributes={"min": -5, "max": 5, "step": 0.1})
        table = _table("21.0")
        table.update({TRV: trv, "number.cal": cal})
        c.hass.states.get = lambda eid: table.get(eid)
        rec = await _reference_of("21.0")
        assert rec["room_reference_available"] is True
        c._get_trv_state = lambda cid: trv
        c.hass.services.async_call = AsyncMock()
        await c._async_write_external_temp(c.zone_cfg, rec)
        await c._async_calibrate_trvs(c.zone_cfg, rec)
        await asyncio.sleep(0)
        services = [a[1] for a, _ in c.hass.services.async_call.call_args_list]
        assert "set_value" in services, "external temperature and calibration are written"
        assert c.hass.services.async_call.await_count >= 2


# ── Finding 3: every kind of unusable reading falls back, a valid reading recovers ──────────────

UNUSABLE = ["unavailable", "unknown", "None", "", "abc", "nan", "NaN", "inf", "-inf", "127.0", "127", "-100.0", "999"]


def _device(**cfg):
    """A coordinator for the device write paths (mocked hass), as in the sensor-trust device tests."""
    c = make_coordinator({"temp_sensors": [T], "climate_entities": [TRV], **cfg}, clock=FakeClock(T0))
    c.hass.async_create_task = lambda coro: asyncio.ensure_future(coro)
    c._active_control = True
    return c


def _managed():
    c = _device(manage_temp_source=True)
    c._auto_temp_source_map = {TRV: SEL}
    c._auto_ext_temp_map = {TRV: EXT}
    c._temp_source_owned = {SEL: "external"}
    c._set_temp_source = AsyncMock()
    return c


def _table(sensor_state):
    s = MagicMock(state=sensor_state, attributes=ATTRS)
    s.last_changed = s.last_updated = s.last_reported = T0
    return {T: s, TRV: _trv_state(22.0, 21.0),
            SEL: MagicMock(state="external", attributes={"options": ["internal", "external"]}),
            EXT: MagicMock(state="19.0", attributes={})}


async def _reference_of(value, *, sensors=(T,)):
    """The recommendation the real computation produces for a room sensor reading ``value``."""
    c = _coord(sensors=sensors)
    table = _table(value)
    c.hass.states.get = lambda eid: table.get(eid)
    c.learning_engine.async_get_base_target = AsyncMock(return_value=21.0)
    return await c._compute_recommendation(
        c.zone_cfg, make_weather_data(outdoor_temp=5.0), HEATING_MODE_COMFORT)


class TestUnusableReadings:
    @pytest.mark.parametrize("value", UNUSABLE)
    async def test_an_unusable_reading_is_no_reference(self, value):
        c = _coord()
        table = _table(value)
        c.hass.states.get = lambda eid: table.get(eid)
        c.learning_engine.async_get_base_target = AsyncMock(return_value=21.0)
        rec = await c._compute_recommendation(
            c.zone_cfg, make_weather_data(outdoor_temp=5.0), HEATING_MODE_COMFORT)
        assert rec["room_reference_available"] is False
        assert rec["room_reference_state"] == "unavailable"

    @pytest.mark.parametrize("value", UNUSABLE)
    async def test_the_thermostat_gets_its_own_sensor_back(self, value):
        c = _managed()
        table = _table(value)
        c.hass.states.get = lambda eid: table.get(eid)
        rec = await _reference_of(value)
        assert rec["room_reference_available"] is False
        await c._async_manage_temp_source(c.zone_cfg, rec)
        c._clock.advance(TEMP_SOURCE_SENSOR_GRACE_SECONDS + 1)
        await c._async_manage_temp_source(c.zone_cfg, rec)
        sent = [call.args[1] for call in c._set_temp_source.await_args_list]
        assert sent == ["internal"], f"{value!r}: the thermostat must not keep regulating on a stale value"

    @pytest.mark.parametrize("value", UNUSABLE)
    async def test_no_external_write_and_no_calibration_for_an_unusable_reading(self, value):
        c = _device(calibration_entities=["number.cal"])
        c._auto_ext_temp_map = {TRV: EXT}
        c._auto_calibration_map = {TRV: "number.cal"}
        table = _table(value)
        table["number.cal"] = MagicMock(state="-2.0", attributes={"min": -5, "max": 5, "step": 0.1})
        c.hass.states.get = lambda eid: table.get(eid)
        c._get_trv_state = lambda cid: table[TRV]
        rec = await _reference_of(value)
        c.hass.services.async_call = AsyncMock()
        await c._async_write_external_temp(c.zone_cfg, rec)
        await c._async_calibrate_trvs(c.zone_cfg, rec)
        await asyncio.sleep(0)
        assert c.hass.services.async_call.await_count == 0

    async def test_a_valid_reading_after_an_invalid_one_recovers(self):
        c = _managed()
        table = _table("127.0")
        c.hass.states.get = lambda eid: table.get(eid)
        rec = await _reference_of("127.0")
        assert rec["room_reference_available"] is False
        await c._async_manage_temp_source(c.zone_cfg, rec)
        c._clock.advance(TEMP_SOURCE_SENSOR_GRACE_SECONDS + 1)
        await c._async_manage_temp_source(c.zone_cfg, rec)
        assert [x.args[1] for x in c._set_temp_source.await_args_list] == ["internal"]
        # The device is now on its own sensor; a valid reading is back.
        table.update(_table("20.5"))
        table[SEL] = MagicMock(state="internal", attributes={"options": ["internal", "external"]})
        rec = await _reference_of("20.5")
        assert rec["room_reference_available"] is True and rec["room_reference_state"] == "fresh"
        c._set_temp_source.reset_mock()
        await c._async_manage_temp_source(c.zone_cfg, rec)
        assert [x.args[1] for x in c._set_temp_source.await_args_list] == ["external"]

    def test_an_unchanged_plausible_reading_is_still_trusted(self):
        c, log = run(6, lambda h: 20.0, lambda h: 21.0, coord=_coord(), sensor=Sensor(20.0), dead_at=0.0)
        assert all(e["available"] and e["state"] == "fresh" for e in log)


# ── R1: a restart must not strand a supplied temperature source (independent audit, 2026-12-15) ──
#
# The ownership of a source ThermoSmart put on "external" is only kept in memory. After a Home Assistant
# restart or a config-entry reload the select is still on "external" but nobody remembers that it is
# ThermoSmart's, so the hand-back to the thermostat's own sensor never happened. With manage_temp_source on
# and ThermoSmart supplying that thermostat's external input, the duty is taken again; nothing else is.

SEL2, EXT2, TRV2 = "select.trv2_temperature_sensor", "number.trv2_external_temperature_input", "climate.trv2"


def _restarted(*, active=True, manage=True, ext=True, select="external", two=False, profile=None):
    """A fresh coordinator after a restart: select state as the device left it, no memory of ownership."""
    cfg = {"manage_temp_source": manage}
    if two:
        cfg["climate_entities"] = [TRV, TRV2]
    c = _device(**cfg)
    c._active_control = active
    c._auto_temp_source_map = {TRV: SEL, **({TRV2: SEL2} if two else {})}
    c._auto_ext_temp_map = ({TRV: EXT, **({TRV2: EXT2} if two else {})} if ext else {})
    c._temp_source_owned = {}
    c._set_temp_source = AsyncMock()
    if profile is not None:
        c._device_profiles[TRV] = profile
    return c


def _world_table(value, *, select="external", two=False):
    table = _table(value)
    table[SEL] = MagicMock(state=select, attributes={"options": ["internal", "external"]})
    if two:
        table[TRV2] = _trv_state(22.0, 21.0)
        table[SEL2] = MagicMock(state=select, attributes={"options": ["internal", "external"]})
        table[EXT2] = MagicMock(state="19.0", attributes={})
    return table


async def _cycles(c, value, n=2, *, grace=True):
    rec = await _reference_of(value)
    for i in range(n):
        await c._async_manage_temp_source(c.zone_cfg, rec)
        if grace and i == 0:
            c._clock.advance(TEMP_SOURCE_SENSOR_GRACE_SECONDS + 1)
    return rec


def _options(c):
    return [x.args[1] for x in c._set_temp_source.await_args_list]


class TestRestartKeepsTheHandBack:
    @pytest.mark.parametrize("value", UNUSABLE)
    async def test_the_reference_is_invalid_when_ha_restarts(self, value):
        c = _restarted()
        table = _world_table(value)
        c.hass.states.get = lambda eid: table.get(eid)
        await _cycles(c, value)
        assert _options(c) == ["internal"]

    async def test_a_valid_reference_before_the_restart_and_an_invalid_one_after(self):
        c = _restarted()
        table = _world_table("20.5")
        c.hass.states.get = lambda eid: table.get(eid)
        await _cycles(c, "20.5", n=2, grace=False)           # restart, valid reference: nothing to do
        assert _options(c) == []
        table.update(_table("127.0"))
        table[SEL] = MagicMock(state="external", attributes={"options": ["internal", "external"]})
        await _cycles(c, "127.0")
        assert _options(c) == ["internal"]

    async def test_an_unavailable_reference_during_the_restart_waits_for_the_grace_period(self):
        c = _restarted()
        table = _world_table("unavailable")
        c.hass.states.get = lambda eid: table.get(eid)
        rec = await _reference_of("unavailable")
        await c._async_manage_temp_source(c.zone_cfg, rec)
        assert _options(c) == [], "the existing five-minute grace period is kept"
        c._clock.advance(TEMP_SOURCE_SENSOR_GRACE_SECONDS - 1)
        await c._async_manage_temp_source(c.zone_cfg, rec)
        assert _options(c) == []
        c._clock.advance(2)
        await c._async_manage_temp_source(c.zone_cfg, rec)
        assert _options(c) == ["internal"]

    async def test_a_valid_reference_recovers_after_a_restart_fallback(self):
        c = _restarted()
        table = _world_table("127.0")
        c.hass.states.get = lambda eid: table.get(eid)
        await _cycles(c, "127.0")
        assert _options(c) == ["internal"]
        table.update(_table("20.5"))
        table[SEL] = MagicMock(state="internal", attributes={"options": ["internal", "external"]})
        c._set_temp_source.reset_mock()
        await _cycles(c, "20.5", n=1, grace=False)
        assert _options(c) == ["external"], "recovery is a single switch back"

    async def test_repeated_fallback_and_recovery_send_one_command_each(self):
        c = _restarted()
        both = {"options": ["internal", "external"]}
        table = _world_table("20.5")
        c.hass.states.get = lambda eid: table.get(eid)
        for _ in range(3):
            # outage: several cycles, one command, then the device reports its own sensor
            table.update(_table("unavailable")); table[SEL] = MagicMock(state="external", attributes=both)
            rec = await _reference_of("unavailable")
            await c._async_manage_temp_source(c.zone_cfg, rec)
            c._clock.advance(TEMP_SOURCE_SENSOR_GRACE_SECONDS + 1)
            for _ in range(4):
                await c._async_manage_temp_source(c.zone_cfg, rec)
            table[SEL] = MagicMock(state="internal", attributes=both)
            for _ in range(3):
                await c._async_manage_temp_source(c.zone_cfg, rec)
            # recovery: one command, then the device reports the supplied source
            table.update(_table("20.5")); table[SEL] = MagicMock(state="internal", attributes=both)
            rec = await _reference_of("20.5")
            await c._async_manage_temp_source(c.zone_cfg, rec)
            table[SEL] = MagicMock(state="external", attributes=both)
            for _ in range(3):
                await c._async_manage_temp_source(c.zone_cfg, rec)
        assert _options(c) == ["internal", "external"] * 3

    async def test_a_reload_is_a_restart(self):
        for _ in range(2):                                   # each reload is a new coordinator
            c = _restarted()
            table = _world_table("nan")
            c.hass.states.get = lambda eid: table.get(eid)
            await _cycles(c, "nan")
            assert _options(c) == ["internal"]

    async def test_two_thermostats_in_one_zone_are_both_handed_back(self):
        c = _restarted(two=True)
        table = _world_table("127.0", two=True)
        c.hass.states.get = lambda eid: table.get(eid)
        await _cycles(c, "127.0")
        assert {x.args[0] for x in c._set_temp_source.await_args_list} == {SEL, SEL2}
        assert _options(c) == ["internal", "internal"]

    async def test_one_of_two_thermostats_on_its_own_sensor_is_left_alone(self):
        c = _restarted(two=True)
        table = _world_table("127.0", two=True)
        table[SEL2] = MagicMock(state="internal", attributes={"options": ["internal", "external"]})
        c.hass.states.get = lambda eid: table.get(eid)
        await _cycles(c, "127.0")
        assert [x.args[0] for x in c._set_temp_source.await_args_list] == [SEL]


class TestRestartNeverTakesWhatIsNotItsOwn:
    async def test_without_the_zone_option_nothing_is_taken_over(self):
        c = _restarted(manage=False)
        table = _world_table("unavailable")
        c.hass.states.get = lambda eid: table.get(eid)
        await _cycles(c, "unavailable")
        assert _options(c) == [] and c._temp_source_owned == {}

    async def test_a_source_ThermoSmart_does_not_supply_is_left_alone(self):
        c = _restarted(ext=False)                            # no external input entity: someone else feeds it
        table = _world_table("unavailable")
        c.hass.states.get = lambda eid: table.get(eid)
        await _cycles(c, "unavailable")
        assert _options(c) == [] and c._temp_source_owned == {}

    @pytest.mark.parametrize("flag", ["allow_external_temp_input", "allow_temp_source_select"])
    async def test_a_profile_that_forbids_it_is_left_alone(self, flag):
        from dataclasses import replace
        c = _restarted(profile=replace(AQARA_TRV, **{flag: False}))
        table = _world_table("unavailable")
        c.hass.states.get = lambda eid: table.get(eid)
        await _cycles(c, "unavailable")
        assert _options(c) == [] and c._temp_source_owned == {}

    async def test_the_user_chose_internal_while_ha_was_down(self):
        c = _restarted()
        table = _world_table("unavailable", select="internal")
        c.hass.states.get = lambda eid: table.get(eid)
        await _cycles(c, "unavailable")
        assert _options(c) == [] and c._temp_source_owned == {}

    async def test_the_user_changing_it_after_the_takeover_is_respected(self):
        c = _restarted()
        table = _world_table("20.5")
        c.hass.states.get = lambda eid: table.get(eid)
        await _cycles(c, "20.5", n=1, grace=False)
        assert c._temp_source_owned == {SEL: "external"}
        table[SEL] = MagicMock(state="internal", attributes={"options": ["internal", "external"]})
        table.update({k: v for k, v in _table("unavailable").items() if k == T})
        await _cycles(c, "unavailable")
        assert "internal" not in _options(c) and SEL not in c._temp_source_owned

    @pytest.mark.parametrize("state", ["unavailable", "unknown"])
    async def test_a_select_that_is_not_readable_yet_is_not_taken(self, state):
        c = _restarted()
        table = _world_table("127.0")
        table[SEL] = MagicMock(state=state, attributes={})
        c.hass.states.get = lambda eid: table.get(eid)
        await _cycles(c, "127.0")
        assert _options(c) == [] and c._temp_source_owned == {}

    @pytest.mark.parametrize("learning", [False, True])
    async def test_active_control_off_takes_and_writes_nothing(self, learning):
        c = _restarted(active=False)
        c._learning_enabled = learning
        table = _world_table("127.0")
        c.hass.states.get = lambda eid: table.get(eid)
        await _cycles(c, "127.0", n=3)
        assert _options(c) == [] and c._temp_source_owned == {}

    async def test_active_control_switched_off_after_the_takeover_does_not_write(self):
        c = _restarted()
        table = _world_table("20.5")
        c.hass.states.get = lambda eid: table.get(eid)
        await _cycles(c, "20.5", n=1, grace=False)
        assert c._temp_source_owned == {SEL: "external"}
        c._active_control = False
        await _cycles(c, "20.5", n=2, grace=False)
        assert _options(c) == [] and c._temp_source_owned == {}

    async def test_the_takeover_is_not_restored_at_unload(self):
        c = _restarted()
        table = _world_table("20.5")
        c.hass.states.get = lambda eid: table.get(eid)
        await _cycles(c, "20.5", n=1, grace=False)
        c.hass.services.async_call = AsyncMock()
        await c._async_restore_temp_source()
        assert c.hass.services.async_call.await_count == 0

    async def test_no_external_write_or_calibration_comes_with_the_takeover(self):
        c = _restarted()
        table = _world_table("127.0")
        c.hass.states.get = lambda eid: table.get(eid)
        rec = await _cycles(c, "127.0")
        c.hass.services.async_call = AsyncMock()
        await c._async_write_external_temp(c.zone_cfg, rec)
        await asyncio.sleep(0)
        assert c.hass.services.async_call.await_count == 0


class TestFailedSourceCalls:
    async def test_a_refused_hand_back_is_not_repeated_every_cycle(self):
        c = _restarted()
        del c._set_temp_source                              # the real fire-and-forget write
        calls = []

        async def refuse(domain, service, data, blocking=False):
            calls.append((domain, service, data["option"]))
            raise RuntimeError("refused")
        c.hass.services.async_call = refuse
        table = _world_table("127.0")
        c.hass.states.get = lambda eid: table.get(eid)
        rec = await _reference_of("127.0")
        await c._async_manage_temp_source(c.zone_cfg, rec)
        c._clock.advance(TEMP_SOURCE_SENSOR_GRACE_SECONDS + 1)
        for _ in range(6):                                   # the select still reads "external"
            await c._async_manage_temp_source(c.zone_cfg, rec)
            await asyncio.sleep(0)
        assert calls == [("select", "select_option", "internal")]
