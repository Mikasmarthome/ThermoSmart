"""Device semantics taken from converter sources, checked with in-memory devices.

These tests show what ThermoSmart sends and how it interprets reports. They are no hardware
validation."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from custom_components.thermosmart import temperature_source as ts
from custom_components.thermosmart.device_profiles import get_profile
from custom_components.thermosmart.device_profiles.capabilities import DeviceProfile
from tests.test_switch_safety_handover import TRV, TRV2, VALVE, T, World

MODE = "select.a_trv_mode"
NUM = "number.a_external"
CAL = "number.a_local_temperature_calibration"
SEL = "select.a_temperature_sensor_select"
SWI = "switch.a_external_temperature_sensor"
Z2M = {"options": ["local_temperature", "remote_temperature", "remote_source_offline"]}
TRVZB = get_profile("TRVZB", "SONOFF")
SPZB = get_profile("SPZB0001", "Eurotronic")
COMET = get_profile("COZB0001", "Eurotronic")


@pytest.fixture
def world():
    made = []

    def make(**kw):
        made.append(World(**kw))
        return made[-1]
    yield make
    for w in reversed(made):  # stacked patches must be undone last-in, first-out
        w.close()


# ── Device identification ────────────────────────────────────────────────────

async def detect(entities, *, model="x", model_id=None, manufacturer="y", states=None):
    """``entities``: entity id -> registry capabilities."""
    w = World()
    w.close()
    trv = SimpleNamespace(entity_id=TRV, device_id="d")
    found = [SimpleNamespace(entity_id=e, translation_key=None, original_name=None, capabilities=c)
             for e, c in entities.items()]
    er, dr = MagicMock(), MagicMock()
    er.async_get.return_value.async_get = lambda e: trv if e == TRV else None
    er.async_entries_for_device = lambda reg, dev: found
    dr.async_get.return_value.async_get = lambda d: SimpleNamespace(
        manufacturer=manufacturer, model=model, model_id=model_id)
    w.states.update(states or {})
    with patch("custom_components.thermosmart.trv_control.er", er), \
         patch("custom_components.thermosmart.trv_control.dr", dr):
        await w.c.async_detect_device_entities()
    return w.c


RAW = {"min": 0, "max": 255, "step": 1}


async def test_spzb0001_valve_needs_position_mode_and_range():
    c = await detect({VALVE: RAW, MODE: {"options": ["1", "2"]}})
    assert c._auto_valve_map == {TRV: VALVE} and c._auto_valve_mode_map == {TRV: MODE}


@pytest.mark.parametrize("entities", [
    {VALVE: RAW},                                                  # no way back to the device
    {VALVE: RAW, MODE: {"options": ["a", "b"]}},
    {VALVE: {}, MODE: {"options": ["1", "2"]}},                    # unknown scale
    {VALVE: {"min": 5, "max": 5}, MODE: {"options": ["1", "2"]}},
    {"number.a_backlight_level": {"min": 0, "max": 100}, MODE: {"options": ["1", "2"]}},
    {"number.a_level": {"min": 0, "max": 1}},
    {"number.a_pi_heating_demand": {"min": 0, "max": 100}, MODE: {"options": ["1", "2"]}},
    {"number.a_valve_opening_degree": {"min": 0, "max": 100}, MODE: {"options": ["1", "2"]}},
])
async def test_anything_else_is_controlled_by_its_setpoint(entities):
    assert (await detect(entities))._auto_valve_map == {}


async def test_range_is_also_read_from_the_state():
    c = await detect({VALVE: None, MODE: None},
                     states={VALVE: ["0", RAW], MODE: ["1", {"options": ["1", "2"]}]})
    assert c._auto_valve_map == {TRV: VALVE}


@pytest.mark.parametrize(("entities", "source"), [
    ({SEL: Z2M}, SEL),
    ({"select.a_sensor": {"options": ["internal", "external"]}}, "select.a_sensor"),
    ({SWI: None, "number.a_external_temperature_sensor_value": None}, SWI),
    ({"select.a_sensor_mode": {"options": ["x", "y"]}}, None),
    ({"select.a_profile": {"options": ["internal", "external"]}}, None),
    ({"switch.a_child_lock": None}, None),
])
async def test_temperature_source_representations(entities, source):
    assert (await detect(entities))._auto_temp_source_map == ({TRV: source} if source else {})


async def test_model_id_identifies_the_device_behind_a_description():
    c = await detect({}, model="Spirit Zigbee wireless heater thermostat", model_id="SPZB0001",
                     manufacturer="Eurotronic")
    assert c._device_profiles[TRV].identifier == "eurotronic_spzb0001"
    c = await detect({}, model="Spirit Zigbee wireless heater thermostat (SPZB0001)",
                     manufacturer="Eurotronic")
    assert c._device_profiles[TRV].identifier == "eurotronic_spzb0001"
    c = await detect({}, model="Comet Zigbee wireless heater thermostat", model_id="COZB0001",
                     manufacturer="Eurotronic")
    assert c._device_profiles[TRV].identifier == "eurotronic_cozb0001"


# ── SPZB0001: valve mode and HVAC mode ───────────────────────────────────────

def spzb(world, mode="1", raw="0", modes=("off", "auto", "heat"), hvac="auto", **kw):
    w = world(**kw)
    w.states[TRV][0] = hvac
    w.states[TRV][1]["hvac_modes"] = list(modes)
    w.states[VALVE] = [raw, dict(RAW)]
    w.states[MODE] = [mode, {"options": ["1", "2"]}]
    w.c._auto_valve_map, w.c._auto_valve_mode_map = {TRV: VALVE}, {TRV: MODE}
    w.c._device_profiles[TRV] = SPZB
    w.c.set_active_control(True)
    return w


async def test_manual_mode_chosen_by_the_user_enables_direct_control_with_full_range(world):
    w = spzb(world)
    z = await w.cycle()
    assert w.states[VALVE][0] == "255" and z["tpi_valve_direct"] and w.sp() == 21.0


async def test_reported_position_is_compared_in_percent(world):
    w = spzb(world, room=20.5)
    z = await w.cycle()
    assert float(w.states[VALVE][0]) == pytest.approx(255 * z["tpi_duty_cycle"] / 100, abs=1.5)
    await w.cycle()
    assert not w.sent("set_value"), "unchanged"


async def test_valve_that_lost_its_range_gets_no_command(world):
    w = spzb(world)
    w.states[VALVE][1].clear()
    z = await w.cycle()
    assert z["tpi_valve_direct"]
    assert not w.sent("set_value")


async def test_automatic_mode_means_setpoint_control_and_no_valve_write(world):
    w = spzb(world, mode="2")
    for _ in range(3):
        z = await w.cycle()
    assert not z["tpi_valve_direct"] and w.sp() > 25 and w.states[VALVE][0] == "0"
    assert w.states[MODE][0] == "2", "ThermoSmart does not enter the manual mode by itself"


async def test_lost_report_keeps_the_last_known_mode(world):
    w = spzb(world)
    await w.cycle()
    w.states[MODE][0] = "unavailable"
    assert (await w.cycle())["tpi_valve_direct"]
    w.states[MODE][0] = "2"
    assert not (await w.cycle())["tpi_valve_direct"]
    w.states[MODE][0] = "unavailable"
    assert not (await w.cycle())["tpi_valve_direct"]


@pytest.mark.parametrize(("profile", "modes", "before", "after"), [
    (SPZB, ("off", "auto", "heat"), "heat", "auto"),      # "heat" is the boost flag here
    (SPZB, ("off", "auto", "heat"), "auto", "auto"),
    (SPZB, ("off", "auto", "heat"), "off", "auto"),
    (SPZB, ("off", "heat"), "off", "heat"),               # ZHA: "heat" is the normal mode
    (SPZB, ("off", "heat"), "heat", "heat"),
    (COMET, ("off", "auto", "heat"), "heat", "auto"),     # same mode flags as the SPZB0001
    (COMET, ("off", "auto", "heat"), "auto", "auto"),
    (COMET, ("off", "auto", "heat"), "off", "auto"),
    (COMET, ("off", "heat"), "off", "heat"),
    (TRVZB, ("off", "auto", "heat"), "auto", "heat"),
    (None, ("off", "auto", "heat"), "auto", "heat"),
])
async def test_regulating_mode(world, profile, modes, before, after):
    w = world()
    w.states[TRV][0] = before
    w.states[TRV][1]["hvac_modes"] = list(modes)
    if profile:
        w.c._device_profiles[TRV] = profile
    sent = []

    def mode(domain, service, data):
        if service == "set_hvac_mode":
            sent.append(data["hvac_mode"])
            w.states[TRV][0] = data["hvac_mode"]
    w.on_call = mode
    w.c.set_active_control(True)
    await w.cycle()
    assert w.states[TRV][0] == after and set(sent) <= {after}
    sent.clear()
    await w.cycle()
    assert not sent


async def test_valves_go_back_to_the_device_when_the_session_ends(world):
    w = spzb(world)
    await w.cycle()
    w.calls.clear()
    w.c.async_begin_shutdown()
    await w.c.async_release_valves()
    assert w.sent() == [("select", "select_option", MODE, "2")], "no position is invented"
    w2 = spzb(world, mode="2")
    w2.c.handover_restore(w.c.handover_persist())
    await w2.cycle()
    assert w2.states[MODE][0] == "1"
    assert (await w2.cycle())["tpi_valve_direct"]


async def test_nothing_is_released_that_is_not_controlled(world):
    for w in (spzb(world, mode="2"), spzb(world)):
        if w.states[MODE][0] == "1":
            w.c._active_control = False
        await w.c.async_release_valves()
        assert not w.calls


# ── Calibration ──────────────────────────────────────────────────────────────

class Cal:
    """A TRV whose own sensor reads ``raw``; ``included``: the report contains the offset."""

    def __init__(self, w, *, raw, included=True, attrs=None, sign=1.0):
        self.w, self.raw, self.included, self.sign = w, raw, included, sign
        w.states[CAL] = ["0", attrs or {}]
        w.c._auto_calibration_map = {TRV: CAL}
        w.c.set_active_control(True)
        self.show()

    def show(self):
        offset = float(self.w.states[CAL][0]) * self.sign if self.included else 0.0
        self.w.states[TRV][1]["current_temperature"] = round(self.raw + offset, 2)

    async def run(self, cycles):
        values = []
        for _ in range(cycles):
            await self.w.cycle()
            values += [c[3] for c in self.w.sent("set_value") if c[2] == CAL]
            self.show()
        return values


async def test_included_offset_reaches_the_room_and_stays_there(world):
    w = world(room=20.0)
    w.c._device_profiles[TRV] = TRVZB
    d = Cal(w, raw=22.0, attrs={"min": -12.7, "max": 12.7, "step": 0.1})
    written = await d.run(60)
    assert written == [-2.0]
    assert w.states[TRV][1]["current_temperature"] == 20.0


async def test_unknown_devices_keep_the_absolute_offset(world):
    w = world(room=20.0)
    d = Cal(w, raw=22.0, included=False)
    assert await d.run(60) == [-2.0]


async def test_wrong_profile_does_not_run_away(world):
    w = world(room=20.0)
    w.c._device_profiles[TRV] = TRVZB
    d = Cal(w, raw=22.0, included=False)
    assert await d.run(80) == [-2.0], "the device did not react, so the offset is absolute"


async def test_offset_respects_range_and_step_of_the_entity(world):
    w = world(room=20.0)
    w.c._device_profiles[TRV] = SPZB
    d = Cal(w, raw=16.0, attrs={"min": -2.5, "max": 2.4, "step": 0.2})
    assert await d.run(40) == [2.3], "largest value on the grid of the entity"


async def test_offset_is_not_judged_while_a_change_settles(world):
    w = world(room=20.0)
    w.c._device_profiles[TRV] = TRVZB
    d = Cal(w, raw=22.0)
    show, d.show = d.show, lambda: None          # the device reports the new offset late
    assert await d.run(5) == [-2.0]
    show()
    d.show = show
    assert await d.run(30) == []


@pytest.mark.parametrize(("entity", "state", "attrs", "supplied", "writes"), [
    (SEL, "remote_temperature", Z2M, True, False),
    (SEL, "remote_source_offline", Z2M, True, False),
    (SEL, "local_temperature", Z2M, True, True),
    (SEL, "unavailable", Z2M, True, False),
    (SEL, "unavailable", Z2M, False, True),
    (SWI, "on", {}, True, False),
    (SWI, "off", {}, True, True),
    (None, None, None, True, False),             # no way to know, and we supply a value
    (None, None, None, False, True),
])
async def test_never_calibrated_against_a_supplied_temperature(
        world, entity, state, attrs, supplied, writes):
    w = world(room=20.0)
    if entity:
        w.states[entity] = [state, attrs]
        w.c._auto_temp_source_map = {TRV: entity}
    if supplied:
        w.c._record_external_write(TRV, 20.0)
    assert bool(await Cal(w, raw=22.0).run(3)) is writes


# ── External temperature: refresh ────────────────────────────────────────────

class ClockedState:
    def __init__(self, w, entity):
        self.state, self.attributes = w.states[entity]
        self.last_reported = w.reported.get(entity)
        self.last_updated = None if getattr(w, "no_timestamp", False)             else datetime(2020, 1, 1, tzinfo=timezone.utc)


def external(world, *, source=SEL, state="remote_temperature", profile=TRVZB, room=20.0, **kw):
    w = world(room=room, **kw)
    w.reported = {}
    w.c.hass.states.get = lambda e: ClockedState(w, e) if e in w.states else None
    w.states[NUM] = [str(room), {"min": 0, "max": 99.9, "step": 0.1, "unit_of_measurement": "°C"}]
    w.states[source] = [state, dict(Z2M) if source == SEL else {}]
    w.c._auto_ext_temp_map, w.c._auto_temp_source_map = {TRV: NUM}, {TRV: source}
    if profile:
        w.c._device_profiles[TRV] = profile
    w.c.set_active_control(True)
    w.real = w.cycle

    async def cycle(report=True, minutes=5):
        if report:
            w.reported[T] = w.clock.now_utc()
        await w.real(minutes)
        return [c for c in w.sent("set_value") if c[2] == NUM]
    w.cycle = cycle
    return w


async def count(w, cycles, **kw):
    return [len(await w.cycle(**kw)) for _ in range(cycles)]


@pytest.mark.parametrize(("source", "state"), [(SEL, "remote_temperature"), (SWI, "on")])
async def test_stable_room_is_repeated_at_the_documented_pace(world, source, state):
    w = external(world, source=source, state=state)
    sent = await count(w, 25)
    assert [i for i, n in enumerate(sent) if n] == [0, 6, 12, 18, 24]


async def test_change_threshold_is_unchanged_and_restarts_the_interval(world):
    w = external(world)
    await count(w, 3)
    w.states[T][0] = "20.2"
    assert not await w.cycle()
    w.states[T][0] = "20.3"
    w.c._ema_temps = {}
    sent = await count(w, 10)
    assert sum(sent) == 2 and w.states[NUM][0] == "20.3"


@pytest.mark.parametrize("case", ["other_profile", "own_sensor", "unreadable", "no_source", "off"])
async def test_no_repetition_without_a_reason(world, case):
    w = external(world, profile=None if case == "other_profile" else TRVZB)
    if case == "own_sensor":
        w.states[SEL][0] = "local_temperature"
    if case == "unreadable":
        w.states[SEL][0] = "unavailable"
    if case == "no_source":
        w.c._auto_temp_source_map = {}
    if case == "off":
        w.c.set_active_control(False)
    assert sum(await count(w, 15)) == 0


async def test_no_repetition_in_summer(world):
    w = external(world)
    w.states[T][0] = "20.0"
    due = lambda summer: w.c._external_refresh_due(w.c.zone_cfg, {"is_summer": summer}, TRV)
    w.reported[T] = w.clock.now_utc()
    assert due(False) and not due(True)


async def test_a_quiet_room_sensor_keeps_the_external_value_alive(world):
    """A valid reading that stays unchanged (change-only sensor, steady room) is trusted however
    long: the value is repeated so the device keeps using it, and the source is not taken away."""
    w = external(world)
    assert (await count(w, 1)) == [1]
    sent = await count(w, 60, report=False)           # 5 h without a single report
    assert sum(sent[:24]) >= 3 and sum(sent[25:]) >= 5, "repeated throughout"
    assert w.states[SEL][0] == "remote_temperature", "the device keeps the supplied source"


async def test_sensor_without_a_timestamp_is_not_fresh(world):
    w = external(world)
    w.cycle = w.cycle
    w.no_timestamp = True              # neither last_reported nor last_updated
    assert sum(await count(w, 10, report=False)) == 0


async def test_a_quiet_second_sensor_does_not_stop_the_repetition(world):
    """An old report time is no evidence of a failure: a second sensor last reported 3 h ago
    with a valid value keeps the repetition going."""
    w = external(world, cfg={"temp_sensors": [T, "sensor.t2"]})
    w.states["sensor.t2"] = ["20.0", {}]
    w.reported["sensor.t2"] = w.clock.now_utc() - timedelta(hours=3)
    sent = await count(w, 36)
    assert sum(sent[:20]) >= 1 and sum(sent[27:]) >= 1


async def test_failed_command_is_repeated_and_does_not_count(world):
    w = external(world)

    def refuse(domain, service, data):
        if data.get("entity_id") == NUM:
            raise RuntimeError("no")
    w.on_call = refuse
    assert await count(w, 3) == [1, 1, 1]
    w.on_call = None
    assert await count(w, 3) == [1, 0, 0]


async def test_fallen_back_device_gets_values_sooner_and_stays_selected(world):
    w = external(world, cfg={"manage_temp_source": True}, state="local_temperature")
    await w.cycle()
    assert w.states[SEL][0] == "remote_temperature" and w.c._temp_source_owned
    await count(w, 2)
    w.states[SEL][0] = "remote_source_offline"
    assert await count(w, 5) == [1, 0, 1, 0, 1]
    assert not w.sent("select_option") and w.c._temp_source_owned, "still our selection"


async def test_source_that_becomes_external_gets_a_value_at_once(world):
    w = external(world)
    await count(w, 2)
    w.states[SEL][0] = "local_temperature"
    assert await count(w, 1) == [0]
    w.states[SEL][0] = "remote_temperature"
    assert await count(w, 1) == [1]


async def test_room_is_not_read_from_a_trv_that_repeats_our_value(world):
    w = external(world)
    await w.cycle()
    w.states[T][0] = "unavailable"
    assert w.c._read_trv_avg_temp([TRV]) is None
    w.states[SEL][0] = "remote_source_offline"
    assert w.c._read_trv_avg_temp([TRV]) == 20.0


# ── Source management and ownership ──────────────────────────────────────────

REPR = [(SEL, dict(Z2M), "local_temperature", "remote_temperature"),
        (SEL, {"options": ["internal", "external"]}, "internal", "external"),
        (SWI, {}, "off", "on")]


def managed(world, rep, state=None):
    entity, attrs, own, ext = rep
    w = world(room=20.0, cfg={"manage_temp_source": True})
    w.states[entity] = [state or own, attrs]
    w.states[NUM] = ["20.0", {"step": 0.1}]
    w.c._auto_temp_source_map, w.c._auto_ext_temp_map = {TRV: entity}, {TRV: NUM}

    def switched(domain, service, data):
        if domain == "switch":
            w.states[data["entity_id"]][0] = service.removeprefix("turn_")
    w.on_call = switched
    w.c.set_active_control(True)
    return w, entity, own, ext


@pytest.mark.parametrize("rep", REPR)
async def test_source_lifecycle_is_the_same_for_every_representation(world, rep):
    w, entity, own, ext = managed(world, rep)
    await w.cycle()
    assert w.states[entity][0] == ext
    w.states[T][0] = "unavailable"               # no room sensor: back after the grace period
    for _ in range(3):
        await w.cycle()
    assert w.states[entity][0] == own
    w.states[T][0] = "20.0"
    await w.cycle()
    assert w.states[entity][0] == own, "the supplied source returns only after a validation period"
    for _ in range(5):
        await w.cycle()
    assert w.states[entity][0] == ext
    w.c.set_active_control(False)
    await w.cycle(0)
    await w.cycle(0)
    assert w.states[entity][0] == own and w.h()["status"] == "completed"
    w.c.set_active_control(True)
    await w.cycle()
    assert w.states[entity][0] == ext
    w.c.async_begin_shutdown()
    await w.c._async_restore_temp_source()
    assert w.states[entity][0] == own


@pytest.mark.parametrize("rep", REPR)
async def test_source_of_the_user_is_left_alone_on_unload(world, rep):
    w, entity, own, ext = managed(world, rep, state=rep[3])
    await w.cycle()
    w.c.async_begin_shutdown()
    await w.c._async_restore_temp_source()
    assert w.states[entity][0] == ext


async def test_selection_made_before_a_restart_is_still_ours(world):
    w, entity, own, ext = managed(world, REPR[0])
    await w.cycle()
    w2, *_ = managed(world, REPR[0], state=ext)
    w2.c.handover_restore(w.c.handover_persist())
    await w2.cycle()
    w2.c.async_begin_shutdown()
    await w2.c._async_restore_temp_source()
    assert w2.states[entity][0] == own


def test_undocumented_representations_are_not_interpreted():
    hass = SimpleNamespace(states=SimpleNamespace(
        get=lambda e: SimpleNamespace(state="a", attributes={"options": ["a", "external"]})))
    assert ts.read_source(hass, "select.x") is None and ts.read_source(hass, None) is None


async def test_late_old_report_is_neither_echo_nor_foreign(world):
    c = world().c
    c._record_external_write(TRV, 20.0, 19.0)
    c._track_external_supply(TRV, 20.0)
    c._record_external_write(TRV, 20.4, 20.0)
    c._track_external_supply(TRV, 20.0)          # still the old value (0.4 away: no echo)
    s = c._external_supply[TRV]
    assert s["seen"] is None and s["foreign"] is None
    c._record_external_write(TRV, 20.8, 20.0)
    c._track_external_supply(TRV, 20.4)          # echo of the write before the last one
    assert s["foreign"] is None and c._external_supply[TRV]["foreign"] is None
    c._track_external_supply(TRV, 20.8)
    assert c._external_supply[TRV]["seen"] == 20.8
    c._track_external_supply(TRV, 20.4)          # old values no longer come late
    assert c._external_supply[TRV]["foreign"] is not None


async def test_foreign_evidence_is_forgotten_after_a_day_without_any(world):
    w = world()
    c = w.c
    c._record_external_write(TRV, 20.0)
    c._track_external_supply(TRV, 22.0)
    c._record_external_write(TRV, 20.0)
    w.clock.advance(23 * 3600)
    c._track_external_supply(TRV, 20.0)
    assert c._external_supply[TRV]["foreign"] is not None
    w.clock.advance(2 * 3600)
    c._track_external_supply(TRV, 20.0)
    assert c._external_supply[TRV]["foreign"] is None


async def test_handover_state_is_saved_at_the_start_and_at_the_end(world):
    w = world()
    saves = []
    w.c._save_handover_state = lambda: saves.append((w.c._handover or {}).get("status"))
    w.c.set_active_control(True)
    await w.cycle()
    w.c.set_active_control(False)
    await w.cycle(0)
    await w.cycle(0)
    assert saves == ["pending", "completed"]


# ── Leaving the zone ─────────────────────────────────────────────────────────

async def test_only_our_own_raised_setpoints_are_taken_back(world):
    w = world(trvs=(TRV, TRV2))
    w.c.set_active_control(True)
    w.c.data = await w.c._async_update_data()
    assert w.sp() > 25
    assert w.c.elevated_setpoints() == {TRV: 21.0, TRV2: 21.0}
    w.states[TRV][1]["temperature"] = 24.0       # changed by the user
    assert w.c.elevated_setpoints() == {TRV2: 21.0}
    w.c._device_profiles[TRV2] = DeviceProfile("x", "x", is_active=False)
    assert w.c.elevated_setpoints() == {}
    w.c._device_profiles.clear()
    w.c._active_control = False
    assert w.c.elevated_setpoints() == {}


# ── H2: devices without hvac_action ──────────────────────────────────────────

@pytest.mark.parametrize(("rise", "regime"), [(0.1, "active_heating"), (0.0, None), (-0.1, None)])
async def test_heating_without_hvac_action_needs_the_response_of_the_room(world, rise, regime):
    """Demand alone never counts as delivered heat; the room has to warm up."""
    w = world(learning=True, room=18.0)
    await w.shadow.async_setup()
    for e in (TRV,):
        del w.states[e][1]["hvac_action"]
    w.c.set_active_control(True)
    for i in range(8):
        w.states[T][0] = str(round(18.0 + i * rise, 2))
        z = await w.cycle()
        assert z["_hvac_action"] is None and z["tpi_duty_cycle"] > 0
    assert (w.zr.last_regime == "active_heating") is (regime is not None)
