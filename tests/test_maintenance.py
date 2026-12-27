"""Weekly valve maintenance: when it runs, what it sends, how it ends and what must not notice it.

Real coordinator and real dispatch; only Home Assistant's state machine and service registry are
replaced by in-memory thermostats. What a real motor does is not covered here.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from custom_components.thermosmart import maintenance
from custom_components.thermosmart.const import TEMP_FROST_PROTECTION
from tests.helpers import make_coordinator
from tests.test_switch_safety_handover import TRV, TRV2, T, World

_SUNDAY_3AM = datetime(2026, 1, 11, 3, 0, tzinfo=timezone.utc)
_WEEK = timedelta(days=7)
WINDOW = "binary_sensor.window"
OPEN, CLOSED = 28.0, 5.0


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(maintenance, "VALVE_MAINTENANCE_HOLD_SEC", 0.06)
    monkeypatch.setattr(maintenance, "VALVE_MAINTENANCE_CONFIRM_SEC", 0.3)
    monkeypatch.setattr(maintenance, "_TICK_SEC", 0.005)


class Room(World):
    """A warm room nobody heated for a week, with thermostats that report what they do."""

    def __init__(self, *, unused=_WEEK, now=_SUNDAY_3AM, active=True, room=23.0, **kw):
        super().__init__(now=now, room=room, trv_temp=21.0, **kw)
        self.c._now_local = self.clock.now_utc
        for entity in (TRV, TRV2):
            if entity in self.states:
                self.states[entity][1]["hvac_action"] = "idle"
        self.on_call = self.react
        self.c.async_refresh = self.refresh
        self.c.async_request_refresh = self.refresh
        self.c.set_active_control(active)
        if unused is not None:
            self.c._last_heat = now - unused

    def react(self, _domain, service, data):
        if service == "set_temperature":
            attributes = self.states[data["entity_id"]][1]
            if "hvac_action" in attributes:
                attributes["hvac_action"] = (
                    "heating" if data["temperature"] > attributes["current_temperature"] else "idle")

    async def refresh(self):
        self.c.data = await self.c._async_update_data()

    def temps(self, entity=TRV):
        return [c[3] for c in self.calls if c[1] == "set_temperature" and c[2] == entity]

    async def until(self, setpoint, entity=TRV):
        async with asyncio.timeout(5):
            while self.sp(entity) != setpoint:
                await asyncio.sleep(0.002)

    async def end(self):
        await asyncio.wait_for(asyncio.wait({self.c._maintenance_task}), 5)
        await self.settle()
        return self.c.maintenance_snapshot()

    async def settle(self):
        while open_tasks := [t for t in self.tasks if not t.done()]:
            await asyncio.wait_for(asyncio.wait(open_tasks), 5)


@pytest.fixture
def room():
    made = []

    def make(**kw):
        made.append(Room(**kw))
        return made[-1]
    yield make
    for w in reversed(made):
        w.close()


def _after_restart(old, make, *, active=True, **kw):
    """A new session with the stored state (it goes through JSON on disk) and the same devices."""
    stored = json.loads(json.dumps(old.c.handover_persist()))
    new = make(unused=None, active=active, now=old.clock.now_utc(), **kw)
    new.states = old.states
    new.c.handover_restore(stored)
    return new


# ── When ─────────────────────────────────────────────────────────────────────

async def test_an_unused_room_is_moved_in_winter_and_gets_its_setpoint_back(room):
    w = room()
    await w.refresh()
    run = await w.end()
    assert w.temps() == [OPEN, CLOSED, 21.0]
    assert (run["status"], run["reason"], run["devices"], run["setpoint_only"]) == (
        "completed", None, 1, 0)
    assert not w.c.maintenance_open() and not w.c.maintenance_holds()
    w.calls.clear()
    await w.refresh()
    assert w.temps() == [], "once a week, and the setpoint is not repeated"


@pytest.mark.parametrize("kw, prepare", [
    ({"unused": _WEEK - timedelta(minutes=1)}, None),
    ({"unused": None}, None),
    ({"active": False}, None),
    ({"now": _SUNDAY_3AM + timedelta(hours=1)}, None),
    ({"now": _SUNDAY_3AM + timedelta(days=1)}, None),
    ({"cfg": {"valve_maintenance": False}}, None),
    ({"cfg": {"window_sensors": [WINDOW]}}, lambda w: w.states.update({WINDOW: ["on", {}]})),
    ({}, lambda w: w.states[T].__setitem__(0, "unavailable")),
    ({}, lambda w: setattr(w.c, "_last_maintenance", _SUNDAY_3AM - timedelta(days=5))),
])
async def test_no_run(room, kw, prepare):
    w = room(**kw)
    if prepare:
        prepare(w)
    await w.refresh()
    assert w.c._maintenance_task is None
    assert OPEN not in w.temps()


@pytest.mark.parametrize("active", [True, False])
@pytest.mark.parametrize("season", ["summer", "vacation"])
async def test_summer_and_vacation_run_only_with_active_control(room, season, active):
    w = room(unused=None, active=active)
    if season == "summer":
        w.c.set_summer_override(True)
    else:
        w.c.set_mode("vacation")
    await w.settle()
    if w.c._maintenance_task is None:
        await w.refresh()
    if not active:
        assert w.c._maintenance_task is None and OPEN not in w.temps()
        return
    assert (await w.end())["status"] == "completed"
    last = w.temps()[-1]
    assert last == w.sp() == w.c._last_written_setpoints[TRV]
    if season == "summer":
        assert last == TEMP_FROST_PROTECTION


async def test_a_hot_night_still_opens_the_valve(room):
    w = room(room=29.0)
    await w.refresh()
    await w.end()
    assert w.temps()[:2] == [34.0, CLOSED]


@pytest.mark.parametrize("value, heated", [
    ({}, False), ({"trv_setpoint": 24.0}, True),
])
async def test_what_counts_as_heated(room, value, heated):
    w = room()
    before = w.c._last_heat
    w.c._note_heat(w.c.zone_cfg, {
        "fast_room_temp": 23.0, "trv_setpoint": 21.0, "effective_target": 21.0, **value})
    assert (w.c._last_heat != before) is heated


@pytest.mark.parametrize("unknown", [
    {"trv_setpoint": None}, {"fast_room_temp": None, "current_temp": None}])
async def test_only_a_longer_unknown_time_counts_as_heated(room, unknown):
    w = room()
    known = {"fast_room_temp": 23.0, "trv_setpoint": 21.0, "effective_target": 21.0}
    before = w.c._last_heat
    for values, minutes in ((unknown, 59), (known, 5), (unknown, 59), (unknown, 1)):
        w.c._note_heat(w.c.zone_cfg, {**known, **values})
        assert w.c._last_heat == before
        w.clock.advance(minutes * 60)
    w.c._note_heat(w.c.zone_cfg, {**known, **unknown})
    assert w.c._last_heat == w.clock.now_utc()


@pytest.mark.parametrize("late", [(T,), (TRV,), (T, TRV)])
async def test_devices_that_are_late_after_a_restart_do_not_start_the_week_anew(room, late):
    old = room(unused=timedelta(days=3), now=_SUNDAY_3AM - timedelta(days=4))
    new = _after_restart(old, room)
    there = {e: new.states[e] for e in late}
    new.states.update({e: ["unavailable", {}] for e in late})
    await new.refresh()
    new.clock.advance(300)
    new.states.update(there)
    await new.refresh()
    assert new.c._last_heat == old.c._last_heat
    new.clock.advance(4 * 86400)
    await new.refresh()
    assert (await new.end())["status"] == "completed", "7 days, 3 of them before the restart"


async def test_a_heating_thermostat_or_somebody_else_in_control_starts_the_week_anew(room):
    w = room()
    rec = {"fast_room_temp": 23.0, "trv_setpoint": 21.0, "effective_target": 21.0}
    w.states[TRV][1].update(hvac_action="heating", current_temperature=20.0)
    w.c._note_heat(w.c.zone_cfg, rec)
    assert w.c._last_heat == _SUNDAY_3AM
    w.c.set_active_control(False)
    w.c._note_heat(w.c.zone_cfg, rec)
    assert w.c._last_heat is None


# ── The run holds the thermostats, counted from their confirmation ───────────

async def test_no_control_cycle_writes_during_a_run(room):
    w = room()
    await w.refresh()
    for setpoint in (OPEN, CLOSED):
        await w.until(setpoint)
        sent = len(w.calls)
        for _ in range(3):
            await w.refresh()
        assert w.sp() == setpoint and len(w.calls) == sent
    assert (await w.end())["status"] == "completed"


async def test_the_time_counts_from_the_confirmation(room, monkeypatch):
    w = room()
    loop, at = asyncio.get_running_loop(), {}

    def late(domain, service, data):
        at[data["temperature"]] = loop.time()
        if data["temperature"] == OPEN:
            def confirm():
                at["confirmed"] = loop.time()
                w.react(domain, service, data)
            loop.call_later(0.12, confirm)
        else:
            w.react(domain, service, data)
    w.on_call = late
    await w.refresh()
    assert (await w.end())["status"] == "completed"
    assert at[CLOSED] - at["confirmed"] >= 0.05


@pytest.mark.parametrize("step, silent", [("open", OPEN), ("close", CLOSED), ("return", 21.0)])
async def test_without_confirmation_it_is_not_completed(room, step, silent):
    w = room()
    refresh = w.refresh

    def react(domain, service, data):
        if data["temperature"] != silent:
            w.react(domain, service, data)
    w.on_call = react
    if step == "return":                         # the command gets lost on the way
        async def lost():
            await refresh()
            w.states[TRV][1]["temperature"] = CLOSED
        await refresh()
        w.c.async_refresh = lost
    else:
        await refresh()
    run = await w.end()
    assert (run["status"], run["reason"], run["unconfirmed"]) == ("unconfirmed", step, 1)
    if step == "return":
        assert w.c.maintenance_open()
    await refresh()
    assert w.sp() == 21.0, "the next cycle repeats it"


async def test_a_thermostat_without_activity_report_confirms_its_setpoint_only(room):
    w = room()
    del w.states[TRV][1]["hvac_action"]
    await w.refresh()
    run = await w.end()
    assert (run["status"], run["setpoint_only"]) == ("completed", 1)


async def test_a_zone_with_an_unreachable_thermostat_is_incomplete(room):
    w = room(trvs=(TRV, TRV2))
    w.states[TRV2][0] = "unavailable"
    await w.refresh()
    run = await w.end()
    assert (run["status"], run["devices"], run["skipped"]) == ("incomplete", 1, 1)
    assert w.temps(TRV2) == []


@pytest.mark.parametrize("change", [
    {"0": "unavailable"}, {"0": "off"}, {"max_temp": 23.5}, {"min_temp": 22.5}])
async def test_a_thermostat_that_cannot_follow_is_no_success(room, change):
    w = room()
    if "0" in change:
        w.states[TRV][0] = change["0"]
    else:
        w.states[TRV][1].update(change)
    plan = w.c._maintenance_setpoints(TRV)
    assert plan is None


async def test_without_a_reachable_thermostat_nothing_is_sent(room):
    w = room()
    w.states[TRV][0] = "unavailable"
    await w.refresh()
    assert w.c.maintenance_snapshot()["status"] == "no_device" and w.temps() == []


@pytest.mark.parametrize("fail_at, step", [(OPEN, "open"), (CLOSED, "close")])
async def test_a_failed_command_is_named_and_the_setpoint_restored(room, fail_at, step):
    w = room(trvs=(TRV, TRV2))

    def fail(domain, service, data):
        if data["entity_id"] == TRV2 and data["temperature"] == fail_at:
            raise RuntimeError("no answer")
        w.react(domain, service, data)
    w.on_call = fail
    await w.refresh()
    run = await w.end()
    assert (run["status"], run["reason"], run["devices"], run["failed"]) == ("failed", step, 2, 1)
    assert not run["cancelled"] and w.sp(TRV) == w.sp(TRV2) == 21.0


# ── Ended early: always the ordinary setpoint of that moment ─────────────────

_HOW = {
    "window": (lambda w: w.states[WINDOW].__setitem__(0, "on"), "window_open"),
    "sensor": (lambda w: w.states[T].__setitem__(0, "unavailable"), "room_sensor_unavailable"),
    "thermostat": (lambda w: w.states[TRV].__setitem__(0, "unavailable"), "thermostat_unavailable"),
    "somebody": (lambda w: w.states[TRV][1].update(temperature=17.0), "setpoint_changed"),
    "mode": (lambda w: w.c.set_mode("night"), "settings_changed"),
    "learning": (lambda w: w.c.set_learning_switch(False), "settings_changed"),
    "active_control": (lambda w: w.c.set_active_control(False), "stopped"),
}


@pytest.mark.parametrize("step", [OPEN, CLOSED])
@pytest.mark.parametrize("how", _HOW)
async def test_an_early_end_restores_the_setpoint(room, monkeypatch, how, step):
    w = room(cfg={"window_sensors": [WINDOW], "window_open_delay": 0})
    w.states[WINDOW] = ["off", {}]
    monkeypatch.setattr(maintenance, "VALVE_MAINTENANCE_HOLD_SEC", 0.06 if step == CLOSED else 30)
    await w.refresh()
    await w.until(step)
    monkeypatch.setattr(maintenance, "VALVE_MAINTENANCE_HOLD_SEC", 30)
    act, reason = _HOW[how]
    # Into the hold: the confirmation is there, the time is not over.
    await asyncio.sleep(0.02)
    act(w)
    run = await w.end()
    assert run["status"] == "cancelled" and run["cancelled"] and run["reason"] == reason
    if how == "thermostat":
        assert w.sp() == step and w.c.maintenance_open()
        w.states[TRV][0] = "heat"
    if how == "sensor":
        w.states[T][0] = "23.0"
    for _ in range(3):
        await w.refresh()
        await w.settle()
        w.clock.advance(300)
    expected = {"window": CLOSED, "mode": 18.0}.get(how, 21.0)
    assert w.sp() == expected
    assert not w.c.maintenance_open() and w.c._maintenance_task.done()


@pytest.mark.parametrize("active", [True, False])
@pytest.mark.parametrize("step", [OPEN, CLOSED])
async def test_a_crash_leaves_no_valve_open(room, monkeypatch, step, active):
    """The state on disk is from before the first command; the new session writes the setpoint."""
    monkeypatch.setattr(maintenance, "VALVE_MAINTENANCE_HOLD_SEC", 0.06 if step == CLOSED else 30)
    old = room()
    await old.refresh()
    await old.until(step)
    new = _after_restart(old, room, active=active)
    old.c._maintenance_task.cancel()
    await asyncio.wait({old.c._maintenance_task})
    assert new.c.maintenance_snapshot()["status"] == "interrupted"
    assert new.c._last_maintenance == _SUNDAY_3AM, "not again in this week"
    for _ in range(3):
        await new.refresh()
        await new.settle()
        new.clock.advance(300)
    assert new.sp() == 21.0 and not new.c.maintenance_open()
    assert OPEN not in new.temps()


@pytest.mark.parametrize("step", [OPEN, CLOSED])
async def test_unload_and_stop_give_the_setpoint_back_at_once(room, monkeypatch, step):
    monkeypatch.setattr(maintenance, "VALVE_MAINTENANCE_HOLD_SEC", 0.06 if step == CLOSED else 30)
    w = room()
    await w.refresh()
    await w.until(step)
    w.c.async_begin_shutdown()
    await w.c.async_leave_maintenance()
    assert w.sp() == 21.0 and not w.c.maintenance_holds()
    assert w.c.maintenance_snapshot()["status"] == "cancelled"
    new = _after_restart(w, room)
    new.on_call = new.react
    await new.refresh()
    assert new.temps() == [21.0], "nobody waited for the confirmation: once more"


async def test_the_state_is_on_disk_before_the_first_command(room, monkeypatch):
    w = room()
    seen = []

    async def write():
        seen.append((w.temps(), json.loads(json.dumps(w.c.handover_persist()))["maintenance_state"]["due"]))
    monkeypatch.setattr(w.c, "_async_write_handover_state", write)
    await w.refresh()
    await w.end()
    assert seen[0] == ([], {TRV: 21.0})


async def test_a_removed_thermostat_is_not_commanded_after_a_restart(room):
    w = room()
    w.c.maintenance_restore(None, {"due": {"climate.gone": 20.0, TRV: 21.0}, "last_heat": None})
    assert list(w.c._maintenance_due) == [TRV]


async def test_the_forced_return_is_bounded(room):
    w = room()
    w.c._maintenance_due[TRV] = {"before": 21.0, "sent": 0}
    assert w.c.maintenance_return_due(TRV, 5.0, 5.2), "the report may be old"
    assert not w.c.maintenance_return_due(TRV, 5.0, 5.2)
    w.c._maintenance_due[TRV] = {"before": 21.0, "sent": 0}
    assert [w.c.maintenance_return_due(TRV, 5.0, 28.0) for _ in range(5)] == [True] * 3 + [False] * 2


async def test_a_run_that_never_started_does_not_stop_control(room):
    w = room(unused=None)
    w.c.data = await w.c._async_update_data()
    task = asyncio.ensure_future(asyncio.sleep(9))
    w.c._maintenance_task, w.c._maintenance_running = task, True
    task.cancel()
    await asyncio.wait({task})
    w.c.set_mode("night")
    await w.refresh()
    assert w.sp() == 18.0


# ── Nobody else may notice it ────────────────────────────────────────────────

async def test_the_run_is_hidden_from_learning_and_detection_for_an_hour(room):
    w = room(learning=True)
    await w.shadow.async_setup()
    w.c._last_heat = _SUNDAY_3AM - _WEEK
    await w.refresh()
    assert (await w.end())["status"] == "completed"
    cycles = w.zr.cycles
    for value in (24.0, 22.0, 20.0):                              # warm, then a steep fall
        w.clock.advance(600)
        w.states[T][0] = str(value)
        await w.refresh()
        assert w.c.maintenance_affects_room()
        assert not w.c._slope_window_active and w.c._heating_failure_since is None
    assert w.zr.cycles == cycles
    w.clock.advance(3600)
    assert not w.c.maintenance_affects_room()
    await w.refresh()
    assert w.zr.cycles == cycles + 1


@pytest.mark.parametrize("maintained", [True, False])
async def test_cooling_down_after_the_run_is_no_open_window(room, maintained):
    w = room(unused=None, room=25.0)
    w.c._last_maintenance = _SUNDAY_3AM
    if maintained:
        w.c._maintenance_run = {"devices": 1, "started": _SUNDAY_3AM}
    value, seen = 25.0, []
    for _ in range(9):
        await w.refresh()
        seen.append(w.c._slope_window_active)
        w.clock.advance(300)
        value -= 0.8
        w.states[T][0] = str(round(value, 1))
    assert any(seen) is not maintained


async def test_the_warm_thermostat_is_not_calibrated(room):
    offset = "number.offset"
    w = room(cfg={"calibration_entities": [offset]})
    w.states[offset] = ["0", {"min": -10, "max": 10, "step": 0.5}]
    w.c._maintenance_run = {"devices": 1, "started": _SUNDAY_3AM}
    w.states[TRV][1]["current_temperature"] = 25.0
    w.c._last_maintenance = _SUNDAY_3AM
    await w.refresh()
    assert not w.sent("set_value")
    w.clock.advance(3600)
    await w.refresh()
    assert w.sent("set_value")


async def test_the_heat_of_the_run_is_not_the_heat_of_the_room(room):
    w = room()
    await w.refresh()
    await w.end()
    assert w.c._last_heat == _SUNDAY_3AM - _WEEK, "so the room is due again next week"


# ── The last run in the diagnostics, kept across restarts ────────────────────

async def test_a_run_is_shown_and_survives_a_restart(room):
    w = room()
    assert w.c.maintenance_snapshot() is None

    def react(domain, service, data):
        w.clock.advance(4)
        if data["temperature"] in (OPEN, CLOSED):
            assert w.c.maintenance_snapshot()["status"] == "running"
        w.react(domain, service, data)
    w.on_call = react
    await w.refresh()
    expected = {"status": "completed", "reason": None, "started": _SUNDAY_3AM.isoformat(),
                "duration_s": 12.0, "devices": 1, "skipped": 0, "setpoint_only": 0, "failed": 0,
                "unconfirmed": 0, "cancelled": False}
    assert await w.end() == expected
    again = _after_restart(w, room)
    assert again.c.maintenance_snapshot() == expected
    assert again.c._last_heat == _SUNDAY_3AM - _WEEK
    assert _after_restart(again, room).c.maintenance_snapshot() == expected
    assert "climate." not in json.dumps(expected)


@pytest.mark.parametrize("bad", [
    None, 5, {}, {"status": "completed"}, {"status": "x", "started": _SUNDAY_3AM.isoformat()},
    {"status": ["completed"], "started": _SUNDAY_3AM.isoformat()},
    {"status": "completed", "started": 5}, {"status": "completed", "started": "2025-01-12T03:00:00"}])
async def test_a_malformed_stored_run_is_ignored(bad):
    coord = make_coordinator()
    coord.maintenance_restore(bad, bad)
    coord.maintenance_restore(None, {"due": bad, "last_heat": bad})
    assert coord.maintenance_snapshot() is None
    assert not coord.maintenance_open() and coord._last_heat is None


async def test_a_stored_run_never_replaces_a_newer_one(room):
    w = room()
    await w.refresh()
    run = await w.end()
    w.c.maintenance_restore({**run, "status": "failed"})
    assert w.c.maintenance_snapshot() == run
