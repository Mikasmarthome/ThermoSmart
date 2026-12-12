"""The learned rise anticipation also ends the recoveries of the deterministic setpoint law."""
from __future__ import annotations

from datetime import timedelta

import pytest

from custom_components.thermosmart.tpi import CoastSetpoint
from tests.helpers_ha_runtime import FakeStore
from tests.test_switch_safety_handover import T, TRV, TRV2, VALVE, World
from tests.test_setpoint_tpi import deterministic, zone


@pytest.fixture
def world():
    made = []

    def make(**kw):
        made.append(World(**kw))
        return made[-1]
    yield make
    for w in reversed(made):  # stacked patches must be undone last-in, first-out
        w.close()


# ── Law ──────────────────────────────────────────────────────────────────────

class Coast:
    def __init__(self):
        self.l, self.target = CoastSetpoint(), 21.0

    def __call__(self, room, anticipation=0.0):
        return self.l.next(target=self.target, room=room, anticipation=anticipation)


def test_ordinary_law_until_the_anticipated_temperature_reaches_the_target():
    c = Coast()
    assert c(19.0) is None and c(19.5, 1.0) is None
    assert c(20.0, 1.0) == 20.0, "below the room: the valve closes"


@pytest.mark.parametrize(("target", "anticipation", "expected"), [
    (21.0, 0.3, 20.5), (21.0, 0.5, 20.5), (21.0, 0.51, 20.0), (21.0, 2.5, 19.0), (20.3, 0.5, 19.5)])
def test_coasting_setpoint_is_on_the_grid_and_bounded(target, anticipation, expected):
    c = Coast()
    c.target = target
    assert c(target - 0.2, anticipation) == expected


def test_coasting_never_goes_up_again_and_tolerates_a_flickering_slope():
    c = Coast()
    assert c(20.0, 1.2) == 19.5
    assert c(20.4, 0.6) == 19.5
    assert c(20.5, 0.45) == 19.5, "0.05 K short of the target is no reason to heat"
    assert c(20.5, 0.2) is None, "the rise is over"
    assert c(20.5, 0.45) is None, "and it takes a full anticipation to start again"


def test_nothing_is_lowered_at_the_target_or_without_a_rise():
    c = Coast()
    assert c(21.0, 1.0) is None and c(21.5, 1.0) is None and c(21.0) is None and c(20.9) is None


def test_a_new_target_starts_afresh():
    c = Coast()
    assert c(20.0, 1.4) == 19.5
    c.target = 22.0
    assert c(20.0, 1.4) is None
    c.target = 21.0
    assert c(20.0, 1.4) == 19.5
    c.target = 20.5
    assert c(20.2, 0.5) == 20.0, "not the lower command for the old target"


# ── Coordinator ──────────────────────────────────────────────────────────────

async def warming(w, *, start=19.0, cycles=6, step=0.2):
    for k in range(cycles):
        w.states[T][0] = str(round(start + step * k, 2))
        z = await w.cycle()
    return z


async def coasting(world, **kw):
    w = await zone(world, trim=0.0, lead=30.0, room=19.0, phase="baseline", **kw)
    z = await warming(w)
    assert not z["tpi_setpoint_adaptive"] and z["tpi_coef_source"] == "deterministic_baseline"
    return w, z


async def test_learned_lead_ends_a_recovery_of_the_deterministic_law(world):
    w, z = await coasting(world)
    assert z["tpi_anticipation_c"] == pytest.approx(1.2, abs=0.05)
    assert w.sp() == z["trv_setpoint"] == 19.5
    assert not w.zr.setpoint_tpi._window[-1].adaptive
    w.states[T][0] = "21.1"
    for _ in range(6):
        z = await w.cycle()
    assert w.sp() == 21.0, "the rise is over: the plain target"
    w.states[T][0] = "20.1"
    for _ in range(3):
        z = await w.cycle()
    assert w.sp() > 22.0 and z["trv_setpoint"] == pytest.approx(deterministic(z, 20.1), abs=0.25)


@pytest.mark.parametrize("why", ["learning_off", "unconfirmed", "paused", "other_devices"])
async def test_without_a_confirmed_lead_the_command_is_exactly_the_deterministic_one(world, why):
    w = await zone(world, trim=0.0, lead=30.0, room=19.0, phase="baseline")
    m = w.zr.setpoint_tpi
    if why == "learning_off":
        w.c.set_learning_switch(False)
    elif why == "unconfirmed":
        m.lead_trust.confirmed = m.lead_trust.confirmed[:1]
    elif why == "paused":
        m.lead_trust.failures = [w.clock.now_utc()] * 3
        m.lead_trust.pause_until = w.clock.now_utc() + timedelta(days=3)
    else:
        m.devices = "something"
    plain = world(room=19.0)                                       # no Learning at all
    plain.c.set_active_control(True)
    for room in (19.0, 19.2, 19.4, 19.6, 19.8, 20.0, 20.2, 20.4, 20.6, 21.0, 21.0, 21.0, 20.8, 20.6, 20.6, 20.6,
                 20.55, 20.55):
        w.states[T][0] = plain.states[T][0] = str(room)
        z, expected = await w.cycle(), await plain.cycle()
        assert z["trv_setpoint"] == expected["trv_setpoint"] and w.sp() == plain.sp()
        assert z["tpi_duty_cycle"] == expected["tpi_duty_cycle"]
        assert z.get("tpi_anticipation_c") == expected.get("tpi_anticipation_c")


async def test_switching_learning_off_while_coasting_returns_to_the_deterministic_law(world):
    w, _ = await coasting(world)
    w.c.set_learning_switch(False)
    z = await w.cycle()
    assert z["trv_setpoint"] == pytest.approx(
        deterministic(z, 20.0 + 12 * 0.04 * 0.8), abs=0.06) and w.sp() > 24, "the default one at most"
    assert w.c._coast_setpoint.command is None


async def test_a_new_target_ends_coasting(world):
    w, _ = await coasting(world)
    w.c.set_override(23.0)
    z = await w.cycle()
    assert w.sp() > 23.0 and z["trv_setpoint"] > 23.0


async def test_a_lead_does_not_survive_a_gap(world):
    """After a restart nothing is known about the rise: heat as usual."""
    w, _ = await coasting(world)
    w.zr.setpoint_tpi.reset_session()
    w.c._coast_setpoint.reset()
    z = await w.cycle()
    assert "tpi_anticipation_c" not in z
    assert z["trv_setpoint"] == pytest.approx(deterministic(z, 20.0), abs=0.06)


@pytest.mark.parametrize("tolerance", [0.5, 1.0, 2.0])
async def test_a_wide_tolerance_leaves_no_device_below_the_target(world, tolerance):
    w, _ = await coasting(world, cfg={"temp_tolerance": tolerance})
    assert w.sp() == 19.5
    w.states[T][0] = "20.9"
    for _ in range(6):
        await w.cycle()
    assert w.sp() == 21.0 and w.c._lowered_for is None


async def test_the_way_back_is_repeated_until_the_device_reports_it(world):
    w, _ = await coasting(world, cfg={"temp_tolerance": 2.0})
    w.c.set_learning_switch(False)
    w.states[T][0] = "21.0"

    def lost(domain, service, data):
        raise RuntimeError("no answer")
    w.on_call = lost
    await w.cycle()
    assert w.sp() == 19.5 and w.c._lowered_for == 21.0
    w.on_call = None
    await w.cycle()
    assert w.sp() == 21.0
    z = await w.cycle()
    assert w.c._lowered_for is None and "_setpoint_tolerance" not in z


async def test_mixed_zone_closes_its_valves_earlier_too(world):
    kw = dict(trvs=(TRV, TRV2), valve=True, trim=0.0, room=19.0, phase="baseline")
    without = await zone(world, lead=0.0, **kw)
    plain = (await warming(without))["tpi_duty_cycle"]
    assert without.sp(TRV2) > 24
    w = await zone(world, lead=30.0, **kw)
    z = await warming(w)
    ant = z["tpi_anticipation_c"]
    assert ant == pytest.approx(1.2, abs=0.05)
    assert w.sp(TRV) == 21.0 and w.sp(TRV2) == 19.5
    assert z["tpi_duty_cycle"] == pytest.approx(plain - 60 * ant, abs=1.5)
    assert float(w.states[VALVE][0]) < float(without.states[VALVE][0]) - 40


# ── Nothing temporary stays on a device ──────────────────────────────────────

async def test_handover_takes_back_our_lowered_setpoint_once(world):
    w, _ = await coasting(world)
    w.c.set_active_control(False)
    await w.cycle()
    assert [c[3] for c in w.sent("set_temperature")] == [21.0] and w.h()["status"] == "pending"
    await w.cycle()
    assert not w.sent() and w.h()["status"] == "completed" and w.sp() == 21.0
    w.states[TRV][1]["temperature"] = 17.0
    await w.cycle()
    assert not w.sent(), "observation mode"


@pytest.mark.parametrize("what", ["lowered_by_the_user", "other_target", "open_window"])
async def test_handover_raises_nothing_else(world, what):
    w, _ = await coasting(world)
    if what == "lowered_by_the_user":
        w.states[TRV][1]["temperature"] = 17.0
    elif what == "other_target":
        w.c._lowered_for = 20.0
    else:
        w.states["binary_sensor.w"] = ["on", {}]
        w.c.entry.data = {**w.c.entry.data, "window_sensors": ["binary_sensor.w"]}
    before = w.sp()
    w.c.set_active_control(False)
    for _ in range(3):
        await w.cycle()
        assert all(c[3] < 19.5 for c in w.sent("set_temperature"))
    assert w.sp() <= before


async def test_handover_of_a_lowered_device_is_bounded(world):
    w, _ = await coasting(world)
    sent = []

    def lost(domain, service, data):
        if service != "set_temperature":
            return
        sent.append(data)
        raise RuntimeError("no answer")
    w.on_call = lost
    w.c.set_active_control(False)
    for _ in range(6):
        await w.cycle(minutes=1)
    assert len(sent) == 3 and w.h()["status"] == "incomplete"


async def test_an_accepted_command_is_no_confirmation(world):
    w, _ = await coasting(world)
    w.c.set_active_control(False)
    await w.cycle(minutes=1)
    w.states[TRV][1]["temperature"] = 19.5              # accepted, but the device did not take it
    await w.cycle(minutes=1)
    assert [c[3] for c in w.sent("set_temperature")] == [21.0] and w.h()["status"] == "pending"


async def test_a_lowered_setpoint_is_remembered_across_a_restart(world):
    w, _ = await coasting(world, store=FakeStore())
    w.c.set_active_control(False)
    stored = w.c.handover_persist()
    assert stored["lowered_for"] == 21.0
    w2 = world(room=20.0, trv_temp=19.5)
    w2.c.handover_restore(stored)
    w2.c.set_active_control(False)
    for _ in range(2):
        await w2.cycle(minutes=1)
    assert w2.sp() == 21.0


async def test_leaving_a_zone_takes_back_a_lowered_setpoint(world):
    w, _ = await coasting(world)
    assert w.c.elevated_setpoints() == {TRV: 21.0}
    w.states[TRV][1]["temperature"] = 17.0
    assert w.c.elevated_setpoints() == {}, "the user's own value"
