"""Adaptive setpoint control for setpoint TRVs and mixed zones."""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone

import pytest

from custom_components.thermosmart.const import TPI_COEF_INT_DEFAULT as KP
from custom_components.thermosmart.learning.models import setpoint_tpi as st
from custom_components.thermosmart.learning.models.setpoint_tpi import SetpointSample, SetpointTpiModel
from custom_components.thermosmart.tpi import AdaptiveSetpoint, SetpointDeadband, compute_tpi
from tests.helpers_ha_runtime import FakeStore
from tests.test_switch_safety_handover import T, TRV, TRV2, VALVE, World

T0 = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
OUT = 5.0


@pytest.fixture
def world():
    made = []

    def make(**kw):
        made.append(World(**kw))
        return made[-1]
    yield make
    for w in reversed(made):  # stacked patches must be undone last-in, first-out
        w.close()


# ── Command law ──────────────────────────────────────────────────────────────

class Law:
    def __init__(self, **kw):
        self.l, self.t = AdaptiveSetpoint(), T0
        self.kw = dict(target=21.0, room=21.0, offset=0.0, anticipation=0.0, grid=0.5) | kw

    def __call__(self, minutes=5, **kw):
        self.kw |= kw
        self.t += timedelta(minutes=minutes)
        return self.l.next(self.t, **self.kw)


@pytest.mark.parametrize(("kw", "expected"), [
    ({}, 21.0),
    ({"offset": 1.0}, 22.0),
    ({"offset": -1.0}, 20.0),
    ({"room": 20.0}, 24.0),                         # 1.5 * 1 + 3 * (1 - 0.5)
    ({"room": 20.0, "anticipation": 1.0}, 21.5),    # nearly there: no recovery part any more
    ({"room": 15.0}, 28.0),
    ({"room": 15.0, "target": 18.0}, 26.0),         # at most 8 K above the target
    ({"room": 25.0}, 19.0),                         # at most 2 K below it
    ({"target": 21.3, "room": 21.3}, 21.5),         # always on the grid of the devices
])
def test_command_law(kw, expected):
    assert Law(**kw)() == expected


def test_small_wishes_do_not_move_the_setpoint():
    law = Law(offset=0.5)
    assert law() == 21.5
    for offset in (0.8, 0.2, 0.84, 0.16):
        assert law(minutes=60, offset=offset) == 21.5
    assert law(minutes=60, offset=0.9) == 22.0


def test_one_step_up_waits_but_everything_important_is_sent_at_once():
    law = Law()
    assert law() == 21.0
    assert law(offset=0.5) == 21.0
    assert law(offset=0.5) == 21.0
    assert law(offset=0.5) == 21.5, "a quarter of an hour after the last command"
    assert law(offset=0.0) == 21.0, "down"
    assert law(offset=1.0) == 22.0, "two steps"
    assert law(offset=1.0, target=20.0, room=20.0) == 21.0, "a new target"
    assert law(offset=1.0, target=20.5, room=20.5) == 21.5, "a new target upwards"


def test_coarse_grid_still_reaches_the_target_itself():
    law = Law(grid=1.0, target=20.5, room=20.5)
    assert law() == 20.5
    assert law(minutes=60, offset=0.55) == 20.5
    assert law(minutes=60, offset=0.65) == 21.5


# ── Model ────────────────────────────────────────────────────────────────────

class Feed:
    """A zone whose TRV needs ``needs`` K of setpoint offset per K of outdoor difference."""

    def __init__(self, needs=0.04, base_error=0.2, over=0.1, commands=40, m=None):
        self.m = m or SetpointTpiModel()
        self.m.may_pulse = False                                   # smooth commands; pulses: test_control_optimization
        self.t, self.out, self.needs = T0, OUT, needs
        self.base_error, self.over, self.commands = base_error, over, commands

    def cycle(self, target, room, *, setpoint=None, adaptive=None, recovering=False, disturbed=False, **kw):
        p = self.m.parameters(self.t)
        adaptive = p.adaptive if adaptive is None else adaptive
        off = self.m.offset(p.trim, target, self.out) if adaptive else 0.0
        if setpoint is None:
            setpoint = target + self.needs * (target - self.out) - (target - room)
        r = self.m.observe(SetpointSample(**{**dict(
            ts=self.t, target=target, room=room, fast=room, outdoor=self.out, setpoint=setpoint, offset_k=off,
            anticipation_k=0.0, adaptive=adaptive, commands=self.commands / 288, recovering=recovering,
            disturbed=disturbed), **kw}))
        self.t += timedelta(minutes=5)
        return r

    def error(self, target):
        """Error that remains with the controller in use."""
        p = self.m.parameters(self.t)
        return ((self.needs - p.trim) * (target - self.out) / 2.5) if p.adaptive else self.base_error

    def day(self, *, hold=None, **kw):
        for _ in range(60):                                        # night, 5 h
            self.cycle(18.0, 18.0 - self.error(18.0))
        room = 18.0
        while room < 21.0 + self.over:
            self.cycle(21.0, room, recovering=True, setpoint=24.0)
            room += 0.1
        for _ in range(18):
            self.cycle(21.0, 21.0 + self.over, setpoint=21.0)
        while self.t.hour or self.t.minute:
            e = self.error(21.0) if hold is None else hold
            self.cycle(21.0, 21.0 - e, **kw)

    def days(self, n, **kw):
        for _ in range(n):
            self.day(**kw)
        return self


def active(**kw):
    f = Feed(**kw)
    while f.m.phase == "baseline" and f.t < T0 + timedelta(days=12):
        f.day()
    assert f.m.phase == "active"
    return f


def test_baseline_is_measured_before_anything_is_applied():
    f = Feed().days(3)
    assert f.m.phase == "baseline" and not f.m.parameters(f.t).adaptive, "three complete days first"
    f.day()
    assert f.m.phase == "active" and f.m.parameters(f.t).adaptive
    assert f.m.base["rms"] == pytest.approx(0.2, abs=0.01)
    assert f.m.base["commands"] == pytest.approx(40, rel=0.05)
    # 0.75 of what the deterministic controller needed, and perhaps a first step already.
    assert 0.75 * 0.04 - 0.001 <= f.m.trim <= 0.04


def test_trim_converges_and_a_settled_room_stays():
    f = active(needs=0.08).days(10)
    assert f.m.trim == pytest.approx(0.08, abs=0.004)
    trim = f.m.trim
    f.days(5)
    assert f.m.trim == pytest.approx(trim, abs=0.003) and f.m.phase == "active"
    assert f.m.diagnostics(f.t)["recent_error_k"] < 0.05


def test_a_step_keeps_the_results_behind_the_recent_error():
    f = active(needs=0.10)
    f.m.trim, f.m.changed_at, f.m.trial = 0.06, f.t, None
    while f.m.trim == 0.06:
        before = f.m.diagnostics(f.t)
        f.cycle(21.0, 21.0 - f.error(21.0))
    after = f.m.diagnostics(f.t)
    assert before["windows"] >= 6 and after["windows"] == 0, "the step starts the windows again"
    assert after["recent_error_results"] >= before["recent_error_results"] >= 12
    assert after["recent_error_meaningful"] is True


def test_recent_error_is_meaningful_from_twelve_results_of_three_days():
    f = Feed()
    now = T0 + timedelta(days=5)
    old = [(now - timedelta(days=3, hours=1), 0.9, 15.0)] * 20
    for n, error, meaningful in ((0, None, False), (11, 0.2, False), (12, 0.2, True)):
        f.m.results = old + [(now - timedelta(hours=h), 0.2, 15.0) for h in range(n, 0, -1)]
        d = f.m.diagnostics(now)
        assert (d["recent_error_k"], d["recent_error_results"], d["recent_error_meaningful"]) == (
            error, n, meaningful)


def test_trim_may_become_negative():
    assert active(needs=-0.03).days(9).m.trim == pytest.approx(-0.03, abs=0.005)


def test_trim_moves_in_small_steps_with_a_day_of_observation_between():
    f = active(needs=0.10)
    f.m.trim, f.m.changed_at, f.m.trial = 0.06, f.t, None
    steps, before = [(f.t, 0.0)], 0.06
    for _ in range(3 * 288):
        f.cycle(21.0, 21.0 - f.error(21.0))
        if f.m.trim != before:
            steps.append((f.t, f.m.trim - before))
            before = f.m.trim
    assert len(steps) >= 3 and f.m.phase == "active"
    assert steps[1][1] == pytest.approx(st.TRIM_MAX_STEP)
    assert all(abs(s) <= st.TRIM_MAX_STEP + 1e-9 for _, s in steps)
    assert all(b[0] - a[0] >= timedelta(hours=20) for a, b in zip(steps, steps[1:]))


def test_a_good_baseline_stays_deterministic():
    f = Feed(base_error=0.08, over=0.1).days(12)
    assert f.m.phase == "baseline" and f.m.parameters(f.t).reason == "learning"
    f = Feed(base_error=0.08, over=0.6).days(6)
    assert f.m.phase == "active", "its overshoot is worth improving"
    assert f.m.parameters(f.t).lead_min > 0


def test_lead_is_learned_and_offered_before_the_adaptation_starts():
    f = Feed(over=0.6).days(3)
    p = f.m.parameters(f.t)
    assert f.m.phase == "baseline" and not p.adaptive
    assert 0 < p.lead_min == f.m.lead <= 60.0
    before = f.m.lead
    f.day()
    assert f.m.phase == "active" and f.m.lead >= before, "it goes on from there"


@pytest.mark.parametrize("kw", [
    {"disturbed": True}, {"outdoor": None}, {"outdoor": 17.0}])
def test_unsuitable_cycles_never_start_the_adaptation(kw):
    f = Feed()
    for _ in range(8):
        f.day(**kw)
    usable = [x for x in f.m.windows if x.estimate is not None]
    assert len({x.ts.date() for x in usable if x.ts.hour > 8}) == 0
    assert all(x.ts.hour < 8 for x in usable)


def test_falling_room_with_demand_is_no_estimate():
    f = Feed()
    while not f.m.windows:
        f.cycle(21.0, 20.8)
    assert f.m.windows[-1].estimate is not None
    for k in range(24):
        f.cycle(21.0, 20.8 - 0.03 * k)
    assert len(f.m.windows) == 3 and not any(x.estimate for x in f.m.windows[1:])


def test_clearly_worse_than_the_baseline_ends_it_at_once():
    f = active()
    f.days(2)
    hours = 0
    for _ in range(60):
        f.cycle(18.0, 18.0)
    while f.m.phase == "active" and hours < 24:
        f.cycle(21.0, 20.55)
        hours += 1 / 12
    assert f.m.phase == "baseline" and f.m.last_end == "worse"
    assert hours <= 2 + st.HARM_WINDOWS + 1.5
    assert not f.m.parameters(f.t).adaptive
    assert f.m.parameters(f.t).reason == "paused:worse"
    f.days(2)
    assert f.m.phase == "baseline", "paused"


def test_more_overshoot_than_before_ends_it():
    f = active(over=0.1)
    f.over = 0.9
    f.days(5)
    assert f.m.last_end == "worse"


def test_repeated_failures_pause_longer():
    f, pauses = Feed(), []
    for _ in range(3):
        while f.m.phase == "baseline":
            f.day()
        f.m._end(f.t, "worse")
        pauses.append((f.m.trust.pause_until - f.t).days)
        if len(pauses) == 2:
            f.days(5)
            assert f.m.phase == "baseline", "enough evidence again, but paused"
    assert pauses == [3, 6, 30]


def test_steps_without_effect_mean_that_no_heat_is_available():
    f = active()
    trims = []
    for _ in range(12):
        f.day(hold=0.2)                                            # whatever the setpoint says
        trims.append(f.m.trim)
        if f.m.phase == "baseline":
            break
    assert f.m.last_end == "no_effect" and max(trims) < 0.1


def test_no_benefit_ends_it_for_a_month():
    f = active()
    while f.m.phase == "active" and f.t < T0 + timedelta(days=25):
        f.day(hold=0.19 if f.t.day % 2 else -0.19)
    assert f.m.last_end in ("no_benefit", "no_effect")
    f = active()
    f.m.results = []
    f.m.results = [(f.t, 0.19, 16.0)] * 20
    f.m.started = f.t - timedelta(days=7)
    f.m._judge(f.t)
    assert f.m.last_end == "no_benefit"
    assert (f.m.trust.pause_until - f.t).days == st.PAUSE_NO_BENEFIT_D


def test_too_many_commands_end_it_unless_the_room_is_clearly_better():
    f = active(needs=0.03, commands=45)
    f.m.base["rms"] = 0.13
    f.commands = 60
    f.days(5)
    assert f.m.phase == "active"
    f.error = lambda target: 0.12                                  # hardly better
    f.days(6)
    assert f.m.phase == "baseline" and f.m.last_end == "commands"


def test_a_few_commands_are_free_and_there_is_an_upper_limit():
    f = active(needs=0.04, commands=10)
    f.commands = st.COMMANDS_FREE - 5
    f.error = lambda target: 0.11
    f.days(10)
    assert f.m.phase == "active"
    f.error = lambda target: 0.0
    f.commands = st.CLEAR_COMMANDS + 5
    f.days(5)
    assert f.m.last_end == "commands"


def test_unconfirmed_values_are_not_applied_and_the_baseline_starts_again():
    f = active().days(3)
    trim = f.m.trim
    f.t += timedelta(days=40)
    assert f.m.parameters(f.t).reason == "unconfirmed" and f.m.trim == trim
    f.cycle(21.0, 20.8)
    assert f.m.phase == "baseline" and f.m.last_end == "expired"
    f.days(5)
    assert f.m.phase == "active", "no failure: no pause"


def baseline_recovery(m, t, top, *, again):
    """Deterministic law: heat up, end it at ``top``, then raise the setpoint again or hold."""
    for _ in range(40):
        m.observe(sample(t, 18.0, 18.0, 18.0))
        t += timedelta(minutes=5)
    room = 18.0
    while room < top:
        room = min(top, room + 0.2)
        m.observe(sample(t, 21.0, room, 28.0))
        t += timedelta(minutes=5)
    for k in range(40):
        m.observe(sample(t, 21.0, top if k < 6 else min(21.5, top + 0.1 * (k - 5)) if again else top,
                         21.0 if k < 6 or not again else 24.0))
        t += timedelta(minutes=5)
    return t


def sample(t, target, room, setpoint, adaptive=False):
    return SetpointSample(ts=t, target=target, room=room, fast=room, outdoor=OUT, setpoint=setpoint,
                          offset_k=0.0, anticipation_k=0.0, adaptive=adaptive)


def test_heating_again_ends_the_recovery_and_a_short_one_shortens_the_lead():
    m = SetpointTpiModel()
    m.lead = 30.0
    t = baseline_recovery(m, T0, 20.5, again=True)
    assert [round(o, 2) for _, o, *_ in m.recoveries] == [-0.5], "the second rise is not its peak"
    assert m.lead == 25.0
    baseline_recovery(m, t, 21.6, again=False)
    assert round(m.recoveries[-1][1], 2) == 0.6 and m.lead > 25.0


@pytest.mark.parametrize(("adaptive", "expected"), [(False, -0.4), (True, 0.2)])
def test_what_belongs_to_a_recovery(adaptive, expected):
    """The warmest reading before the law heats again; the adaptive law moves its setpoint all the time."""
    m, t = SetpointTpiModel(), T0
    rooms = [18.0] * 20 + [18.0 + 0.2 * k for k in range(14)] + [20.6] * 3 + [20.4] * 3
    cut = len(rooms) - 5
    setpoints = [28.0] * cut + [20.5] * 5
    rooms += [20.4 + 0.1 * k for k in range(9)] + [21.2] * 25
    setpoints += [24.0] * 34
    for k, (room, setpoint) in enumerate(zip(rooms, setpoints)):
        m.observe(sample(t, 18.0 if k < 20 else 21.0, room, setpoint, adaptive))
        t += timedelta(minutes=5)
    assert [round(o, 2) for _, o, *_ in m.recoveries] == [expected]


def test_setpoint_raised_all_the_time_is_one_recovery():
    """An ordinary raise without an end in between is the recovery itself."""
    m, t = SetpointTpiModel(), T0
    for k in range(90):
        room = 18.0 if k < 20 else min(21.4, 18.0 + 0.1 * (k - 20))
        m.observe(sample(t, 18.0 if k < 20 else 21.0, room, 28.0))
        t += timedelta(minutes=5)
    assert [round(o, 2) for _, o, *_ in m.recoveries] == [0.4]


def test_gap_starts_a_new_observation():
    f = Feed()
    for _ in range(30):
        f.cycle(21.0, 20.8)
    since = f.m._since
    f.t += timedelta(minutes=20)
    f.cycle(21.0, 20.8)
    assert f.m._since != since and len(f.m._window) == 1


def test_other_devices_start_with_their_own_baseline():
    f = active()
    f.m.use_devices(["a"], f.t)
    trim = f.m.trim
    assert f.m.fits(["a"]) and not f.m.fits(["b"])
    assert f.m.use_devices(["b"], f.t) is False
    assert f.m.use_devices(["a"], f.t + timedelta(hours=1)) and f.m.trim == trim, "only for a moment"
    assert f.m.use_devices(["b"], f.t + timedelta(hours=2)) is False
    assert f.m.use_devices(["b"], f.t + timedelta(hours=20)) is False and f.m.phase == "active"
    assert f.m.use_devices(["b"], f.t + timedelta(hours=27))
    assert f.m.phase == "baseline" and f.m.trim == 0.0 and f.m.fits(["b"])


def test_round_trip_in_the_middle_of_a_trial():
    f = active(needs=0.08).days(1)
    f.m.use_devices(["x"], f.t)
    state = json.loads(json.dumps(f.m.serialize()))
    m = SetpointTpiModel()
    assert f.m.trial and m.restore(state)
    assert m.serialize() == f.m.serialize() and m.parameters(f.t) == f.m.parameters(f.t)


@pytest.mark.parametrize("change", [
    {"version": 9}, {"trim": float("nan")}, {"trim": 3}, {"trim": True}, {"phase": "x"}, {"lead": -1},
    {"base": {}}, {"base": {"rms": "a", "commands": 1}}, {"started": None}, {"changed_at": "x"},
    {"windows": [[1, 2, 3, 4]]}, {"windows": [1]}, {"windows": 5}, {"results": [[T0.isoformat(), None]]},
    {"days": [[1, 2, 3]]}, {"days": [["2026-01-01", -1, 3]]}])
def test_invalid_state_starts_from_the_beginning(change):
    f = active()
    m = SetpointTpiModel()
    assert m.restore({**f.m.serialize(), **change}) is False
    assert m.phase == "baseline" and not m.parameters(f.t).adaptive and m.trim == 0.0 and not m.windows
    f.m = m
    f.days(5)                                                      # and it works from there
    assert m.phase == "active"


def test_offset_and_valve_coefficient_are_bounded():
    m = SetpointTpiModel()
    assert m.offset(0.25, 21.0, -10.0) == st.OFFSET_MAX_K
    assert m.offset(-0.1, 25.0, -20.0) == -st.OFFSET_MAX_K
    assert m.offset(0.1, 20.0, 25.0) == 0.0, "warmer outside"
    assert m.valve_hold(0.0) == 0.01 and m.valve_hold(0.02) == pytest.approx(0.022)
    assert m.valve_hold(0.25) == 0.06 and m.valve_hold(-0.1) == 0.0


# ── Coordinator ──────────────────────────────────────────────────────────────

async def zone(world, *, trim=0.05, lead=0.0, room=21.0, trvs=(TRV,), phase="active", valve=False,
               store=None, cfg=None):
    w = world(learning=True, room=room, trvs=trvs, store=store, cfg=cfg, trv_temp=20.0)
    if valve:
        w.states[VALVE] = ["20", {"min": 0, "max": 100}]
        w.c._auto_valve_map = {TRV: VALVE}
    await w.shadow.async_setup()
    prepare(w, trim, lead, phase)
    w.c.set_active_control(True)
    return w


def prepare(w, trim, lead=0.0, phase="active"):
    m, now = w.zr.setpoint_tpi, w.clock.now_utc()
    m.trim, m.lead, m.phase = trim, lead, phase
    m.base = {"rms": 0.2, "overshoot": 0.3, "commands": 40.0, "delta": 16.0}
    m.started = m.changed_at = now - timedelta(days=1)
    for trust in (m.trust, m.lead_trust):
        trust.confirmed = [now - timedelta(days=d) for d in (3, 2, 1)]
    return m


def deterministic(z, room, target=21.0):
    duty = compute_tpi(target, room, z["outdoor_temp"], KP, 0.01)
    return target + 8 * duty / 100


async def test_learned_offset_reaches_the_device_and_is_reported(world):
    w = await zone(world)
    z = await w.cycle()
    offset = 0.05 * (21.0 - z["outdoor_temp"])
    expected = round((21.0 + offset) * 2) / 2
    assert w.sp() == expected == z["trv_setpoint"] != 21.0
    assert z["tpi_setpoint_adaptive"] and z["tpi_coef_source"] == "adaptive_setpoint"
    assert z["tpi_setpoint_offset_c"] == pytest.approx(offset)
    assert z["tpi_setpoint_adaptation"]["applied"]
    assert z["tpi_duty_cycle"] == pytest.approx((expected - 21.0) / 8 * 100, abs=0.06)
    sample = w.zr.setpoint_tpi._window[-1]
    assert sample.adaptive and sample.setpoint == expected and sample.commands == 1.0
    await w.cycle()
    assert not w.sent("set_temperature") and w.zr.setpoint_tpi._window[-1].commands == 0.0


async def test_anticipation_ends_the_recovery_early(world):
    w = await zone(world, trim=0.0, lead=30.0, room=19.0)
    for k in range(6):
        w.states[T][0] = str(round(19.0 + 0.2 * k, 1))
        z = await w.cycle()
    assert z["tpi_anticipation_c"] == pytest.approx(1.2, abs=0.05)
    assert w.sp() <= 21.5 and not w.zr.setpoint_tpi._window[-1].recovering


@pytest.mark.parametrize(("learning", "active"), [(True, False), (False, True), (False, False)])
async def test_without_both_switches_nothing_learned_is_used_or_trained(world, learning, active):
    w = await zone(world, trim=0.1, lead=20.0)
    await w.cycle()
    w.c.set_learning_switch(learning)
    w.c.set_active_control(active)
    state, band = w.zr.setpoint_tpi.serialize(), SetpointDeadband()
    for room in (20.6, 20.4, 20.2):
        w.states[T][0] = str(room)
        z = await w.cycle()
        assert z["trv_setpoint"] == pytest.approx(band.next(21.0, deterministic(z, room)), abs=0.06)
        assert not z["tpi_setpoint_adaptive"] and z["tpi_coef_source"] == "deterministic_baseline"
        assert "_setpoint_tolerance" not in z and w.c._adaptive_setpoint.command is None
    assert w.zr.setpoint_tpi.serialize() == state and w.zr.setpoint_tpi._last is None
    w.c.set_active_control(True)
    w.c.set_learning_switch(True)
    assert (await w.cycle())["tpi_setpoint_adaptive"], "kept and used again"


async def test_switching_learning_off_during_a_cycle_sends_no_adaptive_setpoint(world):
    w = await zone(world, trim=0.1)
    orig = w.c._async_manage_temp_source

    async def toggled(cfg, rec):
        await orig(cfg, rec)
        w.c.set_learning_switch(False)
    w.c._async_manage_temp_source = toggled
    z = await w.cycle()
    assert z["cycle_obsolete"] and not w.sent("set_temperature")
    w.c._async_manage_temp_source = orig
    await w.cycle()
    assert w.sp() == 21.0


async def test_without_an_outdoor_temperature_the_offset_is_that_of_a_mild_day(world):
    w = await zone(world, trim=0.1)

    async def weather():
        return {"weather_condition": "cloudy"}
    w.c.weather_engine.async_get_data = weather
    z = await w.cycle()
    assert z["tpi_setpoint_offset_c"] == pytest.approx(0.1 * (21.0 - 10.0)) and w.sp() == 22.0


@pytest.mark.parametrize(("step", "applied"), [(0.1, True), (0.5, True), (1.0, True), (2.0, False)])
async def test_coarse_devices(world, step, applied):
    w = await zone(world, trim=0.1)
    w.states[TRV][1]["target_temp_step"] = step
    z = await w.cycle()
    assert z["tpi_setpoint_adaptive"] is applied
    if applied:
        assert (w.sp() - 21.0) % max(step, 0.5) == 0
    else:
        assert z["tpi_setpoint_adaptation"]["reason"] == "setpoint_steps_too_coarse"


@pytest.mark.parametrize("stored", [None, 0.1, 2.0])
async def test_a_target_change_of_half_a_degree_arrives(world, stored):
    """In a warm room nothing but the new target moves the setpoint. ``stored``: the tolerance older
    versions could be given; it stays in the entry and is ignored."""
    w = world(room=21.5, trv_temp=20.0, cfg=None if stored is None else {"temp_tolerance": stored})
    w.c.set_learning_switch(False)
    w.c.set_active_control(True)
    await w.cycle()
    assert w.sp() == 21.0
    for target in (21.5, 21.0):
        w.c.set_override(target)
        await w.cycle()
        assert w.sp() == target


@pytest.mark.parametrize("learned", [True, False])
@pytest.mark.parametrize("stored", [0.1, 1.0, 2.0])
async def test_a_stored_tolerance_of_older_versions_changes_nothing(world, stored, learned):
    async def run(cfg):
        w = await zone(world, trim=0.1, cfg=cfg)
        w.c.set_learning_switch(learned)
        seen = []
        for room in (19.0, 19.6, 20.2, 20.6, 20.9, 21.0, 21.2, 21.1, 20.9, 20.7, 20.6, 20.8):
            w.states[T][0] = str(room)
            z = await w.cycle()
            assert z["tpi_setpoint_adaptive"] is learned
            seen.append((z["trv_setpoint"], w.sent("set_temperature")))
        return seen
    assert await run({"temp_tolerance": stored}) == await run(None)


# ── Devices that report another setpoint than the one they were sent ─────────

EIGHT_HOURS = 96


def answers(w, report):
    """The device stores ``report(sent)`` instead of what it was sent; None: the command got lost."""
    inner = w.c.hass.services.async_call

    async def call(domain, service, data=None, **kw):
        before = w.sp()
        await inner(domain, service, data, **kw)
        if service == "set_temperature":
            told = report(data["temperature"])
            w.states[TRV][1]["temperature"] = before if told is None else told
    w.c.hass.services.async_call = call


async def commands(w, cycles):
    """The setpoint commands of each cycle, five minutes apart."""
    sent = []
    for _ in range(cycles):
        await w.cycle()
        sent.append([c[3] for c in w.sent("set_temperature")])
    return sent


def warm(world, target=21.0, **kw):
    """Without learning, the room just above the target: the setpoint is the target itself."""
    w = world(room=target + 0.1, **kw)
    w.c.set_learning_switch(False)
    w.c.set_active_control(True)
    w.c.set_override(target)
    return w


@pytest.mark.parametrize("learned", [True, False])
async def test_a_device_that_rounds_up_is_not_sent_the_same_command_forever(world, learned):
    w = await zone(world, room=21.1)
    w.c.set_learning_switch(learned)
    answers(w, lambda sent: sent + 0.2)
    sent = await commands(w, EIGHT_HOURS)
    assert sent[0], "the first command is sent"
    assert sum(map(len, sent)) <= 10


@pytest.mark.parametrize("target", [16.0, 17.5, 21.0, 22.5])
async def test_whole_degrees_fahrenheit_do_not_repeat_the_command_forever(world, target):
    """Home Assistant shows thermostats in whole degrees Fahrenheit: 21.0 °C = 69.8 is reported as 70."""
    w = warm(world, target)
    w.c.hass.config.units.temperature_unit = "°F"
    w.states[T][1]["unit_of_measurement"] = "°C"
    w.states[TRV][1].update(temperature=60 if target > 20 else 70, min_temp=41, max_temp=95,
                            current_temperature=round(target * 1.8 + 32))
    answers(w, lambda sent: math.floor(sent + 0.5))
    sent = await commands(w, EIGHT_HOURS)
    assert sent[0] == [pytest.approx(target * 1.8 + 32)]
    assert sum(map(len, sent)) <= 10


async def test_a_device_that_rounds_down_to_whole_degrees_is_not_sent_the_same_command_forever(world):
    w = warm(world, 21.5)
    answers(w, math.floor)
    sent = await commands(w, EIGHT_HOURS)
    assert sent[0] == [21.5] and w.sp() == 21
    assert sum(map(len, sent)) <= 10


async def test_a_lost_command_is_repeated_in_every_cycle(world):
    w = warm(world)
    answers(w, lambda sent: None)
    assert await commands(w, 24) == [[21.0]] * 24


async def test_a_small_correction_that_got_lost_still_arrives(world):
    """Half a degree could be the rounding of the device, so the pauses grow, but it never ends."""
    w = warm(world, 21.5, trv_temp=21.0)
    away = [True]
    answers(w, lambda sent: None if away[0] else sent)
    first = await commands(w, 12)
    assert first[:3] == [[21.5]] * 3
    away[0] = False
    await commands(w, 12)
    assert w.sp() == 21.5


async def test_a_failed_command_is_repeated_in_every_cycle(world):
    w = warm(world, 21.5, trv_temp=21.0)

    def refuse(domain, service, data):
        raise RuntimeError("device rejected the command")
    w.on_call = refuse
    assert await commands(w, 24) == [[21.5]] * 24


async def test_a_leftover_boost_is_released_and_sent_only_once(world):
    w = warm(world, trv_temp=21.4)
    assert await commands(w, 3) == [[21.0], [], []]
    assert w.sp() == 21.0


async def test_a_new_target_is_sent_at_once_while_a_repetition_waits(world):
    w = warm(world, 21.5)
    answers(w, math.floor)
    await commands(w, 24)
    for target in (22.0, 22.5):
        w.c.set_override(target)
        w.states[T][0] = str(target + 0.1)
        assert await commands(w, 1) == [[target]]


async def test_another_command_in_between_ends_the_wait(world):
    """A window was open, but the thermostat has not reported its frost setpoint yet."""
    contact = "binary_sensor.window"
    w = warm(world, 21.5, cfg={"window_sensors": [contact], "window_open_delay": 0, "window_close_delay": 0})
    w.states[contact] = ["off", {}]
    answers(w, lambda sent: 21)
    await commands(w, 24)
    w.states[contact][0] = "on"
    assert await commands(w, 1) == [[5.0]]
    w.states[contact][0] = "off"
    assert await commands(w, 1) == [[21.5]]


async def test_a_change_at_the_device_is_corrected_at_once_every_time(world):
    w = warm(world, 21.5)
    answers(w, math.floor)
    await commands(w, 24)
    for changed in (22.0, 23.0, 19.0, 22.0):
        w.states[TRV][1]["temperature"] = changed
        assert await commands(w, 1) == [[21.5]], changed
        assert w.sp() == 21


async def test_the_same_change_at_an_exact_device_is_corrected_at_once_every_time(world):
    w = warm(world)
    await commands(w, 2)
    for _ in range(3):
        w.states[TRV][1]["temperature"] = 21.5
        assert await commands(w, 2) == [[21.0], []]
        await commands(w, 24)


CONTACT = "binary_sensor.window"


async def window_open(world, frost=7.5, **kw):
    """The window is open and the frost setpoint not sent yet."""
    w = warm(world, 21.5, cfg={"window_sensors": [CONTACT], "window_open_delay": 0, "window_close_delay": 0,
                               "window_open_temp": frost}, **kw)
    w.states[CONTACT] = ["off", {}]
    await commands(w, 2)
    w.states[CONTACT][0] = "on"
    return w


@pytest.mark.parametrize("rounds", [math.floor, math.ceil])
async def test_an_open_window_does_not_repeat_the_command_forever(world, rounds):
    w = await window_open(world)
    answers(w, rounds)
    sent = await commands(w, EIGHT_HOURS)
    assert sent[0] == [7.5] and w.sp() == rounds(7.5)
    assert 2 <= sum(map(len, sent)) <= 10


async def test_window_open_and_close_are_sent_at_once_while_a_repetition_waits(world):
    w = await window_open(world)
    answers(w, math.floor)
    for _ in range(3):
        w.states[CONTACT][0] = "on"
        assert (await commands(w, 24))[0] == [7.5]
        w.states[CONTACT][0] = "off"
        assert (await commands(w, 24))[0] == [21.5]


async def test_a_change_at_the_device_while_the_window_is_open_is_corrected_at_once(world):
    w = await window_open(world)
    answers(w, math.floor)
    await commands(w, 24)
    for changed in (8.0, 21.0, 5.0):
        w.states[TRV][1]["temperature"] = changed
        assert await commands(w, 1) == [[7.5]], changed


async def test_a_lost_window_command_is_repeated_in_every_cycle(world):
    w = await window_open(world)
    answers(w, lambda sent: None)
    assert await commands(w, 24) == [[7.5]] * 24


async def test_a_failed_window_command_is_repeated_in_every_cycle(world):
    w = await window_open(world)
    w.states[TRV][1]["temperature"] = 7.0

    def refuse(domain, service, data):
        raise RuntimeError("device rejected the command")
    w.on_call = refuse
    assert await commands(w, 24) == [[7.5]] * 24


async def test_an_exact_device_that_loses_the_window_setpoint_gets_it_back_at_once(world):
    w = await window_open(world)
    for _ in range(3):
        w.states[TRV][1]["temperature"] = 7.0
        assert await commands(w, 2) == [[7.5], []]
        await commands(w, 24)


async def test_other_trvs_stay_deterministic(world):
    w = await zone(world, trim=0.1)
    w.zr.setpoint_tpi.devices = "something"
    z = await w.cycle()
    assert not z["tpi_setpoint_adaptive"] and z["tpi_setpoint_adaptation"]["reason"] == "other_devices"
    assert w.zr.setpoint_tpi._last is None, "not observed either"


@pytest.mark.parametrize("what", ["failed", "missing"])
async def test_a_command_that_did_not_arrive_is_a_disturbance(world, what):
    w = await zone(world, trvs=(TRV, TRV2))
    if what == "missing":
        w.states[TRV2][0] = "unavailable"
    else:
        def fail(domain, service, data):
            if data.get("entity_id") == TRV2:
                raise RuntimeError("no answer")
        w.on_call = fail
    await w.cycle()
    assert w.zr.setpoint_tpi._window == [] and w.zr.setpoint_tpi._last is not None


async def test_learned_state_survives_a_restart(world):
    store = FakeStore()
    w = await zone(world, store=store)
    w.zr.setpoint_tpi.use_devices([f"{TRV}:False"], w.clock.now_utc())
    w.shadow._runtime.mark_dirty()
    await w.shadow.async_unload()
    w2 = world(learning=True, room=21.0, store=store)
    w2.clock.advance(3600)
    await w2.shadow.async_setup()
    w2.c.set_active_control(True)
    z = await w2.cycle()
    assert z["tpi_setpoint_adaptive"] and z["tpi_setpoint_adaptation"]["trim_k_per_k"] == 0.05


async def test_a_broken_store_never_stops_heating(world):
    w = await zone(world)
    w.zr.setpoint_tpi.parameters = None
    z = await w.cycle()
    assert not z["tpi_setpoint_adaptive"] and w.sp() == 21.0


# ── Mixed zones ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("learning", [True, False])
async def test_mixed_zone_gives_each_device_its_own_command(world, learning):
    """Without adaptation: valves as before, setpoint TRVs like in any other zone."""
    w = await zone(world, trvs=(TRV, TRV2), valve=True, phase="baseline", room=20.0)
    w.c.set_learning_switch(learning)
    z = await w.cycle()
    assert w.sp(TRV) == 21.0, "its opening is commanded, so its setpoint stays the target"
    assert w.sp(TRV2) == round(deterministic(z, 20.0) * 2) / 2 > 24
    duty = compute_tpi(21.0, 20.0, z["outdoor_temp"], KP, 0.01)
    assert z["tpi_duty_cycle"] == duty and float(w.states[VALVE][0]) == round(duty)
    w.states[T][0] = "21.1"
    z = await w.cycle()
    assert w.sp(TRV) == w.sp(TRV2) == 21.0, "no boost at the target"


async def test_mixed_zone_shares_one_adaptation(world):
    w = await zone(world, trvs=(TRV, TRV2), valve=True, trim=0.05)
    w.zr.valve_tpi.hold = 0.05
    z = await w.cycle()
    assert z["tpi_coef_ext"] == round(0.01 + 0.6 * 0.05, 5), "not the parameters of a valve-only zone"
    assert z["tpi_duty_cycle"] == compute_tpi(21.0, 21.0, z["outdoor_temp"], KP, 0.04)
    assert w.sp(TRV) == 21.0
    assert w.sp(TRV2) == round((21.0 + 0.05 * (21.0 - z["outdoor_temp"])) * 2) / 2 > 21.0
    assert w.zr.setpoint_tpi._window[-1].commands == 1.0, "counted per setpoint TRV"
    assert w.zr.valve_tpi._last is None


async def test_direct_valve_zone_ignores_the_setpoint_adaptation(world):
    w = await zone(world, valve=True, trim=0.1)
    z = await w.cycle()
    assert not z["tpi_setpoint_adaptive"]
    assert w.sp() == 21.0 and z["tpi_coef_ext"] == 0.01 and w.zr.setpoint_tpi._last is None
