"""Default anticipation, dead band, heat pulses for on/off TRVs, weather-aware budget."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from custom_components.thermosmart import const
from custom_components.thermosmart.learning.models import setpoint_tpi as st
from custom_components.thermosmart.learning.models.setpoint_tpi import PULSE, SMOOTH, SetpointTpiModel
from custom_components.thermosmart.tpi import (
    LEAD_DEFAULT_MIN, PulseSetpoint, Recovery, SetpointDeadband, compute_tpi, room_rise,
)
from tests.helpers_ha_runtime import FakeStore
from tests.test_switch_safety_handover import T, TRV, TRV2, VALVE, World
from tests.test_setpoint_tpi import Feed, active, zone

T0 = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
MIN = timedelta(minutes=1)


@pytest.fixture
def world():
    made = []

    def make(**kw):
        made.append(World(**kw))
        return made[-1]
    yield make
    for w in reversed(made):  # stacked patches must be undone last-in, first-out
        w.close()


# ── Recovery: anticipation for every room ────────────────────────────────────

def rising(r, *, start, rate, n, target=21.0, t=T0):
    for k in range(n):
        r.update(t + 5 * k * MIN, target, start + 5 * k * rate)
    return r


def test_the_rise_of_a_recovery_is_continued_by_the_default_lead():
    r = rising(Recovery(), start=19.0, rate=0.03, n=6)
    assert r.active and r.anticipation == pytest.approx(12 * 0.03)
    assert rising(Recovery(), start=19.0, rate=0.3, n=6, target=40.0).anticipation == 2.5
    assert rising(Recovery(), start=19.0, rate=0.005, n=6).anticipation == 0.0, "too slow to tell from noise"


def test_a_recovery_begins_with_a_clear_deficit_and_ends_on_arrival():
    r = Recovery()
    for k, (room, expected) in enumerate([
            (20.75, False), (20.7, True), (20.8, True), (20.94, True), (20.96, False), (20.8, False)]):
        r.update(T0 + 5 * k * MIN, 21.0, room)
        assert r.active is expected, room


def test_a_rise_around_the_target_is_not_anticipated():
    r = rising(Recovery(), start=20.75, rate=0.03, n=3)
    assert not r.active and r.anticipation == 0.0


@pytest.mark.parametrize("missing", [{"target": None, "fast": 20.0}, {"target": 21.0, "fast": None}])
def test_without_a_reading_there_is_no_recovery(missing):
    r = rising(Recovery(), start=19.0, rate=0.03, n=6)
    r.update(T0 + 30 * MIN, **missing)
    assert not r.active and r.anticipation == 0.0
    r.update(T0 + 35 * MIN, 21.0, 20.2)
    assert r.active and r.anticipation == 0.0, "the rise has to be observed again"


def test_old_readings_are_no_rise():
    points = [(T0 + 5 * k * MIN, 19 + 0.15 * k) for k in range(4)]
    assert room_rise(points, T0 + 20 * MIN, 19.6) == pytest.approx(0.03)
    assert room_rise(points, T0 + 60 * MIN, 21.0) == 0.0


# ── Dead band of the deterministic setpoints ─────────────────────────────────

def test_dead_band_keeps_what_makes_no_difference():
    d = SetpointDeadband()
    assert [d.next(21.0, w) for w in (25.0, 24.0, 26.4, 23.6)] == [25.0] * 4
    assert d.next(21.0, 23.5) == 23.5 and d.next(21.0, 24.9) == 23.5 and d.next(21.0, 25.0) == 25.0


@pytest.mark.parametrize(("target", "wish"), [
    (21.0, 21.0),           # no more heat
    (21.0, 20.0),           # below the target
    (22.0, 23.0),           # another target
])
def test_dead_band_lets_everything_important_through(target, wish):
    d = SetpointDeadband()
    d.next(21.0, 22.3)
    assert d.next(target, wish) == wish
    d = SetpointDeadband()
    d.next(21.0, 21.0)
    assert d.next(21.0, 21.6) == 21.6, "heat again"


# ── Heat pulses ──────────────────────────────────────────────────────────────

class Pulses:
    def __init__(self, **kw):
        self.p, self.t = PulseSetpoint(), T0
        self.kw = dict(target=21.0, room=21.0, duty=0.2, anticipation=0.0, pulse_min=10.0) | kw

    def __call__(self, minutes=5, **kw):
        self.kw |= kw
        self.t += minutes * MIN
        return self.p.next(self.t, **self.kw) > self.kw["target"]

    def run(self, n, **kw):
        return [self(**kw) for _ in range(n)]


@pytest.mark.parametrize("pulse_min", [5.0, 10.0, 15.0, 30.0])
@pytest.mark.parametrize("duty", [0.05, 0.2, 0.35, 0.5, 0.7, 0.9])
def test_pulses_deliver_the_demand(duty, pulse_min):
    on = Pulses(duty=duty, pulse_min=pulse_min).run(2000)
    assert sum(on) / len(on) == pytest.approx(duty, abs=0.01)
    lengths = [len(x) for x in "".join("x" if o else " " for o in on).split()]
    assert min(lengths[1:-1]) * 5 >= pulse_min


def test_pulses_are_rounded_to_whole_cycles():
    for pulse_min, cycles in ((7.0, 1), (8.0, 2), (12.0, 2), (13.0, 3)):
        on = Pulses(duty=0.1, pulse_min=pulse_min).run(1000)
        lengths = [len(x) for x in "".join("x" if o else " " for o in on).split()][1:-1]
        assert min(lengths) == cycles


def test_almost_full_demand_is_not_interrupted():
    assert all(Pulses(duty=0.96).run(500)[2:])


def test_more_heat_per_pulse_means_fewer_pulses():
    def starts(pulse_min):
        on = Pulses(duty=0.25, pulse_min=pulse_min).run(288)
        return sum(b and not a for a, b in zip(on, on[1:]))
    assert starts(5.0) == 18 * 4 and starts(15.0) == 18 * 4 / 3


def test_no_demand_and_full_demand():
    p = Pulses()
    assert not any(p.run(50, duty=0.0)) and all(p.run(50, duty=1.0)) and not any(p.run(2, duty=0.0))


def test_commands_open_and_close_any_device():
    p = PulseSetpoint()
    assert p.next(T0, target=21.0, room=20.9, duty=1.0, anticipation=0.0, pulse_min=5.0) == 24.0
    assert p.next(T0 + 5 * MIN, target=21.0, room=20.6, duty=0.0, anticipation=0.0, pulse_min=5.0) == 19.5
    p.reset()
    p.next(T0, target=21.0, room=21.0, duty=0.0, anticipation=0.0, pulse_min=5.0)
    p._arrived, p.command = True, None
    assert p.next(T0, target=21.0, room=10.0, duty=0.0, anticipation=0.0, pulse_min=5.0) == 18.0
    p.reset()
    assert p.next(T0, target=27.0, room=26.0, duty=1.0, anticipation=0.0, pulse_min=5.0) == 28.0


def test_a_recovery_is_one_pulse_and_the_next_waits_for_the_end_of_the_rise():
    p = Pulses(room=19.0, duty=0.3)
    assert p() and p(room=19.6, anticipation=0.5) and p(room=20.2, anticipation=0.7)
    assert not p(room=20.35, anticipation=0.7), "the radiator does the rest"
    for room in (20.5, 20.6, 20.7):
        assert not p(room=room, duty=0.9, anticipation=0.1)
    assert not any(p.run(2, room=20.7)), "perhaps it goes on"
    assert any(p.run(4)), "no"


def test_one_recovery_per_target():
    p = Pulses(room=20.0, duty=0.2)
    assert all(p.run(5))
    p(room=21.0, duty=0.0)
    p.run(5)
    assert not p(room=20.1, duty=0.01), "a window, not a setback"
    assert p(room=20.1, target=21.5, duty=0.01)


def test_a_warm_room_gets_no_pulse():
    p = Pulses(room=21.15, duty=0.3)
    assert not any(p.run(30))
    assert any(p.run(2, room=21.1)), "but the demand is not forgotten"


def test_demand_is_remembered_for_one_pulse_only():
    p = Pulses(room=21.5, duty=0.3)
    p.run(200)
    on = p.run(12, room=21.0, duty=0.02)
    assert sum(on) <= 3


def test_a_gap_is_no_undelivered_heat():
    p = Pulses(duty=0.1, pulse_min=30.0)
    p()
    assert not p(minutes=300)


# ── Model: which kind of command ─────────────────────────────────────────────

def pulsing(m, t, *, hold=0.01, days_ago=0.0, rms=0.3):
    m.phase, m.mode, m.hold, m.trial = "active", PULSE, hold, None
    m.started = m.changed_at = t - timedelta(days=days_ago)
    m.base = {"rms": rms, "overshoot": 0.3, "commands": 40.0, "delta": 16.0}
    return m


def switching(**kw):
    """A zone in which smooth commands leave an error whatever they are."""
    f = active(base_error=0.25, **kw)
    f.m.may_pulse = True
    f.error = lambda target: -0.2 if f.m.mode == SMOOTH else 0.03
    return f


def test_pulses_are_tried_when_smooth_commands_do_not_do_well_and_stay_when_they_do():
    f = switching().days(7)
    assert f.m.phase == "active" and f.m.mode == PULSE and f.m.last_end == "no_benefit"
    assert f.m.tried[SMOOTH][1] == pytest.approx(0.2, abs=0.02)
    assert f.m.parameters(f.t).mode == PULSE and f.m.parameters(f.t).adaptive, "no pause in between"
    f.days(30, duty=0.2)
    assert f.m.mode == PULSE and f.m.phase == "active"


def test_pulses_that_do_no_better_go_back_to_the_smooth_commands():
    f = switching()
    f.error = lambda target: -0.2 if f.m.mode == SMOOTH else -0.24
    f.days(7)
    assert f.m.mode == PULSE
    f.days(12, duty=0.2)
    assert f.m.mode == SMOOTH and f.m.phase == "active"
    mode = [f.m.mode] + [f.day(duty=0.2) or f.m.mode for _ in range(20)]
    assert set(mode) == {SMOOTH}, "not again for a long time"


def test_pulses_that_help_but_less_than_the_smooth_commands_do_not_stay():
    f = switching()
    f.m.base["rms"] = 0.5
    f.error = lambda target: -0.2 if f.m.mode == SMOOTH else -0.25
    mode = [f.day(duty=0.2) or f.m.mode for _ in range(35)]
    assert PULSE in mode and mode[-1] == SMOOTH and f.m.phase == "active"


@pytest.mark.parametrize(("error", "days"), [(0.30, 5), (0.25, 10)])
def test_the_worse_the_pulses_do_the_sooner_they_end(error, days):
    f = switching()
    f.m.base["rms"] = 0.5
    f.error = lambda target: -0.2 if f.m.mode == SMOOTH else -error
    while f.m.mode == SMOOTH:
        f.day()
    start = f.t
    while f.m.mode == PULSE:
        f.day(duty=0.2)
    assert days <= (f.t - start).days <= days + 2


def test_a_room_whose_error_is_small_enough_keeps_its_smooth_commands():
    f = active(base_error=0.25)
    f.m.may_pulse = True
    f.error = lambda target: 0.1
    assert f.days(25).m.mode == SMOOTH and f.m.phase == "active"


def test_a_clear_improvement_is_compared_only_later():
    f = active(base_error=0.4)
    f.m.may_pulse = True
    f.error = lambda target: -0.2
    assert f.days(9).m.mode == SMOOTH
    assert f.days(8).m.mode == PULSE


@pytest.mark.parametrize(("may_pulse", "may_smooth", "expected"), [
    (True, False, PULSE), (False, True, SMOOTH), (False, False, None)])
def test_only_commands_the_devices_allow(may_pulse, may_smooth, expected):
    f = Feed()
    f.m.may_pulse, f.m.may_smooth = may_pulse, may_smooth
    f.days(6)
    assert (f.m.mode if f.m.phase == "active" else None) == expected
    assert f.m.last_end == "", "and not only for a moment"


def test_the_kind_of_command_to_start_with():
    m = SetpointTpiModel()
    old, new = T0 - timedelta(days=st.TRIED_D), T0 - timedelta(days=5)
    for mode, tried, expected in (
            (SMOOTH, {}, SMOOTH), (PULSE, {}, PULSE),
            (SMOOTH, {SMOOTH: (old, 0.3)}, SMOOTH), (SMOOTH, {SMOOTH: (new, 0.3)}, PULSE),
            (PULSE, {PULSE: (new, 0.3), SMOOTH: (old, 0.1)}, SMOOTH),
            (SMOOTH, {SMOOTH: (new, 0.3), PULSE: (new, 0.2)}, PULSE),
            (PULSE, {SMOOTH: (new, 0.1), PULSE: (new, 0.2)}, SMOOTH),
            (SMOOTH, {SMOOTH: (new, None), PULSE: (new, 0.2)}, PULSE)):
        m.mode, m.tried = mode, tried
        assert m._next_mode(T0) == expected


def test_devices_that_no_longer_allow_the_commands_go_back_to_the_baseline():
    f = active()
    f.m.may_smooth = False
    f.cycle(21.0, 21.0)
    assert f.m.phase == "baseline"


def test_a_swinging_room_that_allows_no_estimate_starts_with_pulses():
    f = Feed(base_error=0.3)
    f.m.may_pulse = True
    real = f.cycle
    f.cycle = lambda target, room, **kw: real(
        target, room + (0.45 if f.t.hour % 2 else -0.45) * (abs(target - room) < 0.5), **kw)
    f.days(6)
    assert f.m.mode == PULSE and f.m.phase == "active"


# ── Model: holding demand of the pulses ──────────────────────────────────────

def hold_windows(m, t, duty, hours=15, target=21.0, out=5.0, room=21.0):
    f = Feed(m=m)
    f.t, f.out = t, out
    m.may_pulse = True
    for k in range(hours * 12):
        wave = 0.2 if k // 4 % 2 else -0.2                        # warming up and cooling down
        f.cycle(target, room + wave, duty=duty + (0.1 if k // 4 % 2 else -0.1), adaptive=True)
    return f.t


def test_the_demand_of_all_hours_becomes_the_holding_coefficient():
    m, t = SetpointTpiModel(), T0
    m.may_pulse = True
    pulsing(m, t)
    steps = []
    for _ in range(6):
        before = m.hold
        t = hold_windows(m, t, 0.32) + timedelta(hours=9)
        steps.append(m.hold - before)
    assert m.hold == pytest.approx(0.02, abs=0.001), "0.32 at 16 K, though every hour says something else"
    assert max(steps) <= st.HOLD_FIRST_STEP + 1e-9


def test_a_room_that_is_warm_without_us_says_nothing_about_the_demand():
    for room, hold in ((21.5, 0.01), (21.1, 0.00625)):
        m, t = pulsing(SetpointTpiModel(), T0, rms=0.9), T0
        for _ in range(3):
            t = hold_windows(m, t, 0.1, room=room) + timedelta(hours=9)
        assert m.phase == "active" and m.hold == pytest.approx(hold, abs=0.0005)


def test_a_few_hours_are_not_enough():
    m = pulsing(SetpointTpiModel(), T0, days_ago=2)
    hold_windows(m, T0, 0.32, hours=2 + st.HOLD_MIN_WINDOWS - 1)
    assert m.hold == 0.01
    m = pulsing(SetpointTpiModel(), T0, days_ago=2)
    hold_windows(m, T0, 0.32, hours=2 + st.HOLD_MIN_WINDOWS)
    assert m.hold == pytest.approx(0.01 + st.HOLD_FIRST_STEP)
    m = pulsing(SetpointTpiModel(), T0, days_ago=st.HOLD_FIRST_D + 1)
    hold_windows(m, T0, 0.25, hours=2 + st.HOLD_MIN_WINDOWS)
    assert m.hold == pytest.approx(0.01 + st.HOLD_MAX_STEP), "later only in small steps"


def test_a_room_that_suddenly_needs_more_is_followed_within_two_days():
    m = pulsing(SetpointTpiModel(), T0, days_ago=15, hold=0.018)
    t = T0
    for _ in range(3):
        t = hold_windows(m, t, 0.29) + timedelta(hours=9)
    m.changed_at = t - timedelta(days=10)
    assert m.hold == pytest.approx(0.018, abs=0.001)
    before = m.hold
    for room in (20.7, 20.95):
        t = hold_windows(m, t, 0.5, room=room, hours=15) + timedelta(hours=9)
    assert m.phase == "active" and m.hold >= before + st.HOLD_FIRST_STEP


def test_a_slightly_cool_room_is_corrected_in_the_usual_small_steps():
    m = pulsing(SetpointTpiModel(), T0, days_ago=15, hold=0.018)
    hold_windows(m, T0, 0.5, room=20.9)
    assert m.hold == pytest.approx(0.018 + st.HOLD_MAX_STEP)


def test_a_room_that_suddenly_needs_less_is_followed_at_once():
    m = pulsing(SetpointTpiModel(), T0, days_ago=15, hold=0.03)
    hold_windows(m, T0, 0.2, room=21.2, hours=3 + st.NEW_WINDOWS)
    assert m.phase == "active" and m.hold == pytest.approx(0.03 - st.HOLD_FIRST_STEP)


def test_a_small_difference_is_no_reason_to_hurry():
    m = pulsing(SetpointTpiModel(), T0, days_ago=15, hold=0.018)
    hold_windows(m, T0, 0.32, room=20.7, hours=3 + st.NEW_WINDOWS)
    assert m.hold == 0.018


def test_after_such_a_step_the_room_gets_time_to_follow():
    m = pulsing(SetpointTpiModel(), T0, days_ago=15, hold=0.018)
    hold_windows(m, T0, 0.6, room=20.4, hours=5 + st.NEW_WINDOWS)
    assert m.phase == "active" and m.hold == pytest.approx(0.018 + st.HOLD_FIRST_STEP)


def test_an_old_step_is_not_judged_together_with_a_new_one():
    m = pulsing(SetpointTpiModel(), T0, days_ago=15, hold=0.018)
    m.trial = {"error": 0.02, "effect": 0.4}
    hold_windows(m, T0, 0.32)
    assert m.hold > 0.018 and m.trial["effect"] < 0.1


@pytest.mark.parametrize(("bad", "phase"), [(st.HARM_LASTING_WINDOWS, "active"), (20, "baseline")])
def test_half_a_day_is_not_enough_against_a_proven_control(bad, phase):
    m = pulsing(SetpointTpiModel(), T0, days_ago=15, rms=0.2)
    errors = [0.1] * 30 + [0.35] * bad
    m.results = [(T0 - timedelta(hours=len(errors) - k), e, 16.0) for k, e in enumerate(errors)]
    m._judge(T0)
    assert m.phase == phase


def test_the_demand_is_not_raised_without_end_when_there_is_no_heat():
    m = pulsing(SetpointTpiModel(), T0, days_ago=15, hold=0.018)
    hold_windows(m, T0, 0.9, room=20.4, hours=60)
    assert m.phase == "baseline" and m.hold <= 0.018 + 3 * st.HOLD_FIRST_STEP + 1e-9


def test_pulse_length_follows_the_room():
    m = SetpointTpiModel()
    assert m.pulse_minutes(0.1) == st.PULSE_DEFAULT
    m.climb = 0.08
    assert m.pulse_minutes(0.05) == st.PULSE_MIN, "a room that warms up fast"
    assert m.pulse_minutes(0.3) == pytest.approx(13.5), "but at most 32 a day"
    m.climb = 0.001
    assert m.pulse_minutes(0.3) == st.PULSE_MAX


def test_pulses_need_no_confirmation_at_first_but_later_they_do():
    m = pulsing(SetpointTpiModel(), T0)
    assert m.parameters(T0 + timedelta(days=20)).adaptive
    assert not m.parameters(T0 + timedelta(days=22)).adaptive
    m.trust.confirmed = [T0 + timedelta(days=d) for d in (18, 19, 20)]
    assert m.parameters(T0 + timedelta(days=22)).adaptive


def test_round_trip_while_pulsing():
    m = pulsing(SetpointTpiModel(), T0)
    m.climb, m.tried = 0.03, {SMOOTH: (T0, 0.21)}
    m.peaks = [(T0, 0.4)]
    hold_windows(m, T0, 0.32, hours=8)
    r = SetpointTpiModel()
    assert r.restore(json.loads(json.dumps(m.serialize())))
    assert r.serialize() == m.serialize() and r.parameters(T0) == m.parameters(T0)


@pytest.mark.parametrize("change", [
    {"results": [[T0.isoformat(), 0.1]]}, {"peaks": [[1, 2]]}, {"tried": {SMOOTH: 5}}, {"version": 3}])
def test_invalid_pulse_state_starts_from_the_beginning(change):
    m = SetpointTpiModel()
    assert m.restore({**pulsing(SetpointTpiModel(), T0).serialize(), **change}) is False
    assert m.phase == "baseline" and m.mode == SMOOTH


def test_the_state_of_the_first_version_keeps_what_the_room_has_shown():
    old = {**pulsing(SetpointTpiModel(), T0).serialize(), "version": 1, "lead": 31.0, "trim": 0.06,
           "recoveries": [[T0.isoformat(), 0.2, 0.03, False]]}
    m = SetpointTpiModel()
    assert m.restore(old) is True, "nothing is broken, so the store stays in use"
    assert m.phase == "baseline" and m.trim == SetpointTpiModel().trim and m.lead == 31.0 and len(m.recoveries) == 1
    assert m.restore({"version": 1}) is True and m.serialize() == SetpointTpiModel().serialize()


# ── Model: judging ───────────────────────────────────────────────────────────

def judged(*, rms, n=st.HARM_LASTING_WINDOWS, days=3.0, base=0.2, commands=None, delta=16.0, peaks=(),
           base_commands=50.0):
    m = SetpointTpiModel()
    m.may_pulse = False
    m.phase = "active"
    m.started = m.changed_at = T0 - timedelta(days=days)
    m.base = {"rms": base, "overshoot": 0.4, "commands": base_commands, "delta": 16.0}
    m.results = [(T0 - timedelta(hours=n - k), rms, delta) for k in range(n)]
    m.peaks = [(T0 - timedelta(hours=k), o) for k, o in enumerate(peaks)]
    if commands is not None:
        m.days = [(f"2026-01-0{k}", 24.0, commands) for k in range(1, 6)]
    m._judge(T0)
    return m.last_end


def test_one_bad_half_day_is_no_harm_unless_it_is_severe():
    assert judged(rms=0.4, n=st.HARM_WINDOWS) == ""
    assert judged(rms=0.5, n=st.HARM_WINDOWS) == "worse"
    assert judged(rms=0.4) == "worse" and judged(rms=0.27) == ""


@pytest.mark.parametrize("why", ["worse", "no_benefit", "commands", "no_effect"])
def test_a_proven_control_is_suspended_for_days_not_given_up(why):
    for days, proven in ((st.PROVEN_D - 1, False), (st.PROVEN_D, True)):
        m = pulsing(SetpointTpiModel(), T0, days_ago=days)
        m.may_smooth = False
        m._end(T0, why)
        # Without heat to be had no kind of command is to blame (R).
        assert m.phase == "baseline" and m.last_end == why and (PULSE in m.tried) is (
            not proven and why != "no_effect")
        pause = (m.trust.pause_until - T0).days
        assert pause == (3 if proven or why in ("worse", "no_effect") else st.PAUSE_NO_BENEFIT_D)
    assert m._next_mode(T0) == PULSE


def test_a_few_bad_days_do_not_end_a_proven_control():
    for days, expected in ((8.0, "no_benefit"), (st.PROVEN_D, "")):
        m = SetpointTpiModel()
        m.may_pulse = False
        m.phase, m.started, m.changed_at = "active", T0 - timedelta(days=days), T0 - timedelta(days=days)
        m.base = {"rms": 0.2, "overshoot": 0.4, "commands": 50.0, "delta": 16.0}
        m.results = [(T0 - timedelta(hours=2 * k), 0.24 if k < 36 else 0.08, 16.0) for k in range(96)][::-1]
        m._judge(T0)
        assert m.last_end == expected


def test_new_pulses_have_some_days_to_learn_the_demand():
    for days, rms, expected in ((1.0, 0.4, ""), (1.0, 0.5, "worse"), (4.0, 0.4, "worse")):
        m = pulsing(SetpointTpiModel(), T0, days_ago=days, rms=0.25)
        m.may_smooth = False
        m.results = [(T0 - timedelta(hours=13 - k), rms, 16.0) for k in range(st.HARM_LASTING_WINDOWS)]
        m._judge(T0)
        assert m.last_end == expected


def test_a_step_is_not_blamed_for_what_happens_later():
    for days, expected in ((1.5, "no_effect"), (st.EFFECT_WITHIN_D + 1, "")):
        m = SetpointTpiModel()
        m.may_pulse = False
        m.phase, m.started, m.changed_at = "active", T0 - timedelta(days=5), T0 - timedelta(days=days)
        m.base = {"rms": 0.3, "overshoot": 0.4, "commands": 50.0, "delta": 16.0}
        m.trial = {"error": 0.2, "effect": 0.4}
        m.windows = [st._Window(T0 - timedelta(hours=k), None, 0.25, 0.25)
                     for k in range(st.EFFECT_MIN_WINDOWS)][::-1]
        m._judge(T0)
        assert m.last_end == expected


def test_overshoot_weighs_less_in_a_room_that_became_clearly_better():
    assert judged(rms=0.19, peaks=[0.7] * 3) == "worse"
    assert judged(rms=0.1, peaks=[0.7] * 3) == "" and judged(rms=0.1, peaks=[0.95] * 3) == "worse"


def test_the_command_budget_follows_the_weather():
    assert judged(rms=0.19, commands=56) == "" and judged(rms=0.19, commands=60) == "commands"
    assert judged(rms=0.19, commands=60, delta=18.0) == "", "a colder month"
    assert judged(rms=0.19, commands=56, delta=10.0) == "", "a milder one is no reproach"
    assert judged(rms=0.19, commands=120, delta=160.0) == "commands", "there is a limit to that"


def test_more_commands_need_a_clear_improvement_and_have_an_upper_limit():
    assert judged(rms=0.16, commands=90) == "" and judged(rms=0.18, commands=90) == "commands"
    assert judged(rms=0.05, commands=118) == "" and judged(rms=0.05, commands=122) == "commands"
    assert judged(rms=0.19, commands=39, base_commands=10.0) == "", "few, whatever the share is"
    assert judged(rms=0.19, commands=41, base_commands=10.0) == "commands"


def test_the_peak_of_the_whole_recovery_counts():
    f = Feed(over=0.4)
    f.days(4)
    assert len(f.m.peaks) >= 3 and f.m.peaks[-1][1] == pytest.approx(0.4, abs=0.11)
    assert f.m.climb == pytest.approx(0.02, abs=0.003)
    f = Feed()
    for target, room in [(18.0, 18.0)] * 12 + [(21.0, 18.0 + k / 10) for k in range(35)] + [(21.0, 20.9)] * 24:
        f.cycle(target, room)
    assert [o for _, o in f.m.peaks] == [pytest.approx(0.4, abs=0.11)], "not the temperature at the end"


def one_recovery(m, after):
    f = Feed(m=m)
    m.may_pulse = True
    for target, room, setpoint in [(18.0, 18.0, 18.0)] * 12 + [
            (21.0, 18.0 + k / 10, 24.0) for k in range(30)] + after:
        f.cycle(target, room, setpoint=setpoint, adaptive=True)
    return m


def test_the_heat_of_the_next_pulse_is_not_the_afterheat_of_the_recovery():
    m = one_recovery(pulsing(SetpointTpiModel(), T0),
                     [(21.0, 21.0, 20.0)] * 4 + [(21.0, 21.0, 24.0)] + [(21.0, 21.5, 24.0)] * 24)
    assert [o for _, o, _, _ in m.recoveries] == [pytest.approx(0.0, abs=0.05)]


def test_pulses_aim_at_no_overshoot_smooth_commands_at_a_little():
    leads = {}
    for mode in (PULSE, SMOOTH):
        m = pulsing(SetpointTpiModel(), T0)
        m.mode = mode
        m.lead = 12.0
        leads[mode] = one_recovery(m, [(21.0, 21.1, 20.0)] * 24).lead
    assert leads[PULSE] > 12.0 >= leads[SMOOTH]


# ── Coordinator ──────────────────────────────────────────────────────────────

async def pulse_zone(world, *, room=21.0, hold=0.02, **kw):
    w = await zone(world, room=room, **kw)
    pulsing(w.zr.setpoint_tpi, w.clock.now_utc(), hold=hold)
    return w


async def test_a_pulsed_zone_switches_its_trv_and_delivers_the_demand(world):
    w = await pulse_zone(world)
    seen, duties, sent = [], [], 0
    for _ in range(96):
        z = await w.cycle()
        assert z["tpi_coef_source"] == "adaptive_pulses" and z["tpi_setpoint_offset_c"] == 0.0
        seen.append(w.sp())
        duties.append(z["tpi_duty_cycle"])
        assert (w.zr.setpoint_tpi._window or [None])[-1] is None or             w.zr.setpoint_tpi._window[-1].duty == pytest.approx(duties[-1] / 100)
        sent += len(w.sent("set_temperature"))
    assert set(seen) == {20.0, 24.0}
    assert duties[-1] == compute_tpi(21.0, 21.0, z["outdoor_temp"], 0.6, 0.02) > 15
    assert seen.count(24.0) / 96 == pytest.approx(duties[-1] / 100, abs=0.05)
    assert sent == sum(a != b for a, b in zip([20.0, *seen], seen)), "one command per change"


async def test_an_unconfirmed_lead_acts_in_recoveries_only(world):
    w = await pulse_zone(world, lead=12.0)
    await w.cycle()
    w.zr.setpoint_tpi.lead_trust.confirmed = []
    m, shadow = w.zr.setpoint_tpi, w.c._learning_shadow
    m.anticipation = lambda now, fast, lead: lead / 100

    def read(recovering):
        return shadow.read_setpoint_tpi_safe(target=21.0, fast=20.0, outdoor=5.0, recovering=recovering,
                                             devices=w.c._trv_kinds(w.c.zone_cfg))["anticipation_c"]

    assert read(True) == pytest.approx(0.12) and read(False) == 0.0
    m.lead_trust.applicable = lambda now: ""
    assert read(False) == pytest.approx(0.12)


async def test_learning_off_ends_the_pulses_at_once(world):
    w = await pulse_zone(world)
    await w.cycle()
    w.c.set_learning_switch(False)
    z = await w.cycle()
    assert w.sp() == 21.0 and z["tpi_coef_source"] == "deterministic_baseline"
    assert w.c._pulse_setpoint.command is None, "it starts anew"
    w.c.set_learning_switch(True)
    assert (await w.cycle())["tpi_coef_source"] == "adaptive_pulses", "what was learned is kept"


@pytest.mark.parametrize("heating", [True, False])
async def test_handover_takes_back_a_pulse_and_a_pause(world, heating):
    w = await pulse_zone(world)
    while w.sp() != 24.0:
        await w.cycle()
    while (w.sp() == 24.0) is not heating:
        await w.cycle()
    w.c.set_active_control(False)
    for _ in range(2):
        await w.cycle(minutes=1)
    assert w.sp() == 21.0 and w.h()["status"] == "completed"


async def test_leaving_a_pulsed_zone_is_known_in_both_states(world):
    w = await pulse_zone(world)
    states = set()
    while w.sp() != 24.0:
        await w.cycle()
    for _ in range(60):
        await w.cycle()
        states.add(w.sp())
        assert w.c.elevated_setpoints() == {TRV: 21.0}
    assert states == {20.0, 24.0}


async def test_mixed_zones_are_never_pulsed(world):
    w = await zone(world, trvs=(TRV, TRV2), valve=True)
    await w.cycle()
    assert w.zr.setpoint_tpi.may_pulse is False
    pulsing(w.zr.setpoint_tpi, w.clock.now_utc())
    await w.cycle()
    assert w.zr.setpoint_tpi.phase == "baseline"


async def test_pulses_suit_devices_whose_steps_are_too_coarse_for_anything_else(world):
    w = await pulse_zone(world)
    w.states[TRV][1]["target_temp_step"] = 2.0
    z = await w.cycle()
    assert z["tpi_setpoint_adaptive"] and w.zr.setpoint_tpi.may_smooth is False


async def test_no_pulses_without_a_room_reading(world):
    w = await pulse_zone(world)
    await w.cycle()
    w.states[T][0] = "unavailable"
    w.states[TRV][1]["current_temperature"] = None
    for _ in range(30):
        z = await w.cycle()
    assert z["tpi_coef_source"] != "adaptive_pulses"


async def test_pulses_survive_a_restart(world):
    store = FakeStore()
    w = await pulse_zone(world, store=store)
    w.zr.setpoint_tpi.use_devices([f"{TRV}:False"], w.clock.now_utc())
    w.shadow._runtime.mark_dirty()
    await w.shadow.async_unload()
    w2 = world(learning=True, room=21.0, store=store)
    w2.clock.advance(3600)
    await w2.shadow.async_setup()
    w2.c.set_active_control(True)
    assert (await w2.cycle())["tpi_coef_source"] == "adaptive_pulses"
    assert w2.zr.setpoint_tpi.hold == 0.02


# ── Deterministic law ────────────────────────────────────────────────────────

async def warm_up(w, rooms):
    for room in rooms:
        w.states[T][0] = str(room)
        z = await w.cycle()
    return z


async def test_every_recovery_ends_by_the_default_anticipation(world):
    w = world(room=19.0)
    w.c.set_active_control(True)
    z = await warm_up(w, (19.0, 19.3, 19.6, 19.9, 20.2, 20.5))
    assert z["tpi_anticipation_c"] == pytest.approx(LEAD_DEFAULT_MIN * 0.06, abs=0.01)
    assert w.sp() == 20.0, "0.72 K are still to come"
    z = await warm_up(w, (21.0, 21.0))
    assert w.sp() == 21.0 and "tpi_anticipation_c" not in z


async def test_an_unconfirmed_lead_is_bounded_by_the_default_and_to_recoveries(world):
    w = await zone(world, lead=30.0, room=19.0, phase="baseline")
    w.zr.setpoint_tpi.lead_trust.confirmed = []
    z = await warm_up(w, (19.0, 19.1, 19.2, 19.3, 19.4))
    assert z["tpi_anticipation_c"] == pytest.approx(12 * 0.02, abs=0.01)
    w = await zone(world, lead=5.0, room=19.0, phase="baseline")
    w.zr.setpoint_tpi.lead_trust.confirmed = []
    z = await warm_up(w, (19.0, 19.1, 19.2, 19.3, 19.4))
    assert z["tpi_anticipation_c"] == pytest.approx(5 * 0.02, abs=0.01), "less if it was learned so"


async def test_valves_close_early_in_every_recovery(world):
    w = world(room=19.0)
    w.states[VALVE] = ["20", {"min": 0, "max": 100}]
    w.c._auto_valve_map = {TRV: VALVE}
    w.c.set_active_control(True)
    z = await warm_up(w, (19.0, 19.3, 19.6, 19.9, 20.2, 20.5))
    assert z["tpi_duty_cycle"] == compute_tpi(21.0, 20.5 + z["tpi_anticipation_c"], z["outdoor_temp"], 0.6, 0.01)


# ── Missing outdoor temperature ──────────────────────────────────────────────

async def test_missing_outdoor_temperature_is_bridged_and_then_replaced(world):
    w = world()
    c, out = w.c, w.c._effective_outdoor
    assert out(None) == (const.OUTDOOR_NOMINAL_C,) * 2, "a zone that never had one"
    assert out(-3.0) == (-3.0, -3.0)
    w.clock.advance(6 * 3600)
    assert out(None) == (-3.0, None), "used, but nothing is learned from it"
    w.clock.advance(60)
    assert out(None) == (const.OUTDOOR_NOMINAL_C, None)
    w.clock.advance(18 * 3600)
    assert out(None) == (const.OUTDOOR_NOMINAL_C,) * 2
    assert out(4.0) == (4.0, 4.0) and c._outdoor_last[1] == 4.0


async def test_without_an_outdoor_temperature_a_valve_still_gets_its_holding_part(world):
    w = world(room=21.0)
    w.states[VALVE] = ["20", {"min": 0, "max": 100}]
    w.c._auto_valve_map = {TRV: VALVE}
    w.c.set_active_control(True)

    async def weather():
        return {"condition": "cloudy"}
    w.c.weather_engine.async_get_data = weather
    z = await w.cycle()
    assert z["tpi_duty_cycle"] == 11.0 and z["outdoor_temp"] is None, "used for the demand, never shown"


def test_a_step_is_judged_only_once_the_room_could_show_it():
    """A06-R: a slow room shows a higher trim within most of a day, not within six hours."""
    for n, expected in ((st.EFFECT_MIN_WINDOWS - 1, ""), (st.EFFECT_MIN_WINDOWS, "no_effect")):
        m = SetpointTpiModel()
        m.may_pulse = False
        m.phase, m.started, m.changed_at = "active", T0 - timedelta(days=5), T0 - timedelta(days=1)
        m.base = {"rms": 0.3, "overshoot": 0.4, "commands": 50.0, "delta": 16.0}
        m.trial = {"error": 0.2, "effect": 0.4}
        m.windows = [st._Window(T0 - timedelta(hours=k), None, 0.25, 0.25) for k in range(n)][::-1]
        m._judge(T0)
        assert m.last_end == expected


def test_a_smooth_step_is_compared_with_pulses_only_once_the_room_could_show_it():
    """A06-R: right after a step, an error left by a change in the room is no case for pulses."""
    for n, expected in ((st.EFFECT_MIN_WINDOWS - 1, ""), (st.EFFECT_MIN_WINDOWS, "no_benefit")):
        m = SetpointTpiModel()
        m.may_pulse = True
        m.phase, m.mode, m.trial = "active", st.SMOOTH, None
        m.started, m.changed_at = T0 - timedelta(days=10), T0 - timedelta(hours=n + 1)
        m.base = {"rms": 0.225, "overshoot": 0.1, "commands": 50.0, "delta": 16.0}
        m.results = [(T0 - timedelta(hours=k), 0.18, None) for k in range(st.BENEFIT_WINDOWS)][::-1]
        m.windows = [st._Window(T0 - timedelta(hours=k), 0.05, 0.0, 0.0) for k in range(n)][::-1]
        m._judge(T0)
        assert m.last_end == expected
        assert (m.mode == PULSE) is (expected == "no_benefit")


def test_without_heat_the_same_kind_of_command_starts_again():
    """A06-R: no_effect says nothing about the kind of command; a restart keeps it."""
    m = SetpointTpiModel()
    m.phase, m.mode, m.started, m.changed_at = "active", st.SMOOTH, T0 - timedelta(days=5), T0
    m.base = {"rms": 0.3, "overshoot": 0.4, "commands": 50.0, "delta": 16.0}
    m._end(T0, "no_effect")
    assert m.phase == "baseline" and st.SMOOTH not in m.tried
    assert m._next_mode(T0 + timedelta(days=4)) == st.SMOOTH
    m.phase, m.started = "active", T0 - timedelta(days=5)
    m._end(T0, "worse")
    assert st.SMOOTH in m.tried and m._next_mode(T0 + timedelta(days=4)) == PULSE

