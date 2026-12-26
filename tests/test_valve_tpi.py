"""Adaptive holding coefficient and rise anticipation for direct valves."""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone

import pytest

from custom_components.thermosmart.const import TPI_COEF_INT_DEFAULT as KP, TPI_VALVE_MIN_CHANGE_PCT
from custom_components.thermosmart.learning.models import room_response as rr, valve_tpi as vt
from custom_components.thermosmart.learning.models.valve_tpi import ValveSample, ValveTpiModel
from custom_components.thermosmart.tpi import compute_tpi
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


class Feed:
    """Feeds settled hours or recoveries into a model."""

    def __init__(self, model=None, target=21.0):
        self.m = model or ValveTpiModel(KP)
        self.t, self.target, self.out = T0, target, OUT

    def cycle(self, room, *, fast=None, duty=None, hold=None, ant=0.0, outdoor="default",
              disturbed=False, minutes=5):
        outdoor = self.out if outdoor == "default" else outdoor
        p = self.m.parameters(self.t)
        used = p.hold if hold is None else hold
        if duty is None:
            duty = min(1.0, max(0.0, KP * (self.target - room) + used * (self.target - (outdoor or 0))))
        changed = self.m.observe(ValveSample(self.t, self.target, room, room if fast is None else fast,
                                             outdoor, duty, used, ant, disturbed))
        self.t += timedelta(minutes=minutes)
        return changed

    def hours(self, n, *, needs=None, room=None, **kw):
        """n settled hours in a room whose true holding coefficient is ``needs``."""
        for _ in range(n * 12):
            r = room
            if r is None:
                used = self.m.parameters(self.t).hold
                r = self.target - (needs - used) * (self.target - self.out) / KP
            self.cycle(r, **kw)

    def day(self, needs, hours=8):
        start = self.t
        self.hours(2 + hours, needs=needs)
        self.t = start + timedelta(days=1)
        self.m.reset_session()

    def recovery(self, overshoot, *, rise=0.05, stall=False, target=21.0):
        """Setback at 18 °C, then comfort; peak ``overshoot`` above the target."""
        self.target = 18.0
        for _ in range(6):
            self.cycle(18.0)
        self.target = target
        room = 18.0
        goal = target - 0.4 if stall else target + overshoot
        while room < goal - 1e-9:
            room = min(goal, room + rise * 5)
            self.cycle(room)
        for _ in range(24):
            self.cycle(room)

    def recovery_day(self, *a, **k):
        start = self.t
        self.recovery(*a, **k)
        self.t = start + timedelta(days=1)
        self.m.reset_session()


def mature(needs=0.018, days=8):
    f = Feed()
    for _ in range(3):
        f.recovery_day(0.05)
    for _ in range(days):
        f.day(needs)
    return f


# ── Equation and units ───────────────────────────────────────────────────────

def test_holding_coefficient_removes_the_droop_exactly():
    """In steady state the needed opening equals hold * (target - outdoor), error 0."""
    needed = 0.288
    hold = needed / (21.0 - 5.0)
    assert compute_tpi(21.0, 21.0, 5.0, KP, hold) == pytest.approx(28.8)
    droop = (needed - vt.HOLD_DEFAULT * 16) / KP
    assert compute_tpi(21.0, 21.0 - droop, 5.0, KP, vt.HOLD_DEFAULT) == pytest.approx(28.8, abs=0.1)


def test_rise_is_in_kelvin_per_minute_and_lead_in_minutes():
    m = ValveTpiModel(KP)
    f = Feed(m)
    for k in range(5):
        f.cycle(18.0 + 0.25 * k)                         # 0.25 K per 5 min = 0.05 K/min
    assert m.rise(f.t, 19.25) == pytest.approx(0.05, abs=1e-6)
    assert m.anticipation(f.t, 19.25, 20.0) == pytest.approx(1.0, abs=1e-6)
    assert m.anticipation(f.t, 19.25, 0.0) == 0.0
    assert m.anticipation(f.t, 19.25, 60.0) == rr.ANTICIPATION_MAX_K


def test_noise_quantisation_and_slow_rooms_cause_no_anticipation():
    for values in ([20.9, 21.0, 20.9, 21.0, 21.1], [20.0, 20.04, 20.08, 20.12, 20.16], [21.0, 20.9, 20.8, 20.7, 20.6]):
        f = Feed()
        for v in values:
            f.cycle(v)
        assert f.m.rise(f.t, values[-1]) == 0.0, values


def test_rise_needs_recent_points():
    f = Feed()
    for k in range(5):
        f.cycle(18.0 + 0.25 * k)
    assert f.m.rise(f.t + timedelta(hours=2), 25.0) == 0.0


# ── Holding coefficient ──────────────────────────────────────────────────────

@pytest.mark.parametrize("needs", [0.004, 0.018, 0.03])
def test_learns_the_coefficient_the_room_needs(needs):
    f = mature(needs, days=12)
    p = f.m.parameters(f.t)
    assert p.hold == pytest.approx(needs, abs=0.0008) and p.hold_source == "adaptive"
    assert f.m.good_hold == pytest.approx(needs, abs=0.0008)


def test_cold_start_uses_the_deterministic_values():
    p = ValveTpiModel(KP).parameters(T0)
    assert (p.hold, p.lead_min, p.lead_confirmed, p.adaptive) == (0.01, 12.0, False, False)


def test_first_step_needs_windows_from_two_days_and_known_recoveries():
    f = Feed()
    f.day(0.018, hours=12)
    assert f.m.hold == vt.HOLD_DEFAULT, "one day"
    f.day(0.018)
    f.day(0.018)
    assert f.m.hold == vt.HOLD_DEFAULT, "no recovery seen yet and not a week without one"
    for _ in range(3):
        f.recovery_day(0.05)
    f.day(0.018)
    assert f.m.hold == pytest.approx(vt.HOLD_DEFAULT + vt.HOLD_MAX_STEP)


def test_room_without_recoveries_may_learn_after_a_week():
    f = Feed()
    for _ in range(9):
        f.day(0.018)
    assert f.m.hold > vt.HOLD_DEFAULT


def test_coefficient_never_moves_faster_than_one_step_per_day():
    f = mature(days=0)
    seen = [f.m.hold]
    for _ in range(14):
        f.hours(24, needs=0.05)
        seen.append(f.m.hold)
    steps = [b - a for a, b in zip(seen, seen[1:])]
    assert max(steps) <= 2 * vt.HOLD_MAX_STEP + 1e-9 and max(seen) <= vt.HOLD_MAX
    assert (seen[-1] - seen[0]) <= 14 * 24 / vt.HOLD_MIN_HOURS_BETWEEN_STEPS * vt.HOLD_MAX_STEP


def test_coefficient_is_bounded():
    f = mature(days=0)
    f.out = 13.0                                         # mild, so that the valve never saturates
    for _ in range(40):
        f.day(min(0.08, f.m.parameters(f.t).hold + 0.02))
    assert f.m.hold > 0.055
    assert f.m.hold <= vt.HOLD_MAX and f.m.parameters(f.t).hold <= vt.HOLD_MAX
    assert max(w[1] for w in f.m.windows if w[1] is not None) <= vt.HOLD_MAX
    f.m.hold = 0.5
    assert f.m.parameters(f.t).hold == vt.HOLD_MAX, "whatever is stored, the controller gets at most this"
    f.m.lead = 500.0
    assert f.m.parameters(f.t).lead_min <= rr.LEAD_MAX_MIN


def test_few_windows_are_no_candidate():
    f = mature(days=0)
    for _ in range(5):
        f.day(0.018, hours=1)
    assert 0 < len(f.m.windows) < vt.HOLD_MIN_WINDOWS and f.m.hold == vt.HOLD_DEFAULT


def test_two_confirmations_are_not_enough():
    t = rr._Trust()
    for d, expected in ((3, "unconfirmed"), (2, "unconfirmed"), (1, "")):
        t.confirm(T0 - timedelta(days=d))
        assert t.applicable(T0) == expected


@pytest.mark.parametrize(("what", "kw"), [
    ("valve saturated", dict(room=20.2, duty=1.0)),
    ("valve closed", dict(room=20.8, duty=0.0)),
    ("small outdoor difference", dict(room=20.7, outdoor=17.0)),
    ("no outdoor temperature", dict(room=20.7, outdoor=None)),
    ("error too large", dict(room=19.5, duty=0.8)),
    ("anticipation active", dict(room=20.7, ant=0.2)),
    ("disturbed", dict(room=20.7, disturbed=True)),
])
def test_unsuitable_hours_never_move_the_coefficient(what, kw):
    f = mature(days=0)
    for _ in range(6):
        f.hours(24, **kw)
    assert f.m.hold == vt.HOLD_DEFAULT, what


def test_falling_room_despite_demand_is_missing_supply_not_a_bad_coefficient():
    f = mature(days=0)
    f.m.windows = []
    for _ in range(8):
        room = 20.9
        for _ in range(60):
            f.cycle(room)
            room -= 0.016                                # 0.1 K between the halves of an hour
        f.t += timedelta(hours=19)
        f.m.reset_session()
    assert f.m.hold == vt.HOLD_DEFAULT
    assert all(w[1] is None for w in f.m.windows)


def test_settling_starts_when_the_room_is_near_its_target():
    f = Feed()
    f.hours(6, room=19.0, duty=0.9)
    assert not f.m.windows
    f.hours(2, room=20.8)
    assert not f.m.windows
    f.hours(2, room=20.8)
    assert f.m.windows


def test_unsettled_time_after_a_target_change_is_not_used():
    f = mature(days=0)
    f.m.windows = []
    for _ in range(40):
        f.target = 21.0 if f.target == 20.0 else 20.0
        f.hours(2, room=f.target - 0.3)
    assert not f.m.windows


def test_scattered_estimates_are_no_candidate():
    f = mature(days=0)
    for d in range(6):
        for h in range(10):
            f.hours(1, needs=0.006 if h % 2 else 0.03)
        f.t += timedelta(hours=14)
    assert f.m.hold == vt.HOLD_DEFAULT


# ── Harm detection and rollback ──────────────────────────────────────────────

def _wrong_step(f, step):
    """A step away from what the unchanged room needs, as a wrong estimate would make it."""
    need = f.m.windows[-1][4]
    before = f.m.hold
    f.m.trial = {"from": before, "step": step, "effect": abs(step) * (f.target - f.out) / KP,
                 "error": 0.02, "swing": 0.02, "duty": need}
    f.m.hold, f.m.windows, f.m.changed_at = before + step, [], f.t
    return before


@pytest.mark.parametrize("step", [0.008, -0.008])
def test_step_that_harms_is_taken_back_and_learning_pauses(step):
    f = mature(0.018, days=8)
    before = _wrong_step(f, step)
    f.hours(9, needs=0.018)                              # the room follows the wrong step
    assert f.m.hold == before == f.m.good_hold and f.m.hold_trust.paused(f.t)
    assert len(f.m.hold_trust.failures) == 1 and f.m.trial is None
    f.hours(24, needs=0.018)
    assert f.m.hold == before, "no new step while paused"


@pytest.mark.parametrize("step, needs", [(-0.004, 0.030), (0.004, 0.006)])
def test_a_changed_need_after_a_step_is_not_blamed_on_it(step, needs):
    # Less supply (or a colder day) after a step down: the room is cooler but needs clearly more
    # opening; the step cannot have caused that. Likewise more supply after a step up.
    f = mature(0.018, days=8)
    _wrong_step(f, step)
    f.hours(9, needs=needs)
    assert not f.m.hold_trust.failures and f.m.trial is not None


def test_a_learned_step_remembers_the_need_before_it():
    f = mature(0.018, days=2)
    f.hours(9, needs=0.018)
    assert f.m.trial is not None
    assert f.m.trial["duty"] == pytest.approx(0.018 * (f.target - f.out), abs=0.01)


def test_a_step_without_a_known_need_is_judged_as_before():
    f = mature(0.018, days=8)
    _wrong_step(f, -0.004)
    del f.m.trial["duty"]
    f.hours(9, needs=0.030)
    assert f.m.hold_trust.failures


def test_state_of_the_previous_version_restores_and_keeps_the_need():
    f = mature(0.018, days=8)
    _wrong_step(f, -0.004)
    f.hours(2, needs=0.018)
    data = f.m.serialize()
    m = ValveTpiModel(KP)
    assert m.restore(data) and m.windows == f.m.windows and m.trial == f.m.trial
    old = dict(data, windows=[w[:4] for w in data["windows"]],
               trial={k: v for k, v in data["trial"].items() if k != "duty"})
    assert m.restore(old) and m.hold == f.m.hold
    assert all(w[4] is None for w in m.windows) and "duty" not in m.trial


def test_error_in_the_other_direction_is_a_changed_room_not_harm():
    f = mature(0.018, days=2)
    h = f.m.hold
    for _ in range(3):
        f.day(0.03)
    assert f.m.hold > h and not f.m.hold_trust.failures


def test_growing_swing_counts_as_harm():
    f = mature(0.018, days=2)
    f.hours(9, needs=0.018)
    before = f.m.trial["from"]
    for k in range(9 * 12):
        f.cycle(21.0 + 0.3 * math.sin(k / 2))
    assert f.m.hold == before and f.m.hold_trust.failures


@pytest.mark.parametrize("later, blamed", [(0, True), (vt.HARM_WITHIN_D, False)])
def test_a_step_is_not_blamed_for_what_happens_days_later(later, blamed):
    f = mature(0.018, days=8)
    f.m.trial = {"from": f.m.hold - 0.004, "step": 0.004, "effect": 0.1, "error": 0.02, "swing": 0.02}
    f.m.windows, f.m.changed_at = [], f.t - timedelta(days=later)
    f.hours(9, room=21.3)
    assert bool(f.m.hold_trust.failures) is blamed


def test_tiny_step_is_not_blamed_for_what_it_cannot_cause():
    f = mature(0.018, days=8)
    f.m.trial = {"from": f.m.hold - 0.001, "step": 0.001, "effect": 0.001 * 16 / KP, "error": 0.02, "swing": 0.02}
    f.m.windows, h, f.m.changed_at = [], f.m.hold, f.t
    f.hours(9, room=21.3)
    assert f.m.hold == h and not f.m.hold_trust.failures


async def test_suspicion_of_a_heating_failure_does_not_end_a_recovery(world):
    w = await _valve_zone(world, room=18.0)
    await w.cycle()
    w.c._heating_failure_since = w.clock.now_utc()
    w.c._check_heating_failure = lambda rec: None
    await w.cycle()
    assert w.zr.valve_tpi._target is not None


def test_repeated_failures_suspend_the_adaptation_and_use_deterministic_values():
    f = mature(0.018, days=6)
    assert f.m.parameters(f.t).hold_source == "adaptive"
    pauses = []
    for _ in range(rr.FAILURES_TO_SUSPEND):
        f.m.hold_trust.fail(f.t)
        pauses.append((f.m.hold_trust.pause_until - f.t).days)
    assert pauses == [3, 6, 30]
    p = f.m.parameters(f.t)
    assert (p.hold, p.hold_source) == (vt.HOLD_DEFAULT, "deterministic:suspended")
    assert not f.m.hold_trust.suspended(f.t + timedelta(days=31))


# ── Rise anticipation ────────────────────────────────────────────────────────

def test_learned_anticipation_is_used_only_once_it_is_confirmed():
    f = Feed()
    f.recovery_day(0.8)
    f.recovery_day(0.8)
    p = f.m.parameters(f.t)
    assert f.m.lead > 12.0 and (p.lead_min, p.lead_confirmed) == (12.0, False)
    f.recovery_day(0.8)
    p = f.m.parameters(f.t)
    assert p.lead_source == "adaptive" and p.lead_min == f.m.lead and p.lead_confirmed


def test_a_room_that_needs_no_anticipation_gets_it_back_only_after_several_overshoots():
    f = Feed()
    f.m.lead = 0.0
    f.recovery_day(0.8)
    f.recovery_day(0.8)
    assert f.m.lead == 0.0
    f.recovery_day(0.8)
    assert 0 < f.m.lead <= rr.LEAD_MAX_STEP_MIN


def test_three_recoveries_of_one_day_are_not_enough():
    f = Feed()
    f.m.lead = 0.0
    for _ in range(3):
        f.recovery(0.8)
    assert len(f.m.recoveries) == 3 and f.m.lead == 0.0


def test_no_anticipation_without_overshoot_or_in_a_slow_room():
    f = Feed()
    for _ in range(6):
        f.recovery_day(0.1)
    assert 0 < f.m.lead < 12.0, "a little less each time"
    for lead in (0.0, 12.0):
        f = Feed()
        f.m.lead = lead
        for _ in range(6):
            f.recovery_day(0.5, rise=0.006)
        assert f.m.lead == lead, "it cannot act there"


def test_anticipation_step_day_and_total_limits():
    f = Feed()
    last = f.m.lead
    for _ in range(20):
        f.recovery_day(2.0, rise=0.02)
        assert f.m.lead - last <= rr.LEAD_MAX_STEP_MIN + 1e-9
        last = f.m.lead
    assert f.m.lead == rr.LEAD_MAX_MIN
    f = Feed()
    for _ in range(3):
        f.recovery_day(2.0, rise=0.02)
    start = f.m.lead
    for _ in range(3):
        f.recovery(2.0, rise=0.02)
    assert f.m.lead - start <= rr.LEAD_MAX_DAY_MIN + 1e-9


def test_undershoot_shortens_the_anticipation():
    f = Feed()
    for _ in range(8):
        f.recovery_day(1.0)
    lead = f.m.lead
    f.recovery_day(-0.05)
    assert f.m.lead < lead


def test_two_stalls_in_a_row_roll_back_to_the_last_good_anticipation():
    f = Feed()
    for _ in range(6):
        f.recovery_day(0.8)
    f.recovery_day(0.1)
    good = f.m.good_lead
    f.m.lead += 15
    f.recovery_day(0, stall=True)
    assert not f.m.lead_trust.failures
    f.recovery_day(0, stall=True)
    assert f.m.lead <= good and f.m.lead_trust.paused(f.t)
    before = f.m.lead
    f.recovery_day(1.0)
    assert f.m.lead == before, "paused"


def test_room_that_stops_short_without_anticipation_teaches_nothing():
    f = Feed()
    f.m.lead = 0.0
    for _ in range(4):
        f.recovery_day(0, stall=True)
    assert not f.m.recoveries and f.m.lead == 0.0


def test_single_spike_is_no_overshoot():
    f = Feed()
    for _ in range(4):
        start = f.t
        f.target = 18.0
        for _ in range(6):
            f.cycle(18.0)
        f.target = 21.0
        for k in range(12):
            f.cycle(18.0 + 0.25 * (k + 1))
        for k in range(24):
            f.cycle(21.0, fast=22.5 if k == 5 else 21.0)
        f.t = start + timedelta(days=1)
        f.m.reset_session()
    assert max(r[1] for r in f.m.recoveries) < 0.05


def test_interrupted_recovery_is_not_evaluated():
    f = Feed()
    f.target = 18.0
    f.cycle(18.0)
    f.target = 21.0
    for k in range(8):
        f.cycle(18.0 + 0.25 * k)
    f.cycle(20.0, disturbed=True)
    for k in range(40):
        f.cycle(22.0)
    assert not f.m.recoveries


# ── Freshness ────────────────────────────────────────────────────────────────

def test_old_values_are_not_applied_until_confirmed_again():
    f = mature(0.018, days=8)
    for _ in range(6):
        f.recovery_day(0.8)
    stored = (f.m.hold, f.m.lead)
    f.t += timedelta(days=40)
    p = f.m.parameters(f.t)
    assert (p.hold, p.lead_min) == (vt.HOLD_DEFAULT, 12.0)
    assert p.hold_source == p.lead_source == "deterministic:unconfirmed"
    assert (f.m.hold, f.m.lead) == stored, "kept"
    f.day(0.018)
    assert f.m.parameters(f.t).hold == vt.HOLD_DEFAULT, "one day is not enough"
    f.day(0.018)
    assert f.m.parameters(f.t).hold_source == "adaptive"


def test_old_value_is_not_revived_by_a_room_that_no_longer_needs_it():
    f = mature(0.03, days=12)
    f.t += timedelta(days=40)
    for _ in range(3):
        f.day(0.011)
        assert f.m.parameters(f.t).hold == vt.HOLD_DEFAULT


def test_gap_or_clock_jump_starts_a_new_observation():
    for jump in (timedelta(minutes=16), timedelta(minutes=-30)):
        f = Feed()
        f.hours(3, room=20.8)
        assert f.m._since is not None
        since = f.m._since
        f.t += jump
        f.cycle(20.8)
        assert f.m._since != since and len(f.m._window) == 1
    f = Feed()
    f.hours(1, room=20.8)
    since = f.m._since
    f.t += timedelta(minutes=10)                         # exactly 15 min between two cycles
    f.cycle(20.8)
    assert f.m._since == since


# ── Persistence ──────────────────────────────────────────────────────────────

def test_round_trip_and_restart_in_the_middle_of_a_trial():
    f = mature(0.018, days=2)
    f.recovery_day(0.8)
    state = json.loads(json.dumps(f.m.serialize()))
    m = ValveTpiModel(KP)
    assert m.restore(state) and m.serialize() == f.m.serialize()
    assert m.trial == f.m.trial and m.parameters(f.t) == f.m.parameters(f.t)


@pytest.mark.parametrize("change", [
    {"hold": float("nan")}, {"hold": 0.5}, {"hold": -1}, {"hold": True}, {"hold": "x"}, {"hold": 10 ** 400},
    {"lead": 500}, {"lead": None}, {"version": 99}])
def test_invalid_state_starts_from_the_defaults(change):
    f = mature(0.018, days=4)
    m = ValveTpiModel(KP)
    assert m.restore({**f.m.serialize(), **change}) is False
    assert (m.hold, m.lead, m.parameters(f.t).adaptive) == (0.01, 12.0, False)
    assert m.restore(None) is False and m.restore([1]) is False


def test_malformed_details_are_dropped_without_losing_the_value():
    f = mature(0.018, days=4)
    s = f.m.serialize()
    s.update(windows=[1, ["x", 1, 1, 1], [T0.isoformat(), 9, "a", 0]], recoveries="x",
             trial={"from": "a"}, changed_at=5, hold_trust=7, lead_day=[1], good_hold="z")
    m = ValveTpiModel(KP)
    assert m.restore(s) and m.hold == f.m.hold and m.windows == [] and m.trial is None
    assert m.parameters(f.t).hold == vt.HOLD_DEFAULT, "no evidence left, so not applied"


# ── Coordinator ──────────────────────────────────────────────────────────────

async def _valve_zone(world, *, hold=0.02, lead=0.0, room=20.5, trvs=(TRV,), store=None, prepared=True):
    w = world(learning=True, room=room, trvs=trvs, store=store)
    w.states[VALVE] = ["20", {"min": 0, "max": 100}]
    w.c._auto_valve_map = {TRV: VALVE}
    await w.shadow.async_setup()
    m = w.zr.valve_tpi
    if prepared:
        m.hold, m.lead = hold, lead
        now = w.clock.now_utc()
        for trust in (m.hold_trust, m.lead_trust):
            trust.confirmed = [now - timedelta(days=d) for d in (3, 2, 1)]
    w.c.set_active_control(True)
    return w


async def test_learned_coefficient_reaches_the_valve_and_is_reported(world):
    w = await _valve_zone(world)
    z = await w.cycle()
    expected = compute_tpi(21.0, 20.5, z["outdoor_temp"], KP, 0.02)
    assert z["tpi_duty_cycle"] == expected and float(w.states[VALVE][0]) == round(expected)
    assert z["tpi_coef_source"] == "adaptive_direct_valve" and z["tpi_coef_ext"] == 0.02
    assert z["tpi_coef_int"] == KP
    assert z["tpi_valve_adaptation"]["hold_source"] == "adaptive"


async def test_anticipation_reduces_demand_while_the_room_rises(world):
    w = await _valve_zone(world, hold=0.01, lead=30.0, room=19.0)
    for k in range(6):
        w.states[T][0] = str(round(19.0 + 0.2 * k, 1))
        z = await w.cycle()
    assert z["tpi_anticipation_c"] == pytest.approx(1.2, abs=0.05)
    assert z["tpi_duty_cycle"] == compute_tpi(
        21.0, 20.0 + 30 * 0.04, z["outdoor_temp"], KP, 0.01), "from the reading, not the average behind it"


@pytest.mark.parametrize(("learning", "active"), [(True, False), (False, True), (False, False)])
async def test_without_both_switches_nothing_learned_is_used_or_trained(world, learning, active):
    w = await _valve_zone(world, hold=0.03, lead=30.0)
    await w.cycle()
    w.c.set_learning_switch(learning)
    w.c.set_active_control(active)
    state = w.zr.valve_tpi.serialize()
    for k in range(5):
        w.states[T][0] = str(round(19.0 + 0.2 * k, 1))
        z = await w.cycle()
        room = z["fast_room_temp"] + w.c._recovery.anticipation if w.c._recovery.anticipation else z["current_temp"]
        assert z["tpi_duty_cycle"] == compute_tpi(21.0, room, z["outdoor_temp"], KP, 0.01)
        assert w.c._recovery.anticipation <= 12 * 0.04 + 1e-9
        assert z["tpi_coef_ext"] == 0.01 and z["tpi_coef_source"] == "deterministic_baseline"
    assert w.zr.valve_tpi.serialize() == state
    assert w.zr.valve_tpi._last is None, "the interrupted observation is discarded"


async def test_switching_learning_off_during_a_cycle_sends_no_adaptive_valve_command(world):
    w = await _valve_zone(world, hold=0.05)
    orig = w.c._async_manage_temp_source

    async def toggled(cfg, rec):
        await orig(cfg, rec)
        w.c.set_learning_switch(False)
    w.c._async_manage_temp_source = toggled
    z = await w.cycle()
    assert z["cycle_obsolete"] and not w.sent("set_value")
    w.c._async_manage_temp_source = orig
    z = await w.cycle()
    assert float(w.states[VALVE][0]) == round(compute_tpi(21.0, 20.5, z["outdoor_temp"], KP, 0.01))


async def test_mixed_and_setpoint_zones_stay_deterministic(world):
    w = await _valve_zone(world, hold=0.05, lead=30.0, trvs=(TRV, TRV2))
    z = await w.cycle()
    assert z["tpi_coef_ext"] == 0.01
    assert w.zr.valve_tpi._last is None, "a mixed zone does not train it either"
    w = world(learning=True, room=20.5)
    await w.shadow.async_setup()
    w.zr.valve_tpi.hold = 0.05
    w.c.set_active_control(True)
    z = await w.cycle()
    assert z["tpi_coef_ext"] == 0.01


async def test_missing_outdoor_temperature_uses_a_mild_day(world):
    w = await _valve_zone(world, hold=0.05)

    async def weather():
        return {"weather_condition": "cloudy"}
    w.c.weather_engine.async_get_data = weather
    z = await w.cycle()
    assert z["tpi_duty_cycle"] == compute_tpi(21.0, 20.5, 10.0, KP, 0.05)


async def test_small_corrections_are_held_back_but_never_the_important_ones(world):
    w = await _valve_zone(world, hold=0.01, lead=1.0, room=20.5)
    z = await w.cycle()
    base = float(w.states[VALVE][0])

    async def step(room):
        w.c._sensor_ema[T] = room
        w.states[T][0] = str(room)
        z = await w.cycle()
        return z, [c[3] for c in w.sent("set_value")]
    z, sent = await step(20.47)
    assert abs(z["tpi_duty_cycle"] - base) < TPI_VALVE_MIN_CHANGE_PCT and sent == []
    z, sent = await step(20.3)
    assert sent, "a real change is sent"
    w.states[VALVE][0] = "2"
    z, sent = await step(21.6)
    assert z["tpi_duty_cycle"] == 0 and sent[-1] == 0, "closing is always sent"
    w.states[VALVE][0] = str(round(compute_tpi(21.0, 20.3, z["outdoor_temp"], KP, 0.01)) - 1)
    z, sent = await step(20.3)
    assert sent == []
    w.c.entry.data["comfort_temp"] = 21.1
    w.states[VALVE][0] = str(round(compute_tpi(21.1, 20.3, z["outdoor_temp"], KP, 0.01)) - 1)
    z, sent = await step(20.3)
    assert len(sent) == 1, "a changed target is never held back"


async def test_one_step_of_the_rounded_temperature_must_be_confirmed(world):
    """0.1 °C is 6 % points: flickering sends nothing, a lasting change one cycle later."""
    w = await _valve_zone(world, hold=0.02, room=20.5)

    async def step(room):
        w.c._sensor_ema[T] = room
        w.states[T][0] = str(room)
        await w.cycle()
        return [c[3] for c in w.sent("set_value")]
    await step(20.5)
    for room in (20.4, 20.5, 20.4, 20.5, 20.4, 20.5):
        assert await step(room) == [], room
    assert await step(20.4) == []
    assert len(await step(20.4)) == 1
    assert len(await step(20.2)) == 1, "a large change needs no confirmation"


async def test_closing_completely_is_never_held_back(world):
    w = await _valve_zone(world, hold=0.0, room=20.95)
    await w.cycle()
    w.states[VALVE][0] = "2"
    w.c._sensor_ema[T] = 21.1
    w.states[T][0] = "21.1"
    z = await w.cycle()
    assert z["tpi_duty_cycle"] == 0 and z["_valve_min_change_pct"] > 0
    assert float(w.states[VALVE][0]) == 0


async def test_warm_room_is_never_held_back(world):
    w = await _valve_zone(world, hold=0.05, lead=1.0, room=21.4)
    z = await w.cycle()
    w.states[VALVE][0] = str(round(z["tpi_duty_cycle"]) + 2)
    z = await w.cycle()
    assert z["tpi_duty_cycle"] > 0 and w.sent("set_value")


async def test_deterministic_valve_commands_are_held_back_in_the_same_way(world):
    w = await _valve_zone(world, prepared=False)
    z = await w.cycle()
    duty = round(z["tpi_duty_cycle"])
    for away, sent in ((2, False), (9, False), (11, True)):
        w.states[VALVE][0] = str(duty + away)
        await w.cycle()
        assert bool(w.sent("set_value")) is sent, away


@pytest.mark.parametrize("disturb", ["window", "sensor", "jump", "failure", "dispatch"])
async def test_disturbed_cycles_interrupt_the_observation(world, disturb):
    w = await _valve_zone(world)
    for _ in range(3):
        await w.cycle()
    assert w.zr.valve_tpi._target is not None
    if disturb == "window":
        w.c._check_window_open = lambda *a, **k: True
    elif disturb == "sensor":
        w.states[T][0] = "unavailable"
    elif disturb == "jump":
        w.c._sensor_reseeded = True
    elif disturb == "failure":
        w.c._check_heating_failure = lambda rec: setattr(w.c, "_heating_failure_pauses_learning", True)
    else:
        w.states[VALVE][0] = "90"

        def fail(d, s, data):
            if s == "set_value":
                raise RuntimeError("no")
        w.on_call = fail
    await w.cycle()
    assert w.zr.valve_tpi._target is None, disturb


async def test_state_survives_a_restart_through_the_learning_store(world):
    store = FakeStore()
    w = await _valve_zone(world, hold=0.017, lead=12.0, store=store)
    await w.cycle()
    await w.shadow.async_flush()
    w2 = world(learning=True, store=store, now=w.clock.now_utc())
    await w2.shadow.async_setup()
    assert (w2.zr.valve_tpi.hold, w2.zr.valve_tpi.lead) == (0.017, 12.0)


async def test_store_without_the_new_part_is_still_readable(world):
    store = FakeStore()
    w = await _valve_zone(world, store=store)
    await w.shadow.async_flush()
    zone = next(iter(store.data["zones"].values()))
    # A missing part is an older store; a damaged one is preserved like any other.
    for part in (None, {"version": 1}, "x"):
        zone.pop("valve_tpi", None)
        if part is not None:
            zone["valve_tpi"] = part
        w2 = world(learning=True, store=store)
        await w2.shadow.async_setup()
        assert w2.zr.valve_tpi.hold == vt.HOLD_DEFAULT
        assert w2.shadow._runtime._persistence.writes_blocked is (part is not None)


async def test_reader_failure_falls_back_to_the_deterministic_controller(world):
    w = await _valve_zone(world, hold=0.05)
    w.zr.valve_tpi.parameters = None
    z = await w.cycle()
    assert z["tpi_coef_ext"] == 0.01 and z["tpi_coef_source"] == "deterministic_baseline"
