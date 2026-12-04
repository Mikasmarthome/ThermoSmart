"""Comfort-start feedback: the measured result of pre-heating corrects the pre-heating time."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from custom_components.thermosmart.learning.models.preheat_timing import (
    FACTOR_MAX, FACTOR_MIN, GOAL_MIN, PreheatTimingModel,
)
from custom_components.thermosmart.learning.runtime.lifecycle import LearningRuntimeMode
from tests.helpers_ha_runtime import FakeStore, attach_shadow, make_dispatching_coordinator

T0 = datetime(2026, 1, 5, 6, 0, tzinfo=timezone.utc)
STEP = timedelta(minutes=5)


def morning(m, day, *, base, takes, status="valid", disturbed_at=None, cancel_at=None, lead=None,
            room=18.0):
    """One morning: the pre-heating time is base*factor, the room needs ``takes`` minutes."""
    comfort = T0 + timedelta(days=day)
    planned = base * m.factor(comfort, status)
    lead = planned if lead is None else lead
    start = comfort - timedelta(minutes=5 * round(lead / 5))
    changed, t = False, start - STEP
    while t <= comfort + timedelta(minutes=90):
        since = (t - start).total_seconds() / 60
        changed |= m.observe(
            t, target=17.0 if since < 0 or (cancel_at and since >= cancel_at) else 21.0,
            room=21.0 if since >= takes else room, preheating=0 <= since and t < comfort,
            status=status, planned_min=planned, disturbed=disturbed_at == since)
        t += STEP
    return changed


def days(m, n, first=0, **kw):
    return [morning(m, first + d, **kw) for d in range(n)]


@pytest.mark.parametrize("status", ["valid", "valid_hl_prior", "deterministic_baseline"])
@pytest.mark.parametrize("base, takes", [(120, 60), (100, 130), (180, 200)])
def test_the_room_becomes_warm_in_time(base, takes, status):
    m = PreheatTimingModel()
    days(m, 25, base=base, takes=takes, status=status)
    now = T0 + timedelta(days=25)
    spare = base * m.factor(now, status) - takes
    assert GOAL_MIN - 8 <= spare <= GOAL_MIN + 8


def test_one_factor_per_source():
    m = PreheatTimingModel()
    days(m, 10, base=120, takes=40, status="deterministic_baseline")
    now = T0 + timedelta(days=10)
    assert m.factor(now, "deterministic_baseline") < 0.8
    assert m.factor(now, "valid") == m.factor(now, "valid_hl_prior") == 1.0
    assert m.factor(now, "target_reached") == m.factor(now, "unavailable") == 1.0


def test_no_effect_before_three_mornings_and_small_steps():
    m = PreheatTimingModel()
    days(m, 2, base=120, takes=10)
    assert m.factor(T0 + timedelta(days=2), "valid") == 1.0
    days(m, 1, first=2, base=120, takes=10)
    assert m.factor(T0 + timedelta(days=3), "valid") == pytest.approx(0.9)


def test_bounds():
    m = PreheatTimingModel()
    days(m, 30, base=150, takes=5)
    assert m.factor(T0 + timedelta(days=30), "valid") == FACTOR_MIN
    days(m, 40, first=30, base=60, takes=400)
    assert m.factor(T0 + timedelta(days=70), "valid") == FACTOR_MAX


def test_single_mornings_without_supply_do_not_count():
    m = PreheatTimingModel()
    for d in range(20):
        morning(m, d, base=120, takes=400 if d % 5 == 4 else 100)
    assert m.factor(T0 + timedelta(days=20), "valid") == pytest.approx(1.0, abs=0.04)


@pytest.mark.parametrize("kw", [
    {"disturbed_at": 30},                         # window, sensor, failed command
    {"cancel_at": 30},                            # target changed while pre-heating
    {"lead": 40},                                 # schedule changed: no time to start as planned
    {"status": "unavailable"},
    {"room": 20.5},                               # hardly anything to heat
])
def test_mornings_that_prove_nothing(kw):
    m = PreheatTimingModel()
    assert not any(days(m, 6, base=120, takes=20, **kw))
    assert m.events == {"learned": [], "baseline": []}


def test_a_gap_or_a_restart_drops_the_running_morning():
    for interrupt in (lambda m: m.reset_session(), lambda m: None):
        m = PreheatTimingModel()
        obs = dict(target=21.0, status="valid", planned_min=60.0, disturbed=False)
        m.observe(T0 - 13 * STEP, **{**obs, "target": 17.0}, room=18.0, preheating=False)
        m.observe(T0 - 12 * STEP, **obs, room=18.0, preheating=True)
        interrupt(m)
        t = T0 - 12 * STEP + timedelta(minutes=20 if m._run else 5)
        while t < T0 + timedelta(hours=2):
            assert not m.observe(t, **obs, room=21.0, preheating=t < T0)
            t += STEP


def test_old_evidence_expires():
    m = PreheatTimingModel()
    days(m, 10, base=120, takes=40)
    last = T0 + timedelta(days=9)
    assert m.factor(last + timedelta(days=44), "valid") < 0.8
    assert m.factor(last + timedelta(days=46), "valid") == 1.0
    assert m.factor(last - timedelta(days=1), "valid") == 1.0      # clock went backwards
    days(m, 1, first=70, base=120, takes=100)                      # a new season starts afresh
    assert m.factors["learned"] == 1.0


def test_persistence():
    m = PreheatTimingModel()
    days(m, 6, base=120, takes=40)
    n = PreheatTimingModel()
    assert n.restore(m.serialize()) and n.serialize() == m.serialize()
    for bad in (None, [], {}, {"learned": {"factor": 9.0}}, {"learned": {"factor": float("nan")}},
                {"learned": m.serialize()["learned"]}):
        assert not n.restore(bad)
        assert n.serialize() == PreheatTimingModel().serialize()
    broken = m.serialize()
    broken["learned"]["events"] = [["x", 1.0], [T0.isoformat(), None], 5, [T0.isoformat(), 0.5]]
    assert n.restore(broken) and n.events["learned"] == [(T0, 0.5)]


# ── in the coordinator ───────────────────────────────────────────────────────

async def _zone(active=True, learning=True):
    coord = make_dispatching_coordinator(
        {"schedule_enabled": False, "learning_enabled": learning}, indoor="19.5")
    coord.set_active_control(active)
    shadow = attach_shadow(coord, mode=LearningRuntimeMode.CONTROL, store=FakeStore())
    await shadow.async_setup()
    model = shadow._runtime._zone(shadow._zone).preheat_timing
    now = datetime.fromisoformat(shadow._utcnow_iso())
    for source in model.factors:
        model.factors[source], model.events[source] = 1.4, [(now, 1.4)]
    return coord, shadow, model


async def test_the_factor_is_applied_and_bounded():
    coord, shadow, model = await _zone()
    plain, status = shadow._read_preheat_minutes(19.5, 21.0)
    assert shadow.read_preheat_minutes_safe(19.5, 21.0) == (round(plain * 1.4, 1), status)
    assert shadow.read_preheat_minutes_safe(10.0, 21.0)[0] == 240.0
    assert shadow.read_preheat_minutes_safe(21.0, 21.0) == (0.0, "target_reached")
    assert shadow.preheat_factor_safe(status) == 1.4
    model.factor = None                                            # a defect must not stop pre-heating
    assert shadow.read_preheat_minutes_safe(19.5, 21.0) == (plain, status)


@pytest.mark.parametrize("active, learning, minutes", [(True, True, 91.0), (True, False, 65.0), (False, True, 65.0)])
async def test_only_with_both_switches(active, learning, minutes):
    coord, shadow, model = await _zone(active, learning)
    seen = []
    shadow.observe_preheat_timing_safe = lambda **kw: seen.append(kw)
    zone = (await coord._async_update_data())["zone"]
    assert zone["preheat_minutes"] == minutes
    assert bool(seen) is (active and learning)


async def test_what_the_coordinator_reports():
    coord, shadow, model = await _zone()
    seen = []
    shadow.observe_preheat_timing_safe = lambda **kw: seen.append(kw)
    zone = (await coord._async_update_data())["zone"]
    assert seen[-1] == dict(target=21.0, room=zone["fast_room_temp"], preheating=False, disturbed=False,
                            status=zone["preheat_status"], planned_min=zone["preheat_minutes"])
    assert seen[-1]["room"] == 19.5 and seen[-1]["status"] == "deterministic_baseline"
    coord.set_override(22.0)
    await coord._async_update_data()
    assert seen[-1]["disturbed"] is True, "the user heats now"


async def test_training_and_storage():
    coord, shadow, model = await _zone()
    zone = shadow._runtime._zone(shadow._zone)
    calls = []
    model.observe = lambda ts, **kw: calls.append(kw) or True
    ok = dict(target=21.0, room=19.0, preheating=True, status="valid", planned_min=60.0, disturbed=False)
    shadow.observe_preheat_timing_safe(**ok)
    assert calls == [ok]
    shadow.observe_preheat_timing_safe(**{**ok, "room": None})
    assert len(calls) == 1
    data = zone.serialize()
    assert data["preheat_timing"]["learned"]["factor"] == 1.4
    del model.observe
    zone.preheat_timing.factors["learned"] = 1.0
    assert not [e for e in zone.restore(data) if "preheat" in e]
    assert zone.preheat_timing.factors["learned"] == 1.4
    assert "preheat_timing:restore:defaults" in zone.restore({**data, "preheat_timing": 5})
    model._run = {}
    zone.discard_in_progress()
    assert model._run is None
