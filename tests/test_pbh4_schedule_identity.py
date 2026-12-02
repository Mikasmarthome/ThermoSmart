"""PBH4 F2/F6 — stable schedule-event identity, DST, deterministic clocks.

Pure-schedule tests plus a coordinator-level reproduction of the false
``schedule_change`` boost release. Nothing here reads the real date/time.

    pytest -p no:homeassistant -o asyncio_mode=auto tests/test_pbh4_schedule_identity.py
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from custom_components.thermosmart import schedule
from custom_components.thermosmart.learning.clock import FakeClock

BERLIN = ZoneInfo("Europe/Berlin")
UTC = timezone.utc
CFG = {
    "schedule_enabled": True,
    "sched_wd_morning": "06:00", "sched_wd_night": "22:00",
    "sched_we_morning": "08:00", "sched_we_night": "23:00",
}


def L(y, m, d, hh, mm, ss=0, us=0, tz=BERLIN):
    return datetime(y, m, d, hh, mm, ss, us, tzinfo=tz)


# ── identity stability ──────────────────────────────────────────────────────

def test_event_identity_independent_of_seconds_and_microseconds():
    # Mon 2026-11-30 02:10 .. 05:59 — all cycles point at the same Mon 06:00 event.
    seen = {
        schedule.next_comfort_event(L(2026, 11, 30, 3, 0, s, us), CFG)
        for s in (0, 1, 29, 59) for us in (0, 1, 999999)
    }
    assert seen == {L(2026, 11, 30, 6, 0)}
    ev = next(iter(seen))
    assert ev.second == 0 and ev.microsecond == 0


def test_event_identity_constant_through_the_whole_night():
    ids = {schedule.next_comfort_event(L(2026, 11, 30, 0, 0) + timedelta(minutes=m, seconds=m % 7), CFG)
           for m in range(0, 360)}
    assert ids == {L(2026, 11, 30, 6, 0)}


def test_inside_comfort_and_disabled_have_no_event():
    assert schedule.next_comfort_event(L(2026, 11, 30, 12, 0), CFG) is None
    assert schedule.next_comfort_event(L(2026, 11, 30, 3, 0), {**CFG, "schedule_enabled": False}) is None
    assert schedule.minutes_until_next_comfort(L(2026, 11, 30, 12, 0), CFG) is None


@pytest.mark.parametrize("now, expected", [
    # Mon night (after 22:00) -> Tue weekday 06:00
    (L(2026, 11, 30, 23, 0), L(2026, 12, 1, 6, 0)),
    # Fri evening -> Sat weekend morning 08:00 (day-type change, midnight crossing)
    (L(2026, 12, 4, 22, 30), L(2026, 12, 5, 8, 0)),
    # Sat after midnight (still the Fri->Sat night) -> Sat 08:00
    (L(2026, 12, 5, 1, 0), L(2026, 12, 5, 8, 0)),
    # Sun night -> Mon weekday 06:00
    (L(2026, 12, 6, 23, 30), L(2026, 12, 7, 6, 0)),
    # Sat before weekend morning
    (L(2026, 12, 5, 7, 59), L(2026, 12, 5, 8, 0)),
    # Wed .. Sun cover every weekday
    (L(2026, 12, 2, 5, 0), L(2026, 12, 2, 6, 0)),
    (L(2026, 12, 6, 5, 0), L(2026, 12, 6, 8, 0)),
])
def test_next_event_weekday_weekend_midnight(now, expected):
    assert schedule.next_comfort_event(now, CFG) == expected


def test_configured_local_time_is_preserved_across_seasons():
    # Same local 06:00 in winter (UTC+1) and summer (UTC+2): UTC differs, local does not.
    w = schedule.next_comfort_event(L(2026, 1, 12, 3, 0), CFG)
    s = schedule.next_comfort_event(L(2026, 7, 13, 3, 0), CFG)
    assert (w.hour, w.minute) == (6, 0) and (s.hour, s.minute) == (6, 0)
    assert w.astimezone(UTC).hour == 5 and s.astimezone(UTC).hour == 4


# ── DST ──────────────────────────────────────────────────────────────────────

def test_spring_forward_remaining_from_real_instant():
    # Sat 2026-03-28 23:30 -> Sun 2026-03-29 08:00 weekend morning. Wall clock says 8.5 h,
    # the real distance is 7.5 h because 02:00->03:00 does not exist.
    now = L(2026, 3, 28, 23, 30)
    assert schedule.minutes_until_next_comfort(now, CFG) == 450
    ev = schedule.next_comfort_event(now, CFG)
    assert ev == L(2026, 3, 29, 8, 0) and ev.utcoffset() == timedelta(hours=2)


def test_fall_back_remaining_from_real_instant():
    # Sat 2026-10-24 23:30 -> Sun 2026-10-25 08:00; the night has 25 real hours.
    now = L(2026, 10, 24, 23, 30)
    assert schedule.minutes_until_next_comfort(now, CFG) == 570
    ev = schedule.next_comfort_event(now, CFG)
    assert ev == L(2026, 10, 25, 8, 0) and ev.utcoffset() == timedelta(hours=1)


def test_nonexistent_local_time_moves_forward_deterministically():
    cfg = {**CFG, "sched_we_morning": "02:30"}
    ev = schedule.next_comfort_event(L(2026, 3, 28, 23, 30), cfg)
    # 02:30 on 2026-03-29 does not exist -> the first valid instant AFTER the gap: 03:00 CEST
    # (NOT 03:30 = 02:30 + gap). That is also when the wall-clock slot resolution flips.
    assert ev.astimezone(BERLIN).replace(tzinfo=None) == datetime(2026, 3, 29, 3, 0)
    assert ev.astimezone(UTC) == datetime(2026, 3, 29, 1, 0, tzinfo=UTC)
    # consistency with schedule resolution: comfort starts exactly at that instant
    before = (ev.astimezone(UTC) - timedelta(minutes=1)).astimezone(BERLIN)
    assert schedule.schedule_slot_target(before, cfg, comfort_temp=21.0, night_temp=18.0) == 18.0
    assert schedule.schedule_slot_target(ev, cfg, comfort_temp=21.0, night_temp=18.0) == 21.0


def test_ambiguous_local_time_is_first_occurrence():
    cfg = {**CFG, "sched_we_morning": "02:30"}
    ev = schedule.next_comfort_event(L(2026, 10, 24, 23, 30), cfg)
    # 02:30 occurs twice on 2026-10-25; the first (CEST, UTC+2) is the event.
    assert ev.astimezone(UTC) == datetime(2026, 10, 25, 0, 30, tzinfo=UTC)


def test_identity_stable_across_dst_boundary_cycles():
    # Cycles every minute through the spring-forward night: one identity throughout.
    start = datetime(2026, 3, 28, 22, 30, tzinfo=UTC).astimezone(BERLIN)
    ids = set()
    for i in range(0, 500):
        now = (start.astimezone(UTC) + timedelta(minutes=i, seconds=17)).astimezone(BERLIN)
        ev = schedule.next_comfort_event(now, CFG)
        if ev is not None:
            ids.add(ev.astimezone(UTC))
    assert len(ids) <= 2  # at most the 03-29 08:00 event (and none other before it)
    assert datetime(2026, 3, 29, 6, 0, tzinfo=UTC) in ids


def test_naive_input_stays_naive_and_consistent():
    now = datetime(2026, 11, 30, 3, 0, 5)
    ev = schedule.next_comfort_event(now, CFG)
    assert ev == datetime(2026, 11, 30, 6, 0) and ev.tzinfo is None
    assert schedule.minutes_until_next_comfort(now, CFG) == 180


def test_minutes_round_up_like_the_legacy_whole_minute_result():
    assert schedule.minutes_until_next_comfort(L(2026, 11, 30, 5, 30, 45), CFG) == 30
    assert schedule.minutes_until_next_comfort(L(2026, 11, 30, 5, 30, 0), CFG) == 30
    assert schedule.minutes_until_next_comfort(L(2026, 11, 30, 5, 59, 59), CFG) == 1


def test_schedule_edit_changes_identity():
    now = L(2026, 11, 30, 3, 0)
    a = schedule.next_comfort_event(now, CFG)
    b = schedule.next_comfort_event(now, {**CFG, "sched_wd_morning": "06:30"})
    assert a != b and b == L(2026, 11, 30, 6, 30)


# ── coordinator level: no false schedule_change release ──────────────────────

import tests.test_h1_corrections as h1  # noqa: E402  (shared real-pipeline helpers)


@pytest.mark.asyncio
@pytest.mark.parametrize("start_utc", [
    # PREHEAT window of a weekday morning (event 06:00 local == UTC in the test zone)
    datetime(2026, 12, 2, 5, 0, 3, 123456, tzinfo=UTC),   # Wednesday
    datetime(2026, 12, 3, 5, 0, 41, 999000, tzinfo=UTC),  # Thursday
    datetime(2026, 12, 7, 5, 10, 0, 1, tzinfo=UTC),       # Monday
    datetime(2026, 12, 5, 7, 0, 30, 5, tzinfo=UTC),       # Saturday (weekend 08:00)
])
async def test_boost_not_released_by_drifting_schedule_identity(start_utc):
    clock = FakeClock(start_utc)
    coord, shadow = await h1._mature_boost_coord(clock=clock)
    r1 = await h1._mature_cycle(coord, fast=19.0, ema=19.0)
    ids1 = shadow._last_comfort_time_utc
    clock.advance(11.37)  # a cycle later: seconds/microseconds differ
    r2 = await h1._mature_cycle(coord, fast=19.0, ema=19.0)
    ids2 = shadow._last_comfort_time_utc
    assert ids1 is not None and ids1 == ids2, "event identity must not drift between cycles"
    assert r2.get("_boost_rejection_reason") != "schedule_change"
    assert r1.get("_boost_rejection_reason") != "schedule_change"


# ── L5: preheat lifecycle (reproduction at coordinator level) ────────────────

from unittest.mock import MagicMock  # noqa: E402
from custom_components.thermosmart.const import HEATING_MODE_AUTO  # noqa: E402
from tests.helpers import make_coordinator, make_state, set_hass_states  # noqa: E402

_PH_WEATHER = {"temperature": 5.0}
_PH_CFG_EXTRA: dict = {}


async def _ph_cycle(coord, clock, temp, *, mode=HEATING_MODE_AUTO, cfg=None):
    set_hass_states(coord, {"sensor.test_temp": make_state(str(temp))})
    # the EMA would smooth; feed the raw reading directly into the EMA state
    coord._sensor_ema["sensor.test_temp"] = temp
    coord._sensor_fast_prev_raw.pop("sensor.test_temp", None)
    return await coord._compute_recommendation(cfg or coord.zone_cfg, _PH_WEATHER, mode)


def _ph_coord(start_utc, **cfg_over):
    clock = FakeClock(start_utc)
    coord = make_coordinator({"learning_enabled": False, **cfg_over}, clock=clock)
    coord._is_summer = False
    return coord, clock


@pytest.mark.asyncio
async def test_preheat_does_not_oscillate_while_room_warms():
    # Wed 2026-12-02, event 06:00 (test zone is UTC). Room 17.0 °C, comfort 21 °C.
    coord, clock = _ph_coord(datetime(2026, 12, 2, 3, 0, 0, tzinfo=UTC))
    targets, actives = [], []
    temp = 17.0
    for _ in range(47):  # 47 cycles of 4 minutes: 03:00 .. 06:08
        r = await _ph_cycle(coord, clock, round(temp, 2))
        targets.append(r["effective_target"]); actives.append(r["preheat_active"])
        clock.advance(240)
        # the room warms ~1.8 °C/h while the comfort target is active, cools slowly otherwise
        temp = min(21.5, temp + 0.12) if r["effective_target"] == 21.0 else temp - 0.01
    first = actives.index(True)
    # once preheat started, the comfort target holds until the event, never falling back
    assert first > 0 and targets[0] == 18.0  # it started LATER, not at the first cycle
    for i in range(first, len(targets)):
        assert targets[i] == 21.0, (i, targets[i], actives[i])
    # the target never flips back and forth: at most one 18 -> 21 transition
    flips = sum(1 for a, b in zip(targets, targets[1:]) if a != b)
    assert flips == 1


# ── F3: boost lifecycle after a target change ────────────────────────────────

@pytest.mark.asyncio
async def test_boost_eligible_again_after_target_change_following_release():
    clock = FakeClock(datetime(2026, 12, 2, 12, 0, 0, tzinfo=UTC))  # Wednesday, inside comfort
    coord, shadow = await h1._mature_boost_coord(clock=clock)
    r1 = await h1._mature_cycle(coord, fast=19.0, ema=19.0)
    assert r1.get("learning_boost_adjusted") is True
    clock.advance(60)
    r2 = await h1._mature_cycle(coord, fast=21.0, ema=19.6)
    assert r2.get("_boost_rejection_reason") == "target_reached"
    # the user raises the comfort target; the room is now clearly below the NEW target
    coord.entry.data = {**coord.entry.data, "comfort_temp": 23.0}
    clock.advance(60)
    r3 = await h1._mature_cycle(coord, fast=19.0, ema=19.0)
    assert r3["effective_target"] == 23.0
    assert r3.get("_boost_rejection_reason") != "target_change", "stale released lifecycle blocks boost"
    assert r3.get("learning_boost_adjusted") is True


@pytest.mark.asyncio
async def test_active_boost_terminated_on_target_change_then_eligible_next_cycle():
    clock = FakeClock(datetime(2026, 12, 2, 12, 0, 0, tzinfo=UTC))
    coord, shadow = await h1._mature_boost_coord(clock=clock)
    r1 = await h1._mature_cycle(coord, fast=19.0, ema=19.0)
    assert r1.get("learning_boost_adjusted") is True
    coord.entry.data = {**coord.entry.data, "comfort_temp": 22.0}
    clock.advance(60)
    r2 = await h1._mature_cycle(coord, fast=19.0, ema=19.0)
    # the obsolete boost (bound to 21 °C) is terminated, no stale offset reaches the new target
    assert r2.get("_boost_rejection_reason") == "target_change"
    assert r2.get("learning_boost_adjusted") is not True
    assert r2["effective_target"] == 22.0
    assert float(r2.get("applied_boost_offset_c") or 0.0) == 0.0
    clock.advance(60)
    r3 = await h1._mature_cycle(coord, fast=19.0, ema=19.0)
    assert r3.get("learning_boost_adjusted") is True, "boost must be eligible again for the new target"
    clock.advance(60)
    r4 = await h1._mature_cycle(coord, fast=22.0, ema=20.0)
    assert r4.get("_boost_rejection_reason") == "target_reached"
    assert r4["trv_setpoint"] == 22.0


# ── L5: lifecycle edges (cancel / suspend / restart / learned vs deterministic) ──

async def _started_preheat(extra=None):
    coord, clock = _ph_coord(datetime(2026, 12, 2, 3, 0, 0, tzinfo=UTC), **(extra or {}))
    temp = 17.0
    for _ in range(30):
        r = await _ph_cycle(coord, clock, temp)
        if r["preheat_active"]:
            return coord, clock, r, temp
        clock.advance(240)
    raise AssertionError("preheat never started")


@pytest.mark.asyncio
async def test_latch_holds_even_when_recalculated_duration_is_zero():
    coord, clock, r, _t = await _started_preheat()
    assert coord._preheat_latch is not None
    clock.advance(240)
    r = await _ph_cycle(coord, clock, 21.0)  # room already at comfort: duration recalculates to 0
    assert r["preheat_minutes"] == 0 and r["preheat_active"] is True and r["preheat_latched"] is True
    assert r["effective_target"] == 21.0   # target held; TPI regulates (no setback/comfort flip)


@pytest.mark.asyncio
async def test_latch_released_when_event_is_reached():
    coord, clock, r, _t = await _started_preheat()
    clock.set_utc(datetime(2026, 12, 2, 6, 0, 1, tzinfo=UTC))
    r = await _ph_cycle(coord, clock, 21.0)
    assert coord._preheat_latch is None and r["preheat_active"] is False
    assert r["effective_target"] == 21.0   # now the regular comfort window


@pytest.mark.asyncio
async def test_schedule_edit_during_preheat_invalidates_the_obsolete_event():
    coord, clock, r, _t = await _started_preheat()
    coord.entry.data = {**coord.entry.data, "sched_wd_morning": "09:00"}
    clock.advance(240)
    r = await _ph_cycle(coord, clock, 20.5)
    assert r["preheat_active"] is False and r["preheat_latched"] is False
    assert coord._preheat_latch is None and r["effective_target"] == 18.0


@pytest.mark.asyncio
async def test_schedule_disabled_during_preheat_clears_latch():
    coord, clock, r, _t = await _started_preheat()
    coord.entry.data = {**coord.entry.data, "schedule_enabled": False}
    clock.advance(240)
    r = await _ph_cycle(coord, clock, 19.0)
    assert coord._preheat_latch is None and r["preheat_latched"] is False


@pytest.mark.asyncio
async def test_mode_change_cancels_and_return_to_auto_starts_fresh():
    from custom_components.thermosmart.const import HEATING_MODE_AWAY
    coord, clock, r, _t = await _started_preheat()
    clock.advance(240)
    r = await _ph_cycle(coord, clock, 19.0, mode=HEATING_MODE_AWAY)
    assert coord._preheat_latch is None and r["preheat_active"] is False
    clock.advance(240)
    r = await _ph_cycle(coord, clock, 19.0)  # back in AUTO, 19 °C: needs ~1.3 h, ~1.4 h left
    assert r["preheat_latched"] is False  # a NEW start decision, not a resurrected latch


@pytest.mark.asyncio
async def test_comfort_target_change_cancels_latch():
    coord, clock, r, _t = await _started_preheat()
    coord.entry.data = {**coord.entry.data, "comfort_temp": 22.0}
    clock.advance(240)
    r = await _ph_cycle(coord, clock, 19.0)
    assert r["preheat_latched"] is False
    assert coord._preheat_latch is None or coord._preheat_latch[1] == 22.0


@pytest.mark.asyncio
async def test_manual_override_has_priority_and_latch_is_only_suspended():
    coord, clock, r, _t = await _started_preheat()
    coord._override = 19.5
    coord._override_schedule_period = coord._current_schedule_period()
    clock.advance(240)
    r = await _ph_cycle(coord, clock, 19.0)
    assert r["effective_target"] == 19.5 and r["override_active"] is True
    assert coord._preheat_latch is not None  # suspended, not cancelled
    coord._override = None
    coord._override_schedule_period = None
    clock.advance(240)
    r = await _ph_cycle(coord, clock, 19.5)
    assert r["effective_target"] == 21.0 and r["preheat_latched"] is True


@pytest.mark.asyncio
async def test_restart_mid_preheat_is_deterministic():
    coord, clock, r, temp = await _started_preheat()
    clock.advance(240)
    # a fresh coordinator (restart/reload) has no latch and decides again from first principles
    coord2, clock2 = _ph_coord(clock.now_utc())
    assert coord2._preheat_latch is None
    r2 = await _ph_cycle(coord2, clock2, 18.0)
    r3 = await _ph_cycle(coord2, clock2, 18.0)
    assert (r2["preheat_active"], r2["effective_target"]) == (r3["preheat_active"], r3["effective_target"])
    assert r2["preheat_latched"] is False


@pytest.mark.asyncio
async def test_weekend_event_latch_uses_weekend_morning():
    coord, clock = _ph_coord(datetime(2026, 12, 5, 4, 0, 0, tzinfo=UTC))  # Saturday, event 08:00
    seen = None
    temp = 17.0
    for _ in range(40):
        r = await _ph_cycle(coord, clock, temp)
        if r["preheat_active"]:
            seen = r["preheat_event_utc"]; break
        clock.advance(240)
    assert seen == "2026-12-05T08:00:00+00:00"


@pytest.mark.asyncio
async def test_learned_preheat_holds_target_like_deterministic():
    from tests.helpers_ha_runtime import attach_shadow, inject_learned_thermal_state, FakeStore
    from custom_components.thermosmart.learning.runtime.lifecycle import LearningRuntimeMode
    coord, clock = _ph_coord(datetime(2026, 12, 2, 4, 30, 0, tzinfo=UTC))
    coord.set_active_control(True)
    shadow = attach_shadow(coord, mode=LearningRuntimeMode.CONTROL, store=FakeStore(), clock=clock)
    await shadow.async_setup()
    inject_learned_thermal_state(shadow, heat_rate_c_per_h=2.0)
    coord.entry.data = {**coord.entry.data, "learning_enabled": True}
    temp, targets = 17.0, []
    for _ in range(25):
        r = await _ph_cycle(coord, clock, round(temp, 2))
        targets.append(r["effective_target"])
        clock.advance(240)
        temp = min(21.5, temp + 0.13) if r["effective_target"] == 21.0 else temp
    first = targets.index(21.0)
    assert all(t == 21.0 for t in targets[first:]), targets


@pytest.mark.asyncio
async def test_boost_started_in_preheat_survives_the_event_boundary():
    """A boost applied during preheat is bound to the upcoming event. Reaching that event is the
    normal start of comfort (same 21 °C target) — not a 'schedule change' — so the boost keeps
    running until its own target-reached/overshoot/timeout release."""
    clock = FakeClock(datetime(2026, 12, 2, 5, 58, 30, tzinfo=UTC))
    coord, shadow = await h1._mature_boost_coord(clock=clock)
    r1 = await h1._mature_cycle(coord, fast=19.0, ema=19.0)
    assert r1["preheat_active"] is True and r1.get("learning_boost_adjusted") is True
    clock.set_utc(datetime(2026, 12, 2, 6, 0, 30, tzinfo=UTC))
    r2 = await h1._mature_cycle(coord, fast=19.0, ema=19.0)
    assert r2["preheat_active"] is False and r2["effective_target"] == 21.0
    assert r2.get("_boost_rejection_reason") != "schedule_change"
    assert r2.get("learning_boost_adjusted") is True, r2.get("_boost_rejection_reason")


@pytest.mark.asyncio
async def test_boost_released_when_its_event_vanishes_before_being_reached():
    clock = FakeClock(datetime(2026, 12, 2, 5, 0, 0, tzinfo=UTC))
    coord, shadow = await h1._mature_boost_coord(clock=clock)
    r1 = await h1._mature_cycle(coord, fast=19.0, ema=19.0)
    assert r1.get("learning_boost_adjusted") is True
    coord.entry.data = {**coord.entry.data, "schedule_enabled": False}  # edit: event disappears
    clock.advance(60)
    r2 = await h1._mature_cycle(coord, fast=19.0, ema=19.0)
    assert r2.get("_boost_rejection_reason") in ("schedule_change", "target_change")


@pytest.mark.asyncio
@pytest.mark.parametrize("reason, marker", [
    ("released_overshoot_risk", "deescalation_hard"),
    ("released_afterheat_sufficient", "deescalation_hard"),
    ("released_tpi_sufficient", "deescalation_soft"),
])
async def test_deescalation_is_a_transition_not_a_permanent_block(reason, marker):
    clock = FakeClock(datetime(2026, 12, 2, 12, 0, 0, tzinfo=UTC))
    coord, shadow = await h1._mature_boost_coord(clock=clock)
    r1 = await h1._mature_cycle(coord, fast=19.0, ema=19.0)
    assert r1.get("learning_boost_adjusted") is True
    shadow._boost_model().release_lifecycle(reason, shadow._utcnow_iso())
    reasons = []
    for _ in range(6):
        clock.advance(30)
        r = await h1._mature_cycle(coord, fast=19.0, ema=19.0)
        reasons.append(r.get("_boost_rejection_reason"))
    # the offset is removed in a bounded number of cycles, then evaluation resumes:
    assert reasons.count(marker) <= 4
    assert reasons[-1] != marker, reasons
