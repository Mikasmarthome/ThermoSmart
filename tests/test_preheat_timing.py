"""Comfort-start feedback: the measured result of pre-heating corrects the pre-heating time."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from custom_components.thermosmart.export import _learning_research_daily_export
from custom_components.thermosmart.learning.models.preheat_timing import (
    FACTOR_MAX, FACTOR_MIN, GOAL_MIN, LOG_ENTRIES, ComfortMinutes, ComfortStartLog, PreheatTimingModel,
)
from custom_components.thermosmart.learning.runtime.lifecycle import LearningRuntimeMode
from custom_components.thermosmart.learning.storage.research_daily_persistence import (
    RESEARCH_DAILY_RETENTION_MAX_DAYS,
)
from custom_components.thermosmart.learning.storage.retention import CLOCK_CONFIRM_DAYS
from custom_components.thermosmart.learning.storage.research_daily_serialization import (
    deserialize_research_daily_bucket,
)
from tests.helpers_ha_runtime import (
    FakeStore, attach_shadow, inject_learned_thermal_state, make_dispatching_coordinator,
)
from tests.test_switch_safety_handover import T, world  # noqa: F401  (fixture)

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


# ── after a restart ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("rate, factors, before, heats", [
    # Pre-heating takes 125 minutes with the formula, 44 minutes (4 C/h) or 180 (0.6 C/h) as learned.
    (4.0, {"learned": 1.2, "baseline": 1.0}, 100, False),
    (4.0, {"learned": 1.0, "baseline": 1.5}, 150, False),
    (0.6, {"learned": 1.0, "baseline": 0.5}, 150, True),
    (None, {"learned": 1.0, "baseline": 0.5}, 100, False),
    (None, {"learned": 1.0, "baseline": 1.4}, 150, True),
])
async def test_a_restart_changes_neither_the_factor_nor_the_start(world, rate, factors, before, heats):  # noqa: F811
    comfort = datetime(2026, 1, 13, 6, 0, tzinfo=timezone.utc)
    store, cfg = FakeStore(), {"schedule_enabled": True}

    def switches_on(w):
        w.c.set_learning_switch(True)
        w.c.set_active_control(True)

    def seen(w, z):
        return (z["preheat_minutes"], z["preheat_status"], w.shadow.preheat_factor_safe(z["preheat_status"]),
                z["preheat_active"], z["effective_target"])
    w = world(learning=True, room=18.0, now=comfort - timedelta(hours=5), cfg=cfg, store=store)
    await w.shadow.async_setup()
    if rate:
        inject_learned_thermal_state(w.shadow, heat_rate_c_per_h=rate)
    for source, factor in factors.items():
        w.zr.preheat_timing.factors[source] = factor
        w.zr.preheat_timing.events[source] = [(w.clock.now_utc(), factor)]
    w.c.set_mode("auto")
    switches_on(w)
    await w.cycle(minutes=300 - before - 5)      # long before any pre-heating
    await w.cycle()
    w.shadow.runtime.mark_dirty()
    await w.shadow.async_flush()

    # As in __init__.py: the first cycle runs before the learned state and the switches are restored.
    r = world(learning=True, room=18.0, now=w.clock.now_utc(), cfg=cfg, store=store)
    r.c.set_mode("auto")
    shadow, r.c._learning_shadow = r.c._learning_shadow, None
    await r.cycle(minutes=0)
    r.c.attach_learning_shadow(shadow)
    await shadow.async_setup()
    switches_on(r)
    for _ in range(3):
        expected = seen(w, await w.cycle())
        assert expected[3] is heats
        assert seen(r, await r.cycle()) == expected


# ── Log of comfort starts ────────────────────────────────────────────────────

def watch(log, takes, *, lead=60, until=240, skip=(), day=0, restart_at=None, at=None):
    """One morning in 5-minute cycles; the room is warm ``takes`` minutes after the start."""
    comfort = T0 + timedelta(days=day)
    for minute in range(-lead - 30, until, 5):
        if minute in skip:
            continue
        if restart_at == minute:
            stored = json.loads(json.dumps(log.serialize()))
            log = ComfortStartLog()
            log.restore(stored)
        since = minute + lead
        kw = dict(event=comfort if minute < 0 else None, applies=True, target=21.0,
                  goal=21.0 if since >= 0 else 17.0, room=21.0 if since >= takes else 18.0,
                  preheating=0 <= since and minute < 0, planned_min=float(lead), source="learned",
                  window_open=False, heating_failure=False)
        kw.update((at or {}).get(minute, {}))
        log.observe(comfort + timedelta(minutes=minute), **kw)
    return log


@pytest.mark.parametrize("takes, result, late", [
    (30, "on_time", -30.0), (60, "on_time", 0.0), (70, "on_time", 10.0), (75, "late", 15.0),
    (200, "late", 140.0), (999, "not_reached", None)])
def test_log_says_when_the_room_was_warm(takes, result, late):
    (entry,) = watch(ComfortStartLog(), takes).snapshot()
    assert (entry["result"], entry["late_min"]) == (result, late)
    assert entry["comfort_start"] == T0.isoformat()
    assert entry["preheat_start"] == (T0 - timedelta(minutes=60)).isoformat()
    assert (entry["planned_min"], entry["source"], entry["start_c"]) == (60.0, "learned", 18.0)
    assert entry["comfort_c"] == (21.0 if takes <= 60 else 18.0)
    assert not (entry["gap"] or entry["window_open"] or entry["heating_failure"])
    assert (entry["reached"] is None) is (late is None)


def test_log_without_pre_heating_and_what_went_wrong():
    warm = watch(ComfortStartLog(), 0, lead=0).snapshot()
    assert [(e["result"], e["preheat_start"], e["planned_min"]) for e in warm] == [("on_time", None, None)]
    (entry,) = watch(ComfortStartLog(), 120, at={
        20: {"window_open": True, "goal": 5.0}, 40: {"heating_failure": True}}).snapshot()
    assert entry["result"] == "late" and entry["window_open"] and entry["heating_failure"]


@pytest.mark.parametrize("change", [{"applies": False}, {"target": 22.0}, {"event": T0 + timedelta(hours=1)}])
def test_log_of_a_cancelled_start(change):
    log = watch(ComfortStartLog(), 999, until=0, at={-20: change})
    assert log.snapshot()[0]["result"] == "cancelled"
    log = watch(ComfortStartLog(), 999, until=0, at={-80: change})
    assert log.snapshot() == [], "nothing had started yet"


@pytest.mark.parametrize("at", [-75, -30, 0, 30])
def test_log_goes_on_after_a_short_restart(at):
    straight = watch(ComfortStartLog(), 100).snapshot()
    assert watch(ComfortStartLog(), 100, restart_at=at).snapshot() == straight


def test_log_after_a_long_interruption():
    (entry,) = watch(ComfortStartLog(), 100, skip=range(-20, 90, 5), restart_at=90).snapshot()
    assert entry["result"] == "interrupted" and entry["late_min"] is None and entry["reached"] is None
    (entry,) = watch(ComfortStartLog(), 100, skip=range(-40, -10, 5), restart_at=-10).snapshot()
    assert entry["result"] == "late" and entry["gap"], "watched again before the room was warm"
    (entry,) = watch(ComfortStartLog(), 999, skip=range(-20, 230, 5), restart_at=230).snapshot()
    assert entry["result"] == "interrupted"


def test_log_is_bounded_and_survives_damage():
    log = ComfortStartLog()
    for day in range(LOG_ENTRIES + 3):
        watch(log, 30, day=day)
    kept = log.snapshot()
    assert len(kept) == LOG_ENTRIES and kept[-1]["comfort_start"] == (T0 + timedelta(days=12)).isoformat()
    again = ComfortStartLog()
    again.restore(json.loads(json.dumps(log.serialize())))
    again.restore(log.serialize())
    assert again.snapshot() == kept, "restoring twice adds nothing"
    for bad in (None, 5, {}, {"entries": 5, "run": 5, "last": 5}, {"entries": [5, {}, {"result": "late"}]},
                {"entries": [{**kept[0], "result": "x"}], "run": {**kept[0], "comfort_start": "x"}}):
        empty = ComfortStartLog()
        empty.restore(bad)
        assert empty.snapshot() == [] and empty._run is None


async def _night(world, learning_on, log=True, restart=False, heats=0.1, cancel=False):
    start = datetime(2026, 1, 13, 2, 0, tzinfo=timezone.utc)
    cfg = {"schedule_enabled": True}

    async def session(now, room, saved=None):
        w = world(learning=True, room=room, now=now, cfg=cfg)
        await w.shadow.async_setup()
        w.c.set_mode("auto")
        w.c.set_learning_switch(learning_on)
        w.c.set_active_control(True)
        if saved is not None:
            w.c.handover_restore(saved)
        if not log:
            w.c._note_comfort_start = lambda *a: None
        return w
    w, room, planned = await session(start, 18.5), 18.5, []
    for i in range(110):
        z = await w.cycle()
        planned.append((z["preheat_minutes"], z["preheat_active"], z["effective_target"], w.sp()))
        if z["effective_target"] > 20:
            room = min(21.0, room + heats)
            if restart and z["preheat_active"] and room > 19.5:
                restart = False
                w = await session(w.clock.now_utc(), round(room, 1),
                                  json.loads(json.dumps(w.c.handover_persist())))
            if cancel and z["preheat_active"] and room > 19.5:
                w.c.set_mode("away")
        w.states[T][0] = str(round(room, 1))
    return w.c.comfort_start_snapshot(), planned


@pytest.mark.parametrize("learning_on", [True, False])
async def test_log_in_the_real_cycle(world, learning_on):
    (entry,), planned = await _night(world, learning_on)
    assert entry["result"] == "on_time" and entry["source"] == "deterministic"
    assert entry["planned_min"] > 0 and entry["start_c"] == pytest.approx(18.5) and entry["comfort_c"] > 20.5
    (slow,), _ = await _night(world, learning_on, heats=0.05)
    assert slow["result"] == "late" and slow["late_min"] > 10 and slow["comfort_c"] < 20.5
    (stopped,), _ = await _night(world, learning_on, cancel=True)
    assert stopped["result"] == "cancelled"
    _, without = await _night(world, learning_on, log=False)
    assert without == planned, "watching changes neither pre-heating nor setpoints"
    (after,), _ = await _night(world, learning_on, restart=True)
    assert after == entry, "a restart in between"


# ── Minutes of the comfort period (diagnostics only) ─────────────────────────

W1 = "binary_sensor.w1"


def _comfort(ts):
    return 6 <= ts.hour < 22


def _minutes(points, **kw):
    """Feed ``(minutes after T0, room)``; returns the sum per day."""
    log, days = ComfortMinutes(), {}
    for minute, room in points:
        args = dict(applies=True, target=21.0, room=room, window_open=False, in_comfort=_comfort)
        for day, new in log.observe(T0 + timedelta(minutes=minute), **{**args, **kw}).items():
            total = days.setdefault(day, {})
            for kind, value in new.items():
                total[kind] = total.get(kind, 0.0) + value
    return days


@pytest.mark.parametrize("room, kind", [
    (20.5, None), (20.4, "too_cold"), (21.5, None), (21.6, "too_warm"), (None, "no_value"),
    (float("nan"), "no_value")])
def test_minutes_count_from_more_than_half_a_degree(room, kind):
    expected = {"total": 10.0, **({kind: 10.0} if kind else {})}
    assert _minutes([(0, room), (5, room), (10, room)]) == {"2026-01-05": expected}
    assert _minutes([(0, room), (10, room)], window_open=True) == {
        "2026-01-05": {"total": 10.0, "window_open": 10.0}}
    assert _minutes([(0, room), (10, room)], applies=False) == {}
    assert _minutes([(0, room), (10, room)], target=None) == {}


def test_minutes_begin_and_end_with_the_comfort_period():
    assert _minutes([(-8, 18.0), (2, 18.0)]) == {"2026-01-05": {"total": 2.0, "too_cold": 2.0}}
    assert _minutes([(16 * 60 - 3.5, 21.0), (16 * 60 + 4, 21.0)]) == {"2026-01-05": {"total": 3.5}}
    assert _minutes([(-20, 18.0), (-10, 18.0), (0, 18.0)]) == {}


def test_minutes_belong_to_their_utc_day():
    days = _minutes([(17 * 60 + 53, 21.0), (18 * 60 + 5, 21.0)], in_comfort=lambda ts: True)
    assert days == {"2026-01-05": {"total": 7.0}, "2026-01-06": {"total": 5.0}}


@pytest.mark.parametrize("jump", [15.1, 600, -30, 0])
def test_minutes_of_a_gap_or_a_clock_change_do_not_count(jump):
    assert _minutes([(60, 18.0), (65, 18.0), (65 + jump, 18.0), (70 + jump, 18.0)]) == {
        "2026-01-05": {"total": 10.0, "too_cold": 10.0}}
    assert _minutes([(60, 18.0), (75, 18.0)]) == {"2026-01-05": {"total": 15.0, "too_cold": 15.0}}


async def _day(world, *, learning_on=True, room=lambda m: 21.0, cfg=None, note=None, act=None, skip=()):
    """A Tuesday from 03:00 to 23:30, comfort 06:00-22:00; ``room`` gets the minutes since 06:00."""
    w = world(learning=True, room=18.0, now=datetime(2026, 1, 13, 3, 0, tzinfo=timezone.utc),
              cfg={"schedule_enabled": True, "window_sensors": [W1], **(cfg or {})})
    w.states[W1] = ["off", {}]
    w.c.set_mode("auto")
    w.c.set_learning_switch(learning_on)
    w.c.set_active_control(True)
    if note is not None:
        w.c._note_comfort_minutes = note
    seen = []
    for minute in range(-180, 1050, 5):
        if minute in skip:
            w.clock.advance(300)
            continue
        if act is not None:
            act(w, minute)
        value = room(minute)
        w.states[T][0] = "unavailable" if value is None else str(value)
        z = await w.cycle()
        seen.append((z["effective_target"], z["preheat_active"], z["window_open"], list(w.calls)))
    block = _learning_research_daily_export(w.c, now=w.clock.now_utc())
    (day,) = block["daily"]
    assert day["bucket_date"] == "2026-01-13"
    assert day.get("comfort_minutes") == block["summary"].get("comfort_minutes")
    return day.get("comfort_minutes"), seen, w


@pytest.mark.parametrize("learning_on", [True, False])
async def test_a_day_that_was_warm_in_time(world, learning_on):  # noqa: F811
    minutes, _, _ = await _day(world, learning_on=learning_on)
    assert minutes == {"total": 960.0}


async def test_a_day_that_was_warm_too_late(world):  # noqa: F811
    # 18 to 20.5 degrees in steps of 0.1 every 5 minutes: from 06:00 on, 20.5 is reached at 08:05.
    minutes, _, _ = await _day(
        world, room=lambda m: 18.0 if m < 0 else round(min(21.0, 18.0 + 0.02 * m), 1))
    assert minutes == {"total": 960.0, "too_cold": 125.0}


async def test_a_day_that_was_too_warm(world):  # noqa: F811
    minutes, _, _ = await _day(
        world, room=lambda m: round(21.0 + 0.02 * min(max(0, m - 300), max(0, 500 - m), 50), 1))
    assert minutes["total"] == 960.0 and set(minutes) == {"total", "too_warm"}
    assert 100.0 <= minutes["too_warm"] <= 160.0


async def test_an_open_window_counts_on_its_own(world):  # noqa: F811
    def act(w, minute):
        w.states[W1][0] = "on" if 300 <= minute < 360 else "off"
    # Far too cold while the window is open.
    minutes, seen, _ = await _day(world, act=act, room=lambda m: 21.0 if not 305 <= m < 360 else 20.0)
    opened = sum(window for _, _, window, _ in seen) * 5.0
    assert opened >= 55.0 and minutes["window_open"] == opened and minutes["total"] == 960.0
    assert minutes.get("too_cold", 0.0) <= 5.0, "at most until the opening is confirmed"


async def test_a_gap_and_a_room_without_a_value(world):  # noqa: F811
    minutes, _, _ = await _day(world, skip=range(305, 325, 5))         # 25 minutes without a cycle
    assert minutes == {"total": 935.0}
    minutes, _, _ = await _day(world, room=lambda m: None if 300 <= m < 360 else 21.0)
    assert minutes == {"total": 960.0, "no_value": 60.0}


@pytest.mark.parametrize("change", [
    lambda w: w.c.set_mode("away"), lambda w: w.c.set_active_control(False),
    lambda w: w.c.set_override(19.0)])
async def test_only_while_the_schedule_decides(world, change):  # noqa: F811
    minutes, _, _ = await _day(world, act=lambda w, m: change(w) if m == 240 else None)
    assert minutes == {"total": 240.0}


async def test_counting_changes_neither_setpoints_nor_learning(world):  # noqa: F811
    def broken(w, minute):
        w.c._comfort_minutes = None

    def warm(m):
        return round(18.0 + 0.02 * min(150, max(0, m + 60)), 1)
    results = []
    for kw in ({"note": lambda *a: None}, {}, {"act": broken}):
        minutes, seen, w = await _day(world, room=warm, **kw)
        results.append((seen, w.zr.orchestrator.serialize_models()))
        assert (minutes is not None) is (kw == {})
    assert any(calls for *_, calls in results[0][0])
    assert results[0] == results[1] == results[2]


async def test_minutes_wait_up_to_an_hour_and_are_written_when_home_assistant_stops(world):  # noqa: F811
    w = world(learning=True)
    store, sh = FakeStore(), w.shadow
    saved = []

    async def save(data, *, now_utc=None, flush=False):
        saved.append((w.clock.now_utc(), json.loads(json.dumps(data))))
        return await store.async_save(data)
    store.save = save
    sh._capture_stores.research_daily_store = lambda: store
    start = w.clock.now_utc()

    def total():
        return saved[-1][1]["buckets"]["2026-01-13"]["comfort_minutes"]["total"]
    for _ in range(24):
        sh.record_comfort_minutes_safe("2026-01-13", {"total": 5.0})
        await sh._async_save_research_daily_safe()
        w.clock.advance(300)
    assert [(at - start).total_seconds() / 60 for at, _ in saved] == [60.0]
    sh.record_window_pause_safe("2026-01-13", "contact", 5.0)       # written soon, as before
    w.clock.advance(60)
    await sh._async_save_research_daily_safe()
    assert len(saved) == 2 and total() == 120.0
    sh.record_comfort_minutes_safe("2026-01-13", {"total": 5.0})
    await sh.async_flush()
    assert len(saved) == 3 and total() == 125.0
    await sh.async_flush()
    assert len(saved) == 3, "nothing new, nothing written"


def test_minutes_follow_the_age_limit_of_the_daily_data(world):  # noqa: F811
    w = world(learning=True)
    for days in [RESEARCH_DAILY_RETENTION_MAX_DAYS + 10] + [1] * CLOCK_CONFIRM_DAYS:
        w.shadow.record_comfort_minutes_safe(w.clock.now_utc().date().isoformat(), {"total": 5.0})
        w.clock.advance(days * 86400)
    kept = w.shadow.research_daily_snapshot()
    assert len(kept) == CLOCK_CONFIRM_DAYS and "2026-01-13" not in kept


def test_damaged_comfort_minutes_are_dropped_and_the_day_is_kept():
    raw = {"schema_version": 1, "bucket_date": "2026-01-13", "window_hold_count": 2}
    for bad, kept in (({"total": 5, "too_cold": -1, T: 3}, {"total": 5.0}), (7, {}), (None, {}),
                      ({"total": float("inf"), "too_warm": True}, {})):
        bucket = deserialize_research_daily_bucket({**raw, "comfort_minutes": bad})
        assert bucket.window_hold_count == 2 and bucket.comfort_minutes == kept
