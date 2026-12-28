"""Evidence quality and representativeness of the models that influence control."""
from __future__ import annotations

import dataclasses
import json
import random
from datetime import datetime, timedelta, timezone

import pytest

from custom_components.thermosmart.learning.contracts import Regime
from custom_components.thermosmart.learning.episode_schemas import (
    AfterheatEpisode, HeatingEpisode, Trajectory, TrajectoryPoint,
)
from custom_components.thermosmart.learning.models import evidence as ev
from custom_components.thermosmart.learning.models.afterheat import AfterheatModel
from custom_components.thermosmart.learning.models.base import robust_ema_update
from custom_components.thermosmart.learning.models.heat_rate import HeatRateModel, HeatRateUpdateContext
from custom_components.thermosmart.learning.models.onset_delay import OnsetDelayModel
from custom_components.thermosmart.learning.models.response import first_response_index
from custom_components.thermosmart.learning.runtime.pipeline import SENSOR_SETTLE_S
from tests.helpers_ha_runtime import FakeStore, inject_learned_thermal_state
from tests.test_switch_safety_handover import (
    T, TRV, TRV2, World, _open_heating_episode, _record_updates,
)

T0 = datetime(2026, 1, 1, 6, 0, tzinfo=timezone.utc)


@pytest.fixture
def world():
    made = []

    def make(**kw):
        made.append(World(**kw))
        return made[-1]
    yield make
    for w in reversed(made):  # stacked patches must be undone last-in, first-out
        w.close()


def curve(i, when, values, *, target=21.0, step_min=5, rel=0.75, flags=()):
    pts = tuple(TrajectoryPoint(k * step_min * 60000, round(v, 2)) for k, v in enumerate(values))
    return HeatingEpisode(
        episode_id=f"z:heating:{i}", learning_zone_id="z", episode_schema_version=1,
        builder_version=1, classifier_version=1, start_ts=when,
        end_ts=when + timedelta(minutes=step_min * (len(values) - 1)), regime=Regime.ACTIVE_HEATING,
        reliability=rel, start_temp=values[0], target=target, confounder_flags=tuple(flags),
        trajectory=Trajectory(points=pts, max_points=200))


def recovery(i, when, rate, *, start=18.0, lag_min=15, minutes=90, target=21.0, **kw):
    """Cold start: flat for ``lag_min``, then a net rise of ``rate`` up to the target."""
    vals = [min(target, start + max(0, m - lag_min) / 60 * rate) for m in range(0, minutes + 1, 5)]
    return curve(i, when, vals, target=target, **kw)


def train(model, rate, days, *, first=T0, start_id=0, spread=0.15, per_day=1, seed=1, lag=15):
    rnd = random.Random(seed)
    i = start_id
    for d in range(days):
        for k in range(per_day):
            model.update(recovery(i, first + timedelta(days=d, hours=10 * k),
                                  max(0.25, rnd.gauss(rate, spread)), lag_min=lag))
            i += 1
    return i, first + timedelta(days=days - 1)


def general(model):
    return model._state.general


def usable(model, now):
    g = general(model)
    return model._state.history.representative(now.isoformat(), getattr(g, "effective_n", None)
                                               if hasattr(g, "effective_n") else g.rise.effective_n)


# ── HeatRate: what is measured ───────────────────────────────────────────────

def test_rate_is_the_net_rise_after_the_response_delay():
    for lag in (0, 15, 30):
        m = HeatRateModel("z")
        assert m.update(recovery(1, T0, 1.2, lag_min=lag)).accepted
        assert general(m).rate_c_per_h == pytest.approx(1.2, abs=0.12), lag


def test_the_throttled_approach_to_the_target_is_not_part_of_the_rate():
    up = [18.0 + 0.2 * k for k in range(15)]                         # 2.4 C/h up to 20.8
    tail = [20.9] * 12                                               # an hour near the target
    m = HeatRateModel("z")
    assert m.update(curve(1, T0, up + tail)).accepted
    assert general(m).rate_c_per_h == pytest.approx(2.4, abs=0.05)


@pytest.mark.parametrize(("start", "flag"), [(20.3, "near_target"), (20.05, "near_target"), (19.9, None)])
def test_near_target_holding_is_no_heat_rate_evidence(start, flag):
    ep = recovery(1, T0, 1.0, start=start, lag_min=0)
    res = HeatRateModel("z").update(ep)
    assert res.confounder_flags == ((flag,) if flag else ()) and res.accepted is (flag is None)
    on = OnsetDelayModel("z").update(ep)
    assert on.accepted is (flag is None)


def test_holding_episodes_do_not_dilute_a_learned_recovery_rate():
    m = HeatRateModel("z")
    i, last = train(m, 2.0, 12, spread=0.05)
    before = general(m).rate_c_per_h
    for k in range(60):
        m.update(recovery(1000 + k, last + timedelta(hours=k), 0.5, start=20.6, lag_min=0))
    assert general(m).rate_c_per_h == before


def test_demand_without_response_teaches_nothing():
    """Heating requested but no heat delivered (supply off): flat or falling room."""
    hr, on = HeatRateModel("z"), OnsetDelayModel("z")
    for k, vals in enumerate(([18.0] * 19, [18.0 - 0.02 * k for k in range(19)],
                              [18.0, 18.2] + [18.0] * 17)):
        ep = curve(k, T0 + timedelta(days=k), vals)
        assert not hr.update(ep).accepted and not on.update(ep).accepted
    assert not general(hr).has_evidence


def test_a_too_small_rise_is_told_apart_from_an_implausible_rate():
    """Both stay rejected with the same contract reason; only the diagnostic code differs."""
    m = HeatRateModel("z")
    small = m.update(curve(1, T0, [18.0] * 4 + [18.05, 18.1, 18.15, 18.2] + [18.2] * 11))
    fast = m.update(recovery(2, T0 + timedelta(days=1), 14.0, start=10.0, minutes=60))
    assert not small.accepted and small.confounder_flags == ("temp_rise_too_small",)
    assert not fast.accepted and fast.confounder_flags == ("implausible_rate",)
    assert small.rejection_reason is fast.rejection_reason
    assert m.diagnostics().rejection_counts == {"temp_rise_too_small": 1, "implausible_rate": 1}


def test_very_slow_room_can_still_be_learned():
    m = HeatRateModel("z")
    assert m.update(recovery(1, T0, 0.32, lag_min=15)).accepted
    assert m.update(recovery(2, T0 + timedelta(hours=2), 0.22, start=18.4, lag_min=0)).accepted


def test_response_detection_ignores_a_single_spike():
    assert first_response_index([18.0, 18.3, 18.0, 18.0, 18.1, 18.2, 18.3]) == 3
    assert first_response_index([18.0, 18.3, 18.0, 18.0]) is None
    assert first_response_index([]) is None
    assert first_response_index([18.0, 18.2, 18.4, 18.6]) == 0


def test_rate_does_not_depend_on_the_onset_model():
    a, b = HeatRateModel("z"), HeatRateModel("z")
    ep = recovery(1, T0, 1.5, lag_min=25)
    OnsetDelayModel("z").update(ep)
    a.update(ep)
    b.update(ep)
    assert general(a) == general(b)


# ── Onset: cold starts only ──────────────────────────────────────────────────

def test_second_section_of_a_long_recovery_is_no_onset():
    on = OnsetDelayModel("z")
    ep = recovery(1, T0, 0.5, start=18.6, lag_min=0, flags=("continued_heating",))
    assert on.update(ep).confounder_flags == ("continued_heating",)
    assert HeatRateModel("z").update(ep).accepted, "its rate is still valid"


async def test_builder_marks_the_section_after_a_maximum_duration_cut(world):
    w = world(learning=True, room=16.5)
    await w.shadow.async_setup()
    w.c.set_active_control(True)
    seen = []
    m = w.zr.orchestrator.models["onset_delay"]
    orig = m.update
    m.update = lambda ep, *a, **k: (seen.append(ep.confounder_flags), orig(ep, *a, **k))[1]
    room = 16.5
    for i in range(50):
        room += 0.07
        w.states[T][0] = str(round(room, 2))
        await w.cycle()
    assert len(seen) >= 2 and seen[0] == () and seen[1] == ("continued_heating",)


# ── Weight of the past ───────────────────────────────────────────────────────

@pytest.mark.parametrize("cls", [HeatRateModel, OnsetDelayModel])
def test_weight_of_the_past_is_bounded(cls):
    m = cls("z")
    train(m, 1.5, 200)
    assert general(m).effective_n <= ev.MAX_EFFECTIVE_N + 1e-9
    assert general(m).sample_count == 200


def test_restored_oversized_weight_is_bounded_at_the_next_update():
    upd = robust_ema_update(2.0, 130.0, 0.1, 1.0, 0.6, max_effective_n=10.0)
    assert upd.alpha == pytest.approx(0.6 / 10.6) and upd.effective_n == 10.0
    assert robust_ema_update(2.0, 130.0, 0.1, 1.0, 0.6).effective_n == pytest.approx(130.6)


def test_changed_room_is_learned_within_weeks_without_a_pause():
    m = HeatRateModel("z")
    i, last = train(m, 2.0, 90, spread=0.2)
    days = 0
    rnd = random.Random(3)
    while abs(general(m).rate_c_per_h - 1.3) > 0.2 and days < 120:
        days += 1
        m.update(recovery(5000 + days, last + timedelta(days=days), rnd.gauss(1.3, 0.1)))
    assert days <= 25
    assert general(m).rate_c_per_h == pytest.approx(1.3, abs=0.2)


def test_one_episode_moves_a_mature_value_only_a_little():
    m = HeatRateModel("z")
    i, last = train(m, 2.0, 60, spread=0.15)
    before = general(m).rate_c_per_h
    m.update(recovery(9999, last + timedelta(days=1), 1.6))
    assert abs(general(m).rate_c_per_h - before) < 0.05


# ── Old evidence and revival ─────────────────────────────────────────────────

def test_one_fresh_episode_does_not_revive_a_stale_model():
    m = HeatRateModel("z")
    i, last = train(m, 2.0, 60)
    assert usable(m, last)
    later = last + timedelta(days=100)
    assert not usable(m, later)
    assert m.update(recovery(i, later, 1.2)).accepted
    assert not usable(m, later + timedelta(hours=3))
    m.update(recovery(i + 1, later + timedelta(hours=8), 1.2))
    m.update(recovery(i + 2, later + timedelta(hours=14), 1.2))
    assert not usable(m, later + timedelta(hours=15)), "three episodes of ONE day are not independent"
    m.update(recovery(i + 3, later + timedelta(days=1), 1.2))
    assert usable(m, later + timedelta(days=1, hours=2))
    assert general(m).rate_c_per_h < 1.5, "and the value is mostly the new evidence"


def test_evidence_lost_weight_during_the_pause_and_confidence_with_it():
    m = HeatRateModel("z")
    i, last = train(m, 2.0, 60)
    conf, n = m.confidence().value, general(m).effective_n
    m.update(recovery(i, last + timedelta(days=100), 2.0))
    assert general(m).effective_n < 0.3 * n
    assert m.confidence().value < 0.5 * conf
    assert ev.discounted_n(10.0, last.isoformat(), (last + timedelta(days=14)).isoformat()) == 10.0
    assert ev.discounted_n(10.0, last.isoformat(), (last + timedelta(days=44)).isoformat()) == pytest.approx(5.0)
    assert ev.discounted_n(10.0, None, "x") == 10.0


def test_two_episodes_are_not_enough_even_from_two_days():
    log = tuple(((T0 - timedelta(days=d)).isoformat(), 0.6) for d in (2, 1))
    assert not ev.EvidenceHistory(log=log).representative(T0.isoformat(), 0.5)


def test_a_few_recent_episodes_next_to_heavy_old_evidence_are_not_enough():
    now = T0 + timedelta(days=200)
    log = tuple(((now - timedelta(days=d)).isoformat(), 0.3) for d in (3, 2, 1))
    h = ev.EvidenceHistory(log=log)
    assert h.representative(now.isoformat(), 2.0)
    assert not h.representative(now.isoformat(), 10.0)


def test_future_or_unreadable_timestamps_are_no_recent_evidence():
    now = T0
    h = ev.EvidenceHistory(log=tuple(((now + timedelta(days=d)).isoformat(), 0.6) for d in (3, 4, 5, 6)))
    assert not h.representative(now.isoformat(), 1.0)
    assert not h.representative("nonsense", 1.0)


# ── Contradicting episodes ───────────────────────────────────────────────────

def test_single_and_repeated_same_day_outliers_are_rejected():
    m = HeatRateModel("z")
    i, last = train(m, 2.0, 40, spread=0.05)
    before = general(m)
    for k in range(6):
        res = m.update(recovery(i + k, last + timedelta(days=1, minutes=100 * k), 0.8))
        assert res.accepted is False
    assert general(m) == before, "all from one or two days: not a changed room"


def test_consistent_outliers_from_several_days_replace_the_value_but_not_the_trust():
    m = HeatRateModel("z")
    i, last = train(m, 2.0, 40, spread=0.05)
    m.update(recovery(900, last, 2.0), HeatRateUpdateContext("z:heating:900", outdoor_temperature_c=3.0))
    assert m._state.buckets
    accepted = [m.update(recovery(i + k, last + timedelta(days=1 + k), r)).accepted
                for k, r in enumerate((0.8, 0.85, 0.75, 0.8))]
    assert accepted == [False, False, False, True]
    assert general(m).rate_c_per_h == pytest.approx(0.8, abs=0.06)
    assert general(m).sample_count == 4 and not m._state.buckets
    assert m._state.history.regime_changes == 1
    assert m.confidence().value < 0.30, "the new value has to earn its confidence first"


def test_inconsistent_outliers_never_replace_a_value():
    m = HeatRateModel("z")
    i, last = train(m, 2.0, 40, spread=0.05)
    for k, r in enumerate((0.4, 1.2, 0.5, 1.3, 0.4, 1.2, 0.5, 1.3)):
        m.update(recovery(i + k, last + timedelta(days=1 + k), r))
    assert m._state.history.regime_changes == 0
    assert general(m).rate_c_per_h == pytest.approx(2.0, abs=0.1)


def test_outliers_on_both_sides_are_not_one_changed_room():
    h = ev.EvidenceHistory()
    for d, v in enumerate((1.0, 3.0, 1.0, 3.0, 1.0)):
        h, done = h.with_candidate((T0 + timedelta(days=d)).isoformat(), 0.6, (v,), 2.0, abs_tolerance=9)
        assert done is None
    assert {c.values[0] for c in h.candidates} == {1.0}


def test_matching_episode_voids_pending_contradictions():
    m = HeatRateModel("z")
    i, last = train(m, 2.0, 40, spread=0.05)
    for k, r in enumerate((0.8, 0.8, 0.8, 2.0, 0.8, 0.8, 0.8)):
        m.update(recovery(i + k, last + timedelta(days=1 + k), r))
    assert m._state.history.regime_changes == 0
    assert len(m._state.history.candidates) == 3


def test_old_contradictions_expire():
    h = ev.EvidenceHistory()
    for d in (0, 1, 2, 60):
        h, done = h.with_candidate((T0 + timedelta(days=d)).isoformat(), 0.6, (1.0,), 2.0, abs_tolerance=9)
    assert done is None and len(h.candidates) == 1


def test_uniform_history_does_not_turn_weather_into_a_severe_outlier():
    m = HeatRateModel("z")
    i, last = train(m, 2.0, 40, spread=0.001)
    m._state = dataclasses.replace(m._state, general=dataclasses.replace(general(m), dispersion=0.01))
    assert m.update(recovery(i, last + timedelta(days=1), 1.7)).accepted


def test_onset_and_afterheat_follow_the_same_contract():
    on = OnsetDelayModel("z")
    i, last = train(on, 1.5, 40, lag=10)
    v = general(on).onset_delay_min
    for k in range(4):
        on.update(recovery(i + k, last + timedelta(days=1 + k), 1.5, lag_min=35, minutes=90))
    assert general(on).onset_delay_min > v + 15 and on._state.history.regime_changes == 1

    ah = AfterheatModel("z")

    def after(i, when, rise):
        vals = [20.8, 20.8 + rise * .5, 20.8 + rise, 20.8 + rise, 20.8 + rise * .9, 20.8 + rise * .8]
        pts = tuple(TrajectoryPoint(k * 300000, round(v, 3)) for k, v in enumerate(vals))
        return AfterheatEpisode(
            episode_id=f"a{i}", learning_zone_id="z", episode_schema_version=1, builder_version=1,
            classifier_version=1, start_ts=when, end_ts=when + timedelta(minutes=25),
            regime=Regime.AFTERHEAT, reliability=0.7, target=21.0, trv_setpoint_before=25.0, trv_setpoint_after=21.0,
            indoor_temp_at_close=20.8, trajectory=Trajectory(points=pts, max_points=100))
    for d in range(40):
        assert ah.update(after(d, T0 + timedelta(days=d), 0.2)).accepted
    last = T0 + timedelta(days=39)
    assert ah._state.general.rise.effective_n <= ev.MAX_EFFECTIVE_N + 1e-9 and usable(ah, last)
    assert not usable(ah, last + timedelta(days=80))
    paused = AfterheatModel("z")
    paused.deserialize_state(ah.serialize_state())
    paused.update(after(300, last + timedelta(days=100), 0.2))
    assert paused._state.general.rise.effective_n < 0.3 * ah._state.general.rise.effective_n
    res = [ah.update(after(100 + k, last + timedelta(days=1 + k), 1.0)).accepted for k in range(4)]
    assert res == [False, False, False, True]
    assert ah._state.general.rise.value == pytest.approx(1.0, abs=0.05)


# ── Control gate ─────────────────────────────────────────────────────────────

async def _mature(world):
    w = world(learning=True)
    await w.shadow.async_setup()
    inject_learned_thermal_state(w.shadow, heat_rate_c_per_h=2.5, onset_delay_min=12.0, afterheat_rise_c=0.6)
    w.shadow._runtime._zone(w.shadow._zone)
    w.c.set_active_control(True)
    await w.cycle(0)
    return w


async def test_control_gate_reports_unconfirmed_and_falls_back(world):
    w = await _mature(world)
    s = w.shadow
    assert s.read_preheat_minutes_safe(18.0, 21.0)[1].startswith("valid")
    assert s.read_onset_delay_safe() == (12.0, "valid")
    models = w.zr.orchestrator.models
    for name in ("heat_rate", "onset_delay", "afterheat"):
        m = models[name]
        m._state = dataclasses.replace(m._state, history=ev.EvidenceHistory())
        assert s.evidence_applicable(name) == (False, "unconfirmed")
    assert s.read_preheat_minutes_safe(18.0, 21.0) == s.compute_deterministic_preheat_baseline(18.0, 21.0)
    assert s.read_onset_delay_safe()[0] == 5.0
    assert s.freshness_gate_snapshot()["heat_rate"] == "unconfirmed"


async def test_the_learning_percentage_does_not_wait_for_a_preheat_to_check_the_evidence(world):
    """The check belongs to the pre-heating and is forgotten with a restart; the percentage reads the evidence."""
    w = await _mature(world)
    s, models = w.shadow, w.zr.orchestrator.models
    w.zr.model_update_counts.update(heat_rate=9, onset_delay=9, afterheat=9)

    def percent():
        return w.c.learning_status_snapshot()["maturity_pct"]
    for history in (models["afterheat"]._state.history, ev.EvidenceHistory()):
        models["afterheat"]._state = dataclasses.replace(models["afterheat"]._state, history=history)
        s._freshness_gate.clear()                          # as after a restart
        before = percent()
        assert s._freshness_gate == {}, "the status must not record a check of the control"
        s.read_preheat_minutes_safe(18.0, 21.0)            # checks heat rate, afterheat and onset delay
        assert "afterheat" in s._freshness_gate
        assert percent() == before
    confirmed = models["heat_rate"]._state
    models["heat_rate"]._state = dataclasses.replace(confirmed, history=ev.EvidenceHistory())
    assert percent() < before, "unconfirmed evidence counts less at once"


async def test_unconfident_afterheat_does_not_shorten_preheat(world):
    from custom_components.thermosmart.learning.contracts import PredictionType
    w = await _mature(world)
    preds = w.zr.last_predictions
    with_ah = w.shadow.read_preheat_minutes_safe(18.0, 21.0)[0]
    p = preds[PredictionType.EXPECTED_OVERSHOOT]
    for change in ({"confidence": 0.2}, {"fallback_used": True, "prior_contribution": 1.0,
                                           "learned_contribution": 0.0}):
        w.shadow._confidence_open.clear()
        w.zr.last_predictions = {**preds, PredictionType.EXPECTED_OVERSHOOT: dataclasses.replace(p, **change)}
        assert w.shadow.read_preheat_minutes_safe(18.0, 21.0)[0] > with_ah


async def test_confidence_gate_has_hysteresis_and_unchanged_entry(world):
    w = await _mature(world)
    s = w.shadow
    s._confidence_open.clear()
    seq = [(0.34, False), (0.35, True), (0.31, True), (0.30, True), (0.29, False), (0.34, False),
           (float("nan"), False), (0.36, True), (float("nan"), False)]
    for conf, expected in seq:
        assert s._confidence_gate("heat_rate", conf) is expected, conf
    s._confidence_gate("heat_rate", 0.5)
    w.c.set_learning_switch(False)
    assert not s._confidence_open, "a pause makes every value qualify again"


async def test_outdoor_band_has_its_own_age(world):
    from custom_components.thermosmart.learning.models.heat_rate import HeatRateBucket
    w = await _mature(world)
    m = w.zr.orchestrator.models["heat_rate"]
    now = w.clock.now_utc()
    for days, ok in ((10, True), (200, False)):
        ts = (now - timedelta(days=days)).isoformat()
        m._state = dataclasses.replace(
            m._state, buckets={"outdoor:3": HeatRateBucket("outdoor:3", 5.0, 9.0, 0.2, 20, ts)})
        assert (w.shadow._conditioned_heat_rate_prediction(2.0) is not None) is ok


# ── Sensor recovery ──────────────────────────────────────────────────────────

async def test_reseeded_sensor_ends_the_episode_and_settles(world):
    w = await _open_heating_episode(world)
    seen = _record_updates(w)
    w.c._sensor_reseeded = True
    z = await w.cycle()
    assert z["room_signal_discontinuity"] is True
    b = w.zr.pipeline._builders["heating"]
    for _ in range(SENSOR_SETTLE_S // 300 - 1):
        w.room += 0.12
        w.states[T][0] = str(round(w.room, 2))
        await w.cycle()
        assert not b._active
    assert seen == []
    for _ in range(4):
        w.room += 0.12
        w.states[T][0] = str(round(w.room, 2))
        await w.cycle()
    assert b._active, "learning resumes after settling"
    pause = w.shadow.builder_lifecycle_safe()["disturbances"]["sensor_settling"]
    assert pause["spells"] == 1 and pause["cycles"] == SENSOR_SETTLE_S // 300


async def test_changed_set_of_sensors_is_a_discontinuity_for_learning_only(world):
    w = world(learning=True, room=18.0, cfg={"temp_sensors": [T, "sensor.b"]})
    w.states["sensor.b"] = ["20.0", {}]
    w.c.set_active_control(True)
    assert (await w.cycle())["room_signal_discontinuity"] is False
    assert (await w.cycle())["room_signal_discontinuity"] is False
    w.states["sensor.b"][0] = "unavailable"
    z = await w.cycle()
    assert z["room_signal_discontinuity"] is True and z["current_temp"] == 18.0
    assert (await w.cycle())["room_signal_discontinuity"] is False
    w.states[T][0] = "unavailable"                      # nothing left: no step, just no data
    assert (await w.cycle())["room_signal_discontinuity"] is False
    w.states[T][0] = "18.0"
    assert (await w.cycle())["room_signal_discontinuity"] is False


async def test_settling_survives_a_restart(world):
    store = FakeStore()
    w = await _open_heating_episode(world, store=store)
    w.c._sensor_reseeded = True
    await w.cycle()
    await w.shadow.async_flush()
    w2 = world(learning=True, store=store, now=w.clock.now_utc())
    await w2.shadow.async_setup()
    assert w2.zr.pipeline._settle_until is not None


# ── Persistence and legacy data ──────────────────────────────────────────────

@pytest.mark.parametrize("cls", [HeatRateModel, OnsetDelayModel])
def test_state_round_trip_keeps_the_evidence(cls):
    m = cls("z")
    i, last = train(m, 1.5, 20, spread=0.05)
    m.update(recovery(i, last + timedelta(days=1), 1.5, lag_min=40))
    state = json.loads(json.dumps(m.serialize_state()))
    again = cls("z")
    again.deserialize_state(state)
    assert again._state.history == m._state.history
    assert again.serialize_state() == m.serialize_state()


@pytest.mark.parametrize("cls", [HeatRateModel, OnsetDelayModel])
def test_legacy_state_is_readable_kept_and_not_applied_until_confirmed(cls):
    m = cls("z")
    i, last = train(m, 1.0, 60)
    legacy = json.loads(json.dumps(m.serialize_state()))
    legacy.pop("evidence")
    legacy["parameter_version"] = 1
    legacy["general"]["effective_n"] = 130.0
    legacy["general"].pop("last_update_ts")
    key = "rate_c_per_h" if cls is HeatRateModel else "onset_delay_min"
    old = cls("z")
    old.deserialize_state(legacy)
    assert getattr(general(old), key) == legacy["general"][key], "the stored value is preserved"
    assert general(old).sample_count == 60
    assert not usable(old, last)
    for k in range(4):
        assert old.update(recovery(5000 + k, last + timedelta(days=1 + k), 2.4, lag_min=15)).accepted
    assert usable(old, last + timedelta(days=4))
    if cls is HeatRateModel:
        assert general(old).rate_c_per_h > 1.7, "legacy evidence is only a start value"


@pytest.mark.parametrize("bad", [
    None, 5, "x", [], {"log": "x"}, {"log": [[1, 2], ["2026-01-01", 1.0], ["2026-01-01T00:00:00+00:00", None],
                                             ["2026-01-01T00:00:00+00:00", float("nan")], "zz",
                                             ["2026-01-01T00:00:00+00:00", 10 ** 400]]},
    {"candidates": [{"ts": "x", "w": 1, "v": [1]}, {"ts": "2026-01-01T00:00:00+00:00", "w": 1, "v": []},
                    {"ts": "2026-01-01T00:00:00+00:00", "w": True, "v": [1]}, 7]},
    {"regime_changes": -4}, {"regime_changes": "many"},
])
def test_malformed_evidence_restores_as_empty(bad):
    h = ev.EvidenceHistory.from_dict(bad)
    assert h == ev.EvidenceHistory()


def test_stored_history_is_bounded():
    m = HeatRateModel("z")
    train(m, 1.5, 150)
    s = m.serialize_state()["evidence"]
    assert len(s["log"]) <= 40 and len(s["candidates"]) <= 8


# ── "heating" although the TRV was told to close ─────────────────────────────

async def _evening(world, report, *, trvs=(TRV,)):
    """Comfort 18 °C, then night 12 °C while the room warms on a little and cools for hours.

    ``report``: what the TRVs report after the setpoint was lowered."""
    w = world(learning=True, room=16.4, trvs=trvs, trv_temp=16.0,
              cfg={"comfort_temp": 18.0, "night_temp": 12.0})
    await w.shadow.async_setup()
    w.c.set_active_control(True)
    updates, out = _record_updates(w), []
    room = 16.4

    async def step(action):
        w.states[T][0] = str(round(room, 2))
        for e in trvs:
            w.states[e][1].update(current_temperature=round(room, 1), hvac_action=action)
        z = await w.cycle()
        out.append((z["_hvac_action"], w.zr.last_regime, z["heating_activity"]["reported_hvac_action"]))
    while room < 17.9:
        room += 0.12
        await step("heating")
    w.c.set_mode("night")
    await step("heating")                       # the echo of the running command
    evening = len(out)
    for rise in (0.15, 0.1, 0.05, 0.0):
        room += rise
        await step(report)
    for _ in range(45):
        room -= 0.1
        await step(report)
    assert w.sp() <= 16.0
    return w, out[evening:], updates


async def test_a_stuck_heating_report_is_no_heating(world):
    """Pattern of a real evening: the report stays "heating" for hours while the room cools."""
    _, normal, learned = await _evening(world, "idle")
    w, stuck, learned_stuck = await _evening(world, "heating")
    assert [r for _, r, _ in stuck] == [r for _, r, _ in normal]
    assert learned_stuck == learned, "the models learn the same as with a correct report"
    regimes = {r for _, r, _ in stuck}
    assert "active_heating" not in regimes and {"afterheat", "passive_cooling"} <= regimes
    assert not w.zr.pipeline._builders["heating"]._active
    assert {shown for _, _, shown in stuck} == {"heating"}, "the display shows what the TRV reports"


async def test_a_stuck_report_of_all_trvs_is_no_heating(world):
    _, out, _ = await _evening(world, "heating", trvs=(TRV, TRV2))
    assert {a for a, _, _ in out} == {"idle"}


async def _closed(world, *, room=18.0, temp=18.0, sent=16.0, trvs=(TRV,), cycles=4, minutes=5, change=None):
    """The room is above the target of 16 °C, the TRV reports "heating"."""
    w = world(learning=True, room=room, trvs=trvs, trv_temp=16.0,
              cfg={"comfort_temp": 16.0, "night_temp": 16.0})
    await w.shadow.async_setup()
    w.c.set_active_control(True)
    for e in trvs:
        w.states[e][1].update(current_temperature=temp, temperature=sent)
        w.c._last_written_setpoints[e] = sent
    if change:
        change(w)
    for _ in range(cycles):
        z = await w.cycle(minutes)
    return w, z


async def test_the_report_counts_until_the_trv_had_time_to_react(world):
    w, z = await _closed(world, cycles=1, minutes=0.5)
    assert z["_hvac_action"] == "heating", "the setpoint may have been lowered seconds ago"
    assert (await w.cycle(1.5))["_hvac_action"] == "heating", "another cycle 30 s later"
    assert (await w.cycle())["_hvac_action"] == "idle"
    w.states[TRV][1]["hvac_action"] = "idle"
    assert (await w.cycle())["_hvac_action"] == "idle"
    w.states[TRV][1]["hvac_action"] = "heating"
    assert (await w.cycle())["_hvac_action"] == "heating", "a new report starts anew"


def _attr(e=TRV, **kw):
    return lambda w: w.states[e][1].update(kw)


@pytest.mark.parametrize("change", [
    _attr(current_temperature=None), _attr(current_temperature="unknown"),
    _attr(current_temperature=float("nan")), _attr(current_temperature=127.0),
    lambda w: w.states[TRV][1].pop("current_temperature"),
    _attr(temperature=None),                                      # setpoint not reported
    _attr(current_temperature=16.4), _attr(current_temperature=15.0),
    _attr(preset_mode="boost"),                                   # the user opened the valve
], ids=["none", "text", "nan", "127", "missing", "no_setpoint", "just_below", "cold", "boost"])
async def test_heating_stands_without_proof(world, change):
    w, z = await _closed(world)
    assert z["_hvac_action"] == "idle"
    change(w)
    assert w.c._learning_hvac_action(w.c.zone_cfg, z) == "heating"


async def test_one_trv_that_really_heats_is_enough(world):
    for other in (dict(current_temperature=15.8), dict(current_temperature=None)):
        for real in (TRV, TRV2):
            _, z = await _closed(world, trvs=(TRV, TRV2), change=_attr(real, **other))
            assert z["_hvac_action"] == "heating"
    _, z = await _closed(world, trvs=(TRV, TRV2), change=_attr(TRV2, hvac_action="off"))
    assert z["_hvac_action"] == "idle"


@pytest.mark.parametrize("which", ["sent", "reported"])
async def test_a_raised_setpoint_counts_at_once(world, which):
    """Sent but not echoed yet, or raised on the TRV itself."""
    w, z = await _closed(world)
    assert z["_hvac_action"] == "idle"
    if which == "sent":
        w.c._last_written_setpoints[TRV] = 21.0
    else:
        w.states[TRV][1]["temperature"] = 21.0
    assert w.c._learning_hvac_action(w.c.zone_cfg, z) == "heating"


async def test_internal_control_of_the_trv_that_heats_while_heat_is_requested(world):
    """A TRV with its own controller, warm from its radiator: its temperature is far above the
    setpoint, the room is too cold and it heats. The room, not the TRV, decides."""
    w, z = await _closed(world, room=15.0, temp=23.0)
    assert z["tpi_duty_cycle"] > 0 and w.sp() < 22.5
    assert z["_hvac_action"] == "heating"


@pytest.mark.parametrize("sent, source, expected", [
    (16.5, "adaptive_pulses", "idle"),                 # pause between two heat pulses
    (21.0, "adaptive_pulses", "heating"),
    (18.0, "adaptive_setpoint", "heating"), (16.5, "adaptive_setpoint", "heating")])
async def test_the_pause_between_heat_pulses_requests_no_heat(world, sent, source, expected):
    w, z = await _closed(world)
    w.states[TRV][1].update(temperature=sent, current_temperature=18.6)
    w.c._last_written_setpoints[TRV] = sent
    z = {**z, "effective_target": 18.0, "trv_setpoint": sent, "tpi_duty_cycle": 12.0,
         "tpi_coef_source": source}
    assert w.c._learning_hvac_action(w.c.zone_cfg, z) == expected


@pytest.mark.parametrize("sent, expected", [(20.0, "heating"), (16.0, "idle")])
async def test_a_running_heat_pulse_counts_although_the_trv_is_warmer_than_its_setpoint(
        world, sent, expected):
    """The TRV sits at the hot radiator (25 °C). The pulse asks for heat above the target, so the
    report stands however long it lasts; in the pause after it the same report does not."""
    w, z = await _closed(world)
    w.states[TRV][1].update(temperature=sent, current_temperature=25.0)
    w.c._last_written_setpoints[TRV] = sent
    z = {**z, "effective_target": 18.0, "trv_setpoint": sent, "tpi_duty_cycle": 20.0,
         "tpi_coef_source": "adaptive_pulses"}
    w.c._false_heating_since.clear()
    seen = []
    for _ in range(12):
        seen.append(w.c._learning_hvac_action(w.c.zone_cfg, z))
        w.clock.advance(300)
    assert seen[1:] == [expected] * 11


async def test_direct_valve_control_is_never_judged_by_the_setpoint(world):
    w, z = await _closed(world)
    w.c._direct_valve = lambda e: True
    assert w.c._learning_hvac_action(w.c.zone_cfg, z) == "heating"


async def test_a_real_heating_run_is_learned_as_before(world):
    """Pre-heating with a TRV near the radiator, warmer than the setpoint."""
    async def run(offset):
        w = world(learning=True, room=17.0)
        await w.shadow.async_setup()
        w.c.set_active_control(True)
        updates, room, seen = _record_updates(w), 17.0, []
        for i in range(60):
            room += 0.12 if room < 20.9 else 0.0
            w.states[T][0] = str(round(room, 2))
            w.states[TRV][1].update(current_temperature=round(room + offset, 1),
                                    hvac_action="heating" if room < 20.9 else "idle")
            seen.append(((await w.cycle())["_hvac_action"], w.zr.last_regime))
        return seen, updates
    plain, warm = await run(0.0), await run(5.0)
    assert plain == warm and plain[1]
    assert sum(r == "active_heating" for _, r in plain[0]) > 15
