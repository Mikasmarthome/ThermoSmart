"""H1 audit-correction regression tests (B1 / B2 / P1).

Covers the corrections to the original H1 candidate required by the independent
audit:

  B1  Learned boost must respect fast-signal target acquisition — eligible learned
      boost must NOT re-inflate the dispatched setpoint past the H1 cap once the
      VALIDATED FAST room signal has reached the effective target.
  B2  Direct valve-position regulation keeps the PRODUCTION BASELINE (EMA) signal;
      the fast-signal change is scoped to setpoint-boost regulation + external sync.
  P1a Near-target hysteresis — boost suppression latches at target and only releases
      a hysteresis band below it, so minor noise around target does not chatter.
  P1b Fast-signal transient guard — an isolated large DOWNWARD step is held one cycle;
      upward excursions (reductions) are never delayed; the EMA is never touched.
  P1c Necessary corrective dispatch — a boost-release reduction toward target is not
      indefinitely suppressed by an ordinary same-setpoint tolerance, yet an
      already-satisfied corrective command is not resent every cycle.

Run locally with:
    pytest -p no:homeassistant --asyncio-mode=auto tests/test_h1_corrections.py
"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch as _patch

import pytest

from custom_components.thermosmart.const import (
    HEATING_MODE_COMFORT,
    NEAR_TARGET_BOOST_HYSTERESIS_C,
    FAST_SIGNAL_DROP_GUARD_C,
    TPI_COEF_INT_DEFAULT,
    TPI_COEF_EXT_DEFAULT,
    TPI_MAX_BOOST_CELSIUS,
)
from custom_components.thermosmart.tpi import compute_tpi

from custom_components.thermosmart.learning.clock import FakeClock
from tests.helpers import make_coordinator, make_state, set_hass_states
from tests.test_coordinator_integration import _make_testable
from tests.helpers_ha_runtime import (
    FakeStore,
    attach_shadow,
    inject_eligible_boost_model,
    make_recording_coordinator,
)

_TEMP = "sensor.test_temp"
_TRV = "climate.test_trv"
_WEATHER_OUT = 10.0  # matches make_coordinator weather mock

_T0 = datetime(2025, 3, 10, 6, 0, 0, tzinfo=timezone.utc)
_DT_NOW = "homeassistant.util.dt.now"
_DT_UTCNOW = "homeassistant.util.dt.utcnow"


def _local_t0():
    return _T0.astimezone(timezone(timedelta(hours=1)))


# ── shared coordinator builders ──────────────────────────────────────────────

def _comfort_coord(ema=None, valve=False):
    """Testable coordinator in COMFORT mode (effective_target == 21.0), I/O stubbed."""
    coord = _make_testable()
    coord._mode = HEATING_MODE_COMFORT
    coord._is_summer = False
    if valve:
        coord._auto_valve_map = {_TRV: "number.test_valve"}
    if ema is not None:
        coord._sensor_ema[_TEMP] = ema
    return coord


async def _zone(coord):
    return (await coord._async_update_data())["zone"]


def _inject_boost_prediction(shadow, factor_c=1.5):
    """Seed a usable BOOST_FACTOR prediction so adjust_recommendation_safe proposes boost."""
    from custom_components.thermosmart.learning.contracts import Prediction, PredictionType
    zr = shadow._runtime._zone(shadow._zone)
    zr.last_predictions[PredictionType.BOOST_FACTOR] = Prediction(
        prediction_type=PredictionType.BOOST_FACTOR,
        values={"boost_factor": factor_c},
        units={"boost_factor": "celsius_offset"},
        confidence=0.8, reliability=0.8,
        model_version=1, parameter_version=1,
        prior_contribution=0.0, learned_contribution=1.0,
        fallback_used=False, evidence_count=20,
    )
    return zr


async def _boost_shadow():
    """CONTROL-mode shadow with an eligible model + usable boost prediction.

    adjust_recommendation_safe(authorized_override=True) is the single boost
    authority and the site of the B1 fix (the ``target_reached`` gate). Testing it
    directly bypasses the readiness gate (Gate 4), which needs a live prediction
    pipeline, and isolates exactly the behaviour B1 changes.
    """
    from tests.test_bootstrap_override_security import _make_shadow, _setup_shadow
    coord, shadow = _make_shadow()  # CONTROL mode, active_control
    await _setup_shadow(shadow)
    inject_eligible_boost_model(shadow, factor_c=1.5)
    _inject_boost_prediction(shadow, factor_c=1.5)
    return coord, shadow


def _seed_adaptive_samples(shadow, *, attribution=0.9, n=4):
    """Seed adaptive recent_samples so the model's confidence clears the 0.55
    activation gate (``_mean_attribution`` is 0.5 without them, halving confidence).

    This completes ``inject_eligible_boost_model`` so the REAL
    ``BoostActivationReadiness`` gate returns eligible through the coordinator
    pipeline — no function is patched, only authoritative model state is seeded.
    """
    from custom_components.thermosmart.learning.models.boost import BoostSample
    model = shadow._boost_model()
    samples = tuple(
        BoostSample(
            source_episode_id=f"ep{i}", decision_id=f"d{i}",
            learning_zone_id=shadow._zone, requested_offset_c=1.5,
            effective_factor_c=1.5, temperature_gain_c=1.2, overshoot_c=0.1,
            comfort_score=0.9, controller_score=0.9, boost_duration_s=1800.0,
            attribution_reliability=attribution, effective_weight=1.0,
            reason="success", partial=False, evaluation_version=1,
            adaptive=True, reliability_known=True, reliability_overall=0.9,
        )
        for i in range(n)
    )
    model._state = dataclasses.replace(model._state, recent_samples=samples)


async def _mature_boost_coord(clock=None):
    """RecordingCoordinator (real pipeline) + CONTROL shadow whose model is mature
    enough to pass the normal readiness gates (eligible + adaptive samples)."""
    from custom_components.thermosmart.const import HEATING_MODE_AUTO
    from custom_components.thermosmart.learning.runtime.lifecycle import LearningRuntimeMode
    # PBH4 F2: an explicit deterministic clock — the coordinator must never read the real
    # wall clock (date/weekday/time-of-day) in this test.
    coord = make_recording_coordinator({"learning_enabled": True},
                                       clock=clock if clock is not None else FakeClock(_T0))
    # Boost runs in AUTO mode (recommendation["mode"] == "auto"); COMFORT would be
    # released as a mode_change by the boost authority.
    coord._mode = HEATING_MODE_AUTO
    coord._is_summer = False
    coord.set_active_control(True)
    shadow = attach_shadow(coord, mode=LearningRuntimeMode.CONTROL, store=FakeStore())
    with _patch(_DT_NOW, return_value=_local_t0()), _patch(_DT_UTCNOW, return_value=_T0):
        await shadow.async_setup()
    inject_eligible_boost_model(shadow, factor_c=1.5)
    _seed_adaptive_samples(shadow)
    _inject_boost_prediction(shadow, factor_c=1.5)
    return coord, shadow


def _trv_state(setpoint=21.0, current=19.0):
    return make_state("heat", {
        "temperature": setpoint, "min_temp": 5.0, "max_temp": 35.0,
        "target_temp_step": 0.5, "current_temperature": current,
    })


async def _mature_cycle(coord, fast, ema):
    coord._sensor_ema[_TEMP] = ema
    coord._sensor_fast_prev_raw.pop(_TEMP, None)
    coord._sensor_fast_dip_pending.pop(_TEMP, None)
    set_hass_states(coord, {_TEMP: make_state(fast), _TRV: _trv_state()})
    with _patch(_DT_NOW, return_value=_local_t0()), _patch(_DT_UTCNOW, return_value=_T0):
        return (await coord._async_update_data())["zone"]


def _rec(*, fast=None, current=None, target=21.0, setpoint=21.0, hold=None):
    rec = {
        "trv_setpoint": setpoint,
        "effective_target": target,
        "adjusted_target": target,
        "current_temp": current,
        "window_open": False,
        "heating_failure": False,
        "mode": "heat",
        "hvac_mode": "heat",
        "zone_control_type": "setpoint",
        "tpi_valve_direct": False,
        "_setpoint_device_unavailable": False,
        "is_summer": False,
    }
    if fast is not None:
        rec["fast_room_temp"] = fast
    if hold is not None:
        rec["_at_target_boost_hold"] = hold
    return rec


# ════════════════════════════════════════════════════════════════════════════
# B1 — learned boost respects fast-signal target acquisition
# ════════════════════════════════════════════════════════════════════════════

class TestB1LearnedBoostTargetAcquisition:
    @pytest.mark.asyncio
    async def test_boost_released_when_fast_at_target_ema_lagging(self):
        """Decisive B1 case: eligible learned boost, fast AT target, EMA lagging.

        The original H1 candidate capped the TPI setpoint but the downstream
        learned boost restored positive boost (baseline + offset). With B1 the
        VALIDATED FAST signal governs target acquisition, so the boost is
        hard-released and the setpoint is NOT re-inflated.
        """
        _coord, shadow = await _boost_shadow()
        rec = _rec(fast=21.0, current=19.0, target=21.0, setpoint=21.0)
        with _patch(_DT_NOW, return_value=_local_t0()), _patch(_DT_UTCNOW, return_value=_T0):
            shadow.adjust_recommendation_safe(rec, authorized_override=True)
        assert rec.get("_boost_rejection_reason") == "target_reached"
        assert rec.get("learning_boost_adjusted") is not True
        assert rec.get("_boost_applied_c") is None
        assert rec["trv_setpoint"] == 21.0          # no re-inflation past the cap

    @pytest.mark.asyncio
    async def test_old_ema_gate_would_not_have_released(self):
        """Proof the fix matters: with ONLY the EMA (fast absent) and EMA below target,
        boost is applied — the exact pre-fix behaviour. With the fast signal present and
        at target, it is released."""
        _coord, shadow = await _boost_shadow()
        rec_ema = _rec(fast=None, current=19.0, target=21.0, setpoint=21.0)
        with _patch(_DT_NOW, return_value=_local_t0()), _patch(_DT_UTCNOW, return_value=_T0):
            shadow.adjust_recommendation_safe(rec_ema, authorized_override=True)
        assert rec_ema.get("learning_boost_adjusted") is True   # EMA below target → boost
        assert rec_ema["trv_setpoint"] > 21.0

    @pytest.mark.asyncio
    async def test_already_applied_boost_hard_released_on_reaching_target(self):
        """An ALREADY-applied learned boost is hard-released when fast reaches target."""
        _coord, shadow = await _boost_shadow()
        # Apply below target.
        r1 = _rec(fast=19.5, current=19.5, target=21.0, setpoint=21.0)
        with _patch(_DT_NOW, return_value=_local_t0()), _patch(_DT_UTCNOW, return_value=_T0):
            shadow.adjust_recommendation_safe(r1, authorized_override=True)
        assert r1.get("learning_boost_adjusted") is True
        # Now fast reaches target while EMA still lags → hard release.
        r2 = _rec(fast=21.0, current=19.6, target=21.0, setpoint=21.0)
        with _patch(_DT_NOW, return_value=_local_t0()), _patch(_DT_UTCNOW, return_value=_T0):
            shadow.adjust_recommendation_safe(r2, authorized_override=True)
        assert r2.get("_boost_rejection_reason") == "target_reached"
        assert r2.get("learning_boost_adjusted") is not True
        assert r2["trv_setpoint"] == 21.0

    @pytest.mark.asyncio
    async def test_below_target_learned_boost_preserved(self):
        """Legitimate below-target learned boost is NOT suppressed by B1."""
        _coord, shadow = await _boost_shadow()
        rec = _rec(fast=19.0, current=19.0, target=21.0, setpoint=21.0)
        with _patch(_DT_NOW, return_value=_local_t0()), _patch(_DT_UTCNOW, return_value=_T0):
            shadow.adjust_recommendation_safe(rec, authorized_override=True)
        assert rec.get("_boost_rejection_reason") != "target_reached"
        assert rec.get("learning_boost_adjusted") is True
        assert rec["trv_setpoint"] > 21.0

    @pytest.mark.asyncio
    async def test_hysteresis_hold_flag_releases_within_band(self):
        """The coordinator's hysteresis-aware hold flag releases boost even when the fast
        signal has dipped slightly below target (within the hysteresis band)."""
        _coord, shadow = await _boost_shadow()
        # fast 20.8 (within band) but coordinator latched the at-target hold.
        rec = _rec(fast=20.8, current=19.5, target=21.0, setpoint=21.0, hold=True)
        with _patch(_DT_NOW, return_value=_local_t0()), _patch(_DT_UTCNOW, return_value=_T0):
            shadow.adjust_recommendation_safe(rec, authorized_override=True)
        assert rec.get("_boost_rejection_reason") == "target_reached"
        assert rec["trv_setpoint"] == 21.0

    @pytest.mark.asyncio
    async def test_no_fast_falls_back_to_ema_gate(self):
        """Backward-compatible: with no fast signal the EMA still triggers the release."""
        _coord, shadow = await _boost_shadow()
        rec = _rec(fast=None, current=21.5, target=21.0, setpoint=21.0)
        with _patch(_DT_NOW, return_value=_local_t0()), _patch(_DT_UTCNOW, return_value=_T0):
            shadow.adjust_recommendation_safe(rec, authorized_override=True)
        assert rec.get("_boost_rejection_reason") == "target_reached"


# ════════════════════════════════════════════════════════════════════════════
# B2 — direct valve-position regulation keeps the baseline EMA signal
# ════════════════════════════════════════════════════════════════════════════

class TestB2DirectValvePreservesBaseline:
    @pytest.mark.asyncio
    async def test_valve_duty_uses_ema_not_fast(self):
        """Direct-valve duty must be computed on the EMA (baseline), not the fast signal."""
        coord = _comfort_coord(ema=19.0, valve=True)
        set_hass_states(coord, {_TEMP: make_state(21.0)})  # fast==target, EMA lags
        res = await _zone(coord)
        assert res["tpi_valve_direct"] is True
        ema = res["current_temp"]                       # 19.4
        expected_ema_duty = compute_tpi(21.0, ema, _WEATHER_OUT,
                                        TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT)
        fast_duty = compute_tpi(21.0, 21.0, _WEATHER_OUT,
                                TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT)
        # Dispatched duty matches the EMA-based (baseline) value, NOT the fast one.
        assert res["tpi_duty_cycle"] == round(expected_ema_duty, 1)
        assert round(expected_ema_duty, 1) != round(fast_duty, 1)

    @pytest.mark.asyncio
    async def test_valve_duty_baseline_equivalent_for_identical_ema(self):
        """Identical EMA input → byte-equivalent valve duty vs the baseline formula."""
        coord = _comfort_coord(ema=19.5, valve=True)
        set_hass_states(coord, {_TEMP: make_state(19.5)})  # fast==EMA (no divergence)
        res = await _zone(coord)
        baseline_duty = compute_tpi(21.0, res["current_temp"], _WEATHER_OUT,
                                    TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT)
        assert res["tpi_duty_cycle"] == round(baseline_duty, 1)
        assert res["trv_setpoint"] == 21.0  # valve path always writes plain target

    @pytest.mark.asyncio
    async def test_setpoint_zone_still_uses_fast(self):
        """Pure setpoint zone (no valve) keeps the fast-signal duty (H1 unchanged)."""
        coord = _comfort_coord(ema=19.0, valve=False)
        set_hass_states(coord, {_TEMP: make_state(19.5)})
        res = await _zone(coord)
        fast_duty = compute_tpi(21.0, 19.5, _WEATHER_OUT,
                                TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT)
        assert res["tpi_duty_cycle"] == round(fast_duty, 1)


# ════════════════════════════════════════════════════════════════════════════
# P1a — near-target hysteresis
# ════════════════════════════════════════════════════════════════════════════

class TestP1NearTargetHysteresis:
    @pytest.mark.asyncio
    async def test_suppression_latches_within_hysteresis_band(self):
        """After reaching target, a dip to within the hysteresis band keeps boost suppressed."""
        coord = _comfort_coord(valve=False)
        # Cycle 1: fast reaches target → suppression engages.
        r1 = await _cycle_sp(coord, fast=21.0)
        assert r1.get("boost_suppressed_at_target") is True
        assert r1["trv_setpoint"] == 21.0
        # Cycle 2: 20.8 (within [20.7, 21.0)) → still suppressed, no boost chatter.
        r2 = await _cycle_sp(coord, fast=21.0 - (NEAR_TARGET_BOOST_HYSTERESIS_C - 0.1))
        assert r2["trv_setpoint"] == 21.0
        assert r2.get("boost_suppressed_at_target") is True

    @pytest.mark.asyncio
    async def test_boost_reenables_below_hysteresis_band(self):
        """Genuine cooling past the hysteresis band re-enables heat-up boost."""
        coord = _comfort_coord(valve=False)
        await _cycle_sp(coord, fast=21.0)  # engage suppression
        # Drop clearly below target - hysteresis → suppression releases, boost returns.
        r = await _cycle_sp(coord, fast=21.0 - NEAR_TARGET_BOOST_HYSTERESIS_C - 0.4)
        assert r["trv_setpoint"] > 21.0
        assert r.get("boost_suppressed_at_target") is not True

    @pytest.mark.asyncio
    async def test_alternating_near_target_does_not_chatter(self):
        """Alternating 20.4/20.6 around target 20.5 stays pinned at target (no up/down flapping)."""
        coord = _make_testable()
        coord._mode = HEATING_MODE_COMFORT
        coord._is_summer = False
        setpoints = []
        for fast in (20.5, 20.6, 20.4, 20.6, 20.4, 20.6, 20.4):
            r = await _cycle_sp(coord, fast=fast, target_override=20.5)
            setpoints.append(r["trv_setpoint"])
        # Once latched at target, every subsequent near-target setpoint equals target.
        assert all(sp == 20.5 for sp in setpoints[1:]), setpoints

    @pytest.mark.asyncio
    async def test_hold_resets_on_effective_target_change(self):
        """§6 hysteresis lifecycle: a hold latched at the OLD target must not block
        renewed heating when the target rises and the room is now below it."""
        coord = _comfort_coord(valve=False)
        # Latch suppression at target 20.0 (room at target).
        r1 = await _cycle_sp(coord, fast=20.0, target_override=20.0)
        assert r1.get("boost_suppressed_at_target") is True
        # Target rises to 20.2; room (20.0) is now below the NEW target but still within
        # the 0.3°C hysteresis band of it. Without the lifecycle reset the stale hold would
        # keep suppressing; with it, boost resumes for the new target.
        r2 = await _cycle_sp(coord, fast=20.0, target_override=20.2)
        assert r2["trv_setpoint"] > 20.2
        assert r2.get("boost_suppressed_at_target") is not True

    @pytest.mark.asyncio
    async def test_hold_preserved_when_target_unchanged(self):
        """Target unchanged across cycles → the verified near-target stability is preserved."""
        coord = _comfort_coord(valve=False)
        await _cycle_sp(coord, fast=20.5, target_override=20.5)
        r = await _cycle_sp(coord, fast=20.4, target_override=20.5)  # within band, same target
        assert r["trv_setpoint"] == 20.5
        assert r.get("boost_suppressed_at_target") is True

    @pytest.mark.asyncio
    async def test_hold_flag_exposed_within_band(self):
        """The coordinator must PROPAGATE the at-target hold to the recommendation
        (_at_target_boost_hold) so the boost authority can release within the band,
        where the fast>=target check alone would not fire (fast is below target)."""
        coord = _comfort_coord(valve=False)
        await _cycle_sp(coord, fast=21.0, target_override=21.0)        # latch at target
        r = await _cycle_sp(coord, fast=20.8, target_override=21.0)    # within 0.3 band
        assert r["fast_room_temp"] == 20.8 and r["fast_room_temp"] < 21.0
        assert r.get("_at_target_boost_hold") is True


async def _cycle_sp(coord, *, fast, target_override=None):
    """Single setpoint-zone cycle at a given fast reading (EMA seeded = fast)."""
    coord._sensor_ema[_TEMP] = fast
    coord._sensor_fast_prev_raw.pop(_TEMP, None)
    coord._sensor_fast_dip_pending.pop(_TEMP, None)
    if target_override is not None:
        coord.entry.data = dict(coord.entry.data, comfort_temp=target_override)
        coord._resolve_base_target = MagicMock(return_value=target_override)
    set_hass_states(coord, {_TEMP: make_state(fast)})
    return (await coord._async_update_data())["zone"]


# ════════════════════════════════════════════════════════════════════════════
# P1b — fast-signal transient guard (asymmetric, EMA untouched)
# ════════════════════════════════════════════════════════════════════════════

class TestP1FastTransientGuard:
    def _seed(self, coord, prev):
        coord._sensor_ema[_TEMP] = prev
        coord._sensor_fast_prev_raw[_TEMP] = prev
        coord._sensor_fast_dip_pending[_TEMP] = False

    def test_isolated_large_drop_is_held_one_cycle(self):
        coord = make_coordinator()
        self._seed(coord, 20.5)
        # 2.0°C isolated drop (> guard 1.5) → held at previous reading.
        ema, fast = coord._sensor_ema_step(_TEMP, 18.5, is_temperature=True)
        assert fast == 20.5                      # held, not 18.5
        # EMA is advanced normally (never frozen by the guard).
        assert ema == round(0.2 * 18.5 + 0.8 * 20.5, 1)

    def test_recovery_after_isolated_glitch(self):
        coord = make_coordinator()
        self._seed(coord, 20.5)
        coord._sensor_ema_step(_TEMP, 18.5, is_temperature=True)   # held
        _ema, fast = coord._sensor_ema_step(_TEMP, 20.5, is_temperature=True)  # recovered
        assert fast == 20.5

    def test_sustained_drop_confirmed_next_cycle(self):
        coord = make_coordinator()
        self._seed(coord, 20.5)
        _e1, f1 = coord._sensor_ema_step(_TEMP, 18.5, is_temperature=True)  # held
        _e2, f2 = coord._sensor_ema_step(_TEMP, 18.5, is_temperature=True)  # confirmed
        assert f1 == 20.5
        assert f2 == 18.5

    @pytest.mark.parametrize("delta", [0.3, 0.5, 1.0])
    def test_sub_guard_drops_pass_through(self, delta):
        coord = make_coordinator()
        self._seed(coord, 20.5)
        _ema, fast = coord._sensor_ema_step(_TEMP, 20.5 - delta, is_temperature=True)
        assert fast == round(20.5 - delta, 1)   # below guard → accepted immediately

    def test_upward_excursion_never_delayed(self):
        """A large upward step (which REDUCES heating) is accepted immediately."""
        coord = make_coordinator()
        self._seed(coord, 19.0)
        _ema, fast = coord._sensor_ema_step(_TEMP, 21.5, is_temperature=True)  # +2.5
        assert fast == 21.5

    def test_guard_does_not_touch_ema(self):
        """The guard changes only the fast value — the EMA matches the unguarded formula."""
        coord = make_coordinator()
        self._seed(coord, 20.5)
        ema, _fast = coord._sensor_ema_step(_TEMP, 18.5, is_temperature=True)
        assert ema == round(0.2 * 18.5 + 0.8 * 20.5, 1)


# ════════════════════════════════════════════════════════════════════════════
# P1c — necessary corrective dispatch (tolerance must not strand a boost release)
# ════════════════════════════════════════════════════════════════════════════

class TestP1CorrectiveDispatch:
    async def _dispatch(self, *, device_temp, trv_setpoint, adjusted_target, tolerance,
                        release_regime, climate_extra=None):
        from tests.helpers_ha_runtime import make_dispatching_coordinator
        states = {"temperature": device_temp}
        if climate_extra:
            states.update(climate_extra)
        coord = make_dispatching_coordinator(
            {"temp_tolerance": tolerance, "comfort_temp": adjusted_target},
            climate_entities=[_TRV],
            climate_states={_TRV: states},
        )
        rec = {"trv_setpoint": trv_setpoint, "adjusted_target": adjusted_target,
               "_at_target_boost_hold": release_regime}
        stats = await coord._apply_temperature(coord.zone_cfg, rec)
        writes = [c for c in coord._service_calls if c["service"] == "set_temperature"]
        return writes, stats

    # ── the five confirmed suppression cases (device-resolved, not adjusted_target) ──
    @pytest.mark.asyncio
    async def test_case_weather_offset_plus_1(self):
        """+1.0°C weather offset: control target 21.5 ≠ adjusted 20.5; release from 23.0."""
        writes, _ = await self._dispatch(
            device_temp=23.0, trv_setpoint=21.5, adjusted_target=20.5,
            tolerance=2.0, release_regime=True)
        assert len(writes) == 1 and float(writes[0]["data"]["temperature"]) == 21.5

    @pytest.mark.asyncio
    async def test_case_weather_offset_plus_0_5(self):
        writes, _ = await self._dispatch(
            device_temp=22.0, trv_setpoint=21.0, adjusted_target=20.5,
            tolerance=2.0, release_regime=True)
        assert len(writes) == 1 and float(writes[0]["data"]["temperature"]) == 21.0

    @pytest.mark.asyncio
    async def test_case_device_step_1_0(self):
        """1.0°C device step snaps the resolved setpoint; release still dispatches."""
        writes, _ = await self._dispatch(
            device_temp=22.0, trv_setpoint=20.5, adjusted_target=20.5,
            tolerance=2.0, release_regime=True,
            climate_extra={"target_temp_step": 1.0})
        assert len(writes) == 1
        assert float(writes[0]["data"]["temperature"]) in (20.0, 21.0)  # snapped

    @pytest.mark.asyncio
    async def test_case_device_step_0_5_target_20_3(self):
        writes, _ = await self._dispatch(
            device_temp=22.0, trv_setpoint=20.3, adjusted_target=20.3,
            tolerance=2.0, release_regime=True,
            climate_extra={"target_temp_step": 0.5})
        assert len(writes) == 1  # snapped (20.0/20.5), dispatched despite < tolerance

    @pytest.mark.asyncio
    async def test_case_device_minimum_21(self):
        """Device minimum 21°C clamps the resolved setpoint; release from 23.0 dispatches."""
        writes, _ = await self._dispatch(
            device_temp=23.0, trv_setpoint=20.0, adjusted_target=20.0,
            tolerance=2.0, release_regime=True,
            climate_extra={"min_temp": 21.0})
        assert len(writes) == 1 and float(writes[0]["data"]["temperature"]) == 21.0

    # ── guardrails ──────────────────────────────────────────────────────────────
    @pytest.mark.asyncio
    async def test_already_satisfied_corrective_not_resent(self):
        """Device already at the resolved setpoint → no redundant corrective write."""
        writes, _ = await self._dispatch(
            device_temp=20.5, trv_setpoint=20.5, adjusted_target=20.5,
            tolerance=2.0, release_regime=True)
        assert writes == []

    @pytest.mark.asyncio
    async def test_no_release_regime_keeps_tolerance_dedup(self):
        """Outside the boost-release regime a within-tolerance change stays deduped."""
        writes, _ = await self._dispatch(
            device_temp=22.0, trv_setpoint=20.5, adjusted_target=20.5,
            tolerance=2.0, release_regime=False)
        assert writes == []

    @pytest.mark.asyncio
    async def test_release_regime_never_forces_upward_write(self):
        """Release regime only dispatches DOWNWARD moves — an upward within-tol stays deduped."""
        writes, _ = await self._dispatch(
            device_temp=20.0, trv_setpoint=21.0, adjusted_target=20.5,
            tolerance=2.0, release_regime=True)
        assert writes == []


# ════════════════════════════════════════════════════════════════════════════
# P1 — Learning input/outcome consistency (TRUTHFUL demand observation)
# ════════════════════════════════════════════════════════════════════════════

class TestP1LearningTruthfulDemand:
    """controller_demand reflects the ACTUAL dispatched control decision
    (tpi_duty_cycle), not a counterfactual EMA-derived demand. The counterfactual
    was removed because it corrupted drive-end detection / afterheat evidence."""

    def _input(self, rec):
        from custom_components.thermosmart.learning.runtime.ha_integration import (
            build_runtime_cycle_input)
        return build_runtime_cycle_input("z1", rec, ts_iso=_T0.isoformat())

    def test_demand_is_dispatched_duty_not_counterfactual(self):
        """Genuine overshoot: dispatched duty 0 → demand False, so the afterheat window
        can open (the counterfactual EMA demand would have falsely kept it active)."""
        rec = {
            "effective_target": 21.0, "adjusted_target": 21.0,
            "current_temp": 19.4,            # EMA lagging (would be a counterfactual >0)
            "trv_setpoint": 21.0,
            "tpi_duty_cycle": 0.0,           # actual decision: no demand (overshoot)
        }
        assert self._input(rec).controller_demand is False

    def test_demand_true_when_dispatched_duty_positive(self):
        """Near/below target the dispatched duty is positive ('maintaining') → demand True,
        so target maintenance is NOT mis-classified as afterheat."""
        rec = {
            "effective_target": 21.0, "adjusted_target": 21.0,
            "current_temp": 20.9, "trv_setpoint": 21.0, "tpi_duty_cycle": 3.0,
        }
        assert self._input(rec).controller_demand is True

    def test_counterfactual_ema_key_is_ignored(self):
        """A stale/foreign _tpi_duty_ema key must NOT influence the demand observation."""
        rec = {
            "effective_target": 21.0, "adjusted_target": 21.0,
            "current_temp": 19.4, "trv_setpoint": 21.0,
            "tpi_duty_cycle": 0.0, "_tpi_duty_ema": 55.0,  # counterfactual — ignored
        }
        assert self._input(rec).controller_demand is False

    def test_fallback_proxy_when_no_duty(self):
        """With no dispatched duty the honest setpoint-vs-temp proxy still applies."""
        rec = {
            "effective_target": 21.0, "adjusted_target": 21.0,
            "current_temp": 19.0, "trv_setpoint": 22.0,  # setpoint > temp+0.3 → demand
        }
        assert self._input(rec).controller_demand is True

    def test_temperature_observation_is_ema_unchanged(self):
        """Learning's temperature observation remains the EMA current_temp (never fast)."""
        rec = {
            "effective_target": 21.0, "adjusted_target": 21.0,
            "current_temp": 19.4, "fast_room_temp": 21.0,
            "trv_setpoint": 21.0, "tpi_duty_cycle": 2.0,
        }
        ri = self._input(rec)
        assert ri.indoor_temp is not None
        assert ri.indoor_temp.value == 19.4   # EMA, not the fast 21.0

    @pytest.mark.asyncio
    async def test_coordinator_does_not_expose_counterfactual_duty(self):
        """The removed _tpi_duty_ema key must not reappear; tpi_duty_cycle is fast-based."""
        coord = _comfort_coord(ema=19.0, valve=False)
        set_hass_states(coord, {_TEMP: make_state(21.0)})  # fast==target, EMA lags
        res = await _zone(coord)
        assert "_tpi_duty_ema" not in res
        fast_duty = compute_tpi(21.0, 21.0, _WEATHER_OUT,
                                TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT)
        assert res["tpi_duty_cycle"] == round(fast_duty, 1)


# ════════════════════════════════════════════════════════════════════════════
# B1 (real pipeline) — mature learned boost through the normal readiness gates
# ════════════════════════════════════════════════════════════════════════════

class TestB1MatureBoostRealCoordinator:
    """Drives the REAL coordinator → resolve_adaptive_boost_control → readiness →
    adjust_recommendation_safe → dispatch, with a model mature enough to pass the
    normal BoostActivationReadiness gate (no function patched)."""

    @pytest.mark.asyncio
    async def test_mature_boost_applies_below_target_then_releases_at_target(self):
        coord, _shadow = await _mature_boost_coord()
        # Cycle 1 — clearly below target: boost is eligible and APPLIES through the
        # real readiness gate (setpoint inflated above target).
        r1 = await _mature_cycle(coord, fast=19.0, ema=19.0)
        assert r1.get("_boost_rejection_reason") != "target_reached"
        assert r1.get("learning_boost_adjusted") is True
        assert r1["trv_setpoint"] > 21.0
        # Cycle 2 — fast reaches target while EMA lags: B1 releases via the fast
        # signal; the setpoint is NOT re-inflated past the cap.
        r2 = await _mature_cycle(coord, fast=21.0, ema=19.6)
        assert r2["fast_room_temp"] == 21.0
        assert r2["current_temp"] < 21.0
        assert r2.get("_boost_rejection_reason") == "target_reached"
        assert r2.get("learning_boost_adjusted") is not True
        assert r2["trv_setpoint"] == 21.0
        assert float(r2.get("applied_boost_offset_c") or 0.0) == 0.0
