"""Final afterheat correction regression tests (defects A + B).

Exercises ACTUAL Afterheat model updates through the real Learning pipeline
(RuntimePipeline → regime classifier → AfterheatEpisodeBuilder → AfterheatModel):

  A. Lost evidence — the overshoot cap reduces the dispatched setpoint to the
     target several cycles before the (fast-signal) controller_demand ends, so the
     drive-end step no longer carries the boost and setpoint_before/after drive-end
     inference is lost. The pipeline now remembers the run's last ABOVE-target
     setpoint and uses it as the drive-end evidence → updates are restored.
  B. Filter-lag contamination — the Afterheat residual-rise measurement now uses the
     validated FAST room signal (not the EMA), so EMA catch-up after the drive end is
     no longer misread as physical afterheat. The EMA signal and all other builders
     are unchanged.

Run: pytest -p no:homeassistant --asyncio-mode=auto tests/test_afterheat_correction.py
"""
from __future__ import annotations

import math
from dataclasses import replace
from datetime import datetime, timezone, timedelta

import pytest

from custom_components.thermosmart.learning.runtime.pipeline import RuntimePipeline
from custom_components.thermosmart.learning.runtime.capture import CapturedSnapshot, DecisionType
from custom_components.thermosmart.learning.contracts import Measurement, DataQuality, DecisionId
from custom_components.thermosmart.learning.models import AfterheatModel
from custom_components.thermosmart.learning.builders import (
    AfterheatEpisodeBuilder, HeatingEpisodeBuilder, BuilderInput,
)

_T0 = datetime(2026, 1, 10, 6, 0, 0, tzinfo=timezone.utc)
_TARGET = 20.0


def _snap(i, *, demand, setpoint, ema, fast, hvac=None, window=False, use_fast=True):
    return CapturedSnapshot(
        zone_id="z", ts=(_T0 + timedelta(minutes=5 * i)).isoformat(),
        decision_id=DecisionId("z:run"), target_c=_TARGET, trv_setpoint_c=setpoint,
        indoor_temp=Measurement(ema, DataQuality.OK), indoor_temp_quality=DataQuality.OK,
        decision_type=DecisionType.NORMAL, controller_demand=demand, tpi_on=demand,
        preheat_active=False, fallback_active=False,
        window_open=window, heating_failure=False, schedule_comfort_time_utc=None,
        schedule_comfort_temperature_c=None, outdoor_temp=Measurement(5.0, DataQuality.OK),
        valve_opening=None, hvac_action=hvac, forecast_high=None,
        fast_indoor_temp=Measurement(fast, DataQuality.OK) if use_fast else None)


def _run_afterheat(rate_c_per_h, *, residual=0.0, use_fast=True, window_during_afterheat=False,
                   maintenance_cycles=2, zone="z"):
    """Drive a heating run → drive-end → afterheat tail through the real pipeline.

    ``maintenance_cycles`` inserts N at-target cycles (demand still active, setpoint ==
    target) between the boost and the drive end; at 5 min/cycle, >6 cycles ages the
    boost past the 1800 s window. Returns
    (learned_rise, sample_count, accepted, rejection_reason, episode).
    """
    pipe = RuntimePipeline(zone)
    model = AfterheatModel(zone)
    i = 0
    step = rate_c_per_h / 12.0           # °C per 5-min cycle
    true = 18.0
    ema = 18.0
    # Heating ramp to target with a boosted setpoint (demand active).
    while true < _TARGET - 1e-9:
        true = min(true + step, _TARGET)
        ema = round(0.2 * true + 0.8 * ema, 4)
        pipe.process(_snap(i, demand=True, setpoint=_TARGET + 2.0, ema=ema, fast=true,
                           hvac="heating", use_fast=use_fast)); i += 1
    # Maintenance phase: setpoint == target, demand still active, fast at target.
    for _ in range(maintenance_cycles):
        true = _TARGET; ema = round(0.2 * true + 0.8 * ema, 4)
        pipe.process(_snap(i, demand=True, setpoint=_TARGET, ema=ema, fast=true,
                           hvac="heating", use_fast=use_fast)); i += 1
    res = episode = None
    # Drive end (demand True→False) + genuine decelerating residual rise on FAST.
    cum = _TARGET
    for d in (0.6 * residual, 0.3 * residual, 0.1 * residual, 0.0, 0.0, 0.0):
        cum += d; true = cum; ema = round(0.2 * true + 0.8 * ema, 4)
        r = pipe.process(_snap(i, demand=False, setpoint=_TARGET, ema=ema, fast=true,
                               hvac="idle", window=window_during_afterheat,
                               use_fast=use_fast)); i += 1
        for ce in r.completed:
            if ce.model_name == "afterheat":
                episode = ce.episode; res = model.update(ce.episode)
    # Cooling → close the episode.
    for k in range(5):
        true = cum - 0.1 * (k + 1); ema = round(0.2 * true + 0.8 * ema, 4)
        r = pipe.process(_snap(i, demand=False, setpoint=_TARGET, ema=ema, fast=true,
                               hvac="idle", window=window_during_afterheat,
                               use_fast=use_fast)); i += 1
        for ce in r.completed:
            if ce.model_name == "afterheat":
                episode = ce.episode; res = model.update(ce.episode)
    g = model._state.general.rise
    rise = round(g.value, 3) if g.sample_count > 0 else None
    return (rise, g.sample_count,
            (res.accepted if res else None),
            (res.rejection_reason if res else None), episode)


# ════════════════════════════════════════════════════════════════════════════
# Defect B — no systematic filter-lag contamination (accuracy across 5 rates)
# ════════════════════════════════════════════════════════════════════════════

class TestAfterheatAccuracy:
    @pytest.mark.parametrize("rate", [0.6, 1.2, 1.8, 2.4, 3.6])
    def test_fast_has_no_filter_lag_contamination(self, rate):
        """True residual 0 → the FAST-based afterheat rise is ~0 at every rate
        (error well within 0.3°C), while the EMA-based measurement (the previous
        candidate) overstates it, growing with the heating rate."""
        f_rise, f_n, f_acc, _f_rej, _ = _run_afterheat(rate, residual=0.0, use_fast=True)
        e_rise, e_n, e_acc, _e_rej, _ = _run_afterheat(rate, residual=0.0, use_fast=False)
        assert f_acc is True and f_n == 1          # evidence restored (defect A)
        assert f_rise <= 0.1                        # no systematic contamination (≈0)
        assert e_acc is True and e_n == 1
        assert e_rise > f_rise                      # EMA overstates — the contamination
        assert f_rise <= e_rise                     # fast never worse than EMA

    def test_ema_contamination_grows_with_rate(self):
        """The EMA overstatement is monotonic in the heating rate (the signature of the defect);
        the fast correction removes it."""
        ema_rises = [_run_afterheat(r, residual=0.0, use_fast=False)[0]
                     for r in (0.6, 1.8, 3.6)]
        assert ema_rises[0] < ema_rises[1] < ema_rises[2]
        assert ema_rises[2] >= 0.25                 # ~0.3°C at 3.6°C/h (up to ~0.42 observed)
        fast_rises = [_run_afterheat(r, residual=0.0, use_fast=True)[0]
                      for r in (0.6, 1.8, 3.6)]
        assert all(fr <= 0.1 for fr in fast_rises)

    def test_real_residual_captured_below_ema(self):
        """A genuine post-drive-end residual rise is captured on the fast signal and is
        strictly below the EMA measurement (which adds lag contamination on top)."""
        f_rise, _n, f_acc, _r, _ = _run_afterheat(1.2, residual=0.4, use_fast=True)
        e_rise, _n2, _a, _r2, _ = _run_afterheat(1.2, residual=0.4, use_fast=False)
        assert f_acc is True
        assert f_rise > 0.0                         # real afterheat is captured, not zeroed
        assert f_rise < e_rise                      # fast free of the EMA lag overstatement


# ════════════════════════════════════════════════════════════════════════════
# Defect A — restored drive-end evidence (coherent, not manufactured)
# ════════════════════════════════════════════════════════════════════════════

class TestAfterheatDriveEndEvidence:
    def test_run_above_target_setpoint_restores_drive_end(self):
        """The accepted episode carries the run's real boosted setpoint as
        setpoint_before (> setpoint_after = target), so the model infers the drive
        end instead of rejecting MISSING_DRIVE_END."""
        _rise, _n, acc, rej, episode = _run_afterheat(0.6, residual=0.0, use_fast=True)
        assert acc is True and rej is None
        assert episode is not None
        assert episode.trv_setpoint_before > episode.trv_setpoint_after
        assert episode.trv_setpoint_after == _TARGET
        assert episode.trv_setpoint_before >= _TARGET + 1.0   # the real run boost

    def test_slow_rate_evidence_is_restored(self):
        """At a slow heating rate (where D produced no Afterheat updates) a coherent
        update is now accepted."""
        _rise, n, acc, _rej, _ = _run_afterheat(0.6, residual=0.0, use_fast=True)
        assert acc is True and n == 1


# ════════════════════════════════════════════════════════════════════════════
# Guardrails — no false evidence; confounders; other models unaffected
# ════════════════════════════════════════════════════════════════════════════

class TestAfterheatGuardrails:
    def test_no_afterheat_during_continued_maintenance(self):
        """While demand stays active (maintaining near target), no Afterheat episode
        opens — target maintenance is not misread as afterheat."""
        pipe = RuntimePipeline("z"); model = AfterheatModel("z"); i = 0
        ema = 20.0
        opened = False
        for _ in range(12):
            pipe_res = pipe.process(_snap(i, demand=True, setpoint=_TARGET, ema=ema,
                                          fast=20.0, hvac="heating")); i += 1
            if any(ce.model_name == "afterheat" for ce in pipe_res.completed):
                opened = True
        assert opened is False
        assert model._state.general.rise.sample_count == 0

    def test_window_confounder_rejects_update(self):
        """A window-open confounder during the afterheat window rejects the update via
        the existing confounder rules (evidence not silently learned)."""
        _rise, _n, acc, rej, _ = _run_afterheat(1.2, residual=0.0, use_fast=True,
                                                window_during_afterheat=True)
        # Either no episode is produced (disturbed) or the model rejects it.
        assert acc is not True

    def test_heat_rate_builder_still_uses_ema(self):
        """HeatRate (the 'heating' builder) must keep the EMA signal — only the
        Afterheat builder switches to the fast signal."""
        binp = BuilderInput(ts=_T0, indoor_temp=19.0, fast_indoor_temp=21.0)
        assert HeatingEpisodeBuilder("z")._signal_temp(binp) == 19.0     # EMA, unchanged
        assert AfterheatEpisodeBuilder("z")._signal_temp(binp) == 21.0   # fast

    def test_afterheat_falls_back_to_ema_without_fast(self):
        """When no fast signal exists (e.g. TRV-only fallback) the Afterheat builder
        falls back to the EMA, so coverage is never reduced."""
        binp = BuilderInput(ts=_T0, indoor_temp=19.0, fast_indoor_temp=None)
        assert AfterheatEpisodeBuilder("z")._signal_temp(binp) == 19.0


# ════════════════════════════════════════════════════════════════════════════
# Evidence-age gate (retained above-target setpoint must not go stale)
# ════════════════════════════════════════════════════════════════════════════

class TestEvidenceAge:
    def test_recent_evidence_accepted(self):
        """A boost minutes before the drive end is valid evidence -> accepted."""
        _r, n, acc, rej, ep = _run_afterheat(1.2, maintenance_cycles=2)   # age 900 s
        assert acc is True and rej is None and n == 1
        assert ep.trv_setpoint_before > ep.trv_setpoint_after

    def test_exact_boundary_1800s_accepted(self):
        """Exactly at the 1800 s window the evidence is still honoured (inclusive)."""
        _r, n, acc, _rej, ep = _run_afterheat(1.2, maintenance_cycles=5)   # age 1800 s
        assert acc is True and n == 1
        assert ep.trv_setpoint_before > ep.trv_setpoint_after

    def test_just_over_boundary_rejected(self):
        """Just past the window (2100 s) the stale evidence is dropped -> MISSING_DRIVE_END."""
        _r, n, acc, _rej, ep = _run_afterheat(1.2, maintenance_cycles=6)   # age 2100 s
        assert acc is not True and n == 0
        assert ep.trv_setpoint_before == ep.trv_setpoint_after   # aged out -> fallback (target)

    def test_multihour_maintenance_rejected(self):
        """Hours of at-target maintenance after the boost -> stale -> not attributed."""
        _r, n, acc, _rej, ep = _run_afterheat(1.2, maintenance_cycles=40)  # ~3.4 h
        assert acc is not True and n == 0
        assert ep.trv_setpoint_before == ep.trv_setpoint_after

    def test_unrelated_rise_after_stale_not_trained(self):
        """An unrelated later temperature rise after stale evidence must NOT train
        Afterheat (the drive-end evidence is gone, so the update is rejected)."""
        _r, n, acc, _rej, _ep = _run_afterheat(1.2, residual=0.6, maintenance_cycles=12)
        assert acc is not True and n == 0        # the 0.6 C rise is never learned

    def test_maintenance_does_not_refresh_timestamp(self):
        """At-target maintenance cycles must not refresh the evidence timestamp -- only a
        genuine above-target command does."""
        pipe = RuntimePipeline("z"); i = 0
        pipe.process(_snap(i, demand=True, setpoint=_TARGET + 2.0, ema=19.0, fast=19.0,
                           hvac="heating")); i += 1
        boost_ts = pipe._run_above_target_ts
        assert boost_ts is not None
        for _ in range(4):   # maintenance at target
            pipe.process(_snap(i, demand=True, setpoint=_TARGET, ema=20.0, fast=20.0,
                               hvac="heating")); i += 1
        assert pipe._run_above_target_ts == boost_ts   # unchanged by maintenance

    def test_evidence_reset_with_timestamp_on_drive_end(self):
        """On the drive end the retained setpoint AND its timestamp are reset together."""
        pipe = RuntimePipeline("z"); i = 0
        pipe.process(_snap(i, demand=True, setpoint=_TARGET + 2.0, ema=19.0, fast=19.0,
                           hvac="heating")); i += 1
        pipe.process(_snap(i, demand=False, setpoint=_TARGET, ema=20.0, fast=20.0,
                           hvac="idle")); i += 1
        assert pipe._run_above_target_sp is None and pipe._run_above_target_ts is None

    def test_zone_isolation(self):
        """Two zones' pipelines hold independent evidence -- no cross-zone leakage."""
        a = RuntimePipeline("zoneA"); b = RuntimePipeline("zoneB")
        a.process(_snap(0, demand=True, setpoint=_TARGET + 2.0, ema=19.0, fast=19.0, hvac="heating"))
        assert a._run_above_target_sp == _TARGET + 2.0
        assert b._run_above_target_sp is None

    def test_backwards_time_is_conservative(self):
        """A backwards (negative-age) timestamp is treated as stale -> conservative
        fallback, never an inflated acceptance."""
        pipe = RuntimePipeline("z")
        pipe._run_above_target_sp = _TARGET + 2.0
        pipe._run_above_target_ts = datetime.fromisoformat(
            (_T0 + timedelta(minutes=500)).isoformat())   # evidence "in the future"
        pipe._prev_demand_raw = True
        pipe._prev_trv_setpoint = _TARGET
        # Drive end at an EARLIER timestamp -> age < 0 -> not fresh.
        pipe.process(_snap(5, demand=False, setpoint=_TARGET, ema=_TARGET, fast=_TARGET,
                           hvac="idle"))
        assert pipe._last_heating_setpoint == _TARGET   # fell back to prev (not 22.0)


# ════════════════════════════════════════════════════════════════════════════
# End-to-end fast-temperature wiring (fails if disconnected in ha_integration OR capture)
# ════════════════════════════════════════════════════════════════════════════

def _rec_e2e(*, demand_duty, setpoint, ema, fast, hvac):
    return {
        "effective_target": _TARGET, "adjusted_target": _TARGET, "trv_setpoint": setpoint,
        "current_temp": ema, "fast_room_temp": fast, "tpi_duty_cycle": demand_duty,
        "window_open": False, "heating_failure": False, "mode": "auto", "hvac_mode": "heat",
        "_hvac_action": hvac, "preheat_minutes": 0,
    }


def _run_afterheat_e2e(rate_c_per_h, *, use_fast=True):
    """Route the FULL path: build_runtime_cycle_input (ha_integration) -> CaptureCoordinator
    .capture (capture.py) -> RuntimePipeline -> Afterheat builder -> AfterheatModel.
    A disconnection in EITHER ha_integration.py or capture.py drops the fast signal and
    the afterheat rise reverts to the EMA-contaminated value, failing the assertions."""
    from custom_components.thermosmart.learning.runtime.ha_integration import (
        build_runtime_cycle_input)
    from custom_components.thermosmart.learning.runtime.capture import CaptureCoordinator
    cap = CaptureCoordinator("z"); pipe = RuntimePipeline("z"); model = AfterheatModel("z")
    i = 0; step = rate_c_per_h / 12.0; true = 18.0; ema = 18.0; res = None

    def cycle(duty, setpoint, ema_v, fast_v, hvac):
        nonlocal res, i
        rec = _rec_e2e(demand_duty=duty, setpoint=setpoint, ema=ema_v,
                       fast=(fast_v if use_fast else None), hvac=hvac)
        rci = build_runtime_cycle_input(
            "z", rec, ts_iso=(_T0 + timedelta(minutes=5 * i)).isoformat(),
            weather={"temperature": 5.0})
        r = pipe.process(cap.capture(rci)); i += 1
        for ce in r.completed:
            if ce.model_name == "afterheat":
                res = model.update(ce.episode)

    while true < _TARGET - 1e-9:
        true = min(true + step, _TARGET); ema = round(0.2 * true + 0.8 * ema, 4)
        cycle(50.0, _TARGET + 2.0, ema, true, "heating")
    for _ in range(2):
        true = _TARGET; ema = round(0.2 * true + 0.8 * ema, 4)
        cycle(5.0, _TARGET, ema, true, "heating")
    for _ in range(6):
        true = _TARGET; ema = round(0.2 * true + 0.8 * ema, 4)
        cycle(0.0, _TARGET, ema, true, "idle")
    for k in range(5):
        true = _TARGET - 0.1 * (k + 1); ema = round(0.2 * true + 0.8 * ema, 4)
        cycle(0.0, _TARGET, ema, true, "idle")
    g = model._state.general.rise
    return (round(g.value, 3) if g.sample_count > 0 else None, g.sample_count,
            (res.accepted if res else None))


class TestEndToEndWiring:
    def test_fast_signal_travels_full_path_and_governs_afterheat(self):
        """With true residual 0, the fast signal (routed through ha_integration + capture +
        pipeline) yields a ~0 afterheat rise. If EITHER wiring hop drops the fast signal the
        builder falls back to the EMA and the rise is contaminated -- proven by the EMA run."""
        f_rise, f_n, f_acc = _run_afterheat_e2e(3.6, use_fast=True)
        e_rise, _e_n, _e_acc = _run_afterheat_e2e(3.6, use_fast=False)
        assert f_acc is True and f_n == 1          # evidence restored end-to-end
        assert f_rise <= 0.1                        # fast signal survived both hops -> accurate
        assert e_rise > f_rise                      # dropping fast reverts to EMA contamination


# ════════════════════════════════════════════════════════════════════════════
# Cycles seconds apart do not distort the decay indicator
# ════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("extra", [(0.3,), (2,), (10,), (30,), (59,), (10, 20, 30)])
@pytest.mark.parametrize("where", [slice(None), slice(1, 3)])
def test_decay_with_close_cycles_is_the_same_as_without(extra, where):
    episode = _run_afterheat(1.2, residual=0.4)[4]
    point = episode.trajectory.points[0]
    at = [300 * i for i in range(8)]

    def learn(seconds):
        traj = replace(episode.trajectory, points=tuple(
            replace(point, offset_ms=int(s * 1000),
                    value=round(20.0 + 0.4 * (1 - math.exp(-s / 1200)), 2)) for s in sorted(seconds)))
        model = AfterheatModel("z")
        assert model.update(replace(episode, trajectory=traj)).accepted
        return model._state.general
    normal = learn(at)
    close = learn(at + [t + e for t in at[where] for e in extra])
    assert normal.decay.value < 0
    assert close.decay.value == pytest.approx(normal.decay.value, abs=1e-9)
    assert close.rise.value == pytest.approx(normal.rise.value, abs=0.011)
