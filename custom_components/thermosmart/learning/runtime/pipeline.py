"""Cross-cycle learning pipeline for Learning (pure Python).

Drives the existing Phase-4 FeatureExtractor, Phase-5 ThermalRegimeClassifier and
Phase-6 episode builders from a stream of CapturedSnapshots, producing completed
authoritative episodes and the matching model. No second episode logic lives
here — it only wires the existing components. Pure: no HA, no I/O, no control.
The full path is:

    CapturedSnapshot -> rolling trajectory -> FeatureExtractor
    -> ThermalRegimeClassifier -> stateful builders -> completed episodes
    -> (model_name, episode, optional context) for the orchestrator to apply.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Optional

from ..builders import (
    AfterheatEpisodeBuilder,
    BuilderAction,
    BuilderInput,
    DecisionContext,
    HeatingEpisodeBuilder,
    OutcomeEpisodeBuilder,
    PassiveCoolingEpisodeBuilder,
)
from ..contracts import DataQuality
from ..episode_schemas import ControllerKind
from ..features import FeatureExtractor
from ..episode_schemas import Trajectory, TrajectoryPoint
from ..regime import RegimeInput, RegimeResult, ThermalRegimeClassifier
from .capture import CapturedSnapshot, DecisionType, record_any_device_boosted


def _tracked_realized_offset(bd) -> Optional[float]:
    """R1/F1/F2: the realized boost offset to track for EPISODE-scoped mixed-offset
    detection. Present only on cycles where a boost was INTENDED this cycle (a finite
    positive pre-dispatch APPROVED offset, boost_applied_c > 0), and then equal to the
    POST-dispatch effective offset ACTUALLY realized — which is 0.0 for a failed boost
    dispatch and the held offset for an already-satisfied (held) cycle.

    Returns None (not tracked) on cycles with no boost intent (a normal/released cycle,
    boost_applied_c 0/None) so a legitimate boost release is never mistaken for a changed
    offset, and on unreliable records (handled separately by evidence_unreliable). This is
    what lets the episode tracker distinguish:
      * write(1.0) -> failed(approved>0, effective 0.0)   -> range [0.0, 1.0] -> MIXED (F2)
      * write(1.0) -> held(approved>0, effective 1.0)     -> range [1.0, 1.0] -> clean
      * write(1.0) -> released(approved 0/None)           -> not tracked      -> clean
      * PREHEAT boost 1.0 then NORMAL boost 0.5           -> range [0.5, 1.0] -> MIXED (F1)
    """
    if bd is None:
        return None
    if getattr(bd, "persistence_unreliable", False):
        return None
    approved = getattr(bd, "boost_applied_c", None)
    if not (isinstance(approved, (int, float)) and not isinstance(approved, bool)
            and math.isfinite(approved) and approved > 0.0):
        return None
    eff = getattr(bd, "effective_offset_c", None)
    if isinstance(eff, (int, float)) and not isinstance(eff, bool) and math.isfinite(eff):
        return float(eff)
    return None


@dataclass(frozen=True)
class CompletedEpisode:
    model_name: str
    episode: Any
    decision_id: Optional[str] = None
    # D2-A: optional outdoor-temperature evidence sidecar (OutdoorEvidence) for
    # heating / passive-cooling episodes. Observational only — the orchestrator
    # applies model updates from ``episode`` and never reads this. None otherwise.
    outdoor_evidence: Optional[Any] = None


@dataclass(frozen=True)
class PipelineCycleResult:
    regime: Optional[str]
    previous_regime: Optional[str]
    completed: tuple[CompletedEpisode, ...]
    feature_valid_points: int
    deduplicated: bool
    disturbed: bool


def _optional_ts(value: Any) -> Optional[datetime]:
    try:
        ts = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return ts if ts.tzinfo is not None else None


def _usable_indoor(m: Any) -> Optional[float]:
    """Room temperature that is a trusted room observation, else None.

    A value marked UNAVAILABLE is a TRV's own fallback reading, not the room."""
    if m is None or m.value is None or m.quality is DataQuality.UNAVAILABLE:
        return None
    return m.value


_BUILDER_MODEL = (
    ("heat_rate", "heating"),
    ("onset_delay", "heating"),   # same builder, separate model: no learning overlap
    ("heat_loss", "cooling"),
    ("afterheat", "afterheat"),
    ("outcome", "outcome"),
)

# Existing drive-end / afterheat time window (seconds). Previously an inline literal
# gating how long AFTER the drive end the captured setpoint evidence may still be used
# (matches regime BoostActivationReadiness' max_seconds_since_drive_end == 1800.0).
# Reused unchanged for the evidence-AGE gate: an above-target setpoint captured more
# than this long BEFORE the drive end is stale and must not be attributed to afterheat.
_DRIVE_END_WINDOW_S = 1800


# Longest pause between two observations that still counts as continuous observation.
# The coordinator observes every 300 s. One missed or failed cycle (600 s plus the time
# a slow cycle takes) is normal operation; two missed cycles are not observed time any
# more, and an episode must not span them.
MAX_OBSERVATION_GAP_S = 900

# After the room signal was re-initialised, no episode may start for this long: a sensor
# that has just recovered can still be settling (moved, battery changed, warming up).
SENSOR_SETTLE_S = 1800


class RuntimePipeline:
    """Per-zone stateful episode pipeline (one instance per learning zone)."""

    def __init__(self, zone_id: str, *, extractor: Optional[FeatureExtractor] = None,
                 classifier: Optional[ThermalRegimeClassifier] = None,
                 max_trajectory_points: int = 120) -> None:
        self._zone = zone_id
        self._extractor = extractor or FeatureExtractor()
        self._classifier = classifier or ThermalRegimeClassifier()
        self._builders = {
            "heating": HeatingEpisodeBuilder(zone_id),
            "cooling": PassiveCoolingEpisodeBuilder(zone_id),
            "afterheat": AfterheatEpisodeBuilder(zone_id),
            "outcome": OutcomeEpisodeBuilder(zone_id),
        }
        # Diagnostics-only per-builder lifecycle tallies (session-scoped; NOT
        # serialized, so they reset on restart/reload). Counts the builder
        # actions already produced each cycle — opened/completed/interrupted
        # (ABORTED by a disturbance)/rejected (DISCARDED: ended but not valid).
        # Pure accounting: never influences classification or model updates.
        self._builder_lifecycle: dict[str, dict[str, int]] = {
            k: {"opened": 0, "completed": 0, "interrupted": 0, "rejected": 0}
            for k in self._builders
        }
        self._cap = max_trajectory_points
        self._traj: list[tuple[int, Optional[float]]] = []
        self._t0_iso: Optional[str] = None
        self._processed_ts: list[str] = []
        self._open_decision_id: Optional[str] = None
        self._previous_regime: Optional[str] = None
        self._prev_demand_raw: Optional[bool] = None   # raw controller_demand (not fallback proxy)
        self._prev_hvac: Optional[str] = None          # fallback when demand data is absent
        self._prev_trv_setpoint: Optional[float] = None
        self._last_heating_setpoint: Optional[float] = None
        # Afterheat defect A: the last ABOVE-target setpoint seen during the current
        # heating run. The H1 overshoot cap reduces trv_setpoint to the target several
        # cycles before the (fast-signal) controller_demand ends, so _prev_trv_setpoint
        # at the drive-end step is already == target and the setpoint_before/after
        # drive-end inference is lost. Remembering the run's real above-target setpoint
        # restores the baseline-equivalent (coherent) drive-end evidence. The paired
        # timestamp ages the evidence out after _DRIVE_END_WINDOW_S so a long-stale boost
        # is never attributed to a much later drive end (evidence-age correction).
        self._run_above_target_sp: Optional[float] = None
        self._run_above_target_ts: Optional[datetime] = None
        self._drive_end_ts: Optional[datetime] = None
        # Last cycle that had a usable room temperature (see _observation_interrupted).
        self._last_valid_ts: Optional[datetime] = None
        self._settle_until: Optional[datetime] = None

    # -- helpers --------------------------------------------------------

    def _offset_ms(self, ts_iso: str) -> int:
        if self._t0_iso is None:
            self._t0_iso = ts_iso
        t0 = datetime.fromisoformat(self._t0_iso)
        return max(0, int((datetime.fromisoformat(ts_iso) - t0).total_seconds() * 1000))

    def _trajectory(self) -> Trajectory:
        pts = []
        last = -1
        for off, val in self._traj:
            o = off if off > last else last + 1
            last = o
            if val is None:
                from ..contracts import DataQuality
                pts.append(TrajectoryPoint(o, None, DataQuality.UNAVAILABLE, gap=True))
            else:
                pts.append(TrajectoryPoint(o, float(val)))
        return Trajectory(points=tuple(pts), max_points=max(self._cap, len(pts) or 1))

    def discard_open_episodes(self) -> int:
        """Drop open episodes and the rolling observation context (not the models).

        Used whenever observation was interrupted: Learning paused, a restart or a gap
        longer than MAX_OBSERVATION_GAP_S. Returns the number of dropped episodes."""
        dropped = 0
        for key, builder in self._builders.items():
            if builder.discard_open():
                dropped += 1
                self._builder_lifecycle[key]["interrupted"] += 1
        self._traj = []
        self._t0_iso = None
        self._open_decision_id = None
        self._previous_regime = None
        self._prev_demand_raw = None
        self._prev_hvac = None
        self._prev_trv_setpoint = None
        self._last_heating_setpoint = None
        self._run_above_target_sp = None
        self._run_above_target_ts = None
        self._drive_end_ts = None
        self._last_valid_ts = None
        return dropped

    def _observation_interrupted(self, now: datetime) -> bool:
        """True when this cycle does not continue the previous observation.

        Checks the time since the last cycle AND since the last usable room temperature,
        so neither a pause nor a silent sensor can be bridged by an open episode."""
        last = None
        if self._processed_ts:
            try:
                last = datetime.fromisoformat(self._processed_ts[-1])
            except (TypeError, ValueError):
                return True
        for ref in (last, self._last_valid_ts):
            if ref is None:
                continue
            try:
                gap = (now - ref).total_seconds()
            except TypeError:                       # naive/aware mix in restored state
                return True
            if gap < 0 or gap > MAX_OBSERVATION_GAP_S:
                return True
        return False

    # -- main -----------------------------------------------------------

    def process(self, snapshot: CapturedSnapshot) -> PipelineCycleResult:
        if snapshot.ts in self._processed_ts:
            return PipelineCycleResult(
                regime=self._previous_regime, previous_regime=self._previous_regime,
                completed=(), feature_valid_points=0, deduplicated=True, disturbed=False)
        temp = _usable_indoor(snapshot.indoor_temp)
        _now = datetime.fromisoformat(snapshot.ts)
        if self._observation_interrupted(_now):
            self.discard_open_episodes()
        if snapshot.indoor_discontinuity:
            self.discard_open_episodes()
            self._settle_until = _now + timedelta(seconds=SENSOR_SETTLE_S)
        if self._settle_until is not None:
            if timedelta(0) < self._settle_until - _now <= timedelta(seconds=SENSOR_SETTLE_S):
                self._processed_ts.append(snapshot.ts)
                return PipelineCycleResult(
                    regime=None, previous_regime=None, completed=(), feature_valid_points=0,
                    deduplicated=False, disturbed=True)
            self._settle_until = None
            self.discard_open_episodes()
        if temp is not None:
            self._last_valid_ts = _now
        self._processed_ts.append(snapshot.ts)
        if len(self._processed_ts) > self._cap * 2:
            self._processed_ts = self._processed_ts[-self._cap:]

        self._traj.append((self._offset_ms(snapshot.ts), temp))
        if len(self._traj) > self._cap:
            self._traj = self._traj[-self._cap:]

        from ..features import FeatureName
        features = self._extractor.extract_trajectory_features(self._trajectory())
        vp = features.get(FeatureName.TRAJ_VALID_POINTS)
        valid = int(vp.value or 0) if vp.is_present else 0

        demand = snapshot.controller_demand
        if demand is None and temp is not None and snapshot.trv_setpoint_c is not None:
            demand = snapshot.trv_setpoint_c > temp + 0.3   # honest fallback proxy

        # Drive-end detection: primary via TPI controller_demand True→False (fires the
        # step the boost ends — coordinator sets effective_target to comfort, TPI duty
        # goes to 0, demand=False — while hvac_action may still read "heating" for one
        # more step due to TRV state lag).  Fallback to hvac_action when demand absent.
        raw_demand = snapshot.controller_demand   # before the fallback proxy
        curr_hvac = snapshot.hvac_action
        # Track the last ABOVE-target setpoint of the current heating run (defect A):
        # the H1 cap reduces the dispatched setpoint to the target before demand ends,
        # so the step immediately before the drive end no longer carries the boost.
        # The paired timestamp is refreshed ONLY while the setpoint is genuinely above
        # target — never during ordinary at-target maintenance — so the evidence ages
        # from the real boost, not from a later maintenance cycle.
        _now_ts = datetime.fromisoformat(snapshot.ts)
        if (snapshot.trv_setpoint_c is not None and snapshot.target_c is not None
                and snapshot.trv_setpoint_c > snapshot.target_c + 0.05):
            self._run_above_target_sp = snapshot.trv_setpoint_c
            self._run_above_target_ts = _now_ts
        demand_fell = (self._prev_demand_raw is True and raw_demand is False)
        hvac_fell = (raw_demand is None
                     and self._prev_hvac == "heating"
                     and curr_hvac is not None and curr_hvac != "heating")
        if demand_fell or hvac_fell:
            self._drive_end_ts = _now_ts
            # Drive-end setpoint evidence: prefer the run's real above-target setpoint
            # (captured before the cap reduced it) so setpoint_before > setpoint_after
            # enables drive-end inference in _drive_end_reliability(); fall back to the
            # previous step's setpoint (baseline behaviour) when the run never boosted.
            # The drop is a real command from earlier in the same run — not a
            # manufactured drop at the drive-end timestamp.
            #
            # Evidence-age gate: only honour the retained above-target setpoint when it
            # was commanded within _DRIVE_END_WINDOW_S of this drive end. An older boost
            # (long at-target maintenance before demand finally fell) is stale — later
            # room changes must not be attributed to it — so we fall back conservatively.
            # Missing or backwards timestamps are treated as stale (fail safe). A
            # commanded setpoint is never treated as confirmed physical heat delivery;
            # this only decides which real past command labels the drive end.
            _age = None
            if self._run_above_target_ts is not None:
                _age = (self._drive_end_ts - self._run_above_target_ts).total_seconds()
            _fresh = (self._run_above_target_sp is not None
                      and _age is not None and 0 <= _age <= _DRIVE_END_WINDOW_S)
            self._last_heating_setpoint = (
                self._run_above_target_sp if _fresh else self._prev_trv_setpoint
            )
            self._run_above_target_sp = None   # reset evidence + timestamp together
            self._run_above_target_ts = None
        if raw_demand is not None:
            self._prev_demand_raw = raw_demand
        self._prev_hvac = curr_hvac
        self._prev_trv_setpoint = snapshot.trv_setpoint_c

        seconds_since: Optional[float] = None
        if self._drive_end_ts is not None:
            try:
                seconds_since = (datetime.fromisoformat(snapshot.ts) - self._drive_end_ts).total_seconds()
            except Exception:
                seconds_since = None

        regime = self._classifier.classify(RegimeInput(
            indoor_temp=temp, target=snapshot.target_c, trv_setpoint=snapshot.trv_setpoint_c,
            controller_demand=demand, tpi_on=snapshot.tpi_on,
            window_open=snapshot.window_open, heating_failure=snapshot.heating_failure,
            outdoor_temp=snapshot.outdoor_temp, trajectory_features=features,
            valve_opening=snapshot.valve_opening, hvac_action=snapshot.hvac_action,
            seconds_since_drive_end=seconds_since))

        # decision context for the outcome builder (open on a new decision)
        decision_start = None
        if snapshot.decision_id != self._open_decision_id:
            self._open_decision_id = snapshot.decision_id
            if snapshot.target_c is not None:
                decision_start = DecisionContext(
                    decision_id=snapshot.decision_id, target=snapshot.target_c,
                    comfort_tolerance_at_start=0.5, controller=ControllerKind.THERMOSMART,
                    start_temp=temp)

        # Provide the pre-cutoff boost setpoint within the afterheat window so the
        # AfterheatBuilder captures setpoint_before > setpoint_after for drive-end inference.
        _drive_end_sp = (self._last_heating_setpoint
                         if seconds_since is not None and seconds_since <= _DRIVE_END_WINDOW_S
                         else None)

        # H1/F2/N1/M1: DISPATCH-SUPPORTED Boost exposure this cycle. Uses the SINGLE
        # authoritative "any device boosted" predicate (record_any_device_boosted) —
        # NOT the conservative effective-offset MINIMUM, which is 0.0 in a mixed zone
        # where one device sits at baseline while another was boosted (the N1 bug).
        #
        # M1: there is NO aggregate-dispatch-status gate here. A record can report
        # ``failed`` at the ZONE level (e.g. one TRV write raised) while another TRV
        # remains HELD above its unboosted baseline — a genuinely boost-exposed cycle.
        # Gating exposure on ``fully/partially_succeeded/already_satisfied`` (the old
        # code) dropped that exposure, so when the decision_id changed on the same cycle
        # the episode could close without the relevant record and be stored as a CLEAN
        # baseline. record_any_device_boosted() already reads only SUCCESSFULLY-WRITTEN
        # and OBSERVED-HELD devices above baseline, so a failed write (absent from
        # effective_setpoints and never a held device) can never, on its own, mark
        # exposure — the authoritative flag is the correct and sufficient gate.
        _bd = getattr(snapshot, "boost_dispatch", None)
        _boost_exposed = record_any_device_boosted(_bd)
        # F-D (live-record episode ownership): if THIS cycle's dispatch record is
        # unreliable (corrupt persisted record or a non-finite live setpoint/offset),
        # latch that onto the currently-open outcome episode. At a decision transition
        # (target jump / PREHEAT->NORMAL) the unreliable record is keyed under the NEW
        # decision_id while the previous episode is still open and closes under the OLD
        # id — so the close-time per-record check would miss it. Latching per-cycle on the
        # active episode (exactly like boost_exposed) attributes the unreliable evidence to
        # the episode whose trajectory actually spanned that cycle, so it fails closed.
        _evidence_unreliable = bool(getattr(_bd, "persistence_unreliable", False))
        # R1/F1: the realized boost offset for this cycle (None when no boost intended),
        # latched EPISODE-scoped by the OutcomeEpisodeBuilder so a mixed realized offset is
        # detected across the whole open episode — even when it spans multiple decision ids
        # (PREHEAT->NORMAL) and the decision-keyed context tracker alone would miss it.
        _boost_realized = _tracked_realized_offset(_bd)

        _fast_temp = _usable_indoor(snapshot.fast_indoor_temp)
        binp = BuilderInput(
            ts=datetime.fromisoformat(snapshot.ts), regime=regime, indoor_temp=temp,
            fast_indoor_temp=_fast_temp,
            target=snapshot.target_c, trv_setpoint=snapshot.trv_setpoint_c,
            window_open=snapshot.window_open, heating_failure=snapshot.heating_failure,
            outdoor_temp=snapshot.outdoor_temp,
            outdoor_source=getattr(snapshot, "outdoor_source", None),
            indoor_temp_quality=snapshot.indoor_temp_quality, decision_start=decision_start,
            drive_end_setpoint_c=_drive_end_sp, boost_exposed=_boost_exposed,
            evidence_unreliable=_evidence_unreliable,
            boost_realized_offset_c=_boost_realized)

        # Call each builder exactly once per step, then fan out the result to every
        # model that shares the builder key.  Without this, two models that share a
        # builder (e.g. heat_rate and onset_delay both use "heating") would cause the
        # second model's call to hit the per-step dedup guard and receive NO_CHANGE
        # instead of the closed episode — silently dropping updates.
        builder_results: dict[str, "BuilderResult"] = {}
        for _bkey in dict.fromkeys(bk for _, bk in _BUILDER_MODEL):
            try:
                builder_results[_bkey] = self._builders[_bkey].process(binp)
            except Exception:
                pass

        # Diagnostics-only: tally this step's builder actions. Reads the results
        # just produced; never alters them.
        for _bkey, _res in builder_results.items():
            _lc = self._builder_lifecycle.get(_bkey)
            if _lc is None or _res is None:
                continue
            _act = getattr(_res, "action", None)
            if _act is BuilderAction.OPENED:
                _lc["opened"] += 1
            elif _act is BuilderAction.CLOSED:
                _lc["completed"] += 1
            elif _act is BuilderAction.ABORTED:
                _lc["interrupted"] += 1
            elif _act is BuilderAction.DISCARDED:
                _lc["rejected"] += 1

        completed: list[CompletedEpisode] = []
        for model_name, builder_key in _BUILDER_MODEL:
            res = builder_results.get(builder_key)
            if res is None:
                continue
            if res.action is BuilderAction.CLOSED and res.episode is not None:
                did = getattr(res.episode, "decision_id", None)
                completed.append(CompletedEpisode(
                    model_name=model_name, episode=res.episode, decision_id=did,
                    outdoor_evidence=getattr(res, "outdoor_evidence", None)))

        prev = self._previous_regime
        self._previous_regime = regime.regime.value
        from ..contracts import Regime as _R
        return PipelineCycleResult(
            regime=regime.regime.value, previous_regime=prev, completed=tuple(completed),
            feature_valid_points=valid, deduplicated=False,
            disturbed=regime.regime is _R.DISTURBED)

    def open_outcome_decision_id(self) -> Optional[str]:
        """F4: the decision_id the currently-open OutcomeEpisode will close under, or
        None when no outcome episode is open. Used to prune pending boost contexts /
        dispatch records whose episode can no longer consume them, without deleting the
        open episode's own pending entries."""
        b = self._builders.get("outcome")
        try:
            if b is not None and getattr(b, "_active", False):
                return b._extra.get("decision_id")
        except Exception:
            return None
        return None

    def outcome_offset_range(self) -> tuple:
        """F3: the episode-scoped realized-offset (min, max) the open OutcomeEpisode has
        latched, for restore-time corruption validation. (None, None) when no episode is
        open. Reads the raw (possibly corrupt) persisted values — the caller validates."""
        b = self._builders.get("outcome")
        try:
            if b is not None and getattr(b, "_active", False):
                return b._extra.get("boost_off_min"), b._extra.get("boost_off_max")
        except Exception:
            pass
        return None, None

    def mark_outcome_unreliable(self) -> bool:
        """F3: latch the episode-scoped evidence_unreliable poison on the OPEN OutcomeEpisode
        (the existing F-D fail-closed mechanism). Returns True iff an open episode was
        poisoned. The flag persists in builder _extra and is cleared only at the next
        episode boundary (_reset_episode), so a later valid cycle cannot un-poison it."""
        b = self._builders.get("outcome")
        try:
            if b is not None and getattr(b, "_active", False):
                b._extra["evidence_unreliable"] = True
                return True
        except Exception:
            pass
        return False

    def builder_lifecycle_summary(self) -> dict:
        """Read-only copy of the per-builder lifecycle tallies (diagnostics).

        Session-scoped counts; they are NOT persisted and reset on restart.
        Keys: opened/completed/interrupted/rejected per builder
        (heating/cooling/afterheat/outcome)."""
        return {k: dict(v) for k, v in self._builder_lifecycle.items()}

    # -- state ----------------------------------------------------------

    def serialize(self) -> dict:
        return {
            "zone_id": self._zone, "t0_iso": self._t0_iso,
            "trajectory": [[o, v] for o, v in self._traj],
            "processed_ts": list(self._processed_ts[-self._cap:]),
            "open_decision_id": self._open_decision_id,
            "previous_regime": self._previous_regime,
            "prev_demand_raw": self._prev_demand_raw,
            "prev_hvac": self._prev_hvac,
            "prev_trv_setpoint": self._prev_trv_setpoint,
            "last_heating_setpoint": self._last_heating_setpoint,
            "drive_end_ts": self._drive_end_ts.isoformat() if self._drive_end_ts is not None else None,
            "settle_until": self._settle_until.isoformat() if self._settle_until is not None else None,
            "last_valid_ts": self._last_valid_ts.isoformat() if self._last_valid_ts is not None else None,
            "builders": {k: b.snapshot_state() for k, b in self._builders.items()},
        }

    def restore(self, data: Any) -> tuple[str, ...]:
        errors: list[str] = []
        if not isinstance(data, dict):
            return ("pipeline:invalid",)
        self._t0_iso = data.get("t0_iso")
        self._traj = [(int(o), v) for o, v in data.get("trajectory", [])]
        self._processed_ts = list(data.get("processed_ts", []))
        self._open_decision_id = data.get("open_decision_id")
        self._previous_regime = data.get("previous_regime")
        self._prev_demand_raw = data.get("prev_demand_raw")
        self._prev_hvac = data.get("prev_hvac")
        self._prev_trv_setpoint = data.get("prev_trv_setpoint")
        self._last_heating_setpoint = data.get("last_heating_setpoint")
        _det = data.get("drive_end_ts")
        self._drive_end_ts = datetime.fromisoformat(_det) if _det is not None else None
        self._last_valid_ts = _optional_ts(data.get("last_valid_ts"))  # absent in older snapshots
        self._settle_until = _optional_ts(data.get("settle_until"))
        for k, b in self._builders.items():
            bs = data.get("builders", {}).get(k)
            if bs is None:
                continue
            try:
                b.restore_state(bs)
            except Exception as err:  # corrupt builder segment -> reinit that builder
                errors.append(f"builder:{k}:{type(err).__name__}")
        return tuple(errors)
