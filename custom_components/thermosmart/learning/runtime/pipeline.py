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
from ..regime import DisturbanceCode, RegimeInput, RegimeResult, ThermalRegimeClassifier
from .capture import CapturedSnapshot


@dataclass(frozen=True)
class CompletedEpisode:
    model_name: str
    episode: Any
    decision_id: Optional[str] = None
    # Optional outdoor-temperature evidence sidecar (OutdoorEvidence) for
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
# (matches the classifier's max_seconds_since_drive_end == 1800.0).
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
# Name of that pause in the disturbance tallies (the classifier does not see these cycles).
SENSOR_SETTLING = "sensor_settling"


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
        # Diagnostics-only disturbance tallies (session-scoped, NOT serialized): how often
        # and how long each disturbance reason blocked learning, and for an implausible
        # jump the time gap and temperature step of the steepest point pair. Pure
        # accounting: never influences classification or model updates.
        self._disturbances: dict[str, dict] = {}
        self._disturbance_since: dict[str, datetime] = {}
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
        # heating run. The overshoot cap reduces trv_setpoint to the target several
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
                try:
                    self._tally_disturbances(self._settling_reasons(snapshot), _now)
                except Exception:
                    pass  # diagnostics must never affect the pipeline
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
        # the cap reduces the dispatched setpoint to the target before demand ends,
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
        try:
            self._tally_disturbances(regime.disturbance_reasons, _now)
        except Exception:
            pass  # diagnostics must never affect the pipeline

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

        _fast_temp = _usable_indoor(snapshot.fast_indoor_temp)
        binp = BuilderInput(
            ts=datetime.fromisoformat(snapshot.ts), regime=regime, indoor_temp=temp,
            fast_indoor_temp=_fast_temp,
            target=snapshot.target_c, trv_setpoint=snapshot.trv_setpoint_c,
            window_open=snapshot.window_open, heating_failure=snapshot.heating_failure,
            outdoor_temp=snapshot.outdoor_temp,
            outdoor_source=getattr(snapshot, "outdoor_source", None),
            indoor_temp_quality=snapshot.indoor_temp_quality, decision_start=decision_start,
            drive_end_setpoint_c=_drive_end_sp)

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

    def builder_lifecycle_summary(self) -> dict:
        """Read-only copy of the per-builder lifecycle tallies (diagnostics).

        Session-scoped counts; they are NOT persisted and reset on restart.
        Keys: opened/completed/interrupted/rejected per builder
        (heating/cooling/afterheat/outcome)."""
        return {k: dict(v) for k, v in self._builder_lifecycle.items()}

    def _steepest_pair(self) -> Optional[tuple[float, float]]:
        """(seconds, °C) of the consecutive usable point pair with the largest rate, rated like
        the plausibility check (same minimum interval)."""
        from ..features import FeatureParameters
        min_ms = FeatureParameters().plausibility_min_interval_s * 1000.0
        pts = [(p.offset_ms, p.value) for p in self._trajectory().points if p.value is not None]
        best = None
        for (o1, v1), (o2, v2) in zip(pts, pts[1:]):
            if o2 <= o1:
                continue
            rate = abs(v2 - v1) / max(o2 - o1, min_ms)
            if best is None or rate > best[0]:
                best = (rate, (o2 - o1) / 1000.0, v2 - v1)
        return None if best is None else (round(best[1], 1), round(best[2], 2))

    @staticmethod
    def _settling_reasons(snapshot: CapturedSnapshot) -> tuple[str, ...]:
        """Why learning is paused in a cycle after the room signal was re-initialised.

        An open window or a heating failure goes on in this time, so its run is not split."""
        reasons = [SENSOR_SETTLING]
        if snapshot.window_open is True:
            reasons.append(DisturbanceCode.WINDOW_OPEN.value)
        if snapshot.heating_failure:
            reasons.append(DisturbanceCode.HEATING_FAILURE.value)
        return tuple(reasons)

    def _tally_disturbances(self, reasons: tuple[str, ...], now: datetime) -> None:
        active = set(reasons)
        for reason in active:
            d = self._disturbances.setdefault(reason, {
                "cycles": 0, "spells": 0, "last_spell_start": None,
                "last_spell_s": 0.0, "longest_spell_s": 0.0,
                "trigger_gap_s": None, "trigger_step_c": None,
            })
            d["cycles"] += 1
            start = self._disturbance_since.get(reason)
            if start is None:
                start = self._disturbance_since[reason] = now
                d["spells"] += 1
                d["last_spell_start"] = now.isoformat()
                if reason == "implausible_jump":
                    pair = self._steepest_pair()
                    if pair is not None:
                        d["trigger_gap_s"], d["trigger_step_c"] = pair
            span = max(0.0, (now - start).total_seconds())
            d["last_spell_s"] = span
            d["longest_spell_s"] = max(d["longest_spell_s"], span)
        for reason in [r for r in self._disturbance_since if r not in active]:
            del self._disturbance_since[reason]

    def disturbance_summary(self) -> dict:
        """Read-only copy of the disturbance tallies (diagnostics, session-scoped).

        Per reason: ``cycles`` disturbed, ``spells`` (separate runs), start and length of the
        last run, the longest run (first to last disturbed cycle), and for
        ``implausible_jump`` the time gap and temperature step of the point pair that started it."""
        return {k: dict(v) for k, v in self._disturbances.items()}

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
