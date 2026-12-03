"""Home Assistant integration layer for the Learning runtime.

The ONLY glue between the live ThermoSmart coordinator and the Learning runtime.
It builds a typed ``RuntimeCycleInput`` from values the coordinator has
already computed, runs a prediction-only observation cycle behind a hard
guard, and stores diagnostics. This layer also exposes bounded
adaptive-control adjustments (e.g. boost/preheat suggestions); it never
dispatches a Home Assistant service call itself and never lets an exception
reach the heating path — the coordinator is the sole place that decides,
per cycle via ``ControlAdaptationMode`` (coordinator.py), whether an
adjustment is ignored, shadowed, or actually applied.

This module imports Home Assistant (it is the integration shell, not the
pure core); it is deliberately NOT exported from ``runtime/__init__`` so the
pure runtime stays importable without HA.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

from ...const import TPI_MAX_BOOST_CELSIUS
from ..clock import Clock
from ..contracts import DataQuality, Measurement
from ..confidence import ConfidencePurpose
from ..contracts import PredictionType
from .capture import ControllerDecisionInput, DecisionType, RuntimeCycleInput, ScheduleTarget
from .control import ControlContext, ControlFeature
from .ha_store import HomeAssistantStoreAdapter
from .lifecycle import (
    CoordinatorBridge,
    LearningRuntime,
    LearningRuntimeConfig,
    LearningRuntimeMode,
)

if TYPE_CHECKING:
    from ..models.boost_activation import BoostActivationReadiness

_LOGGER = logging.getLogger(__name__)
_ERROR_LOG_THROTTLE = 50  # log at most 1 of every N identical errors

# ── Adaptive Boost Control Resolver ──────────────────────────────────────────
ADAPTIVE_BOOST_RESOLVER_VERSION = 1


class BoostBlockReason(StrEnum):
    """Typed enum for boost gate blocking and lifecycle release reasons.

    Every outer-gate and dispatch-failure reason is a typed constant so control code
    never depends on raw string literals.  Lifecycle-internal reasons (window_open,
    heating_failure, etc.) are owned by adjust_recommendation_safe() and remain as-is.
    StrEnum: instances are both str and enum — serialization and direct string comparison
    both work without explicit .value access.
    """
    LEARNING_MODE_OFF = "learning_mode_off"
    ACTIVE_CONTROL_OFF = "active_control_off"
    MIXED_CONTROL_TYPES = "mixed_control_types_unsupported"
    ADAPTIVE_SETPOINT = "adaptive_setpoint_active"
    DEVICE_UNAVAILABLE = "device_unavailable"
    FAILED_DISPATCH = "failed_dispatch"
    PARTIAL_DISPATCH = "partial_dispatch"
    READINESS_UNAVAILABLE = "readiness_unavailable"
    RESTORE_PENDING = "restore_pending"


@dataclass(frozen=True)
class AdaptiveBoostControlResult:
    """Typed output of the central adaptive boost resolver for one coordinator cycle.

    Field semantics:
      ``approved_boost_offset_c``  — 0.0 when any gate blocks; never None.
      ``applied_boost_offset_c``   — None when inner gates passed and the boost was written
                                     to trv_setpoint (pre-dispatch; not yet confirmed by
                                     service call); 0.0 when any gate blocked it (definitely
                                     not applied).  Post-dispatch truth lives in LiveDecisionRecord.
    """
    requested_boost_offset_c: Optional[float]   # raw Learning proposal (None = no prediction)
    approved_boost_offset_c: float              # 0.0 when any gate blocks; never None
    applied_boost_offset_c: Optional[float]     # None = pre-dispatch; 0.0 = blocked
    boost_allowed: bool                         # True only when all outer gates pass
    selected_scope: Optional[str]               # bucket | general | general_fallback | prior
    eligibility_reason: str                     # BoostEligibilityReason or gate reason
    blocking_reason: Optional[str]              # first gate that blocked this cycle
    release_reason: Optional[str]               # lifecycle release reason, if triggered
    clamp_applied: bool                         # True when step/device clamp modified offset
    source_decision_id: Optional[str]           # Learning decision_id that produced the boost
    # Trace fields — cycle-bound, never persisted
    authorization_source: Optional[str] = None  # "bootstrap_activation" when authorized_override
    bypassed_gates: tuple = ()                  # confidence gates bypassed by authorized_override
    component_version: int = ADAPTIVE_BOOST_RESOLVER_VERSION


def _zone_segment(zone_id: str) -> str:
    """Non-identifying, stable token for the store key (never an entity name).

    Delegates to the single consolidated implementation in
    ``learning/storage/naming.py`` (``naming.zone_segment()``) — same
    algorithm, same output; kept as a thin wrapper here so existing call
    sites in this module are unaffected.
    """
    from ..storage.naming import zone_segment
    return zone_segment(zone_id)


def _is_celsius_unit(unit: str) -> bool:
    """Return True when the unit string represents Celsius temperature.

    Accepts only forms actually produced by Learning model contracts:
      "C"       — AfterheatModel, HeatRate, HeatLoss (short form)
      "celsius" — ForecastModel, BoostOutcome (long form)

    Rejects "K", "%", "min", empty string, or any unknown unit.
    Never performs Kelvin conversion; missing unit → conservative False.
    """
    return unit in ("C", "celsius")


def _decision_type(recommendation: Mapping[str, Any]) -> DecisionType:
    try:
        if recommendation.get("preheat_minutes", 0) and recommendation.get("preheat_minutes", 0) > 0:
            return DecisionType.PREHEAT
        # D4: the authoritative "controller applied a Boost this cycle" signal is
        # ``learning_boost_adjusted`` (set by the coordinator when the Boost policy
        # AND lifecycle approved the offset — the same flag the coordinator uses to
        # gate post-dispatch applied-offset computation and support-event tracking).
        # The former ``recommendation["boost_active"]`` key never existed, so this
        # branch was dead and every Boost cycle was misclassified as NORMAL.
        # A rejected Boost leaves the flag False (→ NORMAL/PREHEAT); the actual
        # dispatch success/failure is carried separately and authoritatively by the
        # LiveDecisionRecord's boost_dispatch, which gates outcome formation.
        if recommendation.get("learning_boost_adjusted"):
            return DecisionType.BOOST
        if recommendation.get("window_open") or recommendation.get("is_summer"):
            return DecisionType.IDLE
        return DecisionType.NORMAL
    except Exception:
        return DecisionType.UNKNOWN


def _boost_dispatch_from_live_record(live_record: Any) -> Optional[Any]:
    """B2b-1: map the authoritative LiveDecisionRecord -> BoostDispatchRecord.

    This is the single source of truth for what boost was actually written. Returns
    None when no record is available (runtime then uses the marked legacy fallback).
    """
    if live_record is None:
        return None
    try:
        from .capture import BoostDispatchRecord
        did = getattr(live_record, "decision_id", None)
        if not did:
            return None
        # B2b-3c: device control type from the post-dispatch path ("setpoint"/"direct_valve").
        dpath = getattr(live_record, "dispatch_path", None)
        device_type = dpath if dpath in ("setpoint", "direct_valve") else "setpoint"
        # F-D: fail closed on a non-finite live setpoint/offset (sensor or compute glitch,
        # e.g. NaN/inf). Such a value must never drive adaptive Boost learning or certify a
        # clean baseline, so the record is marked unreliable (same fail-closed path as a
        # corrupt persisted record). The values are left intact for diagnostics; the marker
        # alone forces rejection at episode close and in the EvidenceMaterializer.
        _eff_sps = tuple(getattr(live_record, "dispatch_effective_setpoints", ()) or ())
        _held_sps = tuple(getattr(live_record, "dispatch_held_effective_setpoints", ()) or ())
        _eff_off = getattr(live_record, "dispatch_effective_boost_offset_c", None)

        def _nonfinite(x) -> bool:
            try:
                return isinstance(x, bool) or not math.isfinite(float(x))
            except (TypeError, ValueError):
                return True

        _live_unreliable = (any(_nonfinite(s) for s in _eff_sps)
                            or any(_nonfinite(s) for s in _held_sps)
                            or (_eff_off is not None and _nonfinite(_eff_off)))
        return BoostDispatchRecord(
            decision_id=did,
            boost_candidate_c=getattr(live_record, "boost_candidate_c", None),
            # explicit identity: an authoritative 0.0 must NOT become None.
            boost_applied_c=getattr(live_record, "boost_applied_c", None),
            baseline_setpoint_c=getattr(live_record, "baseline_setpoint_c", None),
            final_setpoint_c=getattr(live_record, "final_setpoint_c", None),
            effective_setpoint_min_c=getattr(live_record, "dispatch_effective_setpoint_min_c", None),
            effective_setpoint_max_c=getattr(live_record, "dispatch_effective_setpoint_max_c", None),
            dispatch_status=getattr(live_record, "dispatch_status", "not_attempted"),
            outcome_eligible=bool(getattr(live_record, "outcome_eligible", False)),
            outcome_reliability=getattr(live_record, "outcome_reliability", "none"),
            boost_evaluation_status=getattr(live_record, "boost_evaluation_status", "unknown"),
            device_control_type=device_type,
            effective_setpoints=_eff_sps,
            targets_total=int(getattr(live_record, "dispatch_targets_total", 0) or 0),
            targets_failed=int(getattr(live_record, "dispatch_targets_failed", 0) or 0),
            # F1: the authoritative POST-dispatch effective offset for adaptive learning,
            # and the held devices' observed setpoints for multi-TRV ambiguity.
            effective_offset_c=_eff_off,
            held_effective_setpoints=_held_sps,
            # N1: authoritative dispatch-supported exposure, independent of the min.
            any_device_boosted=bool(
                getattr(live_record, "dispatch_any_device_boosted", False)),
            # F-D: non-finite live setpoint/offset -> fail closed.
            persistence_unreliable=_live_unreliable)
    except Exception:
        return None


def build_runtime_cycle_input(zone_id: str, recommendation: Mapping[str, Any], *,
                              weather: Optional[Mapping[str, Any]] = None,
                              schedule_comfort_time_utc: Optional[str] = None,
                              schedule_comfort_temperature_c: Optional[float] = None,
                              ts_iso: Optional[str] = None,
                              heating_failure: bool = False,
                              live_record: Any = None) -> RuntimeCycleInput:
    """Materialise a typed cycle input from already-computed coordinator values.

    Defensive: only reads present values, never invents a temperature, keeps 0.0,
    and uses Measurement/None for missing data. Pure given its inputs.
    """
    rec = recommendation or {}
    if ts_iso is None:
        raise ValueError(
            "build_runtime_cycle_input: ts_iso is required — "
            "pass self._utcnow_iso() from the LearningShadowController."
        )
    ts = ts_iso
    target = rec.get("effective_target")
    if target is None:
        target = rec.get("adjusted_target")
    setpoint = rec.get("trv_setpoint")
    current = rec.get("current_temp")
    # PBH3: when room sensors are configured but none is trusted this cycle, current_temp is
    # the TRV's own fallback - not a room observation (quality UNAVAILABLE keeps it out of
    # every episode builder, which only accept OK/STALE).
    _room_q = DataQuality.UNAVAILABLE if rec.get("room_reference_degraded") else DataQuality.OK
    indoor = Measurement(current, _room_q) if current is not None else None
    # Afterheat defect B: carry the validated FAST room signal alongside the EMA
    # ``indoor`` (the EMA observation is unchanged). Consumed narrowly by the
    # Afterheat builder/model; no other Learning consumer reads it.
    _fast = rec.get("fast_room_temp")
    fast_indoor = Measurement(_fast, _room_q) if _fast is not None else None

    demand = None
    # H1-P1 (truthful observation): controller_demand is the ACTUAL dispatched
    # control decision — the fast-based TPI duty on the setpoint path, the EMA-based
    # duty on the direct-valve path (both carried by tpi_duty_cycle). A counterfactual
    # EMA-derived demand was tried and removed: it is not the decision the controller
    # made, and it corrupted drive-end detection (pipeline.py keys the afterheat window
    # on the real controller_demand True→False transition), causing false
    # active-heating after a corrective reduction, false no-demand during renewed
    # heating, and lost afterheat evidence. Near target the fast duty is small-positive
    # ("maintaining"), so target maintenance is correctly NOT classified as afterheat;
    # only a genuine overshoot (duty 0) opens the afterheat window.
    duty = rec.get("tpi_duty_cycle")
    if duty is not None:
        demand = duty > 0.0
    elif setpoint is not None and current is not None:
        demand = setpoint > current + 0.3

    boost_offset = None
    if setpoint is not None and target is not None and setpoint > target:
        boost_offset = min(setpoint - target, TPI_MAX_BOOST_CELSIUS)

    outdoor = None
    outdoor_source = None
    outdoor_last_updated = None
    if weather:
        ot = weather.get("outdoor_temp") or weather.get("temperature")
        if ot is not None:
            outdoor = Measurement(ot, DataQuality.OK)
            # D2-A: carry an opaque outdoor-temp source identity for outdoor-evidence
            # source-change detection. Observational only; never changes the Measurement
            # (quality stays OK) or any control/regime path. Absent -> None (unknown).
            _src = weather.get("temperature_source")
            outdoor_source = _src if isinstance(_src, str) and _src else None
            # D2-C1a: carry the HA state timestamp of that source for freshness
            # OBSERVABILITY only. Never a verified measurement time; quality stays OK
            # and no control/regime path reads it. Absent -> None (unknown freshness).
            _lu = weather.get("temperature_last_updated")
            outdoor_last_updated = _lu if isinstance(_lu, str) and _lu else None

    decision_type = _decision_type(rec)
    # Read hvac_action from recommendation (set by coordinator from TRV entity attributes).
    # Enables ACTIVE_HEATING classification without relying solely on temperature slope,
    # which can fall below the detection threshold in high-loss or slow-response rooms.
    hvac_action = rec.get("_hvac_action")
    return RuntimeCycleInput(
        zone_id=zone_id, ts=ts, target_c=target, trv_setpoint_c=setpoint, indoor_temp=indoor,
        fast_indoor_temp=fast_indoor,
        indoor_discontinuity=bool(rec.get("room_signal_discontinuity")),
        schedule=ScheduleTarget(comfort_time_utc=schedule_comfort_time_utc,
                                comfort_temperature_c=schedule_comfort_temperature_c)
        if schedule_comfort_time_utc and schedule_comfort_temperature_c is not None else None,
        mode=rec.get("mode"), controller_demand=demand,
        controller_decision=ControllerDecisionInput(
            decision_type=decision_type, target_c=target, trv_setpoint_c=setpoint,
            boost_offset_c=boost_offset,
            # D4: authoritative applied-boost signal (see _decision_type); the old
            # rec["boost_active"] key never existed, so this was always False.
            boost_active=bool(rec.get("learning_boost_adjusted")),
            preheat_active=bool(rec.get("preheat_minutes", 0)),
            mode=rec.get("mode")),
        window_open=rec.get("window_open"), heating_failure=heating_failure,
        outdoor_temp=outdoor, outdoor_source=outdoor_source,
        outdoor_last_updated=outdoor_last_updated,
        forecast_high=rec.get("forecast_high"),
        device_states=dict(rec.get("device_states") or {}),   # B2b-4e live availability
        hvac_action=hvac_action,
        boost_dispatch=_boost_dispatch_from_live_record(live_record))


class LearningShadowController:
    """Home Assistant bridge for Learning observation and adaptive-control
    suggestions, for one config entry / zone.

    Owns the prediction-only runtime and exposes safe, bounded adjustment
    helpers (e.g. boost/preheat suggestions). It does not dispatch a Home
    Assistant service call directly — the coordinator gates and applies any
    adjustment according to the effective adaptation mode
    (``ControlAdaptationMode`` in coordinator.py).

    Every public method is guarded: a learning/store/model failure is counted and
    logged (throttled), never raised. A failure here never breaks the
    deterministic TPI control path the coordinator falls back to.
    """

    def __init__(self, hass: Any, zone_id: str, *, store: Any = None,
                 mode: LearningRuntimeMode = LearningRuntimeMode.SHADOW,
                 clock: Optional[Clock] = None) -> None:
        self._zone = zone_id
        self._enabled = True
        self._errors = 0
        self._error_signatures: dict[str, int] = {}
        self._last_result = None
        # D2-C1b: session-scoped, per-zone conditioned-Preheat activation state.
        # ``_cp_band``/``_cp_band_first_ts`` are the band-stability hysteresis tracker
        # (gate 7); ``_last_conditioned_preheat`` holds additive activation diagnostics.
        # NEVER persisted — a restart starts empty, so conditioned Preheat falls back to
        # the general rate until band stability is re-established (see
        # read_conditioned_preheat_diag / _conditioned_preheat_minutes).
        self._cp_band: Optional[int] = None
        self._cp_band_first_ts: Optional[str] = None
        # N3: timestamp of the LAST qualifying observation in the current streak. A new
        # qualifying observation that follows the previous one by more than
        # _CP_MAX_OBS_GAP_S (a no-read gap) breaks continuity and restarts the timer, so a
        # single stale observation can't satisfy the 300 s rule after hours of no reads.
        self._cp_band_last_ts: Optional[str] = None
        # Initial snapshot uses the SAME full-key template as every later snapshot, so the
        # unavailable representation is consistent from the very first read (status
        # "inactive", available False, all decision fields None).
        self._last_conditioned_preheat: dict = dict(
            self._cp_diag_template(), status="inactive")
        # Clock injection: explicit clock required — no hidden wall-clock fallback.
        if clock is None:
            raise ValueError(
                "LearningShadowController requires an explicit Clock — "
                "pass coordinator._clock or a FakeClock for tests."
            )
        _clk: Clock = clock
        self._utcnow_iso: Callable[[], str] = lambda: _clk.now_utc().isoformat()
        adapter = store
        if adapter is None:
            try:
                adapter = HomeAssistantStoreAdapter(hass, _zone_segment(zone_id))
            except Exception:  # store construction must never break setup
                adapter = None
        self._runtime = LearningRuntime(
            LearningRuntimeConfig(mode=mode), store=adapter, clock=self._utcnow_iso,
            # Synchronous, memory-only episode hand-off (see
            # record_completed_episode_safe()) — bound now, but only ever
            # invoked later during observe_safe(), by which point every
            # attribute it touches (_episode_history etc.) already exists.
            episode_sink=self.record_completed_episode_safe)
        self._last_trace: Optional[dict] = None
        # Episode capture storage — store-access facade.
        # Construction itself performs zero storage I/O: it only holds a
        # StoreFactory reference plus the canonical episode-type
        # registry. The returned handles ARE actively saved/loaded below
        # (episodes_store(), support_critical_events_store(), research_daily_store()).
        self._capture_stores = None
        try:
            from ..storage.capture_stores import LearningCaptureStores
            from ..storage.stores import HomeAssistantStoreFactory as _HAStoreFactory
            self._capture_stores = LearningCaptureStores(
                _HAStoreFactory(hass), zone_id,
            )
        except Exception:
            pass  # non-fatal: capture storage foundation stays unavailable
        # Storage-Metadata index (Commit B) — per-zone record of when each
        # store was last written and why, for Support/Research export. Best-
        # effort only: a construction failure here must never affect any of
        # the real data stores above.
        self._storage_metadata_store = None
        try:
            from ..storage.stores import HomeAssistantStoreFactory, StorageMetadataStore
            self._storage_metadata_store = StorageMetadataStore(
                HomeAssistantStoreFactory(hass), zone_id,
            )
        except Exception:
            pass  # non-fatal: storage-metadata bookkeeping stays unavailable
        # Episode history — in-memory with persistent backing store, reached via the
        # LearningCaptureStores facade above (EpisodesStore). Live-wired: the append
        # hook is record_completed_episode_safe() below, bound as LearningRuntime's
        # episode_sink and invoked from run_cycle()'s completed-episode loop.
        self._episode_history: dict = {}  # episode_id -> flat serialized episode entry
        self._episode_save_needed: bool = False
        self._episode_last_error: Optional[str] = None
        # PBH1 (L2, related store): a FAILED READ of this store blocks its saves for the
        # session, so a later append does not overwrite the original with a near-empty
        # buffer. A confirmed-missing (None) or a malformed-entry-skip load does NOT block.
        self._episode_store_blocked: bool = False
        # Support Critical Events — in-memory with persistent backing store, reached
        # via the same LearningCaptureStores facade (SupportCriticalEventStore).
        # Storage/setup landmark events (store loaded/empty/load-failed,
        # save-failed/save-recovered) are recorded from within the load/save
        # methods themselves. A coordinator-path producer also exists:
        # coordinator.py's _maybe_record_support_hold_events() calls
        # record_support_critical_event_safe() below every cycle.
        self._support_critical_events: dict = {}  # event_id -> flat serialized support event entry
        self._support_critical_events_save_needed: bool = False
        # PBH1 (L2, related store): read-failure save block (see episode store above).
        self._support_events_store_blocked: bool = False
        # First time this dirty streak began (ISO ts); gates the debounce in
        # _async_save_support_critical_events_safe() so a bare setup-time
        # landmark doesn't immediately hit real storage. Cleared on save.
        self._support_critical_events_first_dirty_ts: Optional[str] = None
        self._support_critical_events_last_error: Optional[str] = None
        # Tracks whether a storage_save_failed landmark has already been recorded
        # for the CURRENT failure streak — prevents re-recording one every
        # periodic save attempt while the underlying problem persists, and gates
        # the single storage_save_recovered landmark on the next success.
        self._support_critical_events_save_failure_notified: bool = False
        # Research Daily Buckets — in-memory with persistent backing store, reached
        # via the same LearningCaptureStores facade (ResearchDailyStore). No
        # runtime/coordinator aggregation hook exists — nothing in
        # run_cycle()/coordinator calls record_research_daily_observation_safe()
        # or record_support_critical_event_safe() directly. As of this step,
        # record_support_critical_event_safe() itself aggregates a genuinely
        # newly-appended Support Critical Event into the matching day's bucket
        # (see _maybe_aggregate_research_daily_from_support_event()) — pure
        # observation of an already-produced event, still no new producer and
        # still no runtime/control path involved.
        self._research_daily_buckets: dict = {}  # bucket_date -> flat serialized bucket entry
        self._research_daily_save_needed: bool = False
        # PBH1 (L2, related store): read-failure save block (see episode store above).
        self._research_store_blocked: bool = False
        # First time this dirty streak began (ISO ts); gates the debounce in
        # _async_save_research_daily_safe() — same rationale as the support
        # critical events counterpart above. Cleared on save.
        self._research_daily_first_dirty_ts: Optional[str] = None
        self._research_daily_last_error: Optional[str] = None
        # Cache: schedule target time from last observe_safe call (one cycle lag is acceptable
        # for deescalation checks — TPI sufficiency uses this to compute remaining_time_to_target).
        self._last_comfort_time_utc: Optional[str] = None
        # PBH4 L7: last freshness-gate verdict per model key (diagnostics only).
        self._freshness_gate: dict = {}
        # Models whose confidence gate is currently open (see _confidence_gate).
        self._confidence_open: set = set()
        # Context snapshot at boost-apply time: compared each cycle to detect schedule transitions.
        # A change in comfort_time (same target, new period) triggers a hard schedule_change release.
        self._boost_applied_comfort_time_utc: Optional[str] = None
        # Note: _boost_authorized_this_cycle mutable flag removed in favour of direct
        # authorized_override parameter on adjust_recommendation_safe() (structural refactor).

    @property
    def runtime(self) -> LearningRuntime:
        return self._runtime

    @property
    def errors(self) -> int:
        return self._errors

    @property
    def capture_stores(self):
        """Return the LearningCaptureStores wiring foundation, or None.

        Write-nothing accessor object — see capture_stores.py. Present so a
        future capture/persist step has one clear, already-tested attachment
        point; nothing in this class calls it yet.
        """
        return self._capture_stores

    async def async_setup(self) -> bool:
        try:
            setup_ok = await self._runtime.async_setup()
        except Exception as err:  # learning setup failure must not fail the entry
            self._record_error("setup", err)
            self._enabled = False
            return False
        # Load persisted episode history (non-fatal; no runtime writer yet)
        await self._async_load_episode_history_safe()
        # Load persisted support critical events (non-fatal; no runtime writer yet)
        await self._async_load_support_critical_events_safe()
        # Load persisted research daily buckets (non-fatal)
        await self._async_load_research_daily_safe()
        return setup_ok

    def note_schedule_event_safe(self, comfort_time_utc: Optional[str]) -> None:
        """PBH4 F2: record THIS cycle's upcoming-comfort-event identity (UTC ISO, or None
        inside comfort / schedule disabled) BEFORE the boost authority runs.

        Previously the identity was only cached by ``observe_safe`` AFTER the boost decision,
        so a boost applied in cycle N recorded cycle N-1's identity as its context and the
        next cycle read the (correct) identity as a "schedule change". Never raises."""
        try:
            self._last_comfort_time_utc = comfort_time_utc
        except Exception:
            pass

    def _schedule_context_changed(self) -> bool:
        """True when the schedule event a boost was applied under no longer applies.

        * identical identity (or none on both sides): unchanged
        * identity replaced by a different one (schedule edit / timezone change / a
          different event): changed
        * identity disappeared: a normally REACHED event (``now >= applied identity``) is
          the boundary of the comfort window, not a change — the context is adopted and the
          boost keeps its own target/overshoot/timeout releases. A vanished event that was
          NOT reached (schedule edited/disabled) is a change.
        """
        applied = self._boost_applied_comfort_time_utc
        last = self._last_comfort_time_utc
        if applied == last:
            return False
        if applied is not None and last is None:
            try:
                from datetime import datetime
                ev = datetime.fromisoformat(applied.replace("Z", "+00:00"))
                now = datetime.fromisoformat(self._utcnow_iso().replace("Z", "+00:00"))
                if now >= ev:
                    self._boost_applied_comfort_time_utc = None
                    return False
            except Exception:
                pass
        return True

    def observe_safe(self, recommendation: Mapping[str, Any], *,
                     weather: Optional[Mapping[str, Any]] = None,
                     schedule_comfort_time_utc: Optional[str] = None,
                     schedule_comfort_temperature_c: Optional[float] = None,
                     heating_failure: bool = False,
                     live_record: Any = None) -> None:
        """Run one prediction-only observation cycle. Never raises; does not
        dispatch a Home Assistant service call.

        ``live_record`` is the authoritative post-dispatch ``LiveDecisionRecord``;
        when provided, the boost outcome context is bound to its real dispatch result
        (B2b-1) rather than the setpoint-target heuristic.
        """
        if not self._enabled:
            return
        # Cache comfort time for TPI-sufficiency check in next adjust_recommendation_safe call.
        self._last_comfort_time_utc = schedule_comfort_time_utc
        try:
            inp = build_runtime_cycle_input(
                self._zone, recommendation, weather=weather,
                schedule_comfort_time_utc=schedule_comfort_time_utc,
                schedule_comfort_temperature_c=schedule_comfort_temperature_c,
                heating_failure=heating_failure, live_record=live_record,
                ts_iso=self._utcnow_iso())
            self._last_result = CoordinatorBridge(self._runtime).process(inp)
        except Exception as err:
            self._record_error("cycle", err)

    def pause_safe(self) -> None:
        """D1: Learning is no longer effective (either switch off). Never raises.

        Everything in progress is discarded, because its continuation would span a period
        nobody observed: open episodes, the observation context, pending Boost attribution
        and the applied Boost. Trained models, their evidence and their persistence stay."""
        try:
            self._release_boost_lifecycle_safe(BoostBlockReason.LEARNING_MODE_OFF)
            self._boost_applied_comfort_time_utc = None
            self._confidence_open.clear()        # applied values have to qualify again
            self._cp_abort("general:learning_paused")
            self._runtime.discard_in_progress(self._zone, self._utcnow_iso())
        except Exception as err:
            self._record_error("pause", err)

    async def _async_load_episode_history_safe(self) -> None:
        """Load persisted episode history via LearningCaptureStores.episodes_store().

        Non-fatal on missing/corrupt store. Each stored entry is validated with
        deserialize_episode() (from episode_serialization.py) before being kept —
        a malformed or schema-mismatched entry is silently dropped, never crashes
        the load. No runtime writer populates this store yet in this step.
        """
        if self._capture_stores is None:
            return
        try:
            store = self._capture_stores.episodes_store()
        except Exception as err:
            self._episode_last_error = str(err)
            return
        # PBH1 (L2): isolate the READ so a read failure blocks this store's saves for the
        # session (preventing a later append from overwriting the original) — distinct from a
        # confirmed-missing (None) or a malformed-entry-skip load, neither of which blocks.
        try:
            raw = await store.load()
        except Exception as err:
            self._episode_last_error = str(err)
            self._episode_store_blocked = True
            return
        try:
            if raw is None:
                return
            raw_entries = raw.get("episodes") if isinstance(raw, Mapping) else None
            if not isinstance(raw_entries, Mapping):
                # Readable but not an episode store: keep the original untouched.
                self._episode_last_error = "invalid_structure"
                self._episode_store_blocked = True
                return
            from ..storage.episode_serialization import deserialize_episode
            rebuilt: dict = {}
            for eid, entry in raw_entries.items():
                if not isinstance(entry, Mapping):
                    continue  # malformed -> skip
                if deserialize_episode(entry) is None:
                    continue  # unknown type / schema mismatch / malformed -> skip
                rebuilt[eid] = dict(entry)
            self._episode_history = rebuilt
        except Exception as err:
            self._episode_last_error = str(err)

    @staticmethod
    def _save_confirmed(status: Any) -> bool:
        """A store save counts as done only when it completed (``None`` for plain test stores).

        Queued, deferred to the Home Assistant final write, unconfirmed and dropped saves
        leave the data dirty so the next opportunity retries.
        """
        return status is None or getattr(status, "value", None) == "completed"

    async def _async_save_episode_history_safe(self, *, flush: bool = False) -> None:
        """Persist episode history best-effort. Non-fatal on error.

        Dirty flag remains True when save fails, ensuring the next opportunity
        retries. Nothing in this step ever sets _episode_save_needed — this
        method exists so a future runtime append hook can rely on an
        already-tested save path via the existing periodic save trigger.
        """
        if self._capture_stores is None or not self._episode_save_needed:
            return
        if self._episode_store_blocked:
            # PBH1 (L2): a failed read preserves the original — never overwrite it with the
            # (near-empty) in-memory buffer this session.
            if self._episode_last_error != "invalid_structure":
                self._episode_last_error = "writes_blocked:load_failed"
            return
        try:
            from datetime import datetime
            from ..storage.stores import StorageWriteReason
            store = self._capture_stores.episodes_store()
            now_utc = datetime.fromisoformat(self._utcnow_iso())
            # Optimistic: an episode appended while the write runs sets the flag again.
            self._episode_save_needed = False
            status = await store.save(
                {"episodes": dict(self._episode_history)}, now_utc=now_utc, flush=flush)
            if not self._save_confirmed(status):
                self._episode_save_needed = True
                return
            await self._async_mark_storage_written_safe(
                "episodes", StorageWriteReason.EPISODE_CLOSED)
        except Exception as err:
            self._episode_save_needed = True
            self._episode_last_error = str(err)
            # dirty flag remains — will retry on next save opportunity

    def episode_history_snapshot(self) -> dict:
        """Return a shallow copy of the current in-memory episode history.

        Keys are episode_id strings; values are flat, versioned serialized
        episode entry dicts (see episode_serialization.py). Empty until a
        future runtime append hook and/or a successful store load populate it.
        Never raises.
        """
        try:
            return dict(self._episode_history)
        except Exception:
            return {}

    def episode_last_error(self) -> Optional[str]:
        """Return the last error message from episode history load/save, or None."""
        return self._episode_last_error

    def record_completed_episode_safe(self, episode: Any) -> None:
        """Synchronous, memory-only hand-off for one completed episode.

        Bound as LearningRuntime's ``episode_sink`` — called from
        ``run_cycle()``'s completed-episode loop. Never performs storage I/O
        itself: appends into the in-memory ``_episode_history`` via the pure
        ``append_completed_episode()`` (which also applies that episode
        type's own RetentionPolicy immediately, from
        ``self._capture_stores.episode_registry`` — no new/arbitrary
        retention numbers). ``_episode_save_needed`` is set only when an
        entry was actually appended and/or pruned — a duplicate
        ``episode_id`` alone does not mark it dirty. The next
        ``async_save_if_due()`` call flushes it; nothing here saves directly.

        Also observes (never influences) whether this was a genuinely new,
        completed OutcomeEpisode and, if so, records ONE Support Critical
        Event via ``_maybe_record_outcome_resolved_event()`` — see that
        method's own docstring.

        Never raises: a missing capture-store foundation, an unrecognised/
        malformed episode, or any internal failure is captured in
        ``_episode_last_error`` and swallowed — never propagated, never
        touches ``_enabled``.
        """
        if self._capture_stores is None:
            return
        try:
            from datetime import datetime
            from ..storage.episode_persistence import append_completed_episode
            now_utc = datetime.fromisoformat(self._utcnow_iso())
            result = append_completed_episode(
                {"episodes": self._episode_history},
                episode,
                episode_registry=self._capture_stores.episode_registry,
                now_utc=now_utc,
            )
            if result.appended_episode_ids or result.pruned_episode_ids:
                self._episode_history = result.updated_payload["episodes"]
                self._episode_save_needed = True
            self._maybe_record_outcome_resolved_event(episode, result)
        except Exception as err:
            self._episode_last_error = str(err)

    def _maybe_record_outcome_resolved_event(self, episode: Any, result: Any) -> None:
        """Record ONE outcome_resolved Support Critical Event when a
        completed OutcomeEpisode was genuinely newly appended this call —
        pure observation of the ALREADY-BUILT episode object handed to
        ``record_completed_episode_safe()`` (for outcome episodes this is
        the confounder-augmented ``bound_episode`` lifecycle.py's
        ``run_cycle()`` already constructs — see that module's own comments;
        never the raw episode). Never influences episode construction,
        outcome scoring, retention, or Learning Progress — read-only access
        to fields the ``OutcomeEpisode`` dataclass already carries.

        Not produced for non-outcome episode types (heating/afterheat/
        passive_cooling/window_cooling) — checked via ``isinstance``, not a
        new classification.

        Deduped by reusing the SAME episode_id-based dedup
        ``append_completed_episode()`` already performs: fires only when
        ``episode.episode_id`` is present in ``result.appended_episode_ids``
        (a genuinely new append this call) — a duplicate resubmission of the
        same completed outcome is a no-op here too, via already-tested
        infrastructure rather than a new dedup mechanism.
        ``episode.episode_id``/``episode.learning_zone_id``/
        ``episode.decision_id`` are used only for this internal membership
        check (or not at all) — never placed into the event itself.

        Never raises: any failure here is swallowed — a missing landmark is
        strictly less important than the episode persistence it decorates.
        """
        try:
            from ..episode_schemas import OutcomeEpisode
            if not isinstance(episode, OutcomeEpisode):
                return
            if episode.episode_id not in result.appended_episode_ids:
                return  # duplicate resubmission, or not newly appended this call

            from datetime import datetime
            from ..support_event_schemas import (
                SupportCriticalEvent, SupportEventSeverity, SupportEventType,
            )
            from ..storage.support_event_serialization import SUPPORT_EVENT_SCHEMA_VERSION

            confounder_count = len(episode.confounder_flags)
            details: dict = {
                "regime": episode.regime.value,
                "target_reached": episode.reason.value == "reached",
                "reason": episode.reason.value,
                "confounded": confounder_count > 0,
                "confounder_count": confounder_count,
            }
            try:
                delta = float(episode.end_temp) - float(episode.target)
                details["overshoot_c"] = round(max(0.0, delta), 2)
                details["undershoot_c"] = round(max(0.0, -delta), 2)
                details["comfort_error_c"] = round(abs(delta), 2)
            except (TypeError, ValueError):
                pass  # optional derived fields only; core details above remain valid

            now_utc = datetime.fromisoformat(self._utcnow_iso())
            # Hashed (not raw) episode_id: guarantees a distinct, deterministic
            # support-event id per underlying outcome episode — a plain
            # timestamp alone can collide when two outcomes resolve within the
            # same millisecond (or under a frozen test clock), which would
            # make append_support_event()'s own event_id dedup incorrectly
            # treat two DIFFERENT outcomes as the same event. Never exposed
            # raw or otherwise — only this one-way hash leaves the method.
            _episode_id_hash = hashlib.sha256(episode.episode_id.encode()).hexdigest()[:16]
            event_id = f"outcome_resolved_{_episode_id_hash}"
            event = SupportCriticalEvent(
                schema_version=SUPPORT_EVENT_SCHEMA_VERSION, event_id=event_id,
                event_type=SupportEventType.OUTCOME_RESOLVED, ts=now_utc,
                severity=SupportEventSeverity.INFO,
                reason=episode.reason.value, summary="Outcome resolved", details=details,
            )
            self.record_support_critical_event_safe(event)
        except Exception:
            pass  # event production is best-effort; must never affect episode persistence

    # 6h — avoids flooding the 48h critical-event timeline with a repeated
    # "store loaded"/"store empty"/"load failed" landmark on every HA restart
    # when restarts happen frequently (e.g. during setup/troubleshooting).
    _STORAGE_RESTORE_LANDMARK_DEDUPE_WINDOW_S = 6 * 3600

    # Debounce for support-critical-event / research-daily saves, mirroring
    # PersistenceOrchestrator's default debounce_s. Without this, a pure
    # setup-time "store loaded (empty)" landmark would go straight to real
    # `.storage` on the very first coordinator refresh — an empty fresh
    # setup must not write Learning store files. `force=True` (unload/shutdown)
    # always bypasses this so genuinely accumulated data is never lost.
    _SUPPORT_RESEARCH_SAVE_DEBOUNCE_S = 30.0

    def _save_debounce_elapsed(self, first_dirty_ts: Optional[str]) -> bool:
        """True once ``first_dirty_ts`` is at least the debounce window old.

        Fails open (returns True) on a missing/unparseable timestamp so a
        genuinely dirty state is never stuck unsaved due to a clock glitch.
        """
        if first_dirty_ts is None:
            return True
        try:
            from datetime import datetime
            now_utc = datetime.fromisoformat(self._utcnow_iso())
            first_utc = datetime.fromisoformat(first_dirty_ts)
        except Exception:
            return True
        return (now_utc - first_utc).total_seconds() >= self._SUPPORT_RESEARCH_SAVE_DEBOUNCE_S

    async def _async_mark_storage_written_safe(self, store_name: str, reason: Any) -> None:
        """Best-effort Storage-Metadata bookkeeping after a successful store save.

        ``reason`` is a ``StorageWriteReason`` (imported lazily by callers to
        keep this method free of a hard import-time dependency). Never
        raises: a StorageMetadataStore failure is purely descriptive
        bookkeeping and must never be surfaced as a failure of the real save
        it decorates — every exception here is swallowed.
        """
        if self._storage_metadata_store is None:
            return
        try:
            from datetime import datetime
            from ..storage.stores import StorageKeyState
            now_utc = datetime.fromisoformat(self._utcnow_iso())
            # Bounded: descriptive bookkeeping must never hold up a control cycle on storage.
            await asyncio.wait_for(
                self._storage_metadata_store.mark_store_written(
                    store_name, reason, now_utc, storage_key_state=StorageKeyState.CURRENT,
                ),
                timeout=2.0,
            )
        except Exception:
            pass  # bookkeeping only — must never affect the real save path

    def _record_storage_landmark_event_safe(
        self, *, event_type: Any, severity: Any, reason: str, summary: str,
        details: Mapping[str, Any], dedupe_window_s: Optional[float] = None,
    ) -> None:
        """Build and record ONE storage/setup landmark Support Critical Event.

        Pure hand-off to record_support_critical_event_safe() — never touches
        storage itself (no save triggered here), so this can never recurse
        into the save path it may be called from. When ``dedupe_window_s`` is
        given, skips recording if an event with the same (event_type, reason)
        already exists in the current in-memory snapshot within that window
        — used for the load-outcome landmarks, which would otherwise repeat
        once per HA restart. Save-failure/-recovery landmarks pass no window
        here; they are already deduped by the caller's own state flag
        (``_support_critical_events_save_failure_notified``), which is a
        precise state-transition signal rather than a time window. Never
        raises: any failure here is swallowed — a missing landmark is
        strictly less important than the load/save operation it decorates.
        """
        try:
            from datetime import datetime
            from .. import support_event_schemas as _schemas
            from ..storage.support_event_serialization import SUPPORT_EVENT_SCHEMA_VERSION

            now_utc = datetime.fromisoformat(self._utcnow_iso())
            event_id = f"storage_landmark_{event_type.value}_{int(now_utc.timestamp() * 1000)}"
            candidate = _schemas.SupportCriticalEvent(
                schema_version=SUPPORT_EVENT_SCHEMA_VERSION, event_id=event_id,
                event_type=event_type, ts=now_utc, severity=severity,
                reason=reason, summary=summary, details=dict(details),
            )
            if dedupe_window_s is not None:
                from ..storage.support_event_persistence import is_recent_duplicate
                recent = list(self._support_critical_events.values())
                if is_recent_duplicate(candidate, recent, window_s=dedupe_window_s):
                    return
            self.record_support_critical_event_safe(candidate)
        except Exception:
            pass  # landmark recording is best-effort; never affects load/save itself

    async def _async_load_support_critical_events_safe(self) -> None:
        """Load persisted support critical events via
        LearningCaptureStores.support_critical_events_store().

        Non-fatal on missing/corrupt store. Each stored entry is validated with
        deserialize_support_event() (from support_event_serialization.py)
        before being kept — a malformed or schema-mismatched entry is silently
        dropped (counted), never crashes the load.

        Records a storage/setup landmark event only for a genuine restore of
        existing data or a load failure — never for an empty/nonexistent
        store, so a fresh setup (nothing ever saved yet) does not itself
        create a new dirty Support Critical Event that a subsequent
        force-flushed unload would persist. Deduped against the just-loaded
        snapshot so frequent HA restarts don't flood the 48h timeline with
        repeated identical landmarks.
        """
        if self._capture_stores is None:
            return
        from .. import support_event_schemas as _schemas

        records_loaded = 0
        malformed_skipped = 0
        load_error: Optional[Exception] = None
        try:
            store = self._capture_stores.support_critical_events_store()
            # PBH1 (L2): isolate the READ — a read failure blocks this store's saves for the
            # session so a later append cannot overwrite the original with a near-empty buffer.
            try:
                raw = await store.load()
            except Exception:
                self._support_events_store_blocked = True
                raise
            if raw is not None:
                raw_entries = raw.get("events") if isinstance(raw, Mapping) else None
                if not isinstance(raw_entries, Mapping):
                    # Readable but not an event store: keep the original untouched.
                    self._support_events_store_blocked = True
                    raise ValueError("invalid_structure")
                else:
                    from ..storage.support_event_serialization import deserialize_support_event
                    rebuilt: dict = {}
                    for eid, entry in raw_entries.items():
                        if not isinstance(entry, Mapping):
                            malformed_skipped += 1
                            continue  # malformed -> skip
                        if deserialize_support_event(entry) is None:
                            malformed_skipped += 1
                            continue  # unknown type / schema mismatch / malformed -> skip
                        rebuilt[eid] = dict(entry)
                    self._support_critical_events = rebuilt
                    records_loaded = len(rebuilt)
        except Exception as err:
            self._support_critical_events_last_error = str(err)
            load_error = err

        if load_error is not None:
            self._record_storage_landmark_event_safe(
                event_type=_schemas.SupportEventType.STORAGE_RESTORE_FAILED,
                severity=_schemas.SupportEventSeverity.WARNING,
                reason="support_events_load_failed",
                summary="Support critical event store failed to load",
                details={"error_type": type(load_error).__name__},
                dedupe_window_s=self._STORAGE_RESTORE_LANDMARK_DEDUPE_WINDOW_S,
            )
        elif records_loaded > 0:
            self._record_storage_landmark_event_safe(
                event_type=_schemas.SupportEventType.STORAGE_RESTORE,
                severity=_schemas.SupportEventSeverity.INFO,
                reason="support_events_loaded",
                summary="Support critical event store loaded",
                details={"records_loaded": records_loaded, "malformed_skipped": malformed_skipped},
                dedupe_window_s=self._STORAGE_RESTORE_LANDMARK_DEDUPE_WINDOW_S,
            )

    async def _async_save_support_critical_events_safe(self, *, force: bool = False) -> None:
        """Persist support critical events best-effort. Non-fatal on error.

        Debounced like PersistenceOrchestrator (``_SUPPORT_RESEARCH_SAVE_DEBOUNCE_S``):
        a fresh dirty streak only reaches real storage once it has been
        pending for at least the debounce window, so a bare setup-time
        "store loaded (empty)" landmark does not itself write a `.storage`
        file on the very first coordinator refresh. ``force=True``
        (unload/shutdown) always bypasses the debounce so genuinely
        accumulated data is never lost.

        Dirty flag remains True when save fails, ensuring the next opportunity
        retries. On the FIRST failure of a failure streak, records one
        storage_save_failed landmark and sets
        ``_support_critical_events_save_failure_notified`` — subsequent
        failures in the same streak record nothing further (no per-cycle
        spam). On the next successful save after a notified failure, records
        one storage_save_recovered landmark and clears the flag. Recording
        a landmark here never triggers a second save within this call — it
        only marks ``_support_critical_events_save_needed`` dirty again for
        the NEXT periodic save opportunity, exactly like any other append.
        """
        if self._capture_stores is None or not self._support_critical_events_save_needed:
            return
        if self._support_events_store_blocked:
            # PBH1 (L2): a failed read preserves the original — never overwrite it (even on a
            # forced unload/shutdown flush) with the near-empty in-memory buffer this session.
            if self._support_critical_events_last_error != "invalid_structure":
                self._support_critical_events_last_error = "writes_blocked:load_failed"
            return
        if not force and not self._save_debounce_elapsed(
                self._support_critical_events_first_dirty_ts):
            return
        from .. import support_event_schemas as _schemas
        try:
            from datetime import datetime
            from ..storage.stores import StorageWriteReason
            store = self._capture_stores.support_critical_events_store()
            now_utc = datetime.fromisoformat(self._utcnow_iso())
            # Optimistic: an event appended while the write runs sets the flag again.
            self._support_critical_events_save_needed = False
            status = await store.save(
                {"events": dict(self._support_critical_events)}, now_utc=now_utc, flush=force)
            if not self._save_confirmed(status):
                self._support_critical_events_save_needed = True
                return
            if not self._support_critical_events_save_needed:
                self._support_critical_events_first_dirty_ts = None
            await self._async_mark_storage_written_safe(
                "support_critical_events", StorageWriteReason.SUPPORT_EVENT_APPEND)
            if self._support_critical_events_save_failure_notified:
                self._support_critical_events_save_failure_notified = False
                self._record_storage_landmark_event_safe(
                    event_type=_schemas.SupportEventType.STORAGE_SAVE_RECOVERED,
                    severity=_schemas.SupportEventSeverity.INFO,
                    reason="support_events_save_recovered",
                    summary="Support critical event store save recovered",
                    details={},
                )
        except Exception as err:
            self._support_critical_events_save_needed = True
            self._support_critical_events_last_error = str(err)
            # dirty flag remains — will retry on next save opportunity
            if not self._support_critical_events_save_failure_notified:
                self._support_critical_events_save_failure_notified = True
                self._record_storage_landmark_event_safe(
                    event_type=_schemas.SupportEventType.STORAGE_SAVE_FAILED,
                    severity=_schemas.SupportEventSeverity.WARNING,
                    reason="support_events_save_failed",
                    summary="Support critical event store failed to save",
                    details={"error_type": type(err).__name__},
                )

    def support_critical_events_snapshot(self) -> dict:
        """Return a shallow copy of the current in-memory support critical events.

        Keys are event_id strings; values are flat, versioned serialized
        support event entry dicts (see support_event_serialization.py). Empty
        until a future runtime producer and/or a successful store load
        populate it. Never raises.
        """
        try:
            return dict(self._support_critical_events)
        except Exception:
            return {}

    def support_critical_events_last_error(self) -> Optional[str]:
        """Return the last error message from support event load/save, or None."""
        return self._support_critical_events_last_error

    def record_support_critical_event_safe(self, event: Any) -> None:
        """Synchronous, memory-only hand-off for one support critical event.

        NOT bound anywhere yet — no runtime/coordinator call site invokes this
        in this step (see support_event_persistence.py's module docstring for
        the exact reasoning and next-step hook points). Never performs
        storage I/O itself: appends into the in-memory
        ``_support_critical_events`` via the pure ``append_support_event()``
        (which also applies the shared SUPPORT_EVENT_RETENTION_DEFAULT policy
        immediately — no new/arbitrary retention numbers).
        ``_support_critical_events_save_needed`` is set only when an entry
        was actually appended and/or pruned — a duplicate ``event_id`` alone
        does not mark it dirty. The next ``async_save_if_due()`` call flushes
        it; nothing here saves directly.

        Never raises: a missing capture-store foundation, an unrecognised/
        malformed event, or any internal failure is captured in
        ``_support_critical_events_last_error`` and swallowed — never
        propagated, never touches ``_enabled``.
        """
        if self._capture_stores is None:
            return
        try:
            from datetime import datetime
            from ..storage.support_event_persistence import append_support_event
            now_utc = datetime.fromisoformat(self._utcnow_iso())
            result = append_support_event(
                {"events": self._support_critical_events},
                event,
                now_utc=now_utc,
            )
            if result.appended_event_ids or result.pruned_event_ids:
                self._support_critical_events = result.updated_payload["events"]
                if not self._support_critical_events_save_needed:
                    self._support_critical_events_first_dirty_ts = self._utcnow_iso()
                self._support_critical_events_save_needed = True
            if event.event_id in result.appended_event_ids:
                # Only aggregate a GENUINELY newly appended event — a
                # duplicate (deduped by append_support_event()'s own
                # event_id check) or a rejected/malformed event (never
                # reaches here; append_support_event() would have skipped
                # it) must never inflate the daily counts. Failure here must
                # never fail Support Event recording itself — fully isolated
                # try/except, in addition to the one already inside
                # _maybe_aggregate_research_daily_from_support_event().
                try:
                    self._maybe_aggregate_research_daily_from_support_event(event)
                except Exception as err:
                    self._research_daily_last_error = str(err)
        except Exception as err:
            self._support_critical_events_last_error = str(err)

    # SupportEventType -> ResearchDailyBucket counter field, for the simple
    # "one event -> +1 one field" cases. OUTCOME_RESOLVED is handled
    # separately below (needs multiple fields from its details).
    #
    # Deliberately NOT mapped in this step (documented, not an oversight):
    #   - Storage/setup landmark events (STORAGE_RESTORE(_FAILED),
    #     STORAGE_SAVE_FAILED, STORAGE_SAVE_RECOVERED, RESTART_RESTORE):
    #     these measure store health, not heating/learning quality — kept
    #     out of Research Daily v1 per explicit product decision.
    #   - LEARNING_RECOMMENDATION_ONLY: semantically distinct from
    #     TRV_COMMAND_BLOCKED (no field exists for it, and folding it into
    #     trv_command_blocked_count would conflate "no command was even
    #     attempted because adaptive control wasn't authorized" with "a
    #     command was attempted and vetoed") — deliberately left unmapped
    #     rather than misclassified.
    #   - HEATING_DECISION, WINDOW_CLOSED_RELEASE, MANUAL_OVERRIDE_END,
    #     SCHEDULE_CHANGE, PRESENCE_HOLD, TEMPERATURE_INVALID,
    #     MIN_INTERVAL_BLOCK, LEARNING_ADAPTIVE_APPLIED: no live producer
    #     exists yet for these types (see support_event_schemas.py) or no
    #     corresponding daily field exists — nothing to map.
    #   - decision_count/heating_allowed_count/heating_blocked_count: real
    #     per-decision counts should come from a future Coordinator/
    #     Decision-Record source, not be estimated from Support Events.
    _SUPPORT_EVENT_TYPE_TO_DAILY_FIELD = {
        "trv_command_sent": "trv_command_sent_count",
        "trv_command_blocked": "trv_command_blocked_count",
        "same_setpoint_block": "same_setpoint_block_count",
        "trv_unavailable": "trv_unavailable_count",
        "window_open_hold": "window_hold_count",
        "summer_mode_hold": "summer_hold_count",
        "manual_override_start": "manual_override_count",
        "boost_started": "boost_started_count",
        "boost_blocked": "boost_blocked_count",
        "boost_ended": "boost_ended_count",
        "sensor_unavailable": "sensor_unavailable_count",
        "sensor_restored": "sensor_restored_count",
        "fallback_used": "fallback_used_count",
    }

    def _maybe_aggregate_research_daily_from_support_event(self, event: Any) -> None:
        """Aggregate ONE genuinely newly-appended Support Critical Event into
        the matching day's Research Daily Bucket.

        Called ONLY from ``record_support_critical_event_safe()``, and only
        for an event whose ``event_id`` is in that call's
        ``result.appended_event_ids`` — never for a duplicate/rejected
        event. This is pure aggregation of an already-produced, already
        public-safe event; it creates NO new Support Event, changes no
        Support Event semantics, and never touches the Support/Research
        Export layout.

        Bucket date is derived from ``event.ts`` (``YYYY-MM-DD``, UTC) — a
        malformed/non-datetime ``ts`` silently skips aggregation (no system-
        clock fallback, never raises). Only fixed, pre-defined scalar
        aggregate fields are ever read from ``event.details`` (never the
        whole dict, never entity/zone/episode ids, never raw events) — see
        ``research_daily_schemas.py``'s module docstring for why Research
        Daily Buckets need no free-form details mapping at all.

        Never raises: any failure is left for the caller to catch (this
        method itself, and ``record_research_daily_observation_safe()``
        beneath it, are both already exception-safe, but the caller wraps
        this call in its own try/except as well, so a genuinely unexpected
        error here can never fail Support Event recording).
        """
        from ..research_daily_schemas import ResearchDailyObservation

        try:
            from datetime import timezone
            bucket_date = event.ts.astimezone(timezone.utc).date().isoformat()
        except (AttributeError, ValueError, OverflowError):
            return  # malformed/non-datetime ts -> no aggregation, no system-clock fallback

        event_type_value = getattr(event.event_type, "value", None)
        details = event.details if isinstance(event.details, Mapping) else {}

        kwargs: dict = {"bucket_date": bucket_date}
        field_name = self._SUPPORT_EVENT_TYPE_TO_DAILY_FIELD.get(event_type_value)
        if field_name is not None:
            kwargs[field_name] = 1
        elif event_type_value == "outcome_resolved":
            kwargs["outcome_resolved_count"] = 1
            target_reached = details.get("target_reached")
            if target_reached is True:
                kwargs["outcome_success_count"] = 1
            elif target_reached is False:
                kwargs["outcome_failed_count"] = 1
            if details.get("confounded") is True:
                kwargs["outcome_confounded_count"] = 1
            for detail_key in ("overshoot_c", "undershoot_c", "comfort_error_c"):
                value = details.get(detail_key)
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                ):
                    kwargs[detail_key] = float(value)
        else:
            return  # not mapped in this step (see the field-table comment above)

        observation = ResearchDailyObservation(**kwargs)
        self.record_research_daily_observation_safe(observation)

    async def _async_load_research_daily_safe(self) -> None:
        """Load persisted research daily buckets via
        LearningCaptureStores.research_daily_store().

        Non-fatal on missing/corrupt store. Each stored entry is validated
        with deserialize_research_daily_bucket() (from
        research_daily_serialization.py) before being kept — a malformed or
        schema-mismatched entry is silently dropped, never crashes the load.
        On a store-load exception, the error is recorded in
        ``_research_daily_last_error`` and the state stays empty — no
        exception ever propagates, ``_enabled`` is never touched.
        """
        if self._capture_stores is None:
            return
        try:
            store = self._capture_stores.research_daily_store()
        except Exception as err:
            self._research_daily_last_error = str(err)
            return
        # PBH1 (L2): isolate the READ — a read failure blocks this store's saves for the
        # session so a later aggregation cannot overwrite the original with a near-empty buffer.
        try:
            raw = await store.load()
        except Exception as err:
            self._research_daily_last_error = str(err)
            self._research_store_blocked = True
            return
        try:
            if raw is None:
                return
            raw_entries = raw.get("buckets") if isinstance(raw, Mapping) else None
            if not isinstance(raw_entries, Mapping):
                # Readable but not a research store: keep the original untouched.
                self._research_daily_last_error = "invalid_structure"
                self._research_store_blocked = True
                return
            from ..storage.research_daily_serialization import deserialize_research_daily_bucket
            rebuilt: dict = {}
            for bucket_date, entry in raw_entries.items():
                if not isinstance(entry, Mapping):
                    continue  # malformed -> skip
                if deserialize_research_daily_bucket(entry) is None:
                    continue  # unknown schema version / malformed -> skip
                rebuilt[bucket_date] = dict(entry)
            self._research_daily_buckets = rebuilt
        except Exception as err:
            self._research_daily_last_error = str(err)

    async def _async_save_research_daily_safe(self, *, force: bool = False) -> None:
        """Persist research daily buckets best-effort. Non-fatal on error.

        Only writes when a capture-store foundation exists AND
        ``_research_daily_save_needed`` is True. Debounced like
        ``_async_save_support_critical_events_safe()`` (same
        ``_SUPPORT_RESEARCH_SAVE_DEBOUNCE_S`` window) so a bare setup-time
        aggregation does not itself write a `.storage` file on the very
        first coordinator refresh; ``force=True`` (unload/shutdown) always
        bypasses this. Dirty flag remains True when save fails, ensuring
        the next periodic save opportunity retries; success clears it.
        Never raises.
        """
        if self._capture_stores is None or not self._research_daily_save_needed:
            return
        if self._research_store_blocked:
            # PBH1 (L2): a failed read preserves the original — never overwrite it (even on a
            # forced flush) with the near-empty in-memory buffer this session.
            if self._research_daily_last_error != "invalid_structure":
                self._research_daily_last_error = "writes_blocked:load_failed"
            return
        if not force and not self._save_debounce_elapsed(self._research_daily_first_dirty_ts):
            return
        try:
            from datetime import datetime
            from ..storage.stores import StorageWriteReason
            store = self._capture_stores.research_daily_store()
            now_utc = datetime.fromisoformat(self._utcnow_iso())
            # Optimistic: a bucket updated while the write runs sets the flag again.
            self._research_daily_save_needed = False
            status = await store.save(
                {"buckets": dict(self._research_daily_buckets)}, now_utc=now_utc, flush=force)
            if not self._save_confirmed(status):
                self._research_daily_save_needed = True
                return
            if not self._research_daily_save_needed:
                self._research_daily_first_dirty_ts = None
            await self._async_mark_storage_written_safe(
                "research_daily", StorageWriteReason.RESEARCH_DAILY_UPDATE)
        except Exception as err:
            self._research_daily_save_needed = True
            self._research_daily_last_error = str(err)
            # dirty flag remains — will retry on next save opportunity

    def research_daily_snapshot(self) -> dict:
        """Return a shallow copy of the current in-memory research daily buckets.

        Keys are bucket_date strings (YYYY-MM-DD); values are flat, versioned
        serialized bucket entry dicts (see research_daily_serialization.py).
        Empty until a future runtime aggregation hook and/or a successful
        store load populate it. Never raises.
        """
        try:
            return dict(self._research_daily_buckets)
        except Exception:
            return {}

    def research_daily_last_error(self) -> Optional[str]:
        """Return the last error message from research daily load/save, or None."""
        return self._research_daily_last_error

    def record_research_daily_observation_safe(self, observation: Any) -> None:
        """Synchronous, memory-only hand-off for one research daily observation.

        Called from ``_maybe_aggregate_research_daily_from_support_event()``
        (itself only reached from ``record_support_critical_event_safe()``,
        for a genuinely newly-appended Support Critical Event) — still no
        direct runtime/coordinator call site invokes this method itself (see
        research_daily_persistence.py's module docstring for the exact
        reasoning and further next-step hook points, e.g. Episode-based
        aggregation). Never performs storage I/O itself: merges into the in-memory
        ``_research_daily_buckets`` via the pure
        ``append_or_update_research_daily_bucket()`` (which also applies the
        shared RESEARCH_DAILY_RETENTION_DEFAULT policy immediately — no
        new/arbitrary retention numbers).

        ``_research_daily_save_needed`` is set only when the resulting
        payload actually differs from the payload before this call (a
        genuinely no-op observation, e.g. one whose bucket_date is malformed
        and gets silently ignored, does not mark it dirty).

        Never raises: a missing capture-store foundation, a malformed
        observation, or any internal failure is captured in
        ``_research_daily_last_error`` and swallowed — never propagated,
        never touches ``_enabled``.
        """
        if self._capture_stores is None:
            return
        try:
            from datetime import datetime
            from ..storage.research_daily_persistence import (
                append_or_update_research_daily_bucket,
            )
            bucket_date = getattr(observation, "bucket_date", None)
            if not isinstance(bucket_date, str):
                return
            before = dict(self._research_daily_buckets)
            now_utc = datetime.fromisoformat(self._utcnow_iso())
            result = append_or_update_research_daily_bucket(
                {"buckets": self._research_daily_buckets},
                bucket_date,
                observation,
                now_utc=now_utc,
            )
            after = result.updated_payload["buckets"]
            if after != before:
                self._research_daily_buckets = after
                if not self._research_daily_save_needed:
                    self._research_daily_first_dirty_ts = self._utcnow_iso()
                self._research_daily_save_needed = True
        except Exception as err:
            self._research_daily_last_error = str(err)

    def invalidate_boost_after_failed_dispatch_safe(self, dispatch_status: str) -> None:
        """Hard-release boost lifecycle when the coordinator reports a failed/partial dispatch.

        Called post-dispatch when the service call did not fully succeed for all setpoint
        TRVs.  Prevents a stale APPLIED lifecycle from carrying into the next cycle and
        re-applying a boost offset that was never confirmed by the hardware.  Never raises.
        """
        try:
            reason = (BoostBlockReason.PARTIAL_DISPATCH
                      if dispatch_status == "partially_succeeded"
                      else BoostBlockReason.FAILED_DISPATCH)
            self._release_boost_lifecycle_safe(reason)
        except Exception as err:
            self._record_error("invalidate_dispatch", err)

    @property
    def control_enabled(self) -> bool:
        return self._enabled and self._runtime.control_enabled

    def evidence_applicable(self, model_key: str) -> tuple:
        """PBH4 L7 control gate: may ``model_key``'s learned evidence DRIVE ACTIVE CONTROL now?

        Returns ``(applicable, reason)``. Applicable only when the model's own
        ``last_update_ts`` is valid, not in the future and not past the model's STALE
        threshold (``models.base.assess_freshness``). Missing/invalid/future/stale evidence is
        NOT applied: the caller falls back to the deterministic path. The stored model is not
        modified; a new valid observation makes it applicable again. Fails closed. The result
        is also recorded for diagnostics (``freshness_gate_snapshot``). Never raises."""
        try:
            from ..models.base import assess_freshness
            zr = self._runtime._zone(self._zone)
            model = zr.orchestrator.models.get(model_key)
            ts = getattr(getattr(model, "_state", None), "last_update_ts", None)
            now = self._utcnow_iso()
            a = assess_freshness(now, ts)
            applicable, reason = a.applicable, a.reason
            # AL2b: recent is not enough. One new episode must not revive a value that
            # mostly stands for old evidence: several recent episodes have to confirm it.
            history = getattr(getattr(model, "_state", None), "history", None)
            if applicable and history is not None:
                general = model._state.general
                n = getattr(general, "effective_n", None)
                if n is None:
                    n = general.rise.effective_n
                if not history.representative(now, n):
                    applicable, reason = False, "unconfirmed"
            self._freshness_gate[model_key] = reason
            return applicable, reason
        except Exception as err:
            self._record_error("freshness_gate", err)
            self._freshness_gate[model_key] = "error"
            return False, "error"

    def _confidence_gate(self, model_key: str, confidence: float) -> bool:
        """Confidence gate with hysteresis (session state; a restart must qualify again)."""
        was_open = model_key in self._confidence_open
        limit = self._PREHEAT_KEEP_CONFIDENCE if was_open else self._PREHEAT_MIN_CONFIDENCE
        is_open = confidence >= limit            # NaN compares False and closes the gate
        (self._confidence_open.add if is_open else self._confidence_open.discard)(model_key)
        return is_open

    # ── AL3a: adaptive direct-valve parameters ───────────────────────────────

    def read_valve_tpi_safe(self, *, fast: Optional[float], outdoor: Optional[float]) -> dict:
        """Parameters of the direct-valve controller for THIS cycle. Never raises.

        ``{}`` means: use the deterministic controller unchanged."""
        if not self._enabled or fast is None:
            return {}
        try:
            from datetime import datetime
            model = self._runtime._zone(self._zone).valve_tpi
            now = datetime.fromisoformat(self._utcnow_iso())
            p = model.parameters(now)
            anticipation = model.anticipation(now, float(fast), p.lead_min)
            values = (p.hold, p.lead_min, anticipation)
            if not all(math.isfinite(v) for v in values):
                return {}
            return {
                # Without an outdoor temperature the holding term does not exist at all.
                "hold": p.hold if outdoor is not None else None,
                "anticipation_c": anticipation,
                "adaptive": p.adaptive,
                "diag": model.diagnostics(now),
            }
        except Exception as err:
            self._record_error("valve_tpi_read", err)
            return {}

    def observe_valve_tpi_safe(self, *, target, room, fast, outdoor, duty, hold_used,
                               anticipation_c, disturbed: bool) -> None:
        """Train the direct-valve parameters with one executed cycle. Never raises."""
        if not self._enabled:
            return
        try:
            from datetime import datetime
            from ..models.valve_tpi import ValveSample
            model = self._runtime._zone(self._zone).valve_tpi
            now = self._utcnow_iso()
            needed = (target, room, fast, duty)
            if any(v is None or not math.isfinite(float(v)) for v in needed):
                model.reset_session()
                return
            if outdoor is not None and not math.isfinite(float(outdoor)):
                outdoor = None
            if model.observe(ValveSample(
                    ts=datetime.fromisoformat(now), target=float(target), room=float(room),
                    fast=float(fast), outdoor=None if outdoor is None else float(outdoor),
                    duty=float(duty), hold_used=float(hold_used),
                    anticipation_k=float(anticipation_c), disturbed=bool(disturbed))):
                self._runtime.mark_dirty()
        except Exception as err:
            self._record_error("valve_tpi_observe", err)

    # ── AL3b: adaptive setpoint parameters ───────────────────────────────────

    def read_setpoint_tpi_safe(self, *, target, fast: Optional[float],
                               outdoor: Optional[float], devices: list) -> dict:
        """Parameters of the setpoint controller for THIS cycle. Never raises.

        ``{}`` or ``adaptive`` False means: use the deterministic controller unchanged."""
        if not self._enabled or fast is None or target is None:
            return {}
        try:
            from datetime import datetime
            model = self._runtime._zone(self._zone).setpoint_tpi
            now = datetime.fromisoformat(self._utcnow_iso())
            p = model.parameters(now)
            diag = model.diagnostics(now)
            # The offset depends on the outdoor temperature; without one there is none to apply.
            blocked = ("no_outdoor_temperature" if outdoor is None else
                       "other_devices" if not model.fits(devices) else None)
            if p.adaptive and blocked:
                diag.update(applied=False, reason=blocked)
            if not p.adaptive or blocked:
                return {"adaptive": False, "diag": diag}
            offset = model.offset(p.trim, float(target), float(outdoor))
            anticipation = model.anticipation(now, float(fast), p.lead_min)
            if not (math.isfinite(offset) and math.isfinite(anticipation)):
                return {}
            return {"adaptive": True, "offset_c": offset, "anticipation_c": anticipation,
                    "valve_hold": model.valve_hold(p.trim), "coarse": p.coarse, "diag": diag}
        except Exception as err:
            self._record_error("setpoint_tpi_read", err)
            return {}

    def observe_setpoint_tpi_safe(self, *, target, room, fast, outdoor, setpoint, offset_c,
                                  anticipation_c, adaptive: bool, recovering: bool,
                                  commands: float, devices: list, disturbed: bool) -> None:
        """Train the setpoint parameters with one executed cycle. Never raises."""
        if not self._enabled:
            return
        try:
            from datetime import datetime
            from ..models.setpoint_tpi import SetpointSample
            model = self._runtime._zone(self._zone).setpoint_tpi
            now = datetime.fromisoformat(self._utcnow_iso())
            if not model.use_devices(devices, now):
                return
            if any(v is None or not math.isfinite(float(v)) for v in (target, room, fast, setpoint)):
                model.reset_session()
                return
            if outdoor is not None and not math.isfinite(float(outdoor)):
                outdoor = None
            if model.observe(SetpointSample(
                    ts=now, target=float(target), room=float(room), fast=float(fast),
                    outdoor=None if outdoor is None else float(outdoor),
                    setpoint=float(setpoint), offset_k=float(offset_c),
                    anticipation_k=float(anticipation_c), adaptive=bool(adaptive),
                    commands=float(commands), recovering=bool(recovering),
                    disturbed=bool(disturbed))):
                self._runtime.mark_dirty()
        except Exception as err:
            self._record_error("setpoint_tpi_observe", err)

    def freshness_gate_snapshot(self) -> dict:
        """Last gate verdict per model (``fresh``/``aging`` applied; others fell back, e.g.
        ``unconfirmed`` = too few recent episodes to trust the value)."""
        return dict(self._freshness_gate)

    def _boost_model(self):
        """Return the BoostModel for this zone, or None if unavailable."""
        try:
            zr = self._runtime._zone(self._zone)
            return zr.orchestrator.models.get("boost")
        except Exception:
            return None

    def _release_boost_lifecycle_safe(self, reason: str) -> None:
        """Release active boost lifecycle with the given reason. Never raises."""
        try:
            model = self._boost_model()
            if model is None:
                return
            from ..models.boost import BoostLifecycle
            lc = model._state.lifecycle
            if lc in (BoostLifecycle.APPLIED, BoostLifecycle.ACTIVE):
                model.release_lifecycle(reason, self._utcnow_iso())
        except Exception as err:
            self._record_error("lifecycle_release", err)

    def _check_lifecycle_timeout_safe(self) -> None:
        """Release lifecycle if max_boost_duration_s has elapsed since apply. Never raises."""
        try:
            model = self._boost_model()
            if model is None:
                return
            from ..models.boost import BoostLifecycle
            s = model._state
            if s.lifecycle not in (BoostLifecycle.APPLIED, BoostLifecycle.ACTIVE):
                return
            if not s.lifecycle_start_ts:
                return
            from datetime import datetime
            start = datetime.fromisoformat(s.lifecycle_start_ts.replace("Z", "+00:00"))
            now = datetime.fromisoformat(self._utcnow_iso())
            elapsed = (now - start).total_seconds()
            if elapsed >= s.lifecycle_max_duration_s:
                model.release_lifecycle("timeout", self._utcnow_iso())
        except Exception as err:
            self._record_error("lifecycle_timeout", err)

    def _get_learning_predictions_for_zone(self) -> dict:
        """Return last_predictions dict for the current zone. Isolated for testing."""
        try:
            zr = self._runtime._zone(self._zone)
            return getattr(zr, "last_predictions", {}) or {}
        except Exception:
            return {}

    def _check_lifecycle_deescalation_safe(self, recommendation: dict) -> None:
        """Release active boost early when real-time data shows heating is self-sufficient.

        Three ordered checks (early return on first match):
        1. released_tpi_sufficient: Learning HEAT_RATE projection shows TPI closes gap alone,
           within the actual schedule remaining time (or fallback horizon when no schedule).
           High TPI duty alone does NOT prove sufficiency — high duty proves high demand.
        2. released_overshoot_risk: Learning EXPECTED_OVERSHOOT (AfterheatModel residual rise)
           covers remaining gap near target (≤ 0.3°C). Safety heuristic (remaining ≤ 0.3°C
           AND slope > 0 AND active ≥ 600s) fires as fallback when prediction unavailable.
        3. released_afterheat_sufficient: Learning EXPECTED_OVERSHOOT (AfterheatModel residual
           rise = learned physical afterheat) covers remaining deficit with safety margin.
           BOOST_OUTCOME must NOT be used here — it measures historical boost quality,
           not physical residual rise after heating stops.

        Authority map (no parallel thermal logic):
          TPI sufficient    → HEAT_RATE + remaining deficit + schedule remaining time
          Overshoot risk    → EXPECTED_OVERSHOOT (AfterheatModel) primary + heuristic fallback
          Afterheat suff.   → EXPECTED_OVERSHOOT (AfterheatModel), authoritative

        The 3600s timeout in _check_lifecycle_timeout_safe remains the absolute safety cap.
        Never raises.
        """
        try:
            model = self._boost_model()
            if model is None:
                return
            from ..models.boost import BoostLifecycle
            s = model._state
            if s.lifecycle not in (BoostLifecycle.APPLIED, BoostLifecycle.ACTIVE):
                return
            # Coordinator writes current_temp (not current_temperature) in the rec dict
            current_temp = recommendation.get("current_temp")
            target = (recommendation.get("effective_target")
                      or recommendation.get("adjusted_target"))
            if current_temp is None or target is None:
                return
            try:
                current_f = float(current_temp)
                target_f = float(target)
            except (TypeError, ValueError):
                return
            remaining = target_f - current_f
            if remaining <= 0:
                return  # target already reached; handled by target_reached check
            slope = recommendation.get("temp_slope")  # °C/min from coordinator
            ts = self._utcnow_iso()
            params = model._params

            # Compute active duration since lifecycle start
            active_dur_s = 0.0
            if s.lifecycle_start_ts:
                try:
                    from datetime import datetime
                    t0 = datetime.fromisoformat(s.lifecycle_start_ts.replace("Z", "+00:00"))
                    now_dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    active_dur_s = max(0.0, (now_dt - t0).total_seconds())
                except Exception:
                    pass

            # Compute remaining time to comfort schedule target (for TPI sufficiency gate)
            remaining_time_to_target_min: Optional[float] = None
            if self._last_comfort_time_utc:
                try:
                    from datetime import datetime
                    comfort_dt = datetime.fromisoformat(
                        self._last_comfort_time_utc.replace("Z", "+00:00"))
                    now_dt2 = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    rem_s = (comfort_dt - now_dt2).total_seconds()
                    if rem_s > 0:
                        remaining_time_to_target_min = rem_s / 60.0
                except Exception:
                    pass

            # Read Learning predictions for thermal authority (never raises)
            heat_rate_c_per_h: Optional[float] = None
            # AfterheatModel residual rise: authoritative for overshoot risk AND afterheat
            afterheat_rise_c: Optional[float] = None
            afterheat_confidence: float = 0.0
            afterheat_valid: bool = False
            try:
                from ..contracts import PredictionType
                learning_preds = self._get_learning_predictions_for_zone()

                # HEAT_RATE: authoritative for TPI sufficiency projection
                hr_pred = learning_preds.get(PredictionType.HEAT_RATE)
                if hr_pred is not None and not getattr(hr_pred, "fallback_used", True):
                    hr_conf = float(getattr(hr_pred, "confidence", 0.0) or 0.0)
                    if hr_conf >= params.deescalation_tpi_heat_rate_min_confidence:
                        hr_val = hr_pred.values.get("heat_rate", 0.0)
                        if hr_val is not None:
                            hr_float = float(hr_val)
                            if hr_float > 0.0:
                                heat_rate_c_per_h = hr_float

                # EXPECTED_OVERSHOOT (from AfterheatModel): authoritative for overshoot risk
                # and afterheat sufficiency. Values key: "expected_overshoot" (unit: °C).
                # BOOST_OUTCOME is NOT used here — it is historical boost outcome quality.
                # Validity gates (all must pass before prediction is used for control):
                #   1. fallback_used=False  — non-cold-start learned prediction only
                #   2. unit must be "C" or "CELSIUS"  — physical sanity check
                #   3. no "stale"/"superseded" in warnings  — prediction currency
                #   4. source_episode_id matches current episode (if both known)
                #   5. confidence >= minimum threshold (checked in release checks below)
                eo_pred = learning_preds.get(PredictionType.EXPECTED_OVERSHOOT)
                if eo_pred is not None and not getattr(eo_pred, "fallback_used", True):
                    # Gate 2: unit — use central contract normalizer (see _is_celsius_unit)
                    _eo_units = getattr(eo_pred, "units", {}) or {}
                    _eo_unit = _eo_units.get("expected_overshoot", "")
                    if _is_celsius_unit(_eo_unit):
                        # Gate 3: stale / superseded
                        _eo_warns = getattr(eo_pred, "warnings", ()) or ()
                        if "stale" not in _eo_warns and "superseded" not in _eo_warns:
                            # Gate 4: episode binding
                            _eo_episode = getattr(eo_pred, "source_episode_id", None)
                            _cur_episode = s.current_episode_id
                            _episode_ok = (
                                not _eo_episode or not _cur_episode
                                or _eo_episode == _cur_episode)
                            if _episode_ok:
                                eo_conf = float(getattr(eo_pred, "confidence", 0.0) or 0.0)
                                eo_val = eo_pred.values.get("expected_overshoot")
                                if eo_val is not None and eo_conf > 0.0:
                                    afterheat_rise_c = float(max(0.0, eo_val))
                                    afterheat_confidence = eo_conf
                                    afterheat_valid = True
            except Exception:
                pass

            # 1. TPI sufficient: Learning heat-rate shows TPI closes gap within the effective horizon.
            # Effective horizon: remaining_time_to_target - safety_margin (when schedule known),
            # or fallback fixed horizon (when no schedule available — conservative).
            if (heat_rate_c_per_h is not None
                    and remaining <= params.deescalation_tpi_max_remaining_c):
                try:
                    heat_rate_per_min = heat_rate_c_per_h / 60.0
                    predicted_min = remaining / heat_rate_per_min
                    if remaining_time_to_target_min is not None:
                        # Use actual remaining time minus safety margin
                        effective_horizon = (remaining_time_to_target_min
                                             - params.deescalation_tpi_safety_margin_min)
                    else:
                        # No schedule available: use conservative fixed fallback horizon
                        effective_horizon = params.deescalation_tpi_safety_horizon_min
                    slope_ok = (slope is None or float(slope) > 0.0)
                    if predicted_min <= effective_horizon and effective_horizon > 0 and slope_ok:
                        model.release_lifecycle("released_tpi_sufficient", ts)
                        return
                except (TypeError, ValueError, ZeroDivisionError):
                    pass

            # 2. Overshoot risk: Learning EXPECTED_OVERSHOOT (AfterheatModel residual rise) as primary.
            # Only fires near-target (remaining ≤ overshoot_deficit_c = 0.3°C) to ensure
            # separation from the wider-gap afterheat check (Check 3).
            if (afterheat_valid
                    and afterheat_confidence >= params.deescalation_overshoot_min_confidence
                    and afterheat_rise_c is not None
                    and remaining <= params.deescalation_overshoot_deficit_c):
                try:
                    if (remaining <= afterheat_rise_c + params.deescalation_overshoot_safety_buffer_c
                            and (slope is None or float(slope) > 0.0)):
                        model.release_lifecycle("released_overshoot_risk", ts)
                        return
                except (TypeError, ValueError):
                    pass
            # Heuristic fallback: only after min active time and rising slope. No prediction needed.
            if slope is not None and active_dur_s >= params.deescalation_overshoot_min_active_s:
                try:
                    if (remaining <= params.deescalation_overshoot_deficit_c
                            and float(slope) > 0.0):
                        model.release_lifecycle("released_overshoot_risk", ts)
                        return
                except (TypeError, ValueError):
                    pass

            # 3. Afterheat sufficient: AfterheatModel residual rise covers remaining gap.
            # Authority: PredictionType.EXPECTED_OVERSHOOT (not BOOST_OUTCOME).
            # No valid non-cold-start prediction → no release (slope alone is not afterheat).
            if (afterheat_valid
                    and afterheat_confidence >= params.deescalation_afterheat_min_confidence
                    and afterheat_rise_c is not None):
                try:
                    covers_gap = (
                        afterheat_rise_c >= remaining + params.deescalation_afterheat_safety_margin_c)
                    slope_supporting = (slope is None or float(slope) > 0.0)
                    if covers_gap and slope_supporting:
                        model.release_lifecycle("released_afterheat_sufficient", ts)
                        return
                except (TypeError, ValueError):
                    pass
        except Exception as err:
            self._record_error("lifecycle_deescalation", err)

    def adjust_recommendation_safe(self, recommendation: dict, *,
                                   boost_runtime_limit: Optional[float] = None,
                                   authorized_override: bool = False) -> None:
        """In CONTROL mode only, apply Learning boost authority to the dispatched recommendation.

        Full authority: Learning determines the final boost offset (both increases and
        decreases). The existing TPI setpoint is the baseline; Learning may increase or
        reduce it, subject to confidence gate and device clamps. Never raises; a no-op
        in any non-CONTROL mode (SHADOW stays byte-identical).

        ``authorized_override=True`` is passed by resolve_adaptive_boost_control() to bypass
        the runtime-mode gate and confidence gate; all safety gates remain active.

        Side-effects on ``recommendation`` (Phase B1 provenance tracking):
          ``_boost_rejection_reason`` — gate that blocked boost, or None when applied.
          ``_boost_candidate_c``     — raw Learning °C proposal (pre-guard); None = no proposal.
          ``_boost_applied_c``       — °C offset actually written; None when not applied.
        """
        recommendation["_boost_rejection_reason"] = None
        recommendation["_boost_candidate_c"] = None
        recommendation["_boost_applied_c"] = None
        # Mode gate: non-bypassable by authorized_override. Production shadows run in
        # LearningRuntimeMode.CONTROL (control_enabled=True). SHADOW-mode instances are
        # read-only capture; they must never apply boost regardless of authorization.
        if not self.control_enabled:
            return
        try:
            target = recommendation.get("effective_target")
            if target is None:
                target = recommendation.get("adjusted_target")
            setpoint = recommendation.get("trv_setpoint")
            if target is None or setpoint is None:
                recommendation["_boost_rejection_reason"] = "no_target"
                return
            # Direct valve TRVs: setpoint is always target; heating authority is valve %.
            # An additive °C offset does not apply — skip boost authority for these.
            if recommendation.get("tpi_valve_direct"):
                recommendation["_boost_rejection_reason"] = "direct_valve"
                return
            # Block during safety conditions; release lifecycle if currently applied
            if recommendation.get("window_open"):
                self._release_boost_lifecycle_safe("window_open")
                recommendation["_boost_rejection_reason"] = "window_open"
                return
            if recommendation.get("heating_failure"):
                self._release_boost_lifecycle_safe("heating_failure")
                recommendation["_boost_rejection_reason"] = "heating_failure"
                return
            # Release on mode change (non-heating mode ends boost context)
            mode = recommendation.get("mode") or recommendation.get("hvac_mode")
            if mode is not None and str(mode).lower() not in ("heat", "auto", "heat_cool"):
                self._release_boost_lifecycle_safe("mode_change")
                recommendation["_boost_rejection_reason"] = "mode_change"
                return
            # Hard release: manual override — user explicitly changed temperature during boost.
            # Outcome is marked as manually influenced; no automatic counter-correction against user.
            if recommendation.get("override_active"):
                self._release_boost_lifecycle_safe("manual_override")
                recommendation["_boost_rejection_reason"] = "manual_override"
                return
            # Hard release: effective target changed — old episode no longer matches context.
            # Prevents carrying a stale boost offset into a new schedule slot or target.
            try:
                _bm_tc = self._boost_model()
                if _bm_tc is not None and _bm_tc._state.lifecycle_base_target_c is not None:
                    if abs(float(_bm_tc._state.lifecycle_base_target_c) - float(target)) > 0.1:
                        from ..models.boost import BoostLifecycle as _BL
                        if _bm_tc._state.lifecycle in (_BL.APPLIED, _BL.ACTIVE):
                            self._release_boost_lifecycle_safe("target_change")
                            recommendation["_boost_rejection_reason"] = "target_change"
                            return
                        # PBH4 F3: the episode already ended (released/failed). Its old target is
                        # stale context, not a live boost to terminate — forget it and evaluate
                        # the new target normally in this same cycle.
                        _bm_tc.clear_stale_target_context()
            except Exception:
                pass
            # Hard release: schedule/comfort-time context changed with target unchanged.
            # comfort_time_utc is the clearest stable context identifier: it changes when
            # the schedule period transitions (new slot, preheat→comfort, setback shift, etc.).
            # One cycle lag (from observe_safe) is acceptable — same lag as TPI sufficiency.
            try:
                _bm_ctx = self._boost_model()
                if _bm_ctx is not None:
                    _lc_ctx = (_bm_ctx._state.lifecycle.value
                               if hasattr(_bm_ctx._state.lifecycle, "value")
                               else str(_bm_ctx._state.lifecycle))
                    if _lc_ctx in ("applied", "active"):
                        # At least one side must be non-None (both None = no schedule, no change)
                        if self._schedule_context_changed():
                            self._release_boost_lifecycle_safe("schedule_change")
                            recommendation["_boost_rejection_reason"] = "schedule_change"
                            return
            except Exception:
                pass
            # Release on lifecycle timeout (max_boost_duration_s elapsed)
            self._check_lifecycle_timeout_safe()
            # Hard releases must run BEFORE soft deescalation so they always take priority.
            # Hard release: target already reached — no boost benefit remaining.
            #
            # H1-B1: the VALIDATED FAST room signal is the authority for target
            # acquisition — the SAME signal the coordinator uses to cap TPI boost.
            # Relying on the EMA-smoothed ``current_temp`` alone (which lags ~20–25
            # min) let eligible learned boost re-inflate the dispatched setpoint
            # (baseline + offset) past the H1 cap once the fast signal had already
            # reached target. Release when the coordinator's hysteresis-aware
            # at-target hold is set, or when either the fast signal or the EMA has
            # reached the effective target. This is a hard release (the single boost
            # authority), so it covers BOTH a newly proposed boost (rejected before
            # application) and an already-applied boost (lifecycle released). It
            # never forces setpoint==target below target: it only fires at/above
            # target, so legitimate below-target heat-up boost is fully preserved,
            # and device calibration/compensation (a separate mechanism) is untouched.
            _at_target_hold = recommendation.get("_at_target_boost_hold")
            fast_temp = recommendation.get("fast_room_temp")
            current_temp = recommendation.get("current_temp")
            _target_reached = bool(_at_target_hold)
            if not _target_reached:
                for _probe in (fast_temp, current_temp):
                    if _probe is None:
                        continue
                    try:
                        if float(_probe) >= float(target):
                            _target_reached = True
                            break
                    except (TypeError, ValueError):
                        continue
            if _target_reached:
                self._release_boost_lifecycle_safe("target_reached")
                recommendation["_boost_rejection_reason"] = "target_reached"
                return
            # Soft deescalation: release active boost mid-episode when TPI or thermal evidence
            # shows the boost is no longer needed. Only fires after all hard releases above.
            self._check_lifecycle_deescalation_safe(recommendation)
            # Deescalation dispatch: hard or soft, depending on the reason.
            # Hard deesc (overshoot/afterheat): boost is physically overfluous — immediate 0,
            #   same cycle. No step-down; TPI takes over as sole heating authority.
            # Soft deesc (TPI sufficient): controlled step-down per cycle; abrupt removal
            #   not required because TPI *will* close the gap within the schedule window.
            try:
                _bm_soft = self._boost_model()
                if _bm_soft is not None:
                    _slc = (_bm_soft._state.lifecycle.value
                            if hasattr(_bm_soft._state.lifecycle, "value")
                            else str(_bm_soft._state.lifecycle))
                    _HARD_DEESC = frozenset({
                        "released_overshoot_risk",
                        "released_afterheat_sufficient",
                    })
                    _SOFT_DEESC = frozenset({"released_tpi_sufficient"})
                    # PBH4 F3: a (hard or soft) de-escalation is a TRANSITION that ends once the
                    # offset is removed. The released state used to short-circuit every later
                    # cycle ("deescalation_*" forever), so one early release blocked ALL future
                    # boost until restart. Once nothing is left to remove the episode is over
                    # (its completed-episode binding still blocks a same-episode re-boost) and
                    # evaluation continues normally for the next episode.
                    _off_left = float(_bm_soft._state.applied_offset_c or 0.0)
                    if _slc in _HARD_DEESC and _off_left > 0.0:
                        _bm_soft.update_deescalation_offset(0.0)
                        recommendation["_boost_rejection_reason"] = "deescalation_hard"
                        return  # hard: boost fully removed in this cycle, no step-down
                    if _slc in _SOFT_DEESC and _off_left > 0.0:
                        _cur_off = _off_left
                        _step = getattr(_bm_soft._params, "deescalation_soft_step_c", 0.5)
                        _new_off = max(0.0, _cur_off - _step)
                        if _new_off > 0.0:
                            _bm_soft.update_deescalation_offset(_new_off)
                            recommendation["tpi_baseline_setpoint"] = float(setpoint)
                            recommendation["trv_setpoint"] = round(
                                float(setpoint) + _new_off, 4)
                            recommendation["_boost_applied_c"] = _new_off
                            recommendation["learning_boost_adjusted"] = True
                        else:
                            _bm_soft.update_deescalation_offset(0.0)
                            recommendation["_boost_rejection_reason"] = "deescalation_soft"
                        return  # no further boost during soft deescalation
            except Exception as err:
                self._record_error("soft_deescalation", err)
            # Cooldown guard: skip boost application during active cooldown period
            _model_cooldown = self._boost_model()
            if _model_cooldown is not None and _model_cooldown.cooldown_active(self._utcnow_iso()):
                recommendation["_boost_rejection_reason"] = "cooldown_active"
                return
            # Baseline = currently applied learning boost (not TPI offset reconstruction).
            # Anti-chatter compares against this: 0.0 when no boost active.
            baseline_offset = 0.0
            try:
                _bm = self._boost_model()
                if _bm is not None:
                    _lc = _bm._state.lifecycle.value if hasattr(
                        _bm._state.lifecycle, "value") else str(_bm._state.lifecycle)
                    if _lc in ("applied", "active"):
                        baseline_offset = float(_bm._state.applied_offset_c)
            except Exception:
                baseline_offset = max(0.0, float(setpoint) - float(target))
            zr = self._runtime._zone(self._zone)
            boost_pred = zr.last_predictions.get(PredictionType.BOOST_FACTOR)
            proposed = boost_pred.values.get("boost_factor") if boost_pred else None
            # B2b-bootstrap: the orchestrator calls predict() with a default context that
            # lacks device_prior_offset_c, so last_predictions holds the neutral 0.0 default.
            # When the activation readiness (already computed by _read_boost_activation_readiness_safe)
            # reports BOOTSTRAP state with a non-zero factor, use that authoritative factor instead
            # so the bootstrap prior reaches the control decision.
            # B2b-bootstrap: the orchestrator calls predict() with a default context that
            # lacks device_prior_offset_c, so last_predictions holds the neutral 0.0 default.
            # When the activation readiness (already computed by _read_boost_activation_readiness_safe)
            # reports BOOTSTRAP state with a non-zero factor, use that authoritative factor instead
            # so the bootstrap prior reaches the control decision.
            if proposed is None or proposed <= 0.0:
                _br = recommendation.get("_boost_readiness")
                if _br and _br.get("learning_readiness") == "bootstrap":
                    _cf = _br.get("current_factor_c")
                    if _cf is not None and float(_cf) > 0.0:
                        proposed = float(_cf)
            if proposed is None:
                recommendation["_boost_rejection_reason"] = "no_prediction"
                return
            recommendation["_boost_candidate_c"] = float(proposed)
            ctx = ControlContext(
                window_open=bool(recommendation.get("window_open")),
                heating_failure=bool(recommendation.get("heating_failure")),
                boost_runtime_limit=boost_runtime_limit,
                # Forward the boost authorization so ControlPolicy bypasses the shadow-mode
                # runtime gate and the confidence gate (BoostActivationReadiness is the authority).
                authorized_override=authorized_override)
            decision = self._runtime.control_decision(
                self._zone, ControlFeature.BOOST_OFFSET, baseline_offset, proposed,
                ConfidencePurpose.BOOST, context=ctx, unit="celsius_offset",
                model_version=getattr(boost_pred, "model_version", None),
                parameter_version=getattr(boost_pred, "parameter_version", None))
            # Full authority: apply any Learning decision (increase or decrease)
            if decision.applied and decision.final_value is not None:
                # Wire lifecycle: transition to APPLIED for episode tracking.
                # apply_lifecycle() returns False when episode binding blocks retry
                # (same episode that previously failed). In that case, skip the setpoint
                # update — the failed episode must not boost again in this context.
                _lifecycle_applied = False
                try:
                    model = self._boost_model()
                    if model is not None:
                        episode_id = str(getattr(zr, "last_decision_id", None) or "")
                        _lifecycle_applied = model.apply_lifecycle(
                            episode_id=episode_id,
                            applied_offset_c=decision.final_value,
                            base_target_c=float(target),
                            ts=self._utcnow_iso())
                    else:
                        _lifecycle_applied = True  # no model → no binding check → allow
                except Exception as err:
                    self._record_error("lifecycle_apply", err)
                    _lifecycle_applied = True  # error path → allow (fail open for heating)
                if _lifecycle_applied:
                    # Record context at boost-apply time for schedule-change detection.
                    # Updated every cycle boost is applied; compared next cycle to detect transitions.
                    self._boost_applied_comfort_time_utc = self._last_comfort_time_utc
                    # TPI authority: final = tpi_baseline_setpoint + learning_boost_offset.
                    # Preserve original TPI baseline for audit before overwriting.
                    recommendation["tpi_baseline_setpoint"] = float(setpoint)
                    recommendation["trv_setpoint"] = round(
                        float(setpoint) + decision.final_value, 4)
                    recommendation["_boost_applied_c"] = decision.final_value
                    recommendation["learning_boost_adjusted"] = True
                else:
                    recommendation["_boost_rejection_reason"] = "lifecycle_blocked"
            else:
                recommendation["_boost_rejection_reason"] = "guard_rejected"
        except Exception as err:
            self._record_error("control", err)

    def build_live_decision_pre_dispatch(
        self,
        recommendation: Mapping[str, Any],
        *,
        ts: Optional[str] = None,
    ) -> Optional[Any]:
        """Create pre-dispatch LiveDecisionRecord from the current recommendation.

        Called after ``adjust_recommendation_safe()`` but before actual HA dispatch.
        Returns an immutable record; the caller must add dispatch fields via
        ``dataclasses.replace()`` after dispatch and then pass the completed record
        to ``compute_decision_trace_safe()``.  Returns None if the shadow is disabled
        or an internal error occurs — never raises.
        """
        if not self._enabled:
            return None
        try:
            from ..decision.contracts import LiveDecisionRecord
            from ..contracts import PredictionType as _PT
            zr = self._runtime._zone(self._zone)
            decision_id = getattr(zr, "last_decision_id", None)
            _tpi_diag = recommendation.get("tpi_coef_diag") or {}
            boost_applied = bool(recommendation.get("learning_boost_adjusted"))
            baseline_sp = (
                recommendation.get("tpi_baseline_setpoint")
                if boost_applied
                else recommendation.get("trv_setpoint")
            )
            mode_str = "control" if self._runtime.control_enabled else "shadow"
            # Onset delay — read from current predictions (same source as resolver path)
            onset_delay_min: Optional[float] = None
            onset_delay_source: Optional[str] = None
            try:
                _last_preds = getattr(zr, "last_predictions", {}) or {}
                _od_pred = _last_preds.get(_PT.ONSET_DELAY)
                if _od_pred is not None:
                    _od_fb = getattr(_od_pred, "fallback_used", True)
                    _od_conf = float(getattr(_od_pred, "confidence", 0.0) or 0.0)
                    if not _od_fb and _od_conf >= self._PREHEAT_MIN_CONFIDENCE:
                        onset_delay_min = float(
                            _od_pred.values.get("onset_delay", 0.0) or 0.0)
                        onset_delay_source = "valid"
                    else:
                        onset_delay_min = self._ONSET_DELAY_PRIOR_MIN
                        onset_delay_source = "cold_start_prior"
            except Exception:
                pass
            return LiveDecisionRecord(
                decision_id=decision_id,
                zone_id=self._zone,
                ts=ts or self._utcnow_iso(),
                mode=mode_str,
                baseline_setpoint_c=(float(baseline_sp) if baseline_sp is not None else None),
                final_setpoint_c=(float(recommendation["trv_setpoint"])
                                  if recommendation.get("trv_setpoint") is not None else None),
                boost_applied=boost_applied,
                boost_candidate_c=(float(recommendation["_boost_candidate_c"])
                                   if recommendation.get("_boost_candidate_c") is not None
                                   else None),
                boost_applied_c=(float(recommendation["_boost_applied_c"])
                                 if recommendation.get("_boost_applied_c") is not None
                                 else None),
                boost_rejected_reason=recommendation.get("_boost_rejection_reason"),
                preheat_minutes=float(recommendation.get("preheat_minutes") or 0.0),
                preheat_status=recommendation.get("preheat_status"),
                heat_rate_c_per_h=_tpi_diag.get("heat_rate_c_per_h"),
                heat_rate_confidence=_tpi_diag.get("hr_confidence"),
                heat_rate_source=recommendation.get("tpi_coef_source"),
                onset_delay_min=onset_delay_min,
                onset_delay_source=onset_delay_source,
            )
        except Exception as err:
            self._record_error("live_decision_record", err)
            return None

    def enrich_live_decision_pre_dispatch(
        self,
        record: Any,
        recommendation: Mapping[str, Any],
    ) -> Optional[Any]:
        """Enrich a coordinator-built baseline LiveDecisionRecord with Learning-specific fields.

        Adds ``decision_id`` from the zone lifecycle and ``onset_delay`` from Learning
        predictions.  Returns the enriched record (via ``dataclasses.replace``), or
        the original record unchanged if enrichment fails.  Never raises.
        """
        if not self._enabled or record is None:
            return record
        try:
            import dataclasses as _dc
            from ..contracts import PredictionType as _PT
            zr = self._runtime._zone(self._zone)
            _learning_decision_id = getattr(zr, "last_decision_id", None)
            # Only override the coordinator's baseline decision_id when Learning has generated one.
            # Overwriting with None would lose the coordinator-generated ID.
            decision_id = _learning_decision_id if _learning_decision_id is not None else record.decision_id
            onset_delay_min: Optional[float] = None
            onset_delay_source: Optional[str] = None
            try:
                _last_preds = getattr(zr, "last_predictions", {}) or {}
                _od_pred = _last_preds.get(_PT.ONSET_DELAY)
                if _od_pred is not None:
                    _od_fb = getattr(_od_pred, "fallback_used", True)
                    _od_conf = float(getattr(_od_pred, "confidence", 0.0) or 0.0)
                    if not _od_fb and _od_conf >= self._PREHEAT_MIN_CONFIDENCE:
                        onset_delay_min = float(
                            _od_pred.values.get("onset_delay", 0.0) or 0.0)
                        onset_delay_source = "valid"
                    else:
                        onset_delay_min = self._ONSET_DELAY_PRIOR_MIN
                        onset_delay_source = "cold_start_prior"
            except Exception:
                pass
            return _dc.replace(
                record,
                decision_id=decision_id,
                onset_delay_min=onset_delay_min,
                onset_delay_source=onset_delay_source,
            )
        except Exception as err:
            self._record_error("enrich_live_decision", err)
            return record  # return original record, not None

    def _build_trace_from_live_record(
        self,
        record: Any,
        recommendation: Mapping[str, Any],
        *,
        ts: Optional[str] = None,
    ) -> Any:
        """Derive DecisionTrace from the authoritative live record — no resolver re-run."""
        from ..decision.contracts import (
            DecisionTrace, DecisionTraceEntry,
            DecisionReason, FallbackReason, DecisionMode,
        )

        boost_applied = record.boost_applied
        boost_applied_c = record.boost_applied_c or 0.0
        boost_candidate = record.boost_candidate_c
        boost_rejected = record.boost_rejected_reason

        boost_entry = DecisionTraceEntry(
            feature="boost_offset",
            baseline_value=0.0,
            learning_value=boost_candidate,
            final_value=boost_applied_c if boost_applied else 0.0,
            applied=boost_applied,
            reason=(DecisionReason.LEARNING_APPLIED.value if boost_applied
                    else (boost_rejected or DecisionReason.BASELINE.value)),
            fallback_reason=(FallbackReason.NONE.value if boost_applied
                             else FallbackReason.GUARD_BLOCKED.value),
            confidence=None,
            clamp_applied=0.0,
        )

        preheat_min = record.preheat_minutes
        preheat_status = record.preheat_status
        preheat_is_learning = preheat_status in ("valid", "valid_hl_prior")
        preheat_entry = DecisionTraceEntry(
            feature="preheat_start",
            baseline_value=recommendation.get("preheat_baseline_minutes"),
            learning_value=preheat_min if preheat_is_learning else None,
            final_value=preheat_min,
            applied=preheat_min > 0.0,
            reason=("learning_applied" if preheat_is_learning else "deterministic_baseline"),
            fallback_reason=("none" if preheat_is_learning else "shadow_mode"),
            confidence=record.heat_rate_confidence,
            clamp_applied=0.0,
        )

        reason_codes: list[str] = []
        if boost_applied:
            reason_codes.append(DecisionReason.LEARNING_APPLIED.value)
        if boost_rejected:
            reason_codes.append(boost_rejected)
        if not boost_applied and not boost_rejected:
            reason_codes.append(DecisionReason.BASELINE.value)

        mode_str = (DecisionMode.CONTROL.value if self._runtime.control_enabled
                    else DecisionMode.SHADOW.value)

        onset_delay = record.onset_delay_min
        room_heat_dur: Optional[float] = None
        if onset_delay is not None:
            room_heat_dur = max(0.0, preheat_min - onset_delay)

        return DecisionTrace(
            zone_id=record.zone_id,
            ts=ts or record.ts,
            mode=mode_str,
            decision_id=record.decision_id,
            baseline_setpoint_c=record.baseline_setpoint_c,
            final_setpoint_c=record.final_setpoint_c,
            applied_any=boost_applied,
            entries=(boost_entry, preheat_entry),
            reason_codes=tuple(sorted(set(reason_codes))),
            preheat_minutes_learning=preheat_min if preheat_is_learning else None,
            preheat_status=preheat_status,
            preheat_baseline_minutes=recommendation.get("preheat_baseline_minutes"),
            selected_preheat_min=preheat_min,
            heat_rate_c_per_h=record.heat_rate_c_per_h,
            heat_rate_confidence=record.heat_rate_confidence,
            heat_rate_status=record.heat_rate_source,
            effective_onset_delay_min=onset_delay or 0.0,
            onset_delay_source=record.onset_delay_source,
            onset_delay_status=record.onset_delay_source,
            effective_room_heating_duration_min=room_heat_dur,
            preheat_command_lead_time_min=preheat_min,
            boost_offset_c_applied=boost_applied_c if boost_applied else None,
            boost_offset_requested_c=boost_candidate,
            boost_rejected_reason=boost_rejected,
            final_device_setpoint_c=(record.dispatch_setpoint_c
                                      if record.dispatch_setpoint_c is not None
                                      else record.final_setpoint_c),
        )

    def emit_boost_authority_status_safe(self, recommendation: dict) -> None:
        """B2b-3c: authoritatively emit the three-state boost evaluation for THIS decision.

        Runs every cycle (SHADOW and CONTROL), after ``adjust_recommendation_safe``. The
        single source of truth for whether a boost was applied / evaluated-not-applied /
        not-evaluated. ``0.0`` (evaluated, authoritatively no boost) is never collapsed to
        ``None`` (not evaluated). Never raises; never changes a dispatched value.

        Sets ``_boost_applied_c`` and ``_boost_evaluation_status``; preserves any rejection
        reason already recorded by the CONTROL applier (e.g. ``direct_valve``).
        """
        from ..decision.contracts import BoostEvaluationStatus as _BES
        try:
            # Learning disabled / authority not reachable -> boost was NOT evaluated.
            if not self._enabled:
                recommendation["_boost_applied_c"] = None
                recommendation["_boost_evaluation_status"] = _BES.NOT_EVALUATED.value
                return
            applied = recommendation.get("_boost_applied_c")
            # An applied boost (CONTROL path wrote a positive offset) -> APPLIED.
            if applied is not None and float(applied) > 0.0:
                recommendation["_boost_evaluation_status"] = _BES.APPLIED.value
                return
            target = recommendation.get("effective_target")
            if target is None:
                target = recommendation.get("adjusted_target")
            setpoint = recommendation.get("trv_setpoint")
            # Required runtime data missing -> no authoritative statement -> NOT_EVALUATED.
            if target is None or setpoint is None:
                recommendation["_boost_applied_c"] = None
                recommendation["_boost_evaluation_status"] = _BES.NOT_EVALUATED.value
                return
            # Direct-valve: an additive °C boost is not applicable; the authority evaluated
            # it and authoritatively applied no boost (§7).
            if recommendation.get("tpi_valve_direct"):
                recommendation["_boost_applied_c"] = 0.0
                recommendation["_boost_evaluation_status"] = _BES.EVALUATED_NOT_APPLIED.value
                if not recommendation.get("_boost_rejection_reason"):
                    recommendation["_boost_rejection_reason"] = "direct_valve"
                return
            # Heating decision in scope, no boost applied -> authoritatively 0.0.
            recommendation["_boost_applied_c"] = 0.0
            recommendation["_boost_evaluation_status"] = _BES.EVALUATED_NOT_APPLIED.value
        except Exception as err:
            self._record_error("boost_status", err)

    # ── Adaptive Boost Control Resolver ──────────────────────────────────────

    def _read_boost_activation_readiness_safe(
        self, recommendation: Mapping[str, Any]
    ) -> Optional["BoostActivationReadiness"]:
        """Read the BoostActivationReadiness from the BoostModel for the current context.

        Pure-on-model-state: derived entirely from persisted model state plus current
        recommendation context.  Returns None on any error (never raises).
        """
        try:
            from ..models.boost import BoostPredictionContext
            model = self._boost_model()
            if model is None:
                return None
            target = recommendation.get("effective_target")
            if target is None:
                target = recommendation.get("adjusted_target")
            current = recommendation.get("current_temp")
            deficit = None
            if target is not None and current is not None:
                try:
                    deficit = max(0.0, float(target) - float(current))
                except (TypeError, ValueError):
                    pass
            # Control type from dispatch path
            ctrl_type = "direct_valve" if recommendation.get("tpi_valve_direct") else "setpoint"
            # Collect runtime blocking confounders
            blocking: list[str] = []
            if recommendation.get("window_open"):
                blocking.append("window_open")
            if recommendation.get("heating_failure"):
                blocking.append("heating_failure")
            preheat_active = bool(recommendation.get("preheat_minutes", 0))
            decision_type_str = "preheat" if preheat_active else "normal"
            # B2b-bootstrap: read zone-configured device prior from recommendation so
            # the bootstrap path in BoostModel can allow initial controlled trials.
            _bsp = recommendation.get("boost_bootstrap_prior_c")
            _device_prior = float(_bsp) if _bsp and float(_bsp) > 0.0 else None
            ctx = BoostPredictionContext(
                start_deficit_c=deficit,
                decision_type=decision_type_str,
                control_type=ctrl_type,
                blocking_reasons=tuple(blocking),
                now_ts=self._utcnow_iso(),
                device_prior_offset_c=_device_prior,
            )
            return model.activation_readiness(ctx)
        except Exception as err:
            self._record_error("activation_readiness", err)
            return None

    def resolve_adaptive_boost_control(
        self,
        recommendation: dict,
        *,
        learning_mode_on: bool,
        active_control_on: bool,
        restore_pending: bool = False,
        boost_runtime_limit: Optional[float] = None,
    ) -> "AdaptiveBoostControlResult":
        """Central adaptive boost resolver. Restore barrier → double gate → readiness → inner safety gates.

        The ONLY production entry point for real boost control.  Returns a fully typed
        result for provenance; sets diagnostic keys on ``recommendation``.  Never raises.

        Gate order (strict):
          0. Restore barrier  (active_control RestoreEntity initialized)
          1. Learning mode ON  (cfg learning_enabled + Learning enabled)
          2. Active Control ON (coordinator _active_control)
          3. Mixed-control zone check
          3.5. Pre-dispatch device availability
          4. BoostActivationReadiness.eligibility == True AND factor_usable == True
          5. Inner safety gates (adjust_recommendation_safe) — hard/soft/cooldown/policy
        """
        _ZERO = AdaptiveBoostControlResult(
            requested_boost_offset_c=None, approved_boost_offset_c=0.0,
            applied_boost_offset_c=0.0, boost_allowed=False,
            selected_scope=None, eligibility_reason="not_evaluated",
            blocking_reason=None, release_reason=None, clamp_applied=False,
            source_decision_id=None,
        )

        def _blocked(reason: str, *, scope: Optional[str] = None,
                     release: bool = False) -> AdaptiveBoostControlResult:
            if release:
                self._release_boost_lifecycle_safe(reason)
            recommendation["_boost_rejection_reason"] = reason
            return AdaptiveBoostControlResult(
                requested_boost_offset_c=None, approved_boost_offset_c=0.0,
                applied_boost_offset_c=0.0, boost_allowed=False,
                selected_scope=scope, eligibility_reason=reason,
                blocking_reason=reason,
                release_reason=reason if release else None,
                clamp_applied=False, source_decision_id=None,
            )

        try:
            # Gate 0: Restore initialization barrier.
            # Active Control RestoreEntity must have completed at least one restore/set
            # call.  Until then boost is blocked so no partial-restore cycle can
            # accidentally activate boost.  Learning mode is not part of the barrier:
            # it defaults to ON and the Learning switch applies its restored state
            # to the engine as soon as the entity is added.
            if restore_pending:
                return _blocked(BoostBlockReason.RESTORE_PENDING)

            # Gate 1: Learning mode (coordinator-side flag + Learning health)
            if not learning_mode_on or not self._enabled:
                return _blocked(BoostBlockReason.LEARNING_MODE_OFF, release=True)

            # Gate 2: Active Control
            if not active_control_on:
                return _blocked(BoostBlockReason.ACTIVE_CONTROL_OFF, release=True)

            # Gate 3: Mixed control zone — adaptive boost blocked conservatively.
            # A zone mixing setpoint-TRVs and direct-valve-TRVs cannot safely receive
            # a per-device split; the entire zone is blocked with a clear typed reason.
            if recommendation.get("zone_control_type") == "mixed":
                return _blocked(BoostBlockReason.MIXED_CONTROL_TYPES, release=True)

            # The adaptive setpoint already contains what Boost would add (AL3b).
            if recommendation.get("tpi_setpoint_adaptive"):
                return _blocked(BoostBlockReason.ADAPTIVE_SETPOINT, release=True)

            # Gate 3.5: Pre-dispatch device availability.
            # If any setpoint TRV was unavailable when the coordinator sampled states
            # before the resolver, boost is blocked for this cycle.  Prevents a partial
            # dispatch where some TRVs received the boosted setpoint and others did not.
            if recommendation.get("_setpoint_device_unavailable"):
                return _blocked(BoostBlockReason.DEVICE_UNAVAILABLE, release=True)

            # Gate 4: BoostActivationReadiness
            readiness = self._read_boost_activation_readiness_safe(recommendation)
            selected_scope = readiness.selected_scope if readiness is not None else "prior"
            if readiness is None or not readiness.eligibility or not readiness.factor_usable:
                reason = readiness.eligibility_reason if readiness is not None else "readiness_unavailable"
                self._release_boost_lifecycle_safe(reason)
                recommendation["_boost_rejection_reason"] = reason
                return AdaptiveBoostControlResult(
                    requested_boost_offset_c=None, approved_boost_offset_c=0.0,
                    applied_boost_offset_c=0.0, boost_allowed=False,
                    selected_scope=selected_scope, eligibility_reason=reason,
                    blocking_reason=reason, release_reason=reason,
                    clamp_applied=False, source_decision_id=None,
                )

            # AL2b: learned Boost evidence ages like every other learned value. A missing
            # timestamp is not judged here (a bootstrap trial has no evidence yet).
            if readiness.learning_readiness != "bootstrap":
                _age_ok, _age_reason = self.evidence_applicable("boost")
                if not _age_ok and _age_reason in ("stale", "future", "invalid"):
                    return _blocked(f"evidence_{_age_reason}", scope=selected_scope, release=True)

            # Gate 4 passed — emit readiness diagnostics on recommendation
            try:
                recommendation["_boost_readiness"] = readiness.to_dict()
            except Exception:
                pass

            # Inner gates: invoke adjust_recommendation_safe() with authorization.
            # authorized_override=True passes directly — no mutable flag lifecycle needed.
            self.adjust_recommendation_safe(
                recommendation, boost_runtime_limit=boost_runtime_limit,
                authorized_override=True)

            # Build typed result from what the inner method wrote
            inner_rejection = recommendation.get("_boost_rejection_reason")
            applied_c: float = float(recommendation.get("_boost_applied_c") or 0.0)
            candidate_c = recommendation.get("_boost_candidate_c")
            boost_applied = bool(recommendation.get("learning_boost_adjusted", False))
            approved_c: float = applied_c if boost_applied else 0.0

            clamp_applied = False
            if candidate_c is not None and applied_c > 0.0:
                try:
                    clamp_applied = abs(float(candidate_c) - applied_c) > 0.001
                except (TypeError, ValueError):
                    pass

            source_did: Optional[str] = None
            try:
                zr = self._runtime._zone(self._zone)
                _did = getattr(zr, "last_decision_id", None)
                source_did = str(_did) if _did is not None else None
            except Exception:
                pass

            return AdaptiveBoostControlResult(
                requested_boost_offset_c=(float(candidate_c)
                                          if candidate_c is not None else None),
                approved_boost_offset_c=approved_c,
                # None = pre-dispatch; actual applied truth lives in LiveDecisionRecord.
                # 0.0 when inner gates blocked the offset (definitely not applied).
                applied_boost_offset_c=None if boost_applied else 0.0,
                boost_allowed=True,
                selected_scope=selected_scope,
                eligibility_reason=readiness.eligibility_reason,
                blocking_reason=inner_rejection if not boost_applied else None,
                release_reason=None,
                clamp_applied=clamp_applied,
                source_decision_id=source_did,
                authorization_source="bootstrap_activation",
                bypassed_gates=(
                    "confidence", "reliability", "fallback_dominant", "prior_dominant"
                ),
            )
        except Exception as err:
            self._record_error("resolve_adaptive_boost", err)
            return _ZERO

    def compute_decision_trace_safe(self, recommendation: Mapping[str, Any], *,
                                    active_control: bool = False,
                                    ts: Optional[str] = None,
                                    live_record: Optional[Any] = None) -> None:
        """Produce a DecisionTrace for this coordinator cycle.

        The trace is derived from the authoritative ``LiveDecisionRecord`` the
        coordinator builds every cycle; without a live record there is nothing to
        trace. Never raises into the heating cycle.
        """
        if not self._enabled or live_record is None:
            return
        try:
            trace = self._build_trace_from_live_record(
                live_record, recommendation, ts=ts or self._utcnow_iso())
            trace_dict = trace.support_dict()
            # Enrich trace with TPI authority chain fields (for audit/debug)
            # These allow verification that Learning setpoint and TPI baseline are not mixed.
            # tpi_baseline_setpoint_c: written by adjust_recommendation_safe before boost.
            # Falls back to trv_setpoint in shadow mode (no boost → not overwritten).
            _tpi_diag = recommendation.get("tpi_coef_diag") or {}
            trace_dict.update({
                # decision_id: links this trace to the lifecycle capture and any outcome record.
                "decision_id": trace.decision_id,
                "comfort_target_c": recommendation.get("effective_target"),
                "tpi_duty_c": recommendation.get("tpi_duty_cycle"),
                "tpi_baseline_setpoint_c": (recommendation.get("tpi_baseline_setpoint")
                                            or recommendation.get("trv_setpoint")),
                "tpi_valve_direct": bool(recommendation.get("tpi_valve_direct", False)),
                # HeatLoss authority trace (Phase 19D — Variante B bounded adaptive heuristic)
                "tpi_coef_source": recommendation.get("tpi_coef_source"),
                # Coefficient authority chain: default → learned → blend → used
                "tpi_coef_int_default": _tpi_diag.get("coef_int_default"),
                "tpi_coef_int_learned": _tpi_diag.get("coef_int_learned"),
                "tpi_coef_blend_weight": _tpi_diag.get("blend_weight"),
                "tpi_coef_int_used": recommendation.get("tpi_coef_int"),
                "tpi_coef_ext_used": recommendation.get("tpi_coef_ext"),
                # Prediction values feeding the ratio
                "heat_rate_prediction_c_per_h": _tpi_diag.get("heat_rate_c_per_h"),
                "heat_loss_prediction_c_per_h": recommendation.get("tpi_hl_rate"),
                "heat_rate_confidence": _tpi_diag.get("hr_confidence"),
                "heat_loss_confidence": _tpi_diag.get("hl_confidence"),
                # Outdoor/context availability
                "tpi_outdoor_context_available": _tpi_diag.get("outdoor_context_available"),
                "tpi_relative_only": _tpi_diag.get("relative_only"),
                # Backward-compat alias (used by parity tests)
                "tpi_heat_loss_prediction_c_per_h": recommendation.get("tpi_hl_rate"),
                # Step-limiting transition audit fields (Phase 19D)
                "tpi_coef_int_candidate": _tpi_diag.get("coef_int_candidate"),
                "tpi_coef_int_previous": _tpi_diag.get("coef_int_previous"),
                "tpi_coef_transition_applied": _tpi_diag.get("transition_applied"),
                "tpi_coef_transition_reason": _tpi_diag.get("transition_reason"),
                "tpi_coef_max_step_up": _tpi_diag.get("coef_int_max_step_up"),
                "tpi_coef_max_step_down": _tpi_diag.get("coef_int_max_step_down"),
                # Duty-level transition audit
                "tpi_duty_previous": _tpi_diag.get("duty_previous"),
                "tpi_duty_candidate": _tpi_diag.get("duty_candidate"),
                "tpi_duty_used": _tpi_diag.get("duty_used"),
            })
            # Enrich trace with lifecycle diagnostics from BoostModel (not available in resolver)
            try:
                boost_model = self._boost_model()
                if boost_model is not None:
                    s = boost_model._state
                    ts_now = ts or self._utcnow_iso()
                    active_dur: Optional[float] = None
                    cooldown_rem: Optional[float] = None
                    from ..models.boost import BoostLifecycle
                    from datetime import datetime, timezone, timedelta
                    if s.lifecycle in (BoostLifecycle.APPLIED, BoostLifecycle.ACTIVE) \
                            and s.lifecycle_start_ts:
                        try:
                            start = datetime.fromisoformat(
                                s.lifecycle_start_ts.replace("Z", "+00:00"))
                            now_dt = datetime.fromisoformat(ts_now.replace("Z", "+00:00"))
                            active_dur = round((now_dt - start).total_seconds(), 1)
                        except Exception:
                            pass
                    if s.cooldown_until_ts:
                        try:
                            until_dt = datetime.fromisoformat(
                                s.cooldown_until_ts.replace("Z", "+00:00"))
                            now_dt2 = datetime.fromisoformat(ts_now.replace("Z", "+00:00"))
                            rem = (until_dt - now_dt2).total_seconds()
                            cooldown_rem = round(max(0.0, rem), 1)
                        except Exception:
                            pass
                    # Classify deescalation type from release reason.
                    # Overshoot/afterheat deescalation are HARD (immediate 0, same cycle).
                    # Only TPI sufficient is soft (step-down per cycle).
                    _release_reason = s.lifecycle_release_reason
                    _hard_reasons = frozenset({
                        "window_open", "heating_failure", "mode_change",
                        "target_reached", "manual_override",
                        "schedule_change", "timeout", "no_response", "overshoot",
                        "target_change",
                        "released_overshoot_risk", "released_afterheat_sufficient"})
                    _soft_reasons = frozenset({"released_tpi_sufficient"})
                    _deesc_type = None
                    if _release_reason in _hard_reasons:
                        _deesc_type = "hard"
                    elif _release_reason in _soft_reasons:
                        _deesc_type = "soft"
                    # Read afterheat prediction for trace enrichment
                    _afterheat_c: Optional[float] = None
                    _afterheat_status: Optional[str] = None
                    _afterheat_conf: Optional[float] = None
                    _boost_outcome_risk: Optional[bool] = None
                    try:
                        from ..contracts import PredictionType as _PT
                        _learning_preds = self._get_learning_predictions_for_zone()
                        _eo_pred = _learning_preds.get(_PT.EXPECTED_OVERSHOOT)
                        if _eo_pred is not None:
                            _afterheat_c = float(max(0.0,
                                _eo_pred.values.get("expected_overshoot", 0.0) or 0.0))
                            _afterheat_conf = float(getattr(_eo_pred, "confidence", 0.0) or 0.0)
                            _afterheat_status = (
                                "cold_start" if getattr(_eo_pred, "fallback_used", True)
                                else "learned")
                        else:
                            _afterheat_status = "unavailable"
                        _bo_pred = _learning_preds.get(_PT.BOOST_OUTCOME)
                        if _bo_pred is not None and not getattr(_bo_pred, "fallback_used", True):
                            _bo_ov = _bo_pred.values.get("expected_overshoot")
                            if _bo_ov is not None:
                                _boost_outcome_risk = float(_bo_ov) > 0.0
                    except Exception:
                        pass
                    # Remaining time to target from cached comfort_time_utc
                    _remaining_tgt_min: Optional[float] = None
                    if self._last_comfort_time_utc:
                        try:
                            from datetime import datetime
                            _c_dt = datetime.fromisoformat(
                                self._last_comfort_time_utc.replace("Z", "+00:00"))
                            _n_dt = datetime.fromisoformat(ts_now.replace("Z", "+00:00"))
                            _rem_s2 = (_c_dt - _n_dt).total_seconds()
                            if _rem_s2 > 0:
                                _remaining_tgt_min = round(_rem_s2 / 60.0, 1)
                        except Exception:
                            pass
                    # Current and new offset for trace
                    _new_off_c = float(recommendation.get("trv_setpoint", 0.0) or 0.0) - \
                        float(recommendation.get("tpi_baseline_setpoint") or
                              recommendation.get("trv_setpoint") or 0.0)
                    _params_soft = boost_model._params
                    trace_dict.update({
                        "boost_lifecycle_state": s.lifecycle.value,
                        "boost_episode_id": s.current_episode_id,
                        "boost_active_duration_s": active_dur,
                        "boost_max_duration_s": s.lifecycle_max_duration_s,
                        "boost_cooldown_remaining_s": cooldown_rem,
                        "boost_release_reason": _release_reason,
                        "boost_applied_offset_c": s.applied_offset_c,
                        "boost_failed_episode_id": s.last_failed_episode_id,
                        "boost_completed_episode_id": s.last_completed_episode_id,
                        "boost_deescalation_type": _deesc_type,
                        "boost_previous_offset_c": s.applied_offset_c,
                        "boost_new_offset_c": max(0.0, _new_off_c) if _new_off_c > 0 else 0.0,
                        "final_device_setpoint_c": recommendation.get("trv_setpoint"),
                        # Afterheat authority (EXPECTED_OVERSHOOT from AfterheatModel)
                        "afterheat_prediction_c": _afterheat_c,
                        "afterheat_prediction_status": _afterheat_status,
                        "afterheat_confidence": _afterheat_conf,
                        "expected_afterheat_c": _afterheat_c,  # alias
                        "boost_outcome_overshoot_risk": _boost_outcome_risk,
                        # TPI sufficiency time fields
                        "remaining_time_to_target_min": _remaining_tgt_min,
                        "tpi_sufficiency_safety_margin_min": getattr(
                            _params_soft, "deescalation_tpi_safety_margin_min", 5.0),
                    })
            except Exception:
                pass
            # D2-C1b: outdoor-conditioned Preheat-ONLY decision trace (additive, diagnostic).
            # These describe the Preheat DURATION decision only and are clearly distinct from
            # the published general HeatRate prediction/confidence above — they never replace
            # a published value. Sourced from the recommendation (same cycle). Privacy-safe:
            # only the status slug, the integer band, the duration-difference and the applied
            # bound — no entity/zone names, no raw readings.
            try:
                _cp = recommendation.get("preheat_conditioned") or {}
                trace_dict.update({
                    # existing D2-C1b fields (preserved)
                    "preheat_conditioned_status": _cp.get("status"),
                    "preheat_conditioned_band": _cp.get("band"),
                    "preheat_conditioned_raw_duration_diff_min": _cp.get("raw_duration_diff_min"),
                    "preheat_conditioned_applied_bound": _cp.get("applied_bound"),
                    # D2-C1c-A additive decision observability (same recommendation source)
                    "preheat_conditioned_available": _cp.get("available"),
                    "preheat_general_minutes": _cp.get("general_preheat_minutes"),
                    "preheat_conditioned_minutes_before_blend":
                        _cp.get("conditioned_preheat_minutes_before_blend"),
                    "preheat_selected_minutes": _cp.get("selected_preheat_minutes"),
                    "preheat_applied_duration_delta_minutes":
                        _cp.get("applied_duration_delta_minutes"),
                    "preheat_general_heat_rate_c_per_h": _cp.get("general_heat_rate_c_per_h"),
                    "preheat_conditioned_heat_rate_c_per_h":
                        _cp.get("conditioned_heat_rate_c_per_h"),
                    "preheat_general_confidence": _cp.get("general_confidence"),
                    "preheat_conditioned_confidence": _cp.get("conditioned_confidence"),
                    "preheat_conditioned_evidence_count": _cp.get("conditioned_evidence_count"),
                    "preheat_outdoor_source_available": _cp.get("outdoor_source_available"),
                    "preheat_outdoor_timestamp_liveness": _cp.get("outdoor_timestamp_liveness"),
                    "preheat_outdoor_freshness": _cp.get("outdoor_freshness"),
                    "preheat_outdoor_is_verified_fresh": _cp.get("is_verified_fresh"),
                })
            except Exception:
                pass
            self._last_trace = trace_dict
        except Exception as err:
            self._record_error("decision_trace", err)

    def clear_last_trace(self) -> None:
        """Clear the cached decision trace.

        Called by the coordinator when no authoritative live record is available
        for this cycle — prevents a stale trace from a prior cycle being read as
        current-cycle provenance.
        """
        self._last_trace = None

    @property
    def last_decision_trace(self) -> Optional[dict]:
        return self._last_trace

    def confidence_display_attributes(self) -> dict:
        """Legacy-shaped confidence breakdown sourced purely from Learning (display only)."""
        from ..decision.confidence_adapter import confidence_breakdown
        try:
            zr = self._runtime._zone(self._zone)
            counts = self._runtime.health().model_update_counts
            return confidence_breakdown(getattr(zr, "last_confidence", {}) or {},
                                        model_update_counts=counts)
        except Exception as err:
            self._record_error("confidence_attrs", err)
            return {}

    # Maps Read Gate rejection codes to user-facing forecast trust status strings.
    _TRUST_STATUS_MAP: dict = {
        "missing": "missing",
        "stale": "stale",
        "superseded": "superseded",
    }

    def read_forecast_trust_safe(self) -> tuple:
        """Read Learning FORECAST_TRUST (dimensionless reliability [0,1]) via validated Read Gate.

        Returns ``(trust, status)`` where:
        - ``trust``: 0.0 when unavailable / cold-start / invalid; float in [0,1] when valid.
        - ``status``: one of "valid", "not_available", "missing", "cold_start", "stale",
          "superseded", "invalid".

        Status "not_available" means the shadow is disabled or an internal error occurred.
        Status "cold_start" means a prior prediction exists but has no real evidence
        (``fallback_used=True``).

        In both unavailable and cold_start cases ``trust=0.0`` so the suppression formula
        ``1 – (1–raw)·trust = 1.0`` leaves heating fully unaffected — the local thermal
        path takes over without any invented high forecast confidence.

        Semantically distinct from FORECAST_BIAS – never mixed.
        """
        if not self._enabled:
            return 0.0, "not_available"
        try:
            from ..decision.runtime_adapter import validated_prediction_read, READ_OK
            zr = self._runtime._zone(self._zone)
            preds = getattr(zr, "last_predictions", {}) or {}
            trust_pred = preds.get(PredictionType.FORECAST_TRUST)
            if trust_pred is not None and getattr(trust_pred, "fallback_used", True):
                return 0.0, "cold_start"
            if trust_pred is not None and not self.evidence_applicable("forecast")[0]:  # PBH4 L7
                return 0.0, "stale"
            value, read_status = validated_prediction_read(
                preds,
                "forecast_trust",
                zone_id=self._zone,
                prediction_zone_id=self._zone,
                expected_unit="score",
            )
            if read_status == READ_OK and value is not None:
                return float(max(0.0, min(1.0, value))), "valid"
            return 0.0, self._TRUST_STATUS_MAP.get(read_status, "invalid")
        except Exception as err:
            self._record_error("forecast_trust_read", err)
        return 0.0, "not_available"

    def read_forecast_bias_safe(self) -> float:
        """Read Learning FORECAST_BIAS (signed °C error correction) via validated Read Gate.

        Semantically distinct from FORECAST_TRUST – never used as a reliability score.
        Returns 0.0°C when cold-start (fallback_used=True) or gate rejects.
        """
        if not self._enabled:
            return 0.0
        try:
            from ..decision.runtime_adapter import validated_prediction_read, READ_OK
            zr = self._runtime._zone(self._zone)
            preds = getattr(zr, "last_predictions", {}) or {}
            bias_pred = preds.get(PredictionType.FORECAST_BIAS)
            if bias_pred is not None and getattr(bias_pred, "fallback_used", True):
                return 0.0
            if bias_pred is not None and not self.evidence_applicable("forecast")[0]:  # PBH4 L7
                return 0.0
            value, status = validated_prediction_read(
                preds,
                "forecast_bias",
                zone_id=self._zone,
                prediction_zone_id=self._zone,
                expected_unit="celsius",
            )
            if status == READ_OK and value is not None:
                return float(value)
        except Exception as err:
            self._record_error("forecast_bias_read", err)
        return 0.0

    # ── Preheat / HeatRate read ──────────────────────────────────────────────
    # Minimum confidence for a HEAT_RATE prediction to contribute to preheat.
    _PREHEAT_MIN_CONFIDENCE: float = 0.35
    # Once applied, a value stays applied until its confidence falls below this. Without the
    # margin a confidence hovering around the gate switched the duration back and forth.
    # The threshold to START using a value is unchanged.
    _PREHEAT_KEEP_CONFIDENCE: float = 0.30
    # Onset delay cold-start PRIOR: TRV command → measurable room heating response.
    # This is a versionable prior, not a permanent truth.  Once ONSET_DELAY learning
    # accumulates evidence, read_onset_delay_safe() will return a learned value.
    # Context factors that WILL influence the learned delay (future implementation):
    #   - time bucket (morning vs afternoon)
    #   - prior setback depth and duration (deep overnight setback → longer lag)
    #   - outdoor temperature and wind (cold system → longer warm-up of pipes)
    #   - device type / zone context
    #   - schedule transition type (from night to morning vs from eco to comfort)
    _ONSET_DELAY_PRIOR_MIN: float = 5.0
    # Maximum onset delay admitted as valid (sanity gate for learned values).
    # Raised from 30 → 45 min to match OnsetDelayParameters.max_onset_delay_min:
    # real central-heating supply lags can reach 40+ min after deep overnight setbacks.
    _ONSET_DELAY_MAX_MIN: float = 45.0
    # Conservative room heating rate for the deterministic baseline (no LE needed).
    # 1.5 °C/h is intentionally slow: errs toward starting earlier, not later.
    # Real rooms typically heat at 2–4 °C/h; this under-estimates so the room is
    # warm ON TIME even for sluggish systems.  More aggressive than 0 (LE v1 cold
    # start), but NEVER invented — it's a principled physical prior.
    _DETERMINISTIC_HEAT_RATE_C_PER_H: float = 1.5
    # (The former _HEAT_LOSS_PRIOR_C_PER_H was removed in the D3 follow-up: since
    # HeatRate is the observed NET rise, preheat duration no longer subtracts a
    # heat-loss term, so a heat-loss prior is no longer needed. HEAT_LOSS_RATE is
    # still surfaced as a diagnostic value; it just never enters the duration math.)
    # Absolute maximum preheat allowed from Learning (prevents runaway early starts).
    _PREHEAT_MAX_MIN: float = 180.0
    # Minimum temperature deficit that justifies a preheat command (°C).
    _PREHEAT_MIN_DELTA_C: float = 0.5
    # Legacy alias kept for any external references; remove in v1.2
    _PREHEAT_FALLBACK_MIN: float = 60.0

    # ── D2-C1b: outdoor-conditioned Preheat activation (audited policy B) ────────
    # Preheat-ONLY. These gate when a learned, outdoor-conditioned HeatRate bucket may
    # nudge the Preheat DURATION. The conditioned prediction is computed locally and
    # NEVER written into zr.last_predictions, so published predictions / TPI / Boost /
    # TRV / shadow planning are unaffected (they all read the general-only published
    # HEAT_RATE). D3 is preserved: the conditioned rate is a NET rate and enters the
    # SAME duration arithmetic (no second HeatLoss subtraction).
    _CP_MIN_EVIDENCE: int = 10            # min conditioned bucket sample_count (gate 2)
    _CP_MIN_CONFIDENCE: float = 0.35      # min conditioned confidence, absolute (gate 2)
    _CP_FRESH_FUTURE_TOL_S: float = 120.0  # reject a source ts > 120 s in the future (gate 5)
    _CP_FRESH_MAX_AGE_S: float = 10800.0  # reject a source ts older than 3 h (gate 5)
    _CP_EDGE_GUARD_C: float = 0.5         # min distance from any bucket boundary (gate 6)
    _CP_STABILITY_MIN_S: float = 300.0    # min elapsed same-band time before activating (gate 7)
    # N3: max gap between two CONSECUTIVE qualifying observations for the stability streak
    # to remain continuous. This is a CONTINUITY threshold (it detects a no-read gap or a
    # suspended cycle), NOT a physical outdoor-measurement freshness guarantee — physical
    # freshness is never establishable from HA metadata (see classify_outdoor_freshness).
    # 600 s = 2x the nominal coordinator update cadence; a single missed cycle is tolerated,
    # a multi-cycle/multi-hour gap restarts the 300 s stability timer.
    _CP_MAX_OBS_GAP_S: float = 600.0
    _CP_BLEND_WEIGHT: float = 0.5         # fixed conditioned blend weight
    _CP_BOUND_LOWER_MIN: float = 10.0     # final blended duration >= A_general - 10 min
    _CP_BOUND_UPPER_MIN: float = 15.0     # final blended duration <= A_general + 15 min
    # Bucket band boundaries — MUST match HeatRateParameters.outdoor_buckets exactly.
    _CP_BUCKET_EDGES: tuple = (-10.0, -5.0, 0.0, 5.0, 10.0, 15.0)

    @classmethod
    def compute_deterministic_preheat_baseline(
        cls, current_temp: Optional[float], comfort_temp: float
    ) -> tuple:
        """Deterministic preheat baseline — no learning required.

        Inputs: ``current_temp`` (°C, may be None), ``comfort_temp`` (°C).

        Behaviour:
        - ``current_temp is None`` → ``(0.0, "unavailable")`` (cannot compute without sensor).
        - ``deficit ≤ _PREHEAT_MIN_DELTA_C`` → ``(0.0, "target_reached")``.
        - Otherwise: ``command_lead = room_heating + onset_prior`` where
          ``room_heating = deficit / _DETERMINISTIC_HEAT_RATE_C_PER_H × 60``.

        Conservative rate (1.5 °C/h) ensures the room is warm ON TIME for
        slow systems; fast rooms finish slightly early, which is safe.
        Result is capped at ``_PREHEAT_MAX_MIN``.

        TRV-only / no outdoor sensor: works identically (no outdoor input needed).
        """
        if current_temp is None:
            return 0.0, "unavailable"
        deficit = comfort_temp - current_temp
        if deficit <= cls._PREHEAT_MIN_DELTA_C:
            return 0.0, "target_reached"
        room_heating = (deficit / cls._DETERMINISTIC_HEAT_RATE_C_PER_H) * 60.0
        total = min(room_heating + cls._ONSET_DELAY_PRIOR_MIN, cls._PREHEAT_MAX_MIN)
        return round(total, 1), "deterministic_baseline"

    def read_onset_delay_safe(self) -> tuple:
        """Read Learning ONSET_DELAY (minutes): TRV command → measurable room response.

        Returns ``(delay_min, status)`` where status is:
        - ``"valid"``: learned value, confidence-gated.
        - ``"cold_start_prior"``: no evidence yet; returns ``_ONSET_DELAY_PRIOR_MIN``.
        - ``"not_available"``: shadow disabled.

        Context factors registered for future learning (not yet implemented):
        ``time_bucket``, ``setback_depth_c``, ``setback_duration_h``,
        ``outdoor_temp_c``, ``schedule_transition``, ``device_type``.
        These are tracked per episode and stored alongside onset_delay measurements
        so the model can learn situation-specific delays (e.g. morning after deep
        overnight setback is systematically longer than afternoon re-heat).
        """
        if not self._enabled:
            return self._ONSET_DELAY_PRIOR_MIN, "not_available"
        try:
            from ..contracts import PredictionType
            zr = self._runtime._zone(self._zone)
            preds = getattr(zr, "last_predictions", {}) or {}
            od_pred = preds.get(PredictionType.ONSET_DELAY)
            if od_pred is None:
                return self._ONSET_DELAY_PRIOR_MIN, "cold_start_prior"
            fallback_used = getattr(od_pred, "fallback_used", True)
            if fallback_used:
                return self._ONSET_DELAY_PRIOR_MIN, "cold_start_prior"
            confidence = float(getattr(od_pred, "confidence", 0.0) or 0.0)
            if not self._confidence_gate("onset_delay", confidence):
                return self._ONSET_DELAY_PRIOR_MIN, "cold_start_prior"
            if not self.evidence_applicable("onset_delay")[0]:  # PBH4 L7
                return self._ONSET_DELAY_PRIOR_MIN, "stale_evidence_prior"
            delay = float(od_pred.values.get("onset_delay", self._ONSET_DELAY_PRIOR_MIN) or self._ONSET_DELAY_PRIOR_MIN)
            delay = max(0.0, min(delay, self._ONSET_DELAY_MAX_MIN))
            return round(delay, 1), "valid"
        except Exception as err:
            self._record_error("onset_delay_read", err)
        return self._ONSET_DELAY_PRIOR_MIN, "cold_start_prior"

    def read_preheat_minutes_safe(
        self,
        current_temp: Optional[float],
        comfort_temp: float,
        *,
        outdoor_temp: Optional[float] = None,
        outdoor_source: Optional[str] = None,
        outdoor_last_updated: Optional[str] = None,
    ) -> tuple:
        """Read Learning preheat duration (command lead time in minutes).

        Returns ``(minutes, status)`` where:
        - ``minutes``: command lead time ≥ 0 (always the right value for the status).
        - ``status``: one of "valid", "low_confidence", "deterministic_baseline",
          "target_reached", "unavailable", "not_available".

        D2-C1b: ``outdoor_temp``/``outdoor_source``/``outdoor_last_updated`` come from the
        CURRENT ``weather_data`` via the coordinator (NOT the previous cycle's snapshot).
        When every audited activation gate passes, an outdoor-conditioned HeatRate
        prediction (computed LOCALLY — never written to ``zr.last_predictions``) nudges the
        DURATION only, bounded tightly around the general duration. The returned ``status``
        string is unchanged ("valid"/"valid_hl_prior"); activation detail is exposed
        additively via ``read_conditioned_preheat_diag()``. Published predictions, TPI,
        Boost, TRV and shadow planning are unaffected; D3 (no second HeatLoss subtraction)
        is preserved.

        Three semantically distinct durations are kept separate (A = B + C):
        - **A Command Lead Time**: returned ``minutes``
        - **B Effective Heating Onset Delay**: from ``read_onset_delay_safe()``
          (cold-start prior = 5 min; adaptive once evidence accumulates)
        - **C Effective Room Heating Duration**: ``deficit / net_heat_rate × 60``

        Fallback hierarchy (no LE v1 reads at any level):
        1. Learning valid prediction (status "valid") — adaptive, confidence-gated
        2. Learning low-confidence → deterministic baseline (status "deterministic_baseline")
        3. No Learning evidence → deterministic baseline (status "deterministic_baseline")
        4. No temperature data → (0.0, "unavailable")
        5. Target already reached → (0.0, "target_reached")
        6. Shadow disabled → deterministic baseline (status "deterministic_baseline")
        """
        if not self._enabled:
            # N1/N2: shadow disabled bypasses conditioned activation entirely.
            self._cp_abort("general:disabled")
            return self.compute_deterministic_preheat_baseline(current_temp, comfort_temp)
        try:
            from ..contracts import PredictionType
            zr = self._runtime._zone(self._zone)
            preds = getattr(zr, "last_predictions", {}) or {}

            hr_pred = preds.get(PredictionType.HEAT_RATE)
            hl_pred = preds.get(PredictionType.HEAT_LOSS_RATE)
            af_pred = preds.get(PredictionType.EXPECTED_OVERSHOOT)

            if hr_pred is None:
                self._cp_abort("general:no_prediction")
                return self.compute_deterministic_preheat_baseline(current_temp, comfort_temp)

            fallback_used = getattr(hr_pred, "fallback_used", True)
            confidence = float(getattr(hr_pred, "confidence", 0.0) or 0.0)
            heat_rate_c_per_h = float(hr_pred.values.get("heat_rate", 0.0) or 0.0)

            if fallback_used or heat_rate_c_per_h <= 0:
                self._cp_abort("general:hr_fallback")
                return self.compute_deterministic_preheat_baseline(current_temp, comfort_temp)

            # PBH4 L7: stale/future/invalid/missing HeatRate evidence must not drive preheat.
            _hr_ok, _hr_reason = self.evidence_applicable("heat_rate")
            if not _hr_ok:
                self._cp_abort(f"general:evidence_{_hr_reason}")
                return self.compute_deterministic_preheat_baseline(current_temp, comfort_temp)

            if current_temp is None:
                self._cp_abort("unavailable")
                return 0.0, "unavailable"

            deficit = comfort_temp - current_temp
            if deficit <= self._PREHEAT_MIN_DELTA_C:
                # N1: a long run of target_reached reads must NOT accumulate stability.
                self._cp_abort("target_reached")
                return 0.0, "target_reached"

            if not self._confidence_gate("heat_rate", confidence):
                self._cp_abort("general:low_confidence")
                return self.compute_deterministic_preheat_baseline(current_temp, comfort_temp)

            # HEAT_LOSS_RATE gate: whether the HL prediction is a learned, confident value
            # (vs the safe prior). D3: this now ONLY drives the diagnostic status
            # ("valid" vs "valid_hl_prior") — it does NOT enter the duration calculation,
            # because HeatRate is already the OBSERVED NET temperature rise (deg C/h over the
            # active heating phase, see HeatRateModel), i.e. the rise that remained AFTER the
            # room's simultaneous passive heat loss. Subtracting HEAT_LOSS_RATE again (the
            # previous ``heat_rate − heat_loss``) double-counted the loss and inflated the
            # preheat duration. The predicted room heating duration must use the net rate as-is.
            _hl_valid = (
                hl_pred is not None
                and not getattr(hl_pred, "fallback_used", True)
                and float(getattr(hl_pred, "confidence", 0.0) or 0.0) >= self._PREHEAT_MIN_CONFIDENCE
            )
            afterheat_c = float(
                af_pred.values.get("expected_overshoot", 0.0) if af_pred else 0.0) or 0.0
            # PBH4 L7: afterheat shortens the duration — only when its evidence is applicable.
            # AL2b: and only when it is learned and confident, like every other input here.
            if afterheat_c > 0.0 and (
                    getattr(af_pred, "fallback_used", True)
                    or not self._confidence_gate(
                        "afterheat", float(getattr(af_pred, "confidence", 0.0) or 0.0))
                    or not self.evidence_applicable("afterheat")[0]):
                afterheat_c = 0.0

            # baseline_min is deterministic (independent of the learned rate); compute it
            # once so the confidence-proportional cap below is identical for the general and
            # the conditioned duration. Computing it unconditionally does not change the
            # general result (it is only consumed inside the cap branch).
            baseline_min, _ = self.compute_deterministic_preheat_baseline(current_temp, comfort_temp)

            # Effective Room Heating Duration (C), for a given net rate + confidence:
            #   effective_rate = max(net learned heat rate, existing 0.2 C/h min-rate floor)
            #   effective_deficit = deficit − afterheat (afterheat covers part of the rise)
            #   C = effective_deficit / effective_rate × 60, then the existing
            #       confidence-proportional cap (0.35–0.6 band) and the 180-min clamp.
            # D3: no second HEAT_LOSS subtraction and no new outdoor adjustment.
            def _room_heating(rate: float, conf: float) -> float:
                effective_rate = max(rate, 0.2)
                effective_deficit = max(0.0, deficit - max(0.0, afterheat_c))
                rh = (effective_deficit / effective_rate) * 60.0
                if conf < 0.6:
                    conf_range = max(0.001, 0.6 - self._PREHEAT_MIN_CONFIDENCE)
                    t = max(0.0, min(1.0, (conf - self._PREHEAT_MIN_CONFIDENCE) / conf_range))
                    cap = baseline_min + t * (self._PREHEAT_MAX_MIN - baseline_min)
                    rh = min(rh, cap)
                return max(0.0, min(rh, self._PREHEAT_MAX_MIN))

            # Command Lead Time (A) = Room Heating Duration (C) + Onset Delay (B).
            # Onset delay comes from read_onset_delay_safe() — adaptive when learned,
            # otherwise returns the cold-start prior.  Never folded into heat rate.
            onset_delay, _ = self.read_onset_delay_safe()

            def _total(rate: float, conf: float) -> float:
                return min(_room_heating(rate, conf) + onset_delay, self._PREHEAT_MAX_MIN)

            # A_general — EXACT existing arithmetic (byte-identical general result).
            a_general = _total(heat_rate_c_per_h, confidence)

            # Diagnostic status (public, backward-compatible — field VALUES unchanged):
            # "valid" when HR AND HL are both learned, "valid_hl_prior" when HR is learned
            # but HL uses the safe prior. D3 NOTE: HL no longer affects the computed preheat
            # duration, so this distinction now reflects HL-prediction PROVENANCE only, not a
            # duration effect; it is retained unchanged to preserve compatibility for existing
            # consumers. A fallback must never be labelled "valid".
            _status = "valid" if _hl_valid else "valid_hl_prior"

            # D2-C1b: gate an outdoor-conditioned nudge to the DURATION only. Returns
            # ``a_general`` unchanged on any gate miss / error (never raises), so the general
            # path is the deterministic fallback. Status string is NOT changed by activation.
            total_min = self._conditioned_preheat_minutes(
                a_general=a_general, total_fn=_total, general_status=_status,
                general_heat_rate=heat_rate_c_per_h, general_confidence=confidence,
                outdoor_temp=outdoor_temp, outdoor_source=outdoor_source,
                outdoor_last_updated=outdoor_last_updated)
            return round(total_min, 1), _status
        except Exception as err:
            self._record_error("preheat_read", err)
        # N1/N2: an error before/while computing the conditioned nudge must also invalidate
        # the stability streak and clear the diagnostics (fail closed to the general path).
        self._cp_abort("general:error")
        return self.compute_deterministic_preheat_baseline(current_temp, comfort_temp)

    # ── D2-C1b: outdoor-conditioned Preheat activation (audited policy B) ────────

    def _cp_abort(self, status: str) -> None:
        """D2-C1b N1/N2: a Preheat path that bypasses conditioned activation (an early
        return such as target_reached / deterministic_baseline / general fallback /
        unavailable / low confidence / error) MUST invalidate the pending band-stability
        streak AND clear the activation diagnostics. Without this, a qualifying band seen
        before a long run of ineligible reads (e.g. hours of target_reached) could satisfy
        the 300 s elapsed-time rule on the first new eligible read, and a stale ``activated``
        diagnostic could outlive its decision. Session-scoped, per-zone, never persisted.
        Never raises.

        D2-C1c-A / audit N3: control-state reset (``_cp_reset_stability``) is SEPARATE from,
        and precedes, the fully-ISOLATED diagnostic store (``_cp_store_diag_safe``). So a
        diagnostic-template failure can neither escape ``read_preheat_minutes_safe`` nor leave
        the stability tracker unreset, and the outer exception handler never re-invokes a
        failing diagnostic helper on the control path. An aborted path did NOT evaluate the
        conditioned decision, so the snapshot is ``available = False`` with every decision
        field None; ``status`` still distinguishes the exact abort reason. Never raises."""
        self._cp_reset_stability()
        self._cp_store_diag_safe(status, available=False, facts=None,
                                 outdoor_source=None, outdoor_last_updated=None,
                                 gate_liveness=None)

    def _cp_reset_stability(self) -> None:
        """Control-state reset of the per-zone band-stability tracker. Pure field assignment
        — cannot raise and depends on NO diagnostic helper, so an observability failure can
        never reset or modify it. Clears all three markers (the early-return / failed-gate
        reset semantics, matching the D2-C1b _cp_abort / _reset_and behaviour)."""
        self._cp_band = None
        self._cp_band_first_ts = None
        self._cp_band_last_ts = None

    def _cp_store_diag_safe(self, status, *, available, facts, outdoor_source,
                            outdoor_last_updated, gate_liveness) -> None:
        """Build and store the conditioned-Preheat diagnostic snapshot, FULLY ISOLATED.

        Any failure (template construction, outdoor classification, coercion) is swallowed
        and replaced with a minimal safe snapshot — this method NEVER raises, NEVER touches
        control state and NEVER changes the returned Preheat duration. It is the ONLY place
        the diagnostic helpers (_cp_diag_template / _cp_outdoor_diag) are called, so those
        helpers are off the control path entirely.

        ``facts`` is a plain dict of already-computed control PRIMITIVES (never runtime
        objects); None on abort/error paths. ``gate_liveness`` is the ACTUAL gate-5 verdict
        captured where gate 5 ran, or None when gate 5 was not reached — liveness is then
        reported 'n/a' (not invented from a second clock read). Per-zone (instance state)."""
        try:
            diag = self._cp_diag_template()
            diag["status"] = status if isinstance(status, str) else "general:error"
            diag["available"] = bool(available)

            def _num(x, nd):
                if isinstance(x, bool) or not isinstance(x, (int, float)):
                    return None
                try:
                    xf = float(x)
                    return round(xf, nd) if math.isfinite(xf) else None
                except (TypeError, ValueError, OverflowError):
                    return None

            f = facts or {}
            _band = f.get("band")
            if isinstance(_band, int) and not isinstance(_band, bool):
                diag["band"] = _band
                diag["selected_outdoor_band"] = _band
            diag["general_heat_rate_c_per_h"] = _num(f.get("general_heat_rate"), 4)
            diag["general_confidence"] = _num(f.get("general_confidence"), 4)
            diag["general_preheat_minutes"] = _num(f.get("a_general"), 3)
            _sel = f.get("a_final")
            if _sel is None:
                _sel = f.get("a_general")
            diag["selected_preheat_minutes"] = _num(_sel, 1)
            if f.get("cond_rate") is not None:
                diag["conditioned_heat_rate_c_per_h"] = _num(f.get("cond_rate"), 4)
            if f.get("cond_conf") is not None:
                diag["conditioned_confidence"] = _num(f.get("cond_conf"), 4)
            _cn = f.get("cond_n")
            if isinstance(_cn, int) and not isinstance(_cn, bool):
                diag["conditioned_evidence"] = _cn
                diag["conditioned_evidence_count"] = _cn
            if f.get("a_cond") is not None:
                diag["conditioned_preheat_minutes_before_blend"] = _num(f.get("a_cond"), 3)
                if f.get("a_general") is not None:
                    _raw = _num(f["a_cond"] - f["a_general"], 3)
                    diag["raw_duration_diff_min"] = _raw          # legacy
                    diag["raw_duration_delta_minutes"] = _raw
            if f.get("a_final") is not None and f.get("a_general") is not None:
                diag["applied_duration_delta_minutes"] = _num(f["a_final"] - f["a_general"], 3)
            if isinstance(f.get("bound"), str):
                diag["applied_bound"] = f["bound"]
            # Outdoor observability — liveness ONLY from the captured gate verdict (single
            # clock read); classification is deterministic from the inputs.
            try:
                diag.update(self._cp_outdoor_diag(
                    outdoor_source, outdoor_last_updated, gate_liveness=gate_liveness))
            except Exception:
                pass
            self._last_conditioned_preheat = diag
        except Exception:
            # Absolute last resort: a minimal, non-stale snapshot. Still never raises.
            try:
                self._last_conditioned_preheat = {
                    "status": status if isinstance(status, str) else "general:error",
                    "available": False}
            except Exception:
                pass

    @staticmethod
    def _cp_diag_template() -> dict:
        """D2-C1c-A: the fixed key set for the conditioned-Preheat diagnostic snapshot.
        Every field defaults to None / unavailable so a snapshot NEVER carries stale values
        from a previous cycle and 'unavailable' (None) is always distinct from a real 0.0.
        Legacy D2-C1b keys (band / raw_duration_diff_min / conditioned_evidence) are retained
        alongside the richer public names for existing consumers (decision trace, tests)."""
        from .outdoor_freshness import OutdoorFreshness
        return {
            # legacy D2-C1b keys (preserved for existing consumers)
            "status": None, "band": None, "raw_duration_diff_min": None,
            "conditioned_evidence": None,
            # shared keys (public + legacy name identical)
            "applied_bound": None, "conditioned_confidence": None,
            # D2-C1c-A additive public fields
            "available": False,
            "selected_outdoor_band": None,
            "general_preheat_minutes": None,
            "conditioned_preheat_minutes_before_blend": None,
            "selected_preheat_minutes": None,
            "raw_duration_delta_minutes": None,
            "applied_duration_delta_minutes": None,
            "general_heat_rate_c_per_h": None,
            "conditioned_heat_rate_c_per_h": None,
            "general_confidence": None,
            "conditioned_evidence_count": None,
            "outdoor_source_available": False,
            "outdoor_timestamp_liveness": "n/a",
            "outdoor_freshness": OutdoorFreshness.UNKNOWN.value,
            "is_verified_fresh": False,
        }

    def read_conditioned_preheat_diag(self) -> dict:
        """D2-C1b/D2-C1c-A: additive, read-only diagnostics for the LAST conditioned-Preheat
        evaluation of THIS zone. Carries the actual current-cycle decision values captured at
        their calculation points (see _cp_diag_template for the full field set): the general
        and conditioned durations, the raw and applied duration deltas, the general and
        conditioned heat rates and confidences, the selected band, the applied bound, outdoor
        source availability, HA-state liveness verdict and freshness classification. Durations
        are in minutes; general/conditioned/delta fields are the RAW computed values rounded
        to 3 dp (NEVER reconstructed from the rounded selected value); ``selected_preheat_
        minutes`` is the control-returned value rounded to 0.1 min. Session-scoped, never
        persisted, no control effect. Never raises."""
        try:
            return dict(self._last_conditioned_preheat)
        except Exception:
            return dict(self._cp_diag_template(), status="inactive")

    def _cp_band_index(self, value: float) -> int:
        """Band index for an outdoor value over ``_CP_BUCKET_EDGES`` — mirrors
        ``HeatRateModel._bucket_index`` exactly (``idx += 1`` while ``value >= edge``)."""
        idx = 0
        for edge in self._CP_BUCKET_EDGES:
            if value >= edge:
                idx += 1
            else:
                break
        return idx

    def _cp_source_age_s(self, last_updated_iso: Optional[str]) -> Optional[float]:
        """Seconds between the ACTUAL Preheat read time (the controller's injected clock,
        ``_utcnow_iso``) and the outdoor source's HA ``last_updated`` timestamp. Positive =
        the timestamp is in the past. Returns None when the timestamp is missing/malformed
        or the two instants are not comparable (naive/aware mismatch). This is used ONLY to
        reject a dead/stuck source (gate 5); it never claims HA ``last_updated`` proves a
        physical measurement time. Never raises."""
        if not isinstance(last_updated_iso, str) or not last_updated_iso:
            return None
        from datetime import datetime
        try:
            lu = datetime.fromisoformat(last_updated_iso)
            now = datetime.fromisoformat(self._utcnow_iso())
            return (now - lu).total_seconds()
        except (TypeError, ValueError):
            return None

    def _cp_elapsed_s(self, first_iso: Optional[str], now_iso: Optional[str]) -> Optional[float]:
        """Elapsed seconds between two ISO instants (band-stability timer, gate 7).
        Uses elapsed TIME, not call count. Returns None if either is missing/malformed or
        incomparable. Never raises."""
        if not first_iso or not now_iso:
            return None
        from datetime import datetime
        try:
            a = datetime.fromisoformat(first_iso)
            b = datetime.fromisoformat(now_iso)
            return (b - a).total_seconds()
        except (TypeError, ValueError):
            return None

    def _cp_liveness_from_age(self, age_s: Optional[float]) -> str:
        """D2-C1c-A: map a source-timestamp age (seconds; from ``_cp_source_age_s``) to the
        SAME liveness verdict the D2-C1b gate 5 uses — ONE source of truth so the exported
        diagnostic can never diverge from the control gate. ``"missing"`` (no/malformed ts),
        ``"future"`` (more than _CP_FRESH_FUTURE_TOL_S ahead), ``"stale"`` (older than
        _CP_FRESH_MAX_AGE_S), else ``"live"``. Thresholds are the existing _CP_FRESH_*
        constants, unchanged. This is HA-state-timestamp liveness ONLY — it never certifies a
        physical measurement time. Never raises."""
        if age_s is None:
            return "missing"
        if age_s < -self._CP_FRESH_FUTURE_TOL_S:
            return "future"
        if age_s > self._CP_FRESH_MAX_AGE_S:
            return "stale"
        return "live"

    def _cp_outdoor_diag(self, outdoor_source, outdoor_last_updated, *,
                         gate_liveness=None) -> dict:
        """D2-C1c-A: current-cycle outdoor observability — source availability (the opaque
        token's PRESENCE only, never the entity id), the HA-state-timestamp liveness verdict,
        the freshness classification via the shared ``classify_outdoor_freshness`` pure
        classifier, and ``is_verified_fresh`` (always False: an HA state timestamp never
        certifies physical measurement freshness).

        ``gate_liveness`` is the verdict the control gate (gate 5) actually produced this
        cycle, passed in so the diagnostic reports the SAME verdict from the SAME single clock
        read — never a second, possibly-divergent read. When gate 5 was not reached
        (``gate_liveness`` None), liveness is 'n/a' (not invented). Reads only current-cycle
        inputs (never the previous snapshot). Never raises."""
        from .outdoor_freshness import OutdoorFreshness, classify_outdoor_freshness
        try:
            src_available = bool(isinstance(outdoor_source, str) and outdoor_source)
            liveness = gate_liveness if isinstance(gate_liveness, str) else "n/a"
            report = classify_outdoor_freshness(
                source=outdoor_source if src_available else None,
                ha_state_last_updated=(outdoor_last_updated
                                       if isinstance(outdoor_last_updated, str) else None))
            return {
                "outdoor_source_available": src_available,
                "outdoor_timestamp_liveness": liveness,
                "outdoor_freshness": report.freshness.value,
                "is_verified_fresh": bool(report.is_verified_fresh),
            }
        except Exception:
            return {"outdoor_source_available": False, "outdoor_timestamp_liveness": "n/a",
                    "outdoor_freshness": OutdoorFreshness.UNKNOWN.value,
                    "is_verified_fresh": False}

    def _conditioned_heat_rate_prediction(self, outdoor: float):
        """Compute a LOCAL outdoor-conditioned HeatRate prediction by driving the model with
        an outdoor context. NEVER written to ``zr.last_predictions`` and NEVER goes through
        the shared ``collect_predictions`` (which uses an empty context), so no published
        prediction / TPI / Boost / TRV / shadow value is affected. Returns the Prediction or
        None. Never raises."""
        try:
            zr = self._runtime._zone(self._zone)
            model = zr.orchestrator.models.get("heat_rate")
        except Exception:
            return None
        if model is None:
            return None
        predict = getattr(model, "predict_heat_rate", None) or getattr(model, "predict", None)
        if not callable(predict):
            return None
        from ..models.heat_rate import HeatRatePredictionContext
        ctx = HeatRatePredictionContext(
            outdoor_temp=Measurement(float(outdoor), DataQuality.OK))
        pred = predict(ctx)
        # AL2b: each outdoor band has its own age. Last winter's band must not be used
        # merely because the general rate was confirmed today.
        bucket = getattr(getattr(model, "_state", None), "buckets", {}).get(
            getattr(pred, "bucket", None))
        if bucket is not None:
            from ..models.base import assess_freshness
            if not assess_freshness(self._utcnow_iso(), bucket.last_update_ts).applicable:
                return None
        return pred

    def _conditioned_preheat_minutes(self, *, a_general: float, total_fn, general_status: str,
                                     general_heat_rate, general_confidence,
                                     outdoor_temp, outdoor_source, outdoor_last_updated) -> float:
        """Apply the audited policy-B activation gates and, only if ALL pass, blend the
        conditioned duration toward the general one within tight asymmetric bounds. Returns
        ``a_general`` unchanged on any gate miss or GENUINE control failure. Manages the
        session-scoped, per-zone band-stability hysteresis.

        Audit N3 — control / diagnostics separation: the CONTROL decision and the stability
        tracker are computed from plain primitives WITHOUT calling any diagnostic helper.
        Diagnostic capture happens only through ``_cp_store_diag_safe`` (fully isolated,
        never raises), invoked at each return via ``_finish``. Therefore a diagnostic-only
        failure (template / outdoor classification / coercion) can never change the returned
        duration or status, never reset the stability tracker, and never trigger the control
        fallback. The inner ``except`` below handles GENUINE control-calculation failures
        only (e.g. ``total_fn`` raising) — diagnostic helpers are not on that path."""
        # Control primitives accumulated for the (isolated) diagnostic capture. Plain values
        # only — never runtime objects. gate_liveness["v"] holds the ACTUAL gate-5 verdict
        # once gate 5 runs (None before), so the diagnostic reports the gate's own verdict
        # from one clock read and never invents a verdict for a gate that did not run.
        facts: dict = {"general_heat_rate": general_heat_rate,
                       "general_confidence": general_confidence, "a_general": a_general}
        gate_liveness = {"v": None}

        def _finish(status: str, value: float, available: bool) -> float:
            # Isolated diagnostic capture; NEVER raises, NEVER touches control state.
            self._cp_store_diag_safe(
                status, available=available, facts=facts, outdoor_source=outdoor_source,
                outdoor_last_updated=outdoor_last_updated, gate_liveness=gate_liveness["v"])
            return value

        def _reset_and(status: str) -> float:
            # failed-gate / band-change reset of the CONTROL stability tracker (all three
            # markers), then isolated capture. available=True: the conditioned decision WAS
            # evaluated this cycle (distinct from an early-return abort, which is False).
            self._cp_reset_stability()
            return _finish(status, a_general, True)

        try:
            # Gate 1: the general Preheat status must be valid / valid_hl_prior.
            if general_status not in ("valid", "valid_hl_prior"):
                return _reset_and("general:status")
            # Gate 3: outdoor temperature finite and plausible.
            from ...temperature_units import is_plausible_temperature_c
            if outdoor_temp is None or isinstance(outdoor_temp, bool) \
                    or not isinstance(outdoor_temp, (int, float)) \
                    or not math.isfinite(float(outdoor_temp)) \
                    or not is_plausible_temperature_c(float(outdoor_temp)):
                return _reset_and("general:outdoor_implausible")
            outdoor = float(outdoor_temp)
            # Gate 4: source must be a non-empty identifier.
            if not isinstance(outdoor_source, str) or not outdoor_source:
                return _reset_and("general:no_source")
            # Gate 5: live source timestamp (vs the actual Preheat read time), via the SHARED
            # liveness verdict. A missing / malformed ts, a ts > 120 s in the future, or a ts
            # older than 3 h -> general. last_updated is provenance ONLY — never certifies
            # physical freshness. The gate's verdict is captured for the diagnostic (one read).
            _liveness = self._cp_liveness_from_age(self._cp_source_age_s(outdoor_last_updated))
            gate_liveness["v"] = _liveness
            if _liveness != "live":
                return _reset_and(f"general:ts_{_liveness}")
            # Gate 6: edge guard — >= 0.5 C from EVERY bucket boundary.
            if any(abs(outdoor - edge) < self._CP_EDGE_GUARD_C
                   for edge in self._CP_BUCKET_EDGES):
                return _reset_and("general:edge_guard")
            band = self._cp_band_index(outdoor)
            facts["band"] = band
            # Gate 2: a usable, learned, confident conditioned-bucket prediction.
            cond = self._conditioned_heat_rate_prediction(outdoor)
            if cond is None:
                return _reset_and("general:no_model")
            cond_fallback = bool(getattr(cond, "fallback_used", True))
            cond_reasons = getattr(cond, "reason_codes", ()) or ()
            cond_n = int(getattr(cond, "evidence_count", 0) or 0)
            cond_conf = float(getattr(cond, "confidence", 0.0) or 0.0)
            try:
                cond_rate = float((cond.values or {}).get("heat_rate", 0.0) or 0.0)
            except Exception:
                cond_rate = 0.0
            facts["cond_rate"] = cond_rate
            facts["cond_conf"] = cond_conf
            facts["cond_n"] = cond_n
            if cond_fallback or "conditioned_bucket" not in cond_reasons \
                    or cond_n < self._CP_MIN_EVIDENCE \
                    or not math.isfinite(cond_conf) or cond_conf < self._CP_MIN_CONFIDENCE \
                    or not math.isfinite(cond_rate) or cond_rate <= 0.0:
                # ``not math.isfinite(cond_conf)`` is checked BEFORE the ``<`` comparison:
                # a NaN confidence makes ``cond_conf < MIN`` False and would otherwise slip
                # through the confidence floor.
                return _reset_and("general:cond_gate")
            # Gate 7: the same qualifying band must be stable for >= 300 s of elapsed time
            # (not call count). The streak is CONTINUOUS only while consecutive qualifying
            # observations are <= _CP_MAX_OBS_GAP_S apart (N3): a band change, a no-read gap
            # beyond that threshold, or any backward clock movement breaks continuity and
            # restarts the 300 s timer from the current observation. A process restart begins
            # with all _cp_* None, so it also re-stabilizes from scratch -> general meanwhile.
            now_iso = self._utcnow_iso()
            gap = (self._cp_elapsed_s(self._cp_band_last_ts, now_iso)
                   if self._cp_band_last_ts is not None else None)
            _continuous = (
                self._cp_band == band
                and self._cp_band_first_ts is not None
                and gap is not None
                and 0.0 <= gap <= self._CP_MAX_OBS_GAP_S)   # 0<= rejects backward clock
            if not _continuous:
                # (re)start the streak at THIS observation (band change / stale no-read gap /
                # backward clock / first observation).
                self._cp_band = band
                self._cp_band_first_ts = now_iso
                self._cp_band_last_ts = now_iso
                return _finish("general:stabilizing", a_general, True)
            # continuous streak: advance the last-observation marker, then check the minimum.
            self._cp_band_last_ts = now_iso
            elapsed = self._cp_elapsed_s(self._cp_band_first_ts, now_iso)
            if elapsed is None or elapsed < self._CP_STABILITY_MIN_S:
                return _finish("general:stabilizing", a_general, True)
            # ── all gates pass: compute the conditioned duration with the SAME arithmetic
            # (via total_fn) and blend toward it with a fixed 0.5 weight, then clamp into
            # the asymmetric [-10, +15] band around a_general, then the [0, 180] clamp.
            a_cond = total_fn(cond_rate, cond_conf)
            diff = a_cond - a_general
            a_blended = a_general + self._CP_BLEND_WEIGHT * diff
            lower = a_general - self._CP_BOUND_LOWER_MIN
            upper = a_general + self._CP_BOUND_UPPER_MIN
            if a_blended < lower:
                a_bounded, bound = lower, "lower"
            elif a_blended > upper:
                a_bounded, bound = upper, "upper"
            else:
                a_bounded, bound = a_blended, "none"
            a_final = max(0.0, min(a_bounded, self._PREHEAT_MAX_MIN))
            facts["a_cond"] = a_cond
            facts["a_final"] = a_final
            facts["bound"] = bound
            return _finish("activated", a_final, True)
        except Exception as err:
            # GENUINE control-calculation failure (NOT a diagnostic-only failure — diagnostic
            # helpers are isolated in _finish / _cp_store_diag_safe and never reach here).
            # Fail closed EXACTLY as the D2-C1b baseline: general duration + reset
            # _cp_band/_cp_band_first_ts ONLY. N4: _cp_band_last_ts is deliberately NOT
            # cleared here, matching the develop baseline — it is control-inert on this path
            # because continuity also requires _cp_band_first_ts (now None), so the next read
            # restarts regardless. Diagnostic capture is isolated (available=False).
            self._record_error("conditioned_preheat", err)
            self._cp_band = None
            self._cp_band_first_ts = None
            self._cp_store_diag_safe(
                "general:error", available=False, facts=None, outdoor_source=outdoor_source,
                outdoor_last_updated=outdoor_last_updated, gate_liveness=None)
            return a_general

    def read_outdoor_freshness_safe(self):
        """D2-C1a: observability-only outdoor-source freshness for the last cycle.

        Returns an ``OutdoorFreshnessReport`` (source, freshness verdict, HA state
        timestamp, verified-measurement timestamp). Purely diagnostic: it reads the
        last captured snapshot and classifies what is KNOWN, never inventing freshness
        from ``DataQuality.OK`` or an unchanged value, and never affects Preheat, TPI,
        regime or any control decision. Missing/unavailable source -> UNKNOWN. Never
        raises; falls back to an UNKNOWN report."""
        from .outdoor_freshness import (
            OutdoorFreshness,
            OutdoorFreshnessReport,
            classify_outdoor_freshness,
        )
        try:
            if not self._enabled:
                return OutdoorFreshnessReport(source=None, freshness=OutdoorFreshness.UNKNOWN)
            zr = self._runtime._zone(self._zone)
            snap = getattr(zr, "_last_snapshot", None)
            if snap is None:
                return OutdoorFreshnessReport(source=None, freshness=OutdoorFreshness.UNKNOWN)
            return classify_outdoor_freshness(
                source=getattr(snap, "outdoor_source", None),
                ha_state_last_updated=getattr(snap, "outdoor_last_updated", None))
        except Exception as err:
            self._record_error("outdoor_freshness_read", err)
            return OutdoorFreshnessReport(source=None, freshness=OutdoorFreshness.UNKNOWN)

    def read_heat_rate_safe(self) -> tuple:
        """Read Learning HEAT_RATE (°C/h) for display and diagnostics.

        Returns ``(rate_c_per_h, status)`` where:
        - ``rate_c_per_h``: 0.0 when unavailable / cold-start / invalid.
        - ``status``: one of "valid", "not_available", "cold_start", "low_confidence".

        Unit is always °C/h.  Callers needing °C/min must divide by 60.
        Only the effective room heating rate is returned; onset delay is NOT
        included in this rate and must never be included in heat-rate learning.
        """
        if not self._enabled:
            return 0.0, "not_available"
        try:
            from ..contracts import PredictionType
            zr = self._runtime._zone(self._zone)
            preds = getattr(zr, "last_predictions", {}) or {}
            hr_pred = preds.get(PredictionType.HEAT_RATE)
            if hr_pred is None:
                return 0.0, "cold_start"
            fallback_used = getattr(hr_pred, "fallback_used", True)
            if fallback_used:
                return 0.0, "cold_start"
            confidence = float(getattr(hr_pred, "confidence", 0.0) or 0.0)
            if confidence < self._PREHEAT_MIN_CONFIDENCE:
                return 0.0, "low_confidence"
            rate = float(hr_pred.values.get("heat_rate", 0.0) or 0.0)
            if rate <= 0:
                return 0.0, "cold_start"
            return rate, "valid"
        except Exception as err:
            self._record_error("heat_rate_read", err)
        return 0.0, "not_available"

    def read_heat_loss_rate_safe(self) -> tuple:
        """Read Learning HEAT_LOSS_RATE (°C/h) for display.

        Returns ``(rate_c_per_h, status)``.
        """
        if not self._enabled:
            return 0.0, "not_available"
        try:
            from ..contracts import PredictionType
            zr = self._runtime._zone(self._zone)
            preds = getattr(zr, "last_predictions", {}) or {}
            hl_pred = preds.get(PredictionType.HEAT_LOSS_RATE)
            if hl_pred is None:
                return 0.0, "cold_start"
            if getattr(hl_pred, "fallback_used", True):
                return 0.0, "cold_start"
            rate = float(hl_pred.values.get("heat_loss_rate", 0.0) or 0.0)
            if rate < 0:
                return 0.0, "cold_start"
            return rate, "valid"
        except Exception as err:
            self._record_error("heat_loss_rate_read", err)
        return 0.0, "not_available"

    # Confidence thresholds for the coef_int blend ramp:
    #   BLEND_MIN  = gate-6 threshold (blend weight = 0 → fully default)
    #   BLEND_FULL = confidence at which blend weight reaches 1 → fully learned
    _BLEND_FULL_CONFIDENCE: float = 0.80
    # Max blend weight when HeatLoss has no outdoor context (relative_only).
    # Without outdoor context the general rate averages all episodes across ΔT — it may
    # understate losses in cold weather and overstate them in mild weather.  Capping the
    # blend at 0.5 ensures the default coef_int always contributes at least 50 %.
    _BLEND_WEIGHT_RELATIVE_ONLY_CAP: float = 0.50

    def read_tpi_coefficients_safe(self) -> tuple:
        """Return Learning-derived TPI coefficients with blend diagnostics (5-tuple).

        Returns (coef_int_used, coef_ext, heat_loss_pred_or_none, status, diag) where:
          coef_int_used  — blended coef_int applied to compute_tpi()
          coef_ext       — TPI_COEF_EXT_DEFAULT (always static)
          heat_loss_pred — learned rate in °C/h, or None for all non-"valid_learning" statuses
          status         — gate result string (see below)
          diag           — dict with fields for trace/audit (never raises)

        Classification: Variante B — Bounded Adaptive Heuristic
        -------------------------------------------------------
        coef_int is derived as heat_loss_rate / heat_rate.  This is NOT a rigorous
        derivation of a proportional control gain from first principles.

        The steady-state analysis shows: to hold the room at target against a passive
        cooling rate of heat_loss_rate, the required duty is heat_loss_rate / heat_rate.
        Using this as coef_int implies "the duty needed per °C error scales with the
        same ratio as steady-state maintenance duty."  This is directionally correct —
        lossier rooms need more aggressive control — but conflates the steady-state
        operating point with the error-correction gain.  The two are related but not
        identical.

        Safeguards that make Variante B acceptable:
          - coef_int is clamped to [0.15, 1.2] (estimate_coefficients)
          - only applied when both models exceed confidence 0.35
          - linearly blended with TPI_COEF_INT_DEFAULT over confidence [0.35 → 0.80]
          - blend is capped at 0.50 when HeatLoss has no outdoor context (relative_only)
          - reverts to deterministic defaults on stale / invalid / error

        HeatLoss outdoor context
        ------------------------
        HEAT_LOSS_RATE may be learned from episodes at varying outdoor temperatures.
        When no outdoor sensor is available (relative_only = True in reason_codes),
        the general bucket averages episodes across all observed ΔT.  This rate is a
        valid local observation but may not generalize to the current outdoor condition.
        The blend cap (_BLEND_WEIGHT_RELATIVE_ONLY_CAP) limits TPI influence of
        context-unaware heat loss estimates.

        Physical units
        --------------
        heat_rate      [°C/h] — UNIT_C_PER_H, verified by Gate 4
        heat_loss_rate [°C/h] — UNIT_C_PER_H, verified by Gate 4
        coef_int       [dimensionless = °C/h / °C/h], acts as 1/°C in TPI formula
        coef_ext       [dimensionless], static TPI_COEF_EXT_DEFAULT

        coef_ext rationale (Variante A, static)
        ----------------------------------------
        HEAT_LOSS_RATE is not normalised by the indoor-outdoor delta at episode time.
        Deriving coef_ext = coef_int / 50 and then multiplying by (target − outdoor_now)
        would implicitly double-scale the outdoor effect.  The static default avoids this.
        For TRV-only setups without an outdoor sensor, compute_tpi() skips the ext term.

        Validity gates (sequential; first failure returns deterministic defaults + diag):
          1. shadow enabled                          → learning_disabled
          2. both predictions present                → prediction_missing
          3. neither prediction has fallback_used    → cold_start
          4. UNIT_C_PER_H for both quantities        → invalid_unit
          5. no "stale"/"superseded" in warnings     → stale_or_superseded
          6. min(hr_conf, hl_conf) >= 0.35           → low_confidence
          7. both rates finite and > 0               → invalid_value

        After all gates pass, coef_int_used is computed as:
          blend       = clamp((conf − 0.35) / (0.80 − 0.35), 0, 1)
          [if relative_only: blend = min(blend, 0.50)]
          coef_int_used = blend × coef_int_raw + (1 − blend) × TPI_COEF_INT_DEFAULT

        status values:
          "valid_learning"           — all gates passed; coef_int is Learning-adaptive (possibly blended)
          "prediction_missing"  — one or both predictions absent (gate 2)
          "cold_start"          — fallback_used == True; prior-based, not learned (gate 3)
          "invalid_unit"        — unit is not UNIT_C_PER_H (gate 4)
          "stale_or_superseded" — stale or superseded warning present (gate 5)
          "low_confidence"      — confidence below 0.35 (gate 6)
          "invalid_value"       — rate ≤ 0 or non-finite (gate 7)
          "learning_disabled"        — shadow disabled
          "not_available"       — unexpected runtime error

        Never reads LE v1 _heat_loss_ema.
        """
        from ...const import TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT, UNIT_C_PER_H
        _default_diag: dict = {
            "coef_int_default": TPI_COEF_INT_DEFAULT,
            "coef_int_candidate": TPI_COEF_INT_DEFAULT,  # gate failures: candidate = default
            "coef_int_learned": None, "blend_weight": 0.0,
            "relative_only": False, "outdoor_context_available": False,
            "heat_rate_c_per_h": None, "heat_loss_c_per_h": None,
            "hr_confidence": None, "hl_confidence": None,
        }
        if not self._enabled:
            return TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT, None, "learning_disabled", _default_diag
        try:
            from ..contracts import PredictionType
            zr = self._runtime._zone(self._zone)
            preds = getattr(zr, "last_predictions", {}) or {}
            hr_pred = preds.get(PredictionType.HEAT_RATE)
            hl_pred = preds.get(PredictionType.HEAT_LOSS_RATE)
            # Gate 2: both predictions present
            if hr_pred is None or hl_pred is None:
                return (TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT, None,
                        "prediction_missing", _default_diag)
            # Gate 3: not a fallback/cold-start prior
            if getattr(hr_pred, "fallback_used", True) or getattr(hl_pred, "fallback_used", True):
                return (TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT, None,
                        "cold_start", _default_diag)
            # Gate 4: unit must be exactly UNIT_C_PER_H (central contract)
            _hr_units = getattr(hr_pred, "units", {}) or {}
            _hl_units = getattr(hl_pred, "units", {}) or {}
            if _hr_units.get("heat_rate") != UNIT_C_PER_H \
                    or _hl_units.get("heat_loss_rate") != UNIT_C_PER_H:
                return (TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT, None,
                        "invalid_unit", _default_diag)
            # Gate 5: not stale or superseded
            _hr_warns = getattr(hr_pred, "warnings", ()) or ()
            _hl_warns = getattr(hl_pred, "warnings", ()) or ()
            if ("stale" in _hr_warns or "superseded" in _hr_warns
                    or "stale" in _hl_warns or "superseded" in _hl_warns):
                return (TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT, None,
                        "stale_or_superseded", _default_diag)
            # Gate 6: confidence above threshold (min of both)
            hr_conf = float(getattr(hr_pred, "confidence", 0.0) or 0.0)
            hl_conf = float(getattr(hl_pred, "confidence", 0.0) or 0.0)
            conf = min(hr_conf, hl_conf)
            if conf < self._PREHEAT_MIN_CONFIDENCE:
                return (TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT, None,
                        "low_confidence", {**_default_diag, "hr_confidence": hr_conf,
                                           "hl_confidence": hl_conf})
            # Gate 7: physically plausible, finite rates (nan/inf bypass <= 0 in Python)
            heat_rate = float(hr_pred.values.get("heat_rate", 0.0) or 0.0)
            heat_loss = float(hl_pred.values.get("heat_loss_rate", 0.0) or 0.0)
            if not (math.isfinite(heat_rate) and heat_rate > 0
                    and math.isfinite(heat_loss) and heat_loss > 0):
                return (TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT, None,
                        "invalid_value", {**_default_diag, "hr_confidence": hr_conf,
                                          "hl_confidence": hl_conf,
                                          "heat_rate_c_per_h": heat_rate,
                                          "heat_loss_c_per_h": heat_loss})
            # Outdoor context: HeatLoss learned without outdoor sensor cannot claim
            # full authority because the general rate mixes all episode ΔT values.
            _hl_reasons = getattr(hl_pred, "reason_codes", ()) or ()
            relative_only = "relative_only" in _hl_reasons \
                or "outdoor_temp" in (getattr(hl_pred, "missing_evidence", ()) or ())
            # Blend: linearly ramp from 0 (at gate-6 threshold) to 1 (at full confidence).
            # This prevents abrupt step change from default→learned at the threshold.
            blend = max(0.0, min(1.0,
                (conf - self._PREHEAT_MIN_CONFIDENCE)
                / max(0.001, self._BLEND_FULL_CONFIDENCE - self._PREHEAT_MIN_CONFIDENCE)))
            if relative_only:
                blend = min(blend, self._BLEND_WEIGHT_RELATIVE_ONLY_CAP)
            from ...tpi import estimate_coefficients
            coef_int_raw, _ = estimate_coefficients(heat_rate, heat_loss)
            coef_int_used = blend * coef_int_raw + (1.0 - blend) * TPI_COEF_INT_DEFAULT
            coef_ext = TPI_COEF_EXT_DEFAULT
            diag: dict = {
                "coef_int_default": TPI_COEF_INT_DEFAULT,
                "coef_int_candidate": round(coef_int_used, 4),  # blended; before coordinator smoothing
                "coef_int_learned": round(coef_int_raw, 4),
                "blend_weight": round(blend, 4),
                "relative_only": relative_only,
                "outdoor_context_available": not relative_only,
                "heat_rate_c_per_h": round(heat_rate, 4),
                "heat_loss_c_per_h": round(heat_loss, 4),
                "hr_confidence": round(hr_conf, 4),
                "hl_confidence": round(hl_conf, 4),
            }
            return coef_int_used, coef_ext, round(heat_loss, 4), "valid_learning", diag
        except Exception as err:
            self._record_error("tpi_coefficients_read", err)
        return TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT, None, "not_available", _default_diag

    async def async_save_if_due(self) -> None:
        if not self._enabled:
            return
        try:
            await self._runtime.async_save_if_due()
        except Exception as err:
            self._record_error("save", err)
        await self._async_save_episode_history_safe()
        await self._async_save_support_critical_events_safe()
        await self._async_save_research_daily_safe()

    async def async_flush(self) -> None:
        try:
            await self._runtime.async_flush()
        except Exception as err:
            self._record_error("flush", err)

    def block_all_persistence(self, reason: str) -> None:
        """Run without writing any Learning store for the rest of this session."""
        self._runtime._block_writes(reason)
        self._episode_store_blocked = True
        self._support_events_store_blocked = True
        self._research_store_blocked = True

    async def async_unload(self) -> None:
        self._enabled = False
        try:
            await self._runtime.async_unload()
        except Exception as err:
            self._record_error("unload", err)
        # Flush episode history (best-effort; saves if dirty)
        await self._async_save_episode_history_safe(flush=True)
        # Flush support critical events (best-effort; saves if dirty).
        # force=True: unload must not lose genuinely accumulated data
        # just because the debounce window hasn't elapsed yet.
        await self._async_save_support_critical_events_safe(force=True)
        # Flush research daily buckets (best-effort; saves if dirty).
        # force=True — same rationale as above.
        await self._async_save_research_daily_safe(force=True)

    def read_outcome_score_safe(self) -> tuple:
        """Read Learning outcome quality score (0–100 %) for display.

        Returns ``(score_pct, status)`` where:
        - ``score_pct``: float 0–100 when enough accepted outcome samples exist, else ``None``.
        - ``status``: "valid", "collecting_data", "cold_start", or "not_available".

        Requires at least ``_MIN_OUTCOME_DISPLAY_SAMPLES`` accepted samples before returning a
        score; fewer samples produce an unreliable average that must not be shown as a fact.
        Uses ``OutcomeModel.predict()`` — pure read, no side effects, no state mutation.
        """
        if not self._enabled:
            return None, "not_available"
        try:
            from ..models.outcome import OutcomePredictionContext
            zr = self._runtime._zone(self._zone)
            model = zr.orchestrator.models.get("outcome")
            if model is None:
                return None, "not_available"
            pred = model.predict(OutcomePredictionContext())
            if getattr(pred, "fallback_used", True):
                return None, "cold_start"
            evidence = getattr(pred, "evidence_count", 0) or 0
            if evidence < self._MIN_OUTCOME_DISPLAY_SAMPLES:
                return None, "collecting_data"
            quality = pred.values.get("outcome_quality")
            if quality is None:
                return None, "cold_start"
            return round(float(quality) * 100, 1), "valid"
        except Exception as err:
            self._record_error("outcome_score_read", err)
        return None, "not_available"

    def read_outcome_attributes_safe(self) -> dict:
        """Read Learning outcome diagnostics for entity extra_state_attributes.

        Pure read — no side effects, no state mutation.
        """
        if not self._enabled:
            return {"data_status": "not_available", "data_source": "current_learning_engine"}
        try:
            zr = self._runtime._zone(self._zone)
            model = zr.orchestrator.models.get("outcome")
            if model is None:
                return {"data_status": "not_available", "data_source": "current_learning_engine"}
            diag = model.diagnostics()
            sample_count = diag.sample_counts.get("general", 0)
            _min = self._MIN_OUTCOME_DISPLAY_SAMPLES
            if sample_count == 0:
                outcome_status = "cold_start"
            elif sample_count < _min:
                outcome_status = "collecting_data"
            elif sample_count < 5:
                outcome_status = "learning"
            else:
                outcome_status = "learned"
            attrs: dict = {
                "data_source": "current_learning_engine",
                "outcome_status": outcome_status,
                "sample_count": sample_count,
                "required_samples": _min,
                "reached_rate": diag.reached_rate,
                "timeout_rate": diag.timeout_rate,
                "overshoot_rate": diag.overshoot_rate,
                "last_update": diag.last_update_ts,
            }
            if sample_count < _min:
                attrs["reason"] = "insufficient_outcome_samples"
            return attrs
        except Exception as err:
            self._record_error("outcome_attrs_read", err)
        return {"data_status": "not_available", "data_source": "current_learning_engine"}

    # Minimum accepted outcome samples before the outcome score is displayed.
    # Fewer samples produce an unreliable average that must not be shown as a fact.
    _MIN_OUTCOME_DISPLAY_SAMPLES: int = 3

    def learning_progress_safe(self) -> tuple[float, dict]:
        """Learning progress from zone-specific real model updates (0.0-100.0 %, attributes).

        Delegates to the pure, calibrated ``compute_learning_progress()``
        (learning_progress.py) — see that module's docstring for the full
        rationale and the six weighted components (data volume, thermal
        regime coverage, situation diversity, clean-episode ratio, outcome
        validation, model confidence) plus the confounder penalty. This
        method's only job is to gather each model's REAL, already-tracked
        diagnostics/confidence into a ``ModelSignal`` per model — no new
        data is invented here.

        Only episode-driven model updates count toward ``accepted_updates``;
        bootstrap/prior-only state never contributes (a model with zero
        accepted updates is excluded from the confidence-average component).

        Returns ``(progress_pct, attributes)`` where ``progress_pct`` is 0.0
        when no real heating data has been accumulated yet.
        """
        if not self._enabled:
            from .learning_progress import cold_learning_progress_result
            return 0.0, {**cold_learning_progress_result("no_completed_episodes_yet"), "reason": "learning_disabled"}
        try:
            from .learning_progress import ModelSignal, compute_learning_progress

            zr = self._runtime._zone(self._zone)
            counts = dict(zr.model_update_counts)

            signals: dict[str, Any] = {}
            for model_name in ("heat_rate", "heat_loss", "afterheat", "outcome", "onset_delay"):
                accepted = counts.get(model_name, 0)
                sample_counts: dict = {}
                rejection_counts: dict = {}
                outlier_counts: dict = {}
                confidence_value: Optional[float] = None
                general_data_quality: Optional[float] = None
                timeout_rate: Optional[float] = None
                overshoot_rate: Optional[float] = None
                partial_ratio: Optional[float] = None
                try:
                    model = zr.orchestrator.models.get(model_name)
                    if model is not None:
                        diag = model.diagnostics()
                        sample_counts = dict(getattr(diag, "sample_counts", None) or {})
                        rejection_counts = dict(getattr(diag, "rejection_counts", None) or {})
                        outlier_counts = dict(getattr(diag, "outlier_counts", None) or {})
                        if model_name == "outcome":
                            general_data_quality = getattr(diag, "general_data_quality", None)
                            timeout_rate = getattr(diag, "timeout_rate", None)
                            overshoot_rate = getattr(diag, "overshoot_rate", None)
                            fc, pc = getattr(diag, "full_partial", (0, 0))
                            partial_ratio = (pc / (fc + pc)) if (fc + pc) > 0 else 0.0
                        # Recomputed every call, regardless of accepted-this-cycle
                        # activity, so staleness (via now vs. the model's own
                        # last_update_ts) is always reflected — never gated on
                        # new evidence having just arrived.
                        confidence_value = model.confidence(now=self._utcnow_iso()).value
                except Exception:
                    pass  # a single model's diagnostics failure must not block the others
                signals[model_name] = ModelSignal(
                    accepted_updates=accepted,
                    sample_counts=sample_counts,
                    rejection_counts=rejection_counts,
                    outlier_counts=outlier_counts,
                    confidence_value=confidence_value,
                    general_data_quality=general_data_quality,
                    timeout_rate=timeout_rate,
                    overshoot_rate=overshoot_rate,
                    partial_ratio=partial_ratio,
                )

            progress_pct, attrs = compute_learning_progress(signals)
            self._maybe_record_research_daily_progress_sample_safe(progress_pct, attrs)
            return progress_pct, attrs
        except Exception as err:
            self._record_error("learning_progress", err)
            from .learning_progress import cold_learning_progress_result
            return 0.0, cold_learning_progress_result("calculation_error")

    @staticmethod
    def _iso_age_s(ts_iso: Optional[str], now_iso: str) -> Optional[float]:
        """Seconds between ``ts_iso`` and ``now_iso``, or None if unparseable.

        Read-only; relative age only (no absolute timestamp is surfaced)."""
        if not ts_iso:
            return None
        try:
            from datetime import datetime
            t = datetime.fromisoformat(str(ts_iso).replace("Z", "+00:00"))
            n = datetime.fromisoformat(str(now_iso).replace("Z", "+00:00"))
            return max(0.0, round((n - t).total_seconds(), 1))
        except Exception:
            return None

    def _zone_ro(self):
        """Non-creating zone lookup for diagnostics.

        Returns the existing per-zone runtime or None — unlike the runtime's
        own ``_zone()``, it never materialises a zone, so a diagnostics read
        before the first control cycle cannot create runtime state (no
        read-triggered mutation)."""
        try:
            return self._runtime._zones.get(self._zone)
        except Exception:
            return None

    def learning_model_detail_safe(self) -> dict:
        """Per-model learning detail for diagnostics. Read-only — never mutates
        model state (only reads diagnostics()/confidence(), which are pure) and
        never creates a zone runtime.

        Per model (heat_rate/heat_loss/afterheat/outcome/onset_delay):
        ``accepted_updates`` — cumulative accepted episode-driven updates, PERSISTED
        (survives restart); ``rejected_updates`` — completed episodes the model
        declined, SESSION-ONLY (reset on restart). Because the two have different
        scopes they are NOT a comparable ratio; a per-field ``counter_scopes``
        legend states this. ``sample_counts``/``rejection_counts``/``outlier_counts``
        are the model's own cumulative tallies from its persisted state;
        ``populated_buckets``/``confidence``/``last_update_age_s`` are derived
        reads. Returns ``available: False`` with ``reason`` when learning is
        disabled or the zone is not yet initialized."""
        try:
            if not self._enabled:
                return {"available": False, "reason": "learning_disabled", "models": {}}
            zr = self._zone_ro()
            if zr is None:
                return {"available": False, "reason": "zone_not_initialized", "models": {}}
            counts = dict(zr.model_update_counts)
            rejects = dict(getattr(zr, "model_reject_counts", {}) or {})
            now_iso = self._utcnow_iso()
            models: dict = {}
            for name in ("heat_rate", "heat_loss", "afterheat", "outcome", "onset_delay"):
                entry = {
                    "accepted_updates": int(counts.get(name, 0)),
                    "rejected_updates": int(rejects.get(name, 0)),
                    "sample_counts": {}, "rejection_counts": {}, "outlier_counts": {},
                    "populated_buckets": 0, "confidence": None, "last_update_age_s": None,
                }
                try:
                    model = zr.orchestrator.models.get(name)
                    if model is not None:
                        diag = model.diagnostics()
                        sc = dict(getattr(diag, "sample_counts", None) or {})
                        entry["sample_counts"] = sc
                        entry["rejection_counts"] = dict(getattr(diag, "rejection_counts", None) or {})
                        entry["outlier_counts"] = dict(getattr(diag, "outlier_counts", None) or {})
                        entry["populated_buckets"] = sum(
                            1 for v in sc.values() if isinstance(v, (int, float)) and v > 0)
                        entry["last_update_age_s"] = self._iso_age_s(
                            getattr(diag, "last_update_ts", None), now_iso)
                        entry["confidence"] = round(float(model.confidence(now=now_iso).value), 4)
                except Exception:
                    pass  # one model's diagnostics failure must not block the rest
                models[name] = entry
            return {
                "available": True,
                "models": models,
                "counter_scopes": {
                    "accepted_updates": "persisted_cumulative",
                    "rejected_updates": "session_since_restart",
                    "rejection_counts": "model_state_cumulative",
                },
            }
        except Exception as err:
            self._record_error("model_detail", err)
            return {"available": False, "models": {}}

    def builder_lifecycle_safe(self) -> dict:
        """Per-builder episode lifecycle tallies from the pipeline. Read-only;
        never creates a zone. All counts are SESSION-ONLY (reset on restart).

        Meaning of each tally (builder stage, NOT model acceptance):
        ``opened`` — an episode began; ``completed`` — an episode CLOSED as a
        valid episode (handed to the model, which may still reject it — see the
        per-model ``rejected_updates``, a separate stage); ``interrupted`` — an
        open episode was aborted by a disturbance (window/failure/reheat);
        ``rejected`` — an episode ended but was discarded as not valid enough to
        emit. So ``completed`` is builder-level production, not learning uptake."""
        try:
            if not self._enabled:
                return {"available": False, "reason": "learning_disabled", "builders": {}}
            zr = self._zone_ro()
            if zr is None:
                return {"available": False, "reason": "zone_not_initialized", "builders": {}}
            return {"available": True, "builders": zr.pipeline.builder_lifecycle_summary(),
                    "counter_scope": "session_since_restart"}
        except Exception as err:
            self._record_error("builder_lifecycle", err)
            return {"available": False, "builders": {}}

    def boost_effectiveness_safe(self) -> dict:
        """Boost learning/application diagnostics. Read-only; never creates a zone.

        ``bootstrap_credits``/``bootstrap_credits_remaining``/``general_samples``
        track cold-start graduation (from the boost model's persisted sample
        state). ``pending_observer`` counts the deferred post-reach observer
        lifecycle: ``opened`` when a REACHED episode starts observation,
        ``finalized`` EVERY time an observer resolves — whether by deadline OR by
        interruption — so ``finalized`` is NOT the count of successful learning
        updates, and ``interrupted`` is the subset that ended on a disturbance
        (window/failure/target change/supersede). ``proposed_attempts`` is the
        cumulative number of boost control decisions (applied + fallback), derived
        from the ledger's cumulative counters so it is NOT capped by the ledger's
        300-entry recent buffer. ``applied_count`` is how often the ControlPolicy
        APPLIED a learned/bootstrap offset to the setpoint — not a guarantee the
        boost measurably changed heating. All ledger-derived and pending_observer
        counts are SESSION-ONLY (reset on restart); the boost model's
        sample/rejection counts are persisted. ``prior_configured`` is added by
        the export layer (config, not visible to the runtime)."""
        try:
            if not self._enabled:
                return {"available": False, "reason": "learning_disabled"}
            zr = self._zone_ro()
            if zr is None:
                return {"available": False, "reason": "zone_not_initialized"}
            now_iso = self._utcnow_iso()
            sample_counts: dict = {}
            rejection_counts: dict = {}
            last_update_age_s = None
            bootstrap_credits = None
            general_samples = 0
            try:
                model = zr.orchestrator.models.get("boost")
                if model is not None:
                    diag = model.diagnostics()
                    sample_counts = dict(getattr(diag, "sample_counts", None) or {})
                    rejection_counts = dict(getattr(diag, "rejection_counts", None) or {})
                    last_update_age_s = self._iso_age_s(getattr(diag, "last_update_ts", None), now_iso)
                    general_samples = int(sample_counts.get("general", 0) or 0)
                    params = getattr(model, "_params", None)
                    bootstrap_credits = int(getattr(params, "bootstrap_credits", 0) or 0)
            except Exception:
                pass
            remaining = (max(0, bootstrap_credits - general_samples)
                         if bootstrap_credits is not None else None)
            ledger = zr.control_ledger.summary()
            # The ledger only ever records BOOST_OFFSET, so its totals are boost
            # totals. applied_counts/fallback_count are cumulative counters (NOT
            # the capped recent-entries buffer), so proposed = applied + fallback
            # is the true cumulative attempt count, uncapped by the 300 buffer.
            applied = sum(ledger.get("applied_counts", {}).values())
            fallback = int(ledger.get("fallback_count", 0))
            return {
                "available": True,
                "bootstrap_credits": bootstrap_credits,
                "bootstrap_credits_remaining": remaining,
                "general_samples": general_samples,
                "sample_counts": sample_counts,
                "rejection_counts": rejection_counts,
                "last_update_age_s": last_update_age_s,
                "proposed_attempts": int(applied) + fallback,
                "applied_count": int(applied),
                "fallback_count": fallback,
                "control_rejection_counts": {str(k): int(v)
                                             for k, v in ledger.get("rejection_counts", {}).items()},
                "pending_observer": {
                    "active": zr.pending_boost_outcome is not None,
                    "opened": int(getattr(zr, "pending_boost_opened", 0)),
                    "finalized": int(getattr(zr, "pending_boost_finalized", 0)),
                    "interrupted": int(getattr(zr, "pending_boost_interrupted", 0)),
                },
                "counter_scopes": {
                    "proposed_attempts": "session_cumulative_uncapped",
                    "applied_count": "session_cumulative",
                    "fallback_count": "session_cumulative",
                    "pending_observer": "session_since_restart",
                    "sample_counts": "model_state_cumulative",
                },
            }
        except Exception as err:
            self._record_error("boost_effectiveness", err)
            return {"available": False}

    def preheat_comparison_stats_safe(self) -> dict:
        """Open preheat shadow-comparison counts + age distribution. Read-only.

        These comparisons are predicted-vs-legacy snapshots that accumulate in a
        bounded buffer and are NOT resolved against the realised outcome here, so
        'resolved' reflects only whether an actual_outcome has been attached
        (currently never, by design) — exposed to make the never-completing
        backlog measurable without implementing resolution."""
        try:
            if not self._enabled:
                return {"available": False, "reason": "learning_disabled"}
            zr = self._zone_ro()
            if zr is None:
                return {"available": False, "reason": "zone_not_initialized"}
            now_iso = self._utcnow_iso()
            comps = list(getattr(zr, "open_comparisons", []) or [])
            buckets = {"lt_1h": 0, "1h_6h": 0, "6h_24h": 0, "gt_24h": 0, "unknown_age": 0}
            oldest = None
            resolved = 0
            by_type: dict = {}
            for c in comps:
                ctype = str(getattr(c, "comparison_type", "unknown"))
                by_type[ctype] = by_type.get(ctype, 0) + 1
                if getattr(c, "actual_outcome", None) is not None:
                    resolved += 1
                age = self._iso_age_s(getattr(c, "created_ts", None), now_iso)
                if age is None:
                    buckets["unknown_age"] += 1
                    continue
                oldest = age if oldest is None else max(oldest, age)
                if age < 3600:
                    buckets["lt_1h"] += 1
                elif age < 6 * 3600:
                    buckets["1h_6h"] += 1
                elif age < 24 * 3600:
                    buckets["6h_24h"] += 1
                else:
                    buckets["gt_24h"] += 1
            return {
                "available": True,
                "open_count": len(comps),
                "resolved_count": resolved,
                "by_type": by_type,
                "age_buckets_s": buckets,
                "oldest_age_s": oldest,
            }
        except Exception as err:
            self._record_error("preheat_comparison_stats", err)
            return {"available": False}

    def persistence_detail_safe(self) -> dict:
        """Persistence diagnostics from existing state: save_count, dirty + its
        age, last-save age, failed saves, warnings count. Read-only; never
        triggers a save."""
        try:
            p = getattr(self._runtime, "_persistence", None)
            if p is None:
                return {"available": False, "reason": "no_persistence"}
            now_iso = self._utcnow_iso()
            h = {}
            try:
                h = p.health() or {}
            except Exception:
                pass
            state = getattr(p, "_s", None)
            dirty = bool(h.get("dirty", getattr(p, "dirty", False)))
            dirty_age_s = (self._iso_age_s(getattr(state, "first_dirty_iso", None), now_iso)
                           if dirty else None)
            warnings = getattr(p, "warnings", ())
            return {
                "available": True,
                "dirty": dirty,
                "dirty_age_s": dirty_age_s,
                # save_count/last_save reflect writes that RETURNED without raising; Home
                # Assistant's Store may swallow a write error, so these are "save attempted,
                # no error surfaced" — not a durability guarantee.
                "save_count": int(h.get("save_count", 0) or 0),
                "failed_saves": int(h.get("failed_saves", 0) or 0),
                "last_save_age_s": self._iso_age_s(h.get("last_save"), now_iso),
                "warnings_count": len(warnings) if warnings is not None else 0,
                # PBH1 (L2): persistence-safety gate (privacy-safe slugs only).
                "writes_blocked": bool(h.get("writes_blocked", False)),
                "block_reason": h.get("block_reason"),
                "load_outcome": h.get("load_outcome", "not_loaded"),
                "blocked_save_attempts": int(h.get("blocked_save_attempts", 0) or 0),
            }
        except Exception as err:
            self._record_error("persistence_detail", err)
            return {"available": False}

    def _maybe_record_research_daily_progress_sample_safe(self, progress_pct: Any, attrs: Any) -> None:
        """Aggregate ONE learning-progress/confidence sample into the
        current day's Research Daily Bucket.

        Called ONLY from the successful ``compute_learning_progress()``
        branch of ``learning_progress_safe()`` above — never for the
        disabled-shadow early return or the calculation-error except
        branch, since those are "we could not compute this" guards, not
        genuine progress readings; aggregating their hard-coded 0.0 would
        corrupt the daily min with a value that was never actually
        measured. Reads exactly two already-computed, already public-safe
        scalar values: ``progress_pct`` (0-100 %) and
        ``attrs["model_confidence_score"]`` (the REAL averaged per-model
        confidence score, 0.0-1.0 — never ``attrs["confidence_level"]``,
        which is a string band label like "medium", not a number, and is
        deliberately never guessed into one).

        This is the ONLY call site for this method — no coordinator/sensor/
        export change was made to call it more than once per
        ``learning_progress_safe()`` invocation. Repeated calls with an
        unchanged value are effectively free: unlike a naive counter, this
        never spams storage, because
        ``record_research_daily_observation_safe()`` only marks the bucket
        dirty when the resulting merged payload genuinely differs (see its
        own docstring) — an unchanged last_pct/confidence_last produces a
        byte-identical serialized bucket, so a redundant call with the same
        reading never triggers an extra save.

        Bucket date is derived from this controller's own injected Clock
        (``self._utcnow_iso()``, timezone-aware, deterministic under
        tests) — never a bare wall-clock current-time helper. Never raises: a
        malformed/out-of-range value or any internal failure is captured
        in ``_research_daily_last_error`` and swallowed — never
        propagated, never touches ``_enabled``.
        """
        try:
            from datetime import datetime
            from ..research_daily_schemas import ResearchDailyObservation

            if not isinstance(progress_pct, (int, float)) or isinstance(progress_pct, bool):
                return
            if not math.isfinite(progress_pct) or not (0.0 <= progress_pct <= 100.0):
                return  # out-of-range/invalid -> not a real percent, do not guess/clamp

            confidence: Optional[float] = None
            if isinstance(attrs, Mapping):
                raw_confidence = attrs.get("model_confidence_score")
                if (
                    isinstance(raw_confidence, (int, float))
                    and not isinstance(raw_confidence, bool)
                    and math.isfinite(raw_confidence)
                    and 0.0 <= raw_confidence <= 1.0
                ):
                    confidence = float(raw_confidence)

            now_utc = datetime.fromisoformat(self._utcnow_iso())
            bucket_date = now_utc.date().isoformat()
            observation = ResearchDailyObservation(
                bucket_date=bucket_date,
                learning_progress_pct=float(progress_pct),
                confidence=confidence,
            )
            self.record_research_daily_observation_safe(observation)
        except Exception as err:
            self._research_daily_last_error = str(err)

    def diagnostics(self) -> dict:
        h = self._runtime.health()
        return {
            "mode": h.mode, "initialized": h.initialized, "dirty": h.dirty,
            "last_cycle_ts": h.last_cycle_ts, "last_save": h.last_save,
            "open_decisions": h.open_decisions, "open_comparisons": h.open_comparisons,
            "model_update_total": h.model_update_total,
            "model_update_counts": dict(h.model_update_counts),
            "prediction_snapshots": h.prediction_snapshots,
            "learning_errors": self._errors, "enabled": self._enabled,
            "control_enabled": h.control_enabled,
            "control_policy_version": h.control_policy_version,
            "control_applied": h.control_applied, "control_fallback": h.control_fallback,
            "control_rejections": dict(h.control_rejections),
            "reversion_count": h.reversion_count,
            "decision_trace": self._last_trace,
        }

    def _record_error(self, kind: str, err: Exception) -> None:
        self._errors += 1
        sig = f"{kind}:{type(err).__name__}"
        n = self._error_signatures.get(sig, 0)
        self._error_signatures[sig] = n + 1
        if n % _ERROR_LOG_THROTTLE == 0:  # throttle identical errors
            _LOGGER.warning("ThermoSmart Learning Engine %s error (zone hidden): %s", kind,
                            type(err).__name__)
