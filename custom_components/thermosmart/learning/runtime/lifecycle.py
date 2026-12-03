"""LearningRuntime: passive shadow runtime foundation for Learning (pure core).

Ties capture -> evidence -> model orchestration -> shadow -> persistence into a
deterministic per-cycle pipeline across zones. STRICTLY passive: it returns only
typed diagnostics/shadow results and can never emit a control command. Any
failure is isolated per zone and surfaced as a structured RuntimeError —
"learning failure must never become heating failure". Async lifecycle methods use
an injected store + clock; there are no HA imports here.
"""
from __future__ import annotations

import math
import re
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Mapping, Optional

from ..confidence import ConfidencePurpose
from ..contracts import PredictionType
from .capture import CaptureCoordinator, RuntimeCycleInput
from .evidence import EvidenceMaterializer
from .orchestration import ModelOrchestrator
from .outdoor_conditioning import build_context as _build_outdoor_context
from .persistence import PersistenceOrchestrator, SavePolicy, SaveTrigger
from .pipeline import RuntimePipeline
from .prediction_ledger import PredictionSnapshot, PredictionSnapshotLedger
from .control import (
    ControlApplicationLedger,
    ControlContext,
    ControlDecision,
    ControlFeature,
    ControlledPrediction,
    ControlPolicy,
    ControlPolicyParameters,
)
from .shadow import (
    ComparisonType,
    PreheatParameters,
    ShadowOrchestrator,
)

RUNTIME_SCHEMA_VERSION = 1

# PBH1 (L2): the ONLY restore-error shape that does NOT block writes — the D2-C1a per-bucket
# quarantine, which drops a single corrupt conditioned bucket while PRESERVING the model's
# general learning (a known-safe fine-grained isolation). Matched by its exact, strict format
# ``<model>:quarantine:<reason>:<count>`` so no unrelated or future restore-failure string
# (e.g. ``<model>:quarantine_summary:<ExcType>``, ``...:restore:<ExcType>``, an unsupported
# future format) can be misclassified as benign. Any error that is NOT this shape blocks
# writes to preserve the original payload.
_BENIGN_QUARANTINE_RE = re.compile(r"^[a-z0-9_]+:quarantine:[a-z0-9_]+:\d+$")


def _is_benign_quarantine_error(err: str) -> bool:
    return isinstance(err, str) and _BENIGN_QUARANTINE_RE.match(err) is not None


def _offset_range_malformed(lo, hi) -> bool:
    """F3: True iff a persisted/latched realized-offset (min, max) pair is CORRUPT —
    present-but-invalid — as opposed to a legitimate range or a legacy absence.

    * both None            -> False (legacy both-absent — NOT corruption)
    * exactly one None     -> True  (one-sided: an incomplete range is corrupt)
    * either a bool        -> True  (a bool is not a numeric offset)
    * either wrong type    -> True  (string / list / etc.)
    * either non-finite    -> True  (NaN / inf)
    * min > max            -> True  (inverted)
    * otherwise            -> False (a valid range; may still be "mixed" by tolerance)

    Used to drive the episode-scoped unreliable (poison) latch: corrupt boost-attribution
    evidence must fail closed and must not be silently normalised into a clean sample."""
    if lo is None and hi is None:
        return False
    if lo is None or hi is None:
        return True
    if isinstance(lo, bool) or isinstance(hi, bool):
        return True
    if not (isinstance(lo, (int, float)) and isinstance(hi, (int, float))):
        return True
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return True
    return lo > hi


class LearningRuntimeMode(Enum):
    INACTIVE = "inactive"
    CAPTURE_ONLY = "capture_only"
    SHADOW = "shadow"
    ADVISORY = "advisory"   # predictions visible in diagnostics; no control effect
    CONTROL = "control"     # explicitly-released prediction paths may adjust control


@dataclass(frozen=True)
class LearningRuntimeConfig:
    le_version: str = "2.0.0"
    mode: LearningRuntimeMode = LearningRuntimeMode.SHADOW
    save_policy: SavePolicy = field(default_factory=SavePolicy)
    preheat_params: PreheatParameters = field(default_factory=PreheatParameters)
    startup_grace_cycles: int = 1
    max_open_comparisons: int = 200
    control_policy: ControlPolicyParameters = field(default_factory=ControlPolicyParameters)


@dataclass(frozen=True)
class RuntimeWarning:
    code: str
    zone: str
    message: str


@dataclass(frozen=True)
class RuntimeError:
    code: str
    zone: str
    message: str


@dataclass(frozen=True)
class RuntimeCycleResult:
    zone_id: str
    ts: str
    mode: str
    decision_id: Optional[str]
    captured: bool
    shadow_predictions: tuple = ()
    preheat_plan: Optional[Any] = None
    comparisons: tuple = ()
    confidence_results: Mapping[str, Any] = field(default_factory=dict)
    model_errors: tuple[str, ...] = ()
    warnings: tuple[RuntimeWarning, ...] = ()
    errors: tuple[RuntimeError, ...] = ()
    dirty: bool = False
    # structural no-control marker: a coordinator must never read a command here
    has_control_effect: bool = False

    @property
    def control_commands(self) -> tuple:
        """There are never any control commands in shadow mode."""
        return ()

    def __post_init__(self) -> None:
        if self.has_control_effect:
            raise ValueError("RuntimeCycleResult must never carry a control effect")


@dataclass(frozen=True)
class RuntimeHealth:
    mode: str
    zones: int
    initialized: bool
    dirty: bool
    last_cycle_ts: Optional[str]
    last_save: Optional[str]
    open_decisions: int
    open_comparisons: int
    model_errors: int
    storage_warnings: int
    model_update_total: int = 0
    prediction_snapshots: int = 0
    model_update_counts: Mapping[str, int] = field(default_factory=dict)
    control_policy_version: int = 0
    control_enabled: bool = False
    control_applied: int = 0
    control_fallback: int = 0
    control_rejections: Mapping[str, int] = field(default_factory=dict)
    reversion_count: int = 0
    # D6: restore-error observability. Session-scoped (set once at load): a
    # non-zero count or a schema mismatch means some persisted learned state
    # could not be restored and was reinitialised empty — so an empty model is
    # NOT silently presented as healthy. Reasons are "segment:op:ExceptionType"
    # / "schema_version_mismatch" strings only (no stored data).
    restore_errors: int = 0
    restore_schema_mismatch: bool = False
    restore_error_reasons: tuple = ()
    # PBH1 (L2): persistence-safety observability. ``persistence_writes_blocked`` is True
    # when the original payload is being preserved and NO save will occur this session;
    # ``persistence_block_reason`` is a privacy-safe slug (load_failed / schema_incompatible
    # / invalid_zones / restore_malformed) or None; ``storage_load_outcome`` is
    # missing / loaded / read_failed / not_loaded; ``restore_outcome`` is fresh_missing /
    # ok / read_failed / schema_incompatible / malformed / none; ``learning_without_
    # persistence`` is True when Learning keeps running in-memory but cannot persist;
    # ``failed_saves`` counts genuine write failures. No raw payloads/paths/ids.
    persistence_writes_blocked: bool = False
    persistence_block_reason: Optional[str] = None
    storage_load_outcome: str = "not_loaded"
    restore_outcome: str = "none"
    learning_without_persistence: bool = False
    failed_saves: int = 0
    blocked_save_attempts: int = 0


class _ZoneRuntime:
    def __init__(self, zone_id: str, config: LearningRuntimeConfig) -> None:
        self.zone_id = zone_id
        self.capture = CaptureCoordinator(zone_id)
        self.evidence = EvidenceMaterializer()
        self.pipeline = RuntimePipeline(zone_id)
        self.orchestrator = ModelOrchestrator(zone_id)
        self.shadow = ShadowOrchestrator(preheat_params=config.preheat_params,
                                         max_open_comparisons=config.max_open_comparisons)
        self.ledger = PredictionSnapshotLedger()
        self.open_comparisons: list = []
        self.outcomes: list = []
        self.model_update_counts: dict[str, int] = {}
        # Diagnostics-only session counters (NOT serialized; reset on restart).
        # model_reject_counts: episode-driven updates that completed but the model
        # declined to accept (apply_update returned False) — separate from the
        # builder-level DISCARDED/ABORTED tallies in the pipeline.
        self.model_reject_counts: dict[str, int] = {}
        # Post-reach boost observer lifecycle: opened at thermal REACHED, finalized
        # whenever it resolves (deadline or interruption), interrupted when the
        # terminal state was INTERRUPTED (continuity/window/failure/target change/supersede).
        self.pending_boost_opened: int = 0
        self.pending_boost_finalized: int = 0
        self.pending_boost_interrupted: int = 0
        self.cycles = 0
        self.last_cycle_ts: Optional[str] = None
        self.last_predictions: Mapping[Any, Any] = {}
        self.last_confidence: Mapping[str, Any] = {}
        self.last_preheat_plan: Any = None
        self.last_decision_id: Optional[str] = None
        self.last_regime: Optional[str] = None
        self.control_ledger = ControlApplicationLedger()
        # B2b-1: boost update contexts materialised at decision time, awaiting their
        # OutcomeEpisode to close (cross-cycle). Bounded FIFO, keyed by decision_id.
        self.pending_boost_contexts: "OrderedDict[str, Any]" = OrderedDict()
        self._pending_boost_cap = 64
        # B2b-3: authoritative dispatch records awaiting their OutcomeEpisode + the
        # per-zone non-boost baseline comparison store.
        self.pending_dispatch_records: "OrderedDict[str, Any]" = OrderedDict()
        # B2b-3a: query features FROZEN at the boost decision (first boost cycle of a
        # decision), keyed by decision_id — never reconstructed from the episode end.
        self.pending_baseline_ctx: "OrderedDict[str, Any]" = OrderedDict()
        from ..models import BaselineComparisonStore
        self.baseline_store = BaselineComparisonStore(zone_id)
        # AL3a: adaptive parameters of the direct-valve controller (used only for zones whose
        # TRVs are all controlled by valve position; see models/valve_tpi.py).
        from ...const import TPI_COEF_INT_DEFAULT
        from ..models.valve_tpi import ValveTpiModel
        self.valve_tpi = ValveTpiModel(TPI_COEF_INT_DEFAULT)
        # AL3b: the same for zones with setpoint TRVs (models/setpoint_tpi.py).
        from ..models.setpoint_tpi import SetpointTpiModel
        self.setpoint_tpi = SetpointTpiModel()
        self.last_baseline_estimate: Any = None
        self._last_snapshot: Any = None
        # B2b-4d: at most ONE active deferred boost finalization per zone (post-reach observer).
        self.pending_boost_outcome: Any = None

    def discard_in_progress(self) -> None:
        """Forget what only makes sense if observation continues without interruption."""
        self.pipeline.discard_open_episodes()
        self.valve_tpi.reset_session()
        self.setpoint_tpi.reset_session()
        self.capture.close_open_decision()
        self.pending_boost_contexts.clear()
        self.pending_dispatch_records.clear()
        self.pending_baseline_ctx.clear()
        self.pending_boost_outcome = None
        self.open_comparisons.clear()
        self.last_regime = None
        self._last_snapshot = None

    def serialize(self) -> dict:
        # B2b-attribution: persist pending boost contexts and dispatch records so that a
        # real dispatch that occurred before episode-close is never silently lost on restart.
        # pending_boost_contexts (BoostUpdateContext) and pending_dispatch_records
        # (BoostDispatchRecord) are persisted alongside pending_baseline_ctx (plain dict).
        try:
            _pbc = {did: bctx.to_dict()
                    for did, bctx in self.pending_boost_contexts.items()}
        except Exception:
            _pbc = {}
        try:
            _pdr = {did: drec.to_dict()
                    for did, drec in self.pending_dispatch_records.items()}
        except Exception:
            _pdr = {}
        try:
            _pbx = {did: dict(ctx)
                    for did, ctx in self.pending_baseline_ctx.items()}
        except Exception:
            _pbx = {}
        return {"capture": self.capture.serialize(),
                "pipeline": self.pipeline.serialize(),
                "models": self.orchestrator.serialize_models(),
                "ledger": self.ledger.serialize(),
                "baseline_store": self.baseline_store.serialize(),
                "valve_tpi": self.valve_tpi.serialize(),
                "setpoint_tpi": self.setpoint_tpi.serialize(),
                "pending_boost_outcome": (self.pending_boost_outcome.to_dict()
                                          if self.pending_boost_outcome is not None else None),
                "pending_boost_contexts": _pbc,
                "pending_dispatch_records": _pdr,
                "pending_baseline_ctx": _pbx,
                "model_update_counts": dict(self.model_update_counts),
                "cycles": self.cycles, "last_cycle_ts": self.last_cycle_ts}

    def pending_attribution_summary(self) -> dict:
        """Compact, privacy-safe summary of pending pre-episode-close attribution state.

        Suitable for Support Export and Research Export.  Never raises; returns a
        zero-state summary on any error.  No raw decision IDs or entity IDs are exposed.
        """
        try:
            bc = self.pending_boost_contexts
            dr = self.pending_dispatch_records
            dispatch_statuses: dict[str, int] = {}
            for r in dr.values():
                s = getattr(r, "dispatch_status", "unknown")
                dispatch_statuses[s] = dispatch_statuses.get(s, 0) + 1
            control_types = sorted(set(
                getattr(r, "device_control_type", "setpoint") for r in dr.values()))
            return {
                "schema_version": 1,
                "pending_context_count": len(bc),
                "pending_dispatch_count": len(dr),
                "outcome_eligible_count": sum(
                    1 for r in dr.values() if getattr(r, "outcome_eligible", False)),
                "dispatch_statuses": dispatch_statuses,
                "control_types": control_types,
                "total_targets": sum(getattr(r, "targets_total", 0) for r in dr.values()),
                "failed_targets": sum(getattr(r, "targets_failed", 0) for r in dr.values()),
                "pending_outcome_active": self.pending_boost_outcome is not None,
            }
        except Exception:
            return {"schema_version": 1, "pending_context_count": 0,
                    "pending_dispatch_count": 0}

    def restore(self, data: Mapping[str, Any]) -> tuple[str, ...]:
        errors: list[str] = []
        if "capture" in data:
            try:
                self.capture.restore(data["capture"])
            except Exception as err:
                errors.append(f"capture:restore:{type(err).__name__}")
        if "pipeline" in data:
            errors += tuple(self.pipeline.restore(data["pipeline"]))
        if "models" in data:
            errors.extend(self.orchestrator.restore_models(data["models"]))
        if "ledger" in data:
            try:
                self.ledger.restore(data["ledger"])
            except Exception as err:
                errors.append(f"ledger:restore:{type(err).__name__}")
        if "baseline_store" in data:
            try:
                self.baseline_store.restore(data["baseline_store"])
            except Exception as err:
                errors.append(f"baseline_store:restore:{type(err).__name__}")
        if "valve_tpi" in data:                     # absent in older stores
            try:
                if not self.valve_tpi.restore(data["valve_tpi"]):
                    errors.append("valve_tpi:restore:defaults")
            except Exception as err:
                from ..models.valve_tpi import ValveTpiModel
                self.valve_tpi = ValveTpiModel(self.valve_tpi.kp)
                errors.append(f"valve_tpi:restore:{type(err).__name__}")
        if "setpoint_tpi" in data and not self.setpoint_tpi.restore(data["setpoint_tpi"]):
            errors.append("setpoint_tpi:restore:defaults")
        if data.get("pending_boost_outcome") is not None:
            try:
                from .boost_pending import BoostPendingOutcome
                self.pending_boost_outcome = BoostPendingOutcome.from_dict(
                    data["pending_boost_outcome"])   # None on unknown version / corrupt
            except Exception as err:
                self.pending_boost_outcome = None
                errors.append(f"pending_boost:restore:{type(err).__name__}")
        # B2b-attribution: restore pending pre-episode-close contexts so a restart between
        # dispatch and episode-close does not silently lose the learning attribution.
        # F3: a pending context whose realized-offset range is CORRUPT (unreconstructable,
        # one-sided, bool, non-finite, wrong-type or inverted) is DROPPED (never stored,
        # so it cannot be popped later as clean) and POISONS the open OutcomeEpisode via the
        # episode-scoped evidence_unreliable latch — even when the context itself cannot be
        # reconstructed. A later valid cycle, a fresh context, a min()/max() merge, a
        # decision change or a further restart cannot un-poison it (the latch lives in the
        # builder _extra and clears only at the next episode boundary). Valid and legacy
        # (both-absent) contexts are stored and remain eligible.
        _poison_episode = False
        if "pending_boost_contexts" in data:
            try:
                from ..models import BoostUpdateContext
                for did, bctx_d in (data["pending_boost_contexts"] or {}).items():
                    try:
                        _ctx = BoostUpdateContext.from_dict(bctx_d)
                    except Exception as entry_err:
                        # Could not reconstruct (NaN/inf/string/list in a validated field):
                        # drop AND poison the open episode. Error type only, no payload/id.
                        _poison_episode = True
                        errors.append(
                            f"pending_boost_contexts:entry:{type(entry_err).__name__}")
                        continue
                    if _offset_range_malformed(getattr(_ctx, "realized_offset_min_c", None),
                                               getattr(_ctx, "realized_offset_max_c", None)):
                        # Reconstructable but corrupt range: drop AND poison.
                        _poison_episode = True
                        errors.append("pending_boost_contexts:entry:MalformedRange")
                    else:
                        self.pending_boost_contexts[did] = _ctx
            except Exception as err:
                errors.append(f"pending_boost_contexts:restore:{type(err).__name__}")
        if "pending_dispatch_records" in data:
            try:
                from .capture import BoostDispatchRecord
                for did, drec_d in (data["pending_dispatch_records"] or {}).items():
                    try:
                        self.pending_dispatch_records[did] = BoostDispatchRecord.from_dict(drec_d)
                    except Exception as entry_err:
                        # Entry isolated but surfaced. Error type only, no payload/id.
                        errors.append(
                            f"pending_dispatch_records:entry:{type(entry_err).__name__}")
            except Exception as err:
                errors.append(f"pending_dispatch_records:restore:{type(err).__name__}")
        if "pending_baseline_ctx" in data:
            try:
                for did, ctx in (data["pending_baseline_ctx"] or {}).items():
                    try:
                        self.pending_baseline_ctx[did] = dict(ctx)
                    except Exception as entry_err:
                        # Entry isolated but surfaced. Error type only, no payload/id.
                        errors.append(
                            f"pending_baseline_ctx:entry:{type(entry_err).__name__}")
            except Exception as err:
                errors.append(f"pending_baseline_ctx:restore:{type(err).__name__}")
        # F3: the EPISODE-scoped builder range (restored inside the pipeline above) can also
        # be corrupt (inverted / one-sided / bool / wrong-type). Validate it and poison the
        # open episode too, so a fresh min()/max() latch cannot normalise it clean.
        try:
            _blo, _bhi = self.pipeline.outcome_offset_range()
            if _offset_range_malformed(_blo, _bhi):
                _poison_episode = True
        except Exception:
            pass
        if _poison_episode:
            # Fail closed: the open OutcomeEpisode is marked unreliable. If ownership cannot
            # be established (no open episode), the corrupt contexts were already dropped, so
            # nothing clean can inherit them.
            try:
                if self.pipeline.mark_outcome_unreliable():
                    errors.append("pending_boost_contexts:poison:episode_unreliable")
            except Exception as err:
                errors.append(f"pending_boost_contexts:poison:{type(err).__name__}")
        self.model_update_counts = dict(data.get("model_update_counts", {}))
        self.cycles = data.get("cycles", 0)
        self.last_cycle_ts = data.get("last_cycle_ts")
        return tuple(errors)


class LearningRuntime:
    """Multi-zone passive runtime. Never mutates the existing controller."""

    def __init__(self, config: Optional[LearningRuntimeConfig] = None, *,
                 store: Optional[Any] = None,
                 clock: Optional[Callable[[], str]] = None,
                 episode_sink: Optional[Callable[[Any], None]] = None) -> None:
        self._config = config or LearningRuntimeConfig()
        self._zones: dict[str, _ZoneRuntime] = {}
        self._store = store
        # Optional, synchronous, memory-only sink for completed episodes (see
        # run_cycle()'s completed-episode loop). No HA imports, no storage I/O,
        # no async here — the sink itself (if provided) is responsible for
        # staying synchronous and non-fatal; run_cycle() also wraps every call
        # to it in its own try/except so a sink failure can never affect the
        # cycle's real result. None (the default) makes this a pure no-op —
        # existing/minimal setups and tests are unaffected.
        self._episode_sink = episode_sink
        self._persistence = PersistenceOrchestrator(store, policy=self._config.save_policy) \
            if store is not None else None
        # Clock authority: explicit injection required. No hidden wall-clock fallback.
        # A missing clock is a programming error surfaced by a ValueError.
        # Tests that are not testing clock behavior should pass an explicit lambda
        # (e.g. clock=lambda: "2025-01-01T00:00:00+00:00") or use helpers_runtime_scenarios.runtime().
        if clock is None:
            raise ValueError(
                "LearningRuntime requires an explicit clock callable — "
                "pass a SystemClock-backed callable (production) or "
                "lambda: <fixed_iso_string> / FakeClock (tests). "
                "Convenience wrapper: helpers_runtime_scenarios.runtime() injects a default."
            )
        self._clock = clock
        self._initialized = False
        self._last_cycle_ts: Optional[str] = None
        self._mode = self._config.mode
        self._reversion_count = 0
        # D6: restore-error observability (session-scoped, set once at load).
        self._restore_errors: list[str] = []
        self._restore_schema_mismatch: bool = False
        # PBH1 (L2): the distinct restore outcome for this session, set once at load.
        # "none" until setup runs; one of fresh_missing / ok / read_failed /
        # schema_incompatible / malformed afterwards.
        self._restore_outcome: str = "none"
        self._policy = ControlPolicy(
            self._config.control_policy,
            runtime_is_control=self._mode is LearningRuntimeMode.CONTROL)

    @property
    def mode(self) -> LearningRuntimeMode:
        return self._mode

    @property
    def control_enabled(self) -> bool:
        return self._mode is LearningRuntimeMode.CONTROL

    def set_mode(self, mode: LearningRuntimeMode) -> None:
        """Switch runtime mode in-place (e.g. CONTROL<->SHADOW) with no state loss.

        Learning/builder/ledger state is preserved; only the control authority of
        the policy changes. A switch away from CONTROL counts as a reversion.
        """
        if mode is not LearningRuntimeMode.CONTROL and self._mode is LearningRuntimeMode.CONTROL:
            self._reversion_count += 1
        self._mode = mode
        self._policy = ControlPolicy(
            self._config.control_policy,
            runtime_is_control=mode is LearningRuntimeMode.CONTROL)

    def control_decision(self, zone_id: str, feature: ControlFeature,
                         baseline_value: Optional[float], proposed_value: Optional[float],
                         purpose: ConfidencePurpose, *, context: Optional[ControlContext] = None,
                         unit: str = "", model_version: Optional[int] = None,
                         parameter_version: Optional[int] = None,
                         ts: Optional[str] = None) -> ControlDecision:
        """Resolve one control feature from the last cycle's confidence result.

        Baseline-first: returns the baseline unchanged unless the policy applies.
        Records every attempt in the per-zone control ledger. No dispatch.
        """
        zr = self._zone(zone_id)
        cr = zr.last_confidence.get(purpose.value)
        prediction = None
        _auth = context is not None and context.authorized_override
        # For authorized override: build a prediction even without a confidence result so
        # ControlPolicy.resolve() can apply clamping; the confidence gates are bypassed.
        if proposed_value is not None and (cr is not None or _auth):
            prediction = ControlledPrediction(
                feature=feature, value=float(proposed_value), unit=unit,
                confidence_result=cr, model_version=model_version,
                parameter_version=parameter_version)
        decision = self._policy.resolve(feature, baseline_value, prediction,
                                        context=context, unit=unit)
        zr.control_ledger.record(zone_id, zr.last_decision_id or "?", decision,
                                 ts or self._clock())
        return decision

    @property
    def initialized(self) -> bool:
        return self._initialized

    def _zone(self, zone_id: str) -> _ZoneRuntime:
        zr = self._zones.get(zone_id)
        if zr is None:
            zr = _ZoneRuntime(zone_id, self._config)
            self._zones[zone_id] = zr
        return zr

    def discard_in_progress(self, zone_id: str, now_iso: str) -> None:
        """Drop open episodes and pending attribution of a zone; keep every trained model.

        Marks the state dirty so the discarded snapshot cannot return after a restart."""
        zr = self._zone(zone_id)
        zr.discard_in_progress()
        if self._persistence is not None:
            self._persistence.mark_dirty(now_iso)

    def _emit_completed_episode(self, episode: Any) -> None:
        """Best-effort hand-off of one completed episode to the optional sink.

        Synchronous, no storage I/O here — the sink itself (see
        LearningShadowController.record_completed_episode_safe()) is required
        to be synchronous and memory-only too. A missing sink is a silent
        no-op. A sink exception is swallowed here so it can never affect
        run_cycle()'s real result — the whole point of a narrowly-scoped
        try/except at each call site rather than relying on run_cycle_safe()'s
        coarser outer catch.
        """
        if self._episode_sink is None:
            return
        try:
            self._episode_sink(episode)
        except Exception:
            pass

    # -- core cycle (pure-ish; mutates only Learning state) ------------------

    def run_cycle(self, inp: RuntimeCycleInput) -> RuntimeCycleResult:
        mode = self._mode
        if mode is LearningRuntimeMode.INACTIVE:
            return RuntimeCycleResult(zone_id=inp.zone_id, ts=inp.ts, mode=mode.value,
                                      decision_id=None, captured=False)
        zr = self._zone(inp.zone_id)
        warnings: list[RuntimeWarning] = []
        snapshot = zr.capture.capture(inp)
        zr.cycles += 1
        zr.last_cycle_ts = inp.ts
        self._last_cycle_ts = inp.ts

        evidence = zr.evidence.materialize(snapshot)
        authoritative_change = False
        startup_ok = zr.cycles > self._config.startup_grace_cycles

        # B2b-1: stash the authoritative boost update context (decision-time) until its
        # OutcomeEpisode closes cross-cycle. Bounded FIFO; keyed by decision_id.
        if evidence.boost_context is not None:
            did = evidence.boost_context.decision_id
            _new_ctx = evidence.boost_context
            # R1: carry the realized-offset min/max forward from an earlier cycle of the
            # SAME episode. The pending context is otherwise overwritten last-write-wins, so
            # a 1.0 -> 1.0 -> 0.5 episode would be attributed entirely to the final 0.5.
            # Merging min/max (a simple tracker on the persisted context) preserves that the
            # realized offset changed, so a mixed-offset episode is flagged at close and not
            # treated as an unambiguous single-offset sample. Legacy contexts (min/max None)
            # contribute nothing and behave exactly as before.
            _prev_ctx = zr.pending_boost_contexts.get(did)
            if _prev_ctx is not None:
                _los = [v for v in (getattr(_prev_ctx, "realized_offset_min_c", None),
                                    _new_ctx.realized_offset_min_c) if v is not None]
                _his = [v for v in (getattr(_prev_ctx, "realized_offset_max_c", None),
                                    _new_ctx.realized_offset_max_c) if v is not None]
                _new_ctx = replace(
                    _new_ctx,
                    realized_offset_min_c=(min(_los) if _los else None),
                    realized_offset_max_c=(max(_his) if _his else None))
            zr.pending_boost_contexts.pop(did, None)
            zr.pending_boost_contexts[did] = _new_ctx
            while len(zr.pending_boost_contexts) > zr._pending_boost_cap:
                zr.pending_boost_contexts.popitem(last=False)
            # B2b-3a: freeze the matching features at the DECISION (first boost cycle); do
            # not overwrite on later cycles of the same decision (avoids end-state leakage).
            if did not in zr.pending_baseline_ctx:
                zr.pending_baseline_ctx[did] = {
                    "external_temperature_c": (snapshot.outdoor_temp.value
                                               if getattr(snapshot, "outdoor_temp", None)
                                               is not None else None),
                    "heat_rate_used": self._baseline_heat_rate(zr),
                    "device_control_type": "setpoint", "decision_ts": snapshot.ts}
                while len(zr.pending_baseline_ctx) > zr._pending_boost_cap:
                    zr.pending_baseline_ctx.popitem(last=False)
        # B2b-3: stash the authoritative dispatch record per decision (for non-boost
        # baseline-sample creation and boost baseline-query at the OutcomeEpisode close).
        if snapshot.boost_dispatch is not None:
            ddid = snapshot.decision_id     # authoritative capture id (matches ce.decision_id)
            _new_rec = snapshot.boost_dispatch
            _existing = zr.pending_dispatch_records.get(ddid)
            # F1/F3 (last-cycle problem): a later UNBOOSTED cycle of the same decision
            # must NOT erase the boost-device ambiguity captured on an earlier boosted
            # cycle. Retain the existing record when it carries boost evidence (a
            # positive effective/approved offset, or a non-clean dispatch status) and
            # the incoming one does not. Otherwise take the newer record (clean episodes
            # and genuine boost updates both advance normally).
            if _existing is not None and self._dispatch_boost_relevance(_existing) \
                    > self._dispatch_boost_relevance(_new_rec):
                pass                        # keep the more boost-relevant earlier record
            else:
                zr.pending_dispatch_records.pop(ddid, None)
                zr.pending_dispatch_records[ddid] = _new_rec
            while len(zr.pending_dispatch_records) > zr._pending_boost_cap:
                zr.pending_dispatch_records.popitem(last=False)
            # H1: Boost provenance is also latched EPISODE-scoped by the OutcomeEpisode
            # builder (see pipeline boost_exposed -> OutcomeEpisode.boost_exposed),
            # which survives decision_id changes and serialize/restore.
        zr._last_snapshot = snapshot        # for baseline context at outcome close

        # B2b-4d: advance any deferred post-reach boost observer with THIS cycle's sample;
        # finalize (exactly one BoostModel.update) when its fixed deadline is reached or an
        # interruption breaks continuity. Runs before the pipeline so a finalize this cycle
        # is counted.
        if zr.pending_boost_outcome is not None:
            try:
                if self._tick_pending_boost(zr, snapshot):
                    authoritative_change = True
            except Exception as err:
                self._record_runtime_error("pending_boost_tick", err)

        # cross-cycle episode pipeline -> completed authoritative episodes -> updates.
        # Transaction: completed episodes are fully materialised by the builders
        # before any model update; each update is eligibility-gated and isolated.
        pipe_result = zr.pipeline.process(snapshot)
        zr.last_regime = pipe_result.regime

        # F4: prune orphaned pending boost contexts / dispatch records / baseline
        # contexts. An entry keyed by decision_id D can only be consumed when an
        # OutcomeEpisode closes under D. After this cycle the only decision_ids that
        # can still consume an entry are the currently-open outcome episode's
        # decision_id and the current snapshot's decision_id (a new episode may open
        # under it this/next cycle). Entries under any other decision_id are orphaned
        # (their episode aborted, or the decision changed via target jump / PREHEAT /
        # completion) and are dropped so they cannot accumulate to the FIFO cap or
        # persist across restarts. The open episode's own entries are always kept.
        try:
            _keep = {snapshot.decision_id, zr.pipeline.open_outcome_decision_id()}
            # episodes completing THIS cycle are consumed by the close branch below —
            # never prune their entries ahead of that.
            _keep |= {getattr(ce, "decision_id", None) for ce in pipe_result.completed}
            _keep.discard(None)
            for _d in (zr.pending_boost_contexts, zr.pending_dispatch_records,
                       zr.pending_baseline_ctx):
                for _k in [k for k in _d if k not in _keep]:
                    _d.pop(_k, None)
        except Exception as err:
            self._record_runtime_error("pending_prune", err)
        if startup_ok and not pipe_result.disturbed and not pipe_result.deduplicated:
            for ce in pipe_result.completed:
                # D2-B (learning-only): attach an outdoor-conditioning context for
                # HeatRate/HeatLoss when this episode's D2-A outdoor evidence passes
                # the acceptance gate. The general bucket updates regardless; a
                # context only ever ADDS a conditioned bucket. Any builder failure
                # degrades to an unconditioned update (ctx stays None). Published
                # predictions/control are unaffected (collect_predictions uses an
                # empty context, so conditioned buckets are never selected).
                ctx = None
                try:
                    ctx = _build_outdoor_context(
                        ce.model_name, ce.episode, getattr(ce, "outdoor_evidence", None))
                except Exception as err:
                    self._record_runtime_error("outdoor_conditioning", err)
                    ctx = None
                ok = zr.orchestrator.apply_update(ce.model_name, ce.episode, ctx)
                if ok:
                    authoritative_change = True
                    zr.model_update_counts[ce.model_name] = \
                        zr.model_update_counts.get(ce.model_name, 0) + 1
                elif ok is False:
                    # Diagnostics-only: a completed episode the model declined.
                    zr.model_reject_counts[ce.model_name] = \
                        zr.model_reject_counts.get(ce.model_name, 0) + 1
                # Episode-history hand-off (memory-only; see _emit_completed_episode()).
                # Independent of `ok` — episode completion is a different fact than
                # model acceptance, and persisting the history should not depend on
                # it. Outcome is excluded here: only the confounder-augmented
                # bound_episode below is persisted for outcome, never the raw one.
                if ce.model_name != "outcome":
                    self._emit_completed_episode(ce.episode)
                # B2b-1: fan out the closed OutcomeEpisode to the BoostModel with its
                # authoritative context — but ONLY when a boost was actually dispatched
                # for this decision (a pending context exists). No context => no boost
                # update (failed/not-attempted/zero-applied were filtered at materialise).
                if ce.model_name == "outcome" and ce.decision_id is not None:
                    bctx = zr.pending_boost_contexts.pop(ce.decision_id, None)
                    drec = zr.pending_dispatch_records.pop(ce.decision_id, None)
                    # B2b-4b: augment the episode with runtime confounders from authoritative
                    # evidence (multi-TRV, afterheat). The SAME
                    # augmented episode feeds both the boost outcome and the baseline path.
                    extra_cf = self._runtime_confounders(zr, ce.episode, drec, snapshot)
                    # R1/F1/F2: a materially-changing realized offset within this episode
                    # makes it un-attributable to a single offset. Detected from BOTH the
                    # same-decision context range (bctx) AND the EPISODE-scoped range the
                    # OutcomeEpisodeBuilder latched across the whole episode — the latter is
                    # authoritative when one episode spans multiple decision ids
                    # (PREHEAT->NORMAL, F1) and also catches a later failed boost dispatch
                    # realizing 0.0 after an earlier successful boost (F2). Tag with the
                    # BLOCKING BOOST_OFFSET_CHANGED confounder so the model classifies it
                    # BOOST_CONFOUNDED (stored, reduced reliability, NO factor movement) —
                    # never last-write-wins attribution to the final offset.
                    if (bctx is not None and self._boost_offset_mixed(bctx)) \
                            or self._episode_offset_mixed(ce.episode):
                        extra_cf = tuple(extra_cf) + ("boost_offset_changed",)
                    bound_episode = self._augment_confounders(ce.episode, extra_cf)
                    # H1: episode-scoped Boost provenance — True iff THIS OutcomeEpisode
                    # saw a positive, dispatch-supported Boost at any cycle, latched by
                    # the builder across decision_id changes and restarts (independent of
                    # the current cycle's decision_id). Fallbacks for an older restored
                    # episode that predates the field: a persisted boost context, or a
                    # positive applied offset on the bound dispatch record, also count —
                    # so missing/absent provenance never silently yields a false clean
                    # baseline when other persisted evidence indicates Boost exposure.
                    # N1: use the SINGLE authoritative exposure predicate on the bound
                    # dispatch record (any device boosted), NOT the conservative min —
                    # a mixed zone with one boosted and one baseline device must still be
                    # excluded from clean baselines. Combined with the episode-scoped
                    # provenance and any surviving boost context.
                    from .capture import record_any_device_boosted
                    _episode_boosted = (
                        bool(getattr(bound_episode, "boost_exposed", False))
                        or bctx is not None
                        or record_any_device_boosted(drec))
                    # L1: a restored dispatch record whose per-device setpoint evidence was
                    # malformed cannot safely attribute adaptive learning NOR certify a
                    # clean baseline — drop the dropped-member confounder would otherwise
                    # make a confounded episode look clean. Fail closed: no boost update,
                    # no baseline sample, recorded as a conservative rejection below.
                    # F-D: ALSO fail closed when the EPISODE itself latched unreliable
                    # evidence at any cycle (episode-scoped, like boost_exposed). This
                    # covers the decision-transition case where the unreliable live record
                    # is keyed under the NEW decision_id (so ``drec`` for the OLD closing
                    # episode is clean) while the unreliable cycle was still part of the
                    # OLD episode's trajectory.
                    _drec_unreliable = (bool(getattr(drec, "persistence_unreliable", False))
                                        or bool(getattr(bound_episode, "evidence_unreliable",
                                                        False)))
                    # Episode-history hand-off for outcome: the augmented bound_episode
                    # (with runtime confounder flags), never the raw ce.episode. Emitted
                    # immediately here, independent of the boost REACHED/non-REACHED/
                    # baseline branching below — the outcome episode's own completion is
                    # unrelated to whether/when the (possibly deferred) boost model
                    # update resolves.
                    self._emit_completed_episode(bound_episode)
                    if _drec_unreliable:
                        # L1: unreliable per-device evidence — reject conservatively from
                        # BOTH adaptive Boost learning and the baseline store.
                        try:
                            from ..models.baseline_comparison import BaselineSampleRejection
                            zr.baseline_store.record_rejection(
                                BaselineSampleRejection.BOOST_APPLIED.value)
                        except Exception as err:
                            self._record_runtime_error("baseline_store", err)
                    elif bctx is not None:
                        # B2b-3: derive a trustworthy expected_non_boost_duration_s from
                        # comparable historical NON-boost episodes completed before now
                        # (baseline FROZEN at decision; cutoff unchanged).
                        bctx = self._inject_baseline(zr, bctx, bound_episode, snapshot, drec)
                        bctx = replace(bctx, source_episode_id=bound_episode.episode_id)
                        from ..episode_schemas import EpisodeReason as _ER
                        if bound_episode.reason is _ER.REACHED:
                            # B2b-4d: DEFER — a boost/afterheat overshoot may begin after the
                            # in-band dwell. Open the post-reach observer; finalize later.
                            self._open_pending_boost(zr, bound_episode, bctx, snapshot)
                        else:
                            # non-REACHED: no SUCCESS possible -> finalize immediately.
                            if zr.orchestrator.apply_update("boost", bound_episode, bctx):
                                authoritative_change = True
                                zr.model_update_counts["boost"] = \
                                    zr.model_update_counts.get("boost", 0) + 1
                    elif _episode_boosted:
                        # H1: the EPISODE experienced a Boost at some cycle but no boost
                        # context binds to the decision_id it closed under (an already-held
                        # boost later dropped before REACHED, or a decision_id change —
                        # target jump / PREHEAT->BOOST — while the episode stayed open).
                        # It is NOT a clean non-boost episode, so it is conservatively
                        # rejected from BOTH adaptive Boost learning AND the baseline store
                        # (no forced attribution, no contamination) — the diagnostic
                        # rejection is recorded and nothing is stored.
                        try:
                            from ..models.baseline_comparison import BaselineSampleRejection
                            # match the string-keyed diagnostics the normal reject path uses
                            zr.baseline_store.record_rejection(
                                BaselineSampleRejection.BOOST_APPLIED.value)
                        except Exception as err:
                            self._record_runtime_error("baseline_store", err)
                    else:
                        # B2b-3: an authoritative NON-boost outcome becomes a baseline sample.
                        self._maybe_store_baseline(zr, bound_episode, drec, snapshot)

        predictions: dict = {}
        confidence_results: dict = {}
        shadow_predictions: tuple = ()
        preheat_plan = None
        comparisons: list = []
        model_errors: tuple[str, ...] = ()

        if mode in (LearningRuntimeMode.SHADOW, LearningRuntimeMode.ADVISORY,
                    LearningRuntimeMode.CONTROL):
            result = zr.orchestrator.run(now=inp.ts)
            predictions = dict(result.predictions)
            confidence_results = dict(result.confidence_results)
            model_errors = result.model_errors
            shadow_predictions = tuple(
                zr.shadow.shadow_predictions(snapshot.decision_id, predictions))
            # snapshot the predictions available at this decision (bounded, dedup)
            for sp in shadow_predictions:
                if sp.values:
                    key, value = next(iter(sp.values.items()))
                    zr.ledger.record(PredictionSnapshot(
                        decision_id=sp.decision_id, learning_zone_id=inp.zone_id,
                        prediction_type=sp.prediction_type, value=float(value),
                        unit=sp.units.get(key, ""), confidence=sp.confidence,
                        reliability=sp.reliability, fallback_used=sp.fallback_used,
                        prior_contribution=sp.prior_contribution,
                        learned_contribution=sp.learned_contribution, bucket=None,
                        model_version=sp.model_version, parameter_version=sp.parameter_version,
                        created_ts=inp.ts,
                        target_ts=snapshot.schedule_comfort_time_utc))
            preheat_plan = zr.shadow.build_preheat_plan(snapshot, predictions)
            preheat_conf = _purpose_value(confidence_results, ConfidencePurpose.PREHEAT)
            cmp = zr.shadow.compare_preheat(snapshot, preheat_plan,
                                            inp.legacy_preheat_start_utc, preheat_conf)
            if cmp is not None:
                comparisons.append(cmp)
                zr.open_comparisons.append(cmp)
            if inp.legacy_boost_offset_c is not None:
                boost_pred = predictions.get(PredictionType.BOOST_FACTOR)
                shadow_boost = boost_pred.values.get("boost_factor") if boost_pred else None
                comparisons.append(zr.shadow.compare_scalar(
                    snapshot, ComparisonType.BOOST_OFFSET, inp.legacy_boost_offset_c,
                    shadow_boost, "celsius_offset",
                    _purpose_value(confidence_results, ConfidencePurpose.BOOST)))
            # bound open comparisons
            if len(zr.open_comparisons) > self._config.max_open_comparisons:
                zr.open_comparisons = zr.open_comparisons[-self._config.max_open_comparisons:]

        # expose the latest predictions/confidence for an optional CONTROL resolver
        zr.last_predictions = predictions
        zr.last_confidence = confidence_results
        zr.last_preheat_plan = preheat_plan
        zr.last_decision_id = snapshot.decision_id

        if authoritative_change and self._persistence is not None:
            self._persistence.mark_dirty(inp.ts)

        return RuntimeCycleResult(
            zone_id=inp.zone_id, ts=inp.ts, mode=mode.value, decision_id=snapshot.decision_id,
            captured=True, shadow_predictions=shadow_predictions, preheat_plan=preheat_plan,
            comparisons=tuple(comparisons), confidence_results=confidence_results,
            model_errors=model_errors, warnings=tuple(warnings),
            dirty=self._persistence.dirty if self._persistence else False)

    def _baseline_heat_rate(self, zr: "_ZoneRuntime"):
        from ..contracts import PredictionType
        pred = (zr.last_predictions or {}).get(PredictionType.HEAT_RATE)
        try:
            return float(pred.values.get("heat_rate")) if pred else None
        except (AttributeError, TypeError, ValueError):
            return None

    def _runtime_confounders(self, zr, episode, dispatch, snapshot) -> tuple:
        """B2b-4b: derive runtime confounders from authoritative episode/dispatch evidence
        (multi-TRV per-device,
        afterheat interaction). Returned as canonical flag strings; fed to the SAME central
        evaluator for both the boost outcome and the non-boost baseline. Never raises."""
        flags: list[str] = []
        try:
            from ..models import (BoostDeviceDispatchEvidence, evaluate_multi_trv,
                                  afterheat_attribution_severity,
                                  ConfounderSeverity, BoostConfounder)
            from ..contracts import PredictionType
            # ── multi-TRV from authoritative per-device effective setpoints ──
            # F1: the ambiguity check sees BOTH newly WRITTEN devices
            # (dispatch.effective_setpoints) AND devices already HOLDING the boost
            # (dispatch.held_effective_setpoints, actual observed setpoints) — a held
            # device that diverges from the written ones now correctly raises
            # MULTI_TRV_AMBIGUOUS instead of being silently omitted.
            if dispatch is not None:
                effs = list(getattr(dispatch, "effective_setpoints", ()) or ())
                held_effs = list(getattr(dispatch, "held_effective_setpoints", ()) or ())
                base_sp = getattr(dispatch, "baseline_setpoint_c", None)
                dctype = getattr(dispatch, "device_control_type", "setpoint")
                applied = getattr(dispatch, "boost_applied_c", None)
                if (effs or held_effs) and base_sp is not None:
                    devices = [BoostDeviceDispatchEvidence(
                        slot=f"trv{i}", control_type=dctype,
                        requested_offset_c=applied,
                        effective_offset_c=round(float(sp) - float(base_sp), 4),
                        clamp_applied_c=(abs((applied or 0.0) - (float(sp) - float(base_sp)))
                                         if applied is not None else 0.0))
                        for i, sp in enumerate(effs)]
                    # Held devices ARE on the boost (their setpoint holds it) — successful,
                    # available, with their actual observed effective offset.
                    devices += [BoostDeviceDispatchEvidence(
                        slot=f"trvH{i}", control_type=dctype,
                        requested_offset_c=applied,
                        effective_offset_c=round(float(sp) - float(base_sp), 4),
                        clamp_applied_c=(abs((applied or 0.0) - (float(sp) - float(base_sp)))
                                         if applied is not None else 0.0))
                        for i, sp in enumerate(held_effs)]
                    total = int(getattr(dispatch, "targets_total", len(effs)) or len(effs))
                    failed = int(getattr(dispatch, "targets_failed", 0) or 0)
                    for j in range(max(0, total - len(effs)) + failed):
                        devices.append(BoostDeviceDispatchEvidence(
                            slot=f"trvF{j}", control_type=dctype, requested_offset_c=applied,
                            effective_offset_c=None, dispatch_succeeded=False))
                    mtv = evaluate_multi_trv(devices)
                    if mtv is not None:
                        flags.append(mtv.value)
            # ── afterheat interaction (high expected afterheat) ──
            try:
                ah = (getattr(zr, "last_predictions", {}) or {}).get(
                    PredictionType.EXPECTED_OVERSHOOT)
                exp_ah = float(ah.values.get("expected_overshoot")) if ah is not None else None
                if afterheat_attribution_severity(exp_ah, None) is ConfounderSeverity.DEGRADING:
                    flags.append(BoostConfounder.AFTERHEAT_INTERACTION.value)
            except Exception:
                pass
        except Exception as err:
            self._record_runtime_error("runtime_confounders", err)
        return tuple(flags)

    def _augment_confounders(self, episode, extra: tuple):
        if not extra:
            return episode
        merged = tuple(sorted(set(episode.confounder_flags or ()) | set(extra)))
        return replace(episode, confounder_flags=merged)

    # ── B2b-4d: deferred post-reach boost finalization ──────────────────────
    def _predicted_afterheat_duration_s(self, zr):
        from ..contracts import PredictionType
        pred = (zr.last_predictions or {}).get(PredictionType.AFTERHEAT_DURATION)
        try:
            v = pred.values.get("afterheat_duration") if pred else None
            return float(v) if v is not None else None
        except (AttributeError, TypeError, ValueError):
            return None

    @staticmethod
    def _offset_range_mixed(lo, hi) -> bool:
        """R1/F3: True iff a realized-offset range is MATERIALLY mixed OR MALFORMED.

        * both None            -> False (legacy / no boost — clean, backward compatible)
        * one-sided (one None) -> True  (F3: an incomplete range cannot certify "uniform")
        * a bool               -> True  (F3: a bool is not a numeric offset)
        * non-finite           -> True  (F3: NaN/inf)
        * inverted (min > max)  -> True  (F3: corrupt restore)
        * otherwise            -> (max - min) > MultiTrvParams.offset_spread_ambiguous_c,
          the same absolute quantisation/ambiguity floor the multi-TRV spread check uses,
          so a genuine step change (e.g. 1.0 -> 0.5) is flagged while sub-threshold jitter
          is not.

        Fail-closed: any malformed persisted/latched range becomes "mixed", so it is tagged
        BOOST_OFFSET_CHANGED (BLOCKING) and can never silently become a clean, full-
        reliability learning sample. Never raises."""
        if lo is None and hi is None:
            return False
        if _offset_range_malformed(lo, hi):
            return True
        from ..models.boost_reliability import MultiTrvParams
        return (float(hi) - float(lo)) > MultiTrvParams().offset_spread_ambiguous_c

    @classmethod
    def _boost_offset_mixed(cls, bctx) -> bool:
        """R1: same-decision mixed-offset check on the pending BoostUpdateContext's tracked
        realized-offset range (preserved from the original R1 fix)."""
        return cls._offset_range_mixed(getattr(bctx, "realized_offset_min_c", None),
                                       getattr(bctx, "realized_offset_max_c", None))

    @classmethod
    def _episode_offset_mixed(cls, episode) -> bool:
        """R1/F1: episode-scoped mixed-offset check on the range the OutcomeEpisodeBuilder
        latched across the WHOLE open episode — authoritative across decision transitions
        (PREHEAT->NORMAL) where the context tracker alone (keyed by decision_id) misses it."""
        return cls._offset_range_mixed(getattr(episode, "boost_realized_offset_min_c", None),
                                       getattr(episode, "boost_realized_offset_max_c", None))

    @staticmethod
    def _dispatch_boost_relevance(rec) -> float:
        """F1/F3/N1/F-B: rank a dispatch record by how much Boost-device / provenance
        evidence it carries, so a later UNBOOSTED cycle of the same decision never erases
        an earlier boosted-or-unreliable record. Higher = more relevant. A clean
        (no-device-boosted, reliable) record scores 0; a record where ANY device was
        boosted (authoritative exposure, independent of the conservative min), OR that is
        marked persistence-unreliable, OR a partial dispatch, scores higher and is
        retained until the owning episode closes/rejects. N2-safe: reads only the
        normalized record, never raw values."""
        if rec is None:
            return -1.0
        from .capture import record_any_device_boosted
        score = 0.0
        if record_any_device_boosted(rec):
            score += 2.0
        if getattr(rec, "persistence_unreliable", False):
            # F-B: unreliable provenance must survive a later clean dispatch of the same
            # decision — a clean record (score 0) can never overwrite it, so the episode
            # is still failed closed (no clean baseline) at close. F4 pruning still drops
            # it once its decision_id can no longer close an episode (bounded state).
            score += 2.0
        if getattr(rec, "dispatch_status", "not_attempted") == "partially_succeeded":
            score += 1.0
        return score

    def _device_states(self, snapshot) -> dict:
        return dict(getattr(snapshot, "device_states", {}) or {})

    def _control_type(self, snapshot) -> str:
        dispatch = getattr(snapshot, "boost_dispatch", None)
        return getattr(dispatch, "device_control_type", "setpoint") if dispatch else "setpoint"

    def _open_pending_boost(self, zr, episode, bctx, snapshot) -> None:
        """Open the single per-zone post-reach observer at thermal REACHED.

        Supersession (B2b-4e): a pre-existing pending for a DIFFERENT decision whose deadline
        has NOT passed is closed as BOOST_INTERRUPTED (superseded) — never silently
        overwritten and never as a positive outcome. An already-due pending is finalized
        regularly first."""
        from .boost_pending import (BoostPendingOutcome, _episode_to_dict,
                                    observation_window_s)
        from ..models import BoostOutcomeLifecycleState as _LS
        from datetime import timedelta
        try:
            old = zr.pending_boost_outcome
            if old is not None and old.decision_id != episode.decision_id:
                if old.is_due(snapshot.ts):
                    self._finalize_pending_boost(zr, old, reason="deadline")
                else:
                    old.add_confounder("superseded_by_new_decision")
                    old.state = _LS.INTERRUPTED.value
                    self._finalize_pending_boost(zr, old, reason="superseded_by_new_decision")
            elif old is not None and old.decision_id == episode.decision_id:
                return                          # same decision / retry -> no supersession
            end_ts = episode.end_ts
            window = observation_window_s(self._predicted_afterheat_duration_s(zr))
            deadline = (end_ts + timedelta(seconds=window)).isoformat()
            p = BoostPendingOutcome(
                zone_id=zr.zone_id, decision_id=episode.decision_id,
                episode_id=episode.episode_id,
                state=_LS.TARGET_REACHED_PENDING_OBSERVATION.value, target=episode.target,
                episode_end_ts=end_ts.isoformat(), observation_start_ts=end_ts.isoformat(),
                deadline_ts=deadline, last_valid_ts=end_ts.isoformat(),
                episode=_episode_to_dict(episode), boost_context=bctx.to_dict())
            p.seed_devices(end_ts.isoformat(), self._device_states(snapshot),
                           self._control_type(snapshot))
            zr.pending_boost_outcome = p
            zr.pending_boost_opened += 1   # diagnostics-only
        except Exception as err:
            self._record_runtime_error("open_pending_boost", err)

    def _tick_pending_boost(self, zr, snapshot) -> bool:
        """Advance the pending observer with this cycle's REAL sample + device states;
        finalize when due or interrupted. Returns True iff a model update happened."""
        from ..models import BoostOutcomeLifecycleState as _LS
        from .boost_pending import OBS_MAX_GAP_S
        p = zr.pending_boost_outcome
        if p is None:
            return False
        now_ts = snapshot.ts
        gap = p.gap_s(now_ts)
        continuity_gap = gap is not None and gap > OBS_MAX_GAP_S
        # real cross-cycle device availability (continuity gap => unknown not a device fault)
        p.ingest_devices(now_ts, self._device_states(snapshot), self._control_type(snapshot),
                         continuity_gap=continuity_gap)
        # continuity / interruption checks (restart gap, safety, context change)
        interrupt_reason = None
        if continuity_gap:
            interrupt_reason = "restart_gap"
        elif snapshot.window_open:
            interrupt_reason = "window_open"
        elif snapshot.heating_failure:
            interrupt_reason = "heating_failure"
        elif snapshot.target_c is not None and abs(float(snapshot.target_c) - p.target) > 0.1:
            interrupt_reason = "target_change"
        if interrupt_reason is not None:
            p.add_confounder(interrupt_reason)
            p.state = _LS.INTERRUPTED.value
            return self._finalize_pending_boost(zr, p, reason=interrupt_reason)
        temp = snapshot.indoor_temp.value if getattr(snapshot, "indoor_temp", None) is not None \
            else None
        valid = (getattr(snapshot, "indoor_temp_quality", None) is None
                 or str(getattr(snapshot.indoor_temp_quality, "value", "ok")) == "ok")
        p.ingest(now_ts, temp, valid=valid)
        if p.is_due(now_ts):
            return self._finalize_pending_boost(zr, p, reason="deadline")
        return False

    def _finalize_pending_boost(self, zr, p, *, reason: str) -> bool:
        """Crash-atomic, EXACTLY-once finalization (Variant A — single atomic zone snapshot).

        Order: (1) persist the finalization INTENT into the pending (finalized=True), (2) run
        BoostModel.update which dedups by decision_id and itself records the processed
        decision_id, (3) mark update_applied and clear the pending. The whole _ZoneRuntime
        (BoostState incl. processed_decision_ids AND the pending) serializes in ONE snapshot,
        so any crash restores a consistent state: a re-finalize after restore is idempotent
        because the model already holds the processed decision_id."""
        from ..models import BoostOutcomeLifecycleState as _LS
        updated = False
        try:
            episode = p.build_final_episode()
            from ..models import BoostUpdateContext
            bctx = BoostUpdateContext.from_dict(p.boost_context)
            bctx = replace(bctx, source_episode_id=episode.episode_id)
            p.finalized = True                  # (1) intent
            p.finalization_reason = reason
            if p.state != _LS.INTERRUPTED.value:
                p.state = _LS.FINALIZED.value
            if zr.orchestrator.apply_update("boost", episode, bctx):   # (2) idempotent update
                updated = True
                zr.model_update_counts["boost"] = zr.model_update_counts.get("boost", 0) + 1
            p.update_applied = True             # (3) effective (model dedup is the authority)
        except Exception as err:
            self._record_runtime_error("finalize_pending_boost", err)
        finally:
            zr.pending_boost_outcome = None     # clear; model dedup prevents any double update
        # diagnostics-only: every finalization counts; flag the interrupted ones.
        zr.pending_boost_finalized += 1
        if getattr(p, "state", None) == _LS.INTERRUPTED.value:
            zr.pending_boost_interrupted += 1
        return updated

    def _inject_baseline(self, zr: "_ZoneRuntime", bctx, episode, snapshot, dispatch=None):
        """B2b-3/3a: query comparable historical non-boost episodes -> expected duration.

        Causal: the cutoff is the boost DECISION time (bound episode start), and matching
        features are FROZEN at the decision (pending_baseline_ctx), never reconstructed from
        the episode end. Never raises; on any issue the context is unchanged
        (expected_non_boost_duration_s stays None => INSUFFICIENT_COMPARISON)."""
        try:
            from ..models import BaselineQuery
            frozen = zr.pending_baseline_ctx.pop(bctx.decision_id, {})
            q = BaselineQuery(
                learning_zone_id=zr.zone_id, decision_id=bctx.decision_id,
                episode_id=episode.episode_id,
                baseline_cutoff_ts=episode.start_ts.isoformat(),   # decision / bound start
                start_deficit_c=(bctx.start_deficit_c
                                 if bctx.start_deficit_c is not None
                                 else episode.target - episode.start_temp),
                target_temperature_c=episode.target,
                external_temperature_c=frozen.get("external_temperature_c"),
                heat_rate_used=frozen.get("heat_rate_used"), tpi_duty=None,
                time_of_day_bucket=episode.start_ts.hour,
                device_control_type=getattr(dispatch, "device_control_type", "setpoint")
                if dispatch is not None else frozen.get("device_control_type", "setpoint"),
                query_source="live_decision")
            est = zr.baseline_store.estimate(q)
            zr.last_baseline_estimate = est
            if est.expected_non_boost_duration_s is not None:
                return replace(
                    bctx, expected_non_boost_duration_s=est.expected_non_boost_duration_s,
                    baseline_reliability=est.reliability)
        except Exception as err:
            self._record_runtime_error("baseline_inject", err)
        return bctx

    def _maybe_store_baseline(self, zr: "_ZoneRuntime", episode, dispatch, snapshot) -> None:
        """B2b-3: build + store an authoritative non-boost baseline sample. Never raises."""
        if dispatch is None:
            return
        try:
            from ..models import build_non_boost_sample
            outdoor = snapshot.outdoor_temp.value if getattr(
                snapshot, "outdoor_temp", None) is not None else None
            reject_out: list = []
            sample = build_non_boost_sample(
                episode, dispatch, external_temperature_c=outdoor,
                heat_rate_used=self._baseline_heat_rate(zr),
                device_control_type=getattr(dispatch, "device_control_type", "setpoint"),
                sensor_reliability=1.0, reject_out=reject_out)
            if sample is not None:
                zr.baseline_store.add(sample)
            elif reject_out:
                # B2b-3b: count the diagnostic reason (e.g. boost_application_unknown).
                zr.baseline_store.record_rejection(reject_out[-1])
        except Exception as err:
            self._record_runtime_error("baseline_store", err)

    def _record_runtime_error(self, kind: str, err: Exception) -> None:
        # learning-internal errors must never reach control; counted only.
        self._runtime_errors = getattr(self, "_runtime_errors", 0) + 1

    def run_cycle_safe(self, inp: RuntimeCycleInput) -> RuntimeCycleResult:
        """Bridge entrypoint: NEVER raises; a failure cannot reach heating control."""
        try:
            return self.run_cycle(inp)
        except Exception as err:
            return RuntimeCycleResult(
                zone_id=getattr(inp, "zone_id", "?"), ts=getattr(inp, "ts", ""),
                mode=self._mode.value, decision_id=None, captured=False,
                errors=(RuntimeError("cycle_failed", getattr(inp, "zone_id", "?"),
                                     type(err).__name__),))

    # -- async lifecycle ------------------------------------------------

    async def async_setup(self) -> bool:
        self._initialized = True
        if self._persistence is None:
            return True
        # PersistenceOrchestrator.load() never raises — it catches a store read
        # failure internally, records a "load_failed:<Type>" warning and returns
        # None. That previously meant a failed load was indistinguishable, in the
        # restore-error view, from a clean "nothing persisted yet" load. Surface
        # it explicitly: any load_failed warning seen across the load is promoted
        # to a privacy-safe restore error (the warning itself is preserved in the
        # orchestrator's warnings/storage_warnings count). Setup stays non-fatal —
        # a failed load simply means no restore this session.
        _warn_before = len(self._persistence.warnings)
        data = await self._persistence.load()
        for w in self._persistence.warnings[_warn_before:]:
            if w.startswith("load_failed:"):
                self._restore_errors.append(f"store:{w}")
        from .persistence import LoadOutcome
        outcome = self._persistence.load_outcome
        if outcome is LoadOutcome.READ_FAILED:
            # PBH1 (L2): a temporary/failed read is NOT a fresh install. Preserve the
            # original payload — block all writes for this session — and keep deterministic
            # heating running on a fresh in-memory runtime (non-persistent this session).
            self._restore_outcome = "read_failed"
            self._block_writes("load_failed")
            return True
        if not data:
            # Confirmed MISSING (read succeeded, nothing stored) -> fresh install. Writes
            # are permitted so a genuinely new zone can persist what it learns.
            self._restore_outcome = "fresh_missing"
            return True
        self._restore_outcome = self._restore_payload(data)
        return True

    def _restore_payload(self, data: Mapping[str, Any]) -> str:
        # D6: record restore problems for observability WITHOUT changing the
        # restore/isolation semantics — a schema mismatch still discards the
        # payload, and per-segment restore still isolates/reinitialises.
        #
        # PBH1 (L2): classify the restore outcome and BLOCK writes for this session whenever
        # the original payload could not be safely and fully restored — an incompatible
        # runtime schema, an invalid zones structure, or any genuine per-segment restore
        # failure. The ONLY restore error that does NOT block is the D2-C1a per-bucket
        # quarantine (``...:quarantine:...``), a known-safe fine-grained isolation that
        # preserves the model's general learning by design. Returns a privacy-safe outcome
        # slug.
        if data.get("runtime_schema_version") != RUNTIME_SCHEMA_VERSION:
            self._restore_schema_mismatch = True
            self._restore_errors.append("schema_version_mismatch")
            self._block_writes("schema_incompatible")
            return "schema_incompatible"
        try:
            zones = data.get("zones", {})
            zone_items = list(zones.items())   # invalid zones structure raises here
        except Exception as err:
            self._restore_errors.append(f"zones:structure:{type(err).__name__}")
            self._block_writes("invalid_zones")
            return "malformed"
        for zid, zdata in zone_items:
            try:
                errs = self._zone(zid).restore(zdata)
            except Exception as err:
                # A whole-zone restore failure (e.g. a non-mapping zone payload) is a
                # genuine failure: isolate it, report it, and block writes.
                errs = (f"zone:restore:{type(err).__name__}",)
            if errs:
                # Only privacy-safe "segment:op:ExceptionType" / "...:quarantine:..." strings.
                self._restore_errors.extend(errs)
        # Any restore error that is NOT a benign D2-C1a bucket quarantine means the original
        # was not fully restored -> preserve it (block writes).
        if any(not _is_benign_quarantine_error(e) for e in self._restore_errors):
            self._block_writes("restore_malformed")
            return "malformed"
        return "ok"

    def _block_writes(self, reason: str) -> None:
        # PBH1 (L2): block persistence for this session when present. A runtime with no
        # injected store (``_persistence is None``) has NO save path at all, so there is
        # nothing to block — the preserve-the-original contract is trivially satisfied.
        if self._persistence is not None:
            self._persistence.block_writes(reason)

    def _build_payload(self) -> dict:
        return {
            "runtime_schema_version": RUNTIME_SCHEMA_VERSION,
            "le_version": self._config.le_version,
            "zones": {zid: zr.serialize() for zid, zr in sorted(self._zones.items())},
        }

    async def async_save_if_due(self) -> SaveTrigger:
        if self._persistence is None:
            return SaveTrigger.NONE
        return await self._persistence.maybe_save(self._clock(), self._build_payload)

    async def async_flush(self) -> bool:
        if self._persistence is None:
            return False
        # graceful flush persists open builder snapshots even if not strictly dirty
        return await self._persistence.flush(self._clock(), self._build_payload, force=True)

    async def async_unload(self) -> bool:
        flushed = await self.async_flush()
        return flushed

    def remove_zone(self, zone_id: str) -> None:
        self._zones.pop(zone_id, None)

    def reset(self) -> None:
        self._zones = {}
        self._initialized = False

    def mark_dirty(self, *, important: bool = False) -> None:
        if self._persistence is not None:
            self._persistence.mark_dirty(self._clock(), important=important)

    def health(self) -> RuntimeHealth:
        return RuntimeHealth(
            mode=self._mode.value, zones=len(self._zones), initialized=self._initialized,
            dirty=self._persistence.dirty if self._persistence else False,
            last_cycle_ts=self._last_cycle_ts,
            last_save=self._persistence.health()["last_save"] if self._persistence else None,
            open_decisions=sum(1 for z in self._zones.values()
                               if z.capture.open_decision is not None),
            open_comparisons=sum(len(z.open_comparisons) for z in self._zones.values()),
            model_errors=0,
            storage_warnings=len(self._persistence.warnings) if self._persistence else 0,
            model_update_total=sum(sum(z.model_update_counts.values())
                                   for z in self._zones.values()),
            prediction_snapshots=sum(z.ledger.size for z in self._zones.values()),
            model_update_counts=self._aggregate_model_update_counts(),
            control_policy_version=self._config.control_policy.policy_version,
            control_enabled=self.control_enabled,
            control_applied=sum(sum(z.control_ledger.summary()["applied_counts"].values())
                                for z in self._zones.values()),
            control_fallback=sum(z.control_ledger.summary()["fallback_count"]
                                 for z in self._zones.values()),
            control_rejections=self._aggregate_control_rejections(),
            reversion_count=self._reversion_count,
            restore_errors=len(self._restore_errors),
            restore_schema_mismatch=self._restore_schema_mismatch,
            restore_error_reasons=tuple(self._restore_errors),
            persistence_writes_blocked=(self._persistence.writes_blocked
                                        if self._persistence else False),
            persistence_block_reason=(self._persistence.block_reason
                                      if self._persistence else None),
            storage_load_outcome=(self._persistence.load_outcome.value
                                  if self._persistence else "not_loaded"),
            restore_outcome=self._restore_outcome,
            # Learning keeps collecting in-memory but cannot persist this session.
            learning_without_persistence=bool(
                self._persistence is not None and self._persistence.writes_blocked
                and self._initialized),
            failed_saves=(self._persistence.health().get("failed_saves", 0)
                          if self._persistence else 0),
            blocked_save_attempts=(self._persistence.blocked_save_attempts
                                   if self._persistence else 0))

    def pending_attribution_summary(self, zone_id: str) -> dict:
        """Return a compact, privacy-safe summary of pending attribution for one zone.

        Returns a zero-state dict on any error so callers need no special handling.
        """
        try:
            return self._zones[zone_id].pending_attribution_summary()
        except Exception:
            return {"schema_version": 1, "pending_context_count": 0,
                    "pending_dispatch_count": 0}

    def _aggregate_model_update_counts(self) -> dict:
        out: dict[str, int] = {}
        for z in self._zones.values():
            for name, count in z.model_update_counts.items():
                out[name] = out.get(name, 0) + count
        return out

    def _aggregate_control_rejections(self) -> dict:
        out: dict[str, int] = {}
        for z in self._zones.values():
            for reason, count in z.control_ledger.summary()["rejection_counts"].items():
                out[reason] = out.get(reason, 0) + count
        return out


class CoordinatorBridge:
    """Thin passive bridge: translate runtime values -> cycle, return diagnostics only.

    Guarantees: never raises into the caller, never returns a control command.
    """

    def __init__(self, runtime: LearningRuntime) -> None:
        self._runtime = runtime

    def process(self, inp: RuntimeCycleInput) -> RuntimeCycleResult:
        return self._runtime.run_cycle_safe(inp)


def _purpose_value(confidence_results: Mapping[str, Any], purpose: ConfidencePurpose) -> float:
    res = confidence_results.get(purpose.value)
    return float(res.value) if res is not None else 0.2
