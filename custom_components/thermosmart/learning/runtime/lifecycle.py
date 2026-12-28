"""LearningRuntime: passive shadow runtime foundation for Learning (pure core).

Ties capture -> evidence -> model orchestration -> shadow -> persistence into a
deterministic per-cycle pipeline across zones. STRICTLY passive: it returns only
typed diagnostics/shadow results and can never emit a control command. Any
failure is isolated per zone and surfaced as a structured RuntimeError —
"learning failure must never become heating failure". Async lifecycle methods use
an injected store + clock; there are no HA imports here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Optional

from ..confidence import ConfidencePurpose
from .capture import CaptureCoordinator, RuntimeCycleInput
from .orchestration import ModelOrchestrator
from .outdoor_conditioning import build_context as _build_outdoor_context
from .persistence import PersistenceOrchestrator, SavePolicy, SaveTrigger
from .pipeline import RuntimePipeline
from .prediction_ledger import PredictionSnapshot, PredictionSnapshotLedger
from .shadow import (
    PreheatParameters,
    ShadowOrchestrator,
)

RUNTIME_SCHEMA_VERSION = 1

# The ONLY restore-error shape that does NOT block writes — the per-bucket
# quarantine, which drops a single corrupt conditioned bucket while PRESERVING the model's
# general learning (a known-safe fine-grained isolation). Matched by its exact, strict format
# ``<model>:quarantine:<reason>:<count>`` so no unrelated or future restore-failure string
# (e.g. ``<model>:quarantine_summary:<ExcType>``, ``...:restore:<ExcType>``, an unsupported
# future format) can be misclassified as benign. Any error that is NOT this shape blocks
# writes to preserve the original payload.
_BENIGN_QUARANTINE_RE = re.compile(r"^[a-z0-9_]+:quarantine:[a-z0-9_]+:\d+$")


def _is_benign_quarantine_error(err: str) -> bool:
    return isinstance(err, str) and _BENIGN_QUARANTINE_RE.match(err) is not None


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
    control_enabled: bool = False
    reversion_count: int = 0
    # Restore-error observability. Session-scoped (set once at load): a
    # non-zero count or a schema mismatch means some persisted learned state
    # could not be restored and was reinitialised empty — so an empty model is
    # NOT silently presented as healthy. Reasons are "segment:op:ExceptionType"
    # / "schema_version_mismatch" strings only (no stored data).
    restore_errors: int = 0
    restore_schema_mismatch: bool = False
    restore_error_reasons: tuple = ()
    # Persistence-safety observability. ``persistence_writes_blocked`` is True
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
        self.cycles = 0
        self.last_cycle_ts: Optional[str] = None
        self.last_predictions: Mapping[Any, Any] = {}
        self.last_confidence: Mapping[str, Any] = {}
        self.last_preheat_plan: Any = None
        self.last_decision_id: Optional[str] = None
        self.last_regime: Optional[str] = None
        # Adaptive parameters of the direct-valve controller (used only for zones whose
        # TRVs are all controlled by valve position; see models/valve_tpi.py).
        from ...const import TPI_COEF_INT_DEFAULT
        from ..models.valve_tpi import ValveTpiModel
        self.valve_tpi = ValveTpiModel(TPI_COEF_INT_DEFAULT)
        # The same for zones with setpoint TRVs (models/setpoint_tpi.py).
        from ..models.setpoint_tpi import SetpointTpiModel
        self.setpoint_tpi = SetpointTpiModel()
        # What the learned pre-heating time lacks, measured at the start of comfort periods.
        from ..models.preheat_timing import PreheatTimingModel
        self.preheat_timing = PreheatTimingModel()

    def discard_in_progress(self) -> None:
        """Forget what only makes sense if observation continues without interruption."""
        self.pipeline.discard_open_episodes()
        self.valve_tpi.reset_session()
        self.setpoint_tpi.reset_session()
        self.preheat_timing.reset_session()
        self.capture.close_open_decision()
        self.open_comparisons.clear()
        self.last_regime = None

    def serialize(self) -> dict:
        return {"capture": self.capture.serialize(),
                "pipeline": self.pipeline.serialize(),
                "models": self.orchestrator.serialize_models(),
                "ledger": self.ledger.serialize(),
                "valve_tpi": self.valve_tpi.serialize(),
                "setpoint_tpi": self.setpoint_tpi.serialize(),
                "preheat_timing": self.preheat_timing.serialize(),
                "model_update_counts": dict(self.model_update_counts),
                "cycles": self.cycles, "last_cycle_ts": self.last_cycle_ts}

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
            # The first cycle reads the predictions before it makes new ones. Without them it would
            # pre-heat by the deterministic formula and its factor.
            self.last_predictions = self.orchestrator.collect_predictions()
        if "ledger" in data:
            try:
                self.ledger.restore(data["ledger"])
            except Exception as err:
                errors.append(f"ledger:restore:{type(err).__name__}")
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
        if "preheat_timing" in data and not self.preheat_timing.restore(data["preheat_timing"]):
            errors.append("preheat_timing:restore:defaults")
        self.model_update_counts = {k: v for k, v in data.get("model_update_counts", {}).items()
                                    if k in self.orchestrator.models}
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
        # Restore-error observability (session-scoped, set once at load).
        self._restore_errors: list[str] = []
        self._restore_schema_mismatch: bool = False
        # The distinct restore outcome for this session, set once at load.
        # "none" until setup runs; one of fresh_missing / ok / read_failed /
        # schema_incompatible / malformed afterwards.
        self._restore_outcome: str = "none"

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

        authoritative_change = False
        startup_ok = zr.cycles > self._config.startup_grace_cycles

        # cross-cycle episode pipeline -> completed authoritative episodes -> updates.
        # Transaction: completed episodes are fully materialised by the builders
        # before any model update; each update is eligibility-gated and isolated.
        pipe_result = zr.pipeline.process(snapshot)
        zr.last_regime = pipe_result.regime

        if startup_ok and not pipe_result.disturbed and not pipe_result.deduplicated:
            for ce in pipe_result.completed:
                # (learning-only): attach an outdoor-conditioning context for
                # HeatRate/HeatLoss when this episode's outdoor evidence passes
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
                # model acceptance, and persisting the history should not depend on it.
                self._emit_completed_episode(ce.episode)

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
            # A temporary/failed read is NOT a fresh install. Preserve the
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
        # Record restore problems for observability WITHOUT changing the
        # restore/isolation semantics — a schema mismatch still discards the
        # payload, and per-segment restore still isolates/reinitialises.
        #
        # Classify the restore outcome and BLOCK writes for this session whenever
        # the original payload could not be safely and fully restored — an incompatible
        # runtime schema, an invalid zones structure, or any genuine per-segment restore
        # failure. The ONLY restore error that does NOT block is the per-bucket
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
        # Any restore error that is NOT a benign bucket quarantine means the original
        # was not fully restored -> preserve it (block writes).
        if any(not _is_benign_quarantine_error(e) for e in self._restore_errors):
            self._block_writes("restore_malformed")
            return "malformed"
        return "ok"

    def _block_writes(self, reason: str) -> None:
        # Block persistence for this session when present. A runtime with no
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
            control_enabled=self.control_enabled,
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

    def _aggregate_model_update_counts(self) -> dict:
        out: dict[str, int] = {}
        for z in self._zones.values():
            for name, count in z.model_update_counts.items():
                out[name] = out.get(name, 0) + count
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
