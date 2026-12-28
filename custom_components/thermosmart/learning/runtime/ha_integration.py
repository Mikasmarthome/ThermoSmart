"""Home Assistant integration layer for the Learning runtime.

The ONLY glue between the live ThermoSmart coordinator and the Learning runtime.
It builds a typed ``RuntimeCycleInput`` from values the coordinator has
already computed, runs a prediction-only observation cycle behind a hard
guard, and stores diagnostics. This layer also exposes bounded
adaptive-control adjustments (preheat timing, adaptive TRV control); it never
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
from datetime import datetime
from typing import Any, Callable, Mapping, Optional

from ..clock import Clock
from ..contracts import DataQuality, Measurement
from ..contracts import PredictionType
from .capture import ControllerDecisionInput, DecisionType, RuntimeCycleInput, ScheduleTarget
from .ha_store import HomeAssistantStoreAdapter
from .lifecycle import (
    CoordinatorBridge,
    LearningRuntime,
    LearningRuntimeConfig,
    LearningRuntimeMode,
)

_LOGGER = logging.getLogger(__name__)
_ERROR_LOG_THROTTLE = 50  # log at most 1 of every N identical errors

def _zone_segment(zone_id: str) -> str:
    """Non-identifying, stable token for the store key (never an entity name).

    Delegates to the single consolidated implementation in
    ``learning/storage/naming.py`` (``naming.zone_segment()``) — same
    algorithm, same output; kept as a thin wrapper here so existing call
    sites in this module are unaffected.
    """
    from ..storage.naming import zone_segment
    return zone_segment(zone_id)


def _decision_type(recommendation: Mapping[str, Any]) -> DecisionType:
    try:
        if recommendation.get("preheat_minutes", 0) and recommendation.get("preheat_minutes", 0) > 0:
            return DecisionType.PREHEAT
        if recommendation.get("window_open") or recommendation.get("is_summer"):
            return DecisionType.IDLE
        return DecisionType.NORMAL
    except Exception:
        return DecisionType.UNKNOWN


def build_runtime_cycle_input(zone_id: str, recommendation: Mapping[str, Any], *,
                              weather: Optional[Mapping[str, Any]] = None,
                              schedule_comfort_time_utc: Optional[str] = None,
                              schedule_comfort_temperature_c: Optional[float] = None,
                              ts_iso: Optional[str] = None,
                              heating_failure: bool = False) -> RuntimeCycleInput:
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
    # When room sensors are configured but none is trusted this cycle, current_temp is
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
    # (truthful observation): controller_demand is the ACTUAL dispatched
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

    outdoor = None
    outdoor_source = None
    outdoor_last_updated = None
    if weather:
        ot = weather.get("outdoor_temp") or weather.get("temperature")
        if ot is not None:
            outdoor = Measurement(ot, DataQuality.OK)
            # Carry an opaque outdoor-temp source identity for outdoor-evidence
            # source-change detection. Observational only; never changes the Measurement
            # (quality stays OK) or any control/regime path. Absent -> None (unknown).
            _src = weather.get("temperature_source")
            outdoor_source = _src if isinstance(_src, str) and _src else None
            # Carry the HA state timestamp of that source for freshness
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
            preheat_active=bool(rec.get("preheat_minutes", 0)),
            mode=rec.get("mode")),
        window_open=rec.get("window_open"), heating_failure=heating_failure,
        outdoor_temp=outdoor, outdoor_source=outdoor_source,
        outdoor_last_updated=outdoor_last_updated,
        forecast_high=rec.get("forecast_high"),
        hvac_action=hvac_action)


class LearningShadowController:
    """Home Assistant bridge for Learning observation and adaptive-control
    suggestions, for one config entry / zone.

    Owns the prediction-only runtime and exposes safe, bounded adjustment
    helpers (preheat timing, adaptive TRV control). It does not dispatch a Home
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
        # Session-scoped, per-zone conditioned-Preheat activation state.
        # ``_cp_band``/``_cp_band_first_ts`` are the band-stability hysteresis tracker
        # (gate 7); ``_last_conditioned_preheat`` holds additive activation diagnostics.
        # NEVER persisted — a restart starts empty, so conditioned Preheat falls back to
        # the general rate until band stability is re-established (see
        # read_conditioned_preheat_diag / _conditioned_preheat_minutes).
        self._cp_band: Optional[int] = None
        self._cp_band_first_ts: Optional[str] = None
        # Timestamp of the LAST qualifying observation in the current streak. A new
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
        # A FAILED READ of this store blocks its saves for the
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
        # Read-failure save block (see episode store above).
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
        # Read-failure save block (see episode store above).
        self._research_store_blocked: bool = False
        # First time this dirty streak began (ISO ts); gates the debounce in
        # _async_save_research_daily_safe() — same rationale as the support
        # critical events counterpart above. Cleared on save.
        self._research_daily_first_dirty_ts: Optional[str] = None
        # Since when only data that may wait (comfort minutes) are unsaved.
        self._research_daily_waiting_since: Optional[str] = None
        self._research_daily_last_error: Optional[str] = None
        # Last freshness-gate verdict per model key (diagnostics only).
        self._freshness_gate: dict = {}
        # Models whose confidence gate is currently open (see _confidence_gate).
        self._confidence_open: set = set()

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

    def observe_safe(self, recommendation: Mapping[str, Any], *,
                     weather: Optional[Mapping[str, Any]] = None,
                     schedule_comfort_time_utc: Optional[str] = None,
                     schedule_comfort_temperature_c: Optional[float] = None,
                     heating_failure: bool = False) -> None:
        """Run one prediction-only observation cycle. Never raises; does not
        dispatch a Home Assistant service call.
        """
        if not self._enabled:
            return
        try:
            inp = build_runtime_cycle_input(
                self._zone, recommendation, weather=weather,
                schedule_comfort_time_utc=schedule_comfort_time_utc,
                schedule_comfort_temperature_c=schedule_comfort_temperature_c,
                heating_failure=heating_failure,
                ts_iso=self._utcnow_iso())
            self._last_result = CoordinatorBridge(self._runtime).process(inp)
        except Exception as err:
            self._record_error("cycle", err)

    def pause_safe(self) -> None:
        """Learning is no longer effective (either switch off). Never raises.

        Everything in progress is discarded, because its continuation would span a period
        nobody observed: open episodes and the observation context. Trained models, their
        evidence and their persistence stay."""
        try:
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
        # Isolate the READ so a read failure blocks this store's saves for the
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
            # Data of an earlier version was never limited; a file that is only read stays as it is.
            from datetime import datetime
            from ..storage.episode_persistence import prune_episode_entries
            result = prune_episode_entries(
                {"episodes": rebuilt}, episode_registry=self._capture_stores.episode_registry,
                now_utc=datetime.fromisoformat(self._utcnow_iso()))
            if result.pruned_episode_ids:
                self._episode_history = result.updated_payload["episodes"]
                self._episode_save_needed = True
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
            # A failed read preserves the original — never overwrite it with the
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

    def outcome_results_safe(self) -> dict:
        """Result split of the STORED outcome episodes, for diagnostics only.

        ``reached_count`` counts every episode that ended as "reached" (no upper limit);
        ``reached_overshot_count`` is the part that ended above the comfort band, and
        ``reached_overshot_started_above_count`` the part of those where the room was
        already above the band when the decision began, i.e. heating did not cause it.
        The success metric and the model scores are not affected. Never raises.
        """
        from ..episode_schemas import outcome_overshot
        reached = overshot = started_above = 0
        for entry in self.episode_history_snapshot().values():
            if not isinstance(entry, Mapping) or entry.get("episode_type") != "outcome" \
                    or entry.get("reason") != "reached":
                continue
            reached += 1
            try:
                target = float(entry["target"])
                tolerance = float(entry["comfort_tolerance_at_start"])
                if outcome_overshot("reached", float(entry["end_temp"]), target, tolerance):
                    overshot += 1
                    if outcome_overshot("reached", float(entry["start_temp"]), target, tolerance):
                        started_above += 1
            except (KeyError, TypeError, ValueError):
                continue  # reached, but not classifiable
        return {
            "reached_count": reached,
            "reached_overshot_count": overshot,
            "reached_overshot_started_above_count": started_above,
        }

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
            from ..episode_schemas import OutcomeEpisode, outcome_overshot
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
                "reached_overshot": outcome_overshot(
                    episode.reason.value, episode.end_temp, episode.target,
                    episode.comfort_tolerance_at_start),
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
    _RESEARCH_DAILY_WAIT_S = 3600.0

    def _save_debounce_elapsed(
        self, first_dirty_ts: Optional[str],
        wait_s: float = _SUPPORT_RESEARCH_SAVE_DEBOUNCE_S,
    ) -> bool:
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
        return (now_utc - first_utc).total_seconds() >= wait_s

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
            # Isolate the READ — a read failure blocks this store's saves for the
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
            # A failed read preserves the original — never overwrite it (even on a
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

    def record_device_command_safe(self, trv: str, kind: str) -> None:
        """Count one sent device command in today's bucket (diagnostics only). Never raises."""
        from ..research_daily_schemas import ResearchDailyObservation

        try:
            self.record_research_daily_observation_safe(ResearchDailyObservation(
                bucket_date=self._utcnow_iso()[:10], trv_commands={trv: {kind: 1}}))
        except Exception as err:
            self._research_daily_last_error = str(err)

    def record_window_pause_safe(self, day: str, trigger: str, minutes: float) -> None:
        """Add minutes of window pause to a day's bucket (diagnostics only). Never raises."""
        from ..research_daily_schemas import ResearchDailyObservation

        try:
            self.record_research_daily_observation_safe(ResearchDailyObservation(
                bucket_date=day, window_pause_minutes={trigger: minutes}))
        except Exception as err:
            self._research_daily_last_error = str(err)

    def record_comfort_minutes_safe(self, day: str, minutes: Mapping[str, float]) -> None:
        """Add minutes of the comfort period to a day's bucket (diagnostics only). Never raises.

        They grow with every cycle, so on their own they are written once an hour at most."""
        from ..research_daily_schemas import ResearchDailyObservation

        try:
            self.record_research_daily_observation_safe(ResearchDailyObservation(
                bucket_date=day, comfort_minutes=minutes), may_wait=True)
        except Exception as err:
            self._research_daily_last_error = str(err)

    def record_cycle_trigger_safe(self, trigger: str) -> None:
        """Count one control cycle by what started it (diagnostics only). Never raises.

        Grows with every cycle: on its own it is written once an hour at most."""
        from ..research_daily_schemas import ResearchDailyObservation

        try:
            self.record_research_daily_observation_safe(ResearchDailyObservation(
                bucket_date=self._utcnow_iso()[:10], cycle_triggers={trigger: 1}), may_wait=True)
        except Exception as err:
            self._research_daily_last_error = str(err)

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
        # Isolate the READ — a read failure blocks this store's saves for the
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

    async def _async_save_research_daily_safe(
        self, *, force: bool = False, wait_long: bool = True,
    ) -> None:
        """Persist research daily buckets best-effort. Non-fatal on error.

        Only writes when a capture-store foundation exists AND
        ``_research_daily_save_needed`` is True. Debounced like
        ``_async_save_support_critical_events_safe()`` (same
        ``_SUPPORT_RESEARCH_SAVE_DEBOUNCE_S`` window) so a bare setup-time
        aggregation does not itself write a `.storage` file on the very
        first coordinator refresh; ``force=True`` (unload/shutdown) always
        bypasses this, and waits longer for the write unless ``wait_long`` is False. Dirty flag remains True when save fails, ensuring
        the next periodic save opportunity retries; success clears it.
        Never raises.
        """
        waiting = self._research_daily_waiting_since
        if waiting is not None and (
                force or self._save_debounce_elapsed(waiting, self._RESEARCH_DAILY_WAIT_S)):
            self._research_daily_save_needed = True
        if self._capture_stores is None or not self._research_daily_save_needed:
            return
        if self._research_store_blocked:
            # A failed read preserves the original — never overwrite it (even on a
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
            self._research_daily_waiting_since = None
            status = await store.save(
                {"buckets": dict(self._research_daily_buckets)}, now_utc=now_utc,
                flush=force and wait_long)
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

    def record_research_daily_observation_safe(
        self, observation: Any, *, may_wait: bool = False,
    ) -> None:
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
        and gets silently ignored, does not mark it dirty). With ``may_wait``
        the change is written with the next save, after an hour at the latest.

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
                if may_wait:
                    if self._research_daily_waiting_since is None:
                        self._research_daily_waiting_since = self._utcnow_iso()
                    return
                if not self._research_daily_save_needed:
                    self._research_daily_first_dirty_ts = self._utcnow_iso()
                self._research_daily_save_needed = True
        except Exception as err:
            self._research_daily_last_error = str(err)

    @property
    def control_enabled(self) -> bool:
        return self._enabled and self._runtime.control_enabled

    def evidence_applicable(self, model_key: str) -> tuple:
        """Control gate: may ``model_key``'s learned evidence DRIVE ACTIVE CONTROL now?

        Returns ``(applicable, reason)``. Applicable only when the model's own
        ``last_update_ts`` is valid, not in the future and not past the model's STALE
        threshold (``models.base.assess_freshness``). Missing/invalid/future/stale evidence is
        NOT applied: the caller falls back to the deterministic path. The stored model is not
        modified; a new valid observation makes it applicable again. Fails closed. The result
        is also recorded for diagnostics (``freshness_gate_snapshot``). Never raises."""
        try:
            zr = self._runtime._zone(self._zone)
            applicable, reason = self._assess_evidence(zr.orchestrator.models.get(model_key))
            self._freshness_gate[model_key] = reason
            return applicable, reason
        except Exception as err:
            self._record_error("freshness_gate", err)
            self._freshness_gate[model_key] = "error"
            return False, "error"

    def _assess_evidence(self, model: Any) -> tuple:
        """The check behind ``evidence_applicable``. Reads only and records nothing."""
        from ..models.base import assess_freshness
        ts = getattr(getattr(model, "_state", None), "last_update_ts", None)
        now = self._utcnow_iso()
        a = assess_freshness(now, ts)
        applicable, reason = a.applicable, a.reason
        # Recent is not enough. One new episode must not revive a value that
        # mostly stands for old evidence: several recent episodes have to confirm it.
        history = getattr(getattr(model, "_state", None), "history", None)
        if applicable and history is not None:
            general = model._state.general
            n = getattr(general, "effective_n", None)
            if n is None:
                n = general.rise.effective_n
            if not history.representative(now, n):
                applicable, reason = False, "unconfirmed"
        return applicable, reason

    def _confidence_gate(self, model_key: str, confidence: float) -> bool:
        """Confidence gate with hysteresis (session state; a restart must qualify again)."""
        was_open = model_key in self._confidence_open
        limit = self._PREHEAT_KEEP_CONFIDENCE if was_open else self._PREHEAT_MIN_CONFIDENCE
        is_open = confidence >= limit            # NaN compares False and closes the gate
        (self._confidence_open.add if is_open else self._confidence_open.discard)(model_key)
        return is_open

    # ── adaptive direct-valve parameters ───────────────────────────────

    def read_valve_tpi_safe(self, *, fast: Optional[float], outdoor: Optional[float],
                            recovering: bool) -> dict:
        """Parameters of the direct-valve controller for THIS cycle. Never raises.

        ``{}`` means: use the deterministic controller unchanged."""
        if not self._enabled or fast is None:
            return {}
        try:
            model = self._runtime._zone(self._zone).valve_tpi
            now = datetime.fromisoformat(self._utcnow_iso())
            p = model.parameters(now)
            anticipation = (model.anticipation(now, float(fast), p.lead_min)
                            if p.lead_confirmed or recovering else 0.0)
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
                               anticipation_c, disturbed: bool, airing: bool = False) -> None:
        """Train the direct-valve parameters with one executed cycle. Never raises."""
        if not self._enabled:
            return
        try:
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
                    anticipation_k=float(anticipation_c), disturbed=bool(disturbed),
                    airing=bool(airing))):
                self._runtime.mark_dirty()
        except Exception as err:
            self._record_error("valve_tpi_observe", err)

    # ── adaptive setpoint parameters ───────────────────────────────────

    def read_setpoint_tpi_safe(self, *, target, fast: Optional[float],
                               outdoor: Optional[float], devices: list,
                               recovering: bool) -> dict:
        """Parameters of the setpoint controller for THIS cycle. Never raises.

        ``{}`` means: use the deterministic controller unchanged. ``adaptive`` False means: its law
        stays in charge, only the end of its recoveries uses ``anticipation_c`` (if any)."""
        if not self._enabled or fast is None or target is None:
            return {}
        try:
            from ..models.setpoint_tpi import PULSE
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
                # The rise anticipation does not depend on the holding offset: it also ends the
                # recoveries of the deterministic law (tpi.CoastSetpoint).
                if not model.fits(devices):
                    return {"adaptive": False, "diag": diag}
                anticipation = model.anticipation(now, float(fast), p.lead_min) if recovering else 0.0
                if not math.isfinite(anticipation):
                    return {}
                return {"adaptive": False, "diag": diag, "anticipation_c": anticipation,
                        "lead_learned": bool(p.lead_confirmed)}
            pulse = p.mode == PULSE
            if pulse:
                offset = p.hold * (float(target) - float(outdoor))
            else:
                offset = model.offset(p.trim, float(target), float(outdoor))
            anticipation = (model.anticipation(now, float(fast), p.lead_min)
                            if p.lead_confirmed or recovering else 0.0)
            if not (math.isfinite(offset) and math.isfinite(anticipation)):
                return {}
            return {"adaptive": True, "offset_c": offset, "anticipation_c": anticipation,
                    "lead_learned": bool(p.lead_confirmed),
                    "valve_hold": model.valve_hold(p.trim), "diag": diag,
                    "pulse": pulse, "hold": p.hold, "pulse_min": model.pulse_minutes(offset) if pulse else None}
        except Exception as err:
            self._record_error("setpoint_tpi_read", err)
            return {}

    def observe_setpoint_tpi_safe(self, *, target, room, fast, outdoor, setpoint, offset_c,
                                  anticipation_c, adaptive: bool, recovering: bool,
                                  commands: float, devices: list, disturbed: bool,
                                  duty: float = 0.0, fine_steps: bool = True,
                                  airing: bool = False) -> None:
        """Train the setpoint parameters with one executed cycle. Never raises."""
        if not self._enabled:
            return
        try:
            from ..models.setpoint_tpi import SetpointSample
            model = self._runtime._zone(self._zone).setpoint_tpi
            now = datetime.fromisoformat(self._utcnow_iso())
            # Next to a radiator that heats steadily, pulses would only disturb it.
            model.may_pulse = not any(d.endswith(":True") for d in devices)
            model.may_smooth = fine_steps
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
                    commands=float(commands), recovering=bool(recovering), duty=float(duty),
                    disturbed=bool(disturbed), airing=bool(airing))):
                self._runtime.mark_dirty()
        except Exception as err:
            self._record_error("setpoint_tpi_observe", err)

    # ── comfort-start feedback for the pre-heating time ─────────────────

    def observe_preheat_timing_safe(self, *, target, room, preheating: bool, status,
                                    planned_min, disturbed: bool) -> None:
        """Measure with one executed cycle whether pre-heating was in time. Never raises."""
        if not self._enabled:
            return
        try:
            model = self._runtime._zone(self._zone).preheat_timing
            if any(v is None or not math.isfinite(float(v)) for v in (target, room)):
                model.reset_session()
                return
            if model.observe(datetime.fromisoformat(self._utcnow_iso()), target=float(target),
                             room=float(room), preheating=bool(preheating),
                             status=str(status), planned_min=float(planned_min or 0.0), disturbed=bool(disturbed)):
                self._runtime.mark_dirty()
        except Exception as err:
            self._record_error("preheat_timing_observe", err)

    def preheat_factor_safe(self, status) -> Optional[float]:
        """Factor that measured comfort starts give the pre-heating time (diagnostics)."""
        try:
            model = self._runtime._zone(self._zone).preheat_timing
            return round(model.factor(datetime.fromisoformat(self._utcnow_iso()), str(status)), 2)
        except Exception:
            return None

    def freshness_gate_snapshot(self) -> dict:
        """Last gate verdict per model (``fresh``/``aging`` applied; others fell back, e.g.
        ``unconfirmed`` = too few recent episodes to trust the value)."""
        return dict(self._freshness_gate)

    def _get_learning_predictions_for_zone(self) -> dict:
        """Return last_predictions dict for the current zone. Isolated for testing."""
        try:
            zr = self._runtime._zone(self._zone)
            return getattr(zr, "last_predictions", {}) or {}
        except Exception:
            return {}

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
            DecisionMode, DecisionReason, DecisionTrace, DecisionTraceEntry)

        preheat_min = record.preheat_minutes
        preheat_status = record.preheat_status
        preheat_is_learning = preheat_status in ("valid", "valid_hl_prior")
        learned_preheat = preheat_is_learning and preheat_min > 0.0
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
            applied_any=learned_preheat,
            entries=(preheat_entry,),
            reason_codes=((DecisionReason.LEARNING_APPLIED if learned_preheat
                           else DecisionReason.BASELINE).value,),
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
            final_device_setpoint_c=(record.dispatch_setpoint_c
                                      if record.dispatch_setpoint_c is not None
                                      else record.final_setpoint_c),
        )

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
            _tpi_diag = recommendation.get("tpi_coef_diag") or {}
            trace_dict.update({
                # decision_id: links this trace to the lifecycle capture and any outcome record.
                "decision_id": trace.decision_id,
                "comfort_target_c": recommendation.get("effective_target"),
                "tpi_duty_c": recommendation.get("tpi_duty_cycle"),
                "tpi_baseline_setpoint_c": recommendation.get("trv_setpoint"),
                "tpi_valve_direct": bool(recommendation.get("tpi_valve_direct", False)),
                # HeatLoss authority trace (Variante B bounded adaptive heuristic)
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
                # Step-limiting transition audit fields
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
            # Afterheat prediction (informational: what the model expects after a heating run)
            from ..contracts import PredictionType as _PT
            _eo = self._get_learning_predictions_for_zone().get(_PT.EXPECTED_OVERSHOOT)
            trace_dict["afterheat_prediction_status"] = (
                "unavailable" if _eo is None
                else "cold_start" if getattr(_eo, "fallback_used", True) else "learned")
            if _eo is not None:
                trace_dict["afterheat_prediction_c"] = max(
                    0.0, float(_eo.values.get("expected_overshoot") or 0.0))
                trace_dict["afterheat_confidence"] = float(
                    getattr(_eo, "confidence", 0.0) or 0.0)
            # Outdoor-conditioned Preheat-ONLY decision trace (additive, diagnostic).
            # These describe the Preheat DURATION decision only and are clearly distinct from
            # the published general HeatRate prediction/confidence above — they never replace
            # a published value. Sourced from the recommendation (same cycle). Privacy-safe:
            # only the status slug, the integer band, the duration-difference and the applied
            # bound — no entity/zone names, no raw readings.
            try:
                _cp = recommendation.get("preheat_conditioned") or {}
                trace_dict.update({
                    # existing fields (preserved)
                    "preheat_conditioned_status": _cp.get("status"),
                    "preheat_conditioned_band": _cp.get("band"),
                    "preheat_conditioned_raw_duration_diff_min": _cp.get("raw_duration_diff_min"),
                    "preheat_conditioned_applied_bound": _cp.get("applied_bound"),
                    # Additive decision observability (same recommendation source)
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
            if trust_pred is not None and not self.evidence_applicable("forecast")[0]:  #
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
            if bias_pred is not None and not self.evidence_applicable("forecast")[0]:  #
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
    # warm ON TIME even for sluggish systems.  More aggressive than 0 (legacy learning engine cold
    # start), but NEVER invented — it's a principled physical prior.
    _DETERMINISTIC_HEAT_RATE_C_PER_H: float = 1.5
    # (The former _HEAT_LOSS_PRIOR_C_PER_H was removed in the follow-up: since
    # HeatRate is the observed NET rise, preheat duration no longer subtracts a
    # heat-loss term, so a heat-loss prior is no longer needed. HEAT_LOSS_RATE is
    # still surfaced as a diagnostic value; it just never enters the duration math.)
    # Absolute maximum preheat allowed from Learning (prevents runaway early starts).
    _PREHEAT_MAX_MIN: float = 180.0
    _PREHEAT_PROVEN_MAX_MIN: float = 240.0  # only after measured comfort starts (preheat_timing.py)
    # Minimum temperature deficit that justifies a preheat command (°C).
    _PREHEAT_MIN_DELTA_C: float = 0.5
    # Legacy alias kept for any external references; remove in v1.2
    _PREHEAT_FALLBACK_MIN: float = 60.0

    # ── outdoor-conditioned Preheat activation (policy B) ────────
    # Preheat-ONLY. These gate when a learned, outdoor-conditioned HeatRate bucket may
    # nudge the Preheat DURATION. The conditioned prediction is computed locally and
    # NEVER written into zr.last_predictions, so published predictions / TPI /
    # TRV / shadow planning are unaffected (they all read the general-only published
    # HEAT_RATE). is preserved: the conditioned rate is a NET rate and enters the
    # SAME duration arithmetic (no second HeatLoss subtraction).
    _CP_MIN_EVIDENCE: int = 10            # min conditioned bucket sample_count (gate 2)
    _CP_MIN_CONFIDENCE: float = 0.35      # min conditioned confidence, absolute (gate 2)
    _CP_FRESH_FUTURE_TOL_S: float = 120.0  # reject a source ts > 120 s in the future (gate 5)
    _CP_FRESH_MAX_AGE_S: float = 10800.0  # reject a source ts older than 3 h (gate 5)
    _CP_EDGE_GUARD_C: float = 0.5         # min distance from any bucket boundary (gate 6)
    _CP_STABILITY_MIN_S: float = 300.0    # min elapsed same-band time before activating (gate 7)
    # Max gap between two CONSECUTIVE qualifying observations for the stability streak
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
            if not self.evidence_applicable("onset_delay")[0]:  #
                return self._ONSET_DELAY_PRIOR_MIN, "stale_evidence_prior"
            delay = float(od_pred.values.get("onset_delay", self._ONSET_DELAY_PRIOR_MIN) or self._ONSET_DELAY_PRIOR_MIN)
            delay = max(0.0, min(delay, self._ONSET_DELAY_MAX_MIN))
            return round(delay, 1), "valid"
        except Exception as err:
            self._record_error("onset_delay_read", err)
        return self._ONSET_DELAY_PRIOR_MIN, "cold_start_prior"

    def read_preheat_minutes_safe(self, current_temp: Optional[float], comfort_temp: float,
                                  **outdoor) -> tuple:
        """Pre-heating time and its status, see ``_read_preheat_minutes``.

        Multiplied by what measured comfort starts have shown to be right for this room
        (models/preheat_timing.py; 1 without evidence). Only here a time may exceed
        ``_PREHEAT_MAX_MIN``: the room has proved that it needs it."""
        minutes, status = self._read_preheat_minutes(current_temp, comfort_temp, **outdoor)
        try:
            factor = self._runtime._zone(self._zone).preheat_timing.factor(
                datetime.fromisoformat(self._utcnow_iso()), status) if self._enabled else 1.0
            if factor != 1.0:
                minutes = round(min(minutes * factor, self._PREHEAT_PROVEN_MAX_MIN), 1)
        except Exception as err:
            self._record_error("preheat_timing_read", err)
        return minutes, status

    def _read_preheat_minutes(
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

        ``outdoor_temp``/``outdoor_source``/``outdoor_last_updated`` come from the
        CURRENT ``weather_data`` via the coordinator (NOT the previous cycle's snapshot).
        When every activation gate passes, an outdoor-conditioned HeatRate
        prediction (computed LOCALLY — never written to ``zr.last_predictions``) nudges the
        DURATION only, bounded tightly around the general duration. The returned ``status``
        string is unchanged ("valid"/"valid_hl_prior"); activation detail is exposed
        additively via ``read_conditioned_preheat_diag()``. Published predictions, TPI,
        TRV and shadow planning are unaffected (no second HeatLoss subtraction)
        is preserved.

        Three semantically distinct durations are kept separate (A = B + C):
        - **A Command Lead Time**: returned ``minutes``
        - **B Effective Heating Onset Delay**: from ``read_onset_delay_safe()``
          (cold-start prior = 5 min; adaptive once evidence accumulates)
        - **C Effective Room Heating Duration**: ``deficit / net_heat_rate × 60``

        Fallback hierarchy (no legacy learning engine reads at any level):
        1. Learning valid prediction (status "valid") — adaptive, confidence-gated
        2. Learning low-confidence → deterministic baseline (status "deterministic_baseline")
        3. No Learning evidence → deterministic baseline (status "deterministic_baseline")
        4. No temperature data → (0.0, "unavailable")
        5. Target already reached → (0.0, "target_reached")
        6. Shadow disabled → deterministic baseline (status "deterministic_baseline")
        """
        if not self._enabled:
            # Shadow disabled bypasses conditioned activation entirely.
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

            # Stale/future/invalid/missing HeatRate evidence must not drive preheat.
            _hr_ok, _hr_reason = self.evidence_applicable("heat_rate")
            if not _hr_ok:
                self._cp_abort(f"general:evidence_{_hr_reason}")
                return self.compute_deterministic_preheat_baseline(current_temp, comfort_temp)

            if current_temp is None:
                self._cp_abort("unavailable")
                return 0.0, "unavailable"

            deficit = comfort_temp - current_temp
            if deficit <= self._PREHEAT_MIN_DELTA_C:
                # A long run of target_reached reads must NOT accumulate stability.
                self._cp_abort("target_reached")
                return 0.0, "target_reached"

            if not self._confidence_gate("heat_rate", confidence):
                self._cp_abort("general:low_confidence")
                return self.compute_deterministic_preheat_baseline(current_temp, comfort_temp)

            # HEAT_LOSS_RATE gate: whether the HL prediction is a learned, confident value
            # (vs the safe prior). This now ONLY drives the diagnostic status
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
            # Afterheat shortens the duration — only when its evidence is applicable.
            # And only when it is learned and confident, like every other input here.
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
            # No second HEAT_LOSS subtraction and no new outdoor adjustment.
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
            # but HL uses the safe prior. NOTE: HL no longer affects the computed preheat
            # duration, so this distinction now reflects HL-prediction PROVENANCE only, not a
            # duration effect; it is retained unchanged to preserve compatibility for existing
            # consumers. A fallback must never be labelled "valid".
            _status = "valid" if _hl_valid else "valid_hl_prior"

            # Gate an outdoor-conditioned nudge to the DURATION only. Returns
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
        # An error before/while computing the conditioned nudge must also invalidate
        # the stability streak and clear the diagnostics (fail closed to the general path).
        self._cp_abort("general:error")
        return self.compute_deterministic_preheat_baseline(current_temp, comfort_temp)

    # ── outdoor-conditioned Preheat activation (policy B) ────────

    def _cp_abort(self, status: str) -> None:
        """A Preheat path that bypasses conditioned activation (an early
        return such as target_reached / deterministic_baseline / general fallback /
        unavailable / low confidence / error) MUST invalidate the pending band-stability
        streak AND clear the activation diagnostics. Without this, a qualifying band seen
        before a long run of ineligible reads (e.g. hours of target_reached) could satisfy
        the 300 s elapsed-time rule on the first new eligible read, and a stale ``activated``
        diagnostic could outlive its decision. Session-scoped, per-zone, never persisted.
        Never raises.

        Control-state reset (``_cp_reset_stability``) is SEPARATE from,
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
        reset semantics, matching the _cp_abort / _reset_and behaviour)."""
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
        """The fixed key set for the conditioned-Preheat diagnostic snapshot.
        Every field defaults to None / unavailable so a snapshot NEVER carries stale values
        from a previous cycle and 'unavailable' (None) is always distinct from a real 0.0.
        Legacy keys (band / raw_duration_diff_min / conditioned_evidence) are retained
        alongside the richer public names for existing consumers (decision trace, tests)."""
        from .outdoor_freshness import OutdoorFreshness
        return {
            # legacy keys (preserved for existing consumers)
            "status": None, "band": None, "raw_duration_diff_min": None,
            "conditioned_evidence": None,
            # shared keys (public + legacy name identical)
            "applied_bound": None, "conditioned_confidence": None,
            # Additive public fields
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
        """Additive, read-only diagnostics for the LAST conditioned-Preheat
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
        """Map a source-timestamp age (seconds; from ``_cp_source_age_s``) to the
        SAME liveness verdict the gate 5 uses — ONE source of truth so the exported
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
        """Current-cycle outdoor observability — source availability (the opaque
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
        prediction / TPI / TRV / shadow value is affected. Returns the Prediction or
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
        # Each outdoor band has its own age. Last winter's band must not be used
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
        """Apply the policy-B activation gates and, only if ALL pass, blend the
        conditioned duration toward the general one within tight asymmetric bounds. Returns
        ``a_general`` unchanged on any gate miss or GENUINE control failure. Manages the
        session-scoped, per-zone band-stability hysteresis.

        Control / diagnostics separation: the CONTROL decision and the stability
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
            # observations are <= _CP_MAX_OBS_GAP_S apart: a band change, a no-read gap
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
            # Fail closed EXACTLY as the baseline: general duration + reset
            # _cp_band/_cp_band_first_ts ONLY. _cp_band_last_ts is deliberately NOT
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
        """Observability-only outdoor-source freshness for the last cycle.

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

        Never reads legacy learning engine _heat_loss_ema.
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
        # Home Assistant stops without an unload: write what is still waiting. A storage that
        # hangs must not delay the stop for these diagnostic data.
        await self._async_save_research_daily_safe(force=True, wait_long=False)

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
                "stored_results": self.outcome_results_safe(),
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

    def learning_status_inputs_safe(self, preheat_status: Any = None) -> dict:
        """What the zone status (``learning_status.build_learning_status``) needs from the runtime.

        Read-only; creates nothing. Missing pieces are simply absent."""
        out: dict[str, Any] = {"models": {}, "gate": dict(self._freshness_gate), "evidence": {},
                               "valve": None, "setpoint": None, "preheat_factor": None, "preheat_events": {}}
        if not self._enabled:
            return out
        try:
            out["models"] = (self.learning_model_detail_safe() or {}).get("models", {})
            zr = self._zone_ro()
            if zr is None:
                return out
            # The gate remembers the last pre-heating and is empty after a restart; this is now.
            for name in ("heat_rate", "onset_delay", "afterheat"):
                try:
                    out["evidence"][name] = self._assess_evidence(zr.orchestrator.models.get(name))[1]
                except Exception:
                    out["evidence"][name] = "error"
            now = datetime.fromisoformat(self._utcnow_iso())
            for key, attr in (("valve", "valve_tpi"), ("setpoint", "setpoint_tpi")):
                try:
                    out[key] = getattr(zr, attr).diagnostics(now)
                except Exception:
                    out[key] = None
            try:
                timing = zr.preheat_timing
                out["preheat_events"] = {k: len(v) for k, v in timing.events.items()}
                out["preheat_factor"] = round(timing.factor(now, str(preheat_status or "")), 2)
            except Exception:
                pass
        except Exception as err:
            self._record_error("learning_status_inputs", err)
        return out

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
                    "disturbances": zr.pipeline.disturbance_summary(),
                    "counter_scope": "session_since_restart"}
        except Exception as err:
            self._record_error("builder_lifecycle", err)
            return {"available": False, "builders": {}}

    def preheat_comparison_stats_safe(self) -> dict:
        """Open preheat shadow-comparison counts + age distribution. Read-only.

        These comparisons are predicted-vs-legacy snapshots that accumulate in a
        bounded buffer and are NOT resolved against the realised outcome here, so
        'resolved' reflects only whether an actual_outcome has been attached
        (currently never, by design) — exposed to make the never-completing
        backlog measurable without implementing resolution.
        ``evaluation_status`` states this explicitly, so that ``resolved_count: 0``
        is not read as "every comparison failed"."""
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
                "evaluation_status": "not_evaluated",
                "evaluation_note": (
                    "comparisons are only collected (newest 200 kept) and never checked "
                    "against the real result; the counts say nothing about preheat quality"),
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
                # Persistence-safety gate (privacy-safe slugs only).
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
