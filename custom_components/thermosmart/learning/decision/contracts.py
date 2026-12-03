"""Typed contracts for the live decision record and the decision trace (pure Python).

The coordinator builds one ``LiveDecisionRecord`` per cycle (pre-dispatch, completed
after dispatch); the trace is derived from it for diagnostics. The public Home
Assistant surface (entities/config/services) is unchanged. No HA imports; no
dispatch here.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

DECISION_SCHEMA_VERSION = 1


class DecisionReason(Enum):
    SAFETY = "safety"
    FROST_PROTECTION = "frost_protection"
    USER_LOCK = "user_lock"
    MODE_LOCK = "mode_lock"
    WINDOW_OPEN = "window_open"
    ABSENCE = "absence"
    SUMMER = "summer"
    BASELINE = "baseline"
    LEARNING_APPLIED = "learning_applied"
    DEVICE_LIMIT = "device_limit"
    ANTI_CHATTER = "anti_chatter"


class FallbackReason(Enum):
    NONE = "none"
    SHADOW_MODE = "shadow_mode"
    CONTROL_REJECTED = "control_rejected"
    GUARD_BLOCKED = "guard_blocked"
    NO_PREDICTION = "no_prediction"
    SAFETY_OVERRIDE = "safety_override"
    POLICY_ERROR = "policy_error"


class DecisionMode(Enum):
    SHADOW = "shadow"
    CONTROL = "control"


@dataclass(frozen=True)
class DecisionTraceEntry:
    feature: str
    baseline_value: Optional[float]
    learning_value: Optional[float]
    final_value: Optional[float]
    applied: bool
    reason: str
    fallback_reason: str
    confidence: Optional[float]
    clamp_applied: float


@dataclass(frozen=True)
class DecisionTrace:
    zone_id: str
    ts: str
    mode: str
    decision_id: Optional[str]
    baseline_setpoint_c: Optional[float]
    final_setpoint_c: Optional[float]
    applied_any: bool
    entries: tuple[DecisionTraceEntry, ...]
    reason_codes: tuple[str, ...]
    schema_version: int = DECISION_SCHEMA_VERSION
    # User's configured comfort target; separate from baseline_setpoint_c which may
    # differ from it (preheat, weather and forecast adjustments).
    comfort_temperature_c: Optional[float] = None
    # Preheat / HeatRate / OnsetDelay trace fields.
    # Three semantically distinct time quantities (A = B + C):
    #   A = preheat_command_lead_time_min  (total, returned to coordinator)
    #   B = effective_onset_delay_min      (TRV→room; adaptive, separate from rate)
    #   C = effective_room_heating_duration_min  (only this drives HeatRate learning)
    preheat_minutes_learning: Optional[float] = None   # Learning value before any selection
    preheat_status: Optional[str] = None           # "valid", "deterministic_baseline", …
    preheat_baseline_minutes: Optional[float] = None  # deterministic baseline value
    selected_preheat_min: Optional[float] = None   # = preheat_command_lead_time_min (alias)
    heat_rate_c_per_h: Optional[float] = None
    heat_rate_confidence: Optional[float] = None
    heat_rate_status: Optional[str] = None
    # Onset delay (B): separate from heat rate; never folded into rate learning.
    effective_onset_delay_min: float = 0.0
    onset_delay_source: Optional[str] = None       # "valid" | "cold_start_prior" | None
    onset_delay_status: Optional[str] = None       # same as source for now
    effective_room_heating_duration_min: Optional[float] = None
    preheat_command_lead_time_min: Optional[float] = None
    # Context for onset-delay / schedule matching
    temperature_gap_c: Optional[float] = None      # comfort_temp - current_temp
    target_temperature_c: Optional[float] = None
    context_time_bucket: Optional[str] = None      # schedule period
    fallback_source: Optional[str] = None          # which fallback level was used
    preheat_fallback_used: bool = False
    # TPI authority chain: typed fields for no-double-apply verification
    tpi_duty_percent: Optional[float] = None          # TPI duty [0–100 %] this cycle
    tpi_baseline_setpoint_c: Optional[float] = None  # commanded TPI setpoint
    # Afterheat prediction (informational)
    afterheat_prediction_c: Optional[float] = None       # Learning EXPECTED_OVERSHOOT residual rise
    afterheat_prediction_status: Optional[str] = None    # "learned", "cold_start", "unavailable"
    afterheat_confidence: Optional[float] = None         # EXPECTED_OVERSHOOT prediction confidence
    final_device_setpoint_c: Optional[float] = None      # trv_setpoint after all authority

    def support_dict(self) -> dict:

        """Privacy-safe view: no entity names / internal ids."""
        return {
            "mode": self.mode,
            "comfort_temperature_c": self.comfort_temperature_c,
            "preheat_minutes_learning": self.preheat_minutes_learning,
            "preheat_status": self.preheat_status,
            "preheat_baseline_minutes": self.preheat_baseline_minutes,
            "selected_preheat_min": self.selected_preheat_min,
            "heat_rate_c_per_h": self.heat_rate_c_per_h,
            "heat_rate_confidence": self.heat_rate_confidence,
            "heat_rate_status": self.heat_rate_status,
            "effective_onset_delay_min": self.effective_onset_delay_min,
            "onset_delay_source": self.onset_delay_source,
            "onset_delay_status": self.onset_delay_status,
            "effective_room_heating_duration_min": self.effective_room_heating_duration_min,
            "preheat_command_lead_time_min": self.preheat_command_lead_time_min,
            "temperature_gap_c": self.temperature_gap_c,
            "target_temperature_c": self.target_temperature_c,
            "context_time_bucket": self.context_time_bucket,
            "fallback_source": self.fallback_source,
            "preheat_fallback_used": self.preheat_fallback_used,
            # TPI authority chain (explicit typed fields for audit)
            "tpi_duty_percent": self.tpi_duty_percent,
            "tpi_baseline_setpoint_c": self.tpi_baseline_setpoint_c,
            "afterheat_prediction_c": self.afterheat_prediction_c,
            "afterheat_prediction_status": self.afterheat_prediction_status,
            "afterheat_confidence": self.afterheat_confidence,
            "final_device_setpoint_c": self.final_device_setpoint_c,
            "baseline_setpoint_c": self.baseline_setpoint_c,
            "final_setpoint_c": self.final_setpoint_c, "applied_any": self.applied_any,
            "features": [
                {"feature": e.feature, "baseline": e.baseline_value, "learning": e.learning_value,
                 "final": e.final_value, "applied": e.applied, "reason": e.reason,
                 "fallback": e.fallback_reason, "confidence": e.confidence,
                 "clamp": e.clamp_applied}
                for e in self.entries],
            "reason_codes": sorted(self.reason_codes), "schema_version": self.schema_version,
        }


@dataclass(frozen=True)
class LiveDecisionRecord:
    """Authoritative record of one live coordinator decision cycle.

    Built incrementally during the real coordinator path (pre- and post-dispatch)
    via ``dataclasses.replace()``. ``DecisionTrace`` is derived from this record
    by ``compute_decision_trace_safe()`` — the resolver is never re-run for
    trace purposes.  ``decision_id`` links this record to any outcome captured
    later in the same episode.
    """
    decision_id: Optional[str]
    zone_id: str
    ts: str                                     # ISO 8601 UTC — snapshot at decision time
    mode: str                                   # "control" | "shadow"

    # ── baseline (TPI output, before Learning adjustment) ─────────────────────
    baseline_setpoint_c: Optional[float]        # commanded TPI setpoint
    final_setpoint_c: Optional[float]           # recommendation["trv_setpoint"]


    # ── preheat ──────────────────────────────────────────────────────────
    preheat_minutes: float                      # command_lead_time_min (A = onset + room)
    preheat_status: Optional[str]               # "valid"|"valid_hl_prior"|"deterministic_baseline"…

    # ── thermal rates (from TPI authority chain) ─────────────────────────
    heat_rate_c_per_h: Optional[float]
    heat_rate_confidence: Optional[float]
    heat_rate_source: Optional[str]             # "learned"|"deterministic_baseline"|…
    onset_delay_min: Optional[float]
    onset_delay_source: Optional[str]           # "valid"|"cold_start_prior"|…

    # ── dispatch result (completed after dispatch via dataclasses.replace()) ─
    dispatch_attempted: bool = False
    dispatch_path: Optional[str] = None         # "setpoint"|"direct_valve"|"none"
    dispatch_setpoint_c: Optional[float] = None # coordinator-level setpoint (pre-per-entity-clamp)
    dispatch_effective_setpoint_min_c: Optional[float] = None  # min actual per-device setpoint written
    dispatch_effective_setpoint_max_c: Optional[float] = None  # max actual per-device setpoint written
    dispatch_duty_pct: Optional[float] = None
    dispatch_succeeded: bool = False            # True iff dispatch_status == "fully_succeeded"
    dispatch_failure_reason: Optional[str] = None  # repr(exc) for outer exception; None = success
    dispatch_ts: Optional[str] = None
    # Per-entity dispatch truth (from asyncio.gather results / sequential calls)
    dispatch_status: str = "not_attempted"      # "not_attempted"|"already_satisfied"|"fully_succeeded"|"partially_succeeded"|"failed"
    dispatch_targets_total: int = 0             # entities where a NEW command was queued/attempted (succeeded+failed)
    dispatch_targets_succeeded: int = 0         # commands that completed without exception
    dispatch_targets_failed: int = 0            # commands that raised
    dispatch_failure_reasons: tuple = ()        # privacy-safe normalized error labels (no entity IDs)
    # D5a/O1: multi-device dispatch accounting (counts only, no entity IDs).
    # "already holding the requested setpoint within tolerance" is a distinct
    # category — never a new write, never "not attempted".
    dispatch_targets_held: int = 0              # devices already holding the requested setpoint (no new write)
    dispatch_targets_considered: int = 0        # devices that reached the write decision (held + attempted)
    dispatch_targets_excluded: int = 0          # devices excluded before the write decision
    dispatch_excluded_reasons: tuple = ()       # privacy-safe enum reasons: profile_inactive|unsupported|no_state
