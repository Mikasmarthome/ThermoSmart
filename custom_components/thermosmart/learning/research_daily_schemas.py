"""Typed schema for Learning Research Daily Buckets (pure Python, no Home Assistant).

Research Daily Buckets are bounded, per-day AGGREGATE counters/summaries —
never a raw event/episode log. They exist to answer longitudinal research
questions ("is ThermoSmart getting better?", "how often was heating
blocked?", "how stable is confidence?") from small, fixed-shape daily
rollups instead of an ever-growing raw history. Mirrors the existing
``episode_schemas.py``/``support_event_schemas.py`` pattern: a frozen
dataclass for one materialised bucket, plus a small, frozen "delta" dataclass
(``ResearchDailyObservation``) a producer merges into it one small increment
at a time — no builder/instrumentation logic here; the actual producers
(Support Critical Event aggregation, Learning Progress/confidence sampling)
live in the runtime shadow controller layer, see
``research_daily_persistence.py``'s module docstring for the pure
merge/persist pipeline they call into. Not every field has a live producer
yet — ``decision_count``/``heating_allowed_count``/``heating_blocked_count``
remain schema-defined but unproduced until a real per-decision runtime
signal exists (deliberately never estimated from Support Events).

``bucket_date`` (``YYYY-MM-DD``, UTC calendar date) is the only "identity"
a bucket carries — no zone id, no entity ids, no episode/decision ids. The
store this bucket will later belong to is expected to be zone-scoped by its
own store key, exactly like ``EpisodesStore``/``SupportCriticalEventStore``
— duplicating zone identity inside every bucket would be a second place that
could leak it. A future, separate export step may add an already-
pseudonymized zone reference at export time, never a raw zone id stored
here.

All counters are additive, bounded, non-negative integers; all sums are
finite floats; min/max/last fields track a running statistic across the
observations merged into that day. No entity ids, no raw episode/event data,
no trajectories, no HA object reprs — every field is a scalar aggregate by
construction, so (unlike Support Critical Events) no free-form ``details``
mapping is needed and no key-substring stripping applies here.

No HA imports. No control imports. No storage I/O. Never mutates its inputs.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

_BUCKET_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class InvalidBucketDateError(ValueError):
    """Raised when a bucket_date is not a well-formed, real calendar date."""


def _validate_bucket_date(value: str) -> str:
    """Validate ``YYYY-MM-DD`` and that it is a real calendar date.

    Raises InvalidBucketDateError on any malformed input — used only at
    dataclass construction time (eager, strict); downstream serialization
    stays defensive (skip/None) rather than raising, matching the rest of
    this schema family (episodes, support events).
    """
    if not isinstance(value, str) or not _BUCKET_DATE_RE.match(value):
        raise InvalidBucketDateError(f"bucket_date must be YYYY-MM-DD, got {value!r}")
    try:
        from datetime import date
        y, m, d = (int(p) for p in value.split("-"))
        date(y, m, d)
    except ValueError as err:
        raise InvalidBucketDateError(f"bucket_date is not a real calendar date: {value!r}") from err
    return value


RESEARCH_DAILY_SCHEMA_VERSION = 1

# Why a device command was sent. A command is one service call, not one motor movement.
COMMAND_KINDS = (
    "setpoint",              # regular control setpoint
    "mode",                  # HVAC mode a device needs before its setpoint
    "valve",                 # direct valve position
    "window_frost",          # setpoint while a window is open
    "external_temperature",  # room temperature sent to the device
    "temperature_source",    # own or external sensor selected
    "calibration",
    "watchdog",              # unwanted HVAC mode corrected
    "device_setting",        # device's own window detection or schedule switched off
    "season",                # summer
    "maintenance",           # valve maintenance
    "handover",              # device given back to its own control, or taken back
)
_TRV_SLOT_RE = re.compile(r"^(trv_[1-9]\d?|unassigned)$")


def clean_trv_commands(raw: Any) -> dict[str, dict[str, int]]:
    """``{slot: {kind: count}}`` with known slots, known kinds and positive counts only."""
    out: dict[str, dict[str, int]] = {}
    for slot, counts in raw.items() if isinstance(raw, Mapping) else ():
        if not isinstance(slot, str) or not _TRV_SLOT_RE.match(slot) or not isinstance(counts, Mapping):
            continue
        kept = {kind: counts[kind] for kind in COMMAND_KINDS
                if type(counts.get(kind)) is int and counts[kind] > 0}
        if kept:
            out[slot] = kept
    return out


def add_trv_commands(*parts: Any) -> dict[str, dict[str, int]]:
    """Sum of several ``{slot: {kind: count}}`` mappings; the inputs stay unchanged."""
    total: dict[str, dict[str, int]] = {}
    for part in parts:
        for slot, counts in clean_trv_commands(part).items():
            into = total.setdefault(slot, {})
            for kind, count in counts.items():
                into[kind] = into.get(kind, 0) + count
    return clean_trv_commands(total)


# What a window pause was detected by: a window contact, or the drop of the room temperature.
WINDOW_CONTACT, WINDOW_TEMPERATURE_DROP = WINDOW_TRIGGERS = ("contact", "temperature_drop")


# Minutes of the comfort period: all of them, and those in which the room was not at its target.
COMFORT_TOTAL, COMFORT_TOO_COLD, COMFORT_TOO_WARM, COMFORT_WINDOW, COMFORT_NO_VALUE = COMFORT_KINDS = (
    "total", "too_cold", "too_warm", "window_open", "no_value")


# What started a control cycle. Exactly one per cycle: the first thing that asked for it.
CYCLE_INTERVAL, CYCLE_STARTUP, CYCLE_WINDOW, CYCLE_PRESENCE, CYCLE_THERMOSTAT, CYCLE_SWITCH, \
    CYCLE_MODE, CYCLE_TARGET, CYCLE_GLOBAL_MODE, CYCLE_MAINTENANCE, CYCLE_HANDOVER = CYCLE_TRIGGERS = (
        "interval",      # nothing in particular, the regular interval
        "startup",       # first cycle after loading the zone
        "window",        # window contact, or the end of its delay
        "presence",      # person, or the end of a presence delay
        "thermostat",    # setpoint changed on the thermostat
        "switch",        # Active Control or Learning
        "mode",          # mode of the zone
        "target",        # temperature set by hand
        "global_mode",   # vacation or summer for all zones
        "maintenance",   # end of a valve maintenance
        "handover",      # returning the thermostat to its own control
    )


def clean_cycle_triggers(raw: Any) -> dict[str, int]:
    """``{trigger: count}`` with known triggers and positive counts only."""
    if not isinstance(raw, Mapping):
        return {}
    return {t: raw[t] for t in CYCLE_TRIGGERS if type(raw.get(t)) is int and raw[t] > 0}


def add_cycle_triggers(*parts: Any) -> dict[str, int]:
    """Sum of several ``{trigger: count}`` mappings; the inputs stay unchanged."""
    cleaned = [clean_cycle_triggers(part) for part in parts]
    return clean_cycle_triggers({t: sum(c.get(t, 0) for c in cleaned) for t in CYCLE_TRIGGERS})


def _clean_minutes(raw: Any, kinds: tuple[str, ...]) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        return {}
    return {k: float(v) for k in kinds
            if type(v := raw.get(k)) in (int, float) and math.isfinite(v) and v > 0}


def _add_minutes(parts: tuple[Any, ...], kinds: tuple[str, ...]) -> dict[str, float]:
    cleaned = [_clean_minutes(part, kinds) for part in parts]
    return _clean_minutes({k: sum(c.get(k, 0.0) for c in cleaned) for k in kinds}, kinds)


def clean_window_minutes(raw: Any) -> dict[str, float]:
    """``{trigger: minutes}`` with known triggers and positive, finite minutes only."""
    return _clean_minutes(raw, WINDOW_TRIGGERS)


def add_window_minutes(*parts: Any) -> dict[str, float]:
    """Sum of several ``{trigger: minutes}`` mappings; the inputs stay unchanged."""
    return _add_minutes(parts, WINDOW_TRIGGERS)


def clean_comfort_minutes(raw: Any) -> dict[str, float]:
    """``{kind: minutes}`` with known kinds and positive, finite minutes only."""
    return _clean_minutes(raw, COMFORT_KINDS)


def add_comfort_minutes(*parts: Any) -> dict[str, float]:
    """Sum of several ``{kind: minutes}`` mappings; the inputs stay unchanged."""
    return _add_minutes(parts, COMFORT_KINDS)


@dataclass(frozen=True)
class ResearchDailyBucket:
    """One materialised, bounded per-day aggregate for one zone's Research
    Export. Immutable — every update (see
    ``research_daily_persistence.record_research_daily_observation()``)
    returns a NEW bucket, never mutates this one in place, matching the
    immutable-replace style already used for episodes/support events.
    """
    schema_version: int
    bucket_date: str  # YYYY-MM-DD, UTC calendar date — no zone identity

    decision_count: int = 0

    heating_allowed_count: int = 0
    heating_blocked_count: int = 0

    trv_command_sent_count: int = 0
    trv_command_blocked_count: int = 0
    same_setpoint_block_count: int = 0
    trv_unavailable_count: int = 0

    window_hold_count: int = 0
    summer_hold_count: int = 0
    manual_override_count: int = 0

    boost_started_count: int = 0
    boost_blocked_count: int = 0
    boost_ended_count: int = 0

    sensor_unavailable_count: int = 0
    sensor_restored_count: int = 0
    fallback_used_count: int = 0

    outcome_resolved_count: int = 0
    outcome_success_count: int = 0
    outcome_failed_count: int = 0
    outcome_confounded_count: int = 0

    overshoot_sum_c: float = 0.0
    overshoot_count: int = 0
    undershoot_sum_c: float = 0.0
    undershoot_count: int = 0
    comfort_error_sum_c: float = 0.0
    comfort_error_count: int = 0

    learning_progress_min_pct: Optional[float] = None
    learning_progress_max_pct: Optional[float] = None
    learning_progress_last_pct: Optional[float] = None

    confidence_min: Optional[float] = None
    confidence_max: Optional[float] = None
    confidence_last: Optional[float] = None

    # {"trv_<position in the zone's configuration>": {command kind: count}}
    trv_commands: Mapping[str, Mapping[str, int]] = field(default_factory=dict)

    # {trigger: minutes of window pause}
    window_pause_minutes: Mapping[str, float] = field(default_factory=dict)

    # {kind: minutes of the comfort period}
    comfort_minutes: Mapping[str, float] = field(default_factory=dict)

    # {trigger: control cycles it started}
    cycle_triggers: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_bucket_date(self.bucket_date)
        for name in (
            "decision_count", "heating_allowed_count", "heating_blocked_count",
            "trv_command_sent_count", "trv_command_blocked_count",
            "same_setpoint_block_count", "trv_unavailable_count",
            "window_hold_count", "summer_hold_count", "manual_override_count",
            "boost_started_count", "boost_blocked_count", "boost_ended_count",
            "sensor_unavailable_count", "sensor_restored_count", "fallback_used_count",
            "outcome_resolved_count", "outcome_success_count", "outcome_failed_count",
            "outcome_confounded_count", "overshoot_count", "undershoot_count",
            "comfort_error_count",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative int, got {value!r}")
        for name in ("overshoot_sum_c", "undershoot_sum_c", "comfort_error_sum_c"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
        for name in (
            "learning_progress_min_pct", "learning_progress_max_pct", "learning_progress_last_pct",
            "confidence_min", "confidence_max", "confidence_last",
        ):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be None or a finite number, got {value!r}")


@dataclass(frozen=True)
class ResearchDailyObservation:
    """One small, additive delta to merge into a day's ResearchDailyBucket.

    All counter/sum fields default to zero and all statistic fields default
    to None — a caller only sets what it actually observed this call
    (typically: one Support Critical Event, one outcome resolution, or one
    learning-progress/confidence reading), never a full bucket rewrite.
    Nothing anywhere constructs one of these yet — this is the pure delta
    shape a future, separately-approved producer step would populate from
    Support Events / completed episodes / ``learning_progress_safe()``.
    """
    bucket_date: str

    decision_count: int = 0

    heating_allowed_count: int = 0
    heating_blocked_count: int = 0

    trv_command_sent_count: int = 0
    trv_command_blocked_count: int = 0
    same_setpoint_block_count: int = 0
    trv_unavailable_count: int = 0

    window_hold_count: int = 0
    summer_hold_count: int = 0
    manual_override_count: int = 0

    boost_started_count: int = 0
    boost_blocked_count: int = 0
    boost_ended_count: int = 0

    sensor_unavailable_count: int = 0
    sensor_restored_count: int = 0
    fallback_used_count: int = 0

    outcome_resolved_count: int = 0
    outcome_success_count: int = 0
    outcome_failed_count: int = 0
    outcome_confounded_count: int = 0

    overshoot_c: Optional[float] = None      # one new overshoot sample, if any
    undershoot_c: Optional[float] = None     # one new undershoot sample, if any
    comfort_error_c: Optional[float] = None  # one new comfort-error sample, if any

    learning_progress_pct: Optional[float] = None  # one new progress reading, if any
    confidence: Optional[float] = None              # one new confidence reading, if any

    trv_commands: Mapping[str, Mapping[str, int]] = field(default_factory=dict)  # newly sent
    window_pause_minutes: Mapping[str, float] = field(default_factory=dict)       # newly passed
    comfort_minutes: Mapping[str, float] = field(default_factory=dict)            # newly passed
    cycle_triggers: Mapping[str, int] = field(default_factory=dict)               # newly started

    def __post_init__(self) -> None:
        _validate_bucket_date(self.bucket_date)
