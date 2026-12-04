"""Was the room warm when the comfort period began? Corrects the pre-heating time (pure Python).

Pre-heating time = response delay + deficit / heating rate, or the deterministic formula as long as
no rate is learned. The rate is measured while the room heats freely; the last tenths before the
target take longer, how much depends on the radiator, the valve and the supply. And some rooms never
deliver a usable rate. Instead of modelling all that, the result is measured: when did the room come
within REACHED_BAND_K of the comfort temperature, compared with the start of the comfort period?

Each undisturbed morning gives the factor that would have been right. Their median (a single
morning without supply says nothing) is approached in small steps. The learned rate and the
deterministic formula have different errors and therefore separate factors.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping, Optional

from .base import clamp
from .room_response import MAX_GAP_S, RECOVERY_MIN_DEFICIT_K, _days, _num, _ts

REACHED_BAND_K = 0.2
GOAL_MIN = 20.0                   # the room should come into the band this long before comfort
TOLERANCE = 0.03
FACTOR_MIN, FACTOR_MAX = 0.4, 1.5
WATCH_LATE_MIN = 60.0             # later than this counts as this
MAX_STEP = 0.10
EVENTS = 5
MIN_EVENTS = 3
MAX_AGE_D = 45.0                  # an older factor belongs to another season
START_TOLERANCE_MIN = 10.0
SOURCES = {"valid": "learned", "valid_hl_prior": "learned", "deterministic_baseline": "baseline"}


class PreheatTimingModel:
    def __init__(self) -> None:
        # per source: the factor in use and [(comfort start, factor that would have been right)]
        self.factors = {"learned": 1.0, "baseline": 1.0}
        self.events: dict[str, list[tuple[datetime, float]]] = {"learned": [], "baseline": []}
        self.reset_session()

    def reset_session(self) -> None:
        """Forget the running morning; keep what was learned."""
        self._run: Optional[dict[str, Any]] = None
        self._last: Optional[datetime] = None
        self._was_preheating = False

    def factor(self, now: datetime, status: str) -> float:
        """Factor for a pre-heating time with this status."""
        source = SOURCES.get(status)
        events = self.events.get(source)
        if not events or not -0.01 <= _days(now, events[-1][0]) <= MAX_AGE_D:
            return 1.0
        return clamp(self.factors[source], FACTOR_MIN, FACTOR_MAX)

    def observe(self, ts: datetime, *, target: float, room: float, preheating: bool,
                status: str, planned_min: float, disturbed: bool) -> bool:
        """Take in one executed cycle. Returns True when learned state changed."""
        gap = None if self._last is None else (ts - self._last).total_seconds()
        if gap is not None and not 0 < gap <= MAX_GAP_S:
            self.reset_session()
            gap = None
        started = preheating and not self._was_preheating and gap is not None
        self._last, self._was_preheating = ts, preheating
        if disturbed:
            self._run = None
            return False
        if started:
            self._run = None
            if status in SOURCES and planned_min > 0 and target - room >= RECOVERY_MIN_DEFICIT_K:
                self._run = {"start": ts, "target": target, "planned": planned_min,
                             "source": SOURCES[status], "base": planned_min / self.factor(ts, status),
                             "reached": None, "comfort": None}
            return False
        run = self._run
        if run is None:
            return False
        if abs(target - run["target"]) > 0.05:
            self._run = None                      # cancelled, or the target was changed
            return False
        if run["reached"] is None and room >= target - REACHED_BAND_K:
            run["reached"] = ts
        if run["comfort"] is None:
            if preheating:
                return False
            run["comfort"] = ts
            if (ts - run["start"]).total_seconds() / 60.0 < run["planned"] - START_TOLERANCE_MIN:
                self._run = None                  # it could not start in time: no evidence
                return False
        if run["reached"] is None and (ts - run["comfort"]).total_seconds() / 60.0 < WATCH_LATE_MIN:
            return False
        self._run = None
        needed = ((run["reached"] or ts) - run["start"]).total_seconds() / 60.0 + GOAL_MIN
        self._learn(run["comfort"], run["source"], needed / run["base"])
        return True

    def _learn(self, ts: datetime, source: str, ratio: float) -> None:
        events = [e for e in self.events[source] if _days(ts, e[0]) <= MAX_AGE_D]
        if not events:
            self.factors[source] = 1.0
        self.events[source] = events = (events + [(ts, ratio)])[-EVENTS:]
        if len(events) < MIN_EVENTS:
            return
        # The lower middle of an even number: one late morning is not enough.
        error = sorted(e[1] for e in events)[(len(events) - 1) // 2] - self.factors[source]
        if abs(error) > TOLERANCE:
            self.factors[source] = clamp(
                self.factors[source] + clamp(0.5 * error, -MAX_STEP, MAX_STEP), FACTOR_MIN, FACTOR_MAX)

    # -- persistence ----------------------------------------------------------------

    def serialize(self) -> dict:
        return {s: {"factor": self.factors[s], "events": [[t.isoformat(), v] for t, v in self.events[s]]}
                for s in self.factors}

    def restore(self, data: Any) -> bool:
        self.__init__()
        if not isinstance(data, Mapping):
            return False
        for source in self.factors:
            part = data.get(source)
            factor = _num(part.get("factor"), FACTOR_MIN, FACTOR_MAX) if isinstance(part, Mapping) else None
            if factor is None:
                self.__init__()
                return False
            self.factors[source] = factor
            for item in part.get("events") if isinstance(part.get("events"), list) else []:
                if isinstance(item, (list, tuple)) and len(item) == 2 and _ts(item[0]) is not None:
                    value = _num(item[1], 0.0, 100.0)
                    if value is not None:
                        self.events[source].append((_ts(item[0]), value))
            self.events[source] = self.events[source][-EVENTS:]
        return True
