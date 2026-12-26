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

from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional

from ..research_daily_schemas import (
    COMFORT_NO_VALUE, COMFORT_TOO_COLD, COMFORT_TOO_WARM, COMFORT_TOTAL, COMFORT_WINDOW,
)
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


# -- log of comfort starts (diagnostics only) ---------------------------------------

LOG_ENTRIES = 10
LATE_TOLERANCE_MIN = 10.0         # two cycles: a room is not late because a cycle was
LOG_WATCH_MIN = 180.0             # how long a room is watched after the comfort start
ON_TIME, LATE, NOT_REACHED = "on_time", "late", "not_reached"
CANCELLED = "cancelled"           # mode, target or schedule changed, Active Control off, summer
INTERRUPTED = "interrupted"       # not observed when it mattered (restart, no room temperature)
_RESULTS = (ON_TIME, LATE, NOT_REACHED, CANCELLED, INTERRUPTED)
_TIMES = ("comfort_start", "preheat_start", "reached")
_VALUES = ("planned_min", "target_c", "start_c", "comfort_c", "late_min")
_FLAGS = ("window_open", "heating_failure", "gap")


class ComfortStartLog:
    """The last comfort starts of the schedule: planned, started, reached, how late.

    Works with and without Learning. It only watches; nothing reads it to control anything."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []
        self._run: Optional[dict[str, Any]] = None     # the next comfort start, or a running one
        self._last: Optional[datetime] = None

    def observe(self, ts: datetime, *, event: Optional[datetime], applies: bool, target: Any,
                goal: Any, room: Any, preheating: bool, planned_min: Any, source: Any,
                window_open: bool, heating_failure: bool) -> None:
        """Take in one cycle.

        ``event``: the next comfort start, None in the comfort period. ``applies``: the schedule
        decides now. ``target``: comfort temperature; ``goal``: what the zone is heated to."""
        gap = self._last is not None and not 0 <= (ts - self._last).total_seconds() <= MAX_GAP_S
        self._last = ts
        target, goal, room = (_num(v, -50.0, 100.0) for v in (target, goal, room))
        run = self._run
        if run is not None:
            begun = ts >= run["comfort_start"]
            moved = not begun and event != run["comfort_start"]
            if moved or not applies or target is None or abs(target - run["target_c"]) > 0.05:
                self._finish(CANCELLED if run["preheat_start"] or run["watched"] else None)
                run = None
        if run is None:
            if not applies or event is None or target is None or ts >= event:
                return
            run = self._run = {
                "comfort_start": event, "preheat_start": None, "reached": None, "planned_min": None,
                "target_c": target, "start_c": None, "comfort_c": None, "late_min": None,
                "source": None, "window_open": False, "heating_failure": False, "gap": False,
                "watched": False}
            gap = False
        begun = ts >= run["comfort_start"]
        if preheating and run["preheat_start"] is None and not begun:
            run.update(preheat_start=ts, start_c=room, planned_min=_num(planned_min, 0.0, 1e4),
                       source=source if source in ("learned", "deterministic") else None)
        elif run["preheat_start"] is not None or begun:
            run["gap"] = run["gap"] or gap
        if run["preheat_start"] is None and not begun:
            return
        if run["reached"] is None:
            run["window_open"] = run["window_open"] or bool(window_open)
            run["heating_failure"] = run["heating_failure"] or bool(heating_failure)
            # A lower goal (forecast) is what the room can reach; an open window lowers it too,
            # but then the room is simply not warm.
            limit = target if window_open or goal is None else min(target, goal)
            if room is not None and room >= limit - REACHED_BAND_K:
                run["reached"] = ts
        if not begun:
            return
        after = (ts - run["comfort_start"]).total_seconds() / 60.0
        if not run["watched"]:
            run["watched"] = True
            if after <= LATE_TOLERANCE_MIN:
                run["comfort_c"] = room
        if run["reached"] is not None:
            late = (run["reached"] - run["comfort_start"]).total_seconds() / 60.0
            if late <= LATE_TOLERANCE_MIN:
                self._finish(ON_TIME, late)
            elif gap:
                self._finish(INTERRUPTED)               # it became warm unobserved
            else:
                self._finish(LATE, late)
        elif after >= LOG_WATCH_MIN:
            self._finish(INTERRUPTED if gap or room is None else NOT_REACHED)

    def _finish(self, result: Optional[str], late: Optional[float] = None) -> None:
        run, self._run = self._run, None
        if run is None or result is None:
            return
        if result == INTERRUPTED:
            run["reached"] = None
        run.pop("watched")
        run.update(result=result, late_min=None if late is None else round(late, 1))
        self.entries = (self.entries + [run])[-LOG_ENTRIES:]

    # -- output and persistence -----------------------------------------------------

    @staticmethod
    def _plain(run: Mapping[str, Any]) -> dict:
        return {k: v.isoformat() if isinstance(v, datetime) else v for k, v in run.items()}

    def snapshot(self) -> list[dict]:
        """The finished comfort starts, the oldest first."""
        return [self._plain(e) for e in self.entries]

    def serialize(self) -> dict:
        run = self._run
        if run is not None and run["preheat_start"] is None and not run["watched"]:
            run = None                                  # nothing happened yet
        return {"entries": self.snapshot(), "run": None if run is None else self._plain(run),
                "last": self._last.isoformat() if self._last is not None else None}

    @staticmethod
    def _parse(data: Any, finished: bool) -> Optional[dict]:
        if not isinstance(data, Mapping):
            return None
        out: dict[str, Any] = {k: _ts(data.get(k)) for k in _TIMES}
        out.update({k: _num(data.get(k), -1e5, 1e5) for k in _VALUES})
        out.update({k: data.get(k) is True for k in _FLAGS})
        out["source"] = data.get("source") if data.get("source") in ("learned", "deterministic") else None
        if out["comfort_start"] is None or out["target_c"] is None:
            return None
        if finished:
            out["result"] = data.get("result")
            return out if out["result"] in _RESULTS else None
        out["watched"] = data.get("watched") is True
        return out

    def restore(self, data: Any) -> None:
        """Take over the log of an earlier session; malformed parts are ignored."""
        if not isinstance(data, Mapping):
            return
        stored = data.get("entries") if isinstance(data.get("entries"), list) else []
        known = {e["comfort_start"] for e in self.entries}
        parsed = [e for e in (self._parse(d, True) for d in stored) if e is not None]
        self.entries = ([e for e in parsed if e["comfort_start"] not in known]
                        + self.entries)[-LOG_ENTRIES:]
        run, last = self._parse(data.get("run"), False), _ts(data.get("last"))
        if run is None or last is None or run["comfort_start"] in known:
            return
        if self._run is None or self._run["comfort_start"] == run["comfort_start"]:
            self._run, self._last = run, last           # the next cycle sees how long nobody watched


def late_rooms_per_day(logs: list[list[dict]]) -> dict[str, dict[str, int]]:
    """How many rooms had a comfort start on a day and how many were not warm in time.

    Many late rooms on one day point to the heat supply rather than to a room."""
    days: dict[str, dict[str, int]] = {}
    for log in logs:
        results: dict[str, bool] = {}
        for entry in log:
            if entry.get("result") in (ON_TIME, LATE, NOT_REACHED):
                day = str(entry["comfort_start"])[:10]
                results[day] = results.get(day, False) or entry["result"] != ON_TIME
        for day, late in results.items():
            count = days.setdefault(day, {"rooms": 0, "late": 0})
            count["rooms"] += 1
            count["late"] += late
    return dict(sorted(days.items())[-LOG_ENTRIES:])


COMFORT_BAND_K = 0.5              # further away from the target counts as too cold or too warm


class ComfortMinutes:
    """How long a room was too cold or too warm during the comfort period.

    It only watches; nothing reads it to control anything. The time between two cycles counts for
    what the first of them saw. A gap or a clock change does not count."""

    def __init__(self) -> None:
        self._last: Optional[datetime] = None
        self._seen: Optional[tuple[str, ...]] = None

    def observe(self, ts: datetime, *, applies: bool, target: Any, room: Any, window_open: bool,
                in_comfort: Callable[[datetime], bool]) -> dict[str, dict[str, float]]:
        """Take in one cycle; returns the new minutes as ``{UTC day: {kind: minutes}}``.

        ``applies``: the schedule decides now. ``target``: comfort temperature. ``in_comfort``:
        is this time in the comfort period?"""
        last, seen = self._last, self._seen
        self._last, self._seen = ts, self._kinds(target, room, window_open) if applies else None
        out: dict[str, dict[str, float]] = {}
        if last is None or seen is None or not 0 < (ts - last).total_seconds() <= MAX_GAP_S:
            return out
        at, end = last.astimezone(timezone.utc), ts.astimezone(timezone.utc)
        while at < end:                                 # a period and a day begin at a full minute
            until = min(end, at.replace(second=0, microsecond=0) + timedelta(minutes=1))
            if in_comfort(at):
                day = out.setdefault(at.date().isoformat(), {})
                for kind in seen:
                    day[kind] = day.get(kind, 0.0) + (until - at).total_seconds() / 60.0
            at = until
        return out

    @staticmethod
    def _kinds(target: Any, room: Any, window_open: bool) -> Optional[tuple[str, ...]]:
        target, room = _num(target, -50.0, 100.0), _num(room, -50.0, 100.0)
        if target is None:
            return None
        if window_open:
            return COMFORT_TOTAL, COMFORT_WINDOW
        if room is None:
            return COMFORT_TOTAL, COMFORT_NO_VALUE
        off = round(room - target, 2)
        if abs(off) <= COMFORT_BAND_K:
            return (COMFORT_TOTAL,)
        return COMFORT_TOTAL, COMFORT_TOO_COLD if off < 0 else COMFORT_TOO_WARM
