"""How a room responds: what both adaptive control laws learn in the same way (pure Python).

Rise anticipation (``lead``): the radiator keeps heating after the demand has ended. How far
ahead the current rise has to be continued is learned from the temperature peaks after finished
recoveries. Trust: confirmations, pauses and failures of a learned value.

Used by the direct-valve law (valve_tpi.py) and the setpoint law (setpoint_tpi.py).
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any, Mapping, Optional

from ...tpi import (
    ANTICIPATION_MAX_K, LEAD_DEFAULT_MIN, RISE_MIN_K_PER_MIN, RISE_POINTS, room_rise,
)
from .base import clamp, is_finite, median

LEAD_MAX_MIN = 60.0
MAX_GAP_S = 900.0                 # same limit as the episode pipeline
MAX_WINDOW_ERROR_K = 1.0
WINDOW_CYCLES = 12                # one hour of 5-minute cycles
SETTLE_S = 7200.0                 # constant target AND room near it before a window may count
WINDOW_MAX_AGE_D = 10.0

# -- rise anticipation -----------------------------------------------------------
RECOVERY_MIN_DEFICIT_K = 0.8
REACHED_BAND_K = 0.1
PEAK_WATCH_S = 5400.0
STALL_BAND_K = 0.6
STALL_S = 3600.0
RECOVERY_MAX_S = 6 * 3600.0
OVERSHOOT_GOAL_K = 0.15           # aiming lower makes the room arrive late and short
OVERSHOOT_START_K = 0.20          # anticipation starts only if it is needed
LEAD_GAIN = 0.5
LEAD_MAX_STEP_MIN = 5.0
LEAD_MAX_DAY_MIN = 8.0
LEAD_MIN_RECOVERIES = 3

# -- trust ------------------------------------------------------------------------
CONFIRM_MIN = 3
CONFIRM_MIN_DAYS = 2
CONFIRM_MAX_AGE_D = 21.0
PAUSE_AFTER_HARM_D = 3.0
PAUSE_MAX_D = 30.0
FAILURE_MEMORY_D = 60.0
FAILURES_TO_SUSPEND = 3

_LOG = 40


def _days(a: datetime, b: datetime) -> float:
    return (a - b).total_seconds() / 86400.0


class _Trust:
    """Confirmations, pauses and failures of one parameter."""

    def __init__(self) -> None:
        self.confirmed: list[datetime] = []
        self.pause_until: Optional[datetime] = None
        self.failures: list[datetime] = []

    def confirm(self, ts: datetime) -> None:
        self.confirmed = (self.confirmed + [ts])[-_LOG:]

    def applicable(self, now: datetime) -> str:
        """"" when the value may be applied, else the reason why not."""
        if self.suspended(now):
            return "suspended"
        recent = [c for c in self.confirmed if -0.01 <= _days(now, c) <= CONFIRM_MAX_AGE_D]
        if len(recent) < CONFIRM_MIN or len({c.date() for c in recent}) < CONFIRM_MIN_DAYS:
            return "unconfirmed"
        return ""

    def paused(self, now: datetime) -> bool:
        return self.pause_until is not None and now < self.pause_until

    def suspended(self, now: datetime) -> bool:
        return self.paused(now) and len(self._recent_failures(now)) >= FAILURES_TO_SUSPEND

    def _recent_failures(self, now: datetime) -> list[datetime]:
        return [f for f in self.failures if 0 <= _days(now, f) <= FAILURE_MEMORY_D]

    def fail(self, now: datetime) -> None:
        self.failures = self._recent_failures(now) + [now]
        n = len(self.failures)
        days = PAUSE_MAX_D if n >= FAILURES_TO_SUSPEND else PAUSE_AFTER_HARM_D * 2 ** (n - 1)
        self.pause_until = now + timedelta(days=days)

    def to_dict(self) -> dict:
        return {"confirmed": [c.isoformat() for c in self.confirmed],
                "pause_until": self.pause_until.isoformat() if self.pause_until else None,
                "failures": [f.isoformat() for f in self.failures]}

    @classmethod
    def from_dict(cls, data: Any) -> "_Trust":
        t = cls()
        if isinstance(data, Mapping):
            t.confirmed = _ts_list(data.get("confirmed"))
            t.failures = _ts_list(data.get("failures"))
            t.pause_until = _ts(data.get("pause_until"))
        return t


def _ts(value: Any) -> Optional[datetime]:
    try:
        ts = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return ts if ts.tzinfo is not None else None


def _ts_list(value: Any) -> list[datetime]:
    if not isinstance(value, list):
        return []
    return [t for t in map(_ts, value) if t is not None][-_LOG:]


def _num(value: Any, low: float, high: float) -> Optional[float]:
    try:
        if isinstance(value, bool) or not is_finite(value):
            return None
        return float(value) if low <= value <= high else None
    except OverflowError:
        return None


class RoomResponse:
    """Observation of one zone: settled windows, recoveries and the anticipation learned from them."""

    def _reset_response(self) -> None:
        self.lead = LEAD_DEFAULT_MIN
        self.good_lead = LEAD_DEFAULT_MIN
        self.lead_trust = _Trust()
        # finished recoveries: (ts, overshoot K, fastest rise K/min, stalled)
        self.recoveries: list[tuple[datetime, float, float, bool]] = []
        self.lead_day: tuple[str, float] = ("", 0.0)
        self.first_seen: Optional[datetime] = None

    # -- session ----------------------------------------------------------

    def reset_session(self) -> None:
        """Forget everything that needs uninterrupted observation; keep what was learned."""
        self._points: list[tuple[datetime, float]] = []
        self._window: list[Any] = []
        self._target: Optional[float] = None
        self._since: Optional[datetime] = None
        self._recovery: Optional[dict[str, Any]] = None
        self._last: Optional[datetime] = None

    def rise(self, now: datetime, fast: float) -> float:
        """Slope of the fast room signal in K/min; 0 unless the room clearly warms up."""
        return room_rise(self._points, now, fast)

    def applied_lead(self, now: datetime) -> tuple[float, bool]:
        """Minutes to use now, and whether they are confirmed. An unconfirmed value may be used in
        recoveries only (tpi.Recovery), and only up to the default."""
        lead = clamp(self.lead, 0.0, LEAD_MAX_MIN)
        if self.lead_trust.applicable(now):
            return min(lead, LEAD_DEFAULT_MIN), False
        return lead, True

    def anticipation(self, now: datetime, fast: float, lead_min: float) -> float:
        """Temperature still to come, in K."""
        if lead_min <= 0:
            return 0.0
        return min(ANTICIPATION_MAX_K, lead_min * self.rise(now, fast))

    # -- learning -------------------------------------------------------------

    def observe(self, s: Any) -> bool:
        """Take in one executed cycle. Returns True when learned state changed."""
        if self._last is not None:
            gap = (s.ts - self._last).total_seconds()
            if gap <= 0 or gap > MAX_GAP_S:
                self.reset_session()
        self._last = s.ts
        if s.disturbed or s.airing:
            # While a window is open but control still heats, the rise it uses goes on.
            points = [] if s.disturbed else (self._points + [(s.ts, s.fast)])[-RISE_POINTS:]
            self.reset_session()
            self._last, self._points = s.ts, points
            return False
        if self.first_seen is None:
            self.first_seen = s.ts
        if self._target is None or abs(s.target - self._target) > 0.05:
            started = self._target is not None and s.target - s.fast >= RECOVERY_MIN_DEFICIT_K
            self._target, self._since, self._window = s.target, s.ts, []
            self._recovery = ({"start": s.ts, "rise": 0.0, "near": None, "reached": None,
                               "last": [], "peak": -math.inf, "best": -math.inf} if started else None)
        elif abs(s.target - s.room) > MAX_WINDOW_ERROR_K:
            self._since = s.ts                    # still on the way: not settled yet
        changed = self._observe_recovery(s)
        self._points = (self._points + [(s.ts, s.fast)])[-RISE_POINTS:]
        self._window = (self._window + [s])[-WINDOW_CYCLES:]
        if (len(self._window) == WINDOW_CYCLES
                and (self._window[0].ts - self._since).total_seconds() >= SETTLE_S):
            window, self._window = self._window, []
            changed = self._observe_window(window) or changed
        return changed

    # rise anticipation ---------------------------------------------------------

    def _observe_recovery(self, s: Any) -> bool:
        r = self._recovery
        if r is None:
            return False
        r["rise"] = max(r["rise"], self.rise(s.ts, s.fast))
        r["last"] = (r["last"] + [s.fast])[-3:]
        value = median(r["last"])                 # one noisy reading is no peak
        if self._heats_again(s, r):
            return self._finish_recovery(s.ts, r["best"] - s.target, r["rise"], stalled=False)
        r["best"] = max(r["best"], value)
        if r["reached"] is None:
            if r["near"] is None and value >= s.target - STALL_BAND_K:
                r["near"] = s.ts
            if value >= s.target - REACHED_BAND_K:
                r["reached"] = s.ts
            elif r["near"] is not None and (s.ts - r["near"]).total_seconds() > STALL_S:
                return self._finish_recovery(s.ts, value - s.target, r["rise"], stalled=True)
            elif (s.ts - r["start"]).total_seconds() > RECOVERY_MAX_S:
                self._recovery = None
            return False
        r["peak"] = max(r["peak"], value)
        if (s.ts - r["reached"]).total_seconds() >= PEAK_WATCH_S:
            return self._finish_recovery(s.ts, r["peak"] - s.target, r["rise"], stalled=False)
        return False

    def _finish_recovery(self, ts: datetime, overshoot: float, rise: float, *, stalled: bool) -> bool:
        self._recovery = None
        if stalled and self.lead <= 0:
            return False                          # a weak supply, not our anticipation
        self.recoveries = (self.recoveries + [(ts, overshoot, rise, stalled)])[-12:]
        if self.lead_trust.paused(ts):
            return True
        if stalled:
            if len(self.recoveries) >= 2 and self.recoveries[-2][3]:
                # Twice in a row the room stopped short: the anticipation is too long.
                self.lead = min(self.good_lead, max(0.0, self.lead - LEAD_MAX_STEP_MIN))
                self.good_lead = self.lead
                self.lead_trust.fail(ts)
            else:
                self._move_lead(ts, -LEAD_MAX_STEP_MIN)
            return True
        self.lead_trust.confirm(ts)
        recent = [x for x in self.recoveries if _days(ts, x[0]) <= WINDOW_MAX_AGE_D and not x[3]]
        if self.lead <= 0:
            if (len(recent) < LEAD_MIN_RECOVERIES or len({x[0].date() for x in recent}) < CONFIRM_MIN_DAYS
                    or median([x[1] for x in recent]) <= OVERSHOOT_START_K):
                return True
        if rise < RISE_MIN_K_PER_MIN:
            return True                           # too slow for anticipation to act at all
        if 0.0 <= overshoot <= 2 * OVERSHOOT_GOAL_K:
            self.good_lead = self.lead
        self._move_lead(ts, LEAD_GAIN * (overshoot - self._overshoot_goal()) / rise)
        return True

    def _move_lead(self, ts: datetime, delta: float) -> None:
        day = ts.date().isoformat()
        used = self.lead_day[1] if self.lead_day[0] == day else 0.0
        room_left = max(0.0, LEAD_MAX_DAY_MIN - used)
        delta = clamp(delta, -LEAD_MAX_STEP_MIN, min(LEAD_MAX_STEP_MIN, room_left))
        before = self.lead
        self.lead = clamp(self.lead + delta, 0.0, LEAD_MAX_MIN)
        self.lead_day = (day, used + max(0.0, self.lead - before))

    def _recoveries_known(self, ts: datetime) -> bool:
        """A higher holding coefficient increases recovery overshoot, so the first step waits
        until the anticipation has seen recoveries, or until it is clear there are none."""
        if len(self.recoveries) >= LEAD_MIN_RECOVERIES:
            return True
        return not self.recoveries and _days(ts, self.first_seen) >= 7.0

    def _overshoot_goal(self) -> float:
        return OVERSHOOT_GOAL_K

    def _heats_again(self, s: Any, recovery: dict[str, Any]) -> bool:
        """Has the controller started to heat anew? What follows is not the radiator's afterheat."""
        return False

    def _observe_window(self, window: list[Any]) -> bool:
        raise NotImplementedError

    # -- persistence ----------------------------------------------------------------

    def _serialize_response(self) -> dict:
        return {
            "lead": self.lead, "good_lead": self.good_lead,
            "lead_trust": self.lead_trust.to_dict(),
            "recoveries": [[t.isoformat(), o, r, s] for t, o, r, s in self.recoveries],
            "lead_day": list(self.lead_day),
            "first_seen": self.first_seen.isoformat() if self.first_seen else None,
        }

    def _restore_response(self, data: Mapping) -> bool:
        lead = _num(data.get("lead"), 0.0, LEAD_MAX_MIN)
        if lead is None:
            return False
        self.lead = lead
        good_lead = _num(data.get("good_lead"), 0.0, LEAD_MAX_MIN)
        self.good_lead = 0.0 if good_lead is None else good_lead
        self.lead_trust = _Trust.from_dict(data.get("lead_trust"))
        for item in data.get("recoveries") if isinstance(data.get("recoveries"), list) else []:
            if isinstance(item, (list, tuple)) and len(item) == 4 and _ts(item[0]) is not None:
                over, rise = _num(item[1], -50.0, 50.0), _num(item[2], 0.0, 5.0)
                if over is not None and rise is not None:
                    self.recoveries.append((_ts(item[0]), over, rise, item[3] is True))
        self.recoveries = self.recoveries[-12:]
        self.first_seen = _ts(data.get("first_seen"))
        day = data.get("lead_day")
        if isinstance(day, (list, tuple)) and len(day) == 2 and isinstance(day[0], str):
            self.lead_day = (day[0], _num(day[1], 0.0, LEAD_MAX_MIN) or 0.0)
        return True
