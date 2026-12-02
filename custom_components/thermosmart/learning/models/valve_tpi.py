"""Adaptive parameters of the direct-valve TPI controller (pure Python).

Controller, for zones whose TRVs are ALL controlled by valve position::

    error        = target - (room + lead * rise)           [K]
    duty         = KP * error + hold * (target - outdoor)   [0..1]

  * ``KP``   proportional gain, 1/K. Fixed. Raising it destabilised fast rooms, and the old
             learned ratio heat-loss/heat-rate is no gain. Never learned here.
  * ``hold`` holding coefficient, 1/K: valve opening that keeps the room at a constant
             temperature, per K of difference between room target and outdoor temperature.
             Deterministic value 0.01. A wrong value shows as a lasting temperature error.
  * ``lead`` rise anticipation, minutes: how far ahead the current rise is continued. The
             radiator keeps heating after the valve has closed. Deterministic value 0.
  * ``rise`` slope of the fast room signal in K/min, only while the room clearly warms up.

What is learned from, and what is not
  Both parameters are learned from the TEMPERATURE the room shows. The valve position is
  only a command; it never counts as delivered heat. While the controller is settled,
  ``hold + KP * mean_error / (target - outdoor)`` is the coefficient that would have removed
  the remaining error. Windows with a saturated valve, a falling room despite demand (no
  heat available), a small indoor-outdoor difference, missing outdoor data or a disturbance
  are not used, so missing supply cannot drive the coefficient up.

From estimate to control
  An estimate becomes a candidate only after several consistent windows from different days.
  It is then applied in small steps. A step is judged by the temperatures observed AFTER it;
  a calculation alone cannot show how the room would have behaved otherwise. A step that made
  things worse in the direction it acts is taken back and learning pauses for a while;
  repeated failures switch the adaptation off for longer. Values that were not confirmed
  recently are not applied: the deterministic ones are.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Mapping, Optional

from .base import clamp, is_finite, median

VERSION = 1

HOLD_DEFAULT = 0.01
HOLD_MAX = 0.06
LEAD_DEFAULT = 0.0
LEAD_MAX_MIN = 60.0

# -- observation ---------------------------------------------------------------
MAX_GAP_S = 900.0                 # same limit as the episode pipeline
SETTLE_S = 7200.0                 # constant target AND room near it before a window may count
WINDOW_CYCLES = 12                # one hour of 5-minute cycles
MIN_OUTDOOR_DELTA_K = 6.0
MAX_WINDOW_ERROR_K = 1.0
MAX_WINDOW_DRIFT_K = 0.10         # between the two halves of a window
MAX_WINDOW_SWING_K = 0.12         # oscillating room: its mean error is no holding error
MAX_FALL_WITH_DEMAND_K = 0.05     # falling although heat is requested: no supply
DUTY_MIN, DUTY_MAX = 0.02, 0.95   # outside: saturated, the error says nothing about hold

# -- holding coefficient -------------------------------------------------------
HOLD_MIN_WINDOWS = 6
HOLD_MIN_HOURS_BETWEEN_STEPS = 20.0
HOLD_MAX_STEP = 0.004             # also the daily limit, see above
HOLD_MIN_STEP = 0.0006
HOLD_AGREE_WITHIN = 0.0045        # windows agreeing with the candidate ...
HOLD_AGREE_SHARE = 2 / 3          # ... and how many of them must
WINDOW_MAX_AGE_D = 10.0

# -- rise anticipation -----------------------------------------------------------
RISE_POINTS = 5
RISE_MIN_K_PER_MIN = 0.010        # below: noise, quantisation or a slow room
ANTICIPATION_MAX_K = 2.5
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
HARM_MARGIN_K = 0.03
HARM_MIN_K = 0.10
HARM_SWING_K = 0.08
HARM_MIN_EFFECT_K = 0.05          # a step that cannot move the room this much cannot have harmed
PAUSE_AFTER_HARM_D = 3.0
PAUSE_MAX_D = 30.0
FAILURE_MEMORY_D = 60.0
FAILURES_TO_SUSPEND = 3

_LOG = 40


@dataclass(frozen=True)
class ValveSample:
    """One executed control cycle."""

    ts: datetime
    target: float
    room: float                   # the (smoothed) room temperature the controller used
    fast: float                   # validated unsmoothed room temperature
    outdoor: Optional[float]
    duty: float                   # 0..1
    hold_used: float
    anticipation_k: float
    disturbed: bool = False


@dataclass(frozen=True)
class ValveParameters:
    hold: float
    lead_min: float
    hold_source: str              # "adaptive" | "deterministic:<reason>"
    lead_source: str

    @property
    def adaptive(self) -> bool:
        return self.hold_source == "adaptive" or self.lead_source == "adaptive"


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


class ValveTpiModel:
    """Learns ``hold`` and ``lead`` for one zone."""

    def __init__(self, kp: float) -> None:
        self._kp = kp
        self._reset_learned()
        self.reset_session()

    @property
    def kp(self) -> float:
        return self._kp

    def _reset_learned(self) -> None:
        self.hold = HOLD_DEFAULT
        self.lead = LEAD_DEFAULT
        self.good_hold = HOLD_DEFAULT
        self.good_lead = LEAD_DEFAULT
        self.hold_trust = _Trust()
        self.lead_trust = _Trust()
        # settled windows since the last change of hold: (ts, coefficient, error, swing);
        # coefficient is None when the window did not qualify for an estimate
        self.windows: list[tuple[datetime, Optional[float], float, float]] = []
        self.trial: Optional[dict[str, float]] = None
        self.changed_at: Optional[datetime] = None
        # finished recoveries: (ts, overshoot K, fastest rise K/min, stalled)
        self.recoveries: list[tuple[datetime, float, float, bool]] = []
        self.lead_day: tuple[str, float] = ("", 0.0)
        self.first_seen: Optional[datetime] = None

    # -- session ----------------------------------------------------------

    def reset_session(self) -> None:
        """Forget everything that needs uninterrupted observation; keep what was learned."""
        self._points: list[tuple[datetime, float]] = []
        self._window: list[ValveSample] = []
        self._target: Optional[float] = None
        self._since: Optional[datetime] = None
        self._recovery: Optional[dict[str, Any]] = None
        self._last: Optional[datetime] = None
        self._delta = 0.0

    # -- control ------------------------------------------------------------

    def parameters(self, now: datetime) -> ValveParameters:
        """Values for control; each falls back to its deterministic value on its own."""
        hold_no = self.hold_trust.applicable(now)
        lead_no = self.lead_trust.applicable(now)
        hold = HOLD_DEFAULT if hold_no else clamp(self.hold, 0.0, HOLD_MAX)
        lead = LEAD_DEFAULT if lead_no else clamp(self.lead, 0.0, LEAD_MAX_MIN)
        return ValveParameters(
            hold=hold, lead_min=lead,
            hold_source="deterministic:" + hold_no if hold_no else (
                "adaptive" if hold != HOLD_DEFAULT else "deterministic:unchanged"),
            lead_source="deterministic:" + lead_no if lead_no else (
                "adaptive" if lead > 0 else "deterministic:not_needed"))

    def rise(self, now: datetime, fast: float) -> float:
        """Slope of the fast room signal in K/min; 0 unless the room clearly warms up."""
        pts = [p for p in self._points if 0 < (now - p[0]).total_seconds() <= 1800]
        pts = (pts + [(now, fast)])[-RISE_POINTS:]
        if len(pts) < RISE_POINTS:
            return 0.0
        xs = [(t - pts[0][0]).total_seconds() / 60.0 for t, _ in pts]
        mx, my = sum(xs) / len(xs), sum(v for _, v in pts) / len(pts)
        var = sum((x - mx) ** 2 for x in xs)
        if var <= 0:
            return 0.0
        slope = sum((x - mx) * (v - my) for x, (_, v) in zip(xs, pts)) / var
        return slope if math.isfinite(slope) and slope >= RISE_MIN_K_PER_MIN else 0.0

    def anticipation(self, now: datetime, fast: float, lead_min: float) -> float:
        """Temperature still to come, in K."""
        if lead_min <= 0:
            return 0.0
        return min(ANTICIPATION_MAX_K, lead_min * self.rise(now, fast))

    # -- learning -------------------------------------------------------------

    def observe(self, s: ValveSample) -> bool:
        """Take in one executed cycle. Returns True when learned state changed."""
        if self._last is not None:
            gap = (s.ts - self._last).total_seconds()
            if gap <= 0 or gap > MAX_GAP_S:
                self.reset_session()
        self._last = s.ts
        if s.disturbed:
            self.reset_session()
            self._last = s.ts
            return False
        if self.first_seen is None:
            self.first_seen = s.ts
        if self._target is None or abs(s.target - self._target) > 0.05:
            started = self._target is not None and s.target - s.fast >= RECOVERY_MIN_DEFICIT_K
            self._target, self._since, self._window = s.target, s.ts, []
            self._recovery = ({"start": s.ts, "rise": 0.0, "near": None, "reached": None,
                               "last": [], "peak": -math.inf} if started else None)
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

    def _observe_recovery(self, s: ValveSample) -> bool:
        r = self._recovery
        if r is None:
            return False
        r["rise"] = max(r["rise"], self.rise(s.ts, s.fast))
        r["last"] = (r["last"] + [s.fast])[-3:]
        value = median(r["last"])                 # one noisy reading is no peak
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
        self._move_lead(ts, LEAD_GAIN * (overshoot - OVERSHOOT_GOAL_K) / rise)
        return True

    def _move_lead(self, ts: datetime, delta: float) -> None:
        day = ts.date().isoformat()
        used = self.lead_day[1] if self.lead_day[0] == day else 0.0
        room_left = max(0.0, LEAD_MAX_DAY_MIN - used)
        delta = clamp(delta, -LEAD_MAX_STEP_MIN, min(LEAD_MAX_STEP_MIN, room_left))
        before = self.lead
        self.lead = clamp(self.lead + delta, 0.0, LEAD_MAX_MIN)
        self.lead_day = (day, used + max(0.0, self.lead - before))

    # holding coefficient ---------------------------------------------------------

    def _observe_window(self, w: list[ValveSample]) -> bool:
        ts = w[-1].ts
        errors = [x.target - x.room for x in w]
        error = sum(errors) / len(errors)
        swing = math.sqrt(sum((e - error) ** 2 for e in errors) / len(errors))
        half = len(w) // 2
        drift = (sum(x.room for x in w[half:]) - sum(x.room for x in w[:half])) / half
        estimate = None
        self._delta = 0.0
        if all(x.outdoor is not None for x in w):
            delta = self._delta = sum(x.target - x.outdoor for x in w) / len(w)
            if (delta >= MIN_OUTDOOR_DELTA_K
                    and abs(error) <= MAX_WINDOW_ERROR_K
                    and abs(drift) <= MAX_WINDOW_DRIFT_K
                    and swing <= MAX_WINDOW_SWING_K
                    and not (error > 0 and drift < -MAX_FALL_WITH_DEMAND_K)
                    and all(DUTY_MIN < x.duty < DUTY_MAX for x in w)
                    and all(x.anticipation_k == 0 for x in w)):
                used = sum(x.hold_used for x in w) / len(w)
                estimate = clamp(used + self._kp * error / delta, 0.0, HOLD_MAX)
        self.windows = [x for x in self.windows if _days(ts, x[0]) <= WINDOW_MAX_AGE_D][-_LOG:]
        self.windows.append((ts, estimate, error, swing))
        if estimate is not None and \
                abs(estimate - self.hold) <= abs(estimate - HOLD_DEFAULT) + 1e-9:
            # The learned value explains the room at least as well as the deterministic one.
            self.hold_trust.confirm(ts)
        self._step_hold(ts)
        return True

    def _step_hold(self, ts: datetime) -> None:
        if self.hold_trust.paused(ts):
            return
        if self.trial is not None and self._trial_harmed(ts):
            return
        if self.changed_at is not None and \
                (ts - self.changed_at).total_seconds() < HOLD_MIN_HOURS_BETWEEN_STEPS * 3600:
            return
        if len(self.windows) < HOLD_MIN_WINDOWS:
            return
        estimates = [(t, e) for t, e, _, _ in self.windows if e is not None]
        if len(estimates) < HOLD_MIN_WINDOWS:
            return
        if self.changed_at is None:
            if len({t.date() for t, _ in estimates}) < CONFIRM_MIN_DAYS:
                return
            if not self._recoveries_known(ts):
                return
        values = [e for _, e in estimates]
        candidate = median(values)
        if sum(abs(v - candidate) <= HOLD_AGREE_WITHIN for v in values) < HOLD_AGREE_SHARE * len(values):
            return
        step = clamp(candidate - self.hold, -HOLD_MAX_STEP, HOLD_MAX_STEP)
        self.good_hold = self.hold                # passed a day of observed temperatures
        if abs(step) < HOLD_MIN_STEP:
            return
        self.trial = {"from": self.hold, "step": step,
                      # Temperature change this step causes in steady state.
                      "effect": abs(step) * self._delta / self._kp,
                      "error": median([abs(e) for _, _, e, _ in self.windows]),
                      "swing": median([s for _, _, _, s in self.windows])}
        self.hold = clamp(self.hold + step, 0.0, HOLD_MAX)
        self.changed_at = ts
        self.windows = []

    def _recoveries_known(self, ts: datetime) -> bool:
        """A higher holding coefficient increases recovery overshoot, so the first step waits
        until the anticipation has seen recoveries, or until it is clear there are none."""
        if len(self.recoveries) >= LEAD_MIN_RECOVERIES:
            return True
        return not self.recoveries and _days(ts, self.first_seen) >= 7.0

    def _trial_harmed(self, ts: datetime) -> bool:
        """Compare the latest observed temperatures with those before the last step.

        Judged with every new window until the next step replaces the trial."""
        latest = self.windows[-HOLD_MIN_WINDOWS:]
        if len(latest) < HOLD_MIN_WINDOWS:
            return False
        t = self.trial
        if t["effect"] < HARM_MIN_EFFECT_K:
            return False
        error = median([e for _, _, e, _ in latest])
        swing = median([s for _, _, _, s in latest])
        # A larger coefficient can only harm by overheating, a smaller one by underheating.
        # An error in the other direction is a changed situation, not a consequence.
        wrong_way = -math.copysign(1.0, t["step"]) * error
        if wrong_way <= max(HARM_MIN_K, t["error"] + HARM_MARGIN_K)                 and swing <= t["swing"] + HARM_SWING_K:
            return False
        self.hold = self.good_hold = clamp(t["from"], 0.0, HOLD_MAX)
        self.trial = None
        self.changed_at = ts
        self.windows = []
        self.hold_trust.fail(ts)
        return True

    # -- persistence and diagnostics -------------------------------------------

    def serialize(self) -> dict:
        return {
            "version": VERSION, "hold": self.hold, "lead": self.lead,
            "good_hold": self.good_hold, "good_lead": self.good_lead,
            "hold_trust": self.hold_trust.to_dict(), "lead_trust": self.lead_trust.to_dict(),
            "windows": [[t.isoformat(), c, e, s] for t, c, e, s in self.windows],
            "trial": dict(self.trial) if self.trial else None,
            "changed_at": self.changed_at.isoformat() if self.changed_at else None,
            "recoveries": [[t.isoformat(), o, r, s] for t, o, r, s in self.recoveries],
            "lead_day": list(self.lead_day),
            "first_seen": self.first_seen.isoformat() if self.first_seen else None,
        }

    def restore(self, data: Any) -> bool:
        """Restore a previous session. Anything invalid means: start from the defaults."""
        self._reset_learned()
        self.reset_session()
        if not isinstance(data, Mapping) or data.get("version") != VERSION:
            return False
        hold, lead = _num(data.get("hold"), 0.0, HOLD_MAX), _num(data.get("lead"), 0.0, LEAD_MAX_MIN)
        if hold is None or lead is None:
            return False
        self.hold, self.lead = hold, lead
        good_hold = _num(data.get("good_hold"), 0.0, HOLD_MAX)
        good_lead = _num(data.get("good_lead"), 0.0, LEAD_MAX_MIN)
        self.good_hold = HOLD_DEFAULT if good_hold is None else good_hold
        self.good_lead = LEAD_DEFAULT if good_lead is None else good_lead
        self.hold_trust = _Trust.from_dict(data.get("hold_trust"))
        self.lead_trust = _Trust.from_dict(data.get("lead_trust"))
        for item in data.get("windows") if isinstance(data.get("windows"), list) else []:
            if isinstance(item, (list, tuple)) and len(item) == 4 and _ts(item[0]) is not None:
                est = _num(item[1], 0.0, HOLD_MAX)
                err, swing = _num(item[2], -50.0, 50.0), _num(item[3], 0.0, 50.0)
                if err is not None and swing is not None:
                    self.windows.append((_ts(item[0]), est, err, swing))
        for item in data.get("recoveries") if isinstance(data.get("recoveries"), list) else []:
            if isinstance(item, (list, tuple)) and len(item) == 4 and _ts(item[0]) is not None:
                over, rise = _num(item[1], -50.0, 50.0), _num(item[2], 0.0, 5.0)
                if over is not None and rise is not None:
                    self.recoveries.append((_ts(item[0]), over, rise, item[3] is True))
        self.windows, self.recoveries = self.windows[-_LOG:], self.recoveries[-12:]
        trial = data.get("trial")
        if isinstance(trial, Mapping):
            values = {"from": _num(trial.get("from"), 0.0, HOLD_MAX),
                      "step": _num(trial.get("step"), -HOLD_MAX_STEP, HOLD_MAX_STEP),
                      "effect": _num(trial.get("effect"), 0.0, 50.0),
                      "error": _num(trial.get("error"), 0.0, 50.0),
                      "swing": _num(trial.get("swing"), 0.0, 50.0)}
            self.trial = values if all(v is not None for v in values.values()) else None
        self.changed_at = _ts(data.get("changed_at"))
        self.first_seen = _ts(data.get("first_seen"))
        day = data.get("lead_day")
        if isinstance(day, (list, tuple)) and len(day) == 2 and isinstance(day[0], str):
            self.lead_day = (day[0], _num(day[1], 0.0, LEAD_MAX_MIN) or 0.0)
        return True

    def diagnostics(self, now: datetime) -> dict:
        p = self.parameters(now)
        return {
            "hold_per_k": round(p.hold, 5), "hold_source": p.hold_source,
            "lead_min": round(p.lead_min, 1), "lead_source": p.lead_source,
            "learned_hold_per_k": round(self.hold, 5), "learned_lead_min": round(self.lead, 1),
            "last_good_hold_per_k": round(self.good_hold, 5),
            "last_good_lead_min": round(self.good_lead, 1),
            "windows": len(self.windows), "recoveries": len(self.recoveries),
            "hold_failures": len(self.hold_trust.failures),
            "lead_failures": len(self.lead_trust.failures),
            "trial_open": self.trial is not None,
        }
