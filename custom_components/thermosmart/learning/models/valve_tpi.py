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
             radiator keeps heating after the valve has closed. Deterministic value 12, in
             recoveries only (tpi.Recovery).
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
  repeated failures switch the adaptation off for longer. A step does not change the valve
  opening the room needs (the room settles where the proportional term makes up for it); a
  clearly larger need in the direction of the harm (less supply, a colder day) is a changed
  situation, not a consequence of the step. Values that were not confirmed
  recently are not applied: the deterministic ones are.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Optional

from .base import clamp, median
from .room_response import (
    CONFIRM_MIN_DAYS, MAX_WINDOW_ERROR_K, WINDOW_MAX_AGE_D,
    RoomResponse, _LOG, _Trust, _days, _num, _ts,
)

VERSION = 1

HOLD_DEFAULT = 0.01
HOLD_MAX = 0.06

# -- observation ---------------------------------------------------------------
MIN_OUTDOOR_DELTA_K = 6.0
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

# -- harm ------------------------------------------------------------------------
HARM_MARGIN_K = 0.03
HARM_MIN_K = 0.10
HARM_SWING_K = 0.08
HARM_WITHIN_D = 3.0                # what goes wrong later has another reason
HARM_MIN_EFFECT_K = 0.05          # a step that cannot move the room this much cannot have harmed
HARM_NEED_SHIFT = 0.05            # mean valve opening; a larger change of need is another situation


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
    airing: bool = False          # a window is open, but its open delay is not over


@dataclass(frozen=True)
class ValveParameters:
    hold: float
    lead_min: float
    hold_source: str              # "adaptive" | "deterministic:<reason>"
    lead_source: str
    lead_confirmed: bool = False

    @property
    def adaptive(self) -> bool:
        return self.hold_source == "adaptive" or self.lead_source == "adaptive"


class ValveTpiModel(RoomResponse):
    """Learns ``hold`` and ``lead`` for one zone."""

    def __init__(self, kp: float) -> None:
        self._kp = kp
        self._reset_learned()
        self.reset_session()

    @property
    def kp(self) -> float:
        return self._kp

    def _reset_learned(self) -> None:
        self._reset_response()
        self.hold = HOLD_DEFAULT
        self.good_hold = HOLD_DEFAULT
        self.hold_trust = _Trust()
        # settled windows since the last change of hold: (ts, coefficient, error, swing, duty);
        # coefficient is None when the window did not qualify for an estimate, duty (the mean
        # valve opening) None when it is not known (state of an older version)
        self.windows: list[tuple[datetime, Optional[float], float, float, Optional[float]]] = []
        self.trial: Optional[dict[str, float]] = None
        self.changed_at: Optional[datetime] = None

    # -- session ----------------------------------------------------------

    def reset_session(self) -> None:
        super().reset_session()
        self._delta = 0.0

    # -- control ------------------------------------------------------------

    def parameters(self, now: datetime) -> ValveParameters:
        """Values for control; each falls back to its deterministic value on its own."""
        hold_no = self.hold_trust.applicable(now)
        lead_no = self.lead_trust.applicable(now)
        hold = HOLD_DEFAULT if hold_no else clamp(self.hold, 0.0, HOLD_MAX)
        lead, confirmed = self.applied_lead(now)
        return ValveParameters(
            hold=hold, lead_min=lead,
            hold_source="deterministic:" + hold_no if hold_no else (
                "adaptive" if hold != HOLD_DEFAULT else "deterministic:unchanged"),
            lead_source="deterministic:" + lead_no if lead_no else (
                "adaptive" if lead > 0 else "deterministic:not_needed"),
            lead_confirmed=confirmed)

    # -- learning the holding coefficient -----------------------------------------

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
        self.windows.append((ts, estimate, error, swing, sum(x.duty for x in w) / len(w)))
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
        estimates = [(t, e) for t, e, *_ in self.windows if e is not None]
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
                      "error": median([abs(w[2]) for w in self.windows]),
                      "swing": median([w[3] for w in self.windows])}
        duties = [w[4] for w in self.windows if w[4] is not None]
        if duties:
            self.trial["duty"] = median(duties)
        self.hold = clamp(self.hold + step, 0.0, HOLD_MAX)
        self.changed_at = ts
        self.windows = []

    def _trial_harmed(self, ts: datetime) -> bool:
        """Compare the latest observed temperatures with those before the last step.

        Judged with every new window for a few days, or until the next step replaces the trial."""
        latest = self.windows[-HOLD_MIN_WINDOWS:]
        if len(latest) < HOLD_MIN_WINDOWS:
            return False
        t = self.trial
        if t["effect"] < HARM_MIN_EFFECT_K or _days(ts, self.changed_at) > HARM_WITHIN_D:
            return False
        error = median([w[2] for w in latest])
        swing = median([w[3] for w in latest])
        # A larger coefficient can only harm by overheating, a smaller one by underheating.
        # An error in the other direction is a changed situation, not a consequence.
        wrong_way = -math.copysign(1.0, t["step"]) * error
        if wrong_way <= max(HARM_MIN_K, t["error"] + HARM_MARGIN_K) \
                and swing <= t["swing"] + HARM_SWING_K:
            return False
        duties = [w[4] for w in latest if w[4] is not None]
        if "duty" in t and len(duties) == len(latest) and swing <= t["swing"] + HARM_SWING_K:
            # The step leaves the need unchanged and, while the room follows, moves the opening
            # against the harm. Underheating while the room needs clearly more (or overheating
            # while it needs clearly less) has another cause.
            need = math.copysign(1.0, t["step"]) * (median(duties) - t["duty"])
            if need < -HARM_NEED_SHIFT:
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
            "version": VERSION, "hold": self.hold, "good_hold": self.good_hold,
            "hold_trust": self.hold_trust.to_dict(), **self._serialize_response(),
            "windows": [[t.isoformat(), c, e, s, d] for t, c, e, s, d in self.windows],
            "trial": dict(self.trial) if self.trial else None,
            "changed_at": self.changed_at.isoformat() if self.changed_at else None,
        }

    def restore(self, data: Any) -> bool:
        """Restore a previous session. Anything invalid means: start from the defaults."""
        self._reset_learned()
        self.reset_session()
        if not isinstance(data, Mapping) or data.get("version") != VERSION:
            return False
        hold = _num(data.get("hold"), 0.0, HOLD_MAX)
        if hold is None or not self._restore_response(data):
            return False
        self.hold = hold
        good_hold = _num(data.get("good_hold"), 0.0, HOLD_MAX)
        self.good_hold = HOLD_DEFAULT if good_hold is None else good_hold
        self.hold_trust = _Trust.from_dict(data.get("hold_trust"))
        for item in data.get("windows") if isinstance(data.get("windows"), list) else []:
            if isinstance(item, (list, tuple)) and len(item) in (4, 5) and _ts(item[0]) is not None:
                est = _num(item[1], 0.0, HOLD_MAX)
                err, swing = _num(item[2], -50.0, 50.0), _num(item[3], 0.0, 50.0)
                duty = _num(item[4], 0.0, 1.0) if len(item) == 5 else None
                if err is not None and swing is not None:
                    self.windows.append((_ts(item[0]), est, err, swing, duty))
        self.windows = self.windows[-_LOG:]
        trial = data.get("trial")
        if isinstance(trial, Mapping):
            values = {"from": _num(trial.get("from"), 0.0, HOLD_MAX),
                      "step": _num(trial.get("step"), -HOLD_MAX_STEP, HOLD_MAX_STEP),
                      "effect": _num(trial.get("effect"), 0.0, 50.0),
                      "error": _num(trial.get("error"), 0.0, 50.0),
                      "swing": _num(trial.get("swing"), 0.0, 50.0)}
            self.trial = values if all(v is not None for v in values.values()) else None
            duty = _num(trial.get("duty"), 0.0, 1.0)
            if self.trial is not None and duty is not None:
                self.trial["duty"] = duty
        self.changed_at = _ts(data.get("changed_at"))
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
