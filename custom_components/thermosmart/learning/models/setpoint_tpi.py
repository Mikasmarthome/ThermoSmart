"""Adaptive setpoint control for TRVs that regulate on a setpoint themselves (pure Python).

A setpoint TRV is a controller of its own with an unknown law: proportional with some band,
on/off with some hysteresis, on its own or on an external sensor, with its own resolution and
delay. The deterministic controller multiplies the room error by 8 * 0.6 and adds a fixed
outdoor part, which is far too much near the target, and then cuts the result off at the target.
The room settles wherever the device happens to put it.

Adaptive command (``tpi.AdaptiveSetpoint``)::

    setpoint = target + trim * (target - outdoor)     what this room and TRV need to hold
             + 1.5 * error                            error = target - room
             - lead * rise                            the radiator keeps heating
             + 3 * max(0, error - lead * rise - 0.5)  faster recovery

  * ``trim`` temperature offset per K of indoor-outdoor difference. Nothing is assumed about the
             device: a lasting room error e at the difference d means that trim has to change by
             e / d. That holds for every device whose room follows its setpoint, and whether it
             does is observed (see below).
  * ``lead`` rise anticipation, as on direct valves (room_response.py). It does not depend on
             the trim: the recoveries of the deterministic law end by it as well (tpi.CoastSetpoint).

Course
  ``baseline``  The deterministic controller runs. Its error, overshoot and number of commands
                are measured. Only ``lead`` is applied, once it is confirmed.
  ``active``    Starts after enough settled hours from several days, if there is something to
                improve. The start value of ``trim`` comes from the setpoints the deterministic
                controller needed. It is then corrected in small steps from observed errors.
  back          The measured temperatures decide: clearly worse than the baseline at once, not
                better than the baseline after some days, or a step without the expected effect
                (no heat available, saturated device) ends the adaptation for a while. The
                deterministic controller takes over and the baseline is measured again.

A value that was not confirmed recently is not applied; the baseline is measured again. Commands
are counted: a zone that needs clearly more of them than its baseline gets a coarser setpoint
grid, and loses the adaptation if that is not enough.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping, Optional

from .base import clamp, median
from .room_response import (
    LEAD_MAX_MIN, LEAD_MIN_RECOVERIES, MAX_WINDOW_ERROR_K, WINDOW_MAX_AGE_D,
    RoomResponse, _LOG, _Trust, _days, _num, _ts,
)
from .valve_tpi import HOLD_DEFAULT, HOLD_MAX

VERSION = 1

# -- trim ----------------------------------------------------------------------
TRIM_MIN, TRIM_MAX = -0.10, 0.25
TRIM_START_MAX = 0.10
TRIM_START_SHARE = 0.75
TRIM_MAX_STEP = 0.015
TRIM_MIN_STEP = 0.002
TRIM_MIN_WINDOWS = 6
TRIM_MIN_HOURS_BETWEEN_STEPS = 20.0
ERROR_GAIN = 1.5                  # offset missing per K of error; 1 + NEAR_GAIN at most
TRIM_AGREE_WITHIN = 0.02
TRIM_AGREE_SHARE = 2 / 3
VALVE_KP = 0.6                    # gain of the direct-valve law, 1/K
OTHER_DEVICES_AFTER_D = 1.0
OFFSET_MAX_K = 3.0                # whatever trim and outdoor temperature say

# -- settled windows --------------------------------------------------------------
MIN_OUTDOOR_DELTA_K = 6.0
MAX_WINDOW_DRIFT_K = 0.25         # an on/off device keeps the room moving
MAX_WINDOW_SWING_K = 0.35
MAX_FALL_WITH_DEMAND_K = 0.15
MAX_MEAN_ANTICIPATION_K = 0.15

# -- start, harm and benefit --------------------------------------------------------
BASE_MIN_WINDOWS = 12
BASE_MIN_DAYS = 3
BASE_GOOD_ERROR_K = 0.12          # nothing to gain below these two
BASE_GOOD_OVERSHOOT_K = 0.25
HARM_WINDOWS = 6
HARM_MARGIN_K = 0.08
HARM_MIN_K = 0.25
HARM_OVERSHOOT_K = 0.25
EFFECT_MIN_K = 0.15               # less cannot be told from noise
EFFECT_SHARE = 0.25
BENEFIT_AFTER_D = 6.0
BENEFIT_WINDOWS = 12
BENEFIT_ERROR_SHARE = 0.90
BENEFIT_OVERSHOOT_SHARE = 0.75
PAUSE_NO_BENEFIT_D = 30.0

# -- commands -------------------------------------------------------------------------
COMMAND_DAYS = 3
COMMAND_MIN_HOURS = 20.0
COMMAND_SHARE = 1.10
COMMAND_MARGIN = 2.0
# More than that only for a clear improvement, and never without a limit: a baseline that jumps
# between two setpoints needs few commands and lets the room swing.
CLEAR_SHARE = 0.70
CLEAR_COMMANDS = 60.0


@dataclass(frozen=True)
class SetpointSample:
    """One executed control cycle."""

    ts: datetime
    target: float
    room: float                   # smoothed room temperature
    fast: float                   # validated unsmoothed room temperature
    outdoor: Optional[float]
    setpoint: float               # commanded to the setpoint TRVs, before device limits
    offset_k: float               # holding offset used in this cycle (0 = deterministic)
    anticipation_k: float
    adaptive: bool
    commands: float = 0.0         # setpoint commands per TRV in this cycle
    recovering: bool = False      # the recovery part of the command was active
    disturbed: bool = False


@dataclass(frozen=True)
class SetpointParameters:
    adaptive: bool
    reason: str
    trim: float = 0.0
    lead_min: float = 0.0
    coarse: bool = False


@dataclass(frozen=True)
class _Window:
    ts: datetime
    estimate: Optional[float]     # trim that would have removed the error
    error: float
    rms: float


class SetpointTpiModel(RoomResponse):
    """Learns ``trim`` and ``lead`` for one zone with setpoint TRVs."""

    def __init__(self) -> None:
        self._other_since: Optional[datetime] = None
        self._reset_learned()
        self.reset_session()

    def _reset_learned(self) -> None:
        self._reset_response()
        self.phase = "baseline"
        self.trim = 0.0
        self.trust = _Trust()
        self.coarse = False
        self.changed_at: Optional[datetime] = None
        self.started: Optional[datetime] = None
        self.base: dict[str, Optional[float]] = {}
        self.trial: Optional[dict[str, float]] = None
        self.last_end = ""
        self.devices = ""                         # hash of the TRVs all this belongs to
        self.windows: list[_Window] = []          # of this phase, since the last step
        self.results: list[tuple[datetime, float]] = []     # (ts, rms) of this phase
        self.days: list[tuple[str, float, float]] = []      # (date, hours, commands) of this phase

    def reset_session(self) -> None:
        super().reset_session()
        self._delta = 0.0

    # -- control ------------------------------------------------------------

    def parameters(self, now: datetime) -> SetpointParameters:
        lead = 0.0 if self.lead_trust.applicable(now) else clamp(self.lead, 0.0, LEAD_MAX_MIN)
        if self.phase != "active":
            why = "paused:" + self.last_end if self.trust.paused(now) else "learning"
            return SetpointParameters(False, why, lead_min=lead)
        why = self.trust.applicable(now)
        if why:
            return SetpointParameters(False, why, lead_min=lead)
        return SetpointParameters(True, "adaptive", clamp(self.trim, TRIM_MIN, TRIM_MAX), lead, self.coarse)

    @staticmethod
    def offset(trim: float, target: float, outdoor: float) -> float:
        """Holding offset in K."""
        return clamp(trim * max(0.0, target - outdoor), -OFFSET_MAX_K, OFFSET_MAX_K)

    @staticmethod
    def valve_hold(trim: float) -> float:
        """Holding coefficient of direct valves in the same zone, for the same room target."""
        return clamp(HOLD_DEFAULT + VALVE_KP * trim, 0.0, HOLD_MAX)

    @staticmethod
    def _key(devices: Iterable[str]) -> str:
        return hashlib.sha256("|".join(sorted(devices)).encode()).hexdigest()[:12]

    def fits(self, devices: Iterable[str]) -> bool:
        """Was everything learned with exactly these TRVs?"""
        return self.devices in ("", self._key(devices))

    def use_devices(self, devices: Iterable[str], now: datetime) -> bool:
        """Other TRVs start with their own baseline, once they have been there for a day.

        Until then nothing is observed: right after a start, or while a device changes its mode,
        a zone can look different for a moment. Returns True when observation may go on."""
        if self.fits(devices):
            self._other_since = None
            self.devices = self._key(devices)
            return True
        self.reset_session()
        self._other_since = self._other_since or now
        if _days(now, self._other_since) < OTHER_DEVICES_AFTER_D:
            return False
        self._reset_learned()
        self.devices, self._other_since = self._key(devices), None
        return True

    # -- learning -------------------------------------------------------------

    def _heats_again(self, s: SetpointSample, recovery: dict[str, Any]) -> bool:
        """The deterministic law raises the setpoint again after it had ended the recovery. A room
        that stopped short says as much about ``lead`` as one that went too far."""
        if s.adaptive:
            return False
        if s.setpoint <= s.target:
            recovery["cut"] = recovery["best"] > -math.inf
            return False
        return bool(recovery.get("cut")) and s.setpoint > s.target + 0.25

    def observe(self, s: SetpointSample) -> bool:
        before = self._last
        expired = self.phase == "active" and bool(self.trust.applicable(s.ts))
        if expired:                               # long unconfirmed, e.g. after a summer
            self._to_baseline("expired")
        changed = super().observe(s) or expired
        if self._last is not None and not s.disturbed:
            self._count(s, before)
        return changed

    def _count(self, s: SetpointSample, before: Optional[datetime]) -> None:
        """Observed hours and commands per day of the running controller."""
        if s.adaptive != (self.phase == "active"):
            return
        gap = (s.ts - before).total_seconds() / 3600 if before is not None else 0.0
        day, hours = s.ts.date().isoformat(), gap if 0 < gap <= 0.25 else 0.0
        if self.days and self.days[-1][0] == day:
            _, h, c = self.days.pop()
        else:
            h = c = 0.0
        self.days = (self.days + [(day, h + hours, c + s.commands)])[-_LOG:]

    def commands_per_day(self) -> Optional[float]:
        """Median of the latest complete days, scaled to 24 h."""
        full = [c * 24.0 / h for _, h, c in self.days[:-1] if h >= COMMAND_MIN_HOURS]
        return median(full[-COMMAND_DAYS:]) if len(full) >= COMMAND_DAYS else None

    def _observe_window(self, w: list[SetpointSample]) -> bool:
        ts = w[-1].ts
        adaptive = w[0].adaptive
        if any(x.adaptive != adaptive for x in w) or adaptive != (self.phase == "active"):
            return False
        errors = [x.target - x.fast for x in w]
        error = sum(errors) / len(errors)
        rms = math.sqrt(sum(e * e for e in errors) / len(errors))
        swing = math.sqrt(max(0.0, rms * rms - error * error))
        half = len(w) // 2
        drift = (sum(x.fast for x in w[half:]) - sum(x.fast for x in w[:half])) / half
        estimate = None
        if all(x.outdoor is not None for x in w):
            delta = sum(x.target - x.outdoor for x in w) / len(w)
            self._delta = delta
            if (delta >= MIN_OUTDOOR_DELTA_K
                    and abs(error) <= MAX_WINDOW_ERROR_K
                    and abs(drift) <= MAX_WINDOW_DRIFT_K
                    and swing <= MAX_WINDOW_SWING_K
                    and not (error > 0 and drift < -MAX_FALL_WITH_DEMAND_K)
                    and sum(x.anticipation_k for x in w) / len(w) <= MAX_MEAN_ANTICIPATION_K):
                if not adaptive:
                    # What the device was told on average, shifted by what was still missing.
                    used = sum(min(x.setpoint, x.target + OFFSET_MAX_K) - x.target for x in w) / len(w)
                    estimate = (used + error) / delta
                elif not any(x.recovering for x in w):
                    # The proportional part of the command made up for most of the offset that
                    # was missing. Only a room on target confirms the trim in use.
                    estimate = (sum(x.offset_k for x in w) / len(w) + ERROR_GAIN * error) / delta
        if estimate is not None:
            estimate = clamp(estimate, TRIM_MIN, TRIM_MAX)
            self.trust.confirm(ts)
        self.windows = [x for x in self.windows if _days(ts, x.ts) <= WINDOW_MAX_AGE_D][-_LOG:]
        self.windows.append(_Window(ts, estimate, error, rms))
        self.results = [x for x in self.results if _days(ts, x[0]) <= WINDOW_MAX_AGE_D][-2 * _LOG:]
        self.results.append((ts, rms))
        (self._judge if self.phase == "active" else self._maybe_start)(ts)
        return True

    # start -------------------------------------------------------------------------

    def _overshoot(self, since: Optional[datetime] = None) -> Optional[float]:
        values = [o for t, o, _, stalled in self.recoveries
                  if not stalled and (since is None or t > since)]
        return max(0.0, median(values)) if values else None

    def _maybe_start(self, ts: datetime) -> None:
        estimates = [x for x in self.windows if x.estimate is not None]
        if (self.trust.paused(ts) or len(estimates) < BASE_MIN_WINDOWS
                or len({x.ts.date() for x in estimates}) < BASE_MIN_DAYS
                or self.trust.applicable(ts) or not self._recoveries_known(ts)):
            return
        commands = self.commands_per_day()
        if commands is None:
            return
        rms, over = median([r for _, r in self.results]), self._overshoot()
        if rms <= BASE_GOOD_ERROR_K and (over or 0.0) <= BASE_GOOD_OVERSHOOT_K:
            return                                # nothing to improve
        self.base = {"rms": rms, "overshoot": over, "commands": commands}
        # The deterministic controller jumps between two setpoints, so only the mean says something,
        # and it is too high: a device with a narrow band saturates far below such setpoints.
        self.trim = clamp(
            TRIM_START_SHARE * sum(x.estimate for x in estimates) / len(estimates), 0.0, TRIM_START_MAX)
        self.phase, self.started, self.changed_at, self.coarse = "active", ts, ts, False
        self.trial = None
        self._clear_observations()

    def _clear_observations(self) -> None:
        self.windows, self.results, self.days = [], [], []

    def _end(self, ts: datetime, why: str) -> None:
        """Back to the deterministic controller; its baseline is measured again."""
        self.trust.fail(ts)
        if why in ("no_benefit", "commands"):
            self.trust.pause_until = ts + timedelta(days=PAUSE_NO_BENEFIT_D)
        self._to_baseline(why)

    def _to_baseline(self, why: str) -> None:
        self.phase, self.last_end = "baseline", why
        self.trial, self.started, self.changed_at = None, None, None
        self.recoveries = []
        self._clear_observations()

    # running -------------------------------------------------------------------------

    def _judge(self, ts: datetime) -> None:
        latest = self.results[-HARM_WINDOWS:]
        if len(latest) == HARM_WINDOWS and \
                median([r for _, r in latest]) > max(HARM_MIN_K, self.base["rms"] + HARM_MARGIN_K):
            return self._end(ts, "worse")
        if self._trial_without_effect():
            return self._end(ts, "no_effect")
        over = [o for t, o, _, stalled in self.recoveries if not stalled and t > self.started]
        if (len(over) >= LEAD_MIN_RECOVERIES and self.base["overshoot"] is not None
                and median(over[-LEAD_MIN_RECOVERIES:]) > self.base["overshoot"] + HARM_OVERSHOOT_K):
            return self._end(ts, "worse")
        if _days(ts, self.started) >= BENEFIT_AFTER_D and not self._beneficial(ts):
            return self._end(ts, "no_benefit")
        commands = self.commands_per_day()
        if commands is not None and commands > COMMAND_SHARE * self.base["commands"] + COMMAND_MARGIN:
            if not self.coarse:
                self.coarse, self.days = True, []
            elif commands > CLEAR_COMMANDS or not self._clearly_better(ts):
                return self._end(ts, "commands")
        self._step_trim(ts)

    def _beneficial(self, ts: datetime) -> bool:
        recent = [r for t, r in self.results if _days(ts, t) <= BENEFIT_AFTER_D / 2]
        if len(recent) < BENEFIT_WINDOWS:
            return True                           # nothing to judge
        if median(recent) <= max(BASE_GOOD_ERROR_K, BENEFIT_ERROR_SHARE * self.base["rms"]):
            return True
        before, now = self.base["overshoot"], self._overshoot(ts - timedelta(days=BENEFIT_AFTER_D))
        return (before is not None and now is not None and before > BASE_GOOD_OVERSHOOT_K
                and now <= BENEFIT_OVERSHOOT_SHARE * before
                and median(recent) <= self.base["rms"] + HARM_MARGIN_K / 2)

    def _clearly_better(self, ts: datetime) -> bool:
        before, now = self.base["overshoot"], self._overshoot(self.started)
        if median([r for _, r in self.results[-BENEFIT_WINDOWS:]]) <= CLEAR_SHARE * self.base["rms"]:
            return True
        return (before is not None and now is not None and before > BASE_GOOD_OVERSHOOT_K
                and now <= CLEAR_SHARE * before)

    def _trial_without_effect(self) -> bool:
        """A higher trim must warm the room. If it does not, there is no heat to be had."""
        t = self.trial
        if t is None or t["effect"] < EFFECT_MIN_K or len(self.windows) < TRIM_MIN_WINDOWS:
            return False
        error = median([x.error for x in self.windows[-TRIM_MIN_WINDOWS:]])
        return error > EFFECT_MIN_K and t["error"] - error < EFFECT_SHARE * t["effect"]

    def _step_trim(self, ts: datetime) -> None:
        if (ts - self.changed_at).total_seconds() < TRIM_MIN_HOURS_BETWEEN_STEPS * 3600:
            return
        usable = [x for x in self.windows if x.estimate is not None]
        if len(usable) < TRIM_MIN_WINDOWS:
            return
        values = [x.estimate for x in usable]
        candidate = median(values)
        if sum(abs(v - candidate) <= TRIM_AGREE_WITHIN for v in values) < TRIM_AGREE_SHARE * len(values):
            return
        step = clamp(candidate - self.trim, -TRIM_MAX_STEP, TRIM_MAX_STEP)
        if abs(step) < TRIM_MIN_STEP:
            return
        if step > 0:                              # steps up in a row are judged together
            first = self.trial or {"error": median([x.error for x in usable]), "effect": 0.0}
            self.trial = {"error": first["error"],
                          "effect": first["effect"] + step * self._delta / (ERROR_GAIN + 0.5)}
        else:
            self.trial = None
        self.trim = clamp(self.trim + step, TRIM_MIN, TRIM_MAX)
        self.changed_at, self.windows = ts, []

    # -- persistence and diagnostics -------------------------------------------

    def serialize(self) -> dict:
        return {
            "version": VERSION, "phase": self.phase, "trim": self.trim,
            "trust": self.trust.to_dict(), "coarse": self.coarse,
            "changed_at": self.changed_at.isoformat() if self.changed_at else None,
            "started": self.started.isoformat() if self.started else None,
            "base": dict(self.base), "trial": dict(self.trial) if self.trial else None,
            "last_end": self.last_end, "devices": self.devices,
            "windows": [[x.ts.isoformat(), x.estimate, x.error, x.rms] for x in self.windows],
            "results": [[t.isoformat(), r] for t, r in self.results],
            "days": [list(d) for d in self.days],
            **self._serialize_response(),
        }

    def restore(self, data: Any) -> bool:
        """Restore a previous session. Anything invalid means: start from the defaults."""
        self._reset_learned()
        self.reset_session()
        try:
            if self._restore(data):
                return True
        except (TypeError, ValueError, KeyError, OverflowError):
            pass
        self._reset_learned()
        return False

    def _restore(self, data: Any) -> bool:
        if not isinstance(data, Mapping) or data.get("version") != VERSION:
            return False
        trim = _num(data.get("trim"), TRIM_MIN, TRIM_MAX)
        if trim is None or data.get("phase") not in ("baseline", "active") \
                or not self._restore_response(data):
            return False
        self.trim, self.phase = trim, data["phase"]
        self.trust = _Trust.from_dict(data.get("trust"))
        self.coarse = data.get("coarse") is True
        self.changed_at, self.started = _ts(data.get("changed_at")), _ts(data.get("started"))
        self.last_end = data["last_end"] if data.get("last_end") in (
            "worse", "no_effect", "no_benefit", "commands", "expired") else ""
        self.devices = data["devices"] if isinstance(data.get("devices"), str) else ""
        base = data.get("base") if isinstance(data.get("base"), Mapping) else {}
        self.base = {k: _num(base.get(k), 0.0, 1000.0) for k in ("rms", "overshoot", "commands")} \
            if base else {}
        if self.phase == "active" and (
                self.base.get("rms") is None or self.base.get("commands") is None
                or self.changed_at is None or self.started is None):
            return False                          # the judgement needs all of them
        trial = data.get("trial")
        if isinstance(trial, Mapping):
            values = {"error": _num(trial.get("error"), -50.0, 50.0),
                      "effect": _num(trial.get("effect"), 0.0, 50.0)}
            self.trial = values if None not in values.values() else None
        for t, estimate, error, rms in data.get("windows") or []:
            error, rms = _num(error, -50.0, 50.0), _num(rms, 0.0, 50.0)
            if _ts(t) is None or error is None or rms is None:
                return False
            self.windows.append(_Window(_ts(t), _num(estimate, TRIM_MIN, TRIM_MAX), error, rms))
        for t, rms in data.get("results") or []:
            if _ts(t) is None or _num(rms, 0.0, 50.0) is None:
                return False
            self.results.append((_ts(t), float(rms)))
        for day, hours, commands in data.get("days") or []:
            if not isinstance(day, str) or _num(hours, 0.0, 25.0) is None \
                    or _num(commands, 0.0, 1e5) is None:
                return False
            self.days.append((day, float(hours), float(commands)))
        self.windows, self.results, self.days = \
            self.windows[-_LOG:], self.results[-2 * _LOG:], self.days[-_LOG:]
        return True

    def diagnostics(self, now: datetime) -> dict:
        p = self.parameters(now)
        commands = self.commands_per_day()
        recent = [r for t, r in self.results if _days(now, t) <= 3.0]
        return {
            "applied": p.adaptive, "reason": p.reason, "phase": self.phase,
            "trim_k_per_k": round(p.trim, 4), "lead_min": round(p.lead_min, 1),
            "learned_trim_k_per_k": round(self.trim, 4), "learned_lead_min": round(self.lead, 1),
            "coarse_steps": self.coarse,
            "baseline_error_k": None if self.base.get("rms") is None else round(self.base["rms"], 3),
            "recent_error_k": round(median(recent), 3) if recent else None,
            "baseline_commands_per_day": None if self.base.get("commands") is None
            else round(self.base["commands"], 1),
            "commands_per_day": None if commands is None else round(commands, 1),
            "windows": len(self.windows), "recoveries": len(self.recoveries),
            "failures": len(self.trust.failures), "last_end": self.last_end or None,
        }
