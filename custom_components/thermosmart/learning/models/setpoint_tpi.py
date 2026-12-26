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
are counted: a zone that needs clearly more of them than its baseline without being clearly
better for it loses the adaptation.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping, Optional

from .base import clamp, median
from .room_response import (
    CONFIRM_MAX_AGE_D, LEAD_DEFAULT_MIN, LEAD_MIN_RECOVERIES, MAX_WINDOW_ERROR_K,
    OVERSHOOT_GOAL_K, PEAK_WATCH_S,
    REACHED_BAND_K, WINDOW_MAX_AGE_D,
    RoomResponse, _LOG, _Trust, _days, _num, _ts,
)
from .valve_tpi import HOLD_DEFAULT, HOLD_MAX

VERSION = 2
SMOOTH, PULSE = "smooth", "pulse"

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
HOLD_MAX_STEP = 0.004             # pulses: 1/K, limits of valve_tpi.py otherwise
HOLD_MIN_STEP = 0.001
HOLD_FIRST_D, HOLD_FIRST_STEP = 5.0, 0.008  # from the default to what this room needs, or far off
NEW_WINDOWS, NEW_ERROR_K = 6, 0.12  # that many hours this far off: the demand is followed at once
FOLLOW_EFFECT_K = 0.5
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
HARM_WINDOWS = 6                  # one bad half day ends it only if it is this bad ...
HARM_SEVERE_K = 0.45
HARM_LASTING_WINDOWS = 12         # ... otherwise it has to last
HARM_MARGIN_K = 0.08
HARM_MIN_K = 0.25
HARM_OVERSHOOT_K = 0.25
HARM_OVERSHOOT_MIN_K = 0.55
EFFECT_MIN_K = 0.15               # less cannot be told from noise
EFFECT_SHARE = 0.25
EFFECT_WITHIN_D = 3.0              # a room that gets cold later is no result of that step
EFFECT_MIN_WINDOWS = 12            # a room takes most of a day to show the effect of a step
BENEFIT_AFTER_D = 6.0
BENEFIT_AFTER_PULSES_D = 10.0     # they start from defaults, not from what was observed
BENEFIT_WINDOWS = 12
BENEFIT_ERROR_SHARE = 0.90
BENEFIT_GOOD_ERROR_K = 0.15       # nothing to complain about, whatever the baseline was
BENEFIT_OVERSHOOT_SHARE = 0.75
PAUSE_NO_BENEFIT_D = 30.0
PROVEN_D = 14.0                   # was better this long: something else has changed, not the room
PROVEN_WINDOW_D = 8.0             # and a few bad days say little
# The other kind of command is tried when the present one does not do well enough ...
CHANGE_AFTER_D, CHANGE_LATE_D = 5.0, 14.0
CHANGE_ERROR_K, CHANGE_SHARE = 0.15, 0.75
CHANGE_OVERSHOOT_K = 0.35
BACK_ERROR_K, BACK_SHARE = 0.18, 1.15
BACK_EARLY_D, BACK_EARLY_SHARE = 5.0, 1.4      # that much worse need not be watched any longer
TRIED_D = 120.0                   # ... and not again for this long if it did not do better

# -- commands -------------------------------------------------------------------------
COMMAND_DAYS = 3
COMMAND_MIN_HOURS = 20.0
COMMAND_SHARE = 1.10
COMMAND_MARGIN = 2.0
COMMANDS_FREE = 40.0              # the deterministic law may need very few; this is still little
# More than that only for a clear improvement, and never without a limit: a baseline that jumps
# between two setpoints needs few commands and lets the room swing.
CLEAR_SHARE = 0.85
CLEAR_COMMANDS = 120.0
WEATHER_MAX = 2.0                 # a colder month may need this many times the commands

# -- pulses (tpi.PulseSetpoint) -------------------------------------------------------
PULSE_K = 0.30                    # what the room may warm up within one pulse
PULSE_MIN, PULSE_MAX, PULSE_DEFAULT = 5.0, 30.0, 10.0
PULSES_PER_DAY = 32.0             # two commands each
CLIMB_WEIGHT = 0.25
PULSE_OVERSHOOT_GOAL_K = 0.0
HOLD_MIN_WINDOWS = 12
PULSE_SETTLE_D = 3.0               # until then only severe harm ends them: they still learn the demand
MAX_PULSE_OVERHEAT_K = 0.30       # the room is warm enough without us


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
    duty: float = 0.0             # heat demand 0..1, used while the TRVs are pulsed
    airing: bool = False          # a window is open, but its open delay is not over


@dataclass(frozen=True)
class SetpointParameters:
    adaptive: bool
    reason: str
    trim: float = 0.0
    lead_min: float = 0.0
    lead_confirmed: bool = False
    mode: str = SMOOTH
    hold: float = HOLD_DEFAULT


@dataclass(frozen=True)
class _Window:
    ts: datetime
    estimate: Optional[float]     # trim that would have removed the error
    error: float
    rms: float


class SetpointTpiModel(RoomResponse):
    """Learns ``trim`` and ``lead`` for one zone with setpoint TRVs."""

    def __init__(self) -> None:
        self.may_pulse = True                     # no other radiators that heat steadily
        self.may_smooth = True                    # setpoint steps fine enough for small corrections
        self._other_since: Optional[datetime] = None
        self._reset_learned()
        self.reset_session()

    def _reset_learned(self) -> None:
        self._reset_response()
        self.phase = "baseline"
        self.mode = SMOOTH
        self.trim = 0.0
        self.hold = HOLD_DEFAULT
        self.trust = _Trust()
        self.tried: dict[str, tuple[datetime, Optional[float]]] = {}   # mode -> (end, its rms)
        self.changed_at: Optional[datetime] = None
        self.started: Optional[datetime] = None
        self.base: dict[str, Optional[float]] = {}
        self.trial: Optional[dict[str, float]] = None
        self.last_end = ""
        self.devices = ""                         # hash of the TRVs all this belongs to
        self.windows: list[_Window] = []          # of this phase, since the last step
        # (ts, rms, indoor-outdoor difference) of this phase
        self.results: list[tuple[datetime, float, Optional[float]]] = []
        self.climb = 0.0                          # K/min from a setback to the target; 0: unknown
        self.peaks: list[tuple[datetime, float]] = []       # (end of a recovery, overshoot K)
        self.days: list[tuple[str, float, float]] = []      # (date, hours, commands) of this phase

    def reset_session(self) -> None:
        super().reset_session()
        self._delta = 0.0
        self._climb: Optional[dict[str, Any]] = None

    # -- control ------------------------------------------------------------

    def parameters(self, now: datetime) -> SetpointParameters:
        lead, sure = self.applied_lead(now)
        if self.phase != "active":
            why = "paused:" + self.last_end if self.trust.paused(now) else "learning"
            return SetpointParameters(False, why, lead_min=lead, lead_confirmed=sure)
        why = self._not_applicable(now)
        if why:
            return SetpointParameters(False, why, lead_min=lead, lead_confirmed=sure)
        return SetpointParameters(
            True, "adaptive", clamp(self.trim, TRIM_MIN, TRIM_MAX), lead, sure,
            self.mode, clamp(self.hold, 0.0, HOLD_MAX))

    @staticmethod
    def offset(trim: float, target: float, outdoor: float) -> float:
        """Holding offset in K."""
        return clamp(trim * max(0.0, target - outdoor), -OFFSET_MAX_K, OFFSET_MAX_K)

    @staticmethod
    def valve_hold(trim: float) -> float:
        """Holding coefficient of direct valves in the same zone, for the same room target."""
        return clamp(HOLD_DEFAULT + VALVE_KP * trim, 0.0, HOLD_MAX)

    def _not_applicable(self, now: datetime) -> str:
        # Pulses start from the deterministic holding coefficient, so there is nothing to confirm
        # yet; a smooth offset starts from what was observed.
        if (self.phase == "active" and self.mode == PULSE
                and 0 <= _days(now, self.started) <= CONFIRM_MAX_AGE_D):
            return ""
        return self.trust.applicable(now)

    def pulse_minutes(self, holding_share: float) -> float:
        """How long a heat pulse lasts.

        Longer pulses mean fewer of them and a room that moves more. How fast this room warms up
        in its recoveries says how long one may be, the heat it needs how many that makes."""
        value = PULSE_K / self.climb if self.climb > 0 else PULSE_DEFAULT
        value = max(value, clamp(holding_share, 0.0, 1.0) * 1440.0 / PULSES_PER_DAY)
        return clamp(value, PULSE_MIN, PULSE_MAX)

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

    def _overshoot_goal(self) -> float:
        # The next pulse ends the observation, so the room need not go far beyond the target.
        return PULSE_OVERSHOOT_GOAL_K if self.phase == "active" and self.mode == PULSE else OVERSHOOT_GOAL_K

    def _heats_again(self, s: SetpointSample, recovery: dict[str, Any]) -> bool:
        """The controller raises the setpoint again after it had ended the recovery. A room
        that stopped short says as much about ``lead`` as one that went too far."""
        if s.adaptive and self.mode == SMOOTH:
            return False
        if s.setpoint <= s.target:
            recovery["cut"] = recovery["best"] > -math.inf
            return False
        return bool(recovery.get("cut")) and s.setpoint > s.target + 0.25

    def observe(self, s: SetpointSample) -> bool:
        before = self._last
        expired = self.phase == "active" and bool(
            self._not_applicable(s.ts) or not (self.may_smooth if self.mode == SMOOTH else self.may_pulse))
        if expired:                               # long unconfirmed, e.g. after a summer
            self._to_baseline("expired")
        changed = super().observe(s) or expired
        if self._recovery is not None and self._recovery["start"] == s.ts:
            self._climb = {"target": s.target, "last": [], "reached": None, "peak": -math.inf,
                           "start": s.ts, "from": s.fast}
        changed = self._observe_peak(s) or changed
        if self._last is not None and not (s.disturbed or s.airing):
            self._count(s, before)
        return changed

    def _observe_peak(self, s: SetpointSample) -> bool:
        """The highest temperature of the whole recovery, whatever the controller does in it.

        ``recoveries`` ends where the heat of the radiator does: that is what ``lead`` can act on.
        The room does not care what overheated it."""
        c = self._climb
        if c is None or abs(s.target - c["target"]) > 0.05:
            self._climb = None
            return False
        c["last"] = (c["last"] + [s.fast])[-3:]
        value = median(c["last"])
        c["peak"] = max(c["peak"], value)
        if c["reached"] is None:
            if value >= s.target - REACHED_BAND_K:
                c["reached"] = s.ts
                climb = (value - c["from"]) / ((s.ts - c["start"]).total_seconds() / 60.0)
                self.climb = climb if self.climb <= 0 else self.climb + CLIMB_WEIGHT * (climb - self.climb)
            return False
        if (s.ts - c["reached"]).total_seconds() < PEAK_WATCH_S:
            return False
        self._climb = None
        self.peaks = (self.peaks + [(s.ts, c["peak"] - s.target)])[-12:]
        return True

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
        pulse = adaptive and self.mode == PULSE
        ant = sum(x.anticipation_k for x in w) / len(w)
        estimate = None
        self._delta = 0.0
        if all(x.outdoor is not None for x in w):
            delta = sum(x.target - x.outdoor for x in w) / len(w)
            self._delta = delta
            if (delta >= MIN_OUTDOOR_DELTA_K
                    and abs(error) <= MAX_WINDOW_ERROR_K
                    and abs(drift) <= MAX_WINDOW_DRIFT_K
                    and swing <= MAX_WINDOW_SWING_K
                    and not (error > 0 and drift < -MAX_FALL_WITH_DEMAND_K)
                    and ant <= MAX_MEAN_ANTICIPATION_K and not pulse):
                if not adaptive:
                    # What the device was told on average, shifted by what was still missing.
                    used = sum(min(x.setpoint, x.target + OFFSET_MAX_K) - x.target for x in w) / len(w)
                    estimate = (used + error) / delta
                elif not any(x.recovering for x in w):
                    # The proportional part of the command made up for most of the offset that
                    # was missing. Only a room on target confirms the trim in use.
                    used = sum(x.offset_k for x in w) / len(w) + ERROR_GAIN * error
                    estimate = used / delta
            if (pulse and delta >= MIN_OUTDOOR_DELTA_K
                    and -MAX_PULSE_OVERHEAT_K <= error <= MAX_WINDOW_ERROR_K):
                # Each pulse warms the room and the pause cools it, so a single hour says little.
                # All of them together say how much heat the room needs, if none is left out.
                estimate = sum(x.duty for x in w) / len(w) / delta
        if estimate is not None:
            estimate = clamp(estimate, TRIM_MIN, TRIM_MAX)
            self.trust.confirm(ts)
        self.windows = [x for x in self.windows if _days(ts, x.ts) <= WINDOW_MAX_AGE_D][-_LOG:]
        self.windows.append(_Window(ts, estimate, error, rms))
        self.results = [x for x in self.results if _days(ts, x[0]) <= WINDOW_MAX_AGE_D][-4 * _LOG:]
        self.results.append((ts, rms, self._delta or None))
        (self._judge if self.phase == "active" else self._maybe_start)(ts)
        return True

    # start -------------------------------------------------------------------------

    def _overshoot(self, since: Optional[datetime] = None) -> Optional[float]:
        values = [o for t, o in self.peaks if since is None or t > since]
        return max(0.0, median(values)) if values else None

    def _maybe_start(self, ts: datetime) -> None:
        if (self.trust.paused(ts) or len(self.windows) < BASE_MIN_WINDOWS
                or len({x.ts.date() for x in self.windows}) < BASE_MIN_DAYS
                or not self._recoveries_known(ts)):
            return
        estimates = [x for x in self.windows if x.estimate is not None]
        steady = (len(estimates) >= BASE_MIN_WINDOWS
                  and len({x.ts.date() for x in estimates}) >= BASE_MIN_DAYS
                  and not self.trust.applicable(ts))
        mode = self._next_mode(ts)
        if not steady and self.may_pulse and len(estimates) < len(self.windows) / 3:
            mode = PULSE                          # the room swings: no offset can be told from that
        if not (self.may_pulse and self.may_smooth):
            mode = PULSE if self.may_pulse else SMOOTH
        if mode == SMOOTH and not steady or not (self.may_pulse or self.may_smooth):
            return
        commands = self.commands_per_day()
        if commands is None:
            return
        rms, over = median([r for _, r, _ in self.results]), self._overshoot()
        if rms <= BASE_GOOD_ERROR_K and (over or 0.0) <= BASE_GOOD_OVERSHOOT_K:
            return                                # nothing to improve
        self.base = {"rms": rms, "overshoot": over, "commands": commands,
                     "delta": self._mean_delta(ts)}
        # The deterministic controller jumps between two setpoints, so only the mean says something,
        # and it is too high: a device with a narrow band saturates far below such setpoints.
        if mode == SMOOTH:
            self.trim = clamp(TRIM_START_SHARE * sum(x.estimate for x in estimates) / len(estimates),
                              0.0, TRIM_START_MAX)
        self._begin(ts, mode)

    def _begin(self, ts: datetime, mode: str) -> None:
        self.phase, self.mode, self.started, self.changed_at = "active", mode, ts, ts
        self.trial, self._window = None, []
        # Another law ends its recoveries differently; it starts with at least the default.
        self.lead = max(self.lead, LEAD_DEFAULT_MIN)
        self._clear_observations()

    def _next_mode(self, ts: datetime) -> str:
        """The last one, unless it failed lately; if both did, the one that came closer."""
        other = PULSE if self.mode == SMOOTH else SMOOTH
        if self._may_try(self.mode, ts):
            return self.mode
        if self._may_try(other, ts):
            return other
        return min((self.mode, other), key=lambda m: self.tried[m][1] or math.inf)

    def _may_try(self, mode: str, ts: datetime) -> bool:
        return mode not in self.tried or _days(ts, self.tried[mode][0]) >= TRIED_D

    def _mean_delta(self, ts: datetime) -> Optional[float]:
        values = [d for t, _, d in self.results if d is not None and _days(ts, t) <= COMMAND_DAYS + 1]
        return sum(values) / len(values) if values else None

    def _clear_observations(self) -> None:
        self.windows, self.results, self.days = [], [], []

    def _end(self, ts: datetime, why: str, change: bool = False) -> None:
        """Back to the deterministic controller; its baseline is measured again."""
        if self._proven(ts) and not change:
            # A suspension, not a verdict: a weak supply or a change in the room. Soon once more.
            self.trust.fail(ts)
            return self._to_baseline(why)
        recent = self._recent_error(ts)
        if why != "no_effect":
            # Without heat to be had neither kind of command can do better: not a verdict on this one.
            self.tried[self.mode] = (ts, recent)
        other = PULSE if self.mode == SMOOTH else SMOOTH
        before = self.tried.get(other)
        if why != "no_effect" and self.may_pulse and self.may_smooth:
            if self.mode == PULSE and before is not None and before[1] is not None \
                    and before[1] <= BENEFIT_ERROR_SHARE * self.base["rms"]:
                # Better than nothing: the smooth commands were only left to try this.
                self.last_end = why
                return self._begin(ts, SMOOTH)
            if self._may_try(other, ts):
                self.last_end = why
                return self._begin(ts, other)
        self.trust.fail(ts)
        if why in ("no_benefit", "commands"):
            self.trust.pause_until = ts + timedelta(days=PAUSE_NO_BENEFIT_D)
        self._to_baseline(why)

    def _to_baseline(self, why: str) -> None:
        self.phase, self.last_end = "baseline", why
        self.trial, self.started, self.changed_at = None, None, None
        self.recoveries, self.peaks = [], []
        self._clear_observations()

    # running -------------------------------------------------------------------------

    def _proven(self, ts: datetime) -> bool:
        return self.started is not None and _days(ts, self.started) >= PROVEN_D

    def _recent_error(self, ts: datetime) -> Optional[float]:
        days = PROVEN_WINDOW_D if self._proven(ts) else BENEFIT_AFTER_D / 2
        recent = [r for t, r, _ in self.results if _days(ts, t) <= days
                  and (self.mode == SMOOTH or t > self.changed_at)]
        return median(recent) if len(recent) >= BENEFIT_WINDOWS else None

    def _command_budget(self, ts: datetime) -> float:
        """Commands per day the deterministic controller would need, and a little more. A
        controller works harder when it is colder than in the days its baseline was measured."""
        before, now = self.base.get("delta"), self._mean_delta(ts)
        weather = clamp(now / before, 1.0, WEATHER_MAX) if before and now else 1.0
        return max(COMMANDS_FREE, COMMAND_SHARE * weather * self.base["commands"] + COMMAND_MARGIN)

    def _judge(self, ts: datetime) -> None:
        if self._far_off():
            before = self.changed_at
            self._step_trim(ts, at_once=True)
            if self.changed_at != before:
                return                            # first the demand, then the verdict
        limit = max(HARM_MIN_K, self.base["rms"] + HARM_MARGIN_K)
        if self._less_overshoot():
            limit += HARM_MARGIN_K                # worth a little more error
        # Something around a proven control has changed: time to learn it.
        lasting = HARM_LASTING_WINDOWS * (2 if self._proven(ts) else 1)
        # Right after such a step the room still shows the demand before it.
        since = self.changed_at if self.mode == PULSE else self.started
        for n, most in ((HARM_WINDOWS, max(HARM_SEVERE_K, limit)), (lasting, limit)):
            latest = [r for t, r, _ in self.results[-n:] if n != HARM_WINDOWS or t > since]
            if n != HARM_WINDOWS and self.mode == PULSE and _days(ts, self.started) < PULSE_SETTLE_D:
                continue
            if len(latest) == n and median(latest) > most:
                return self._end(ts, "worse")
        if self._trial_without_effect(ts):
            return self._end(ts, "no_effect")
        over = [o for t, o in self.peaks if t > self.started]
        if (len(over) >= LEAD_MIN_RECOVERIES and self.base["overshoot"] is not None
                and median(over[-LEAD_MIN_RECOVERIES:]) > max(
                    HARM_OVERSHOOT_MIN_K, self.base["overshoot"] + HARM_OVERSHOOT_K)
                + (HARM_OVERSHOOT_K if self._clearly_better(ts) else 0.0)):
            return self._end(ts, "worse")
        pulse = self.mode == PULSE
        if (_days(ts, self.started) >= (BENEFIT_AFTER_PULSES_D if pulse else BENEFIT_AFTER_D)
                and not self._beneficial(ts)):
            return self._end(ts, "no_benefit")
        # A smooth step is not compared with pulses before the room could show it.
        if (_days(ts, self.started) >= (BACK_EARLY_D if pulse else CHANGE_AFTER_D)
                and (pulse or len(self.windows) >= EFFECT_MIN_WINDOWS) and self._change(ts)):
            return self._end(ts, "no_benefit", change=True)
        commands = self.commands_per_day()
        if commands is not None and commands > self._command_budget(ts) and (
                commands > CLEAR_COMMANDS or not self._clearly_better(ts)):
            return self._end(ts, "commands")
        self._step_trim(ts)

    def _change(self, ts: datetime) -> bool:
        """Would the other kind of command probably do better?"""
        recent = self._recent_error(ts)
        if recent is None:
            return False
        if self.mode == PULSE:
            before = self.tried.get(SMOOTH)
            early = _days(ts, self.started) < BENEFIT_AFTER_PULSES_D
            return (before is not None and before[1] is not None and recent > max(
                BACK_ERROR_K, (BACK_EARLY_SHARE if early else BACK_SHARE) * before[1]))
        # A clear improvement is not given up at once, but it is compared before long.
        enough = CHANGE_ERROR_K
        if _days(ts, self.started) < CHANGE_LATE_D:
            enough = max(enough, CHANGE_SHARE * self.base["rms"])
        over = self._overshoot(ts - timedelta(days=CHANGE_AFTER_D))
        return (self.may_pulse and self._may_try(PULSE, ts)
                and (recent > enough or (over or 0.0) > CHANGE_OVERSHOOT_K))

    def _beneficial(self, ts: datetime) -> bool:
        recent = self._recent_error(ts)
        if recent is None:
            return True                           # nothing to judge
        if recent <= max(BENEFIT_GOOD_ERROR_K, BENEFIT_ERROR_SHARE * self.base["rms"]):
            return True
        before, now = self.base["overshoot"], self._overshoot(ts - timedelta(days=BENEFIT_AFTER_D))
        return (before is not None and now is not None and before > BASE_GOOD_OVERSHOOT_K
                and now <= BENEFIT_OVERSHOOT_SHARE * before
                and recent <= self.base["rms"] + HARM_MARGIN_K / 2)

    def _clearly_better(self, ts: datetime) -> bool:
        latest = [r for t, r, _ in self.results if _days(ts, t) <= BENEFIT_AFTER_D]
        return median(latest) <= CLEAR_SHARE * self.base["rms"] or self._less_overshoot()

    def _less_overshoot(self) -> bool:
        before, now = self.base["overshoot"], self._overshoot(self.started)
        return (before is not None and now is not None and before > BASE_GOOD_OVERSHOOT_K
                and now <= CLEAR_SHARE * before)

    def _far_off(self) -> bool:
        """Pulses: too cold or too warm for hours although the demand is a matter of learning.

        Something has changed: the room, the supply, or the pulses have just begun. The demand is
        followed at once, but upwards only as far as the room must have become warmer by then."""
        latest = [x.error for x in self.windows[-NEW_WINDOWS:]]
        if self.mode != PULSE or len(latest) < NEW_WINDOWS:
            return False
        return max(latest) < -NEW_ERROR_K or min(latest) > NEW_ERROR_K and (
            self.trial is None or self.trial["effect"] < FOLLOW_EFFECT_K)

    def _trial_without_effect(self, ts: datetime) -> bool:
        """A higher trim must warm the room. If it does not, there is no heat to be had."""
        t = self.trial
        if (t is None or t["effect"] < EFFECT_MIN_K or len(self.windows) < EFFECT_MIN_WINDOWS
                or _days(ts, self.changed_at) > EFFECT_WITHIN_D):
            return False
        error = median([x.error for x in self.windows[-TRIM_MIN_WINDOWS:]])
        return error > EFFECT_MIN_K and t["error"] - error < EFFECT_SHARE * t["effect"]

    def _step_trim(self, ts: datetime, at_once: bool = False) -> None:
        if not at_once and (ts - self.changed_at).total_seconds() < TRIM_MIN_HOURS_BETWEEN_STEPS * 3600:
            return
        usable = [x for x in self.windows if x.estimate is not None]
        if len(usable) < TRIM_MIN_WINDOWS:
            return
        values = [x.estimate for x in usable]
        pulse = self.mode == PULSE
        if pulse:
            if at_once:
                values = values[-NEW_WINDOWS:]
            elif len(values) < HOLD_MIN_WINDOWS:
                return
            candidate = sum(values) / len(values)
        else:
            candidate = median(values)
            agree = sum(abs(v - candidate) <= TRIM_AGREE_WITHIN for v in values)
            if agree < TRIM_AGREE_SHARE * len(values):
                return
        value, limit, least = ((self.hold, HOLD_MAX_STEP, HOLD_MIN_STEP) if pulse else
                               (self.trim, TRIM_MAX_STEP, TRIM_MIN_STEP))
        if at_once or pulse and _days(ts, self.started) < HOLD_FIRST_D:
            limit = HOLD_FIRST_STEP
        step = clamp(candidate - value, -limit, limit)
        if abs(step) < (HOLD_MAX_STEP if at_once else least) or at_once and step * usable[-1].error < 0:
            return
        if step > 0:                              # steps up in a row are judged together
            error = median([x.error for x in (usable[-NEW_WINDOWS:] if at_once else usable)])
            first = self.trial
            if first is None or _days(ts, self.changed_at) > EFFECT_WITHIN_D:
                first = {"error": error, "effect": 0.0}
            # A room that was still warm at the first step has changed since.
            self.trial = {"error": max(error, first["error"]) if at_once else first["error"],
                          "effect": first["effect"] + step * self._delta
                          / (VALVE_KP if pulse else ERROR_GAIN + 0.5)}
        else:
            self.trial = None
        if pulse:
            self.hold = clamp(self.hold + step, 0.0, HOLD_MAX)
        else:
            self.trim = clamp(self.trim + step, TRIM_MIN, TRIM_MAX)
        self.changed_at, self.windows = ts, []

    # -- persistence and diagnostics -------------------------------------------

    def serialize(self) -> dict:
        return {
            "version": VERSION, "phase": self.phase, "trim": self.trim,
            "mode": self.mode, "hold": self.hold,
            "tried": {m: [t.isoformat(), r] for m, (t, r) in self.tried.items()},
            "trust": self.trust.to_dict(),
            "changed_at": self.changed_at.isoformat() if self.changed_at else None,
            "started": self.started.isoformat() if self.started else None,
            "base": dict(self.base), "trial": dict(self.trial) if self.trial else None,
            "last_end": self.last_end, "devices": self.devices,
            "windows": [[x.ts.isoformat(), x.estimate, x.error, x.rms] for x in self.windows],
            "results": [[t.isoformat(), r, d] for t, r, d in self.results],
            "days": [list(d) for d in self.days],
            "climb": self.climb,
            "peaks": [[t.isoformat(), o] for t, o in self.peaks],
            **self._serialize_response(),
        }

    def restore(self, data: Any) -> bool:
        """Restore a previous session. Anything invalid means: start from the defaults."""
        self._reset_learned()
        self.reset_session()
        try:
            if isinstance(data, Mapping) and data.get("version") == 1:
                # Judged by other rules: only what the room itself has shown stays valid.
                if not self._restore_response(data):
                    self._reset_learned()
                return True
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
        self.mode = PULSE if data.get("mode") == PULSE else SMOOTH
        hold = _num(data.get("hold"), 0.0, HOLD_MAX)
        self.hold = HOLD_DEFAULT if hold is None else hold
        tried = data.get("tried") if isinstance(data.get("tried"), Mapping) else {}
        self.tried = {m: (_ts(tried[m][0]), _num(tried[m][1], 0.0, 50.0))
                      for m in (SMOOTH, PULSE) if m in tried and _ts(tried[m][0]) is not None}
        self.trust = _Trust.from_dict(data.get("trust"))
        self.changed_at, self.started = _ts(data.get("changed_at")), _ts(data.get("started"))
        self.last_end = data["last_end"] if data.get("last_end") in (
            "worse", "no_effect", "no_benefit", "commands", "expired") else ""
        self.climb = _num(data.get("climb"), 0.0, 5.0) or 0.0
        self.devices = data["devices"] if isinstance(data.get("devices"), str) else ""
        base = data.get("base") if isinstance(data.get("base"), Mapping) else {}
        self.base = {k: _num(base.get(k), 0.0, 1000.0) for k in ("rms", "overshoot", "commands", "delta")} \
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
        for t, rms, delta in data.get("results") or []:
            if _ts(t) is None or _num(rms, 0.0, 50.0) is None:
                return False
            self.results.append((_ts(t), float(rms), _num(delta, -100.0, 100.0)))
        for day, hours, commands in data.get("days") or []:
            if not isinstance(day, str) or _num(hours, 0.0, 25.0) is None \
                    or _num(commands, 0.0, 1e5) is None:
                return False
            self.days.append((day, float(hours), float(commands)))
        for t, over in data.get("peaks") or []:
            if _ts(t) is None or _num(over, -50.0, 50.0) is None:
                return False
            self.peaks.append((_ts(t), float(over)))
        self.peaks = self.peaks[-12:]
        self.windows, self.results, self.days = \
            self.windows[-_LOG:], self.results[-4 * _LOG:], self.days[-_LOG:]
        return True

    def diagnostics(self, now: datetime) -> dict:
        p = self.parameters(now)
        commands = self.commands_per_day()
        recent = [r for t, r, _ in self.results if _days(now, t) <= 3.0]
        return {
            "applied": p.adaptive, "reason": p.reason, "phase": self.phase,
            "mode": self.mode if self.phase == "active" else None,
            "hold_per_k": round(self.hold, 4),
            "trim_k_per_k": round(p.trim, 4), "lead_min": round(p.lead_min, 1),
            "lead_confirmed": bool(p.lead_confirmed),
            "learned_trim_k_per_k": round(self.trim, 4), "learned_lead_min": round(self.lead, 1),
            "baseline_error_k": None if self.base.get("rms") is None else round(self.base["rms"], 3),
            "recent_error_k": round(median(recent), 3) if recent else None,
            # What that error is made of. Unlike "windows" a step does not start it again.
            "recent_error_results": len(recent),
            "recent_error_meaningful": len(recent) >= BENEFIT_WINDOWS,
            "baseline_commands_per_day": None if self.base.get("commands") is None
            else round(self.base["commands"], 1),
            "commands_per_day": None if commands is None else round(commands, 1),
            "windows": len(self.windows), "recoveries": len(self.recoveries),
            "failures": len(self.trust.failures), "last_end": self.last_end or None,
        }
