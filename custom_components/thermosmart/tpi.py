"""TPI (Time Proportional Integrator) Regler für ThermoSmart.

Berechnet einen Duty-Cycle (0–100%) aus Raumtemperaturfehler und
Außentemperatur-Delta.  Universell einsetzbar:

  • TRVs mit direkter Ventilsteuerung  → Duty-Cycle direkt auf Ventil schreiben
  • TRVs ohne Ventilsteuerung (TRVZB)  → Duty-Cycle in Boost-Setpoint umrechnen

Formel (etablierter TPI-Ansatz):
  duty = coef_int × (target − room) + coef_ext × (target − outdoor)
  duty_pct = clamp(duty × 100, 0, 100)

Koeffizienten werden automatisch aus gelernten Gebäudedaten abgeleitet:
  coef_int ≈ heat_loss_rate / heat_rate
  coef_ext ≈ coef_int / 50

Das macht TS's TPI besonders: keine manuell gesetzten
Koeffizienten nötig – alles läuft aus den eigenen Lerndaten.
"""
from __future__ import annotations

import logging
import math
from datetime import datetime

_LOGGER = logging.getLogger(__name__)

# Sicherheitsgrenzen
_COEF_INT_MIN = 0.15
_COEF_INT_MAX = 1.2
_COEF_EXT_MIN = 0.002
_COEF_EXT_MAX = 0.06


def compute_tpi(
    target: float,
    room: float,
    outdoor: float | None,
    coef_int: float,
    coef_ext: float,
) -> float:
    """Berechnet TPI Duty-Cycle in Prozent (0.0 – 100.0).

    Args:
        target:    Zieltemperatur (°C)
        room:      aktuelle Raumtemperatur (°C)
        outdoor:   aktuelle Außentemperatur (°C) – None falls unbekannt
        coef_int:  Koeffizient interner Fehler (Einheit: 1/°C)
        coef_ext:  Koeffizient externer Fehler (Einheit: 1/°C)

    Returns:
        Duty-Cycle in % – 0.0 bei Ziel erreicht oder überschritten,
        100.0 bei sehr großem Fehler.
    """
    error_int = target - room
    duty = coef_int * error_int

    if outdoor is not None:
        error_ext = target - outdoor
        duty += coef_ext * error_ext

    duty_pct = duty * 100.0
    result = max(0.0, min(100.0, round(duty_pct, 1)))

    _LOGGER.debug(
        "TPI: target=%.1f room=%.1f outdoor=%s "
        "error_int=%.2f coef_int=%.3f coef_ext=%.4f → duty=%.1f%%",
        target, room,
        f"{outdoor:.1f}" if outdoor is not None else "n/a",
        error_int, coef_int, coef_ext, result,
    )
    return result


def duty_to_setpoint(target: float, duty_pct: float, max_boost: float = 8.0) -> float:
    """Konvertiert TPI Duty-Cycle in einen TRV-Boost-Setpoint.

    Für TRVs die keinen direkten Ventilprozent-Befehl unterstützen:
    Das TRV bekommt einen erhöhten Setpoint statt den Duty-Cycle direkt.

        trv_setpoint = target + (duty_pct / 100) × max_boost

    Beispiel: duty=70%, target=21°C, max_boost=8°C → setpoint=26.6°C
    """
    boost = (duty_pct / 100.0) * max_boost
    setpoint = min(target + boost, target + max_boost, 28.0)
    return round(setpoint, 1)


RISE_POINTS = 5
RISE_MIN_K_PER_MIN = 0.010        # below: noise, quantisation or a slow room
ANTICIPATION_MAX_K = 2.5
# Rise anticipation of a room nothing is known about yet. Radiators keep heating after their valve
# has closed, whoever the maker is; this is at the short end of what they do.
LEAD_DEFAULT_MIN = 12.0


def room_rise(points: list[tuple[datetime, float]], now: datetime, fast: float) -> float:
    """Slope of the fast room signal in K/min; 0 unless the room clearly warms up."""
    pts = [p for p in points if 0 < (now - p[0]).total_seconds() <= 1800]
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


class Recovery:
    """Is the room on its way back to the target, and what is still to come?

    A recovery lasts from a clear deficit until the room has arrived. Only there the deterministic
    laws anticipate the rise; around the target they are left alone. The deficit is the one at
    which they heat at full power again (NEAR_TARGET_BOOST_HYSTERESIS_C).
    """

    BEGIN_K = 0.3
    ARRIVED_K = 0.05

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.active = False
        self.anticipation = 0.0
        self._points: list[tuple[datetime, float]] = []

    def update(self, now: datetime, target: float | None, fast: float | None) -> None:
        if target is None or fast is None:
            return self.reset()
        if target - fast >= self.BEGIN_K:
            self.active = True
        elif target - fast <= self.ARRIVED_K:
            self.active = False
        self.anticipation = min(
            ANTICIPATION_MAX_K, LEAD_DEFAULT_MIN * room_rise(self._points, now, fast)
        ) if self.active else 0.0
        self._points = (self._points + [(now, fast)])[-RISE_POINTS:]


class SetpointDeadband:
    """Which setpoints of the deterministic law are worth a command.

    The law multiplies every tenth of a degree by five, and the TRV is far above the room either
    way. A new target, the end of the demand and any command below the target are always sent.
    """

    WIDTH_K = 1.5

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.command: float | None = None
        self._target: float | None = None

    def next(self, target: float, wish: float) -> float:
        last, same = self.command, self._target is not None and abs(target - self._target) < 0.05
        if not (same and min(last, wish) > target and abs(wish - last) < self.WIDTH_K):
            self.command = wish
        self._target = target
        return self.command


class CoastSetpoint:
    """End of a recovery under the deterministic setpoint law: let the radiator finish the rise.

    A setpoint TRV keeps its valve open as long as its setpoint is above the room. Holding it at
    the target until the room gets there adds everything the radiator still stores. Once the
    anticipated temperature reaches the target, the setpoint goes just below the room, so that
    the valve closes whatever the law of the device is. When the rise ends the ordinary law is
    back. It only ever lowers the setpoint.
    """

    STEP_K = 0.5
    BELOW_K = 2.0
    FLICKER_K = 0.1               # a slightly smaller slope does not end it

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.command: float | None = None
        self._target: float | None = None

    def next(self, *, target: float, room: float, anticipation: float) -> float | None:
        """Setpoint of this cycle, or None: the ordinary law applies."""
        if self._target is None or abs(self._target - target) >= 0.05:
            self.reset()
            self._target = target
        deficit = target - room
        margin = 0.0 if self.command is None else self.FLICKER_K
        if not (anticipation > 0 and 0 < deficit <= anticipation + margin):
            self.command = None
            return None
        wish = math.floor((target - anticipation) / self.STEP_K + 1e-6) * self.STEP_K
        wish = max(target - self.BELOW_K, wish)
        self.command = wish if self.command is None else min(self.command, wish)
        return self.command


class AdaptiveSetpoint:
    """Command to setpoint TRVs while the adaptive controller is in charge of the zone.

    The law is documented in learning/models/setpoint_tpi.py. It leaves the fast regulation to
    the device, so the command changes slowly; this class also decides when a new command is
    worth sending. All temperatures in K / °C.
    """

    NEAR_GAIN = 1.5
    FAR_GAIN = 3.0
    FAR_FROM_K = 0.5
    BELOW_K, ABOVE_K, MAXIMUM_C = 2.0, 8.0, 28.0
    GRID_K, MAX_GRID_K = 0.5, 1.0
    # Keep the last command while the wish is this close to it (beyond half a step).
    HYSTERESIS_K = 0.1
    # One step up only this long after the last command. Down, two steps and a new target: at once.
    RAISE_AFTER_S = 14 * 60
    OVERHEAT_K = 0.3

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.command: float | None = None
        self.recovering = False
        self._target: float | None = None
        self._changed: datetime | None = None

    def next(self, now: datetime, *, target: float, room: float, offset: float,
             anticipation: float, grid: float) -> float:
        error = target - room
        far = max(0.0, error - anticipation - self.FAR_FROM_K)
        self.recovering = far > 0
        wish = (target + offset + self.NEAR_GAIN * error - anticipation + self.FAR_GAIN * far)
        wish = max(target - self.BELOW_K, min(wish, target + self.ABOVE_K, self.MAXIMUM_C))
        # The grid is anchored at the target, so that a coarse grid can still hit it.
        anchor = math.floor(target / self.GRID_K + 0.5) * self.GRID_K
        value = round(anchor + math.floor((wish - anchor) / grid + 0.5) * grid, 2)
        last, change = self.command, 0.0
        if last is not None:
            change = value - last
            if abs(wish - last) < grid / 2 + self.HYSTERESIS_K:
                change = 0.0
            elif (0 < change < 2 * grid - 0.01 and target == self._target
                    and room < target + self.OVERHEAT_K
                    and (now - self._changed).total_seconds() < self.RAISE_AFTER_S):
                change = 0.0
        self._target = target
        if last is None or abs(change) > 0.01:
            self.command, self._changed = value, now
        return self.command


class PulseSetpoint:
    """Command to setpoint TRVs used as a switch: heat in pulses of the right length.

    An on/off device cannot hold a partial opening, whatever its setpoint is, and one with a
    narrow band hardly can. Both open on a setpoint well above the room and close on one below
    it. The heat demand ``duty`` (0..1) is met over time: what has not been delivered yet is
    summed up in minutes of full heat. A pulse starts when that is half of what a pulse brings
    beyond the demand, but not in a room that is too warm. It lasts ``pulse_min`` at least, and ends
    when nothing is missing. A recovery
    is one long pulse: it ends when the anticipated temperature reaches the target, and the next
    one waits until the room has stopped rising. The TRV moves its valve itself, as with any other
    setpoint.
    """

    ABOVE_K, BELOW_K, LOWEST_K, MAXIMUM_C, STEP_K = 3.0, 1.0, 3.0, 28.0, 0.5
    FULL, MAX_GAP_MIN, CYCLE_MIN = 0.95, 15.0, 5.0
    RECOVERY_K, WARM_K, STILL_S = 0.8, 0.1, 15 * 60

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.on = self.recovering = False
        self.command: float | None = None
        self._arrived = False         # at most one recovery per target
        self._top: tuple[float, datetime] | None = None   # highest temperature after it
        self._missing = 0.0           # demand not delivered yet, minutes of full heat
        self._since: datetime | None = None
        self._target: float | None = None
        self._last: datetime | None = None

    def next(self, now: datetime, *, target: float, room: float, duty: float,
             anticipation: float, pulse_min: float) -> float:
        if self._target is None or abs(target - self._target) >= 0.05:
            self.reset()
            self._target = target
        elif self._last is not None:
            minutes = max(0.0, min(self.MAX_GAP_MIN, (now - self._last).total_seconds() / 60.0))
            self._missing = max(-pulse_min, min(
                pulse_min, self._missing + (duty - self.on) * minutes))
        self._last = now
        if target - room >= self.RECOVERY_K and not (self.recovering or self._arrived):
            self.recovering = True
        elif self.recovering and target - room <= anticipation:
            self.recovering, self._arrived, self._top = False, True, (room, now)
        if self._top is not None:     # the radiator still warms the room
            if room > self._top[0]:
                self._top = (room, now)
            elif (now - self._top[1]).total_seconds() >= self.STILL_S:
                self._top = None
        if self.recovering or self._top is not None:
            duty, self._missing = float(self.recovering), 0.0
        # The decision holds for a whole cycle: what counts is its middle.
        half = self.CYCLE_MIN / 2
        if duty >= self.FULL or duty <= 0.0:
            on = duty > 0.0
        elif self.on:
            on = ((now - self._since).total_seconds() / 60.0 < pulse_min - half
                  or self._missing > (1.0 - 2.0 * duty) * half)
        else:
            on = (self._missing + duty * half >= (1.0 - duty) * pulse_min / 2
                  and room <= target + self.WARM_K)
        if self.command is None or on != self.on:
            self.on, self._since = on, now
            wish = (target + self.ABOVE_K if on else
                    max(target - self.LOWEST_K, min(target, room) - self.BELOW_K))
            self.command = min(self.MAXIMUM_C, math.floor(wish / self.STEP_K + 1e-6) * self.STEP_K)
        return self.command


def estimate_coefficients(
    heat_rate: float | None,
    heat_loss_rate: float | None,
) -> tuple[float, float]:
    """Leitet TPI-Koeffizienten aus gelernten Gebäudedaten ab.

    Physikalische Herleitung:
      Bei 1°C Raumfehler muss der Heizkörper mindestens soviel leisten wie
      das Gebäude verliert:
        coef_int = heat_loss_rate / heat_rate

      Beispiel: heat_loss=0.02°C/min, heat_rate=0.05°C/min
        coef_int = 0.4  → 40% Ventilöffnung pro 1°C Fehler

      coef_ext ergänzt den Außentemperatureinfluss als ~1/50 von coef_int.

    Fallback: Standard-Werte wenn keine Lerndaten verfügbar.
    """
    from .const import TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT

    if not heat_rate or heat_rate <= 0 or not heat_loss_rate or heat_loss_rate <= 0:
        return TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT

    coef_int = heat_loss_rate / heat_rate
    coef_int = round(max(_COEF_INT_MIN, min(_COEF_INT_MAX, coef_int)), 3)
    coef_ext = round(max(_COEF_EXT_MIN, min(_COEF_EXT_MAX, coef_int / 50.0)), 4)

    _LOGGER.debug(
        "TPI coefficients from learned data: "
        "heat_rate=%.5f°C/min heat_loss=%.5f°C/min "
        "→ coef_int=%.3f coef_ext=%.4f",
        heat_rate, heat_loss_rate, coef_int, coef_ext,
    )
    return coef_int, coef_ext
