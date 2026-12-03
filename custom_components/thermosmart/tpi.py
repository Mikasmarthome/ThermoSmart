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


class CoastSetpoint:
    """End of a recovery under the deterministic setpoint law: let the radiator finish the rise.

    A setpoint TRV keeps its valve open as long as its setpoint is above the room. Holding it at
    the target until the room gets there adds everything the radiator still stores. Once the
    anticipated temperature reaches the target, the setpoint goes just below the room, so that
    the valve closes whatever the law of the device is, and back to the target when the rise ends.

    A room that stops slightly short, or falls slightly short later, is first left to the device
    at the plain target: the strong raise of the ordinary law would start another recovery right
    at the target. The ordinary law takes over when the time is up, and at once when the room
    falls further: a device with a wide hysteresis does not hold it there.

    Used only while an anticipation has been learned for the zone, so never without Learning.
    """

    STEP_K = 0.5
    BELOW_K = 2.0
    REST_S = 2700.0               # after coasting
    REST_DEFICIT_K = 0.8
    SHORT_K = 0.3                 # while holding: from here on the ordinary law raises the setpoint
    PATIENCE_S = 900.0
    PATIENCE_DEFICIT_K = 0.6
    FALL_K = 0.1

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.command: float | None = None
        self._target: float | None = None
        self._reached = False                             # the room was at this target
        self._rest: tuple[datetime, float, float] | None = None       # (start, seconds, warmest)

    def next(self, now: datetime, *, target: float, room: float, anticipation: float) -> float | None:
        """Setpoint of this cycle, or None: the ordinary law applies."""
        if self._target is None or abs(self._target - target) >= 0.05:
            self.reset()
            self._target = target
        deficit = target - room
        if anticipation > 0 and deficit > 0 and (
                anticipation >= deficit or self.command is not None and anticipation >= deficit - 0.1):
            wish = math.floor((target - anticipation) / self.STEP_K + 1e-6) * self.STEP_K
            wish = max(target - self.BELOW_K, wish)
            self.command = wish if self.command is None else min(self.command, wish)
            return self.command
        if self.command is not None:
            self.command, self._rest = None, (now, self.REST_S, room)
            self._reached = True
        if deficit < self.SHORT_K:
            self._reached = True
            if self._rest is not None and self._rest[1] == self.PATIENCE_S:
                self._rest = None
        elif deficit > self.REST_DEFICIT_K:
            self._reached, self._rest = False, None
        elif self._reached and self._rest is None and deficit <= self.PATIENCE_DEFICIT_K:
            self._rest = (now, self.PATIENCE_S, room)
        if self._rest is None:
            return None
        start, seconds, warmest = self._rest
        if room <= warmest - self.FALL_K or not 0 <= (now - start).total_seconds() < seconds:
            self._reached, self._rest = False, None       # the device does not make up for it
            return None
        self._rest = (start, seconds, max(warmest, room))
        return target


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
    GRID_K, COARSE_GRID_K = 0.5, 1.0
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
        "TPI Koeffizienten aus Lerndaten: "
        "heat_rate=%.5f°C/min heat_loss=%.5f°C/min "
        "→ coef_int=%.3f coef_ext=%.4f",
        heat_rate, heat_loss_rate, coef_int, coef_ext,
    )
    return coef_int, coef_ext
