"""Window open/close detection – ThermoSmart WindowMixin.

Zwei Erkennungsstrategien:
  1. Sensor-basiert:  Fenstersensor (binary_sensor) mit konfigurierbaren Delays.
  2. Slope-basiert:   Automatische Erkennung aus Temperaturverlauf – kein Sensor nötig.
     Aktiviert wenn keine window_sensors konfiguriert sind.
     Logik: EMA-geglätteter Slope < –WINDOW_SLOPE_THRESHOLD für MIN_POINTS Messpunkte
     → Fenster offen; Slope nicht mehr klar fallend (> –WINDOW_SLOPE_CLOSE_TOLERANCE)
     oder WINDOW_SLOPE_MAX_MINUTES erreicht → Fenster geschlossen.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from homeassistant.core import CoreState

from .const import (
    WINDOW_SLOPE_CLOSE_TOLERANCE,
    WINDOW_SLOPE_EMA_ALPHA,
    WINDOW_SLOPE_MAX_INTERVAL_MINUTES,
    WINDOW_SLOPE_MAX_MINUTES,
    WINDOW_SLOPE_MIN_INTERVAL_MINUTES,
    WINDOW_SLOPE_MIN_POINTS,
    WINDOW_SLOPE_THRESHOLD,
)

_LOGGER = logging.getLogger(__name__)


class WindowMixin:
    """Fenstererkennung mit konfigurierbaren Verzögerungen + Slope-Erkennung."""

    def _check_window_open(self, cfg: dict, current_temp: float | None = None) -> bool:
        now = self._now_local()
        open_delay = timedelta(minutes=cfg.get("window_open_delay", 5))
        close_delay = timedelta(minutes=cfg.get("window_close_delay", 2))

        sensor_detected = False
        has_sensors = bool(cfg.get("window_sensors"))

        for ws_id in cfg.get("window_sensors", []):
            if not ws_id:
                continue
            # A sensor first evaluated while Home Assistant itself is
            # still starting has just been initialised (unavailable/unknown -> state), so
            # its fresh last_changed is NOT the time a real window closed. Decided before
            # the missing-entity skip so a contact created only later is covered too.
            # Never reconstruct a close delay for such a sensor.
            _first_check = ws_id not in self._window_first_checked
            if _first_check:
                self._window_first_checked.add(ws_id)
                if getattr(self.hass, "state", None) in (CoreState.not_running, CoreState.starting):
                    self._window_startup_initialised.add(ws_id)

            ws = self.hass.states.get(ws_id)
            if ws is None:
                continue

            # HA's own last-changed timestamp for this entity, when it is a
            # real aware datetime (never true for the plain-Mock states used
            # by tests that don't care about restart behavior). Used below
            # to reconstruct in-progress open/close delays that would
            # otherwise be silently lost whenever the coordinator's
            # in-memory _window_open_at/_window_close_at dicts are reset by
            # an integration reload or HA restart.
            last_changed = getattr(ws, "last_changed", None)
            if not isinstance(last_changed, datetime):
                last_changed = None

            if ws.state == "on":
                self._window_mark_open(
                    ws_id, last_changed if last_changed is not None else (now - open_delay))
                if now - self._window_open_at[ws_id] >= open_delay:
                    sensor_detected = True
            elif ws.state != "off":
                # unknown/unavailable: no transition. A confirmed open window stays open (last
                # reliable state) and a running close delay keeps running; nothing new starts.
                if ws_id in self._window_open_at and now - self._window_open_at[ws_id] >= open_delay:
                    sensor_detected = True
                if ws_id in self._window_close_at:
                    if now - self._window_close_at[ws_id] < close_delay:
                        sensor_detected = True
                    else:
                        self._window_close_at.pop(ws_id, None)
            else:
                # The poll can see a genuine close before the event listener runs. Both use the
                # same idempotent transition, so the close delay starts exactly once.
                if ws_id in self._window_open_at:
                    self._window_mark_closed(
                        ws_id, last_changed if last_changed is not None else now, open_delay)
                # Reconstruct an in-progress close delay from HA's last_changed
                # only for a sensor this coordinator has not observed closing
                # itself. For observed sensors the event listener is
                # authoritative: it deliberately starts no close delay when the
                # window closes before the open delay elapsed (the window was
                # never confirmed open), and reconstructing one here would
                # activate the window override after a short airing.
                if (
                    ws_id not in self._window_close_at
                    and ws_id not in self._window_seen
                    and ws_id not in self._window_startup_initialised
                    and ws.state == "off"  # unavailable/unknown is no close
                    and last_changed is not None
                    and now - last_changed < close_delay
                ):
                    self._window_close_at[ws_id] = last_changed
                if ws_id in self._window_close_at:
                    if now - self._window_close_at[ws_id] < close_delay:
                        sensor_detected = True
                    else:
                        self._window_close_at.pop(ws_id, None)

        # Slope-basierte Erkennung nur wenn kein Sensor konfiguriert
        if not has_sensors:
            slope_detected = self._check_window_slope(current_temp)
            return slope_detected

        return sensor_detected

    def _window_mark_open(self, ws_id: str, at: datetime) -> None:
        """Shared, idempotent open transition (event listener and poll). A reopening cancels a
        running close delay; a second observation of the same opening keeps the first time."""
        self._window_close_at.pop(ws_id, None)
        self._window_open_at.setdefault(ws_id, at)

    def _window_mark_closed(self, ws_id: str, at: datetime, open_delay: timedelta) -> bool:
        """Shared, idempotent close transition. Starts the close delay only for a window that was
        open for at least the open delay, and only once: the first observer consumes the open
        timer, so a later observation of the same close neither restarts nor extends it."""
        opened = self._window_open_at.pop(ws_id, None)
        if opened is None or ws_id in self._window_close_at:
            return False
        if at - opened < open_delay:
            return False                       # short airing: never confirmed open
        self._window_close_at[ws_id] = at
        return True

    def _check_window_slope(self, current_temp: float | None) -> bool:
        """Slope-basierte Fenstererkennung ohne Sensor.

        Erkennt einen rapiden Temperaturabfall der typischerweise durch ein
        geöffnetes Fenster verursacht wird. Only new measurements count, see
        _measure_window_slope.

        Grenzwert: WINDOW_SLOPE_THRESHOLD = 0.06°C/min = 3.6°C/h
        Normal-Abkühlung (Heizung aus): 0.01–0.03°C/min
        Fenster offen: 0.05–0.15°C/min → klar erkennbar
        """
        # Checked before anything else, so the limit also holds without a room temperature.
        self._expire_slope_window()

        if current_temp is None:
            return getattr(self, "_slope_window_active", False)

        slope_now = self._measure_window_slope(current_temp)
        if slope_now is None:
            return self._slope_window_active

        # EMA der Slope aktualisieren
        if self._slope_win_ema is None:
            self._slope_win_ema = slope_now
        else:
            self._slope_win_ema = round(
                WINDOW_SLOPE_EMA_ALPHA * slope_now
                + (1.0 - WINDOW_SLOPE_EMA_ALPHA) * self._slope_win_ema,
                5,
            )

        ema = self._slope_win_ema

        # After the maximum duration the same fall must not trigger again: a new detection
        # needs the temperature to have stopped falling once.
        if self._slope_window_blocked:
            if ema <= -WINDOW_SLOPE_CLOSE_TOLERANCE:
                return False
            self._slope_window_blocked = False

        # Zähler erhöhen wenn Slope unterhalb Schwellwert
        if ema < -WINDOW_SLOPE_THRESHOLD:
            self._slope_win_consec += 1
        else:
            self._slope_win_consec = max(0, self._slope_win_consec - 1)

        # Fenster öffnen: genug konsekutive Detektionen
        if self._slope_win_consec >= WINDOW_SLOPE_MIN_POINTS and not self._slope_window_active:
            _LOGGER.info(
                "ThermoSmart '%s': window slope detection triggered "
                "(EMA slope=%.4f°C/min = %.1f°C/h, threshold=%.3f°C/min)",
                self.zone_name,
                ema,
                ema * 60.0,
                -WINDOW_SLOPE_THRESHOLD,
            )
            self._slope_window_active = True
            self._slope_window_since = self._now_local().astimezone(timezone.utc)

        # Fenster schließen: Slope positiv, neutral oder nicht mehr klar fallend. The rounded EMA
        # settles just below zero at a constant temperature and would never reach exactly 0.
        if ema > -WINDOW_SLOPE_CLOSE_TOLERANCE and self._slope_window_active:
            _LOGGER.info(
                "ThermoSmart '%s': window slope detection – window closed again "
                "(EMA slope=%.4f°C/min)",
                self.zone_name,
                ema,
            )
            self._slope_window_active = False
            self._slope_window_since = None
            self._slope_win_consec = 0

        return self._slope_window_active

    def _measure_window_slope(self, current_temp: float) -> float | None:
        """Slope (°C/min) since the last measurement, or None if this cycle is none.

        Entity changes trigger extra cycles seconds after the last one. They are skipped and the
        reference stays, so one fall is neither counted twice nor lost between two cycles."""
        now = self._now_local().astimezone(timezone.utc)
        if self._slope_win_ref is None:
            self._slope_win_ref = (now, current_temp)
            return 0.0
        since, temp = self._slope_win_ref
        minutes = (now - since).total_seconds() / 60
        if 0.0 <= minutes < WINDOW_SLOPE_MIN_INTERVAL_MINUTES:
            return None
        self._slope_win_ref = (now, current_temp)
        if not 0.0 <= minutes <= WINDOW_SLOPE_MAX_INTERVAL_MINUTES:
            return None                        # long gap, or the clock was set back
        return round((current_temp - temp) / minutes, 4)

    def _expire_slope_window(self) -> None:
        """End a detection without a contact after WINDOW_SLOPE_MAX_MINUTES.

        Measured in UTC so a daylight saving change neither shortens nor extends it."""
        if not self._slope_window_active or self._slope_window_since is None:
            return
        now = self._now_local().astimezone(timezone.utc)
        if now < self._slope_window_since:
            self._slope_window_since = now     # clock set back: do not extend the limit by the jump
        if now - self._slope_window_since < timedelta(minutes=WINDOW_SLOPE_MAX_MINUTES):
            return
        _LOGGER.info(
            "ThermoSmart '%s': window slope detection ended after %d min – "
            "a new detection needs the temperature to stop falling first",
            self.zone_name, WINDOW_SLOPE_MAX_MINUTES,
        )
        self._slope_window_active = False
        self._slope_window_since = None
        self._slope_win_consec = 0
        self._slope_window_blocked = True
