"""Window open/close detection – ThermoSmart WindowMixin.

Zwei Erkennungsstrategien:
  1. Sensor-basiert:  Fenstersensor (binary_sensor) mit konfigurierbaren Delays.
  2. Slope-basiert:   Automatische Erkennung aus Temperaturverlauf – kein Sensor nötig.
     Aktiviert wenn keine window_sensors konfiguriert sind.
     Logik: EMA-geglätteter Slope < –WINDOW_SLOPE_THRESHOLD für MIN_POINTS Messpunkte
     → Fenster offen; Slope nicht mehr klar fallend (> –WINDOW_SLOPE_CLOSE_TOLERANCE)
     oder WINDOW_SLOPE_MAX_MINUTES erreicht → Fenster geschlossen.
     Every cycle counts by the time since the last one, so extra cycles change nothing.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

from homeassistant.core import CoreState

from .const import (
    WINDOW_SLOPE_CLOSE_TOLERANCE,
    WINDOW_SLOPE_EMA_ALPHA,
    WINDOW_SLOPE_FULL_INTERVAL_MINUTES,
    WINDOW_SLOPE_MAX_INTERVAL_MINUTES,
    WINDOW_SLOPE_MAX_MINUTES,
    WINDOW_SLOPE_MIN_INTERVAL_MINUTES,
    WINDOW_SLOPE_MIN_POINTS,
    WINDOW_SLOPE_THRESHOLD,
)
from .learning.models.room_response import MAX_GAP_S, _num, _ts
from .learning.research_daily_schemas import WINDOW_TRIGGERS
from .learning.storage.capture_registry import EPISODE_RETENTION_DEFAULT
from .learning.storage.retention import confirmed_time

_LOGGER = logging.getLogger(__name__)

# The normal cycle can come a moment early: two of them still make two measurements.
_POINTS_TOLERANCE = 0.1


def _cycle_share(minutes: float | None) -> float:
    """How much a cycle counts, ``minutes`` after the last one; unknown counts fully."""
    if minutes is None:
        return 1.0
    return min(1.0, max(0.0, minutes / WINDOW_SLOPE_FULL_INTERVAL_MINUTES))


def window_step_weight(alpha: float, minutes: float | None) -> float:
    """Weight of a new value in a smoothing that uses ``alpha`` at the normal cycle distance.

    Several short steps smooth exactly as much as one step over the same time."""
    return 1.0 - (1.0 - alpha) ** _cycle_share(minutes)


class WindowMixin:
    """Fenstererkennung mit konfigurierbaren Verzögerungen + Slope-Erkennung."""

    def _check_window_open(self, cfg: dict, current_temp: float | None = None) -> bool:
        now = self._clock.now_utc()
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
                if ws_id in self._window_open_at:
                    self._window_airing = True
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
        self._window_airing = True

    def _window_mark_closed(self, ws_id: str, at: datetime, open_delay: timedelta) -> bool:
        """Shared, idempotent close transition. Starts the close delay only for a window that was
        open for at least the open delay, and only once: the first observer consumes the open
        timer, so a later observation of the same close neither restarts nor extends it."""
        opened = self._window_open_at.pop(ws_id, None)
        if opened is not None:
            self._window_airing = True         # open until now, i.e. since the last cycle
        if opened is None or ws_id in self._window_close_at:
            return False
        if at - opened < open_delay:
            return False                       # short airing: never confirmed open
        self._window_close_at[ws_id] = at
        return True

    def _take_window_airing(self) -> bool:
        """Was a contact open at any time since the last call, whatever the open delay says?

        For learning only: control waits for the open delay, but the room cools from the start."""
        airing, self._window_airing = self._window_airing, False
        return airing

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

        measured = self._measure_window_slope(current_temp)
        if measured is None:
            return self._slope_window_active
        slope_now, minutes = measured
        share = _cycle_share(minutes)

        # EMA der Slope aktualisieren
        if self._slope_win_ema is None:
            self._slope_win_ema = slope_now
        else:
            alpha = window_step_weight(WINDOW_SLOPE_EMA_ALPHA, minutes)
            self._slope_win_ema = round(
                alpha * slope_now + (1.0 - alpha) * self._slope_win_ema, 5)

        ema = self._slope_win_ema

        # After the maximum duration the same fall must not trigger again: a new detection
        # needs the temperature to have stopped falling once.
        if self._slope_window_blocked:
            if ema <= -WINDOW_SLOPE_CLOSE_TOLERANCE:
                return False
            self._slope_window_blocked = False

        # Zähler erhöhen wenn Slope unterhalb Schwellwert
        if ema < -WINDOW_SLOPE_THRESHOLD:
            self._slope_win_consec += share
        else:
            self._slope_win_consec = max(0.0, self._slope_win_consec - share)

        # Fenster öffnen: genug konsekutive Detektionen
        if (self._slope_win_consec >= WINDOW_SLOPE_MIN_POINTS - _POINTS_TOLERANCE
                and not self._slope_window_active):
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
            self._slope_win_consec = 0.0

        return self._slope_window_active

    def _measure_window_slope(self, current_temp: float) -> tuple[float, float | None] | None:
        """Slope (°C/min) since the last measurement and the minutes it spans (None for the first
        one), or None if this cycle is no measurement.

        Entity changes trigger extra cycles seconds after the last one. They are skipped and the
        reference stays, so one fall is neither counted twice nor lost between two cycles."""
        now = self._now_local().astimezone(timezone.utc)
        if self._slope_win_ref is None:
            self._slope_win_ref = (now, current_temp)
            return 0.0, None
        since, temp = self._slope_win_ref
        minutes = (now - since).total_seconds() / 60
        if 0.0 <= minutes < WINDOW_SLOPE_MIN_INTERVAL_MINUTES:
            return None
        self._slope_win_ref = (now, current_temp)
        if not 0.0 <= minutes <= WINDOW_SLOPE_MAX_INTERVAL_MINUTES:
            return None                        # long gap, or the clock was set back
        return round((current_temp - temp) / minutes, 4), minutes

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
        self._slope_win_consec = 0.0
        self._slope_window_blocked = True


# -- log of window pauses (diagnostics only) ----------------------------------------

PAUSE_LOG_ENTRIES = 20
PAUSE_CLOSED = "closed"           # the detection said so
PAUSE_RESTART = "restart"         # a restart or reload ended it; "end" is when it was last seen


class WindowPauseLog:
    """The last window pauses of a zone: start, end, duration and what they were detected by.

    Fed once per cycle with the decision that was made anyway; nothing reads it to control
    anything. The duration is the observed time, so a gap or a clock change does not count."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []
        self._run: dict[str, Any] | None = None        # the pause that is going on
        self._first: datetime | None = None            # first and last cycle of this session
        self._last: datetime | None = None
        self._stored: tuple[dict[str, Any], datetime] | None = None   # open when the last session ended
        self._minutes: dict[tuple[str, str], float] = {}

    def observe(self, ts: datetime, trigger: str | None) -> None:
        """Take in one cycle. ``trigger``: what detected the open window, None without a pause."""
        if self._run is not None and self._last is not None:
            self._count(self._run, self._last, ts)
            if trigger != self._run["trigger"]:
                run, self._run = self._run, None
                self._finish(run, ts, PAUSE_CLOSED)
        if trigger is not None and self._run is None:
            self._run = {"start": ts, "trigger": trigger, "seconds": 0.0, "gap": False}
        self._first, self._last = self._first or ts, ts
        self._settle()

    def _settle(self) -> None:
        """Continue or end the pause of the last session. Needs its data and this session's first
        cycle, which come in either order."""
        if self._stored is None or self._first is None:
            return
        (old, last), self._stored = self._stored, None
        run = self._run
        if (run is not None and run["start"] == self._first and run["trigger"] == old["trigger"]
                and 0 <= (self._first - last).total_seconds() <= MAX_GAP_S):
            self._count(old, last, self._first)
            run.update(start=old["start"], seconds=old["seconds"] + run["seconds"],
                       gap=old["gap"] or run["gap"])
        else:
            self._finish(old, last, PAUSE_RESTART)

    def _count(self, run: dict[str, Any], since: datetime, until: datetime) -> None:
        if not 0 <= (until - since).total_seconds() <= MAX_GAP_S:
            run["gap"] = True
            return
        run["seconds"] += (until - since).total_seconds()
        since, until = since.astimezone(timezone.utc), until.astimezone(timezone.utc)
        midnight = until.replace(hour=0, minute=0, second=0, microsecond=0)
        for start, end in ((since, min(until, midnight)), (max(since, midnight), until)):
            if end > start:
                key = (start.date().isoformat(), run["trigger"])
                self._minutes[key] = self._minutes.get(key, 0.0) + (end - start).total_seconds() / 60

    def _finish(self, run: dict[str, Any], end: datetime, ended_by: str) -> None:
        self.entries.append({**run, "end": end, "ended_by": ended_by})
        self._prune(max(end, self._last or end))

    def _prune(self, now: datetime) -> None:
        """Same age limit and clock check as for the stored episodes, and a fixed number."""
        reference = confirmed_time((e["end"] for e in self.entries), now)
        if reference is not None:
            oldest = reference - timedelta(days=EPISODE_RETENTION_DEFAULT.max_age_days)
            self.entries = [e for e in self.entries if e["end"] >= oldest]
        self.entries = self.entries[-PAUSE_LOG_ENTRIES:]

    def take_minutes(self) -> dict[tuple[str, str], float]:
        """Minutes of pause per (UTC day, trigger) since the last call."""
        minutes, self._minutes = self._minutes, {}
        return minutes

    # -- output and persistence -----------------------------------------------------

    def snapshot(self) -> list[dict[str, Any]]:
        """The pauses, the oldest first; one that is still going on has no end."""
        running = [] if self._run is None else [{**self._run, "end": None, "ended_by": None}]
        return [{"start": e["start"], "end": e["end"], "duration_min": round(e["seconds"] / 60, 1),
                 "trigger": e["trigger"], "ended_by": e["ended_by"], "gap": e["gap"]}
                for e in self.entries + running]

    @staticmethod
    def _plain(run: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v.isoformat() if isinstance(v, datetime) else v for k, v in run.items()}

    def serialize(self) -> dict[str, Any]:
        run, last = self._run, self._last
        if self._stored is not None:                   # not settled yet: pass it on
            run, last = self._stored
        return {"entries": [self._plain(e) for e in self.entries],
                "run": None if run is None else self._plain(run),
                "last": None if last is None else last.isoformat()}

    @staticmethod
    def _parse(data: Any, finished: bool) -> dict[str, Any] | None:
        if not isinstance(data, Mapping):
            return None
        run = {"start": _ts(data.get("start")), "trigger": data.get("trigger"),
               "seconds": _num(data.get("seconds"), 0.0, 1e9), "gap": data.get("gap") is True}
        if run["start"] is None or run["seconds"] is None or run["trigger"] not in WINDOW_TRIGGERS:
            return None
        if finished:
            run.update(end=_ts(data.get("end")), ended_by=data.get("ended_by"))
            if run["end"] is None or run["ended_by"] not in (PAUSE_CLOSED, PAUSE_RESTART):
                return None
        return run

    def restore(self, data: Any, now: datetime) -> None:
        """Take over the log of an earlier session; malformed parts are ignored."""
        if not isinstance(data, Mapping):
            return
        stored = data.get("entries") if isinstance(data.get("entries"), list) else []
        known = {e["start"] for e in self.entries}
        parsed = [e for e in (self._parse(d, True) for d in stored) if e is not None]
        self.entries = [e for e in parsed if e["start"] not in known] + self.entries
        self._prune(now)
        run, last = self._parse(data.get("run"), False), _ts(data.get("last"))
        if run is not None and last is not None and run["start"] not in known \
                and (self._run is None or self._run["start"] != run["start"]):
            self._stored = (run, last)
            self._settle()
