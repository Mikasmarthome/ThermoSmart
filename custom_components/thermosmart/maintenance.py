"""Valve maintenance – ThermoSmart MaintenanceMixin.

A valve that stands still for weeks can stick. Once a week it is opened, closed and given back
to normal control: in summer and vacation mode, and in every room not heated for a week.

Contract
  * While a run holds the thermostats, no control cycle runs (see _async_run_cycle).
  * Both steps last VALVE_MAINTENANCE_HOLD_SEC, counted from the moment the thermostats confirm:
    they report the setpoint and, if they report an activity at all, "heating" or "idle".
    Without a confirmation the run ends at once.
  * It also ends when a window opens, a switch, the mode or the target changes, a thermostat or
    the room sensors fail, or somebody else changes the setpoint.
  * However it ends, the next control cycle writes the ordinary setpoint of that moment, whatever
    the tolerance says. Which devices are owed one is stored before the first command, so this also
    holds after a restart, and with Active Control off (then the handover does it).
  * If that cannot be stored in time, no valve is moved.
  * When the zone goes while a command is still unfinished, the setpoint follows that command.
  * Learning, window detection, heating failure detection and calibration ignore the run and the
    hour after it, while the radiator gives off what it got.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

from .const import (
    CONF_VALVE_MAINTENANCE,
    DOMAIN,
    HEATING_MODE_VACATION,
    VALVE_MAINTENANCE_BOOST_TEMP,
    VALVE_MAINTENANCE_CONFIRM_SEC,
    VALVE_MAINTENANCE_HOLD_SEC,
    VALVE_MAINTENANCE_HOUR,
    VALVE_MAINTENANCE_IDLE_DAYS,
    VALVE_MAINTENANCE_SETTLE_MIN,
    VALVE_MAINTENANCE_UNKNOWN_MIN,
    VALVE_MAINTENANCE_WEEKDAY,
    WINDOW_OPEN_SETPOINT,
)
from .device_commands import (
    DeviceCommandPending,
    async_device_command,
    async_wait_command_ended,
    is_command_running,
    is_shutting_down,
)
from .learning.research_daily_schemas import CYCLE_MAINTENANCE
from .temperature_units import finite_float, from_internal_temperature_c, to_internal_temperature_c

_LOGGER = logging.getLogger(__name__)

# Result of a run. "completed": every thermostat of the zone confirmed the open, the closed and
# the ordinary setpoint. That is its own report, not proof that the valve pin really moved.
RUN_RUNNING = "running"
RUN_COMPLETED = "completed"
RUN_INCOMPLETE = "incomplete"          # like completed, but some thermostats could not take part
RUN_UNCONFIRMED = "unconfirmed"        # a thermostat did not confirm a step in time
RUN_FAILED = "failed"                  # a command was refused or timed out
RUN_NO_DEVICE = "no_device"            # no thermostat could take part
RUN_CANCELLED = "cancelled"            # ended early, see "reason"
RUN_INTERRUPTED = "interrupted"        # Home Assistant ended while it was running
_RUN_STATES = (RUN_RUNNING, RUN_COMPLETED, RUN_INCOMPLETE, RUN_UNCONFIRMED, RUN_FAILED,
               RUN_NO_DEVICE, RUN_CANCELLED, RUN_INTERRUPTED)
_STEPS = ("open", "close", "return")
_RUN_REASONS = (*_STEPS, "stopped", "window_open", "room_sensor_unavailable",
                "thermostat_unavailable", "settings_changed", "setpoint_changed", "not_saved")
# setpoint_only: thermostats that report no activity, so only the setpoint could be confirmed.
_RUN_COUNTS = ("devices", "skipped", "setpoint_only", "failed", "unconfirmed")

_TICK_SEC = 1.0                        # how often a running step looks at the devices
_SAVE_SEC = 10.0                       # control stands still while the state is being saved
_CONFIRM_TOLERANCE_C = 0.3
_MIN_DISTANCE_C = 1.0                  # setpoint to temperature, for the valve to follow
_RETURN_MAX_WRITES = 3


class _RunEnded(Exception):
    """The run cannot go on."""

    def __init__(self, result: str, reason: str) -> None:
        super().__init__(reason)
        self.result, self.reason = result, reason


class MaintenanceMixin:
    """Wöchentliche Ventil-Übung gegen Festklemmen durch Kalk oder Gummi."""

    def _init_maintenance(self) -> None:
        self._last_maintenance: datetime | None = None           # UTC
        self._maintenance_running: bool = False                  # a run holds the thermostats
        self._maintenance_run: dict | None = None                # last run, see maintenance_snapshot
        self._maintenance_task: asyncio.Task | None = None
        # Thermostats that still have to get their ordinary setpoint back:
        # entity -> {"before": setpoint before the run, "sent": ordinary setpoints sent since}
        self._maintenance_due: dict[str, dict[str, Any]] = {}
        self._last_heat: datetime | None = None                  # UTC; None: not observed yet
        self._heat_unknown_since: datetime | None = None         # UTC; no readings since then

    # ── When ─────────────────────────────────────────────────────────

    def _note_heat(self, cfg: dict, recommendation: dict) -> None:
        """Remember when the room was last heated.

        Without readings nothing is decided at first: after a restart the devices come back late,
        and that must not start the week anew. Only a longer unknown time counts as heated.
        With Active Control off somebody else moves the valves, so the time starts anew."""
        if not self._active_control:
            if self._active_control_initialized:
                self._last_heat = None
            return
        now = self._clock.now_utc()
        room = finite_float(recommendation.get("fast_room_temp"))
        if room is None:
            room = finite_float(recommendation.get("current_temp"))
        setpoint = finite_float(recommendation.get("trv_setpoint"))
        if room is not None and setpoint is not None:
            self._heat_unknown_since = None
            heated = setpoint > room
        else:
            if self._heat_unknown_since is None:
                self._heat_unknown_since = now
            heated = now - self._heat_unknown_since >= timedelta(minutes=VALVE_MAINTENANCE_UNKNOWN_MIN)
        climates = [e for e in cfg.get("climate_entities", []) if e]
        if not heated and recommendation.get("effective_target") is not None \
                and not recommendation.get("window_open"):
            heated = any(map(self._direct_valve, climates)) \
                and (finite_float(recommendation.get("tpi_duty_cycle")) or 0.0) > 0.0
        if not heated and not self.maintenance_affects_room():
            for entity_id in climates:
                state = self.hass.states.get(entity_id)
                if (state is not None and state.attributes.get("hvac_action") == "heating"
                        and not self._heating_contradicts_setpoint(entity_id, state, recommendation)):
                    heated = True
        if heated or self._last_heat is None or self._last_heat > now:
            self._last_heat = now

    def _maintenance_obstacle(self, cfg: dict) -> str | None:
        """What forbids to move the valves now. A contact counts at once, without its open delay."""
        for entity_id in cfg.get("window_sensors") or []:
            state = self.hass.states.get(entity_id) if entity_id else None
            if state is not None and state.state == "on":
                return "window_open"
        if self._slope_window_active:
            return "window_open"
        sensors = [s for s in cfg.get("temp_sensors") or [] if s]
        if sensors and self._read_raw_avg_sensor(sensors) is None:
            return "room_sensor_unavailable"
        return None

    def _maintenance_setpoints(self, entity_id: str) -> tuple[float, float] | None:
        """(open, closed) setpoint of a thermostat, or None if a setpoint cannot move its valve."""
        state = self.hass.states.get(entity_id)
        if state is None or state.state in ("unavailable", "unknown"):
            return None
        profile = self._device_profiles.get(entity_id)
        if (profile is not None and not profile.is_active
                or not self._supports_single_setpoint(entity_id, state)
                or self._direct_valve(entity_id)):       # follows its position, not a setpoint
            return None
        wanted = self._regulating_mode(profile, state.attributes.get("hvac_modes"))
        if state.state != wanted and (state.state in self._UNWANTED_MODES or wanted != "heat"):
            return None                                  # off or on its own schedule
        temperature = to_internal_temperature_c(
            self.hass, state.attributes.get("current_temperature"))
        wide_open = VALVE_MAINTENANCE_BOOST_TEMP
        if temperature is not None:
            wide_open = max(wide_open, temperature + 5.0)        # a hot summer night
        opened, closed = (
            self.resolve_device_effective_setpoint(entity_id, state, value, profile)
            for value in (wide_open, WINDOW_OPEN_SETPOINT))
        if opened - closed < 2 * _MIN_DISTANCE_C or temperature is not None and not (
                closed + _MIN_DISTANCE_C <= temperature <= opened - _MIN_DISTANCE_C):
            return None
        return opened, closed

    async def _async_valve_maintenance(self, cfg: dict, recommendation: dict) -> None:
        """Start the weekly run if it is due. Called at the end of every control cycle.

        Active Control ist eine harte Grenze für jeden echten Dispatch — auch
        für diese Wartungsroutine."""
        self._note_heat(cfg, recommendation)
        if not cfg.get(CONF_VALVE_MAINTENANCE, True):
            return
        if self._maintenance_running or (
                self._maintenance_task is not None and not self._maintenance_task.done()):
            return
        if not self._active_control or is_shutting_down(self):
            return
        local = self._now_local()
        if local.weekday() != VALVE_MAINTENANCE_WEEKDAY or local.hour != VALVE_MAINTENANCE_HOUR:
            return
        now = self._clock.now_utc()
        unused = self._last_heat is not None \
            and now - self._last_heat >= timedelta(days=VALVE_MAINTENANCE_IDLE_DAYS)
        if not (self._is_summer or recommendation.get("mode") == HEATING_MODE_VACATION or unused):
            return
        # Nur einmal pro Woche auslösen
        if self._last_maintenance is not None \
                and timedelta(0) <= now - self._last_maintenance < timedelta(days=6):
            return
        # Not now: the next cycle of this hour tries again.
        if recommendation.get("window_open") or self._maintenance_obstacle(cfg) is not None:
            return

        plan: dict[str, tuple[float, float]] = {}
        climates = list(dict.fromkeys(e for e in cfg.get("climate_entities", []) if e))
        for entity_id in climates:
            setpoints = self._maintenance_setpoints(entity_id)
            if setpoints is not None:
                plan[entity_id] = setpoints
        run = self._maintenance_run = {
            "status": RUN_RUNNING, "reason": None, "started": now, "duration_s": None,
            **dict.fromkeys(_RUN_COUNTS, 0)}
        run["devices"], run["skipped"] = len(plan), len(climates) - len(plan)
        if not plan:
            run.update(status=RUN_NO_DEVICE, duration_s=0.0)
            return

        self._last_maintenance = now
        self._maintenance_running = True
        for entity_id in plan:
            before = self._reported_setpoint(entity_id)
            if before is None:
                before = finite_float(recommendation.get("trv_setpoint"))
            self._maintenance_due[entity_id] = {"before": before, "sent": 0}
        if self._learning_shadow is not None:
            self._learning_shadow.pause_safe()           # nothing in progress may span the run
        _LOGGER.info("ThermoSmart '%s': valve maintenance started", self.zone_name)
        self._maintenance_task = self.hass.async_create_task(
            self._async_run_maintenance(cfg, plan, run))

    # ── The run ──────────────────────────────────────────────────────

    def _reported_setpoint(self, entity_id: str) -> float | None:
        state = self.hass.states.get(entity_id)
        if state is None or state.state in ("unavailable", "unknown"):
            return None
        return to_internal_temperature_c(self.hass, state.attributes.get("temperature"))

    def _reports_setpoint(self, entity_id: str, setpoint: float | None) -> bool:
        reported = self._reported_setpoint(entity_id)
        return (reported is not None and setpoint is not None
                and abs(reported - setpoint) <= _CONFIRM_TOLERANCE_C)

    def _maintenance_context(self) -> tuple:
        """What the user or the season may change while a run is going on."""
        return (self._control_generation, self._mode, self._override,
                self._is_summer, self._summer_override)

    async def _maintenance_wait(self, seconds: float, done: Callable[[], bool],
                                guard: Callable[[], None] = lambda: None) -> bool:
        """Wait until ``done``; False when the time is over. ``guard`` may end the run."""
        loop = asyncio.get_running_loop()
        end = loop.time() + seconds
        while True:
            guard()
            if done():
                return True
            left = end - loop.time()
            if left <= 0:
                return False
            await asyncio.sleep(min(_TICK_SEC, left))

    async def _async_run_maintenance(self, cfg: dict, plan: dict, run: dict) -> None:
        final = (RUN_CANCELLED, "stopped")               # unless it gets to the end
        try:
            try:
                await self._async_maintenance_steps(cfg, plan, run)
                result = (RUN_INCOMPLETE if run["skipped"] else RUN_COMPLETED, None)
            except _RunEnded as ended:
                result = (ended.result, ended.reason)
            self._maintenance_running = False
            if not is_shutting_down(self):
                missing = await self._async_maintenance_return(plan)
                if missing and result[1] is None:
                    run["unconfirmed"] = missing
                    result = (RUN_UNCONFIRMED, "return")
                final = result
        finally:
            self._maintenance_running = False
            run["status"], run["reason"] = final
            run["duration_s"] = round((self._clock.now_utc() - run["started"]).total_seconds(), 1)
            _LOGGER.info("ThermoSmart '%s': valve maintenance ended: %s%s", self.zone_name,
                         final[0], f" ({final[1]})" if final[1] else "")
            self._save_handover_state()

    async def _async_maintenance_steps(self, cfg: dict, plan: dict, run: dict) -> None:
        """Open, hold, close, hold. Raises _RunEnded if that does not work out."""
        context = self._maintenance_context()

        def guard() -> None:
            reason = self._maintenance_obstacle(cfg)
            if self._maintenance_context() != context:
                reason = "settings_changed"
            elif reason is None and any(self._reported_setpoint(e) is None for e in plan):
                reason = "thermostat_unavailable"
            if reason is not None:
                raise _RunEnded(RUN_CANCELLED, reason)

        def activity(entity_id: str) -> str | None:
            state = self.hass.states.get(entity_id)
            action = state.attributes.get("hvac_action") if state is not None else None
            return action if action in ("heating", "idle") else None

        reporting = {e for e in plan if activity(e) is not None}
        run["setpoint_only"] = len(plan) - len(reporting)
        # On disk before the first command: a crash must not leave a valve open.
        # Not cancelled when it takes too long: a write that has begun may still finish.
        saving = self.hass.async_create_task(self._async_write_handover_state())
        done, _ = await asyncio.wait({saving}, timeout=_SAVE_SEC)
        if not done:
            for entity_id in plan:               # nothing was sent, nothing to give back
                self._maintenance_due.pop(entity_id, None)
            raise _RunEnded(RUN_CANCELLED, "not_saved")

        for index, (step, action) in enumerate((("open", "heating"), ("close", "idle"))):
            guard()
            results = await asyncio.gather(*[
                async_device_command(self, "climate", "set_temperature", {
                    "entity_id": entity_id,
                    "temperature": from_internal_temperature_c(self.hass, setpoints[index]),
                }, kind="maintenance") for entity_id, setpoints in plan.items()],
                return_exceptions=True)
            run["failed"] = sum(isinstance(r, BaseException) for r in results)
            if run["failed"]:
                raise _RunEnded(RUN_FAILED, step)

            def open_ones() -> list[str]:
                return [e for e, setpoints in plan.items()
                        if not self._reports_setpoint(e, setpoints[index])
                        or e in reporting and activity(e) != action]

            if not await self._maintenance_wait(
                    VALVE_MAINTENANCE_CONFIRM_SEC, lambda: not open_ones(), guard):
                run["unconfirmed"] = len(open_ones())
                raise _RunEnded(RUN_UNCONFIRMED, step)
            if await self._maintenance_wait(VALVE_MAINTENANCE_HOLD_SEC, lambda: not all(
                    self._reports_setpoint(e, setpoints[index])
                    for e, setpoints in plan.items()), guard):
                raise _RunEnded(RUN_CANCELLED, "setpoint_changed")

    # ── Back to the ordinary setpoint ────────────────────────────────

    async def _async_maintenance_return(self, plan: dict) -> int:
        """Let a control cycle write the setpoint of now; how many devices do not confirm it?"""
        # A task of its own: cancelling this one must not tear a control cycle apart.
        self.note_cycle_trigger(CYCLE_MAINTENANCE)
        self.hass.async_create_task(self.async_refresh())

        def missing() -> list[str]:
            return [e for e in plan if (due := self._maintenance_due.get(e)) is not None
                    and not (due["sent"] and self._reports_setpoint(
                        e, self._last_written_setpoints.get(e)))]

        await self._maintenance_wait(VALVE_MAINTENANCE_CONFIRM_SEC, lambda: not missing())
        left = missing()
        for entity_id in plan:
            if entity_id not in left:
                self._maintenance_due.pop(entity_id, None)
        return len(left)

    def maintenance_return_due(self, entity_id: str, setpoint: float,
                               reported: float | None) -> bool:
        """Must this cycle write ``setpoint`` although the report is close enough to it?

        After a run the report may be old, and a small difference would stay within the tolerance.
        Bounded: then the ordinary rules decide again."""
        due = self._maintenance_due.get(entity_id)
        if due is None:
            return False
        if is_command_running(self, entity_id):
            return True                          # refused, and the old command may still take effect
        if due["sent"] and (due["sent"] >= _RETURN_MAX_WRITES or reported is not None
                            and abs(reported - setpoint) <= _CONFIRM_TOLERANCE_C):
            del self._maintenance_due[entity_id]
            return False
        due["sent"] += 1
        return True

    async def async_cancel_maintenance(self) -> None:
        """Cancel any in-flight valve-maintenance task and await its teardown.

        Safe to call when no maintenance task exists or it already finished.
        """
        task = self._maintenance_task
        if task is None or task.done():
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        self._maintenance_running = False

    async def async_leave_maintenance(self) -> None:
        """Unload or stop of Home Assistant: end a run and give the setpoints back right away.

        No control cycle follows any more. The next session writes them once more, because nobody
        waits for the confirmation here."""
        await self.async_cancel_maintenance()
        setpoints = {}
        for entity_id, due in self._maintenance_due.items():
            value = self._last_written_setpoints.get(entity_id) if due["sent"] else due["before"]
            if value is not None:
                setpoints[entity_id] = value
        results = await asyncio.gather(*[
            async_device_command(self, "climate", "set_temperature", {
                "entity_id": entity_id,
                "temperature": from_internal_temperature_c(self.hass, value),
            }, kind="maintenance", allow_during_shutdown=True)
            for entity_id, value in setpoints.items()], return_exceptions=True)
        for entity_id, result in zip(setpoints, results):
            if isinstance(result, DeviceCommandPending):
                self.hass.async_create_background_task(
                    self._async_give_back_later(entity_id, setpoints[entity_id]),
                    f"thermosmart_maintenance_return_{entity_id}")
            elif isinstance(result, BaseException):
                _LOGGER.warning("ThermoSmart '%s': %s did not get its setpoint back after the valve "
                                "maintenance: %s", self.zone_name, entity_id, result)

    async def _async_give_back_later(self, entity_id: str, value: float) -> None:
        """The zone goes, but an earlier command may still move the valve: write once it has ended.

        Not if another session controls the thermostat by then."""
        await async_wait_command_ended(self.hass, entity_id)
        for data in self.hass.data.get(DOMAIN, {}).values():
            other = data.get("coordinator") if isinstance(data, dict) else None
            if other is not None and other is not self \
                    and entity_id in (other.zone_cfg.get("climate_entities") or []):
                return
        try:
            await async_device_command(SimpleNamespace(hass=self.hass), "climate", "set_temperature", {
                "entity_id": entity_id,
                "temperature": from_internal_temperature_c(self.hass, value),
            }, kind="maintenance")
        except Exception as err:
            _LOGGER.warning("ThermoSmart '%s': %s did not get its setpoint back after the valve "
                            "maintenance: %s", self.zone_name, entity_id, err)

    # ── What others have to know ─────────────────────────────────────

    def maintenance_holds(self) -> bool:
        """True while a run holds the thermostats. Never without a living task: control would stop."""
        task = self._maintenance_task
        return self._maintenance_running and task is not None and not task.done()

    def maintenance_open(self) -> bool:
        """True while a thermostat may still hold a setpoint of a run."""
        return bool(self._maintenance_due)

    def maintenance_affects_room(self) -> bool:
        """True from the start of a run until its heat is gone."""
        run = self._maintenance_run
        return run is not None and run["devices"] > 0 and timedelta(0) \
            <= self._clock.now_utc() - run["started"] < timedelta(minutes=VALVE_MAINTENANCE_SETTLE_MIN)

    def maintenance_snapshot(self) -> dict[str, Any] | None:
        """The last run for the diagnostics and the restore state (no entity ids)."""
        run = self._maintenance_run
        if run is None:
            return None
        return {**run, "started": run["started"].isoformat(),
                "cancelled": run["status"] in (RUN_CANCELLED, RUN_INTERRUPTED)}

    def maintenance_persist(self) -> dict[str, Any]:
        """What the next session needs besides the last run."""
        return {"due": {e: due["before"] for e, due in self._maintenance_due.items()},
                "last_heat": self._last_heat.isoformat() if self._last_heat else None}

    def maintenance_restore(self, data: Any, state: Any = None) -> None:
        """Take over the last run and what it left open. Malformed parts are ignored."""
        if isinstance(state, dict):
            if isinstance(state.get("due"), dict):
                for entity_id, before in state["due"].items():
                    if entity_id in (self.zone_cfg.get("climate_entities") or []):
                        self._maintenance_due.setdefault(
                            entity_id, {"before": finite_float(before), "sent": 0})
            heat = _utc(state.get("last_heat"))
            if heat is not None and (self._last_heat is None or heat < self._last_heat):
                self._last_heat = heat
        if self._maintenance_run is not None or not isinstance(data, dict) \
                or data.get("status") not in _RUN_STATES:
            return
        started = _utc(data.get("started"))
        if started is None:
            return
        counts = {key: finite_float(data.get(key)) for key in _RUN_COUNTS}
        status, reason = data["status"], data.get("reason")
        self._maintenance_run = {
            "status": RUN_INTERRUPTED if status == RUN_RUNNING else status,
            "reason": reason if reason in _RUN_REASONS else None,
            "started": started, "duration_s": finite_float(data.get("duration_s")),
            **{key: int(value) if value is not None else 0 for key, value in counts.items()}}
        if self._maintenance_run["devices"] and self._last_maintenance is None:
            self._last_maintenance = started


def _utc(value: Any) -> datetime | None:
    """A stored time with a time zone, or None."""
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo is not None else None
