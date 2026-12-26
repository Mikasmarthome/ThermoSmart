"""Valve maintenance – ThermoSmart MaintenanceMixin."""
from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import datetime
from typing import Any

from .const import (
    CONF_VALVE_MAINTENANCE,
    VALVE_MAINTENANCE_HOUR,
    VALVE_MAINTENANCE_WEEKDAY,
    VALVE_MAINTENANCE_BOOST_TEMP,
    VALVE_MAINTENANCE_DURATION_SEC,
    VALVE_MAINTENANCE_DURATION_SUMMER_SEC,
    HEATING_MODE_VACATION,
)
from .device_commands import async_device_command, is_shutting_down
from .temperature_units import finite_float, from_internal_temperature_c

_LOGGER = logging.getLogger(__name__)

# Result of a run. "completed" says that Home Assistant accepted every command, not that the
# valve really moved.
RUN_RUNNING = "running"
RUN_COMPLETED = "completed"
RUN_FAILED = "failed"                  # at least one command was refused or timed out
RUN_NO_DEVICE = "no_device"            # no thermostat could be reached
RUN_CANCELLED = "cancelled"            # a switch changed or the zone was unloaded
RUN_INTERRUPTED = "interrupted"        # Home Assistant ended while it was running
_RUN_STATES = (RUN_RUNNING, RUN_COMPLETED, RUN_FAILED, RUN_NO_DEVICE, RUN_CANCELLED, RUN_INTERRUPTED)
_RUN_COUNTS = ("devices", "open_failed", "return_failed")


def _failures(results: list) -> int:
    return sum(isinstance(result, BaseException) for result in results)


class MaintenanceMixin:
    """Wöchentliche Ventil-Übung gegen Festklemmen durch Kalk oder Gummi."""

    async def _async_valve_maintenance(self, cfg: dict, recommendation: dict) -> None:
        """Ventil vollständig auf und zu fahren wenn es lange stillstand.

        Wird NUR ausgeführt wenn Ventile wahrscheinlich längere Zeit stillstanden:
          - Sommer-Modus: Heizung komplett aus, Ventile wochenlang nicht bewegt
          - Urlaubsmodus: Zieltemp ~12°C, Ventile kaum bewegt
        Beobachtungsmodus: externer Regler bewegt Ventile – keine Wartung nötig.
        Im Winter mit aktiver Steuerung bewegen sich Ventile ohnehin regelmäßig.

        Active Control ist eine harte Grenze für jeden echten Dispatch — auch
        für diese Wartungsroutine. Ist Active Control aus, wird kein
        climate.set_temperature Service Call ausgelöst, unabhängig von
        Sommer-/Urlaubsmodus.
        """
        if not cfg.get(CONF_VALVE_MAINTENANCE, True):
            return
        if self._maintenance_running:
            return
        if not self._active_control or is_shutting_down(self):
            return

        in_vacation = recommendation.get("mode") == HEATING_MODE_VACATION
        valve_likely_idle = self._is_summer or in_vacation
        if not valve_likely_idle:
            return

        now = self._now_local()
        if now.weekday() != VALVE_MAINTENANCE_WEEKDAY or now.hour != VALVE_MAINTENANCE_HOUR:
            return

        # Nur einmal pro Woche auslösen
        if self._last_maintenance is not None:
            if (now - self._last_maintenance).days < 6:
                return

        self._last_maintenance = now
        self._maintenance_running = True
        generation = self._control_generation
        duration = VALVE_MAINTENANCE_DURATION_SUMMER_SEC if self._is_summer else VALVE_MAINTENANCE_DURATION_SEC

        # Rückkehrtemperatur nach Wartung: aktuelle Zieltemp bevorzugt,
        # Fallback abhängig vom Modus (nicht hardcoded comfort_temp im Urlaub).
        low_temp_mode = self._is_summer or in_vacation
        target_after = recommendation.get("adjusted_target") or cfg.get(
            "vacation_temp" if low_temp_mode else "comfort_temp",
            12.0 if low_temp_mode else 21.0,
        )
        climate_entities = cfg.get("climate_entities", [])

        _LOGGER.info(
            "ThermoSmart '%s': valve maintenance started – moving to %.0f°C",
            self.zone_name, VALVE_MAINTENANCE_BOOST_TEMP,
        )

        def _dispatch_payloads(setpoint_c: float) -> list[dict]:
            """Resolve one setpoint through the SAME per-device clamp/step/
            profile-active logic as regular TRV dispatch (Device Compatibility
            ) — min_temp/max_temp/target_temp_step and a de-activated device
            profile are respected exactly like ``_apply_temperature()``'s own
            dispatch, instead of writing the raw constant straight to
            ``climate.set_temperature``. Unit conversion happens exactly once,
            on the already-clamped/snapped value, matching the regular
            dispatch path — no double conversion.
            """
            payloads = []
            for eid in climate_entities:
                state = self.hass.states.get(eid)
                if state is None or state.state in ("unavailable", "unknown"):
                    continue
                profile = self._device_profiles.get(eid)
                if profile is not None and not profile.is_active:
                    continue
                effective = self.resolve_device_effective_setpoint(
                    eid, state, setpoint_c, profile)
                payloads.append({
                    "entity_id": eid,
                    "temperature": from_internal_temperature_c(self.hass, effective),
                })
            return payloads

        run = self._maintenance_run = {
            "status": RUN_RUNNING, "started": self._clock.now_utc(), "duration_s": None,
            **dict.fromkeys(_RUN_COUNTS, 0)}
        self._save_handover_state()

        async def _run_maintenance() -> None:
            result = RUN_CANCELLED                       # unless it gets to the end
            try:
                tasks = [
                    async_device_command(
                        self, "climate", "set_temperature", payload, kind="maintenance",
                    )
                    for payload in _dispatch_payloads(VALVE_MAINTENANCE_BOOST_TEMP)
                ]
                run["devices"] = len(tasks)
                if tasks:
                    run["open_failed"] = _failures(await asyncio.gather(*tasks, return_exceptions=True))

                await asyncio.sleep(duration)
                if generation != self._control_generation:
                    return  # a switch changed meanwhile: this run no longer owns the valves

                tasks = [
                    async_device_command(
                        self, "climate", "set_temperature", payload, kind="maintenance",
                    )
                    for payload in _dispatch_payloads(target_after)
                ]
                if tasks:
                    run["return_failed"] = _failures(await asyncio.gather(*tasks, return_exceptions=True))
                if run["open_failed"] or run["return_failed"]:
                    result = RUN_FAILED
                else:
                    result = RUN_COMPLETED if run["devices"] else RUN_NO_DEVICE

                _LOGGER.info(
                    "ThermoSmart '%s': valve maintenance finished → back to %.1f°C",
                    self.zone_name, target_after,
                )
            finally:
                self._maintenance_running = False
                run["status"] = result
                run["duration_s"] = round((self._clock.now_utc() - run["started"]).total_seconds(), 1)
                self._save_handover_state()

        self._maintenance_task = self.hass.async_create_task(_run_maintenance())

    async def async_cancel_maintenance(self) -> None:
        """Cancel any in-flight valve-maintenance task and await its teardown.

        Must be called on unload/reload so a maintenance cycle (which can run
        for minutes, holding the boost setpoint) never outlives its config
        entry and keeps calling services against a torn-down zone. Safe to
        call when no maintenance task exists or it already finished.
        """
        task = self._maintenance_task
        if task is None or task.done():
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        self._maintenance_running = False

    # ── Last run (diagnostics) ───────────────────────────────────────

    def maintenance_snapshot(self) -> dict[str, Any] | None:
        """The last run for the diagnostics and the restore state (no entity ids)."""
        run = self._maintenance_run
        if run is None:
            return None
        return {**run, "started": run["started"].isoformat(),
                "cancelled": run["status"] in (RUN_CANCELLED, RUN_INTERRUPTED)}

    def maintenance_restore(self, data: Any) -> None:
        """Take over the last run of an earlier session. Only shown, it triggers nothing."""
        if self._maintenance_run is not None or not isinstance(data, dict) \
                or data.get("status") not in _RUN_STATES:
            return
        try:
            started = datetime.fromisoformat(data.get("started"))
        except (TypeError, ValueError):
            return
        if started.tzinfo is None:
            return
        counts = {key: finite_float(data.get(key)) for key in _RUN_COUNTS}
        status = data["status"]
        self._maintenance_run = {
            "status": RUN_INTERRUPTED if status == RUN_RUNNING else status,
            "started": started, "duration_s": finite_float(data.get("duration_s")),
            **{key: int(value) if value is not None else 0 for key, value in counts.items()}}
