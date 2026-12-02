"""Controlled device handover when Active Control is switched off.

ThermoSmart drives a setpoint TRV with a temporarily boosted setpoint. Switching
Active Control off must not leave that control signal on the device, because
nothing would ever correct it. The handover replaces it ONCE by the ordinary
(non-boosted) target, and then ThermoSmart sends nothing more.

Contract
  * Runs inside a regular, serialized control cycle with Active Control off, so it
    can neither overlap nor be overtaken by a command of an earlier cycle. A command
    that is still running on a device keeps that device blocked (device_commands).
  * Only ever REDUCES demand: a device at or below the ordinary target is untouched.
  * An open window keeps the window setpoint, summer keeps the frost setpoint.
  * Bounded: at most HANDOVER_MAX_ATTEMPTS per device. Afterwards the device is
    reported as incomplete; there is no endless retry with Active Control off.
  * Switching Active Control on again supersedes a pending handover immediately.
  * A temperature source ThermoSmart owns is returned to ``internal`` first.
  * NOT resolved here, reported instead: the position left on a directly controlled
    valve (no supported device has confirmed semantics for a safe position) and an
    external temperature input that is no longer refreshed on a temperature source
    ThermoSmart does not own.
"""
from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

from homeassistant.core import callback
from homeassistant.helpers.event import async_call_later

from .const import CONF_WINDOW_OPEN_TEMP, TEMP_FROST_PROTECTION, WINDOW_OPEN_SETPOINT
from .device_commands import async_device_command, is_dispatch_revoked, is_shutting_down
from .temperature_units import (
    finite_float, from_internal_temperature_c, to_internal_temperature_c,
)

_LOGGER = logging.getLogger(__name__)

HANDOVER_MAX_ATTEMPTS = 3
HANDOVER_RETRY_SECONDS = 30
# A device counts as elevated only above this margin (covers 0.1 °C rounding).
HANDOVER_TOLERANCE_C = 0.1
# A handover whose cycles never get to run (no data) must not linger for hours.
HANDOVER_MAX_AGE = timedelta(minutes=15)

# Per-device result
CONFIRMED = "confirmed"                # device reports an ordinary setpoint
PENDING = "pending"                    # command accepted, device has not reported it yet
FAILED = "failed"                      # command failed or timed out (outcome unknown)
UNAVAILABLE = "unavailable"            # device not reachable
NOT_CONTROLLED = "not_controlled"      # observe-only profile / no single setpoint
# Aspects that cannot be handed over safely
VALVE_UNRESOLVED = "valve_position_unresolved"
EXTERNAL_UNRESOLVED = "external_temperature_unresolved"
SOURCE_UNRESOLVED = "temperature_source_unresolved"

_FINAL = (CONFIRMED, NOT_CONTROLLED)


class HandoverMixin:
    """Handover part of the zone coordinator."""

    def _init_handover(self) -> None:
        self._handover: dict[str, Any] | None = None
        self._handover_retry_cancel = None
        self._handover_notified = False
        # Temperature sources returned to "internal" by the current handover.
        self._handover_released_sources: set[str] = set()
        # Last setpoint ISSUED per device, whatever became of the command: a failed or
        # timed-out command may still have reached the device (see device_commands).
        self._last_commanded_setpoints: dict[str, float] = {}
        # TRVs whose external temperature input ThermoSmart has been feeding.
        self._external_temp_written: set[str] = set()

    # ── Lifecycle ────────────────────────────────────────────────────

    def _begin_handover(self) -> None:
        self._handover_released_sources.clear()
        self._handover = {
            "status": "pending",
            "started": self._clock.now_utc(),
            "attempts": {},
            "devices": {},
            "unresolved": [],
        }

    def _supersede_handover(self) -> None:
        """Active Control is on again: regular control owns the devices."""
        self._cancel_handover_retry()
        if self._handover is not None and self._handover["status"] == "pending":
            self._handover["status"] = "superseded"
        self._notify_handover(None)

    def _cancel_handover_retry(self) -> None:
        cancel, self._handover_retry_cancel = self._handover_retry_cancel, None
        if cancel is not None:
            cancel()

    def handover_snapshot(self) -> dict[str, Any] | None:
        """Privacy-safe result (counts and reasons, no entity ids)."""
        h = self._handover
        if h is None:
            return None
        results = list(h["devices"].values())
        return {
            "status": h["status"],
            "devices": {r: results.count(r) for r in sorted(set(results))},
            "attempts": max(h["attempts"].values(), default=0),
            "unresolved": sorted(set(h["unresolved"])),
        }

    # ── Execution ────────────────────────────────────────────────────

    async def _async_run_handover(self, cfg: dict, recommendation: dict) -> None:
        """One bounded handover pass. Called only in cycles with Active Control off."""
        h = self._handover
        if h is None or h["status"] != "pending" or self._active_control:
            return
        self._cancel_handover_retry()

        target = self._handover_target(cfg, recommendation)
        entities = [e for e in cfg.get("climate_entities", []) if e]
        h["unresolved"] = []
        await self._handover_temp_source(h)

        for entity_id in entities:
            if self._handover_obsolete(h):
                return
            if target is None:
                h["devices"][entity_id] = FAILED
                continue
            await self._handover_setpoint(h, entity_id, target)
        if self._handover_obsolete(h):
            return
        self._handover_collect_unresolved(h, entities)

        open_devices = [e for e in entities if h["devices"].get(e) not in _FINAL]
        source_open = SOURCE_UNRESOLVED in h["unresolved"]
        expired = self._clock.now_utc() - h["started"] >= HANDOVER_MAX_AGE
        h["passes"] = h.get("passes", 0) + 1
        # One pass more than commands: the last one only reads the device's report.
        if (open_devices or source_open) and h["passes"] <= HANDOVER_MAX_ATTEMPTS and not expired:
            self._schedule_handover_retry()
        else:
            h["status"] = "incomplete" if (open_devices or h["unresolved"]) else "completed"
            self._log_handover(h)
        recommendation["handover"] = self.handover_snapshot()

    def _handover_obsolete(self, h: dict) -> bool:
        return h is not self._handover or h["status"] != "pending" or is_dispatch_revoked(self)

    def _handover_target(self, cfg: dict, recommendation: dict) -> float | None:
        """Ordinary, non-boosted setpoint for the current situation."""
        if recommendation.get("is_summer"):
            return TEMP_FROST_PROTECTION
        if recommendation.get("window_open"):
            return finite_float(cfg.get(CONF_WINDOW_OPEN_TEMP, WINDOW_OPEN_SETPOINT))
        target = finite_float(recommendation.get("effective_target"))
        if target is None:
            target = finite_float(recommendation.get("adjusted_target"))
        return target

    async def _handover_setpoint(self, h: dict, entity_id: str, target: float) -> None:
        profile = self._device_profiles.get(entity_id)
        if profile is not None and not profile.is_active:
            h["devices"][entity_id] = NOT_CONTROLLED
            return
        state = self.hass.states.get(entity_id)
        if state is None or state.state in ("unavailable", "unknown"):
            h["devices"][entity_id] = UNAVAILABLE
            return
        if not self._supports_single_setpoint(entity_id, state):
            h["devices"][entity_id] = NOT_CONTROLLED
            return
        ordinary = self.resolve_device_effective_setpoint(entity_id, state, target, profile)
        limit = ordinary + HANDOVER_TOLERANCE_C
        reported = to_internal_temperature_c(self.hass, state.attributes.get("temperature"))
        # The report can lag behind the last command, and a command with an unknown
        # outcome may still have arrived: both count as "possibly elevated".
        commanded = [v for v in (self._last_written_setpoints.get(entity_id),
                                 self._last_commanded_setpoints.get(entity_id)) if v is not None]
        if reported is not None and reported <= limit and all(v <= limit for v in commanded):
            h["devices"][entity_id] = CONFIRMED
            return
        attempts = h["attempts"].get(entity_id, 0)
        if attempts >= HANDOVER_MAX_ATTEMPTS:
            return
        h["attempts"][entity_id] = attempts + 1
        _LOGGER.info(
            "ThermoSmart '%s': handover of %s → %.1f°C (Active Control off)",
            self.zone_name, entity_id, ordinary,
        )
        try:
            await async_device_command(
                self, "climate", "set_temperature",
                {"entity_id": entity_id,
                 "temperature": from_internal_temperature_c(self.hass, ordinary)},
            )
        except Exception as err:  # incl. timeout and a still running earlier command
            _LOGGER.debug(
                "ThermoSmart '%s': handover command for %s failed: %s",
                self.zone_name, entity_id, err,
            )
            h["devices"][entity_id] = FAILED
            return
        self._last_written_setpoints[entity_id] = ordinary
        h["devices"][entity_id] = PENDING

    async def _handover_temp_source(self, h: dict) -> None:
        """Return temperature sources ThermoSmart owns to the device's own sensor."""
        for select_entity, owned in list(self._temp_source_owned.items()):
            state = self.hass.states.get(select_entity)
            if state is not None and state.state not in ("unavailable", "unknown", owned):
                self._temp_source_owned.pop(select_entity, None)  # user changed it
                continue
            if state is None or state.state != owned:
                h["unresolved"].append(SOURCE_UNRESOLVED)
                continue
            if "internal" not in (state.attributes.get("options") or []):
                h["unresolved"].append(SOURCE_UNRESOLVED)
                continue
            attempts = h["attempts"].get(select_entity, 0)
            if attempts >= HANDOVER_MAX_ATTEMPTS:
                h["unresolved"].append(SOURCE_UNRESOLVED)
                continue
            h["attempts"][select_entity] = attempts + 1
            try:
                await async_device_command(
                    self, "select", "select_option",
                    {"entity_id": select_entity, "option": "internal"},
                )
            except Exception as err:
                _LOGGER.debug(
                    "ThermoSmart '%s': handover of %s failed: %s",
                    self.zone_name, select_entity, err,
                )
                h["unresolved"].append(SOURCE_UNRESOLVED)
            else:
                self._temp_source_owned.pop(select_entity, None)
                self._handover_released_sources.add(select_entity)
            if self._handover_obsolete(h):
                return

    def _handover_collect_unresolved(self, h: dict, entities: list[str]) -> None:
        for entity_id in entities:
            valve = self._auto_valve_map.get(entity_id)
            if valve:
                state = self.hass.states.get(valve)
                position = finite_float(state.state) if state is not None else None
                if position is None or position > 0:
                    h["unresolved"].append(VALVE_UNRESOLVED)
            if entity_id in self._external_temp_written:
                select_entity = self._auto_temp_source_map.get(entity_id)
                source = self.hass.states.get(select_entity) if select_entity else None
                internal = (select_entity in self._handover_released_sources
                            or (source is not None and source.state == "internal"))
                if not internal:
                    h["unresolved"].append(EXTERNAL_UNRESOLVED)

    # ── Retry and reporting ──────────────────────────────────────────

    def _schedule_handover_retry(self) -> None:
        if is_shutting_down(self):
            return

        @callback
        def _retry(_now) -> None:
            self._handover_retry_cancel = None
            self._request_event_refresh()

        self._handover_retry_cancel = async_call_later(
            self.hass, HANDOVER_RETRY_SECONDS, _retry)

    def _log_handover(self, h: dict) -> None:
        snapshot = self.handover_snapshot()
        if h["status"] == "completed":
            _LOGGER.info("ThermoSmart '%s': handover completed %s", self.zone_name, snapshot)
            self._notify_handover(None)
            return
        _LOGGER.warning(
            "ThermoSmart '%s': handover NOT complete – check the devices manually: %s",
            self.zone_name, snapshot,
        )
        reasons = []
        if any(r not in _FINAL for r in h["devices"].values()):
            reasons.append("- A thermostat did not confirm its normal setpoint. "
                           "Check its target temperature.")
        if VALVE_UNRESOLVED in h["unresolved"]:
            reasons.append("- A valve controlled directly by ThermoSmart keeps its last opening. "
                           "Return it to its own control.")
        if EXTERNAL_UNRESOLVED in h["unresolved"]:
            reasons.append("- A thermostat may still use the external room temperature, which is no "
                           "longer updated. Set its temperature sensor to internal.")
        if SOURCE_UNRESOLVED in h["unresolved"]:
            reasons.append("- A thermostat's temperature source could not be switched back to internal.")
        self._notify_handover(
            f"Active Control is off for **{self.zone_name}**, but not every device could be "
            "returned to normal operation:\n\n" + "\n".join(reasons))

    def _notify_handover(self, message: str | None) -> None:
        """Create (or with None: dismiss) the handover notification."""
        if message is None and not self._handover_notified:
            return
        self._handover_notified = message is not None
        notification_id = f"thermosmart_handover_{self.zone_id}"
        data = {"notification_id": notification_id}
        if message is not None:
            data.update(title="ThermoSmart", message=message)
        self.hass.async_create_task(self.hass.services.async_call(
            "persistent_notification", "create" if message is not None else "dismiss",
            data, blocking=False))
