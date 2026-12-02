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
  * A temperature source is returned to the device's own sensor first when ThermoSmart
    set it, or when it demonstrably is the one supplying the external reading (that
    reading would freeze). A source someone else supplies is not touched.
  * A directly controlled valve is returned to the device's automatic mode where the
    device documents one. A position is never invented: neither 0 nor 100 % is safe.
  * What was changed on a select entity is remembered and put back when Active Control
    is switched on again.
  * An accepted service call is not a confirmation. Only the device's own report is.
  * A handover interrupted by a restart or reload is resumed with a new, equally bounded
    budget (``handover_persist`` / ``handover_restore``, stored with the switch state).
"""
from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

from homeassistant.core import callback
from homeassistant.helpers.event import async_call_later

from .const import CONF_WINDOW_OPEN_TEMP, TEMP_FROST_PROTECTION, WINDOW_OPEN_SETPOINT
from .device_commands import (
    DeviceCommandPending, async_device_command, is_command_running, is_dispatch_revoked,
    is_shutting_down,
)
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
BLOCKED = "blocked"                    # an earlier command to the device is still running
NOT_CONTROLLED = "not_controlled"      # observe-only profile / no single setpoint
# Aspects that were not handed over. "unsupported" = no known way on this device,
# "failed" = the command failed, "unconfirmed" = accepted but never reported.
VALVE_UNSUPPORTED = "valve_release_unsupported"
VALVE_FAILED = "valve_release_failed"
VALVE_UNCONFIRMED = "valve_release_unconfirmed"
EXTERNAL_UNSUPPORTED = "external_temperature_unsupported"
EXTERNAL_UNCLEAR = "external_temperature_supplier_unclear"
SOURCE_FAILED = "temperature_source_failed"
SOURCE_UNCONFIRMED = "temperature_source_unconfirmed"
_RETRYABLE = (VALVE_FAILED, VALVE_UNCONFIRMED, SOURCE_FAILED, SOURCE_UNCONFIRMED)

# Documented option pairs of temperature-source selects: (device's own sensor, external).
SOURCE_OPTIONS = (
    ("internal", "external"),                      # ZHA / earlier converters
    ("local_temperature", "remote_temperature"),   # Zigbee2MQTT (SONOFF TRVZB)
)
# Reported while a device has already fallen back to its own sensor.
_SOURCE_FALLBACK = "remote_source_offline"
# Documented direct-valve mode selects: (automatic, manual valve control).
VALVE_MODE_OPTIONS = (("2", "1"),)                 # Eurotronic SPZB0001 ``trv_mode``

# How far a device may round an external temperature written to it.
_SUPPLY_ECHO_TOLERANCE_C = 0.5
# A restart may resume an interrupted handover this often.
HANDOVER_MAX_RESUMES = 2


def option_pair(options: Any, pairs: tuple) -> tuple[str, str] | None:
    """The documented (own, external/manual) pair a select offers, else None."""
    offered = set(options or ())
    return next((p for p in pairs if offered.issuperset(p)), None)

_FINAL = (CONFIRMED, NOT_CONTROLLED)


class HandoverMixin:
    """Handover part of the zone coordinator."""

    def _init_handover(self) -> None:
        self._handover: dict[str, Any] | None = None
        self._handover_retry_cancel = None
        self._handover_notified = False
        # Select entities changed by a handover: entity -> (option set, original option).
        self._released_selects: dict[str, tuple[str, str]] = {}
        self._restore_attempts: dict[str, int] = {}
        # Last setpoint ISSUED per device, whatever became of the command: a failed or
        # timed-out command may still have reached the device (see device_commands).
        self._last_commanded_setpoints: dict[str, float] = {}
        # Evidence of who supplies a TRV's external temperature input, per TRV:
        # {"value": last value written, "seen": the device's report of it, "foreign": bool}
        self._external_supply: dict[str, dict[str, Any]] = {}

    # ── Lifecycle ────────────────────────────────────────────────────

    def _begin_handover(self, resumes: int = 0) -> None:
        self._handover = {
            "status": "pending",
            "started": self._clock.now_utc(),
            "resumes": resumes,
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
        h["waiting"] = False
        for entity_id in entities:
            await self._handover_source(h, entity_id)
            if self._handover_obsolete(h):
                return
            await self._handover_valve(h, entity_id)
            if self._handover_obsolete(h):
                return

        for entity_id in entities:
            if self._handover_obsolete(h):
                return
            if target is None:
                h["devices"][entity_id] = FAILED
                continue
            await self._handover_setpoint(h, entity_id, target)
        if self._handover_obsolete(h):
            return
        open_devices = [e for e in entities if h["devices"].get(e) not in _FINAL]
        retryable = any(u in _RETRYABLE for u in h["unresolved"])
        expired = self._clock.now_utc() - h["started"] >= HANDOVER_MAX_AGE
        # Waiting (unreachable device, earlier command still running) sends nothing and is
        # limited by time only.
        waiting = h["waiting"] or (bool(open_devices) and all(
            h["devices"].get(e) in (UNAVAILABLE, BLOCKED) for e in open_devices))
        if not waiting:
            h["passes"] = h.get("passes", 0) + 1
        # One pass more than commands: the last one only reads the device's report.
        if (open_devices or retryable) and h.get("passes", 0) <= HANDOVER_MAX_ATTEMPTS \
                and not expired:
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
        except DeviceCommandPending:             # nothing was sent: wait, costs no attempt
            h["attempts"][entity_id] = attempts
            h["devices"][entity_id] = BLOCKED
            return
        except Exception as err:                 # incl. timeout
            _LOGGER.debug(
                "ThermoSmart '%s': handover command for %s failed: %s",
                self.zone_name, entity_id, err,
            )
            h["devices"][entity_id] = FAILED
            return
        self._last_written_setpoints[entity_id] = ordinary
        h["devices"][entity_id] = PENDING

    async def _switch_select(self, h: dict, select_entity: str, target: str, original: str,
                             *, failed: str, unconfirmed: str) -> None:
        """One bounded attempt to switch a select; result is the device's own report."""
        attempts = h["attempts"].get(select_entity, 0)
        rejected = h.setdefault("rejected", set())   # result of the last command per select
        if attempts < HANDOVER_MAX_ATTEMPTS:
            h["attempts"][select_entity] = attempts + 1
            # Remembered before the command: it may take effect even if it fails here.
            self._released_selects.setdefault(select_entity, (target, original))
            try:
                await async_device_command(
                    self, "select", "select_option",
                    {"entity_id": select_entity, "option": target})
                rejected.discard(select_entity)
            except DeviceCommandPending:
                h["attempts"][select_entity] = attempts
                h["waiting"] = True
                rejected.add(select_entity)
            except Exception as err:
                rejected.add(select_entity)
                _LOGGER.debug("ThermoSmart '%s': handover of %s failed: %s",
                              self.zone_name, select_entity, err)
        state = self.hass.states.get(select_entity)
        if state is None or state.state != target:
            h["unresolved"].append(failed if select_entity in rejected else unconfirmed)

    async def _handover_source(self, h: dict, entity_id: str) -> None:
        """Return the TRV to its own temperature sensor if our reading would freeze."""
        profile = self._device_profiles.get(entity_id)
        supply = self._external_supply.get(entity_id)
        select_entity = self._auto_temp_source_map.get(entity_id)
        owned = self._temp_source_owned.get(select_entity) if select_entity else None
        if profile is not None and not (profile.allow_external_temp_input
                                        and profile.allow_temp_source_select):
            return
        if supply is None and owned is None and not select_entity:
            return                                  # nothing external on this TRV
        state = self.hass.states.get(select_entity) if select_entity else None
        pair = option_pair(state.attributes.get("options"), SOURCE_OPTIONS) if state else None
        if state is None or pair is None:
            # Without a known switch the reading we supplied stays on the device.
            if supply is not None:
                h["unresolved"].append(EXTERNAL_UNSUPPORTED)
            return
        if is_command_running(self, select_entity):
            h["waiting"] = True                     # its report is not final yet
            h["unresolved"].append(SOURCE_UNCONFIRMED)
            return
        own, external = pair
        if state.state in (own, _SOURCE_FALLBACK):
            self._temp_source_owned.pop(select_entity, None)
            return
        if state.state in ("unavailable", "unknown"):
            if supply is not None or owned is not None:
                h["unresolved"].append(SOURCE_UNCONFIRMED)
            return
        if state.state != external:
            return                                  # some other documented mode: not ours
        if owned is None and not self._supplies_external_temperature(entity_id):
            h["unresolved"].append(EXTERNAL_UNCLEAR)
            return
        already = self._released_selects.get(select_entity)
        await self._switch_select(h, select_entity, own, external,
                                  failed=SOURCE_FAILED, unconfirmed=SOURCE_UNCONFIRMED)
        state = self.hass.states.get(select_entity)
        if owned is not None:
            # manage_temp_source sets its own sources again when Active Control returns.
            if already is None:
                self._released_selects.pop(select_entity, None)
            if state is not None and state.state == own:
                self._temp_source_owned.pop(select_entity, None)

    async def _handover_valve(self, h: dict, entity_id: str) -> None:
        """Return a directly controlled valve to the device's automatic mode."""
        if not self._auto_valve_map.get(entity_id):
            return
        mode_entity = self._auto_valve_mode_map.get(entity_id)
        state = self.hass.states.get(mode_entity) if mode_entity else None
        pair = option_pair(state.attributes.get("options"), VALVE_MODE_OPTIONS) if state else None
        if state is None or pair is None:
            h["unresolved"].append(VALVE_UNSUPPORTED)
            return
        if is_command_running(self, mode_entity):
            h["waiting"] = True
            h["unresolved"].append(VALVE_UNCONFIRMED)
            return
        automatic, manual = pair
        if state.state == automatic:
            return
        if state.state != manual:                   # unavailable / unknown
            h["unresolved"].append(VALVE_UNCONFIRMED)
            return
        await self._switch_select(h, mode_entity, automatic, manual,
                                  failed=VALVE_FAILED, unconfirmed=VALVE_UNCONFIRMED)

    # ── Who supplies the external temperature? ───────────────────────

    def _track_external_supply(self, entity_id: str, reported: float | None) -> None:
        """Compare the device's report with what ThermoSmart wrote last.

        The first report near the written value is its (possibly rounded) echo. Any later
        change without a write of ours comes from somewhere else."""
        supply = self._external_supply.get(entity_id)
        if supply is None or reported is None:
            return
        if supply["seen"] is None:
            if abs(reported - supply["value"]) <= _SUPPLY_ECHO_TOLERANCE_C:
                supply["seen"] = reported
        elif abs(reported - supply["seen"]) > 0.01:
            supply["foreign"] = True
            supply["seen"] = reported

    def _record_external_write(self, entity_id: str, value: float) -> None:
        foreign = (self._external_supply.get(entity_id) or {}).get("foreign", False)
        self._external_supply[entity_id] = {"value": value, "seen": None, "foreign": foreign}

    def _supplies_external_temperature(self, entity_id: str) -> bool:
        """True only when the reading on the device demonstrably is ThermoSmart's."""
        state = self.hass.states.get(self._auto_ext_temp_map.get(entity_id) or "")
        if state is None:
            return False
        reported = to_internal_temperature_c(
            self.hass, state.state, unit=state.attributes.get("unit_of_measurement"))
        self._track_external_supply(entity_id, reported)
        supply = self._external_supply.get(entity_id)
        return (supply is not None and not supply["foreign"]
                and supply["seen"] is not None and reported is not None)

    # ── Active Control on again ──────────────────────────────────────

    async def _async_restore_released_selects(self) -> None:
        """Put back what a handover changed. Bounded; a change by the user wins."""
        for select_entity, (released, original) in list(self._released_selects.items()):
            state = self.hass.states.get(select_entity)
            if state is None or state.state in ("unavailable", "unknown"):
                continue                            # the next cycle tries again
            if state.state != released:             # already original, or changed by the user
                self._released_selects.pop(select_entity, None)
                self._restore_attempts.pop(select_entity, None)
                continue
            attempts = self._restore_attempts.get(select_entity, 0)
            if attempts >= HANDOVER_MAX_ATTEMPTS:
                continue
            self._restore_attempts[select_entity] = attempts + 1
            try:
                await async_device_command(
                    self, "select", "select_option",
                    {"entity_id": select_entity, "option": original})
            except Exception as err:
                _LOGGER.warning("ThermoSmart '%s': %s could not be set back to '%s': %s",
                                self.zone_name, select_entity, original, err)

    # ── Restart and reload ───────────────────────────────────────────

    def handover_persist(self) -> dict[str, Any]:
        """What a later session needs to finish or undo a handover (stored with the switch)."""
        h = self._handover or {}
        return {
            "version": 1,
            "open": h.get("status") == "pending",
            "resumes": h.get("resumes", 0),
            "commanded": dict(self._last_commanded_setpoints),
            "released": {k: list(v) for k, v in self._released_selects.items()},
            "supply": {k: dict(v) for k, v in self._external_supply.items()},
            "owned": dict(self._temp_source_owned),
        }

    def handover_restore(self, data: Any) -> None:
        """Take over a previous session's handover state. Malformed parts are ignored."""
        if not isinstance(data, dict) or data.get("version") != 1:
            return

        def part(key: str) -> dict:
            value = data.get(key)
            return {k: v for k, v in value.items() if isinstance(k, str)} \
                if isinstance(value, dict) else {}

        for entity, value in part("commanded").items():
            number = finite_float(value)
            if number is not None:
                self._last_commanded_setpoints.setdefault(entity, number)
        for entity, value in part("released").items():
            if isinstance(value, (list, tuple)) and len(value) == 2 \
                    and all(isinstance(v, str) for v in value):
                self._released_selects.setdefault(entity, (value[0], value[1]))
        for entity, value in part("supply").items():
            if not isinstance(value, dict):
                continue
            written, seen = finite_float(value.get("value")), finite_float(value.get("seen"))
            if written is not None:
                self._external_supply.setdefault(entity, {
                    "value": written, "seen": seen, "foreign": value.get("foreign") is not False})
        if self._active_control:
            return
        for entity, value in part("owned").items():
            if isinstance(value, str):
                self._temp_source_owned.setdefault(entity, value)
        resumes = data.get("resumes")
        resumes = resumes if isinstance(resumes, int) and not isinstance(resumes, bool) else 0
        if data.get("open") is True and self._handover is None and resumes < HANDOVER_MAX_RESUMES:
            _LOGGER.info("ThermoSmart '%s': resuming an interrupted handover", self.zone_name)
            self._begin_handover(resumes + 1)
            self._request_event_refresh()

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
        open_aspects = set(h["unresolved"])
        if open_aspects & {VALVE_UNSUPPORTED, VALVE_FAILED, VALVE_UNCONFIRMED}:
            reasons.append("- A valve controlled directly by ThermoSmart keeps its last opening. "
                           "Return it to its own control.")
        if open_aspects & {EXTERNAL_UNSUPPORTED, EXTERNAL_UNCLEAR}:
            reasons.append("- A thermostat may still use an external room temperature that "
                           "ThermoSmart no longer updates. Set its temperature sensor to internal "
                           "unless something else supplies it.")
        if open_aspects & {SOURCE_FAILED, SOURCE_UNCONFIRMED}:
            reasons.append("- A thermostat's temperature source was not confirmed to be internal again.")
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
