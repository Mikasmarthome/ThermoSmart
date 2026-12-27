"""Safe fallback when the room temperature supplied to a TRV stops being trustworthy.

A TRV that regulates on an externally supplied temperature keeps using the last value it was given
if the supply stops. When the room sensor behind that value is unavailable or invalid the device can
keep heating a room that is already warm. Devices differ in how long they hold such a value and most
do not document it, so no device timeout is assumed here.

What ThermoSmart does, and only when all of it applies:

  * Active Control is on and the zone is not in summer mode;
  * the device offers a documented source selection (see temperature_source.py) and its profile
    allows ThermoSmart to use it;
  * the device regulates on the external source AND that source is ThermoSmart's: either ThermoSmart
    selected it, or ThermoSmart demonstrably is the only supplier of the value (the device echoed our
    value and no other writer was seen). A source another integration or the user supplies is never
    touched;
  * the room reference has been unusable for ``SENSOR_OUTAGE_CONFIRM_SECONDS``: no independent room
    sensor gives a usable value (unavailable, unknown, invalid or rejected). How long a valid value
    has stayed unchanged plays no part.

Then the device is returned to its own sensor. Nothing is invented: no temperature is written, no
setpoint is lowered, no stale value is refreshed and nothing is calibrated against it.

The supplied source is taken again only after the reference has been usable without interruption for
``SENSOR_OUTAGE_RECOVERY_SECONDS`` and the device stayed on its own sensor for the minimum dwell. A
current value is written first, then the source is selected. Repeated fallbacks lengthen the hold, and
commands are bounded per episode, so a flaky sensor cannot make the device oscillate.

A successful service call proves nothing about the device: success is only a source that reads back as
selected. Anything else stays visible in ``recommendation["sensor_outage"]`` (diagnostics).
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

from homeassistant.const import UnitOfTemperature
from homeassistant.util.unit_conversion import TemperatureConverter

from .const import (
    EXTERNAL_TEMP_CHANGE_C,
    SENSOR_OUTAGE_CONFIRM_SECONDS,
    SENSOR_OUTAGE_FLAP_COUNT,
    SENSOR_OUTAGE_FLAP_RECOVERY_SECONDS,
    SENSOR_OUTAGE_FLAP_WINDOW_SECONDS,
    SENSOR_OUTAGE_MAX_ATTEMPTS,
    SENSOR_OUTAGE_MIN_DWELL_SECONDS,
    SENSOR_OUTAGE_RECOVERY_SECONDS,
    SENSOR_OUTAGE_RETRY_SECONDS,
)
from .device_commands import async_device_command, is_command_running, is_dispatch_revoked
from .temperature_source import read_source
from .temperature_units import finite_float, to_internal_temperature_c

_LOGGER = logging.getLogger(__name__)

# Per-device diagnostic states (privacy: no entity ids in the zone-level summary).
STATE_NORMAL = "normal"
STATE_DEGRADED = "degraded"                    # reference unusable, confirmation window running
STATE_FALLBACK = "fallback_active"             # device is on its own sensor because of the outage
STATE_RECOVERING = "recovering"                # reference is back, validation running
STATE_FALLBACK_FAILED = "fallback_failed"      # the device would not leave the external source
STATE_RESTORE_FAILED = "restore_failed"        # the device stays on its own sensor
STATE_UNSUPPORTED = "unsupported"              # no documented source selection / profile forbids it
STATE_NOT_AUTHORIZED = "not_authorized"        # the source is not ThermoSmart's: left alone
STATE_DEVICE_FALLBACK = "device_fallback"      # the device itself reports it fell back
STATE_SOURCE_UNKNOWN = "source_unknown"        # reachable, but the device names no source
STATE_OBSERVATION = "observation"              # Active Control off: devices belong to the user
STATE_SUMMER = "summer"
STATE_NOT_APPLICABLE = "not_applicable"

_RANK = (STATE_FALLBACK_FAILED, STATE_RESTORE_FAILED, STATE_FALLBACK, STATE_DEGRADED,
         STATE_RECOVERING, STATE_SOURCE_UNKNOWN, STATE_NOT_AUTHORIZED, STATE_UNSUPPORTED, STATE_DEVICE_FALLBACK)


class SensorOutageMixin:
    """Sensor-outage fallback part of the zone coordinator."""

    def _init_sensor_outage(self) -> None:
        # select entity -> {"climate", "original", "phase", "since", "attempts",
        #                   "last_attempt", "restore_attempts"}; phase: entering | fallback
        self._outage: dict[str, dict[str, Any]] = {}
        self._outage_untrusted_since: datetime | None = None
        self._outage_trusted_since: datetime | None = None
        self._outage_history: list[datetime] = []

    # ── Trust in the room reference ──────────────────────────────────

    def _room_reference_trusted(self, cfg: dict, recommendation: dict) -> bool:
        """The independent room reference exists and a room sensor reported recently."""
        return bool(recommendation.get("room_reference_available")) \
            and self._room_sensors_fresh(cfg, any_sensor=True)

    # ── Cycle entry ──────────────────────────────────────────────────

    async def _async_sensor_outage(self, cfg: dict, recommendation: dict) -> None:
        """Run once per cycle after the external temperature and source management."""
        devices: dict[str, str] = {}
        status: dict[str, Any] = {"state": STATE_NORMAL, "devices": devices}
        recommendation["sensor_outage"] = status
        sensors = [s for s in cfg.get("temp_sensors", []) if s]
        source_map = getattr(self, "_auto_temp_source_map", {})
        if not sensors or not (source_map or self._outage):
            status["state"] = STATE_NOT_APPLICABLE
            return
        now = self._clock.now_utc()
        trusted = self._room_reference_trusted(cfg, recommendation)
        if trusted:
            self._outage_untrusted_since = None
            if self._outage_trusted_since is None:
                self._outage_trusted_since = now
        else:
            self._outage_trusted_since = None
            if self._outage_untrusted_since is None:
                self._outage_untrusted_since = now
        untrusted_for = (now - self._outage_untrusted_since).total_seconds() \
            if self._outage_untrusted_since is not None else 0.0
        status["reference_usable"] = trusted
        status["unusable_seconds"] = round(untrusted_for)
        status["episodes_6h"] = len(self._outage_recent(now))

        self._outage_forget_settled()
        if not self._active_control:
            status["state"] = STATE_OBSERVATION if self._outage else STATE_NORMAL
            return
        if (self._handover or {}).get("status") == "pending":
            return                                  # a handover owns the devices
        if recommendation.get("is_summer"):
            status["state"] = STATE_SUMMER if self._outage else STATE_NORMAL
            return

        confirmed = not trusted and untrusted_for >= SENSOR_OUTAGE_CONFIRM_SECONDS
        for climate_id in cfg.get("climate_entities", []):
            select = source_map.get(climate_id)
            if not select:
                continue
            if self.cycle_obsolete or is_dispatch_revoked(self):
                break
            if confirmed:
                devices[climate_id] = await self._outage_enter(climate_id, select, now)
            elif select in self._outage and trusted:
                devices[climate_id] = await self._outage_recover(
                    cfg, recommendation, climate_id, select, now)
            elif select in self._outage:
                devices[climate_id] = STATE_FALLBACK if self._outage[select]["phase"] == "fallback" \
                    else STATE_DEGRADED
            elif not trusted:
                devices[climate_id] = STATE_DEGRADED
            elif self._unknown_source_confirmed(select):
                devices[climate_id] = STATE_SOURCE_UNKNOWN
            elif self._source_attempts_exhausted(select):
                devices[climate_id] = STATE_RESTORE_FAILED
        states = set(devices.values())
        status["state"] = next((s for s in _RANK if s in states), STATE_NORMAL)
        status["devices"] = {self._trv_slot(c): s for c, s in devices.items()}

    # ── Bookkeeping ──────────────────────────────────────────────────

    def _outage_recent(self, now: datetime) -> list[datetime]:
        window = timedelta(seconds=SENSOR_OUTAGE_FLAP_WINDOW_SECONDS)
        self._outage_history = [t for t in self._outage_history if now - t < window]
        return self._outage_history

    def _outage_forget_settled(self) -> None:
        """Drop records of devices that are back on the external source (by anyone)."""
        for select, record in list(self._outage.items()):
            source = read_source(self.hass, select)
            if source is None or not source.known:
                continue
            if source.is_external or source.fallen_back:
                if record["phase"] == "fallback":   # someone put it back: nothing left to restore
                    _LOGGER.info("ThermoSmart '%s': %s is on the external source again",
                                 self.zone_name, select)
                    self._outage.pop(select, None)
            elif not source.is_own:                  # another mode: the user's choice now
                self._outage.pop(select, None)

    # ── Fallback ─────────────────────────────────────────────────────

    async def _outage_enter(self, climate_id: str, select: str, now: datetime) -> str:
        profile = self._device_profiles.get(climate_id)
        if profile is not None and not (profile.allow_external_temp_input
                                        and profile.allow_temp_source_select):
            return STATE_UNSUPPORTED
        climate = self.hass.states.get(climate_id)
        if climate is None or climate.state in ("unavailable", "unknown"):
            return STATE_DEGRADED                    # nothing to command; the next cycle tries again
        source = read_source(self.hass, select)
        if source is None:
            return STATE_UNSUPPORTED
        record = self._outage.get(select)
        if source.is_own:
            if record is not None:
                if record["phase"] == "entering":    # delayed feedback: it did switch
                    record["phase"], record["since"] = "fallback", now
                    self._outage_history.append(now)
                    _LOGGER.warning("ThermoSmart '%s': %s regulates on its own sensor: the room "
                                    "temperature is unavailable", self.zone_name, climate_id)
                return STATE_FALLBACK
            return STATE_NORMAL                      # already on its own sensor: nothing supplied
        if source.fallen_back:
            return STATE_DEVICE_FALLBACK
        if not source.is_external:
            return STATE_NORMAL if not source.known else STATE_UNSUPPORTED
        owned = self._temp_source_owned.get(select)
        if not owned and not self._supplies_external_temperature(climate_id):
            return STATE_NOT_AUTHORIZED
        if is_command_running(self, select):
            return STATE_DEGRADED
        if record is None:
            record = self._outage[select] = {
                "climate": climate_id, "original": source.external, "phase": "entering",
                "since": None, "attempts": 0, "last_attempt": None, "restore_attempts": 0}
        if record["attempts"] >= SENSOR_OUTAGE_MAX_ATTEMPTS:
            return STATE_FALLBACK_FAILED
        last = record["last_attempt"]
        if last is not None and (now - last).total_seconds() < SENSOR_OUTAGE_RETRY_SECONDS:
            return STATE_DEGRADED
        record["attempts"] += 1
        record["last_attempt"] = now
        await self._set_temp_source(select, source.own, climate_id)
        after = read_source(self.hass, select)
        if after is not None and after.is_own and not (self.cycle_obsolete or is_dispatch_revoked(self)):
            record["phase"], record["since"] = "fallback", now
            self._outage_history.append(now)
            _LOGGER.warning("ThermoSmart '%s': %s returned to its own sensor: the room temperature "
                            "is unavailable", self.zone_name, climate_id)
            return STATE_FALLBACK
        return STATE_DEGRADED                        # unconfirmed: checked and retried, bounded

    # ── Recovery ─────────────────────────────────────────────────────

    async def _outage_recover(self, cfg: dict, recommendation: dict, climate_id: str,
                              select: str, now: datetime) -> str:
        record = self._outage[select]
        source = read_source(self.hass, select)
        # Given back, but the device names no source: treated like its own sensor, with the
        # limits of _track_sources (trv_control.py).
        unnamed = source is not None and source.state == "unknown" \
            and self._unknown_source_confirmed(select)
        if record["phase"] != "fallback":
            if is_command_running(self, select) or source is None \
                    or not (source.known or unnamed):
                return STATE_RECOVERING              # the switch may still arrive: remember it
            if not source.is_own and not unnamed:
                last = record["last_attempt"]
                if last is not None                         and (now - last).total_seconds() < SENSOR_OUTAGE_MIN_DWELL_SECONDS:
                    return STATE_RECOVERING          # its report may still be on the way
                self._outage.pop(select, None)       # never left the external source
                return STATE_NORMAL
            record["phase"], record["since"] = "fallback", now    # it did switch, late
            self._outage_history.append(now)
        hold = SENSOR_OUTAGE_FLAP_RECOVERY_SECONDS \
            if len(self._outage_recent(now)) >= SENSOR_OUTAGE_FLAP_COUNT \
            else SENSOR_OUTAGE_RECOVERY_SECONDS
        since = record.get("since")
        if (self._outage_trusted_since is None
                or (now - self._outage_trusted_since).total_seconds() < hold
                or (since is not None
                    and (now - since).total_seconds() < SENSOR_OUTAGE_MIN_DWELL_SECONDS)):
            return STATE_RECOVERING
        climate = self.hass.states.get(climate_id)
        if source is None or not (source.is_own or unnamed) or climate is None \
                or climate.state in ("unavailable", "unknown") or is_command_running(self, select):
            return STATE_RECOVERING
        if unnamed and not self._source_attempt_due(select):
            return STATE_RESTORE_FAILED \
                if self._source_record(select)["attempts"] >= SENSOR_OUTAGE_MAX_ATTEMPTS \
                else STATE_RECOVERING
        if record["restore_attempts"] >= SENSOR_OUTAGE_MAX_ATTEMPTS:
            return STATE_RESTORE_FAILED
        last = record["last_attempt"]
        if last is not None and (now - last).total_seconds() < SENSOR_OUTAGE_RETRY_SECONDS:
            return STATE_RECOVERING
        record["restore_attempts"] += 1
        record["last_attempt"] = now
        if not await self._outage_write_current(recommendation, climate_id):
            return STATE_RECOVERING                  # no current value: the source stays internal
        if not self._active_control or self.cycle_obsolete or is_dispatch_revoked(self):
            return STATE_RECOVERING                  # the decision became obsolete while writing
        if unnamed:
            self._note_source_attempt(select, source.external)
        await self._set_temp_source(select, source.external, climate_id)
        after = read_source(self.hass, select)
        if after is not None and (after.is_external or after.fallen_back):
            self._outage.pop(select, None)
            self._temp_source_owned[select] = source.external
            _LOGGER.info("ThermoSmart '%s': %s uses the supplied room temperature again",
                         self.zone_name, climate_id)
            return STATE_NORMAL
        return STATE_RECOVERING

    async def _outage_write_current(self, recommendation: dict, climate_id: str) -> bool:
        """Write a current, independently measured value before the source is taken again.

        True when the write completed and the device's input reports a current value, or when the
        device has no input ThermoSmart writes. A completed service call alone proves nothing."""
        ext_entity = getattr(self, "_auto_ext_temp_map", {}).get(climate_id)
        if not ext_entity:
            return True                              # supplied by someone else (select only)
        room = finite_float(recommendation.get("fast_room_temp"))
        if room is None:
            room = finite_float(recommendation.get("current_temp"))
        state = self.hass.states.get(ext_entity)
        if room is None or state is None or state.state in ("unavailable", "unknown"):
            return False
        unit = state.attributes.get("unit_of_measurement")
        current = to_internal_temperature_c(self.hass, state.state, unit=unit)
        value = round(max(0.0, min(99.9, room)), 1)
        write = value
        if unit in (UnitOfTemperature.FAHRENHEIT, UnitOfTemperature.KELVIN):
            write = round(TemperatureConverter.convert(value, UnitOfTemperature.CELSIUS, unit), 1)
        self._record_external_write(climate_id, value, current)
        try:
            await async_device_command(
                self, "number", "set_value", {"entity_id": ext_entity, "value": write},
                kind="external_temperature")
        except Exception as err:                      # nothing is known to have arrived
            _LOGGER.debug("ThermoSmart '%s': current room temperature for %s not written: %s",
                          self.zone_name, climate_id, err)
            return False
        self._external_sent_at[climate_id] = self._clock.now_utc()
        return self._external_input_current(recommendation, climate_id)

    def _external_input_current(self, recommendation: dict, climate_id: str) -> bool:
        """Does the device's external input report the current room temperature?

        The contract for selecting the external source, on every path that does so. The report is
        what Home Assistant knows about the device (it may be optimistic); it is not proof of
        physical delivery. The tolerance is the transmission threshold of the regular supply."""
        ext_entity = getattr(self, "_auto_ext_temp_map", {}).get(climate_id)
        profile = self._device_profiles.get(climate_id)
        if not ext_entity or (profile is not None and not profile.allow_external_temp_input):
            return True                              # supplied by someone else (select only)
        room = finite_float(recommendation.get("fast_room_temp"))
        if room is None:
            room = finite_float(recommendation.get("current_temp"))
        state = self.hass.states.get(ext_entity)
        if room is None or state is None:
            return False
        reported = to_internal_temperature_c(
            self.hass, state.state, unit=state.attributes.get("unit_of_measurement"))
        return reported is not None \
            and abs(reported - max(0.0, min(99.9, room))) < EXTERNAL_TEMP_CHANGE_C - 1e-9

    # ── Persistence (stored with the Active Control switch, see handover.py) ──

    def outage_persist(self) -> dict[str, Any]:
        return {select: {"climate": r["climate"], "original": r["original"], "phase": r["phase"],
                         "since": r["since"].isoformat() if r.get("since") else None}
                for select, r in self._outage.items()}

    def outage_restore(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        for select, value in data.items():
            if not isinstance(select, str) or not isinstance(value, dict) or select in self._outage:
                continue
            climate, original = value.get("climate"), value.get("original")
            if not isinstance(climate, str) or not isinstance(original, str):
                continue
            try:
                since = datetime.fromisoformat(value["since"]) if value.get("since") else None
                if since is not None and since.tzinfo is None:
                    since = None
            except (TypeError, ValueError):
                since = None
            phase = "entering" if value.get("phase") == "entering" else "fallback"
            self._outage[select] = {
                "climate": climate, "original": original, "phase": phase, "since": since,
                "attempts": 0, "restore_attempts": 0,
                "last_attempt": self._clock.now_utc() if phase == "entering" else None}
