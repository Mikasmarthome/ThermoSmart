"""TRV control, calibration and quirk management – ThermoSmart TRVControlMixin."""
from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Mapping
from datetime import timedelta
from typing import Any

from homeassistant.components.climate import ClimateEntityFeature
from homeassistant.const import UnitOfTemperature
from homeassistant.helpers import device_registry as dr, entity_registry as er
from homeassistant.util import dt as dt_util
from homeassistant.util.unit_conversion import TemperatureConverter

from .activity import is_device_pid_switch
from .device_commands import (
    async_device_command, count_device_command, is_dispatch_revoked, is_shutting_down,
)
from .device_profiles import DeviceProfile, get_profile, SETPOINT_HVAC_FIRST
from .temperature_source import (
    SOURCE_OPTIONS, TemperatureSource, async_set_option, option_pair, read_source,
)
from .temperature_units import (
    finite_float,
    from_internal_temperature_c,
    to_internal_temperature_c,
)
from .const import (
    AUTO_QUIRK_PATTERNS,
    PROTECTED_USER_SWITCH_PATTERNS,
    AUTO_CALIBRATION_PATTERNS,
    AUTO_EXT_TEMP_PATTERNS,
    AUTO_TEMP_SOURCE_PATTERNS,
    AUTO_TEMP_SOURCE_SWITCH_PATTERNS,
    AUTO_VALVE_MODE_PATTERNS,
    AUTO_VALVE_PATTERNS,
    CALIBRATION_SETTLE_SECONDS,
    CONF_CALIBRATION_ENTITIES,
    CONF_CALIBRATION_INVERT,
    CONF_MANAGE_TEMP_SOURCE,
    CONF_QUIRK_ENTITIES,
    CONF_WINDOW_OPEN_TEMP,
    EXTERNAL_TEMP_CHANGE_C,
    EXTERNAL_TEMP_RETRY_SECONDS,
    SENSOR_OUTAGE_CONFIRM_SECONDS,
    SENSOR_OUTAGE_FLAP_RECOVERY_SECONDS,
    SENSOR_OUTAGE_MAX_ATTEMPTS,
    SENSOR_OUTAGE_RETRY_SECONDS,
    SETPOINT_TOLERANCE_C,
    WINDOW_OPEN_SETPOINT,
    TPI_VALVE_BUMP_PCT,
    TPI_VALVE_BUMP_DELAY,
)

_LOGGER = logging.getLogger(__name__)

# Documented direct-valve mode selects: (automatic, manual valve control).
VALVE_MODE_OPTIONS = (("2", "1"),)                 # Eurotronic SPZB0001 ``trv_mode``


# A report this close to the setpoint sent can be the rounding of the device (whole degrees) or
# of Home Assistant (whole degrees Fahrenheit).
_ROUNDING_C = 1.0


# ── Dispatch statistics (privacy-safe, no entity IDs) ────────────────────────

class _DispatchStats:
    """Accumulates per-entity dispatch results without exposing entity IDs.

    ``targets_total`` counts devices where a NEW service call was attempted this
    cycle (succeeded + failed). A device already holding the requested
    setpoint within tolerance is a distinct, authoritative category — recorded
    via ``record_held()`` into ``targets_held`` (NOT ``targets_total``), so it is
    never mistaken for a new successful write nor for "not attempted". Devices
    excluded before the write decision (inactive profile, unsupported, no state)
    are counted in ``targets_excluded`` with privacy-safe enum reasons only.
    ``considered`` = devices that reached the write decision = held + attempted.
    """
    __slots__ = ("targets_total", "targets_succeeded", "targets_failed",
                 "failure_reasons", "effective_setpoints",
                 "effective_setpoints_by_entity", "failed_entity_ids",
                 "targets_held", "targets_excluded", "excluded_reasons")

    def __init__(self) -> None:
        self.targets_total: int = 0
        self.targets_succeeded: int = 0
        self.targets_failed: int = 0
        self.failure_reasons: list = []
        self.effective_setpoints: list = []  # actual per-device °C values written (successes only)
        # entity_id → effective °C written (successes only).
        self.effective_setpoints_by_entity: dict = {}
        # entity_id per failed dispatch attempt (may repeat within one cycle across
        # dispatch paths) — feeds the coordinator's per-entity consecutive-failure
        # counter (Device Compatibility). Not privacy-sensitive: consumed only
        # in-process by the coordinator, never itself exported or stored.
        self.failed_entity_ids: list = []
        # Devices already holding the requested setpoint within tolerance
        # (no new service call issued). Tracked separately from writes.
        self.targets_held: int = 0
        # Devices excluded before the write decision, with privacy-safe enum
        # reasons only (no entity ids): "profile_inactive"|"unsupported"|"no_state".
        self.targets_excluded: int = 0
        self.excluded_reasons: list = []

    def record(self, exc=None, *, effective_c=None, entity_id: str | None = None) -> None:
        """Record one dispatch attempt; pass exc to mark it as failed.

        effective_c: actual setpoint °C that was written (for success, ignored on failure).
        entity_id: entity whose setpoint was written; populates
        effective_setpoints_by_entity on success, failed_entity_ids on failure.
        """
        self.targets_total += 1
        if exc is not None:
            self.targets_failed += 1
            self.failure_reasons.append(_normalize_dispatch_error(exc))
            if entity_id is not None:
                self.failed_entity_ids.append(entity_id)
        else:
            self.targets_succeeded += 1
            if effective_c is not None:
                self.effective_setpoints.append(float(effective_c))
                if entity_id is not None:
                    self.effective_setpoints_by_entity[entity_id] = float(effective_c)

    def record_held(self) -> None:
        """Record a device already holding the requested setpoint within tolerance.

        No new service call is issued: this is NOT a write and NOT counted in
        targets_total/targets_succeeded.
        """
        self.targets_held += 1

    def record_excluded(self, reason: str) -> None:
        """Record a device excluded before the write decision (privacy-safe reason)."""
        self.targets_excluded += 1
        self.excluded_reasons.append(reason)

    def record_gather(self, results) -> None:
        """Process the list of results from asyncio.gather(return_exceptions=True).

        For per-entity effective setpoint tracking, use record() directly with effective_c.
        """
        for r in results:
            if isinstance(r, BaseException):
                self.targets_failed += 1
                self.failure_reasons.append(_normalize_dispatch_error(r))
            else:
                self.targets_succeeded += 1
        self.targets_total += len(results)

    def merge(self, other: "_DispatchStats") -> "_DispatchStats":
        merged = _DispatchStats()
        merged.targets_total = self.targets_total + other.targets_total
        merged.targets_succeeded = self.targets_succeeded + other.targets_succeeded
        merged.targets_failed = self.targets_failed + other.targets_failed
        merged.failure_reasons = self.failure_reasons + other.failure_reasons
        merged.effective_setpoints = self.effective_setpoints + other.effective_setpoints
        merged.effective_setpoints_by_entity = {
            **self.effective_setpoints_by_entity, **other.effective_setpoints_by_entity}
        merged.failed_entity_ids = self.failed_entity_ids + other.failed_entity_ids
        merged.targets_held = self.targets_held + other.targets_held
        merged.targets_excluded = self.targets_excluded + other.targets_excluded
        merged.excluded_reasons = self.excluded_reasons + other.excluded_reasons
        return merged

    @property
    def considered(self) -> int:
        """Devices that reached the write decision (held + write-attempted)."""
        return self.targets_total + self.targets_held

    @property
    def status(self) -> str:
        if self.targets_total == 0:
            # No new service call attempted. Distinguish a device already holding
            # the requested control state (already_satisfied) from a path that
            # produced no actionable target at all (not_attempted).
            if self.targets_held > 0:
                return "already_satisfied"
            return "not_attempted"
        if self.targets_failed == 0:
            return "fully_succeeded"
        if self.targets_succeeded == 0:
            return "failed"
        return "partially_succeeded"


def _normalize_dispatch_error(exc: BaseException) -> str:
    """Return a privacy-safe dispatch error label (no entity IDs, no service payloads)."""
    try:
        from homeassistant.exceptions import (
            ServiceNotFound, ServiceValidationError, HomeAssistantError)
        if isinstance(exc, ServiceNotFound):
            return "service_not_found"
        if isinstance(exc, ServiceValidationError):
            return "service_validation_error"
        if isinstance(exc, HomeAssistantError):
            return "ha_service_error"
    except ImportError:
        pass
    return type(exc).__name__


def _entity_text(entry: Any) -> str:
    """Everything an entity is recognised by: entity id, translation key and name."""
    parts = (entry.entity_id, getattr(entry, "translation_key", None),
             getattr(entry, "original_name", None))
    return " ".join(p for p in parts if isinstance(p, str)).lower().replace(" ", "_")


def _number_range(attributes: Mapping) -> tuple[float, float, float] | None:
    """(min, max, step) of a number entity; None without a usable range."""
    low, high = finite_float(attributes.get("min")), finite_float(attributes.get("max"))
    if low is None or high is None or high <= low:
        return None
    step = finite_float(attributes.get("step"))
    return low, high, step if step is not None and 0 < step <= high - low else 0.0


def _on_grid(value: float, low: float, high: float, step: float) -> float:
    """Nearest value the entity accepts."""
    value = max(low, min(high, value))
    if step > 0:
        value = low + math.floor((value - low) / step + 0.5) * step
        if value > high + 1e-9:
            value -= step
    return round(value, 3)


class TRVControlMixin:
    """TRV-Steuerung, automatische Kalibrierung, Quirk-Management und Geräteerkennung."""

    # ── Geräteerkennung ──────────────────────────────────────────────

    async def async_detect_device_entities(self) -> None:
        """Erkennt Quirk-Switches und Kalibrierungs-Entities via Device Registry."""
        cfg = self.zone_cfg
        climate_entities = cfg.get("climate_entities", [])
        if not climate_entities:
            return

        ent_reg = er.async_get(self.hass)

        device_to_climate: dict[str, str] = {}
        for entity_id in climate_entities:
            entry = ent_reg.async_get(entity_id)
            if entry and entry.device_id:
                device_to_climate[entry.device_id] = entity_id

        if not device_to_climate:
            return

        # ── Device profile detection ──────────────────────────────────────────
        dev_reg = dr.async_get(self.hass)
        profile_map: dict[str, DeviceProfile] = {}
        for device_id, climate_id in device_to_climate.items():
            dev_entry = dev_reg.async_get(device_id)
            manufacturer = dev_entry.manufacturer if dev_entry else None
            # Newer integrations put a description into ``model`` and the type into ``model_id``.
            model = " ".join(
                m for m in (getattr(dev_entry, "model", None), getattr(dev_entry, "model_id", None))
                if isinstance(m, str)) or None
            profile = get_profile(model, manufacturer)
            profile_map[climate_id] = profile
            _LOGGER.debug(
                "ThermoSmart '%s': device profile → %s (entity=%s, manufacturer=%r, model=%r)",
                self.zone_name, profile.identifier, climate_id, manufacturer, model,
            )

        quirks: list[str] = []
        cal_map: dict[str, str] = {}

        for device_id, climate_id in device_to_climate.items():
            for entry in er.async_entries_for_device(ent_reg, device_id):
                domain = entry.entity_id.split(".")[0]

                if domain == "switch" and not self._is_protected_user_switch(entry.entity_id):
                    for pattern in AUTO_QUIRK_PATTERNS:
                        if pattern in entry.entity_id:
                            quirks.append(entry.entity_id)
                            break

                elif domain == "number":
                    if any(p in entry.entity_id for p in AUTO_CALIBRATION_PATTERNS):
                        cal_map[climate_id] = entry.entity_id

        manual_quirks = set(cfg.get(CONF_QUIRK_ENTITIES, []))
        new_quirks = [e for e in quirks if e not in manual_quirks]
        if new_quirks:
            _LOGGER.info("ThermoSmart '%s': Quirk-Autodetect: %s", self.zone_name, new_quirks)
        if cal_map:
            _LOGGER.info("ThermoSmart '%s': calibration autodetect: %s", self.zone_name, cal_map)

        # External Temperature Input Entities (TRVZB: Raumtemp direkt ins TRV schreiben)
        ext_temp_map: dict[str, str] = {}
        for device_id, climate_id in device_to_climate.items():
            for entry in er.async_entries_for_device(ent_reg, device_id):
                if entry.entity_id.split(".")[0] != "number":
                    continue
                eid_lower = entry.entity_id.lower()
                tk = getattr(entry, "translation_key", None) or ""
                name = (getattr(entry, "original_name", None) or "").lower()
                for pattern in AUTO_EXT_TEMP_PATTERNS:
                    if pattern in eid_lower or pattern in tk.lower() or pattern in name:
                        ext_temp_map[climate_id] = entry.entity_id
                        break

        if ext_temp_map:
            _LOGGER.info(
                "ThermoSmart '%s': External-Temp-Input-Autodetect: %s",
                self.zone_name, ext_temp_map,
            )

        # Direct valve position control: position number AND documented mode select of the
        # same device, and a range the duty cycle can be scaled to.
        valve_map: dict[str, str] = {}
        valve_mode_map: dict[str, str] = {}
        temp_source_map: dict[str, str] = {}
        limit_map: dict[str, dict[str, str]] = {}
        for device_id, climate_id in device_to_climate.items():
            position = mode = source = None
            for entry in er.async_entries_for_device(ent_reg, device_id):
                domain, text = entry.entity_id.split(".")[0], _entity_text(entry)
                if domain == "number":
                    # Opening and closing limits of the valve (SONOFF TRVZB). Read for diagnostics
                    # only: they bound the valve, they are not its position and are never written.
                    for name, pattern in (("opening", "valve_opening_degree"),
                                          ("closing", "valve_closing_degree")):
                        if pattern in text and _number_range(self._capabilities(entry)) is not None:
                            limit_map.setdefault(climate_id, {})[name] = entry.entity_id
                    if any(p in text for p in AUTO_VALVE_PATTERNS) \
                            and _number_range(self._capabilities(entry)) is not None:
                        position = entry.entity_id
                elif domain == "select":
                    options = self._capabilities(entry).get("options")
                    if any(p in text for p in AUTO_VALVE_MODE_PATTERNS) \
                            and option_pair(options, VALVE_MODE_OPTIONS):
                        mode = entry.entity_id
                    elif any(p in text for p in AUTO_TEMP_SOURCE_PATTERNS) or (
                            "sensor" in text and option_pair(options, SOURCE_OPTIONS)):
                        source = entry.entity_id
                elif domain == "switch" and source is None \
                        and any(p in text for p in AUTO_TEMP_SOURCE_SWITCH_PATTERNS):
                    source = entry.entity_id
            if mode:
                valve_mode_map[climate_id] = mode
                if position and position not in ext_temp_map.values():
                    valve_map[climate_id] = position
            if source:
                temp_source_map[climate_id] = source

        if valve_map:
            _LOGGER.info(
                "ThermoSmart '%s': direct valve position available: %s",
                self.zone_name, valve_map,
            )

        if temp_source_map:
            _LOGGER.info(
                "ThermoSmart '%s': Temperature-Source-Select-Autodetect: %s",
                self.zone_name, temp_source_map,
            )

        self._device_profiles = profile_map

        self._auto_quirk_entities = quirks
        self._auto_calibration_map = cal_map
        self._auto_ext_temp_map = ext_temp_map
        self._auto_valve_map = valve_map
        self._auto_temp_source_map = temp_source_map
        self._auto_valve_mode_map = valve_mode_map
        self._auto_valve_limit_map = limit_map

    def _capabilities(self, entry) -> Mapping:
        """Static attributes of an entity: registry first, it also covers a late integration."""
        stored = getattr(entry, "capabilities", None)
        if isinstance(stored, Mapping) and stored:
            return stored
        state = self.hass.states.get(entry.entity_id)
        attributes = getattr(state, "attributes", None)
        return attributes if isinstance(attributes, Mapping) else {}

    def _direct_valve(self, climate_id: str) -> bool:
        """True while ThermoSmart may control this TRV by its valve position.

        Only while the device reports its manual mode. ThermoSmart does not enter that mode by
        itself (except to undo its own handover): a manually controlled valve keeps its opening
        when Home Assistant fails, so it is the user's choice on the device. In every other
        mode the TRV is controlled by its setpoint."""
        if not self._auto_valve_map.get(climate_id):
            return False
        mode_entity = self._auto_valve_mode_map.get(climate_id)
        if mode_entity is None:
            return True                              # detection only accepts valves with a mode
        state = self.hass.states.get(mode_entity)
        if state is not None and state.state not in ("unavailable", "unknown"):
            pair = option_pair(state.attributes.get("options"), VALVE_MODE_OPTIONS)
            manual = pair is not None and state.state == pair[1]
            (self._valve_manual.add if manual else self._valve_manual.discard)(climate_id)
        return climate_id in self._valve_manual

    # ── TRV-Offline-Tracking ─────────────────────────────────────────

    def _get_trv_state(self, entity_id: str):
        """Gibt TRV-State zurück; loggt Offline/Online-Übergänge."""
        state = self.hass.states.get(entity_id)
        if state is None or state.state in ("unavailable", "unknown"):
            if entity_id not in self._trv_offline:
                self._trv_offline.add(entity_id)
                _LOGGER.warning(
                    "ThermoSmart '%s': TRV %s unreachable – control paused",
                    self.zone_name, entity_id,
                )
            return None
        if entity_id in self._trv_offline:
            self._trv_offline.discard(entity_id)
            _LOGGER.info(
                "ThermoSmart '%s': TRV %s reachable again",
                self.zone_name, entity_id,
            )
        return state

    def _supports_single_setpoint(self, entity_id: str, state) -> bool:
        """Return False only when a climate entity EXPLICITLY declares
        TARGET_TEMPERATURE_RANGE support and NOT single TARGET_TEMPERATURE —
        a genuine dual-setpoint / HEAT_COOL-only device.

        ThermoSmart only ever calls ``climate.set_temperature`` with a single
        ``temperature`` value; such an entity would reject that on every
        single cycle. Warns ONCE per entity (never a silent, repeating
        failure loop) and the caller skips dispatch for it entirely — the
        entity is never even attempted, so it cannot pollute the consecutive-
        dispatch-failure counter either. No new UI, no crash.

        A missing/zero ``supported_features`` (no positive evidence either
        way — e.g. an integration that has not populated it) is treated as
        single-setpoint-capable, matching prior behavior: this guard only
        acts on a real, positive dual-setpoint-only signal, never on absence
        of information.
        """
        supported = state.attributes.get("supported_features", 0) or 0
        if supported & ClimateEntityFeature.TARGET_TEMPERATURE:
            return True
        if not (supported & ClimateEntityFeature.TARGET_TEMPERATURE_RANGE):
            return True
        if entity_id not in self._dual_setpoint_warned:
            self._dual_setpoint_warned.add(entity_id)
            _LOGGER.warning(
                "ThermoSmart '%s': %s has no single setpoint attribute "
                "(only TARGET_TEMPERATURE_RANGE / HEAT_COOL) – ThermoSmart cannot "
                "control this TRV directly and skips it.",
                self.zone_name, entity_id,
            )
        return False

    # ── Watchdog ─────────────────────────────────────────────────────

    # HVAC-Modi die ThermoSmart niemals beim TRV haben möchte:
    # - "auto"      → TRV nutzt eigenen internen Zeitplan, ignoriert externe Setpoints
    # - "heat_cool" → Automatisches Heizen/Kühlen ohne externe Kontrolle
    # - "cool"      → Kühlmodus, nicht gewünscht für Heizzonen
    # - "off"       → Watchdog setzt zurück auf heat
    _UNWANTED_MODES = {"auto", "heat_cool", "cool", "dry", "fan_only", "off"}

    @staticmethod
    def _regulating_mode(profile: DeviceProfile | None, hvac_modes) -> str:
        """HVAC mode in which the device regulates on the setpoint it is given."""
        if profile is not None and profile.normal_mode_is_auto and "auto" in (hvac_modes or ()):
            return "auto"
        return (profile.hvac_mode_before_write if profile is not None else None) or "heat"

    async def _watchdog_hvac(self, cfg: dict, recommendation: dict) -> None:
        """TRVs in unerwünschten Modi auf 'heat' zurücksetzen.

        Fängt alle Modi die ThermoSmart's Steuerung untergraben würden:
        - 'off':       TRV heizt gar nicht mehr
        - 'auto':      TRV nutzt eigenen internen Zeitplan (TRVZB-Hauptproblem!)
                       Im Auto-Mode ignoriert der TRVZB externe set_temperature-Befehle
                       vollständig und folgt nur noch seinem eigenen Wochenprogramm.
        - 'heat_cool': Automatischer Modus ohne externe Kontrolle
        - andere:      Kühlen, Fan etc.

        Sonderfall no-off-Mode: TRVs ohne 'heat'-Unterstützung werden übersprungen.
        """
        if recommendation.get("window_open"):
            return
        if recommendation.get("forecast_suppression", 0) >= 100:
            return

        pending: list = []  # (entity_id, coro)
        settle_seconds = 0.0
        for entity_id in cfg.get("climate_entities", []):
            state = self._get_trv_state(entity_id)
            if state is None:
                continue

            _profile = self._device_profiles.get(entity_id)
            if _profile is not None and not _profile.hvac_watchdog:
                _LOGGER.debug(
                    "ThermoSmart '%s': Watchdog skipped for %s – profile '%s' has hvac_watchdog=False",
                    self.zone_name, entity_id, _profile.identifier,
                )
                continue

            hvac_modes = state.attributes.get("hvac_modes", [])
            wanted = self._regulating_mode(_profile, hvac_modes)
            if state.state == wanted or (
                    state.state not in self._UNWANTED_MODES and wanted == "heat"):
                continue  # TRV regelt auf den Setpoint – alles gut

            if wanted not in hvac_modes:
                _LOGGER.debug(
                    "ThermoSmart '%s': %s has no '%s' mode – watchdog skipped",
                    self.zone_name, entity_id, wanted,
                )
                continue

            _LOGGER.info(
                "ThermoSmart Watchdog '%s': %s is in mode '%s' → forcing '%s'",
                self.zone_name, entity_id, state.state, wanted,
            )
            if is_dispatch_revoked(self):
                break
            pending.append((entity_id, async_device_command(
                self, "climate", "set_hvac_mode",
                {"entity_id": entity_id, "hvac_mode": wanted},
                kind="watchdog",
            )))
            if _profile is not None and _profile.setpoint_method == SETPOINT_HVAC_FIRST:
                settle_seconds = max(settle_seconds, _profile.setpoint_delay_seconds)
        if not pending:
            return
        results = await asyncio.gather(*[coro for _, coro in pending], return_exceptions=True)
        for (entity_id, _), result in zip(pending, results):
            if isinstance(result, BaseException):  # the next cycle tries again
                _LOGGER.warning(
                    "ThermoSmart '%s': watchdog mode command failed for %s: %s",
                    self.zone_name, entity_id, result,
                )
        # The mode may already be reported when the setpoint is written; the pause such a
        # device needs between both commands then has to happen here.
        if settle_seconds > 0.0:
            await asyncio.sleep(settle_seconds)

    # ── Kalibrierung ─────────────────────────────────────────────────

    async def _async_calibrate_trvs(self, cfg: dict, recommendation: dict) -> None:
        """Lokale TRV-Kalibrierung: Offset zwischen Raumsensor und TRV-Sensor.

        EMA-geglättet (α=0.25), Schreiben nur bei Änderung > 0.5°C.
        Überspringt wenn Heizkörper gerade heizt (Sensor verfälscht durch Radiatorkontakt).
        """
        room_temp = finite_float(recommendation.get("current_temp"))
        if room_temp is None:
            return

        # Defect 1: calibration needs a valid INDEPENDENT room-temperature
        # reference. When no external sensor is available, current_temp is the TRV's
        # own current_temperature fallback (see _compute_recommendation); calibrating a
        # TRV against its own sensor is circular, so skip. room_reference_available is
        # False in that case (and when the key is absent, e.g. summer/other paths, we
        # also skip conservatively rather than risk a fallback calibration).
        if not recommendation.get("room_reference_available"):
            _LOGGER.debug(
                "ThermoSmart '%s': calibration skipped – no independent room-temperature "
                "reference (TRV fallback in use)", self.zone_name,
            )
            return
        # The room sensors exist but none is currently usable for a device (see sensor_outage).
        if self._room_reference_unusable(recommendation):
            _LOGGER.debug(
                "ThermoSmart '%s': calibration skipped – no usable room sensor reading",
                self.zone_name,
            )
            return

        if self.maintenance_affects_room():
            return                                   # the thermostat is still warm from the run

        climate_entities = cfg.get("climate_entities", [])
        manual_cal = cfg.get(CONF_CALIBRATION_ENTITIES, [])

        if not self._auto_calibration_map and not manual_cal:
            return

        for i, climate_id in enumerate(climate_entities):
            cal_entity = self._auto_calibration_map.get(climate_id)
            if not cal_entity:
                cal_entity = manual_cal[i] if i < len(manual_cal) else None
            if not cal_entity:
                continue

            _cal_profile = self._device_profiles.get(climate_id)
            if _cal_profile is not None and not _cal_profile.calibration_sync:
                _LOGGER.debug(
                    "ThermoSmart '%s': calibration skipped for %s – profile '%s' has calibration_sync=False",
                    self.zone_name, climate_id, _cal_profile.identifier,
                )
                continue

            # Never calibrate against a temperature ThermoSmart may have supplied itself: with an
            # external source selected (also after a fallback, which ends by itself) the reported
            # temperature is, or can any moment become, the supplied one. With an unreadable or
            # unknown source that holds as soon as ThermoSmart has supplied a value.
            _source = read_source(self.hass, self._auto_temp_source_map.get(climate_id))
            if (_source.is_external or _source.fallen_back) if _source and _source.known \
                    else climate_id in self._external_supply:
                _LOGGER.debug(
                    "ThermoSmart '%s': skipping calibration for %s – external temperature source",
                    self.zone_name, climate_id,
                )
                continue

            trv_state = self._get_trv_state(climate_id)
            trv_temp: float | None = None
            if trv_state:
                # climate.current_temperature carries no unit attribute of its
                # own — HA already normalizes it to the system unit.
                trv_temp = to_internal_temperature_c(
                    self.hass, trv_state.attributes.get("current_temperature"))

            if trv_temp is None:
                continue

            if trv_temp - room_temp > 3.0:
                _LOGGER.debug(
                    "ThermoSmart '%s': calibration %s skipped – TRV %.1f°C > room %.1f°C",
                    self.zone_name, cal_entity, trv_temp, room_temp,
                )
                continue

            raw_offset = room_temp - trv_temp

            # Inversion priority:
            #   1. Key present in cfg → user made an explicit choice; use it as-is.
            #      (key present + False means user consciously disabled inversion)
            #   2. Key absent (old ConfigEntry pre-dating the field) → use profile default.
            #      This is safe: old entries without the key never had user-configured
            #      inversion, so applying the profile default cannot reverse a user setting.
            _invert = (
                cfg[CONF_CALIBRATION_INVERT]
                if CONF_CALIBRATION_INVERT in cfg
                else (_cal_profile.calibration_inverted if _cal_profile is not None else False)
            )
            if _invert:
                raw_offset = -raw_offset

            _plaus_limit = (
                _cal_profile.calibration_plausibility_limit
                if _cal_profile is not None else 7.0
            )
            if abs(raw_offset) > _plaus_limit:
                _LOGGER.warning(
                    "ThermoSmart '%s': calibration offset %.1f°C for %s implausible – skipped",
                    self.zone_name, raw_offset, cal_entity,
                )
                continue

            # Defect 2: do not calibrate when the existing calibration value cannot
            # be reliably read. The change-threshold below compares against this value,
            # so a guessed 0.0 (the previous behaviour on an unreadable state) could
            # write a wrong offset over an unknown real one. Skip instead. A legitimate
            # numeric value — including 0 / 0.0 — is readable and still proceeds.
            cal_state = self.hass.states.get(cal_entity)
            if cal_state is None or cal_state.state in ("unavailable", "unknown", "None"):
                _LOGGER.debug(
                    "ThermoSmart '%s': calibration skipped for %s – current value "
                    "unavailable/unknown", self.zone_name, cal_entity,
                )
                continue
            try:
                current_cal = finite_float(cal_state.state)
                if current_cal is None:
                    raise ValueError("non-finite calibration value")
            except (TypeError, ValueError):
                _LOGGER.debug(
                    "ThermoSmart '%s': calibration skipped for %s – current value "
                    "'%s' not numeric", self.zone_name, cal_entity, cal_state.state,
                )
                continue

            # Where the reading already contains the offset, the remaining difference is added
            # to the current offset. Everywhere else the long-standing absolute offset stays:
            # adding up on a device that reports its raw temperature would run away.
            if _cal_profile is not None and _cal_profile.calibration_in_reading:
                relative = self._calibration_is_relative(
                    cal_entity, current_cal, trv_temp - room_temp, -1.0 if _invert else 1.0)
                if relative is None:
                    continue                     # the last change has not settled yet
                if relative:
                    raw_offset += current_cal

            prev = finite_float(self._calibration_offsets.get(cal_entity))
            if prev is None:
                prev = raw_offset  # never carry a corrupt retained offset forward
            smoothed = round(0.25 * raw_offset + 0.75 * prev, 1)
            self._calibration_offsets[cal_entity] = smoothed

            clamped = max(-5.0, min(5.0, smoothed))
            _range = _number_range(cal_state.attributes)
            if _range is not None:
                clamped = _on_grid(clamped, *_range)
            if abs(clamped - current_cal) < 0.5 - 1e-9:
                continue
            _LOGGER.info(
                "ThermoSmart '%s': TRV calibration %s → %.1f°C (room=%.1f°C, TRV=%.1f°C)",
                self.zone_name, cal_entity, clamped, room_temp, trv_temp,
            )
            if is_dispatch_revoked(self):
                return
            try:
                await async_device_command(
                    self, "number", "set_value", {"entity_id": cal_entity, "value": clamped},
                    kind="calibration")
            except Exception as err:             # A failing write is seen, the next cycle retries
                _LOGGER.warning(
                    "ThermoSmart '%s': calibration of %s was not accepted: %s",
                    self.zone_name, cal_entity, err)

    def _calibration_is_relative(self, cal_entity: str, offset: float, difference: float,
                                 sign: float) -> bool | None:
        """Does the reported temperature contain the offset? None: wait, a change is settling.

        The profile says so. The device's own reaction decides: after an offset change the
        difference between device and room has to follow. If it does not, the profile is wrong
        for this device and the absolute offset is used from then on."""
        check = self._calibration_check.get(cal_entity)
        if check is None:
            check = self._calibration_check[cal_entity] = {
                "offset": offset, "difference": difference, "since": None, "relative": True}
        now = self._clock.now_utc()
        if abs(offset - check["offset"]) > 0.05:     # changed, by whomever
            check["change"], check["offset"], check["since"] = offset - check["offset"], offset, now
        if check["since"] is not None:
            if (now - check["since"]).total_seconds() < CALIBRATION_SETTLE_SECONDS:
                return None
            check["since"] = None
            moved = (difference - check["difference"]) * sign
            if abs(check["change"]) >= 0.5 and moved / check["change"] < 0.3:
                _LOGGER.info("ThermoSmart '%s': %s does not change the reported temperature",
                             self.zone_name, cal_entity)
                check["relative"] = False
            self._calibration_offsets.pop(cal_entity, None)
        check["difference"] = difference
        return check["relative"]

    # ── Command counters (diagnostics only) ──────────────────────────

    def note_device_command(self, kind: str, entity_id: str) -> None:
        """Count one sent command per thermostat and day. Never affects the command itself."""
        if self._learning_shadow is None:
            return
        try:
            self._learning_shadow.record_device_command_safe(self._trv_slot(entity_id), kind)
        except Exception:
            pass

    def device_pid_status(self) -> dict[str, str]:
        """Is the thermostat's own PID control on? ``{"trv_1": "on" | "off" | "unknown"}``.

        For the diagnostics only, read when they are made: ThermoSmart neither switches nor
        considers it. A thermostat without such a switch is ``unknown``."""
        registry = er.async_get(self.hass)
        result = {}
        for index, climate_id in enumerate(self.zone_cfg.get("climate_entities", []), 1):
            climate = registry.async_get(climate_id) if climate_id else None
            status = "unknown"
            if climate is not None and climate.device_id:
                for entry in er.async_entries_for_device(registry, climate.device_id):
                    state = self.hass.states.get(entry.entity_id) if is_device_pid_switch(entry) else None
                    if state is not None and state.state in ("on", "off"):
                        status = state.state
                        break
            result[f"trv_{index}"] = status
        return result

    def _trv_slot(self, entity_id: str) -> str:
        """``trv_<position in the zone's configuration>``: stored and exported instead of an entity id."""
        cfg = self.zone_cfg
        climates = cfg.get("climate_entities", [])
        climate_id = entity_id if entity_id in climates else None
        if climate_id is None:
            for mapping in (self._auto_ext_temp_map, self._auto_temp_source_map, self._auto_valve_map,
                            self._auto_valve_mode_map, self._auto_calibration_map):
                climate_id = climate_id or next(
                    (c for c, e in mapping.items() if e == entity_id), None)
        manual = cfg.get(CONF_CALIBRATION_ENTITIES, [])
        if climate_id is None and entity_id in manual[:len(climates)]:
            climate_id = climates[manual.index(entity_id)]
        if climate_id is None and len(climates) == 1:
            climate_id = climates[0]
        if climate_id is None:                       # a switch of the same device
            registry = er.async_get(self.hass)
            entry = registry.async_get(entity_id)
            device = entry.device_id if entry else None
            climate_id = next((c for c in climates if device and (e := registry.async_get(c))
                               and e.device_id == device), None)
        return f"trv_{climates.index(climate_id) + 1}" if climate_id in climates else "unassigned"

    # ── Quirks ───────────────────────────────────────────────────────

    @staticmethod
    def _is_protected_user_switch(entity_id: str) -> bool:
        """The thermostat's child lock and frost protection belong to the user, never to ThermoSmart."""
        return any(p in entity_id for p in PROTECTED_USER_SWITCH_PATTERNS)

    async def _async_apply_quirks(self, cfg: dict) -> None:
        """Switch off the thermostat's own window detection and schedule, which compete with ThermoSmart.

        They are not switched back on. Child lock and frost protection are never touched.
        """
        manual = cfg.get(CONF_QUIRK_ENTITIES, [])
        quirk_entities = [e for e in dict.fromkeys(manual + self._auto_quirk_entities)
                          if not self._is_protected_user_switch(e)]
        if not quirk_entities or is_dispatch_revoked(self):
            return
        tasks = []
        for entity_id in quirk_entities:
            state = self.hass.states.get(entity_id)
            if state is None or state.state in ("unavailable", "unknown"):
                continue
            if state.state == "on":
                _LOGGER.info(
                    "ThermoSmart '%s': disabling quirk %s (was 'on')",
                    self.zone_name, entity_id,
                )
                count_device_command(self, "device_setting", entity_id)
                tasks.append(self.hass.services.async_call(
                    "switch", "turn_off", {"entity_id": entity_id}, blocking=False,
                ))
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    _LOGGER.debug(
                        "ThermoSmart '%s': disabling the device quirk failed: %s",
                        self.zone_name, result,
                    )

    # ── Hilfsroutinen ────────────────────────────────────────────────

    @staticmethod
    def _round_to_step(value: float, step: float) -> float:
        """Round value to the nearest multiple of step (round half up)."""
        return round(math.floor(value / step + 0.5) * step, 2)

    def _snap_to_device_step(self, entity_id: str, state, value: float) -> float:
        """Snap value to the TRV's target_temp_step if the attribute is present.

        Known documented limitation : unlike
        min_temp/max_temp/current_temperature/temperature, HA's climate
        platform does NOT normalize target_temp_step to the system unit —
        it is exposed exactly as the entity itself reports it. A step is an
        INTERVAL, not an absolute reading, so it cannot be corrected with
        to_internal_temperature_c() (a point conversion; Fahrenheit-to-Celsius
        includes a +32 offset that must never apply to a delta). Converting
        it correctly would need HA's separate interval-conversion API. Left
        unconverted here: the practical impact is at most a slightly coarser
        or finer snap granularity on a non-Celsius-system installation with a
        device reporting a foreign-unit step — never a safety issue, since
        min/max clamping (already unit-safe above) always runs before and
        after this snap.
        """
        try:
            step = finite_float(state.attributes.get("target_temp_step", 0)) or 0.0
            if step > 0:
                snapped = self._round_to_step(value, step)
                if snapped != value:
                    _LOGGER.debug(
                        "ThermoSmart '%s': %s step-snap %.4f°C → %.2f°C (step=%.2f)",
                        self.zone_name, entity_id, value, snapped, step,
                    )
                return snapped
        except (TypeError, ValueError):
            pass
        return value

    def resolve_device_effective_setpoint(
        self, entity_id: str, state, setpoint: float, profile=None
    ) -> float:
        """Compute the effective setpoint after all per-device transforms.

        Single authority for the dispatch path and the handover of a zone.

        Transform order (matches _apply_temperature exactly — no drift possible):
          1. HA min_temp clamp
          2. Profile minimum_setpoint clamp
          3. Step-snap (target_temp_step attribute)
          4. Re-clamp min after snap (prevents snap from going below device/profile floor)
          5. HA max_temp clamp (device ceiling)
          6. Profile maximum_setpoint clamp (may be stricter than HA max)

        Args:
            entity_id: for step-snap debug logging.
            state: HA state object with .attributes dict.
            setpoint: input °C.
            profile: DeviceProfile or None.
        Returns:
            Effective °C after all per-device clamps, snap, and ceiling.
        """
        eff = setpoint
        # min_temp/max_temp are HA climate capability_attributes — already
        # normalized to the HA system unit (never the device's native unit)
        # by HA's own climate platform, so a plain unit-less conversion here
        # (falls back to hass.config.units.temperature_unit) is correct and
        # prevents a Fahrenheit-system installation from silently disabling
        # this plausibility band (e.g. 41°F would fail a raw "<= 30" check).
        dev_min = to_internal_temperature_c(self.hass, state.attributes.get("min_temp"))
        dev_max = to_internal_temperature_c(self.hass, state.attributes.get("max_temp"))
        # 1. HA min_temp clamp
        if dev_min is not None and 0 < dev_min <= 30 and dev_min > eff:
            _LOGGER.debug(
                "ThermoSmart '%s': clamped setpoint for %s from %.1f°C to %.1f°C"
                " due to device min_temp",
                self.zone_name, entity_id, eff, dev_min,
            )
            eff = dev_min
        # 2. Profile minimum_setpoint clamp
        if profile is not None and getattr(profile, "minimum_setpoint", None) is not None:
            if profile.minimum_setpoint > eff:
                _LOGGER.debug(
                    "ThermoSmart '%s': clamped setpoint for %s from %.1f°C to %.1f°C"
                    " due to profile minimum_setpoint",
                    self.zone_name, entity_id, eff, profile.minimum_setpoint,
                )
                eff = profile.minimum_setpoint
        # 3. Step-snap (target_temp_step attribute)
        eff = self._snap_to_device_step(entity_id, state, eff)
        # 4. Re-clamp min after snap (snap may have rounded down below floor)
        if dev_min is not None and 0 < dev_min <= 30 and dev_min > eff:
            eff = dev_min
        if profile is not None and getattr(profile, "minimum_setpoint", None) is not None:
            if profile.minimum_setpoint > eff:
                eff = profile.minimum_setpoint
        # 5. HA max_temp clamp (device ceiling, applied after step-snap)
        if dev_max is not None and dev_max > 0 and eff > dev_max:
            _LOGGER.debug(
                "ThermoSmart '%s': clamped setpoint for %s from %.1f°C to %.1f°C"
                " due to device max_temp",
                self.zone_name, entity_id, eff, dev_max,
            )
            eff = dev_max
        # 6. Profile maximum_setpoint clamp (may be stricter than HA max)
        if profile is not None and getattr(profile, "maximum_setpoint", None) is not None:
            if eff > profile.maximum_setpoint:
                _LOGGER.debug(
                    "ThermoSmart '%s': clamped setpoint for %s from %.1f°C to %.1f°C"
                    " due to profile maximum_setpoint",
                    self.zone_name, entity_id, eff, profile.maximum_setpoint,
                )
                eff = profile.maximum_setpoint
        return eff

    def _repetition_waits(self, entity_id: str, setpoint: float, reported: float) -> bool:
        """Was the device already sent this setpoint, and does it still report the same other one?

        It either rounds, or the command got lost; nobody can tell. So the command is repeated, but
        each time only after as long as this has been going on. A new setpoint, another report or
        any other command in between ends it."""
        unmet = self._unmet_setpoints.get(entity_id)
        if unmet is None:
            return False
        sent, answer, first, last = unmet
        if ((sent, answer) != (setpoint, reported)
                or abs(self._last_commanded_setpoints.get(entity_id, sent) - sent) > 0.01):
            del self._unmet_setpoints[entity_id]
            return False
        return (abs(reported - setpoint) < _ROUNDING_C
                and timedelta(0) <= self._clock.now_utc() - last < last - first)

    def _note_setpoint_sent(self, entity_id: str, setpoint: float, reported: float | None) -> None:
        """``reported``: what the device reported before this command."""
        self._last_written_setpoints[entity_id] = setpoint
        if reported is None:
            return
        now = self._clock.now_utc()
        unmet = self._unmet_setpoints.get(entity_id)
        first = unmet[2] if unmet is not None and unmet[:2] == (setpoint, reported) else now
        self._unmet_setpoints[entity_id] = (setpoint, reported, first, now)

    # ── Temperatur schreiben ──────────────────────────────────────────

    async def _apply_temperature(self, cfg: dict, recommendation: dict) -> "_DispatchStats":
        """TRV-Setpoints schreiben oder 5°C bei geöffnetem Fenster setzen.

        _last_written_setpoints is updated only for entities where the service call
        actually succeeded.  This prevents false manual-override detection after a
        failed dispatch, since the manual-override listener compares the TRV's
        echoed state against _last_written_setpoints.
        """
        stats = _DispatchStats()
        target = recommendation.get("adjusted_target")

        if target is None:
            if recommendation.get("window_open"):
                effective_frost = cfg.get(CONF_WINDOW_OPEN_TEMP, WINDOW_OPEN_SETPOINT)
                # Collect (entity_id, frost_temp, reported, coro) so results can be paired with entities.
                _frost_pending: list = []
                for entity_id in cfg.get("climate_entities", []):
                    state = self._get_trv_state(entity_id)
                    if state is None:
                        stats.record_excluded("no_state")
                        continue
                    if not self._supports_single_setpoint(entity_id, state):
                        stats.record_excluded("unsupported")
                        continue
                    frost_temp = cfg.get(CONF_WINDOW_OPEN_TEMP, WINDOW_OPEN_SETPOINT)
                    # min_temp is already normalized to the HA system unit by
                    # HA's climate platform — see resolve_device_effective_setpoint().
                    device_min = to_internal_temperature_c(self.hass, state.attributes.get("min_temp"))
                    if device_min is not None and 0 < device_min <= 30 and device_min > frost_temp:
                        _LOGGER.debug(
                            "ThermoSmart '%s': clamped window-open setpoint for %s"
                            " from %.1f°C to %.1f°C due to device min_temp",
                            self.zone_name, entity_id, frost_temp, device_min,
                        )
                        frost_temp = device_min
                    _wp = self._device_profiles.get(entity_id)
                    if _wp is not None and not _wp.is_active:
                        _LOGGER.debug(
                            "ThermoSmart '%s': skipping setpoint write for %s (profile is_active=False)",
                            self.zone_name, entity_id,
                        )
                        stats.record_excluded("profile_inactive")
                        continue
                    if _wp is not None and _wp.minimum_setpoint is not None and _wp.minimum_setpoint > frost_temp:
                        _LOGGER.debug(
                            "ThermoSmart '%s': clamped window-open setpoint for %s"
                            " from %.1f°C to %.1f°C due to profile minimum_setpoint",
                            self.zone_name, entity_id, frost_temp, _wp.minimum_setpoint,
                        )
                        frost_temp = _wp.minimum_setpoint
                    frost_temp = self._snap_to_device_step(entity_id, state, frost_temp)
                    # Final clamp: snap must not fall below device or profile minimum
                    if device_min is not None and 0 < device_min <= 30 and device_min > frost_temp:
                        frost_temp = device_min
                    if _wp is not None and _wp.minimum_setpoint is not None and _wp.minimum_setpoint > frost_temp:
                        frost_temp = _wp.minimum_setpoint
                    effective_frost = frost_temp  # track clamped value for sensor display
                    current_setpoint_c = to_internal_temperature_c(
                        self.hass, state.attributes.get("temperature"))
                    if (not self.maintenance_return_due(entity_id, frost_temp, current_setpoint_c)
                            and current_setpoint_c is not None
                            and (self._repetition_waits(entity_id, frost_temp, current_setpoint_c)
                                 or abs(current_setpoint_c - frost_temp) < 0.3)):
                        # Already holding the window-open/frost setpoint, or as close
                        # as it can — satisfied, no new write. M1: record the ACTUAL
                        # observed setpoint, not the requested frost value.
                        stats.record_held()
                        continue
                    _frost_pending.append((entity_id, frost_temp, current_setpoint_c, async_device_command(
                        self, "climate", "set_temperature",
                        {"entity_id": entity_id,
                         "temperature": from_internal_temperature_c(self.hass, frost_temp)},
                        kind="window_frost",
                    )))
                if _frost_pending:
                    _results = await asyncio.gather(
                        *[coro for *_, coro in _frost_pending], return_exceptions=True)
                    for (eid, sp, reported, _), result in zip(_frost_pending, _results):
                        if isinstance(result, BaseException):
                            _LOGGER.debug(
                                "ThermoSmart '%s': window-open setpoint failed for %s: %s",
                                self.zone_name, eid, result,
                            )
                            stats.record(result, entity_id=eid)
                        else:
                            self._note_setpoint_sent(eid, sp, reported)  # success only
                            stats.record(None)
                # Immediately reflect the written frost temp in the sensor display.
                # Without this, the display fallback (which runs before _apply_temperature)
                # would show the stale pre-window-open setpoint for one full cycle.
                recommendation["trv_setpoint"] = effective_frost
            return stats

        if not (5.0 <= target <= 30.0):
            _LOGGER.warning(
                "ThermoSmart '%s': target %.1f°C outside the safe range",
                self.zone_name, target,
            )
            return stats

        trv_setpoint = recommendation.get("trv_setpoint", target)
        tolerance = recommendation.get("_setpoint_tolerance", SETPOINT_TOLERANCE_C)
        # (§5) boost-release intent: the controller is in the at-target
        # suppression regime (hysteresis-aware) and therefore commands no positive
        # boost this cycle. Any device setpoint still sitting above the device-resolved
        # control setpoint is leftover boost that must be released even within
        # tolerance. This is the ACTUAL control state (not a target comparison), so it
        # is correct under weather offsets, device step-snap and device-minimum clamps
        # (all already baked into the per-device effective setpoint below).
        _boost_release_regime = bool(recommendation.get("_at_target_boost_hold"))

        # Collect gather-path entities so results can be paired with entity IDs and setpoints.
        _sp_pending: list = []  # (entity_id, effective_setpoint, reported setpoint, coro)
        for entity_id in cfg.get("climate_entities", []):
            state = self._get_trv_state(entity_id)
            if state is None:
                stats.record_excluded("no_state")
                continue
            _profile = self._device_profiles.get(entity_id)
            if _profile is not None and not _profile.is_active:
                _LOGGER.debug(
                    "ThermoSmart '%s': skipping setpoint write for %s (profile is_active=False)",
                    self.zone_name, entity_id,
                )
                stats.record_excluded("profile_inactive")
                continue
            if not self._supports_single_setpoint(entity_id, state):
                stats.record_excluded("unsupported")
                continue
            effective_setpoint = self.resolve_device_effective_setpoint(
                entity_id, state,
                recommendation.get("_direct_valve_setpoint", trv_setpoint)
                if self._direct_valve(entity_id) else trv_setpoint, _profile)
            current_setpoint = to_internal_temperature_c(self.hass, state.attributes.get("temperature"))
            if (not self.maintenance_return_due(entity_id, effective_setpoint, current_setpoint)
                    and current_setpoint is not None):
                # (§5) corrective-reduction override: while the controller is in
                # the boost-release regime, a DOWNWARD move to the device-RESOLVED
                # control setpoint must dispatch even when the drop is smaller than the
                # tolerance. Otherwise an obsolete boosted setpoint stays
                # stranded on the device. The test is
                # purely against the per-device effective setpoint (no adjusted_target
                # comparison), so it is correct under weather offsets, step-snap and
                # device-minimum clamps. It is strictly downward (never forces an upward
                # write) and self-terminates: once the device echoes the resolved
                # setpoint the condition is False, so an already-satisfied corrective
                # command is not resent. A failed write leaves the device high, so the
                # next cycle re-attempts (retry preserved).
                _corrective_release = (
                    _boost_release_regime
                    and effective_setpoint < current_setpoint - 0.1
                )
                _waits = self._repetition_waits(entity_id, effective_setpoint, current_setpoint)
                if _waits or (not _corrective_release
                        and abs(current_setpoint - effective_setpoint) < tolerance):
                    # The device already holds the requested setpoint within
                    # tolerance, or as close as it can — the requested control state
                    # is already satisfied, so no new write is issued.
                    stats.record_held()
                    continue
            _LOGGER.debug(
                "ThermoSmart '%s' → %s: %.1f°C (target=%.1f°C, boost +%.1f°C)",
                self.zone_name, entity_id, effective_setpoint, target, effective_setpoint - target,
            )
            # Note: _last_written_setpoints is updated below only after confirmed success.

            if _profile is not None and _profile.setpoint_method == SETPOINT_HVAC_FIRST:
                # Sequential write: set HVAC mode first, wait, then write setpoint.
                # Required for TRVs that silently ignore climate.set_temperature unless
                # they are already in the correct HVAC mode (e.g. Eurotronic Spirit).
                mode = self._regulating_mode(_profile, state.attributes.get("hvac_modes"))
                if state.state != mode:
                    try:
                        await async_device_command(
                            self, "climate", "set_hvac_mode",
                            {"entity_id": entity_id, "hvac_mode": mode},
                            kind="mode",
                        )
                    except Exception as err:
                        _LOGGER.warning(
                            "ThermoSmart '%s': HVAC mode pre-write failed for %s: %s",
                            self.zone_name, entity_id, err,
                        )
                    if _profile.setpoint_delay_seconds > 0.0:
                        await asyncio.sleep(_profile.setpoint_delay_seconds)
                _hvac_first_exc = None
                try:
                    await async_device_command(
                        self, "climate", "set_temperature",
                        {"entity_id": entity_id,
                         "temperature": from_internal_temperature_c(self.hass, effective_setpoint)},
                        kind="setpoint",
                    )
                    self._note_setpoint_sent(entity_id, effective_setpoint, current_setpoint)  # success only
                except Exception as err:
                    _LOGGER.debug(
                        "ThermoSmart '%s': HVAC_FIRST setpoint failed for %s: %s",
                        self.zone_name, entity_id, err,
                    )
                    _hvac_first_exc = err
                stats.record(_hvac_first_exc,
                             effective_c=effective_setpoint if _hvac_first_exc is None else None,
                             entity_id=entity_id)
            else:
                _sp_pending.append((entity_id, effective_setpoint, current_setpoint, async_device_command(
                    self, "climate", "set_temperature",
                    {"entity_id": entity_id,
                     "temperature": from_internal_temperature_c(self.hass, effective_setpoint)},
                    kind="setpoint",
                )))

        if _sp_pending:
            _gather_results = await asyncio.gather(
                *[coro for *_, coro in _sp_pending], return_exceptions=True)
            for (eid, sp, reported, _), result in zip(_sp_pending, _gather_results):
                if isinstance(result, BaseException):
                    _LOGGER.debug(
                        "ThermoSmart '%s': temperature setpoint failed: %s",
                        self.zone_name, result,
                    )
                    stats.record(result, entity_id=eid)
                else:
                    self._note_setpoint_sent(eid, sp, reported)  # success only
                    stats.record(None, effective_c=sp, entity_id=eid)

        if trv_setpoint > target:
            if self.zone_id not in self._boost_active:
                self._boost_active[self.zone_id] = {
                    "target": target,
                    "setpoint": trv_setpoint,
                    "started": self._now_local(),
                }
            else:
                self._boost_active[self.zone_id]["target"] = target
                self._boost_active[self.zone_id]["setpoint"] = trv_setpoint

        return stats

    # ── Direkte Ventilsteuerung (TPI) ────────────────────────────────

    async def _async_set_valve_percent(
        self, cfg: dict, duty_cycle: float, *, min_change_pct: int = 0,
        kind: str = "valve",
    ) -> "_DispatchStats":
        """Schreibt TPI Duty-Cycle direkt als Ventilprozent (0–100%) auf unterstützte TRVs.

        Nur für TRVs in ihrer manuellen Ventilbetriebsart (``_direct_valve``). Der Duty-Cycle
        wird genau einmal auf den Wertebereich der Entity skaliert (SPZB0001: 0–255); ohne
        bekannten Wertebereich wird nichts geschrieben.

        Valve-Bump-Workaround (TRVZB-Motor):
        Beim Schließen (neuer Wert < letzter Wert) kurz weiter öffnen und dann
        auf Zielwert setzen – verhindert steckende Motoren bei kleinen Schließbewegungen.

        Returns _DispatchStats with per-valve write counts.
        The valve write is a bounded blocking device command: a rejected or unanswered write is
        recorded as a failure in the returned stats.
        """
        stats = _DispatchStats()
        valve_map = getattr(self, "_auto_valve_map", {})
        if not valve_map:
            return stats

        duty_cycle = finite_float(duty_cycle)
        if duty_cycle is None:
            _LOGGER.debug(
                "ThermoSmart '%s': valve command skipped - duty cycle is not a finite number",
                self.zone_name)
            return stats
        target_pct = max(0, min(100, round(duty_cycle)))

        for climate_id in cfg.get("climate_entities", []):
            if is_dispatch_revoked(self):
                break
            valve_entity = valve_map.get(climate_id)
            if not valve_entity or not self._direct_valve(climate_id):
                continue

            state = self.hass.states.get(valve_entity)
            if state is None or state.state in ("unavailable", "unknown"):
                continue
            scale = _number_range(state.attributes)
            if scale is None:
                _LOGGER.debug("ThermoSmart '%s': %s has no usable range – no valve command",
                              self.zone_name, valve_entity)
                continue
            low, high, step = scale

            def _native(pct: float) -> float:
                value = _on_grid(low + pct / 100 * (high - low), low, high, step)
                return int(value) if value == int(value) else value

            raw = finite_float(state.state)
            current_pct = round((raw - low) / (high - low) * 100) if raw is not None else None

            # Small corrections are not worth a radio command and a motor move. Fully closed
            # and fully open are never held back.
            if (min_change_pct and current_pct is not None and 0 < target_pct < 100
                    and abs(target_pct - current_pct) < min_change_pct):
                continue

            _profile = self._device_profiles.get(climate_id)
            _bumped = False
            # Valve-Bump: beim Schließen kurz öffnen dann schließen
            # Verhindert TRVZB-Motor-Sticking bei kleinen Schließbewegungen
            if (
                (_profile is None or _profile.valve_bump_on_close)
                and current_pct is not None
                and target_pct < current_pct
                and (current_pct - target_pct) >= 5
            ):
                bump_pct = min(100, current_pct + TPI_VALVE_BUMP_PCT)
                bump_val = _native(bump_pct)
                _LOGGER.debug(
                    "ThermoSmart '%s': Valve-Bump %s → %d%% → %d%%",
                    self.zone_name, valve_entity, bump_pct, target_pct,
                )
                count_device_command(self, kind, valve_entity)
                try:
                    await self.hass.services.async_call(
                        "number", "set_value",
                        {"entity_id": valve_entity, "value": bump_val},
                        blocking=False,
                    )
                except Exception:
                    pass  # bump is a transient motor-unstick; not tracked in stats
                _bumped = True
                await asyncio.sleep(TPI_VALVE_BUMP_DELAY)
                # A switch change does not end the move here: it would leave the valve
                # wider open than before. The closing half of a started move is sent.
                if is_shutting_down(self):
                    break

            if current_pct == target_pct:
                # Already at target — no write needed; counts as a "no-op success".
                # Not added to stats because no command was issued.
                continue

            write_val = _native(target_pct)
            _LOGGER.debug(
                "ThermoSmart '%s': valve %s → %d%%",
                self.zone_name, valve_entity, target_pct,
            )
            # A blocking, time-bounded call, so a device that rejects or never answers
            # the write is a failure in the statistics (learning and diagnostics) instead of a
            # successful dispatch. The next cycle compares the reported position and retries.
            _valve_exc = None
            try:
                await async_device_command(
                    self, "number", "set_value", {"entity_id": valve_entity, "value": write_val},
                    kind=kind,
                    allow_during_shutdown=_bumped)   # the closing half of a started move is sent
            except Exception as err:
                _LOGGER.debug(
                    "ThermoSmart '%s': valve write failed for %s: %s",
                    self.zone_name, valve_entity, err,
                )
                _valve_exc = err
            stats.record(_valve_exc)

        return stats

    # ── External Temperature Input (TRVZB) ───────────────────────────

    async def _async_write_external_temp(self, cfg: dict, recommendation: dict) -> None:
        """Schreibt die Raumtemperatur direkt in die external_temperature_input-Entity des TRV.

        Beim Sonoff TRVZB (und ähnlichen TRVs) gibt es eine number-Entity
        'external_temperature_input'. Wird dort die echte Raumtemperatur eingetragen,
        nutzt die TRV-Firmware diesen Wert statt des internen (oft ungenauen) Sensors.
        Das macht die TRV-eigene Regelung deutlich präziser und vermeidet
        Konflikte zwischen TRV-interner Logik und ThermoSmart-Kalibrierung.

        Schreibt nur wenn Wert sich um mindestens 0.3°C geändert hat. Geräte, die ohne
        neue Werte auf ihren eigenen Sensor zurückfallen, bekommen den aktuellen Wert außerdem
        regelmäßig (``external_temp_refresh_seconds``), aber nur solange die Raumsensoren
        nachweislich noch melden und das Gerät die externe Quelle benutzt.
        Klemmt auf 0–99.9°C (TRVZB-Wertebereich).

        Nur bei aktiver Steuerung (Active Control): Im Beobachtungsmodus schreibt
        ThermoSmart nichts auf die Geräte — der Wert würde sonst die interne
        Regelung eines TRV beeinflussen, der noch von seinem eigenen Controller
        gesteuert wird. Learning liest die konfigurierten HA-Temperatursensoren,
        nicht diese Entity, und ist davon nicht betroffen.

        The device regulates on the value written here, so it must receive the
        validated FAST room signal (``fast_room_temp``) rather than the EMA-smoothed
        ``current_temp`` — otherwise the device's own loop would track a lagging
        room temperature and keep heating past target. Falls back to the smoothed
        value only when no fast signal is available this cycle.
        """
        if not self._active_control:
            return

        # The value written here must come from an INDEPENDENT room sensor.
        # Without one (sensor missing, rejected, unavailable) current_temp/fast_room_temp
        # are the TRV's own fallback reading; writing that back into the TRV's external
        # input is a feedback loop. Skip and leave the device on its own sensor.
        if not recommendation.get("room_reference_available"):
            _LOGGER.debug(
                "ThermoSmart '%s': external temperature not written - no independent "
                "room-temperature reference", self.zone_name)
            return
        room_temp = finite_float(recommendation.get("fast_room_temp"))
        if room_temp is None:
            room_temp = finite_float(recommendation.get("current_temp"))
        if room_temp is None:
            return

        ext_map = getattr(self, "_auto_ext_temp_map", {})
        if not ext_map:
            return

        writes = []
        for climate_id in cfg.get("climate_entities", []):
            _profile = self._device_profiles.get(climate_id)
            if _profile is not None and not _profile.allow_external_temp_input:
                continue
            ext_entity = ext_map.get(climate_id)
            if not ext_entity:
                continue

            state = self.hass.states.get(ext_entity)
            if state is None or state.state in ("unavailable", "unknown"):
                continue

            # This is a `number` entity — number.set_value performs no unit
            # conversion of its own (unlike climate.set_temperature), so the
            # value read/written here must use this entity's own
            # unit_of_measurement, not the HA system unit.
            ext_unit = state.attributes.get("unit_of_measurement")
            current_val = to_internal_temperature_c(self.hass, state.state, unit=ext_unit)
            step = finite_float(state.attributes.get("step"))
            self._track_external_supply(climate_id, current_val, step)

            # Transmission threshold reduced 0.5°C → 0.3°C (write when the absolute
            # difference reaches/exceeds 0.3°C). The `- 1e-9` keeps the inclusive
            # boundary robust against 0.1°C-quantized floating-point deltas (e.g. a
            # genuine 0.3°C change computing as 0.2999…) without rounding arbitrary
            # device-side differences. Still a skip condition.
            changed = current_val is None or abs(current_val - room_temp) >= EXTERNAL_TEMP_CHANGE_C - 1e-9
            if not changed and not self._external_refresh_due(cfg, recommendation, climate_id):
                continue

            clamped = round(max(0.0, min(99.9, room_temp)), 1)
            write_value = clamped
            if ext_unit in (UnitOfTemperature.FAHRENHEIT, UnitOfTemperature.KELVIN):
                write_value = round(
                    TemperatureConverter.convert(clamped, UnitOfTemperature.CELSIUS, ext_unit), 1)
            _LOGGER.debug(
                "ThermoSmart '%s': TRVZB external_temperature_input → %.1f°C (%s)",
                self.zone_name, clamped, ext_entity,
            )
            if is_dispatch_revoked(self):
                break
            self._record_external_write(climate_id, clamped, current_val)
            writes.append((climate_id, async_device_command(
                self, "number", "set_value", {"entity_id": ext_entity, "value": write_value},
                kind="external_temperature")))
        if not writes:
            return
        results = await asyncio.gather(*[c for _, c in writes], return_exceptions=True)
        for (climate_id, _), result in zip(writes, results):
            if isinstance(result, BaseException):
                # Nothing is known to have arrived: the next cycle tries again.
                _LOGGER.debug("ThermoSmart '%s': external temperature for %s failed: %s",
                              self.zone_name, climate_id, result)
            else:
                self._external_sent_at[climate_id] = self._clock.now_utc()

    def _external_refresh_due(self, cfg: dict, recommendation: dict, climate_id: str) -> bool:
        """Must an unchanged external temperature be repeated so the device keeps using it?"""
        source = read_source(self.hass, self._auto_temp_source_map.get(climate_id))
        in_use = source is not None and (source.is_external or source.fallen_back)
        if not in_use:
            # A source that becomes external later needs a value at once.
            if source is None or source.known:
                self._external_sent_at.pop(climate_id, None)
            return False
        profile = self._device_profiles.get(climate_id)
        interval = profile.external_temp_refresh_seconds if profile is not None else None
        if interval is None or recommendation.get("is_summer") or not self._room_sensors_fresh(cfg):
            return False
        if source.fallen_back:
            interval = min(interval, EXTERNAL_TEMP_RETRY_SECONDS)
        sent = self._external_sent_at.get(climate_id)
        return sent is None or (self._clock.now_utc() - sent).total_seconds() >= interval

    @staticmethod
    def _room_reference_unusable(recommendation: dict) -> bool:
        """The sensor-outage witness (selector devices): no room sensor has a usable numeric state
        and report time. A second witness next to ``room_reference_available``; how long a valid
        value has stayed unchanged plays no part."""
        return (recommendation.get("sensor_outage") or {}).get("reference_usable") is False

    def _room_sensors_fresh(self, cfg: dict, any_sensor: bool = False) -> bool:
        """True when every room sensor in use is usable (``any_sensor``: one is enough).

        Usable = a numeric state with a report timestamp that is not in the future. How long ago
        the sensor last reported plays no part: a change-only sensor at a steady temperature does
        not write and stays usable. A missing timestamp is not usable here (device supply stays
        conservative)."""
        now, fresh = self._clock.now_utc(), False
        for entity_id in cfg.get("temp_sensors", []):
            state = self.hass.states.get(entity_id) if entity_id else None
            if state is None or finite_float(state.state) is None:
                continue
            reported = getattr(state, "last_reported", None) or getattr(state, "last_updated", None)
            try:
                current = now - reported >= timedelta(minutes=-5)
            except TypeError:
                current = False
            if not current:
                if any_sensor:
                    continue
                return False
            fresh = True
        return fresh

    # ── Temperature Source Management (external/internal select) ─────

    async def _async_manage_temp_source(self, cfg: dict, recommendation: dict) -> None:
        """Switch a TRV between its own and the externally supplied temperature.

        Only operates when manage_temp_source is enabled for this zone.  Supported
        TRVs (e.g. SONOFF TRVZB) expose an entity that controls whether the TRV
        firmware uses its built-in sensor ('internal' below) or the value written to
        external_temperature_input ('external' below).  The actual names depend on the
        integration, see temperature_source.py.

        Active control + room reference usable       →  set to 'external'
        Observation mode or summer mode              →  restore to 'internal' if owned
        Room reference unusable                      →  not here: sensor_outage.py gives the
                                                        device back and validates the recovery

        A device that has fallen back by itself still has the external source selected:
        the next value (see _external_refresh_due) brings it back, not a new selection.

        Manual changes: the option means that ThermoSmart selects the source. While Active
        Control is on, a device that someone set back to 'internal' is set to 'external' again,
        as soon as a room sensor gives a valid value and the device's input reports it. To keep
        a device on its own sensor, disable the option.

        Ownership decides only about the way back: ThermoSmart restores to 'internal' when it
        was the one that last set the select to 'external'.

        A device that names no source at all ('unknown') while it can be reached is on none of
        its documented options: the external source is selected as if the device reported its
        own sensor.

        Selecting the external source is limited to a few spaced attempts, see _track_sources.
        """
        self._track_sources(cfg, recommendation)
        if not cfg.get(CONF_MANAGE_TEMP_SOURCE, False):
            return

        temp_source_map: dict[str, str] = getattr(self, "_auto_temp_source_map", {})
        if not temp_source_map:
            return

        temp_sensors = [s for s in cfg.get("temp_sensors", []) if s]
        if not temp_sensors:
            return

        ext_map: dict[str, str] = getattr(self, "_auto_ext_temp_map", {})

        # The supplied source is only selected while a usable room reference exists. Readings that
        # were rejected as implausible are not written either, so they would leave the device with a
        # frozen value just the same.
        sensors_available = recommendation.get("room_reference_available", True) and any(
            (st := self.hass.states.get(sid)) is not None
            and st.state not in ("unavailable", "unknown", "None")
            for sid in temp_sensors
        ) and self._room_sensors_fresh(cfg, any_sensor=True)

        # While a handover is pending it owns the release (awaited, with confirmation).
        if (self._handover or {}).get("status") == "pending":
            return

        # Effective active state: exclude summer mode (no heating, temp source irrelevant)
        is_summer = recommendation.get("is_summer", False)
        effectively_active = self._active_control and not is_summer

        for climate_id in cfg.get("climate_entities", []):
            select_entity = temp_source_map.get(climate_id)
            if not select_entity:
                continue

            _profile = self._device_profiles.get(climate_id)
            if _profile is not None and not _profile.allow_temp_source_select:
                _LOGGER.debug(
                    "ThermoSmart '%s': temp source select skipped for %s – profile '%s' has allow_temp_source_select=False",
                    self.zone_name, climate_id, _profile.identifier,
                )
                continue

            # ── Readiness guards ─────────────────────────────────────
            climate_state = self.hass.states.get(climate_id)
            if climate_state is None or climate_state.state in ("unavailable", "unknown"):
                _LOGGER.debug(
                    "ThermoSmart '%s': temp source guard – TRV %s unavailable",
                    self.zone_name, climate_id,
                )
                continue

            select_state = self.hass.states.get(select_entity)
            unknown = select_state is not None and select_state.state == "unknown"
            if select_state is None or select_state.state == "unavailable" \
                    or (unknown and not self._unknown_source_confirmed(select_entity)):
                _LOGGER.debug(
                    "ThermoSmart '%s': temp source guard – select %s has no usable state",
                    self.zone_name, select_entity,
                )
                continue

            source = read_source(self.hass, select_entity)
            if source is None:
                _LOGGER.debug(
                    "ThermoSmart '%s': %s has no documented source options – skipping",
                    self.zone_name, select_entity,
                )
                continue

            ext_entity = ext_map.get(climate_id)
            if ext_entity:
                ext_state = self.hass.states.get(ext_entity)
                if ext_state is None or ext_state.state in ("unavailable", "unknown"):
                    _LOGGER.debug(
                        "ThermoSmart '%s': temp source guard – ext_temp entity %s unavailable",
                        self.zone_name, ext_entity,
                    )
                    continue

            if select_entity in self._outage:
                continue                    # a sensor outage fallback decides when it returns
            selected = source.is_external or source.fallen_back
            owned = self._temp_source_owned.get(select_entity)

            # Detect manual override: user changed a select we thought we owned. While our own
            # selection is unanswered it may still arrive, and it stays ours.
            if owned and not selected and not unknown \
                    and not self._source_watch.get(select_entity, {}).get("unanswered"):
                _LOGGER.info(
                    "ThermoSmart '%s': %s changed to '%s' by user – abandoning ownership",
                    self.zone_name, select_entity, source.state,
                )
                self._temp_source_owned.pop(select_entity, None)
                owned = None

            # ── Observation / summer mode: restore if owned ──────────
            if not effectively_active:
                if owned:
                    await self._set_temp_source(select_entity, source.own, climate_id)
                    self._temp_source_owned.pop(select_entity, None)
                continue

            # ── Active control ───────────────────────────────────────
            if sensors_available and not selected:
                if not self._external_input_current(recommendation, climate_id):
                    continue                # the regular supply writes it; select once it reports
                if not self._source_attempt_due(select_entity):
                    continue
                self._note_source_attempt(select_entity, source.external)
                await self._set_temp_source(select_entity, source.external, climate_id)

    def _source_record(self, select_entity: str) -> dict:
        """Attempts to select the external source of a device, and what it reported meanwhile."""
        return self._source_watch.setdefault(select_entity, {
            "attempts": 0, "last_attempt": None, "unanswered": False, "exhausted_warned": False,
            "unknown_since": None, "unknown_warned": False,
            "reported": None, "reported_since": None, "was_unknown": False})

    def _note_source_attempt(self, select_entity: str, external: str) -> None:
        """Count a selection of the external source; it is ThermoSmart's even if answered late."""
        record = self._source_record(select_entity)
        record["attempts"] += 1
        record["last_attempt"] = self._clock.now_utc()
        record["unanswered"] = True
        self._temp_source_owned[select_entity] = external

    def _track_sources(self, cfg: dict, recommendation: dict) -> None:
        """Follow what supplied TRVs report as their temperature source.

        The attempts to select the external source are counted until the source was stable for
        SENSOR_OUTAGE_FLAP_RECOVERY_SECONDS: external without interruption, or readable again
        after it was unknown. A source that flaps, or a device that stays on its own sensor,
        therefore starts no new series of commands.

        A TRV that can be reached but names no source is noticed as well. Right after a restart
        that is normal for a moment, so it counts only after SENSOR_OUTAGE_CONFIRM_SECONDS.
        It is warned about once and shown in the diagnostics."""
        active = self._active_control and not recommendation.get("is_summer", False) \
            and any(cfg.get("temp_sensors", []))
        now = self._clock.now_utc()
        for record in self._source_watch.values():       # the clock was set back: count from now
            for key in ("last_attempt", "unknown_since", "reported_since"):
                if record[key] is not None and record[key] > now:
                    record[key] = now
        for climate_id, select in self._auto_temp_source_map.items():
            profile = self._device_profiles.get(climate_id)
            allowed = profile is None or (
                profile.allow_external_temp_input and profile.allow_temp_source_select)
            if not active or not allowed:
                self._source_watch.pop(select, None)
                continue
            source = read_source(self.hass, select)
            climate = self.hass.states.get(climate_id)
            if source is not None and source.known:
                record = self._source_watch.get(select)
                if record is None:
                    continue
                record["unknown_since"] = None
                selected = source.is_external or source.fallen_back
                if selected:
                    record["unanswered"] = False
                reported = source.external if selected else source.state
                if record["reported"] != reported:
                    record["reported"], record["reported_since"] = reported, now
                if (selected or record["was_unknown"]) and (
                        now - record["reported_since"]).total_seconds() \
                        >= SENSOR_OUTAGE_FLAP_RECOVERY_SECONDS:
                    self._source_watch.pop(select)
                continue
            if source is None or source.state != "unknown" or climate is None \
                    or climate.state in ("unavailable", "unknown"):
                if select in self._source_watch:         # out of reach: wait again afterwards
                    self._source_watch[select].update(unknown_since=None, reported=None)
                continue
            record = self._source_record(select)
            record.update(reported=None, was_unknown=True)
            if record["unknown_since"] is None:
                record["unknown_since"] = now
            if self._unknown_source_confirmed(select) and not record["unknown_warned"]:
                record["unknown_warned"] = True
                _LOGGER.warning(
                    "ThermoSmart '%s': %s names no temperature source (%s is unknown) and may "
                    "regulate on its own sensor. %s", self.zone_name, climate_id, select,
                    "ThermoSmart selects the external source once the room temperature is valid."
                    if cfg.get(CONF_MANAGE_TEMP_SOURCE, False) or select in self._outage else
                    "ThermoSmart does not manage the source in this zone; please select it yourself.")

    def _unknown_source_confirmed(self, select_entity: str) -> bool:
        since = self._source_watch.get(select_entity, {}).get("unknown_since")
        return since is not None and (
            self._clock.now_utc() - since).total_seconds() >= SENSOR_OUTAGE_CONFIRM_SECONDS

    def _source_attempt_due(self, select_entity: str) -> bool:
        """May the external source be selected now? A few spaced attempts, see _track_sources."""
        record = self._source_watch.get(select_entity)
        if record is None or record["last_attempt"] is None:
            return True
        if (self._clock.now_utc() - record["last_attempt"]).total_seconds() \
                < SENSOR_OUTAGE_RETRY_SECONDS:
            return False
        if record["attempts"] < SENSOR_OUTAGE_MAX_ATTEMPTS:
            return True
        if not record["exhausted_warned"]:
            record["exhausted_warned"] = True
            _LOGGER.warning(
                "ThermoSmart '%s': %s is not on the external source after %d attempts. ThermoSmart "
                "stops selecting it, so the TRV may regulate on its own sensor. Please check the "
                "device or select the source yourself.", self.zone_name, select_entity, record["attempts"])
        return False

    def _source_attempts_exhausted(self, select_entity: str) -> bool:
        """The device reads its own sensor and ThermoSmart has stopped selecting the external one."""
        source = read_source(self.hass, select_entity)
        return source is not None and source.is_own \
            and self._source_watch.get(select_entity, {}).get("exhausted_warned", False)

    async def _set_temp_source(self, select_entity: str, option: str, climate_id: str) -> None:
        """Select a temperature source.

        Awaited (bounded): an unfinished switch to ``external`` must not be able to arrive
        after a handover has already returned the device to its own sensor."""
        _LOGGER.info(
            "ThermoSmart '%s': temperature_sensor %s → '%s' (TRV: %s)",
            self.zone_name, select_entity, option, climate_id,
        )
        if is_dispatch_revoked(self):
            return
        try:
            await async_set_option(self, select_entity, option, kind="temperature_source")
        except Exception as err:
            _LOGGER.warning("ThermoSmart '%s': temperature source %s → '%s' failed: %s",
                            self.zone_name, select_entity, option, err)

    async def _async_restore_temp_source(self) -> dict[str, dict]:
        """Return every TRV whose source ThermoSmart selected to its own sensor on cleanup.

        Called at entry unload / zone remove.  Best-effort: logs and skips any
        entity that is unavailable or was already changed by the user. Returns the selects it
        commanded (``{select: {"own": option}}``) so that a removed or disabled zone can verify them.
        """
        commanded: dict[str, dict] = {}
        for select_entity in dict.fromkeys(self._auto_temp_source_map.values()):
            if not self._temp_source_owned.get(select_entity):
                continue
            source: TemperatureSource | None = read_source(self.hass, select_entity)
            if source is None or not (source.is_external or source.fallen_back):
                _LOGGER.info(
                    "ThermoSmart '%s': %s is unavailable or no longer external – not restored",
                    self.zone_name, select_entity,
                )
                continue
            _LOGGER.info(
                "ThermoSmart '%s': Restoring %s → %s (cleanup/unload)",
                self.zone_name, select_entity, source.own,
            )
            commanded[select_entity] = {"own": source.own}
            try:
                await async_set_option(
                    self, select_entity, source.own, kind="handover",
                    allow_during_shutdown=True)
            except Exception as err:
                _LOGGER.warning(
                    "ThermoSmart '%s': Failed to restore %s to %s: %s",
                    self.zone_name, select_entity, source.own, err,
                )

        self._temp_source_owned.clear()
        return commanded
