"""Climate platform für ThermoSmart – virtuelle Thermostat-Entität pro Zone."""
from __future__ import annotations

import logging
from typing import Any

from homeassistant.components.climate import (
    PRESET_AWAY,
    PRESET_COMFORT,
    PRESET_ECO,
    PRESET_SLEEP,
    ClimateEntity,
    ClimateEntityFeature,
    HVACAction,
    HVACMode,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import ATTR_TEMPERATURE
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er_helper
from homeassistant.helpers.entity import DeviceInfo
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.restore_state import RestoreEntity
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import (
    DOMAIN, VERSION,
    HEATING_MODE_AUTO, HEATING_MODE_COMFORT, HEATING_MODE_NIGHT,
    HEATING_MODE_AWAY, HEATING_MODE_VACATION, HEATING_MODE_ECO,
    TEMP_FROST_PROTECTION,
)
from .climate_compat import TemperatureApi
from .coordinator import ThermoSmartCoordinator
from .learning.research_daily_schemas import CYCLE_MODE, CYCLE_SWITCH, CYCLE_TARGET

_LOGGER = logging.getLogger(__name__)

# Heizmodus → HA-Standard-Preset-Namen
# PRESET_COMFORT/ECO/SLEEP/AWAY sind offizielle HA-Konstanten → Cards, Sprachassistenten,
# Automationen funktionieren ohne zusätzliche Konfiguration.
# "auto" und "vacation" haben keine HA-Entsprechung → bleiben als Custom-Strings.
MODE_TO_PRESET = {
    HEATING_MODE_AUTO:     "auto",
    HEATING_MODE_COMFORT:  PRESET_COMFORT,   # "comfort"
    HEATING_MODE_ECO:      PRESET_ECO,       # "eco"
    HEATING_MODE_NIGHT:    PRESET_SLEEP,     # "sleep"
    HEATING_MODE_AWAY:     PRESET_AWAY,      # "away"
    HEATING_MODE_VACATION: "vacation",
}
PRESET_TO_MODE = {v: k for k, v in MODE_TO_PRESET.items()}


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    coordinator: ThermoSmartCoordinator = hass.data[DOMAIN][entry.entry_id]["coordinator"]
    async_add_entities([ThermoSmartClimate(coordinator, entry)])


class ThermoSmartClimate(TemperatureApi, CoordinatorEntity, ClimateEntity, RestoreEntity):
    """Virtuelle Climate-Entität für eine ThermoSmart-Zone.

    Zeigt: Ist-Temperatur, Zieltemperatur, Modus.
    Steuert: Zieltemperatur (Override), HVAC-Modus, Preset.
    """

    _attr_has_entity_name = True
    _attr_name = None  # Primärentität des Geräts → name = Gerätename
    _attr_translation_key = "zone"
    _attr_hvac_modes = [HVACMode.HEAT, HVACMode.OFF]
    _attr_preset_modes = list(MODE_TO_PRESET.values())
    _attr_supported_features = (
        ClimateEntityFeature.TARGET_TEMPERATURE
        | ClimateEntityFeature.PRESET_MODE
        | ClimateEntityFeature.TURN_ON
        | ClimateEntityFeature.TURN_OFF
    )
    _attr_target_temperature_step = 0.5
    _attr_min_temp = 4.0
    _attr_max_temp = 35.0

    def __init__(self, coordinator: ThermoSmartCoordinator, entry: ConfigEntry) -> None:
        super().__init__(coordinator)
        self._entry = entry
        zone_name = entry.data.get("name", "Zone")
        self._attr_unique_id = f"{entry.entry_id}_climate"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=f"ThermoSmart – {zone_name}",
            manufacturer="ThermoSmart",
            model="Self-learning Heating Controller",
            sw_version=VERSION,
            entry_type="service",  # type: ignore[arg-type]
        )

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        last = await self.async_get_last_state()
        if last and (preset := last.attributes.get("preset_mode")):
            mode = PRESET_TO_MODE.get(preset, HEATING_MODE_AUTO)
            self.coordinator.set_mode(mode)
        # Restore manual temperature override (persisted via extra_state_attributes)
        if last:
            try:
                if last.attributes.get("override_active") is True:
                    override_temp = last.attributes.get("override_temp")
                    if override_temp is not None:
                        period = last.attributes.get("override_schedule_period")
                        self.coordinator.set_override(
                            float(override_temp), period if isinstance(period, str) and period else None)
                        self.coordinator.note_cycle_trigger(CYCLE_TARGET)
                        await self.coordinator.async_request_refresh()
            except (TypeError, ValueError):
                pass

    # ── Eigenschaften ────────────────────────────────────────────────

    @property
    def _zone(self) -> dict:
        if self.coordinator.data is None:
            return {}
        return self.coordinator.data.get("zone", {})

    def _current_temperature_value(self) -> float | None:
        live = self.coordinator._live_temp
        return live if live is not None else self._zone.get("current_temp")

    @property
    def current_humidity(self) -> float | None:
        live = self.coordinator._live_humidity
        return live if live is not None else self._zone.get("indoor_humidity")

    def _target_temperature_value(self) -> float | None:
        return self._zone.get("adjusted_target")

    @property
    def hvac_mode(self) -> HVACMode:
        if not self.coordinator._active_control:
            return HVACMode.OFF
        return HVACMode.HEAT

    @property
    def hvac_action(self) -> HVACAction | None:
        """What the devices report. A demand the devices do not confirm is not shown as heating.

        Without any device report the action is unknown (None); the zone status sensor and the
        ``heating_activity`` attributes carry the demand."""
        if not self.coordinator._active_control:
            return HVACAction.OFF
        activity = self._zone.get("heating_activity") or {}
        reported = activity.get("reported_hvac_action")
        if reported == "heating":
            return HVACAction.HEATING
        if reported is not None:
            return HVACAction.IDLE
        return None

    @property
    def preset_mode(self) -> str:
        return MODE_TO_PRESET.get(self.coordinator._mode, "auto")

    def _get_device_batteries(self) -> dict[str, int]:
        """Liest Batteriestände aller Geräte in der Zone (TRVs + Temp-/Feuchtigkeitssensoren).

        Zwei Methoden werden nacheinander versucht:
        1. Batterie als Attribut direkt auf der Entity (z. B. manche Aqara-Sensoren via ZHA).
        2. Separate battery-Sensor-Entity am selben Gerät (Standard bei Zigbee-TRVs via Z2M/ZHA).
        """
        cfg = self.coordinator.zone_cfg
        devices: list[str] = []
        devices.extend(cfg.get("climate_entities", []))
        devices.extend(s for s in cfg.get("temp_sensors", []) if s)
        devices.extend(s for s in cfg.get("humidity_sensors", []) if s)

        er = er_helper.async_get(self.coordinator.hass)
        batteries: dict[str, int] = {}

        for entity_id in devices:
            # Methode 1: Batterie-Attribut direkt auf der Entity
            state = self.coordinator.hass.states.get(entity_id)
            if state is not None and state.state not in ("unavailable", "unknown"):
                for attr_name in ("battery_level", "battery", "bat_percent", "battery_percent"):
                    val = state.attributes.get(attr_name)
                    if val is not None:
                        try:
                            batteries[entity_id] = int(float(val))
                            break
                        except (TypeError, ValueError):
                            pass

            if entity_id in batteries:
                continue

            # Methode 2: Separate battery-Sensor-Entity am selben Gerät (Zigbee-TRVs u. a.)
            entry = er.async_get(entity_id)
            if entry is None or entry.device_id is None:
                continue
            for sibling in er.entities.get_entries_for_device_id(entry.device_id):
                if sibling.domain != "sensor":
                    continue
                dc = sibling.device_class or sibling.original_device_class
                if dc != "battery":
                    continue
                bat_state = self.coordinator.hass.states.get(sibling.entity_id)
                if bat_state is None or bat_state.state in ("unavailable", "unknown"):
                    continue
                try:
                    batteries[entity_id] = int(float(bat_state.state))
                    break
                except (TypeError, ValueError):
                    pass

        return batteries

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        z = self._zone
        trv = z.get("trv_setpoint")
        target = z.get("adjusted_target")
        boost_delta = round(trv - target, 1) if trv is not None and target is not None and trv > target else 0.0
        return {
            "forecast_suppression": f"{z.get('forecast_suppression', 0)}%",
            "preheat_time":         f"{z.get('preheat_minutes', 0)} min",
            # "learning_confidence" is the old name of the maturity value, kept for automations.
            "learning_confidence":  f"{self.coordinator.learning_status_snapshot().get('maturity_pct', 0.0)}%",
            "learning_maturity":    self.coordinator.learning_status_snapshot().get("maturity_pct", 0.0),
            "learning_state":       self.coordinator.learning_status_snapshot().get("overall"),
            "weather_correction":   z.get("weather_offset"),
            "outdoor_temperature":  z.get("outdoor_temp"),
            "trv_setpoint":         trv,
            "boost_delta":          f"+{boost_delta}°C" if boost_delta > 0 else "0°C",
            "observation_mode":     not self.coordinator._active_control,
            "window_open":          bool(z.get("window_open", False)),
            "summer_mode":          self.coordinator._is_summer,
            "heating_failure":      self.coordinator._heating_failure_notified,
            "override_active":      bool(z.get("override_active", False)),
            "override_temp":        z.get("override_temp"),
            "override_schedule_period": self.coordinator._override_schedule_period,
            "preheat_active":       bool(z.get("preheat_active", False)),
            "device_batteries":     self._get_device_batteries(),
            "heating_activity":     z.get("heating_activity"),
        }

    # ── Steuerung ────────────────────────────────────────────────────

    async def async_set_temperature(self, **kwargs: Any) -> None:
        """Zieltemperatur manuell setzen (Override)."""
        temp = kwargs.get(ATTR_TEMPERATURE)
        if temp is None:
            return
        self.coordinator.set_override(float(temp))
        self.async_write_ha_state()
        self.coordinator.note_cycle_trigger(CYCLE_TARGET)
        await self.coordinator.async_request_refresh()

    async def async_set_hvac_mode(self, hvac_mode: HVACMode) -> None:
        """Aktive Steuerung ein- oder ausschalten."""
        active = hvac_mode == HVACMode.HEAT
        self.coordinator.set_active_control(active)
        self.async_write_ha_state()
        await self.coordinator.async_refresh_after_change(CYCLE_SWITCH)

    async def async_turn_on(self) -> None:
        await self.async_set_hvac_mode(HVACMode.HEAT)

    async def async_turn_off(self) -> None:
        await self.async_set_hvac_mode(HVACMode.OFF)

    async def async_set_preset_mode(self, preset_mode: str) -> None:
        """Heizmodus wechseln (Auto, Komfort, Nacht, Abwesend, Urlaub)."""
        mode = PRESET_TO_MODE.get(preset_mode, HEATING_MODE_AUTO)
        self.coordinator.set_mode(mode)
        self.async_write_ha_state()
        self.coordinator.note_cycle_trigger(CYCLE_MODE)
        await self.coordinator.async_request_refresh()

