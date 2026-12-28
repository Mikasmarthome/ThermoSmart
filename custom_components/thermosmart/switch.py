"""Switch platform für ThermoSmart."""
from __future__ import annotations
import logging

from homeassistant.components.switch import SwitchEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.entity import DeviceInfo, EntityCategory
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.restore_state import (
    ExtraStoredData, RestoredExtraData, RestoreEntity,
)

from .const import (
    DOMAIN, VERSION, DOMAIN_GLOBAL_VACATION, DOMAIN_GLOBAL_DEBUG,
    HEATING_MODE_VACATION,
)
from .coordinator import ThermoSmartCoordinator, async_apply_to_all_zones
from .learning.research_daily_schemas import CYCLE_SWITCH
from .global_entities import async_host_global_entity

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant, entry: ConfigEntry, async_add_entities: AddEntitiesCallback
) -> None:
    cfg = {**entry.data, **entry.options}

    # System-Entry: globale Schalter
    # (Sommer-Override: select.ThermoSmartGlobalSummerSelect)
    if cfg.get("entry_type") == "system":
        async_add_entities([
            ThermoSmartGlobalVacationSwitch(hass, entry),
            ThermoSmartGlobalDebugSwitch(hass, entry),
        ])
        return

    # Zone-Entry: zone-spezifische Schalter
    coordinator: ThermoSmartCoordinator = hass.data[DOMAIN][entry.entry_id]["coordinator"]
    entities = [
        ThermoSmartActiveSwitch(coordinator, entry),
        ThermoSmartLearningSwitch(coordinator, entry),
    ]

    async_add_entities(entities)

    # Backward-Compat: globaler Urlaubsschalter an eine Zone anhängen wenn kein System-Entry
    async_host_global_entity(
        hass, entry, async_add_entities, "global_switches_created",
        lambda: ThermoSmartGlobalVacationSwitch(
            hass, entry,
            session_value=hass.data[DOMAIN].get("global_vacation_override"),
        ),
    )


def _device_info(entry: ConfigEntry) -> DeviceInfo:
    return DeviceInfo(
        identifiers={(DOMAIN, entry.entry_id)},
        name=f"ThermoSmart – {entry.data.get('name', 'Zone')}",
        manufacturer="ThermoSmart",
        model="Self-learning Heating Controller",
        sw_version=VERSION,
        entry_type="service",  # type: ignore[arg-type]
    )


class ThermoSmartActiveSwitch(SwitchEntity, RestoreEntity):
    """Active control switch – default OFF (observation mode)."""
    _attr_has_entity_name = True
    _attr_translation_key = "active_control"
    _attr_icon = "mdi:thermostat-auto"

    def __init__(self, coordinator: ThermoSmartCoordinator, entry: ConfigEntry):
        self._coordinator = coordinator
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}_active_control"
        self._attr_device_info = _device_info(entry)

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        # The switch persists the state across restarts; the coordinator owns it.
        last = await self.async_get_last_state()
        self._coordinator.set_active_control(last is not None and last.state == "on")
        extra = await self.async_get_last_extra_data()
        if extra is not None:
            self._coordinator.handover_restore(extra.as_dict())
        self.async_on_remove(
            self._coordinator.async_add_listener(self._handle_coordinator_update)
        )

    @property
    def extra_restore_state_data(self) -> ExtraStoredData:
        """Handover state, so that a restart or reload can finish or undo it."""
        return RestoredExtraData(self._coordinator.handover_persist())

    @callback
    def _handle_coordinator_update(self) -> None:
        self.async_write_ha_state()

    @property
    def is_on(self) -> bool:
        return self._coordinator._active_control

    @property
    def extra_state_attributes(self) -> dict:
        return {
            "mode": "active_control" if self.is_on else "observation",
        }

    async def async_turn_on(self, **kwargs) -> None:
        self._coordinator.set_active_control(True)
        self.async_write_ha_state()
        await self._coordinator.async_refresh_after_change(CYCLE_SWITCH)

    async def async_turn_off(self, **kwargs) -> None:
        self._coordinator.set_active_control(False)
        self.async_write_ha_state()
        await self._coordinator.async_refresh_after_change(CYCLE_SWITCH)


class ThermoSmartLearningSwitch(SwitchEntity, RestoreEntity):
    """Learning mode switch – default ON."""
    _attr_has_entity_name = True
    _attr_translation_key = "learning"
    _attr_icon = "mdi:brain"

    def __init__(self, coordinator: ThermoSmartCoordinator, entry: ConfigEntry):
        self._coordinator = coordinator
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}_learning"
        self._attr_device_info = _device_info(entry)
        self._is_on = True

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        last = await self.async_get_last_state()
        if last is not None:
            self._is_on = last.state == "on"
        self._coordinator.set_learning_switch(self._is_on)

    @property
    def is_on(self) -> bool:
        return self._is_on

    async def async_turn_on(self, **kwargs) -> None:
        self._is_on = True
        self.async_write_ha_state()
        self._coordinator.set_learning_switch(True)
        await self._coordinator.async_refresh_after_change(CYCLE_SWITCH)

    async def async_turn_off(self, **kwargs) -> None:
        self._is_on = False
        self.async_write_ha_state()
        self._coordinator.set_learning_switch(False)
        await self._coordinator.async_refresh_after_change(CYCLE_SWITCH)


# ── Globale Schalter (domain-weit, steuern alle Zonen) ───────────────────────

def _global_device_info() -> DeviceInfo:
    return DeviceInfo(
        identifiers={(DOMAIN, "global")},
        name="ThermoSmart System",
        manufacturer="ThermoSmart",
        model="Global Control",
        sw_version=VERSION,
    )

def _all_coordinators(hass: HomeAssistant):
    skip = {"global_switches_created"}
    for key, data in hass.data.get(DOMAIN, {}).items():
        if key not in skip and isinstance(data, dict) and data.get("type") != "system":
            if coord := data.get("coordinator"):
                yield coord


class ThermoSmartGlobalVacationSwitch(SwitchEntity, RestoreEntity):
    """Vacation mode – applies to all ThermoSmart zones simultaneously."""
    _attr_has_entity_name = True
    _attr_translation_key = "vacation_mode"
    _attr_icon = "mdi:airplane"
    _attr_unique_id = DOMAIN_GLOBAL_VACATION

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry,
                 session_value: bool | None = None):
        self._hass = hass
        self._attr_device_info = _global_device_info()
        self._session_value = session_value
        self._is_on = False

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        last = await self.async_get_last_state()
        if self._session_value is not None:
            self._is_on = self._session_value
        else:
            self._is_on = last is not None and last.state == "on"
        # Store for coordinators that load after this entity (race condition fix)
        self._hass.data[DOMAIN]["global_vacation_override"] = self._is_on
        if self._is_on:
            zones = _all_coordinators(self._hass)
            if self._session_value is not None:
                # Recreated while running: apply only where the mode is missing,
                # because applying it again discards a manual override.
                zones = [z for z in zones if z._mode != HEATING_MODE_VACATION]
            await self._async_apply(True, zones)

    async def _async_apply(self, active: bool, zones=None) -> None:
        await async_apply_to_all_zones(
            _all_coordinators(self._hass) if zones is None else zones,
            lambda coord: coord.set_vacation_override(active),
        )

    @property
    def is_on(self) -> bool:
        return self._is_on

    @property
    def extra_state_attributes(self) -> dict:
        zones = sum(1 for _ in _all_coordinators(self._hass))
        return {"active_zones": zones}

    async def async_turn_on(self, **kwargs) -> None:
        self._is_on = True
        self._hass.data[DOMAIN]["global_vacation_override"] = True
        self.async_write_ha_state()
        await self._async_apply(True)

    async def async_turn_off(self, **kwargs) -> None:
        self._is_on = False
        self._hass.data[DOMAIN]["global_vacation_override"] = False
        self.async_write_ha_state()
        await self._async_apply(False)


_THERMOSMART_LOGGER_NAME = "custom_components.thermosmart"


class ThermoSmartGlobalDebugSwitch(SwitchEntity, RestoreEntity):
    """Global debug-log switch – sets the ThermoSmart logger to DEBUG at runtime."""
    _attr_has_entity_name = True
    _attr_translation_key = "debug_log"
    _attr_icon = "mdi:bug-outline"
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_unique_id = DOMAIN_GLOBAL_DEBUG

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry):
        self._hass = hass
        self._attr_device_info = _global_device_info()
        self._is_on = False
        self._prev_level: int = logging.NOTSET

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        last = await self.async_get_last_state()
        if last is not None and last.state == "on":
            self._is_on = True
            self._set_debug(True)

    @property
    def is_on(self) -> bool:
        return self._is_on

    async def async_turn_on(self, **kwargs) -> None:
        self._is_on = True
        self._set_debug(True)
        self.async_write_ha_state()

    async def async_turn_off(self, **kwargs) -> None:
        self._is_on = False
        self._set_debug(False)
        self.async_write_ha_state()

    def _set_debug(self, enable: bool) -> None:
        ts_logger = logging.getLogger(_THERMOSMART_LOGGER_NAME)
        if enable:
            self._prev_level = ts_logger.level
            ts_logger.setLevel(logging.DEBUG)
            _LOGGER.info("ThermoSmart System: Debug logging enabled")
        else:
            ts_logger.setLevel(self._prev_level)
            _LOGGER.info("ThermoSmart System: Debug logging disabled")
