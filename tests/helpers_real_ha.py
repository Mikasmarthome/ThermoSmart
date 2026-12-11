"""Real Home Assistant harness: real config entries, real climate entity services.

Used by the ``test_*_ha_real_*.py`` lifecycle tests (Linux only). The fake TRVs
are genuine ``ClimateEntity`` objects registered on the climate component, so
every integration command travels through the actual HA service handlers.
"""
from __future__ import annotations

import asyncio
from datetime import timedelta

from homeassistant.components.climate import (
    ClimateEntity,
    ClimateEntityFeature,
    HVACMode,
)
from homeassistant.const import ATTR_TEMPERATURE, UnitOfTemperature
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_fire_time_changed,
)

from custom_components.thermosmart.const import DOMAIN
from tests.helpers import make_zone_config


class FakeTRV(ClimateEntity):
    """A climate device whose commands can be made to hang or fail."""

    _attr_temperature_unit = UnitOfTemperature.CELSIUS
    _attr_hvac_modes = [HVACMode.HEAT, HVACMode.OFF]
    _attr_supported_features = ClimateEntityFeature.TARGET_TEMPERATURE
    _attr_min_temp = 5.0
    _attr_max_temp = 30.0
    _attr_target_temperature_step = 0.5
    _attr_should_poll = False

    def __init__(self, name: str) -> None:
        self.entity_id = f"climate.{name}"
        self._attr_unique_id = f"fake_{name}"
        self._attr_name = name
        self._attr_hvac_mode = HVACMode.HEAT
        self._attr_target_temperature = 15.0
        self._attr_current_temperature = 18.0
        self.calls: list[float] = []
        self.hang = False
        self.fail = False
        self.release = asyncio.Event()
        self.cancelled = 0

    async def async_set_temperature(self, **kwargs) -> None:
        temperature = kwargs[ATTR_TEMPERATURE]
        self.calls.append(temperature)
        if self.fail:
            raise HomeAssistantError("device rejected command")
        if self.hang:
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
        self._attr_target_temperature = temperature
        self.async_write_ha_state()

    async def async_set_hvac_mode(self, hvac_mode) -> None:
        self._attr_hvac_mode = hvac_mode
        self.async_write_ha_state()


async def add_trvs(hass: HomeAssistant, *names: str) -> list[FakeTRV]:
    assert await async_setup_component(hass, "climate", {})
    trvs = [FakeTRV(name) for name in names]
    await hass.data["climate"].async_add_entities(trvs)
    await hass.async_block_till_done()
    return trvs


def set_sensor(hass: HomeAssistant, name: str, value: float) -> None:
    hass.states.async_set(
        f"sensor.{name}", str(value),
        {"unit_of_measurement": "°C", "device_class": "temperature"},
    )


def zone_entry(hass: HomeAssistant, zone: str, *, trvs=None, **overrides) -> MockConfigEntry:
    set_sensor(hass, f"temp_{zone}", 18.0)
    data = make_zone_config(
        name=zone,
        climate_entities=[f"climate.{t}" for t in (trvs or [f"trv_{zone}"])],
        temp_sensors=[f"sensor.temp_{zone}"],
        **overrides,
    )
    entry = MockConfigEntry(
        domain=DOMAIN, data=data, title=zone, entry_id=f"zone_{zone}")
    entry.add_to_hass(hass)
    return entry


async def setup_entry(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    # async_setup of the first entry sets up every entry of the domain.
    from homeassistant.config_entries import ConfigEntryState

    if entry.state is ConfigEntryState.NOT_LOADED:
        assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()


def coordinator_of(hass: HomeAssistant, entry):
    return hass.data[DOMAIN][entry.entry_id]["coordinator"]


def entity_id(hass: HomeAssistant, platform: str, unique_id: str) -> str:
    found = er.async_get(hass).async_get_entity_id(platform, DOMAIN, unique_id)
    assert found, f"no {platform} entity with unique_id {unique_id}"
    return found


async def call(hass: HomeAssistant, domain: str, service: str, entity: str, **data) -> None:
    await hass.services.async_call(
        domain, service, {"entity_id": entity, **data}, blocking=True)


async def advance(hass: HomeAssistant, seconds: float) -> None:
    """Fire HA timers (debouncer, window delays) without real waiting."""
    async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=seconds))
    for _ in range(20):
        await asyncio.sleep(0)


async def spin(turns: int = 50) -> None:
    """Let already-scheduled work run, without waiting for hanging tasks."""
    for _ in range(turns):
        await asyncio.sleep(0)
    await asyncio.sleep(0.05)
    for _ in range(turns):
        await asyncio.sleep(0)
