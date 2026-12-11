"""The restored Learning switch reaches the first control cycle on a real Home Assistant."""
from __future__ import annotations

import pytest

from custom_components.thermosmart.coordinator import ThermoSmartCoordinator
from tests.helpers_real_ha import add_trvs, call, entity_id, setup_entry, zone_entry


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations):
    yield


@pytest.mark.parametrize("service", ["turn_off", "turn_on"])
async def test_the_first_cycle_after_a_reload_sees_the_switch(hass, monkeypatch, service):
    await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    await call(hass, "switch", service, entity_id(hass, "switch", f"{entry.entry_id}_learning"))
    seen = []
    real = ThermoSmartCoordinator.async_config_entry_first_refresh

    async def probe(self):
        seen.append(self._learning_switch_on)
        await real(self)

    monkeypatch.setattr(ThermoSmartCoordinator, "async_config_entry_first_refresh", probe)
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert seen == [service == "turn_on"]
