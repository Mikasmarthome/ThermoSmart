"""Carry-over test (real Home Assistant, Docker only): final-write ownership at stop."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest
from homeassistant.core import CoreState
from homeassistant.helpers.storage import Store

from custom_components.thermosmart.learning.storage.stores import (
    EpisodesStore, HomeAssistantStoreFactory,
)


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations):
    yield


async def test_new_store_object_per_save_still_writes_once_and_newest_last(
        hass, hass_storage, monkeypatch):
    from homeassistant import core as ha_core
    for name in dir(ha_core):
        if name.endswith("_STAGE_SHUTDOWN_TIMEOUT"):
            monkeypatch.setattr(ha_core, name, 2)
    physical: list[tuple[str, str]] = []
    running = {"n": 0, "max": 0}
    real = Store._async_handle_write_data

    async def tracked(self, *a, **k):
        if not self.key.startswith("thermosmart_learning"):
            return await real(self, *a, **k)
        running["n"] += 1
        running["max"] = max(running["max"], running["n"])
        physical.append((self.key, (self._data or {}).get("data", {}).get("updated_at_utc", "")))
        await asyncio.sleep(0.01)
        try:
            return await real(self, *a, **k)
        finally:
            running["n"] -= 1

    monkeypatch.setattr(Store, "_async_handle_write_data", tracked)
    factory = HomeAssistantStoreFactory(hass)

    async def _saves(_event):  # during HA's STOP stage: state is already "stopping"
        assert hass.state is CoreState.stopping
        for minute in (1, 2, 3):
            store = EpisodesStore(factory, "zonex")  # as the live code: a NEW object per save
            await store.save({"episodes": {}},
                             now_utc=datetime(2026, 1, 1, 12, minute, tzinfo=timezone.utc))

    hass.bus.async_listen_once("homeassistant_stop", _saves)
    await asyncio.wait_for(hass.async_stop(), 30)
    key = next(k for k in hass_storage if k.startswith("thermosmart_learning"))
    assert hass_storage[key]["data"]["updated_at_utc"] == "2026-01-01T12:03:00Z"
    assert len([p for p in physical if p[0] == key]) == 1, physical
    assert running["max"] <= 1


async def test_concurrent_unload_and_real_stop_one_physical_write_per_key(
        hass, hass_storage, monkeypatch):
    """Real entry, dirty Learning state, unload racing the real HA stop sequence."""
    from homeassistant import core as ha_core
    from custom_components.thermosmart.const import DOMAIN
    from tests.helpers_real_ha import add_trvs
    from tests.test_ha_real_persistence_execution import _setup

    for name in dir(ha_core):
        if name.endswith("_STAGE_SHUTDOWN_TIMEOUT"):
            monkeypatch.setattr(ha_core, name, 3)
    trv, entry, coordinator, shadow = await _setup(hass)
    per_key: dict[str, int] = {}
    running: dict[str, int] = {}
    overlap = []
    real = Store._async_handle_write_data

    async def tracked(self, *a, **k):
        if not self.key.startswith("thermosmart_learning"):
            return await real(self, *a, **k)
        per_key[self.key] = per_key.get(self.key, 0) + 1
        running[self.key] = running.get(self.key, 0) + 1
        if running[self.key] > 1:
            overlap.append(self.key)
        await asyncio.sleep(0.01)
        try:
            return await real(self, *a, **k)
        finally:
            running[self.key] -= 1

    monkeypatch.setattr(Store, "_async_handle_write_data", tracked)
    shadow.runtime.mark_dirty(important=True)
    shadow._episode_save_needed = True
    shadow._research_save_needed = True
    unload = asyncio.ensure_future(hass.config_entries.async_unload(entry.entry_id))
    await asyncio.wait_for(hass.async_stop(), 30)
    await asyncio.wait_for(unload, 30)
    assert overlap == [], overlap
    assert all(n == 1 for n in per_key.values()), per_key   # at most one physical write per key
    runtime_keys = [k for k in per_key if k.count("__") == 1]
    assert runtime_keys, per_key
    for key in per_key:
        assert key in hass_storage, "a counted write must have reached storage"
