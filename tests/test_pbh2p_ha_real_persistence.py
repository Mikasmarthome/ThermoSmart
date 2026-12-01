"""PBH2-P: persistence execution safety through real config-entry lifecycle paths."""
from __future__ import annotations

import asyncio
import re

import pytest
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import CoreState
from homeassistant.helpers.storage import Store

import custom_components.thermosmart as integration
from custom_components.thermosmart.const import DOMAIN
from custom_components.thermosmart.learning.runtime.persistence import SavePolicy
from tests.helpers_pbh2_ha import add_trvs, setup_entry, spin, zone_entry
from tests.test_pbh2_ha_real_lifecycle import _activate, _stale, _unload_all

_KEY = re.compile(r"^thermosmart_learning__[0-9a-f]{16}$")


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations):
    yield


class _Storage:
    """Tracks every Learning ``Store.async_save``; selected keys can hang or fail.

    The gate is always released in ``close`` so a failing test cannot hang its teardown.
    """

    def __init__(self, monkeypatch, *, hang=lambda key: False, fail=lambda key: False):
        self.gate = asyncio.Event()
        self.hang, self.fail = hang, fail
        self.started: list[str] = []
        self.finished: list[str] = []
        self.running: dict[str, int] = {}
        self.max_running: dict[str, int] = {}
        real = Store.async_save
        tracker = self

        async def save(store, data):
            key = store.key
            if not key.startswith("thermosmart_learning"):
                return await real(store, data)
            tracker.started.append(key)
            tracker.running[key] = tracker.running.get(key, 0) + 1
            tracker.max_running[key] = max(
                tracker.max_running.get(key, 0), tracker.running[key])
            try:
                if tracker.hang(key):
                    await tracker.gate.wait()
                if tracker.fail(key):
                    raise OSError("disk full")
                await real(store, data)
                tracker.finished.append(key)
            finally:
                tracker.running[key] -= 1

        monkeypatch.setattr(Store, "async_save", save)

    def close(self):
        self.gate.set()

    def runtime_started(self):
        return [k for k in self.started if _KEY.match(k)]


@pytest.fixture
def storage_factory(monkeypatch):
    made = []

    def make(**kw):
        s = _Storage(monkeypatch, **kw)
        made.append(s)
        return s

    yield make
    for s in made:
        s.close()


def _eager(shadow):
    shadow.runtime._persistence._policy = SavePolicy(
        debounce_s=0, important_debounce_s=0, max_pending_s=0)


async def _setup(hass, name="a"):
    (trv,) = await add_trvs(hass, f"trv_{name}")
    entry = zone_entry(hass, name)
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    shadow = hass.data[DOMAIN][entry.entry_id]["learning_shadow"]
    return trv, entry, coordinator, shadow


async def test_hanging_periodic_storage_never_stalls_heating(hass, storage_factory):
    trv, entry, coordinator, shadow = await _setup(hass)
    storage = storage_factory(hang=lambda key: True)
    _eager(shadow)
    tasks_before = len(asyncio.all_tasks())
    for _ in range(6):
        shadow.runtime.mark_dirty(important=True)
        _stale(trv)
        await asyncio.wait_for(coordinator.async_refresh(), 5)
        assert trv.target_temperature != 15.0  # regulation kept working
    # One write per key in flight, nothing piling up behind it.
    assert len(storage.runtime_started()) == 1
    assert all(v == 1 for v in storage.max_running.values())
    assert len(asyncio.all_tasks()) - tasks_before < 10
    health = shadow.runtime._persistence.health()
    assert health["queued_saves"] + health["unconfirmed_saves"] >= 1
    assert shadow.runtime._persistence.dirty  # not claimed as saved
    await _unload_all(hass, trv)


async def test_changes_during_a_save_stay_dirty(hass, storage_factory):
    trv, entry, coordinator, shadow = await _setup(hass)
    storage = storage_factory(hang=lambda key: True)
    _eager(shadow)
    shadow.runtime.mark_dirty(important=True)
    await asyncio.wait_for(coordinator.async_refresh(), 5)
    storage.gate.set()
    await spin()
    shadow.runtime.mark_dirty(important=True)  # arrives after the write finished
    assert shadow.runtime._persistence.dirty
    await _unload_all(hass, trv)


async def test_related_store_hang_does_not_block_the_runtime_store(
        hass, storage_factory, hass_storage):
    trv, entry, coordinator, shadow = await _setup(hass)
    storage = storage_factory(hang=lambda key: not _KEY.match(key))
    _eager(shadow)
    shadow.runtime.mark_dirty(important=True)
    _stale(trv)
    await asyncio.wait_for(coordinator.async_refresh(), 5)
    await asyncio.wait_for(shadow.async_flush(), 5)
    assert trv.target_temperature != 15.0
    assert storage.runtime_started(), "runtime store must still be written"
    assert any(_KEY.match(k) for k in storage.finished)
    await _unload_all(hass, trv)


async def test_normal_persistence_completes_and_clears_dirty(
        hass, storage_factory, hass_storage):
    trv, entry, coordinator, shadow = await _setup(hass)
    storage = storage_factory()
    shadow.runtime.mark_dirty(important=True)
    await asyncio.wait_for(shadow.async_flush(), 5)
    await spin()
    assert any(_KEY.match(k) for k in hass_storage)
    health = shadow.runtime._persistence.health()
    assert health["last_save_status"] == "completed"
    assert health["queued_saves"] == health["unconfirmed_saves"] == 0
    assert all(v == 1 for v in storage.max_running.values())
    await _unload_all(hass, trv)


async def test_failed_write_is_retried(hass, storage_factory, hass_storage):
    trv, entry, coordinator, shadow = await _setup(hass)
    state = {"fail": True}
    storage = storage_factory(fail=lambda key: state["fail"] and bool(_KEY.match(key)))
    _eager(shadow)
    shadow.runtime.mark_dirty(important=True)
    await asyncio.wait_for(coordinator.async_refresh(), 5)
    assert shadow.runtime._persistence.dirty
    assert shadow.runtime._persistence.health()["failed_saves"] >= 1
    state["fail"] = False
    await asyncio.wait_for(coordinator.async_refresh(), 5)
    await asyncio.wait_for(shadow.async_flush(), 5)
    assert any(_KEY.match(k) for k in hass_storage)
    await _unload_all(hass, trv)


async def test_reload_never_overlaps_writes_of_one_key(hass, storage_factory, monkeypatch):
    monkeypatch.setattr(integration, "LEARNING_UNLOAD_TIMEOUT_SECONDS", 0.2)
    trv, entry, coordinator, shadow = await _setup(hass)
    storage = storage_factory(hang=lambda key: bool(_KEY.match(key)))
    shadow.runtime.mark_dirty(important=True)
    for _ in range(2):
        assert await asyncio.wait_for(
            hass.config_entries.async_unload(entry.entry_id), 10)
        assert await asyncio.wait_for(
            hass.config_entries.async_setup(entry.entry_id), 10)
        await spin()
        new = hass.data[DOMAIN][entry.entry_id]["learning_shadow"]
        assert new.runtime.health().persistence_writes_blocked
        await asyncio.wait_for(new.async_flush(), 10)
    assert all(v == 1 for v in storage.max_running.values())
    assert len(storage.runtime_started()) == 1
    storage.gate.set()
    await hass.async_block_till_done()
    await _unload_all(hass, trv)


async def test_removal_with_pending_write_leaves_no_file(
        hass, storage_factory, hass_storage, monkeypatch):
    monkeypatch.setattr(integration, "LEARNING_UNLOAD_TIMEOUT_SECONDS", 0.2)
    trv, entry, coordinator, shadow = await _setup(hass)
    storage = storage_factory(hang=lambda key: bool(_KEY.match(key)))
    shadow.runtime.mark_dirty(important=True)
    flush = asyncio.ensure_future(shadow.async_flush())  # waits for the hanging write
    await spin()
    assert storage.runtime_started()
    assert await asyncio.wait_for(hass.config_entries.async_remove(entry.entry_id), 10)
    storage.gate.set()
    await asyncio.wait_for(flush, 10)
    await hass.async_block_till_done()
    await spin()
    assert not any(_KEY.match(k) for k in hass_storage), "removed zone's file came back"


async def test_disabled_learning_and_control_start_no_learning_writes(
        hass, storage_factory):
    trv, entry, coordinator, shadow = await _setup(hass)
    await spin()
    coordinator.set_learning_switch(False)
    coordinator.set_active_control(False)
    storage = storage_factory()
    for _ in range(3):
        await asyncio.wait_for(coordinator.async_refresh(), 5)
    await spin()
    assert storage.runtime_started() == []
    await _unload_all(hass, trv)


async def test_unload_during_real_stop_is_bounded_and_defers(
        hass, storage_factory, hass_storage, monkeypatch):
    from homeassistant import core as ha_core
    for name in dir(ha_core):
        if name.endswith("_STAGE_SHUTDOWN_TIMEOUT"):
            monkeypatch.setattr(ha_core, name, 1)
    trv, entry, coordinator, shadow = await _setup(hass)
    storage = storage_factory()
    shadow.runtime.mark_dirty(important=True)
    unload = asyncio.ensure_future(hass.config_entries.async_unload(entry.entry_id))
    await asyncio.wait_for(hass.async_stop(), 30)
    await asyncio.wait_for(unload, 30)
    assert hass.state is CoreState.not_running or hass.state is CoreState.stopped
    assert all(v == 1 for v in storage.max_running.values())
    persistence = shadow.runtime._persistence
    on_disk = any(_KEY.match(k) for k in hass_storage)
    assert on_disk or persistence.dirty, "reported saved but nothing was written"


async def test_periodic_write_still_running_blocks_the_next_session(
        hass, storage_factory):
    """No unfinished-unload marker is involved: the write came from a periodic save."""
    trv, entry, coordinator, shadow = await _setup(hass)
    storage = storage_factory(hang=lambda key: bool(_KEY.match(key)))
    _eager(shadow)
    shadow.runtime.mark_dirty(important=True)
    await asyncio.wait_for(coordinator.async_refresh(), 5)
    assert storage.runtime_started()
    assert await asyncio.wait_for(hass.config_entries.async_unload(entry.entry_id), 30)
    unfinished = hass.data[DOMAIN].get(integration._UNFINISHED_UNLOADS, {})
    assert not unfinished.get(entry.entry_id) or unfinished[entry.entry_id].done()
    assert await asyncio.wait_for(hass.config_entries.async_setup(entry.entry_id), 10)
    await spin()
    new = hass.data[DOMAIN][entry.entry_id]["learning_shadow"]
    assert new.runtime.health().persistence_writes_blocked
    assert new.runtime.health().persistence_block_reason == "previous_write_pending"
    assert all(v == 1 for v in storage.max_running.values())
    storage.gate.set()
    await hass.async_block_till_done()
    await _unload_all(hass, trv)


async def test_unconfirmed_side_store_save_keeps_its_data_dirty(hass, storage_factory):
    trv, entry, coordinator, shadow = await _setup(hass)
    await spin()
    storage = storage_factory(hang=lambda key: not _KEY.match(key))
    shadow._episode_save_needed = True
    await asyncio.wait_for(shadow._async_save_episode_history_safe(), 10)
    assert shadow._episode_save_needed, "an unconfirmed write was treated as saved"
    storage.gate.set()
    await _unload_all(hass, trv)
