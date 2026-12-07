"""PBH2-P: serialised, bounded and honest Learning writes (pure, no Home Assistant instance).

A fake store whose write the test releases by hand stands in for storage that hangs.
Everything is synchronised with events, never with wall-clock sleeps.
"""
from __future__ import annotations

import asyncio
import gc

import pytest
from homeassistant.core import CoreState

from custom_components.thermosmart.learning.runtime import write_guard
from custom_components.thermosmart.learning.runtime.ha_store import HomeAssistantStoreAdapter
from custom_components.thermosmart.learning.runtime.persistence import (
    PersistenceOrchestrator, SavePolicy)
from custom_components.thermosmart.learning.runtime.write_guard import (
    SaveStatus, close_keys, guarded_save, in_flight_keys, write_in_flight)

KEY = "thermosmart_learning__abc"


class FakeHass:
    def __init__(self):
        self.state = CoreState.running
        self.loop = asyncio.get_running_loop()


class FakeStore:
    """async_save waits for ``release`` (or fails) and records every start and end."""

    def __init__(self, *, hang=True):
        self.hang = hang
        self.release = asyncio.Event()
        self.started: list = []
        self.ended: list = []
        self.running = 0
        self.max_running = 0
        self.removed = 0
        self.fail: Exception | None = None

    async def async_save(self, data):
        self.started.append(data)
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        try:
            if self.hang:
                await self.release.wait()
            if self.fail is not None:
                raise self.fail
            self.ended.append(data)
        finally:
            self.running -= 1

    async def async_remove(self):
        self.removed += 1


async def _turns(n=20):
    for _ in range(n):
        await asyncio.sleep(0)


# ── the guard itself ────────────────────────────────────────────────

async def test_slow_write_is_unconfirmed_and_keeps_running_uncancelled():
    hass, store = FakeHass(), FakeStore()
    status = await guarded_save(hass, KEY, store, {"n": 1}, wait=0.01)
    assert status is SaveStatus.UNCONFIRMED
    assert write_in_flight(hass, KEY)
    store.release.set()
    await _turns()
    assert store.ended == [{"n": 1}]  # not cancelled: it finished
    assert not write_in_flight(hass, KEY)


async def test_only_one_write_per_key_at_any_time():
    hass, store = FakeHass(), FakeStore()
    assert await guarded_save(hass, KEY, store, {"n": 1}, wait=0.01) is SaveStatus.UNCONFIRMED
    other = FakeStore(hang=False)  # a replacement session has its own Store object, same key
    for _ in range(50):
        assert await guarded_save(hass, KEY, other, {"n": 2}) is SaveStatus.QUEUED
    assert other.started == [] and len(store.started) == 1
    store.release.set()
    await _turns()
    assert await guarded_save(hass, KEY, other, {"n": 3}, wait=1) is SaveStatus.COMPLETED
    assert store.max_running == 1 and other.max_running == 1
    assert store.ended == [{"n": 1}] and other.ended == [{"n": 3}]  # strictly one after the other


async def test_keys_do_not_block_each_other():
    hass, slow, fast = FakeHass(), FakeStore(), FakeStore(hang=False)
    assert await guarded_save(hass, KEY, slow, {}, wait=0.01) is SaveStatus.UNCONFIRMED
    # Right after a stall nobody waits for a second store; it is still written, in the
    # background, and the stall memory ends as soon as storage answers.
    other = "thermosmart_learning__other"
    assert await guarded_save(hass, other, fast, {"x": 1}, wait=1) is SaveStatus.UNCONFIRMED
    await _turns()
    assert fast.ended == [{"x": 1}] and not write_in_flight(hass, other)
    assert await guarded_save(hass, other, fast, {"x": 2}, wait=1) is SaveStatus.COMPLETED
    assert write_in_flight(hass, KEY)  # the slow key is untouched by all of this
    slow.release.set()                 # leave no task behind (older test harness checks it)
    await _turns()


async def test_completed_write_reports_completed_and_releases_the_slot():
    hass, store = FakeHass(), FakeStore(hang=False)
    assert await guarded_save(hass, KEY, store, {"n": 1}) is SaveStatus.COMPLETED
    await _turns()
    assert not write_in_flight(hass, KEY)
    assert await guarded_save(hass, KEY, store, {"n": 2}) is SaveStatus.COMPLETED


async def test_failed_write_raises_and_releases_the_slot():
    hass, store = FakeHass(), FakeStore(hang=False)
    store.fail = OSError("disk")
    with pytest.raises(OSError):
        await guarded_save(hass, KEY, store, {})
    await _turns()
    assert not write_in_flight(hass, KEY)
    store.fail = None
    assert await guarded_save(hass, KEY, store, {}) is SaveStatus.COMPLETED


async def test_late_failure_of_an_unconfirmed_write_is_retrieved():
    loop = asyncio.get_running_loop()
    seen = []
    loop.set_exception_handler(lambda _l, ctx: seen.append(ctx))
    try:
        hass, store = FakeHass(), FakeStore()
        store.fail = OSError("late")
        assert await guarded_save(hass, KEY, store, {}, wait=0.01) is SaveStatus.UNCONFIRMED
        store.release.set()
        await _turns()
        gc.collect()
        await _turns()
    finally:
        loop.set_exception_handler(None)
    assert not seen  # "Task exception was never retrieved" would land here
    assert not write_in_flight(hass, KEY)


async def test_home_assistant_stopping_is_reported_as_deferred_not_completed():
    hass, store = FakeHass(), FakeStore(hang=False)
    hass.state = CoreState.stopping
    assert await guarded_save(hass, KEY, store, {}) is SaveStatus.DEFERRED


async def test_stall_makes_the_next_waits_short():
    hass, slow, fast = FakeHass(), FakeStore(), FakeStore()
    assert await guarded_save(hass, KEY, slow, {}, wait=0.01) is SaveStatus.UNCONFIRMED
    # Another key right after: even a flush must not wait the long flush time again.
    loop = asyncio.get_running_loop()
    started = loop.time()
    status = await guarded_save(hass, "thermosmart_learning__b", fast, {},
                                wait=write_guard.FLUSH_WAIT_SECONDS, wait_running=60)
    assert status is SaveStatus.UNCONFIRMED
    assert loop.time() - started < write_guard.PERIODIC_WAIT_SECONDS + 1
    slow.release.set()
    fast.release.set()
    await _turns()


async def test_flush_waits_for_a_running_write_then_writes_once_more():
    hass, store = FakeHass(), FakeStore()
    assert await guarded_save(hass, KEY, store, {"n": 1}, wait=0.01) is SaveStatus.UNCONFIRMED
    flush = asyncio.ensure_future(
        guarded_save(hass, KEY, store, {"n": 2}, wait=5, wait_running=5))
    await _turns()
    assert not flush.done() and len(store.started) == 1  # waits, starts nothing meanwhile
    store.hang = False
    store.release.set()
    assert await asyncio.wait_for(flush, 5) is SaveStatus.COMPLETED
    assert store.ended == [{"n": 1}, {"n": 2}]
    assert store.max_running == 1


async def test_flush_gives_up_on_a_write_that_never_ends_without_second_write():
    hass, store = FakeHass(), FakeStore()
    assert await guarded_save(hass, KEY, store, {}, wait=0.01) is SaveStatus.UNCONFIRMED
    write_guard._scope(hass).stalled_at = None
    status = await guarded_save(hass, KEY, store, {}, wait=0.02, wait_running=0.02)
    assert status is SaveStatus.QUEUED and len(store.started) == 1
    store.release.set()
    await _turns()


async def test_removed_zone_gets_no_new_write_and_a_late_one_is_deleted_again():
    hass, store = FakeHass(), FakeStore()
    assert await guarded_save(hass, KEY, store, {}, wait=0.01) is SaveStatus.UNCONFIRMED
    assert close_keys(hass, "abc") == [KEY]
    assert await guarded_save(hass, KEY, FakeStore(hang=False), {}) is SaveStatus.DROPPED
    # a key that never had a slot is refused as well
    assert await guarded_save(hass, "thermosmart_learning__abc__episodes",
                              FakeStore(hang=False), {}) is SaveStatus.DROPPED
    assert store.removed == 0
    store.release.set()
    await _turns()
    assert store.removed == 1  # the write that was still running did not bring the file back


async def test_closing_an_idle_zone_deletes_nothing_extra():
    hass, store = FakeHass(), FakeStore(hang=False)
    assert await guarded_save(hass, KEY, store, {}) is SaveStatus.COMPLETED
    await _turns()
    close_keys(hass, "abc")
    await _turns()
    assert store.removed == 0


async def test_in_flight_keys_matches_by_zone_token():
    hass, store = FakeHass(), FakeStore()
    await guarded_save(hass, KEY, store, {}, wait=0.01)
    assert in_flight_keys(hass, "abc") == [KEY]
    assert in_flight_keys(hass, "zzz") == []
    store.release.set()
    await _turns()
    assert in_flight_keys(hass, "abc") == []


# ── orchestrator on top of the guard ────────────────────────────────

def _orchestrator(hass, store):
    adapter = HomeAssistantStoreAdapter(hass, "abc", store=store)
    policy = SavePolicy(debounce_s=0, important_debounce_s=0, max_pending_s=0)
    return PersistenceOrchestrator(adapter, policy=policy), adapter


NOW = "2026-01-01T00:00:00+00:00"
LATER = "2026-01-01T00:10:00+00:00"


async def test_confirmed_save_clears_dirty_and_counts():
    hass, store = FakeHass(), FakeStore(hang=False)
    orch, _ = _orchestrator(hass, store)
    orch.mark_dirty(NOW)
    assert await orch.flush(LATER, lambda: {"v": 1})
    assert not orch.dirty and orch.save_count == 1
    assert orch.health()["last_save_status"] == "completed"


async def test_changes_during_a_running_save_are_not_lost():
    hass, store = FakeHass(), FakeStore()
    orch, _ = _orchestrator(hass, store)
    orch.mark_dirty(NOW)
    save = asyncio.ensure_future(orch.flush(LATER, lambda: {"v": 1}))
    await _turns()
    orch.mark_dirty(LATER)  # new learning data while the write runs
    store.hang = False
    store.release.set()
    assert await asyncio.wait_for(save, 5)
    assert orch.dirty  # the finished snapshot does not cover the newer change
    assert orch.save_count == 1


async def test_hanging_write_never_blocks_and_keeps_data_dirty_without_building_payloads():
    hass, store = FakeHass(), FakeStore()
    orch, adapter = _orchestrator(hass, store)
    built = []

    def builder():
        built.append(1)
        return {"v": len(built)}

    orch.mark_dirty(NOW)
    first = await asyncio.wait_for(orch.maybe_save(LATER, builder), 5)
    assert first.value != "none" and orch.dirty and len(built) == 1
    for _ in range(100):  # one control cycle each
        await asyncio.wait_for(orch.maybe_save(LATER, builder), 5)
    assert len(built) == 1 and len(store.started) == 1  # nothing piles up
    health = orch.health()
    assert health["queued_saves"] == 100 and health["last_save_status"] == "queued"
    assert orch.dirty and orch.save_count == 0
    assert orch.warnings.count("save_queued") == 1  # no per-cycle log spam
    store.hang = False
    store.release.set()
    await _turns()
    await orch.maybe_save(LATER, builder)  # storage is back: the dirty data is written
    await _turns()
    assert len(store.ended) >= 1 and not write_in_flight(hass, adapter.key)


async def test_deferred_and_unconfirmed_saves_are_not_reported_as_saved():
    hass, store = FakeHass(), FakeStore(hang=False)
    orch, _ = _orchestrator(hass, store)
    orch.mark_dirty(NOW)
    hass.state = CoreState.stopping
    assert not await orch.flush(LATER, lambda: {})
    assert orch.dirty and orch.save_count == 0
    assert orch.health()["deferred_saves"] == 1
    assert orch.health()["last_save_status"] == "deferred"


async def test_blocked_session_starts_no_write_on_any_path():
    hass, store = FakeHass(), FakeStore(hang=False)
    orch, _ = _orchestrator(hass, store)
    orch.block_writes("load_failed")
    orch.mark_dirty(NOW)
    await orch.maybe_save(LATER, lambda: {})
    assert not await orch.flush(LATER, lambda: {}, force=True)
    assert store.started == [] and orch.dirty


async def test_failed_write_keeps_data_dirty_and_is_retried():
    hass, store = FakeHass(), FakeStore(hang=False)
    store.fail = OSError("x")
    orch, _ = _orchestrator(hass, store)
    orch.mark_dirty(NOW)
    assert not await orch.flush(LATER, lambda: {})
    assert orch.dirty and orch.health()["failed_saves"] == 1
    store.fail = None
    assert await orch.flush(LATER, lambda: {})
    assert not orch.dirty
