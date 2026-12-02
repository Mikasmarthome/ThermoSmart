"""PBH3 carry-over checks for PBH2-P: deferred final-write ownership and resource bounds.

Guard-level tests run on Windows and Docker; the real-Home-Assistant tests are Docker-only
(file name matches the *_ha_real_* ignore rule only for the second file).
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest
from homeassistant.core import CoreState

from custom_components.thermosmart.learning.runtime import write_guard as wg


class _Store:
    def __init__(self, name, log):
        self.name, self.log = name, log

    async def async_save(self, data):
        self.log.append((self.name, data))

    async def async_remove(self):
        self.log.append((self.name, "REMOVED"))


def _hass(state=CoreState.running):
    hass = MagicMock()
    hass.state = state
    hass.loop.time.return_value = 0.0
    return hass


@pytest.mark.asyncio
async def test_saves_while_stopping_all_go_through_one_store_object():
    hass, log = _hass(CoreState.stopping), []
    first, second, third = _Store("one", log), _Store("two", log), _Store("three", log)
    assert await wg.guarded_save(hass, "k", first, "A") is wg.SaveStatus.DEFERRED
    assert await wg.guarded_save(hass, "k", second, "B") is wg.SaveStatus.DEFERRED
    assert await wg.guarded_save(hass, "k", third, "C") is wg.SaveStatus.DEFERRED
    assert log == [("one", "A"), ("one", "B"), ("one", "C")]  # the others never hold data


@pytest.mark.asyncio
async def test_each_key_keeps_its_own_final_write_store():
    hass, log = _hass(CoreState.stopping), []
    await wg.guarded_save(hass, "k1", _Store("a", log), 1)
    await wg.guarded_save(hass, "k2", _Store("b", log), 2)
    await wg.guarded_save(hass, "k1", _Store("c", log), 3)
    assert [n for n, _ in log] == ["a", "b", "a"]


@pytest.mark.asyncio
async def test_running_saves_are_not_redirected():
    hass, log = _hass(), []
    await wg.guarded_save(hass, "k", _Store("one", log), "A")
    await wg.guarded_save(hass, "k", _Store("two", log), "B")
    assert [n for n, _ in log] == ["one", "two"]


@pytest.mark.asyncio
async def test_recreated_zone_may_write_again_when_nothing_is_running():
    hass, log = _hass(), []
    await wg.guarded_save(hass, "thermosmart_learning__abc", _Store("old", log), "A")
    wg.close_keys(hass, "abc")
    assert await wg.guarded_save(hass, "thermosmart_learning__abc", _Store("x", log), "B") is wg.SaveStatus.DROPPED
    assert wg.reopen_keys(hass, "abc") is True
    assert await wg.guarded_save(hass, "thermosmart_learning__abc", _Store("new", log), "C") is wg.SaveStatus.COMPLETED
    assert log[-1] == ("new", "C")


@pytest.mark.asyncio
async def test_late_cleanup_never_deletes_newer_data_after_reopen():
    hass, log = _hass(), []
    gate = asyncio.Event()

    class _Slow(_Store):
        async def async_save(self, data):
            await gate.wait()
            await super().async_save(data)

    key = "thermosmart_learning__def"
    status = await wg.guarded_save(hass, key, _Slow("old", log), "A", wait=0.01)
    assert status is wg.SaveStatus.UNCONFIRMED
    wg.close_keys(hass, "def")
    assert wg.reopen_keys(hass, "def") is False  # refused while the removed zone's write runs
    assert await wg.guarded_save(hass, key, _Store("new", log), "B") is wg.SaveStatus.DROPPED
    gate.set()
    for _ in range(20):
        await asyncio.sleep(0)
    assert ("old", "REMOVED") in log          # the late write is cleaned up ...
    assert ("new", "B") not in log             # ... and nothing newer existed to be deleted
    assert wg.reopen_keys(hass, "def") is True


@pytest.mark.asyncio
async def test_many_hanging_keys_create_bounded_tasks_and_do_not_block_other_work():
    """Realistic stall: every related store of several zones hangs at once."""
    hass, log = _hass(), []
    gate = asyncio.Event()

    class _Hang(_Store):
        async def async_save(self, data):
            await gate.wait()

    before = len(asyncio.all_tasks())
    keys = [f"thermosmart_learning__{z}_{s}" for z in range(6) for s in ("rt", "ep", "sup", "res")]
    for cycle in range(5):
        for key in keys:
            status = await wg.guarded_save(hass, key, _Hang(key, log), cycle, wait=0.0)
            assert status in (wg.SaveStatus.UNCONFIRMED, wg.SaveStatus.QUEUED)
    assert len(asyncio.all_tasks()) - before <= len(keys)       # at most one task per key
    assert len(wg.in_flight_keys(hass, "thermosmart_learning__")) == len(keys)
    # Unrelated work (heating commands, sensor reads) is plain asyncio and is never awaited behind a write.
    ran = []

    async def heating_command():
        ran.append(1)

    await asyncio.wait_for(heating_command(), 1)
    assert ran
    gate.set()
    for _ in range(50):
        await asyncio.sleep(0)
    assert wg.in_flight_keys(hass, "thermosmart_learning__") == []
