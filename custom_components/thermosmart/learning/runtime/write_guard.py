"""Serialised, bounded and honest storage writes for the Learning stores (PBH2-P).

Home Assistant's ``Store.async_save`` has three properties the Learning code must
not ignore:

* Each ``Store`` *object* has its own write lock, so two objects for the same
  key (an unloaded and a replacement session) can write at the same time.
* While Home Assistant is stopping, ``async_save`` only remembers the data for the
  final-write stage and returns at once. Nothing is on disk yet.
* A write that hangs keeps the awaiting caller waiting for ever.

This module sits between the Learning code and ``Store.async_save``:

* **One write per key.** The write runs as a task owned by a slot (one slot per
  store key and Home Assistant instance). While it runs no second write to that
  key starts, whichever session asks. A caller that finds a write running gets
  ``QUEUED`` and keeps its data dirty; nothing is stored in a queue, so nothing
  can pile up or be written late out of order.
* **Bounded waiting, never cancelling.** A caller waits a limited time for its own
  write. If the write is slower it keeps running and the caller gets
  ``UNCONFIRMED``. Cancelling would not stop the storage thread and would allow
  an overlapping write.
* **Honest status.** ``COMPLETED`` only means ``Store.async_save`` returned
  without error. ``DEFERRED`` means Home Assistant took the data for its final
  write. Failures raise. Home Assistant itself logs and swallows file write
  errors, so ``COMPLETED`` is not proof of a durable file.
* **Removal.** After a zone is removed no further write starts, and a write that
  was still running is followed by one more delete so the file does not come back.
"""
from __future__ import annotations

import asyncio
import logging
import weakref
from enum import Enum
from typing import Any, Optional

_LOGGER = logging.getLogger(__name__)

# How long a periodic save (inside a control cycle) waits for its own write.
PERIODIC_WAIT_SECONDS: float = 1.0
# How long an unload or shutdown flush waits (for a running write and its own).
# Shorter than the entry unload bound in ``__init__.py`` so the flush ends first.
FLUSH_WAIT_SECONDS: float = 25.0
# After a wait ran out, periodic saves of other keys do not wait again for this long.
STALL_MEMORY_SECONDS: float = 60.0


class SaveStatus(Enum):
    COMPLETED = "completed"      # Store.async_save returned without error
    DEFERRED = "deferred"        # HA is stopping: data kept for the final-write stage
    QUEUED = "queued"            # another write to this key is running; nothing was started
    UNCONFIRMED = "unconfirmed"  # own write started, still running; it is owned by the slot
    DROPPED = "dropped"          # the zone was removed; no write was started


class _Slot:
    __slots__ = ("task", "closed", "store", "scope", "stop_store")

    def __init__(self, scope: "_Scope") -> None:
        self.task: Optional[asyncio.Future] = None
        self.closed = False
        self.store: Any = None
        # The ONE Store object that holds this key's data for Home Assistant's final write.
        self.stop_store: Any = None
        self.scope = scope


class _Scope:
    __slots__ = ("slots", "stalled_at", "closed_tokens")

    def __init__(self) -> None:
        self.slots: dict[str, _Slot] = {}
        self.stalled_at: Optional[float] = None
        self.closed_tokens: set[str] = set()


_SCOPES: "weakref.WeakKeyDictionary[Any, _Scope]" = weakref.WeakKeyDictionary()


def _scope(hass: Any) -> _Scope:
    try:
        scope = _SCOPES.get(hass)
        if scope is None:
            scope = _SCOPES[hass] = _Scope()
        return scope
    except TypeError:  # not weak-referenceable (test double): no shared state
        return _Scope()


def _is_stopping(hass: Any) -> bool:
    try:
        from homeassistant.core import CoreState
        return getattr(hass, "state", None) is CoreState.stopping
    except Exception:
        return False


def _now(hass: Any) -> float:
    try:
        return float(hass.loop.time())
    except Exception:
        return 0.0


def write_in_flight(hass: Any, key: str) -> bool:
    slot = _scope(hass).slots.get(key)
    return slot is not None and slot.task is not None and not slot.task.done()


def in_flight_keys(hass: Any, *tokens: str) -> list[str]:
    """Keys with a running write whose name contains one of ``tokens``."""
    return [
        key for key, slot in _scope(hass).slots.items()
        if slot.task is not None and not slot.task.done()
        and any(token and token in key for token in tokens)
    ]


def _retrieve(slot: _Slot, key: str, task: asyncio.Future) -> None:
    """Done callback: never leave a task exception unretrieved, release the slot."""
    if not task.cancelled():
        err = task.exception()
        if err is not None:
            _LOGGER.warning("ThermoSmart: Learning storage write failed (%s)", type(err).__name__)
        else:
            slot.scope.stalled_at = None  # storage answered: waits are bounded normally again
    if slot.task is task:
        slot.task = None
    store, slot.store = slot.store, None
    if slot.closed and store is not None:
        # A zone was removed while this write was running: it may have recreated the file.
        asyncio.ensure_future(_remove_quietly(store))


async def _remove_quietly(store: Any) -> None:
    try:
        await store.async_remove()
    except Exception as err:
        _LOGGER.warning("ThermoSmart: Learning storage cleanup failed (%s)", type(err).__name__)


async def guarded_save(
    hass: Any,
    key: str,
    store: Any,
    data: Any,
    *,
    wait: float = PERIODIC_WAIT_SECONDS,
    wait_running: float = 0.0,
) -> SaveStatus:
    """Write ``data`` to ``store`` under ``key`` with at most one write per key.

    ``wait`` bounds how long to wait for this call's own write, ``wait_running``
    how long to wait for a write that is already running (flush paths only).
    Raises whatever the store raises when its own write fails within ``wait``.
    """
    scope = _scope(hass)
    if any(token in key for token in scope.closed_tokens):
        return SaveStatus.DROPPED
    slot = scope.slots.get(key)
    if slot is None:
        slot = scope.slots[key] = _Slot(scope)
    if slot.closed:
        return SaveStatus.DROPPED
    # Storage stalled a moment ago: nobody waits long again (neither a control cycle nor
    # the remaining stores of an unload); the next attempts just report their status.
    if scope.stalled_at is not None and _now(hass) - scope.stalled_at < STALL_MEMORY_SECONDS:
        wait = 0.0 if wait <= PERIODIC_WAIT_SECONDS else PERIODIC_WAIT_SECONDS
        wait_running = min(wait_running, PERIODIC_WAIT_SECONDS)
    running = slot.task
    if running is not None and not running.done():
        if wait_running <= 0:
            return SaveStatus.QUEUED
        await asyncio.wait({running}, timeout=wait_running)
        if slot.closed:
            return SaveStatus.DROPPED
        if slot.task is not None and not slot.task.done():
            return SaveStatus.QUEUED
    stopping = _is_stopping(hass)
    if stopping:
        # While stopping, Store.async_save only keeps the data for the final-write stage,
        # and every Store OBJECT writes its own copy then - concurrently, in no defined
        # order. The Learning code builds a new Store object per save, so route every
        # deferred save of this key through one object: its latest data is written once.
        if slot.stop_store is None:
            slot.stop_store = store
        store = slot.stop_store
    slot.store = store
    task = asyncio.ensure_future(store.async_save(data))
    slot.task = task
    task.add_done_callback(lambda t: _retrieve(slot, key, t))
    if wait > 0:
        await asyncio.wait({task}, timeout=wait)
    if not task.done():
        scope.stalled_at = _now(hass)
        return SaveStatus.UNCONFIRMED
    task.result()
    return SaveStatus.DEFERRED if stopping else SaveStatus.COMPLETED


def reopen_keys(hass: Any, *tokens: str) -> bool:
    """Allow writes again for a zone that is (re)created with the same id.

    Not while a write of the removed zone is still running: its late cleanup must not
    meet newer data, so the keys stay closed (writes are dropped) until it has ended.
    Returns True when the keys are open.
    """
    scope = _scope(hass)
    for key, slot in scope.slots.items():
        if (slot.task is not None and not slot.task.done()
                and any(token and token in key for token in tokens)):
            return False
    for token in tokens:
        scope.closed_tokens.discard(token)
    for key, slot in scope.slots.items():
        if any(token and token in key for token in tokens):
            slot.closed = False
    return True


def close_keys(hass: Any, *tokens: str) -> list[str]:
    """Refuse further writes for every key containing one of ``tokens`` (zone removal)."""
    scope = _scope(hass)
    scope.closed_tokens.update(token for token in tokens if token)
    closed = []
    for key, slot in scope.slots.items():
        if any(token and token in key for token in tokens):
            slot.closed = True
            closed.append(key)
    return closed
