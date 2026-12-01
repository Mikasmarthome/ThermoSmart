"""Persistence orchestration for Learning shadow runtime (pure Python core).

Dirty tracking + an explicit, versioned save policy over an INJECTED async store
(duck-typed: ``async_load()`` / ``async_save(dict)``). Storage failures are
isolated and surfaced as warnings — they must never disable heating control.
Store keys stay under the ``thermosmart_le2__`` namespace (the key is chosen by
the injected store; this layer only decides WHEN and WHAT to persist).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Awaitable, Mapping, Optional, Protocol


class SaveTrigger(Enum):
    AUTHORITATIVE_CHANGE = "authoritative_change"
    IMPORTANT_OUTCOME = "important_outcome"
    PERIODIC = "periodic"
    SHUTDOWN = "shutdown"
    NONE = "none"


class LoadOutcome(Enum):
    """PBH1: the DISTINCT outcomes of a storage load, so a confirmed-missing file (a fresh
    install, safe to persist over) is never conflated with a temporary read failure or an
    incompatible payload (both of which must preserve the original)."""

    NOT_LOADED = "not_loaded"   # load() has not run yet
    MISSING = "missing"         # read succeeded, nothing stored -> fresh install
    LOADED = "loaded"           # read succeeded, payload present
    READ_FAILED = "read_failed"  # read raised -> original must be preserved


@dataclass(frozen=True)
class SavePolicy:
    debounce_s: float = 30.0
    max_pending_s: float = 3600.0          # at least hourly while dirty
    important_debounce_s: float = 2.0
    policy_version: int = 1


class AsyncStore(Protocol):
    async def async_load(self) -> Optional[Mapping[str, Any]]: ...
    async def async_save(self, data: Mapping[str, Any]) -> None: ...


@dataclass
class _DirtyState:
    dirty: bool = False
    important: bool = False
    last_save_iso: Optional[str] = None
    first_dirty_iso: Optional[str] = None
    last_dirty_iso: Optional[str] = None
    save_count: int = 0
    failed_saves: int = 0
    dirty_seq: int = 0
    # PBH2-P: outcomes that are NOT a confirmed save (the data stays dirty).
    queued_saves: int = 0
    unconfirmed_saves: int = 0
    deferred_saves: int = 0
    last_save_status: Optional[str] = None


class PersistenceOrchestrator:
    """Decides when to persist; performs isolated saves via the injected store."""

    # Bounded warnings buffer: keeps the most recent N save/load failure
    # markers. Diagnostics/export only ever need "what's failing now", not
    # an unbounded history since process start — a long-running session
    # with a persistent storage fault must not grow this without limit.
    _MAX_WARNINGS = 100

    def __init__(self, store: AsyncStore, *, policy: Optional[SavePolicy] = None) -> None:
        self._store = store
        self._policy = policy or SavePolicy()
        self._s = _DirtyState()
        self._warnings: list[str] = []
        # PBH1 (L2): session write-safety gate. Once blocked, NO save path (periodic,
        # important, forced flush, unload, shutdown) may persist — the gate is checked in
        # _do_save, which every path funnels through, so ``force`` never bypasses it. This
        # preserves the original on-disk payload after a failed/incompatible load or restore.
        self._writes_blocked: bool = False
        self._block_reason: Optional[str] = None
        self._blocked_save_attempts: int = 0
        self._load_outcome: LoadOutcome = LoadOutcome.NOT_LOADED

    @property
    def dirty(self) -> bool:
        return self._s.dirty

    @property
    def warnings(self) -> tuple[str, ...]:
        return tuple(self._warnings)

    @property
    def save_count(self) -> int:
        return self._s.save_count

    @property
    def writes_blocked(self) -> bool:
        return self._writes_blocked

    @property
    def block_reason(self) -> Optional[str]:
        return self._block_reason

    @property
    def load_outcome(self) -> LoadOutcome:
        return self._load_outcome

    @property
    def blocked_save_attempts(self) -> int:
        return self._blocked_save_attempts

    def block_writes(self, reason: str) -> None:
        """PBH1 (L2): block all persistence for this session (preserve the original payload).
        Idempotent — the FIRST reason is kept (the earliest, most-specific cause). Pure flag
        set; never raises, never touches heating control."""
        if not self._writes_blocked:
            self._writes_blocked = True
            self._block_reason = reason
            self._warnings.append(f"writes_blocked:{reason}")
            self._trim_warnings()

    def _trim_warnings(self) -> None:
        if len(self._warnings) > self._MAX_WARNINGS:
            self._warnings = self._warnings[-self._MAX_WARNINGS:]

    def mark_dirty(self, now_iso: str, *, important: bool = False) -> None:
        if not self._s.dirty:
            self._s.first_dirty_iso = now_iso
        self._s.dirty = True
        self._s.dirty_seq += 1
        self._s.last_dirty_iso = now_iso
        if important:
            self._s.important = True

    def decide(self, now_iso: str) -> SaveTrigger:
        if not self._s.dirty:
            return SaveTrigger.NONE
        now = _parse(now_iso)
        last = _parse(self._s.last_save_iso)
        first_dirty = _parse(self._s.first_dirty_iso)
        last_dirty = _parse(self._s.last_dirty_iso)
        p = self._policy
        # hourly safety net while pending
        if first_dirty is not None and now is not None and \
                (now - first_dirty).total_seconds() >= p.max_pending_s:
            return SaveTrigger.PERIODIC
        if self._s.important and last_dirty is not None and now is not None and \
                (now - last_dirty).total_seconds() >= p.important_debounce_s:
            return SaveTrigger.IMPORTANT_OUTCOME
        if last_dirty is not None and now is not None and \
                (now - last_dirty).total_seconds() >= p.debounce_s:
            return SaveTrigger.AUTHORITATIVE_CHANGE
        if last is None and last_dirty is not None and now is not None and \
                (now - last_dirty).total_seconds() >= p.debounce_s:
            return SaveTrigger.AUTHORITATIVE_CHANGE
        return SaveTrigger.NONE

    async def maybe_save(self, now_iso: str, payload_builder) -> SaveTrigger:
        trigger = self.decide(now_iso)
        if trigger is SaveTrigger.NONE:
            return trigger
        await self._do_save(now_iso, payload_builder)
        return trigger

    async def flush(self, now_iso: str, payload_builder, *, force: bool = False) -> bool:
        """Flush pending state (unload/reload/shutdown); isolated on failure.

        With ``force`` the current state is persisted even when not dirty, so open
        builder snapshots survive a graceful reload/restart.
        """
        if not self._s.dirty and not force:
            return False
        return await self._do_save(now_iso, payload_builder, flush=True)

    async def _do_save(self, now_iso: str, payload_builder, *, flush: bool = False) -> bool:
        # PBH1 (L2): the session write gate. Checked BEFORE building or writing the payload,
        # so EVERY save path — periodic, important, authoritative, and a forced flush on
        # unload/reload/shutdown — is covered and ``force`` cannot bypass it. The dirty flag
        # is deliberately left set so a later clean session (new orchestrator) still sees
        # pending state; it simply is not persisted over the preserved original now.
        if self._writes_blocked:
            self._blocked_save_attempts += 1
            self._warnings.append(f"write_blocked:{self._block_reason}")
            self._trim_warnings()
            return False
        guarded = getattr(self._store, "async_save_guarded", None)
        # PBH2-P: a write to this key is already running. Do not build a payload or start a
        # second write; the data stays dirty and the next opportunity retries.
        if guarded is not None and not flush and getattr(self._store, "write_in_flight", False):
            self._note_unconfirmed("queued")
            return False
        seq = self._s.dirty_seq
        try:
            payload = payload_builder()
            if guarded is not None:
                status = await guarded(payload, flush=flush)
            else:
                await self._store.async_save(payload)
                status = None
        except Exception as err:  # storage failure must not break heating
            self._s.failed_saves += 1
            self._s.last_save_status = "failed"
            self._warnings.append(f"save_failed:{type(err).__name__}")
            self._trim_warnings()
            return False
        status_value = getattr(status, "value", None)
        if status_value not in (None, "completed"):
            # Queued, deferred to Home Assistant's final write, unconfirmed or dropped:
            # NOT a confirmed save. The data stays dirty.
            self._note_unconfirmed(status_value)
            return False
        self._s.last_save_status = "completed"
        # Changes that arrived while the write was running are not covered by it.
        if self._s.dirty_seq == seq:
            self._s.dirty = False
            self._s.important = False
            self._s.first_dirty_iso = None
        else:
            self._s.first_dirty_iso = self._s.last_dirty_iso
        self._s.last_save_iso = now_iso
        self._s.save_count += 1
        return True

    def _note_unconfirmed(self, status: str) -> None:
        self._s.last_save_status = status
        if status == "queued":
            self._s.queued_saves += 1
        elif status == "deferred":
            self._s.deferred_saves += 1
        else:
            self._s.unconfirmed_saves += 1
        warning = f"save_{status}"
        if not self._warnings or self._warnings[-1] != warning:  # no per-cycle spam
            self._warnings.append(warning)
            self._trim_warnings()

    async def load(self) -> Optional[Mapping[str, Any]]:
        # PBH1 (L2): distinguish a confirmed-missing file (fresh install, MISSING) from a
        # temporary read failure (READ_FAILED). A read failure must NOT look like "nothing
        # stored yet" — the caller preserves the original and blocks writes in that case.
        try:
            data = await self._store.async_load()
        except Exception as err:
            self._load_outcome = LoadOutcome.READ_FAILED
            self._warnings.append(f"load_failed:{type(err).__name__}")
            self._trim_warnings()
            return None
        self._load_outcome = LoadOutcome.LOADED if data else LoadOutcome.MISSING
        return data

    def health(self) -> dict:
        return {"dirty": self._s.dirty, "important": self._s.important,
                "last_save": self._s.last_save_iso, "save_count": self._s.save_count,
                "failed_saves": self._s.failed_saves, "policy_version": self._policy.policy_version,
                # PBH2-P: saves that were not confirmed (the data stayed dirty).
                "last_save_status": self._s.last_save_status,
                "queued_saves": self._s.queued_saves,
                "unconfirmed_saves": self._s.unconfirmed_saves,
                "deferred_saves": self._s.deferred_saves,
                # PBH1 (L2) persistence-safety observability (privacy-safe slugs only).
                "writes_blocked": self._writes_blocked,
                "block_reason": self._block_reason,
                "load_outcome": self._load_outcome.value,
                "blocked_save_attempts": self._blocked_save_attempts}


def _parse(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
