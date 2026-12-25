"""Learning persistence safety (L2 + related stores + stop flush).

Existing Learning data must never be destructively overwritten after an unsuccessful or
incompatible load/restore. A missing file (fresh install) is NOT a failed read; a successful
read is NOT a successful restore; a partially-restored runtime is NOT automatically safe to
persist over the original. Deterministic heating is unaffected throughout.
"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta, timezone

import pytest

from custom_components.thermosmart.learning.runtime.persistence import (
    LoadOutcome,
    PersistenceOrchestrator,
)
from custom_components.thermosmart.learning.runtime.lifecycle import (
    RUNTIME_SCHEMA_VERSION,
    _is_benign_quarantine_error,
)
from custom_components.thermosmart.learning.models.heat_rate import HeatRateBucket
from tests.helpers_ha_runtime import FakeStore, attach_shadow, make_recording_coordinator

_T = "2026-01-01T00:00:00+00:00"
_T2 = "2026-01-01T02:00:00+00:00"   # > max_pending_s later, so a save is due
_ORIGINAL = {"runtime_schema_version": RUNTIME_SCHEMA_VERSION, "le_version": 1,
             "zones": {"z1": {"models": {"heat_rate": {"valuable": "state"}}}}}


# ── A. PersistenceOrchestrator gate (pure) ───────────────────────────────────────

class _Store:
    def __init__(self, *, data=None, fail_load=False, fail_save=False):
        self.data = data
        self.saves = 0
        self._fail_load = fail_load
        self._fail_save = fail_save
    async def async_load(self):
        if self._fail_load:
            raise OSError("read boom")
        return self.data
    async def async_save(self, data):
        if self._fail_save:
            raise OSError("save boom")
        self.data = dict(data)
        self.saves += 1


class TestOrchestratorGate:
    async def test_load_outcome_missing(self):
        o = PersistenceOrchestrator(_Store(data=None))
        assert await o.load() is None
        assert o.load_outcome is LoadOutcome.MISSING and not o.writes_blocked

    async def test_load_outcome_loaded(self):
        o = PersistenceOrchestrator(_Store(data=_ORIGINAL))
        assert await o.load() == _ORIGINAL
        assert o.load_outcome is LoadOutcome.LOADED

    async def test_load_outcome_read_failed_distinct_from_missing(self):
        o = PersistenceOrchestrator(_Store(fail_load=True))
        assert await o.load() is None               # returns None, but...
        assert o.load_outcome is LoadOutcome.READ_FAILED   # ...NOT "missing"

    async def test_blocked_maybe_save_does_not_write(self):
        s = _Store(data=_ORIGINAL)
        o = PersistenceOrchestrator(s)
        await o.load()
        o.block_writes("load_failed")
        o.mark_dirty(_T, important=True)
        await o.maybe_save(_T2, lambda: {"zones": {}})
        assert s.saves == 0 and s.data == _ORIGINAL

    async def test_forced_flush_cannot_bypass_gate(self):
        s = _Store(data=_ORIGINAL)
        o = PersistenceOrchestrator(s)
        o.block_writes("load_failed")
        o.mark_dirty(_T, important=True)
        wrote = await o.flush(_T, lambda: {"zones": {}}, force=True)
        assert wrote is False and s.saves == 0 and s.data == _ORIGINAL
        assert o.blocked_save_attempts == 1

    async def test_blocked_save_not_counted_as_success(self):
        o = PersistenceOrchestrator(_Store(data=_ORIGINAL))
        o.block_writes("schema_incompatible")
        o.mark_dirty(_T)
        await o.flush(_T, lambda: {"zones": {}}, force=True)
        assert o.save_count == 0 and o.health()["save_count"] == 0

    async def test_block_is_idempotent_first_reason_wins(self):
        o = PersistenceOrchestrator(_Store())
        o.block_writes("load_failed")
        o.block_writes("restore_malformed")
        assert o.block_reason == "load_failed"

    async def test_block_not_reopened_within_session(self):
        s = _Store(data=_ORIGINAL)
        o = PersistenceOrchestrator(s)
        o.block_writes("load_failed")
        for _ in range(5):
            o.mark_dirty(_T2, important=True)
            await o.flush(_T2, lambda: {"zones": {}}, force=True)
        assert o.writes_blocked and s.saves == 0

    async def test_fresh_missing_permits_save(self):
        s = _Store(data=None)
        o = PersistenceOrchestrator(s)
        await o.load()
        o.mark_dirty(_T)
        wrote = await o.flush(_T, lambda: {"zones": {"z1": {}}}, force=True)
        assert wrote is True and s.saves == 1


# ── B. Runtime: the six destructive cases + preservation/recovery ────────

async def _controller(store):
    coord = make_recording_coordinator(indoor="19.0")
    sh = attach_shadow(coord, store=store)
    await sh.async_setup()
    return coord, sh


async def _attempt_overwrite(sh):
    """Simulate a model update + every save path after load. Returns nothing; callers
    assert the ORIGINAL store content is untouched."""
    sh.runtime.mark_dirty(important=True)
    await sh.async_save_if_due()
    await sh.async_flush()      # forced flush (unload/shutdown path)


class TestRuntimeDestructiveCases:
    async def test_read_failure_preserves_original(self):
        store = FakeStore(data=dict(_ORIGINAL), fail_load=True)
        _coord, sh = await _controller(store)
        await _attempt_overwrite(sh)
        assert store.saves == 0 and store.data == _ORIGINAL
        h = sh.runtime.health()
        assert h.persistence_writes_blocked and h.persistence_block_reason == "load_failed"
        assert h.storage_load_outcome == "read_failed" and h.restore_outcome == "read_failed"
        assert h.learning_without_persistence is True

    async def test_unsupported_version_read_raise_preserves_original(self):
        # Case 2: an unsupported newer store version that raises on load manifests as a
        # read failure -> preserved + blocked (same contract as a temporary read error).
        store = FakeStore(data=dict(_ORIGINAL), fail_load=True)
        _coord, sh = await _controller(store)
        await _attempt_overwrite(sh)
        assert store.saves == 0 and sh.runtime.health().persistence_writes_blocked

    async def test_unsupported_runtime_schema_preserves_original(self):
        store = FakeStore(data={"runtime_schema_version": 999, "zones": {"z1": {}}})
        _coord, sh = await _controller(store)
        await _attempt_overwrite(sh)
        assert store.saves == 0
        h = sh.runtime.health()
        assert h.persistence_writes_blocked and h.persistence_block_reason == "schema_incompatible"
        assert h.restore_schema_mismatch is True and h.restore_outcome == "schema_incompatible"

    async def test_invalid_zones_structure_preserves_original(self):
        store = FakeStore(data={"runtime_schema_version": RUNTIME_SCHEMA_VERSION, "zones": [1, 2, 3]})
        _coord, sh = await _controller(store)
        await _attempt_overwrite(sh)
        assert store.saves == 0
        h = sh.runtime.health()
        assert h.persistence_writes_blocked and h.persistence_block_reason == "invalid_zones"

    async def test_malformed_models_segment_preserves_original(self):
        store = FakeStore(data={"runtime_schema_version": RUNTIME_SCHEMA_VERSION,
                                "zones": {"z1": {"models": "not-a-mapping"}}})
        _coord, sh = await _controller(store)
        await _attempt_overwrite(sh)
        assert store.saves == 0
        h = sh.runtime.health()
        assert h.persistence_writes_blocked and h.persistence_block_reason == "restore_malformed"
        assert h.restore_errors >= 1

    async def test_malformed_pipeline_segment_preserves_original(self):
        store = FakeStore(data={"runtime_schema_version": RUNTIME_SCHEMA_VERSION,
                                "zones": {"z1": {"pipeline": "not-a-mapping"}}})
        _coord, sh = await _controller(store)
        await _attempt_overwrite(sh)
        assert store.saves == 0
        assert sh.runtime.health().persistence_writes_blocked

    async def test_model_update_through_real_cycle_after_failed_load(self):
        store = FakeStore(data=dict(_ORIGINAL), fail_load=True)
        coord, sh = await _controller(store)
        await coord._async_update_data()   # a real cycle: model update marks dirty
        await sh.async_flush()
        assert store.saves == 0 and store.data == _ORIGINAL

    async def test_fresh_install_persists_normally(self):
        store = FakeStore(data=None)
        coord, sh = await _controller(store)
        h = sh.runtime.health()
        assert not h.persistence_writes_blocked and h.restore_outcome == "fresh_missing"
        sh.runtime.mark_dirty(important=True)
        await sh.async_flush()
        assert store.saves == 1

    async def test_healthy_restore_then_normal_save(self):
        # A valid existing payload restores cleanly and writes are permitted.
        store = FakeStore(data={"runtime_schema_version": RUNTIME_SCHEMA_VERSION,
                                "le_version": 1, "zones": {}})
        coord, sh = await _controller(store)
        h = sh.runtime.health()
        assert not h.persistence_writes_blocked and h.restore_outcome == "ok"
        sh.runtime.mark_dirty(important=True)
        await sh.async_flush()
        assert store.saves == 1

    async def test_recovery_on_later_successful_setup(self):
        # Session 1: read fails -> blocked, original preserved.
        store1 = FakeStore(data=dict(_ORIGINAL), fail_load=True)
        _c1, sh1 = await _controller(store1)
        await _attempt_overwrite(sh1)
        assert store1.saves == 0 and sh1.runtime.health().persistence_writes_blocked
        # Session 2 (reload): a NEW controller whose read now succeeds on a cleanly
        # restorable payload -> normal persistence restored.
        store2 = FakeStore(data={"runtime_schema_version": RUNTIME_SCHEMA_VERSION,
                                 "le_version": 1, "zones": {}})
        _c2, sh2 = await _controller(store2)
        h2 = sh2.runtime.health()
        assert not h2.persistence_writes_blocked and h2.storage_load_outcome == "loaded"
        assert h2.restore_outcome == "ok"
        sh2.runtime.mark_dirty(important=True)
        await sh2.async_flush()
        assert store2.saves == 1

    async def test_deterministic_heating_runs_during_blocked_persistence(self):
        store = FakeStore(data=dict(_ORIGINAL), fail_load=True)
        coord, sh = await _controller(store)
        zone = (await coord._async_update_data())["zone"]
        # Heating control still produces a decision despite blocked persistence.
        assert zone.get("effective_target") is not None
        assert store.saves == 0 and sh.runtime.health().persistence_writes_blocked


# ── C. Quarantine exception safety (§3.A) ─────────────────────────────────────────

class TestQuarantineClassifier:
    def test_accepts_exact_conditioned_bucket_format(self):
        assert _is_benign_quarantine_error("heat_rate:quarantine:non_finite_rate:1")
        assert _is_benign_quarantine_error("heat_loss:quarantine:rate_out_of_range:3")

    def test_rejects_quarantine_summary_and_restore_and_arbitrary(self):
        assert not _is_benign_quarantine_error("heat_rate:quarantine_summary:ValueError")
        assert not _is_benign_quarantine_error("models:restore:ValueError")
        assert not _is_benign_quarantine_error("schema_version_mismatch")
        assert not _is_benign_quarantine_error("zone:restore:AttributeError")
        assert not _is_benign_quarantine_error("")
        assert not _is_benign_quarantine_error("heat_rate:quarantine:bad")        # no count
        assert not _is_benign_quarantine_error("x:quarantine:reason:notanumber")

    async def test_benign_bucket_quarantine_permits_writes_and_preserves_general(self):
        # Build a REAL serialized payload with a valid general bucket + one corrupt
        # conditioned bucket, then load it into a fresh controller. The corrupt bucket is
        # quarantined (benign), general learning is preserved, and writes stay PERMITTED.
        coord0 = make_recording_coordinator(indoor="19.0")
        sh0 = attach_shadow(coord0, store=FakeStore())
        await sh0.async_setup()
        await coord0._async_update_data()                  # create the zone
        zid = sh0._zone
        zr = sh0.runtime._zone(zid)
        model = zr.orchestrator.models["heat_rate"]
        ts = sh0._utcnow_iso()
        good = HeatRateBucket("outdoor:3", 5.0, 20.0, 0.2, 20, ts)
        gen = HeatRateBucket("general", 4.0, 25.0, 0.2, 25, ts)
        model._state = dataclasses.replace(model._state, general=gen,
                                           buckets={"outdoor:3": good}, last_update_ts=ts)
        payload = sh0.runtime._build_payload()
        # Corrupt the conditioned bucket's rate to an out-of-range value (quarantinable).
        payload["zones"][zid]["models"]["heat_rate"]["buckets"]["outdoor:3"][
            "rate_c_per_h"] = 9999.0

        store = FakeStore(data=payload)
        coord = make_recording_coordinator(indoor="19.0")
        sh = attach_shadow(coord, store=store, zone_id=zid)
        await sh.async_setup()
        h = sh.runtime.health()
        assert not h.persistence_writes_blocked           # quarantine is benign -> not blocked
        assert h.restore_outcome == "ok"
        # general learning survived; the corrupt conditioned bucket was dropped.
        m = sh.runtime._zone(zid).orchestrator.models["heat_rate"]
        assert m._state.general.rate_c_per_h == 4.0
        assert "outdoor:3" not in m._state.buckets
        # writes are permitted: a normal save succeeds.
        sh.runtime.mark_dirty(important=True)
        await sh.async_flush()
        assert store.saves >= 1


# ── D. Related stores (episode / support / research) read-failure guard ───────────

class _FakeCaptureStore:
    def __init__(self):
        self.saves = 0
    async def load(self):
        raise OSError("related read boom")
    async def save(self, payload, *, now_utc=None):
        self.saves += 1


class TestRelatedStoreGuards:
    async def test_episode_read_failure_blocks_save(self):
        _coord, sh = await _controller(FakeStore())
        fake = _FakeCaptureStore()
        sh._capture_stores.episodes_store = lambda: fake
        await sh._async_load_episode_history_safe()
        assert sh._episode_store_blocked is True
        sh._episode_save_needed = True
        sh._episode_history = {"e1": {"x": 1}}
        await sh._async_save_episode_history_safe()
        assert fake.saves == 0

    async def test_support_read_failure_blocks_save(self):
        _coord, sh = await _controller(FakeStore())
        fake = _FakeCaptureStore()
        sh._capture_stores.support_critical_events_store = lambda: fake
        await sh._async_load_support_critical_events_safe()
        assert sh._support_events_store_blocked is True
        sh._support_critical_events_save_needed = True
        sh._support_critical_events = {"ev1": {"x": 1}}
        await sh._async_save_support_critical_events_safe(force=True)
        assert fake.saves == 0

    async def test_research_read_failure_blocks_save(self):
        _coord, sh = await _controller(FakeStore())
        fake = _FakeCaptureStore()
        sh._capture_stores.research_daily_store = lambda: fake
        await sh._async_load_research_daily_safe()
        assert sh._research_store_blocked is True
        sh._research_daily_save_needed = True
        sh._research_daily_buckets = {"2026-01-01": {"x": 1}}
        await sh._async_save_research_daily_safe(force=True)
        assert fake.saves == 0


# ── E. stop-flush safety (flush path respects the gate) ───────────────────────

class TestR4StopFlushSafety:
    async def test_stop_flush_blocked_after_failed_load(self):
        # The stop hook calls async_flush(); a blocked session must not overwrite.
        store = FakeStore(data=dict(_ORIGINAL), fail_load=True)
        _coord, sh = await _controller(store)
        sh.runtime.mark_dirty(important=True)
        await sh.async_flush()      # the exact call the STOP listener makes
        assert store.saves == 0 and store.data == _ORIGINAL

    async def test_stop_flush_persists_healthy_dirty_state(self):
        store = FakeStore(data=None)
        _coord, sh = await _controller(store)
        sh.runtime.mark_dirty(important=True)
        await sh.async_flush()
        assert store.saves == 1


# ── F. Multiple zones with independent storage outcomes ───────────────────────────

class TestIndependentZones:
    async def test_failed_zone_does_not_block_another_zones_store(self):
        # Each zone is its own controller/store: a blocked store must not affect another.
        bad = FakeStore(data=dict(_ORIGINAL), fail_load=True)
        _c1, sh_bad = await _controller(bad)
        good = FakeStore(data=None)
        _c2, sh_good = await _controller(good)
        sh_bad.runtime.mark_dirty(important=True)
        await sh_bad.async_flush()
        sh_good.runtime.mark_dirty(important=True)
        await sh_good.async_flush()
        assert bad.saves == 0 and sh_bad.runtime.health().persistence_writes_blocked
        assert good.saves == 1 and not sh_good.runtime.health().persistence_writes_blocked


# ── G. Episode retention covers every stored type ─────────────────────────────────

class TestEpisodeRetentionAllTypes:
    def _outcome(self, end):
        from custom_components.thermosmart.learning.contracts import Regime
        from custom_components.thermosmart.learning.episode_schemas import (
            ControllerKind, EpisodeReason, OutcomeEpisode, Trajectory, TrajectoryPoint,
        )
        points = tuple(TrajectoryPoint(i * 300000, 18.0 + i * 0.5) for i in range(4))
        return OutcomeEpisode(
            episode_id="new", learning_zone_id="lz", decision_id="dec_new",
            episode_schema_version=1, builder_version=1, classifier_version=1,
            start_ts=end - timedelta(minutes=20), end_ts=end, regime=Regime.ACTIVE_HEATING,
            reliability=0.85, start_temp=18.0, end_temp=19.5, target=19.5,
            comfort_tolerance_at_start=0.5, reason=EpisodeReason.REACHED,
            controller=ControllerKind.THERMOSMART,
            trajectory=Trajectory(points=points, max_points=120))

    def test_append_prunes_old_episodes_of_a_type_that_was_not_appended(self):
        from custom_components.thermosmart.learning.storage.capture_registry import (
            build_episode_registry,
        )
        from custom_components.thermosmart.learning.storage.episode_persistence import (
            append_completed_episode,
        )
        now = datetime(2026, 12, 25, 9, 0, tzinfo=timezone.utc)
        stored = {
            "old_cooling": {"episode_type": "passive_cooling",
                            "end_ts": (now - timedelta(days=105)).isoformat()},
            "recent_cooling": {"episode_type": "passive_cooling",
                               "end_ts": (now - timedelta(days=10)).isoformat()},
        }
        result = append_completed_episode(
            {"episodes": stored}, self._outcome(now),
            episode_registry=build_episode_registry(), now_utc=now,
        )
        kept = result.updated_payload["episodes"]
        assert result.pruned_episode_ids == ("old_cooling",)
        assert set(kept) == {"recent_cooling", "new"}
        assert "old_cooling" in stored      # input payload not mutated
