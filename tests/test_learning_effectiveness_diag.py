"""Diagnostics-only learning-effectiveness surface ( + review fixes).

Covers the read-only diagnostics blocks and the assembled
``learning_effectiveness`` export: empty-state shape, learning-disabled and
UNINITIALIZED-zone handling (accessors never create a zone), privacy
cleanliness, no model-state mutation, and — via real cycles / real event
paths — that the counters actually increment:

  * builder lifecycle events (opened/completed) from a real heating ramp
  * model-update rejection (apply_update declined)
  * multi-zone isolation
  * repeated diagnostics downloads (idempotent)
  * restart/restore: persisted accepted updates vs session-only counters
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from custom_components.thermosmart.export import (
    _learning_effectiveness_export,
    _learning_episode_history_export,
    _learning_health_data,
)
from custom_components.thermosmart.learning.contracts import Regime
from custom_components.thermosmart.learning.episode_schemas import (
    ControllerKind,
    EpisodeReason,
    OutcomeEpisode,
    Trajectory,
    TrajectoryPoint,
)
from custom_components.thermosmart.learning.privacy import scan_payload
from custom_components.thermosmart.learning.runtime import LearningRuntimeConfig, LearningRuntimeMode
from custom_components.thermosmart.learning.builders.base import BuilderAction
from custom_components.thermosmart.learning.runtime.lifecycle import _ZoneRuntime
from tests.helpers import make_coordinator
from tests.helpers_ha_runtime import FakeStore, attach_shadow
from tests.helpers_runtime_scenarios import heating_ramp_then_settle
from tests.helpers_runtime_scenarios import runtime as scenario_runtime
from tests.helpers_runtime_scenarios import step

_MODELS = ("heat_rate", "heat_loss", "afterheat", "outcome", "onset_delay")
_BUILDERS = ("heating", "cooling", "afterheat", "outcome")
_LIFECYCLE_KEYS = {"opened", "completed", "interrupted", "rejected"}


async def _setup(cfg=None, *, init_zone=True):
    coord = make_coordinator(cfg)
    shadow = attach_shadow(coord, mode=LearningRuntimeMode.CONTROL, store=FakeStore())
    await shadow.async_setup()
    if init_zone:
        # Materialise an empty zone runtime, exactly as the first control cycle
        # would — the diagnostics accessors themselves must never create it.
        shadow._runtime._zone(shadow._zone)
    return coord, shadow


# ── empty-state shape (zone initialized, no activity) ────────────────────────

class TestEmptyStateShape:
    async def test_model_detail_lists_all_models_zeroed(self):
        _, shadow = await _setup()
        d = shadow.learning_model_detail_safe()
        assert d["available"] is True
        assert set(d["models"]) == set(_MODELS)
        assert d["counter_scopes"]["accepted_updates"] == "persisted_cumulative"
        assert d["counter_scopes"]["rejected_updates"] == "session_since_restart"
        for e in d["models"].values():
            assert e["accepted_updates"] == 0
            assert e["rejected_updates"] == 0
            assert all(v == 0 for v in e["sample_counts"].values())
            assert e["populated_buckets"] == 0
            assert e["last_update_age_s"] is None

    async def test_builder_lifecycle_all_builders_zeroed(self):
        _, shadow = await _setup()
        b = shadow.builder_lifecycle_safe()
        assert b["available"] is True
        assert set(b["builders"]) == set(_BUILDERS)
        assert b["counter_scope"] == "session_since_restart"
        for counts in b["builders"].values():
            assert set(counts) == _LIFECYCLE_KEYS
            assert all(v == 0 for v in counts.values())

    async def test_preheat_comparison_empty(self):
        _, shadow = await _setup()
        pc = shadow.preheat_comparison_stats_safe()
        assert pc["available"] is True
        assert pc["open_count"] == 0
        assert pc["resolved_count"] == 0
        assert pc["oldest_age_s"] is None
        assert all(v == 0 for v in pc["age_buckets_s"].values())

    async def test_persistence_detail_shape(self):
        _, shadow = await _setup()
        p = shadow.persistence_detail_safe()
        assert p["available"] is True
        assert isinstance(p["save_count"], int)
        assert isinstance(p["dirty"], bool)
        assert p["warnings_count"] == 0


# ── uninitialized zone: accessors must NOT create it ─────────────────────────

class TestUninitializedRuntime:
    async def test_accessors_report_zone_not_initialized_and_create_nothing(self):
        _, shadow = await _setup(init_zone=False)
        assert shadow._zone not in shadow._runtime._zones  # precondition
        for getter in (shadow.learning_model_detail_safe,
                       shadow.builder_lifecycle_safe,
                       shadow.preheat_comparison_stats_safe):
            out = getter()
            assert out["available"] is False
            assert out["reason"] == "zone_not_initialized"
        # the reads themselves must not have materialised the zone
        assert shadow._zone not in shadow._runtime._zones

    async def test_export_block_available_but_zone_blocks_unavailable(self):
        coord, shadow = await _setup(init_zone=False)
        out = _learning_effectiveness_export(coord)
        assert out["available"] is True            # shadow attached
        assert out["models"]["available"] is False  # but zone not initialized
        assert out["models"]["reason"] == "zone_not_initialized"
        assert shadow._zone not in shadow._runtime._zones


# ── real counter increments via real cycles / real event paths ───────────────

class TestRealIncrements:
    def test_builder_lifecycle_counts_from_a_real_heating_ramp(self):
        rt = scenario_runtime()
        heating_ramp_then_settle(rt, zone="lz")
        summary = rt._zones["lz"].pipeline.builder_lifecycle_summary()
        # a heating episode opens during the ramp and closes at the settle edge
        assert summary["heating"]["opened"] >= 1
        assert summary["heating"]["completed"] >= 1

    def test_model_accepted_updates_from_a_real_heating_ramp(self):
        rt = scenario_runtime()
        heating_ramp_then_settle(rt, zone="lz")
        counts = rt._zones["lz"].model_update_counts
        # the heating builder feeds heat_rate / onset_delay
        assert sum(counts.values()) >= 1

    def test_model_rejection_increments_reject_counter(self):
        rt = scenario_runtime()
        rt._zone("lz")  # materialise before stubbing
        zr = rt._zones["lz"]
        # Force heat_rate to decline every completed episode (real apply_update
        # path: ok is False -> model_reject_counts increments). No threshold or
        # update-semantics change — only this test instance's model is stubbed.
        zr.orchestrator.models["heat_rate"].update = \
            lambda episode, context=None: SimpleNamespace(accepted=False)
        heating_ramp_then_settle(rt, zone="lz")
        assert zr.model_reject_counts.get("heat_rate", 0) >= 1
        assert zr.model_update_counts.get("heat_rate", 0) == 0


# ── builder ABORTED (interrupted) and DISCARDED (rejected) real events ───────

def _capture_heating_actions(rt, zone="lz"):
    """Wrap the real heating builder's process() to record the BuilderActions it
    actually emits — the builder's behaviour is unchanged (results pass through)."""
    zr = rt._zone(zone)
    builder = zr.pipeline._builders["heating"]
    orig = builder.process
    actions: list = []

    def _record(inp):
        res = orig(inp)
        actions.append(res.action)
        return res

    builder.process = _record
    return zr, actions


class TestBuilderAbortedAndDiscarded:
    def test_aborted_increments_interrupted_exactly_once(self):
        rt = scenario_runtime()
        zr, actions = _capture_heating_actions(rt)
        # Open a heating episode on a rising ramp, then a window-open step while
        # it is still active -> the builder aborts (real disturbance path).
        seq = [(18.0, True, None), (18.6, True, None), (19.2, True, None),
               (19.8, True, True)]
        for i, (temp, heating, wo) in enumerate(seq):
            step(rt, i, temp, heating=heating, zone="lz", window_open=wo)
        emitted = [a.value for a in actions]
        assert BuilderAction.ABORTED in actions, emitted
        assert sum(1 for a in actions if a is BuilderAction.ABORTED) == 1, emitted
        summary = zr.pipeline.builder_lifecycle_summary()["heating"]
        assert summary["interrupted"] == 1, summary
        # no accidental cross-tally
        assert summary["completed"] == 0, summary
        assert summary["rejected"] == 0, summary

    def test_discarded_increments_rejected_exactly_once(self):
        rt = scenario_runtime()
        zr, actions = _capture_heating_actions(rt)
        # Open a heating episode on a short rise, then drop the temperature with
        # heating off so the regime transitions to passive cooling and the
        # builder closes it — 1-minute steps keep it under the 180 s
        # min_duration, so the close discards (real too-short/sparse path).
        seq = [(18.0, True, None), (18.3, True, None),
               (18.1, False, None), (17.9, False, None)]
        for i, (temp, heating, wo) in enumerate(seq):
            step(rt, i, temp, heating=heating, zone="lz", window_open=wo, step_min=1)
        emitted = [a.value for a in actions]
        assert BuilderAction.DISCARDED in actions, emitted
        assert sum(1 for a in actions if a is BuilderAction.DISCARDED) == 1, emitted
        summary = zr.pipeline.builder_lifecycle_summary()["heating"]
        assert summary["rejected"] == 1, summary
        assert summary["completed"] == 0, summary
        assert summary["interrupted"] == 0, summary


# ── proposed_attempts not capped by the 300-entry ledger buffer ──────────────

# ── multi-zone isolation ─────────────────────────────────────────────────────

class TestMultiZoneIsolation:
    def test_counters_are_per_zone(self):
        rt = scenario_runtime()
        heating_ramp_then_settle(rt, zone="z1")
        # z2 gets a couple of non-heating cycles only
        for i in range(3):
            step(rt, i, 20.0, heating=False, zone="z2")
        z1 = rt._zones["z1"]
        z2 = rt._zones["z2"]
        assert z1.pipeline.builder_lifecycle_summary()["heating"]["opened"] >= 1
        assert z2.pipeline.builder_lifecycle_summary()["heating"]["opened"] == 0
        assert sum(z1.model_update_counts.values()) >= 1
        assert "z1" in rt._zones and "z2" in rt._zones
        assert z1 is not z2


# ── repeated downloads are idempotent (no read-triggered mutation) ───────────

class TestRepeatedDownloads:
    async def test_export_is_stable_across_repeated_reads(self):
        coord, shadow = await _setup()
        heating_ramp_then_settle(shadow._runtime, zone=shadow._zone)
        first = _learning_effectiveness_export(coord)
        second = _learning_effectiveness_export(coord)
        # ages can advance between reads; compare the stable counter sub-blocks.
        assert first["models"]["models"] == second["models"]["models"]
        assert first["builders"] == second["builders"]


# ── restart/restore: persisted accepted vs session-only counters ─────────────

class TestRestartRestore:
    def test_accepted_updates_persist_but_session_counters_reset(self):
        cfg = LearningRuntimeConfig(mode=LearningRuntimeMode.SHADOW)
        src = _ZoneRuntime("lz", cfg)
        src.model_update_counts["heat_rate"] = 5          # persisted
        src.model_reject_counts["heat_rate"] = 3          # session-only
        data = src.serialize()

        dst = _ZoneRuntime("lz", cfg)
        dst.restore(data)
        assert dst.model_update_counts.get("heat_rate") == 5   # survived restart
        assert dst.model_reject_counts == {}                   # reset


# ── learning-disabled ────────────────────────────────────────────────────────

class TestLearningDisabled:
    async def test_gated_blocks_report_disabled(self):
        _, shadow = await _setup()
        shadow._enabled = False
        for getter in (shadow.learning_model_detail_safe,
                       shadow.builder_lifecycle_safe,
                       shadow.preheat_comparison_stats_safe):
            out = getter()
            assert out["available"] is False
            assert out["reason"] == "learning_disabled"


# ── export assembly + privacy + no-mutation ──────────────────────────────────

class TestExportBlock:
    async def test_export_assembles_all_blocks(self):
        coord, _ = await _setup()
        out = _learning_effectiveness_export(coord)
        assert out["available"] is True
        for key in ("models", "builders", "preheat_comparisons", "persistence"):
            assert key in out

    def test_export_without_shadow_is_unavailable(self):
        coord = make_coordinator()
        coord._learning_shadow = None
        out = _learning_effectiveness_export(coord)
        assert out["available"] is False

    async def test_export_is_privacy_clean_with_real_data(self):
        coord, shadow = await _setup()
        heating_ramp_then_settle(shadow._runtime, zone=shadow._zone)
        out = _learning_effectiveness_export(coord)
        assert scan_payload(out) == []

    async def test_collection_does_not_mutate_model_state(self):
        _, shadow = await _setup()
        heating_ramp_then_settle(shadow._runtime, zone=shadow._zone)
        zr = shadow._runtime._zone(shadow._zone)
        before = zr.orchestrator.serialize_models()
        for _ in range(3):  # repeated downloads
            shadow.learning_model_detail_safe()
            shadow.builder_lifecycle_safe()
            shadow.preheat_comparison_stats_safe()
            shadow.persistence_detail_safe()
        after = zr.orchestrator.serialize_models()
        assert before == after


# ── labels that keep the counts from being misread ───────────────────────────

def _outcome(episode_id, *, start=18.0, end=21.0, target=21.0, reason=EpisodeReason.REACHED):
    t0 = datetime.now(timezone.utc) - timedelta(hours=1)
    points = (TrajectoryPoint(0, start), TrajectoryPoint(600000, end))
    return OutcomeEpisode(
        episode_id=episode_id, learning_zone_id="lz", decision_id=f"dec_{episode_id}",
        episode_schema_version=1, builder_version=1, classifier_version=1,
        start_ts=t0, end_ts=t0 + timedelta(minutes=10), regime=Regime.ACTIVE_HEATING,
        reliability=0.85, start_temp=start, end_temp=end, target=target,
        comfort_tolerance_at_start=0.5, reason=reason,
        controller=ControllerKind.THERMOSMART,
        trajectory=Trajectory(points=points, max_points=120))


class TestPreheatComparisonsAreMarkedNotEvaluated:
    @pytest.mark.parametrize("collected", [0, 200])
    async def test_block_and_health_say_not_evaluated(self, collected):
        coord, shadow = await _setup()
        shadow._runtime._zone(shadow._zone).open_comparisons = [
            SimpleNamespace(comparison_type="preheat", actual_outcome=None, created_ts=None)
        ] * collected
        block = _learning_effectiveness_export(coord)["preheat_comparisons"]
        assert block["evaluation_status"] == "not_evaluated"
        assert block["evaluation_note"]
        assert (block["open_count"], block["resolved_count"]) == (collected, 0)
        health = _learning_health_data(coord)
        assert health["open_comparisons"] == collected
        assert health["open_comparisons_status"] == "not_evaluated"
        assert scan_payload(block) == [] and scan_payload(health) == []


class TestReachedButOvershot:
    async def _record(self, *episodes):
        coord, shadow = await _setup()
        for episode in episodes:
            shadow.record_completed_episode_safe(episode)
        return coord, shadow

    async def test_results_are_split_in_export_and_sensor(self):
        coord, shadow = await self._record(
            _outcome("in_band", end=21.5),                                  # exactly at the band edge
            _outcome("heated_past", end=21.6),
            _outcome("warm_room", start=20.0, end=20.0, target=12.0),       # heating had no part in it
            _outcome("not_reached", end=22.0, reason=EpisodeReason.TIMEOUT))
        expected = {"reached_count": 3, "reached_overshot_count": 2,
                    "reached_overshot_started_above_count": 1}
        exported = _learning_episode_history_export(coord, now=datetime.now(timezone.utc))
        assert exported["outcome_results"] == expected
        assert shadow.read_outcome_attributes_safe()["stored_results"] == expected

    @pytest.mark.parametrize(("end", "reason", "overshot"), [
        (21.5, EpisodeReason.REACHED, False),
        (21.6, EpisodeReason.REACHED, True),
        (22.0, EpisodeReason.TIMEOUT, False),
    ])
    async def test_event_carries_the_label_and_keeps_target_reached(self, end, reason, overshot):
        _, shadow = await self._record(_outcome("e", end=end, reason=reason))
        (event,) = [e for e in shadow.support_critical_events_snapshot().values()
                    if e["event_type"] == "outcome_resolved"]
        assert event["details"]["reached_overshot"] is overshot
        assert event["details"]["target_reached"] is (reason is EpisodeReason.REACHED)

    async def test_the_success_metric_is_unchanged(self):
        _, shadow = await self._record(_outcome("e", end=25.0))
        (bucket,) = shadow.research_daily_snapshot().values()
        assert bucket["outcome_success_count"] == 1 and bucket["outcome_failed_count"] == 0

    async def test_unusable_stored_entry_is_reached_but_not_classified(self):
        _, shadow = await _setup()
        shadow._episode_history = {
            "a": {"episode_type": "outcome", "reason": "reached", "target": None},
            "b": "broken",
            "c": {"episode_type": "heating", "reason": "reached"},
        }
        assert shadow.outcome_results_safe() == {
            "reached_count": 1, "reached_overshot_count": 0,
            "reached_overshot_started_above_count": 0}


class TestDisturbanceTallies:
    """Diagnostics only: how long a disturbance blocked learning and what started it."""

    _T0 = datetime(2026, 1, 10, 6, 0, 0, tzinfo=timezone.utc)

    def _snap(self, ts, temp):
        from custom_components.thermosmart.learning.contracts import (
            DataQuality, DecisionId, Measurement,
        )
        from custom_components.thermosmart.learning.runtime.capture import (
            CapturedSnapshot, DecisionType,
        )
        return CapturedSnapshot(
            zone_id="z", ts=ts.isoformat(), decision_id=DecisionId("z:run"), target_c=20.0,
            trv_setpoint_c=20.0, indoor_temp=Measurement(temp, DataQuality.OK),
            indoor_temp_quality=DataQuality.OK, decision_type=DecisionType.NORMAL,
            controller_demand=False, tpi_on=False, preheat_active=False, fallback_active=False,
            window_open=False, heating_failure=False, schedule_comfort_time_utc=None,
            schedule_comfort_temperature_c=None, outdoor_temp=Measurement(5.0, DataQuality.OK),
            valve_opening=None, hvac_action=None, forecast_high=None, fast_indoor_temp=None)

    def test_a_real_jump_between_two_close_cycles_is_recorded_with_its_pair(self):
        from custom_components.thermosmart.learning.runtime.pipeline import RuntimePipeline
        pipe = RuntimePipeline("z")
        times = [self._T0 + timedelta(minutes=5 * i) for i in range(4)]
        for ts in times:
            pipe.process(self._snap(ts, 20.0))
        assert pipe.disturbance_summary() == {}
        extra = times[-1] + timedelta(seconds=10)
        pipe.process(self._snap(extra, 20.6))          # more than 0.5 °C within a minute
        for i in range(1, 4):
            pipe.process(self._snap(extra + timedelta(minutes=5 * i), 20.6))
        jump = pipe.disturbance_summary()["implausible_jump"]
        assert jump["spells"] == 1 and jump["cycles"] == 4
        assert jump["trigger_gap_s"] == 10.0 and jump["trigger_step_c"] == 0.6
        assert jump["last_spell_start"] == extra.isoformat()
        assert jump["longest_spell_s"] == jump["last_spell_s"] == 900.0

    @pytest.mark.parametrize("temps, gap_s, trigger", [
        ([20.5, 21.0, 21.5], 10, (20.0, 1.0)),         # 1.5 °C in 30 s
        ([19.5, 19.0, 18.5], 10, (20.0, -1.0)),
        ([20.3, 20.6], 30, (60.0, 0.6)),
        ([20.5, 21.0], 31, (62.0, 1.0)),               # just over a minute
        ([20.1, 20.2, 20.3], 10, None),                # rounding steps of a warming room
        ([20.1, 20.0, 20.1], 2, None),                 # noise
        ([20.5, 20.0, 20.5], 10, None),                # exactly at the limit
        ([20.5, 21.0, 21.5], 300, None)])              # the same rise in 15 minutes
    def test_a_jump_split_over_close_cycles_pauses_learning(self, temps, gap_s, trigger):
        from custom_components.thermosmart.learning.runtime.pipeline import RuntimePipeline
        pipe = RuntimePipeline("z")
        for i in range(4):
            pipe.process(self._snap(self._T0 + timedelta(minutes=5 * i), 20.0))
        results = [pipe.process(self._snap(
            self._T0 + timedelta(minutes=15, seconds=gap_s * (i + 1)), t)) for i, t in enumerate(temps)]
        assert results[-1].disturbed is (trigger is not None)
        jump = pipe.disturbance_summary().get("implausible_jump")
        assert (jump and (jump["trigger_gap_s"], jump["trigger_step_c"])) == trigger

    def _settling_run(self, cycles, **at):
        """One cycle every 5 minutes; ``at``: snapshot field -> cycles in which it is True."""
        from custom_components.thermosmart.learning.runtime.pipeline import RuntimePipeline
        pipe = RuntimePipeline("z")
        for i in range(cycles):
            pipe.process(replace(self._snap(self._T0 + timedelta(minutes=5 * i), 20.0),
                                 **{field: i in when for field, when in at.items()}))
        return pipe.disturbance_summary()

    def test_the_pause_after_a_sensor_restart_is_counted_with_its_length(self):
        tallies = self._settling_run(12, indoor_discontinuity=[2])
        assert set(tallies) == {"sensor_settling"}
        pause = tallies["sensor_settling"]
        assert pause["spells"] == 1 and pause["cycles"] == 6, "30 minutes, one cycle every 5"
        assert pause["last_spell_start"] == (self._T0 + timedelta(minutes=10)).isoformat()
        assert pause["last_spell_s"] == pause["longest_spell_s"] == 1500.0

    def test_a_second_sensor_restart_prolongs_the_pause_or_starts_another(self):
        pause = self._settling_run(20, indoor_discontinuity=[2, 5])["sensor_settling"]
        assert (pause["spells"], pause["cycles"], pause["longest_spell_s"]) == (1, 9, 2400.0)
        pause = self._settling_run(20, indoor_discontinuity=[2, 11])["sensor_settling"]
        assert (pause["spells"], pause["cycles"], pause["longest_spell_s"]) == (2, 12, 1500.0)

    @pytest.mark.parametrize("field", ["window_open", "heating_failure"])
    def test_another_disturbance_is_not_split_by_the_pause(self, field):
        other = self._settling_run(16, indoor_discontinuity=[4], **{field: range(2, 14)})[field]
        assert (other["spells"], other["cycles"], other["longest_spell_s"]) == (1, 12, 3300.0)

    @pytest.mark.parametrize("gap_s", [0.3, 2, 10])
    @pytest.mark.parametrize("step", [0.1, -0.1])
    def test_a_rounding_step_between_two_close_cycles_does_not_pause_learning(self, gap_s, step):
        """An extra cycle right after a regular one used to block learning for about 10 hours."""
        from custom_components.thermosmart.learning.runtime.pipeline import RuntimePipeline
        pipe = RuntimePipeline("z")
        for i in range(2):
            pipe.process(self._snap(self._T0 + timedelta(minutes=5 * i), 20.0))
        extra = self._T0 + timedelta(minutes=5, seconds=gap_s)
        results = [pipe.process(self._snap(extra, 20.0 + step))]
        for i in range(1, 4):
            results.append(pipe.process(self._snap(extra + timedelta(minutes=5 * i), 20.0 + step)))
        assert not any(r.disturbed for r in results)
        assert pipe.disturbance_summary() == {}
        assert pipe.builder_lifecycle_summary()["outcome"]["completed"] == 1

    async def test_tallies_are_reported_with_the_builder_lifecycle(self):
        _, shadow = await _setup()
        assert shadow.builder_lifecycle_safe()["disturbances"] == {}
