"""Dispatch accounting: setpoint writes, held and excluded devices, failures (D5a/O1).

Real coordinator cycles (``DispatchingCoordinator`` with the real ``_apply_temperature``
path and mocked HA services) plus unit tests for ``_DispatchStats`` and the decision type.
A device already holding the requested setpoint is accounted as HELD (status
``already_satisfied``), never as a new write nor as ``not_attempted``.
"""
from __future__ import annotations

from custom_components.thermosmart.export import _learning_application_export
from custom_components.thermosmart.learning.privacy import scan_payload
from custom_components.thermosmart.learning.runtime.capture import (
    DecisionType,
)
from custom_components.thermosmart.learning.runtime.ha_integration import (
    _decision_type,
    build_runtime_cycle_input,
)
from custom_components.thermosmart.learning.runtime.lifecycle import LearningRuntimeMode
from custom_components.thermosmart.trv_control import _DispatchStats
from tests.helpers_ha_runtime import (
    FakeStore,
    attach_shadow,
    make_dispatching_coordinator,
)

_TS = "2026-01-12T06:00:00+00:00"


async def _dispatch_cycle(*, indoor="19.5", climate_entities=None, climate_states=None,
                       service_side_effect=None, active=True, cfg=None,
                       mode=LearningRuntimeMode.CONTROL):
    coord = make_dispatching_coordinator(
        {"schedule_enabled": False, **(cfg or {})},
        indoor=indoor, climate_entities=climate_entities, climate_states=climate_states,
        service_side_effect=service_side_effect)
    coord.set_active_control(active)
    shadow = attach_shadow(coord, mode=mode, store=FakeStore())
    await shadow.async_setup()
    coord.data = await coord._async_update_data()
    return coord, _learning_application_export(coord)["dispatch"]


# ── D5a / O1: real-cycle dispatch accounting ──────────────────────────────────

class TestDispatchAccounting:
    async def test_1_single_trv_already_holding_the_target(self):
        # Device already at the requested setpoint (28.0°C) → held, no write.
        coord, b = await _dispatch_cycle(climate_states={"climate.trv_test": {"temperature": 28.0}})
        assert b["dispatch_status"] == "already_satisfied"
        assert b["dispatch_targets_held"] == 1
        assert b["dispatch_targets_total"] == 0            # no new write attempted
        assert b["dispatch_targets_considered"] == 1
        assert b["dispatch_write_issued"] is False
        assert b["service_call_succeeded"] is None
        assert b["requested_state_already_satisfied"] is True
        assert coord._service_calls == []

    async def test_2_single_trv_new_successful_write(self):
        coord, b = await _dispatch_cycle(climate_states={"climate.trv_test": {"temperature": 21.0}})
        assert b["dispatch_status"] == "fully_succeeded"
        assert b["dispatch_targets_total"] == 1
        assert b["dispatch_targets_succeeded"] == 1
        assert b["dispatch_targets_held"] == 0
        assert b["dispatch_write_issued"] is True
        assert b["service_call_succeeded"] is True
        assert len(coord._service_calls) == 1

    async def test_3_service_failure(self):
        coord, b = await _dispatch_cycle(
            climate_states={"climate.trv_test": {"temperature": 21.0}},
            service_side_effect=[IOError("boom")])
        assert b["dispatch_status"] == "failed"
        assert b["dispatch_targets_failed"] == 1
        assert b["dispatch_targets_succeeded"] == 0
        assert b["service_call_succeeded"] is False

    async def test_4_two_trvs_one_held_one_written(self):
        coord, b = await _dispatch_cycle(
            climate_entities=["climate.a", "climate.b"],
            climate_states={"climate.a": {"temperature": 28.0},   # held
                            "climate.b": {"temperature": 21.0}})   # needs write
        assert b["dispatch_targets_considered"] == 2
        assert b["dispatch_targets_held"] == 1
        assert b["dispatch_targets_total"] == 1                # one new write
        assert b["dispatch_targets_succeeded"] == 1
        assert b["dispatch_status"] == "fully_succeeded"       # the write succeeded
        assert b["dispatch_write_issued"] is True
        assert len(coord._service_calls) == 1                  # only the non-held device

    async def test_5_two_trvs_one_success_one_failed(self):
        coord, b = await _dispatch_cycle(
            climate_entities=["climate.a", "climate.b"],
            climate_states={"climate.a": {"temperature": 21.0},
                            "climate.b": {"temperature": 21.0}},
            service_side_effect=[None, IOError("boom")])
        assert b["dispatch_status"] == "partially_succeeded"
        assert b["dispatch_targets_total"] == 2
        assert b["dispatch_targets_succeeded"] == 1
        assert b["dispatch_targets_failed"] == 1
        assert b["dispatch_targets_held"] == 0
        assert b["service_call_succeeded"] is False            # not fully succeeded

    async def test_8_dispatch_unavailable(self):
        # Active control OFF: the dispatch path does not run.
        coord, b = await _dispatch_cycle(active=False, mode=LearningRuntimeMode.SHADOW)
        assert b["dispatch_attempted"] is False
        assert b["dispatch_status"] == "not_attempted"
        assert b["dispatch_targets_total"] == 0
        assert b["dispatch_targets_held"] == 0
        assert coord._service_calls == []

    async def test_excluded_devices_are_accounted(self):
        # A device with an inactive profile is counted as excluded (privacy-safe
        # reason), not silently dropped. Exercised through the real
        # _apply_temperature actuator path.
        from custom_components.thermosmart.device_profiles import DeviceProfile
        coord = make_dispatching_coordinator(
            {"schedule_enabled": False}, indoor="18.0",
            climate_states={"climate.trv_test": {"temperature": 21.0}})
        coord.set_active_control(True)
        coord._device_profiles = {
            "climate.trv_test": DeviceProfile(identifier="t", display_name="T", is_active=False)}
        stats = await coord._apply_temperature(
            {"climate_entities": ["climate.trv_test"]},
            {"adjusted_target": 21.0, "trv_setpoint": 24.0})
        assert stats.targets_excluded == 1
        assert "profile_inactive" in stats.excluded_reasons
        assert stats.targets_total == 0 and stats.targets_held == 0
        assert stats.status == "not_attempted"              # excluded-only → nothing actionable
        assert coord._service_calls == []


# ── D5a / O1: _DispatchStats unit semantics ───────────────────────────────────

class TestDispatchStats:
    def test_held_is_already_satisfied_not_not_attempted(self):
        s = _DispatchStats()
        s.record_held()
        assert s.status == "already_satisfied"
        assert s.targets_held == 1
        assert s.targets_total == 0
        assert s.considered == 1

    def test_empty_is_not_attempted(self):
        assert _DispatchStats().status == "not_attempted"

    def test_held_plus_write_is_fully_succeeded(self):
        s = _DispatchStats()
        s.record_held()
        s.record(None, effective_c=23.0, entity_id="climate.b")
        assert s.status == "fully_succeeded"
        assert s.considered == 2
        assert s.targets_held == 1
        assert s.targets_total == 1

    def test_excluded_only_is_not_attempted(self):
        s = _DispatchStats()
        s.record_excluded("unsupported")
        assert s.status == "not_attempted"
        assert s.targets_excluded == 1
        assert s.considered == 0

    def test_merge_combines_held_and_excluded(self):
        a = _DispatchStats(); a.record_held()
        bstat = _DispatchStats(); bstat.record_excluded("no_state")
        m = a.merge(bstat)
        assert m.targets_held == 1 and m.targets_excluded == 1
        assert m.status == "already_satisfied"


# ── D4: decision-type attribution ───────────────────

class TestDecisionAttribution:
    def test_preheat_is_preheat(self):
        rec = {"preheat_minutes": 40.0,
               "effective_target": 21.0, "trv_setpoint": 24.0, "current_temp": 18.0}
        assert _decision_type(rec) is DecisionType.PREHEAT
        inp = build_runtime_cycle_input("z", rec, ts_iso=_TS)
        assert inp.controller_decision.preheat_active is True

    def test_normal_heating_is_normal(self):
        rec = {"preheat_minutes": 0,
               "effective_target": 21.0, "trv_setpoint": 21.0, "current_temp": 20.0}
        assert _decision_type(rec) is DecisionType.NORMAL

# ── multi-zone isolation, privacy, diagnostics consistency ────────────────────

class TestIsolationAndPrivacy:
    async def test_13_multi_zone_isolation(self):
        held_coord, held_b = await _dispatch_cycle(
            climate_states={"climate.trv_test": {"temperature": 28.0}})
        write_coord, write_b = await _dispatch_cycle(
            climate_states={"climate.trv_test": {"temperature": 21.0}})
        assert held_b["dispatch_status"] == "already_satisfied"
        assert write_b["dispatch_status"] == "fully_succeeded"
        assert held_coord._last_live_decision is not write_coord._last_live_decision

    async def test_14_privacy_and_diagnostics_consistency(self):
        coord, b = await _dispatch_cycle(
            climate_entities=["climate.a", "climate.b"],
            climate_states={"climate.a": {"temperature": 28.0},
                            "climate.b": {"temperature": 21.0}})
        out = _learning_application_export(coord)
        assert scan_payload(out) == []
        # excluded reasons are bounded enums, never entity IDs
        for r in b["dispatch_excluded_reasons"]:
            assert r in ("profile_inactive", "unsupported", "no_state")
        # considered == held + attempted (internal consistency)
        assert b["dispatch_targets_considered"] == (
            b["dispatch_targets_held"] + b["dispatch_targets_total"])

# ── M3: accounting scope / no double-count across setpoint+valve ──────────────

class TestAccountingScope:
    def test_considered_is_setpoint_scoped(self):
        # The exported considered/held counts come from the SETPOINT stats only
        # (the coordinator uses _sp_stats, never the merged stats, for these), so a
        # valve write for the same TRV cannot inflate them.
        sp = _DispatchStats()
        sp.record_held()   # held via setpoint
        sp.record(None, effective_c=23.0, entity_id="climate.y")  # written via setpoint
        assert sp.considered == 2
        assert sp.targets_held == 1

    def test_merge_sums_each_count_once(self):
        sp = _DispatchStats()
        sp.record_held()
        sp.record_excluded("unsupported")
        vv = _DispatchStats()
        vv.record(None)                                           # a valve write
        m = sp.merge(vv)
        # held/excluded come only from the path that recorded them (no doubling);
        # total is the sum of both paths' write attempts.
        assert m.targets_held == 1
        assert m.targets_excluded == 1
        assert m.targets_total == sp.targets_total + vv.targets_total
