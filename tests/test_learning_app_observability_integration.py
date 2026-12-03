"""Phase A — I4: REAL coordinator-cycle integration tests for the learning
APPLICATION observability diagnostic and the restore/health path.

Unlike test_learning_app_observability.py (which feeds manually constructed
LiveDecisionRecord objects), these drive the real coordinator decision + the
real ``_apply_temperature`` actuator path through ``DispatchingCoordinator``
(HA services mocked for success/failure/partial) and then read the diagnostic
back from the coordinator's own post-cycle state. They verify that the
diagnostic faithfully reflects what the live cycle actually did — dispatch
success/failure/partial, held-setpoint no-write, active-control off, learning
off, learned vs deterministic preheat — without the diagnostic itself mutating
any control, ledger or counter state, and that the restore path surfaces
store-load / corrupt-segment / schema-mismatch errors through RuntimeHealth.
"""
from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from custom_components.thermosmart.export import (
    _learning_application_export,
    _learning_health_data,
)
from custom_components.thermosmart.learning.clock import FakeClock
from custom_components.thermosmart.learning.privacy import scan_payload
from custom_components.thermosmart.learning.runtime.lifecycle import (
    LearningRuntimeMode,
    RUNTIME_SCHEMA_VERSION,
)
from tests.helpers import make_state
from tests.helpers_ha_runtime import (
    FakeStore,
    attach_shadow,
    inject_learned_thermal_state,
    make_dispatching_coordinator,
)

_START = datetime(2026, 1, 12, 6, 0, tzinfo=timezone.utc)


async def _run_cycle(*, cfg=None, indoor="19.5", active=True,
                           climate_entities=None, service_side_effect=None,
                           climate_states=None, mode=LearningRuntimeMode.CONTROL):
    """Drive one real coordinator cycle and return (coord, diagnostic)."""
    coord = make_dispatching_coordinator(
        {"schedule_enabled": False, **(cfg or {})}, indoor=indoor,
        climate_entities=climate_entities, climate_states=climate_states,
        service_side_effect=service_side_effect)
    coord.set_active_control(active)
    shadow = attach_shadow(coord, mode=mode, store=FakeStore())
    await shadow.async_setup()
    coord.data = await coord._async_update_data()
    return coord, _learning_application_export(coord)


# ── I4: real dispatch cycles ────────────────────────────────────────────

class TestRealDispatch:
    async def test_successful_dispatch_reports_the_write(self):
        coord, out = await _run_cycle()
        b = out["dispatch"]
        assert b["available"] is True
        assert b["dispatch_attempted"] is True
        assert b["dispatch_path"] == "setpoint"
        assert b["dispatch_status"] == "fully_succeeded"
        assert b["service_call_succeeded"] is True
        assert b["dispatch_write_issued"] is True
        assert b["dispatch_targets_failed"] == 0
        # effective per-device setpoint actually written is exposed
        assert b["dispatch_effective_setpoint_min_c"] is not None
        assert b["heating_effect_confirmed"] is None

    async def test_failed_dispatch_reports_failure_not_success(self):
        coord, out = await _run_cycle(
            service_side_effect=[IOError("boom")])
        b = out["dispatch"]
        assert b["dispatch_attempted"] is True
        assert b["dispatch_status"] == "failed"
        assert b["service_call_succeeded"] is False          # attempted and failed, not null
        assert b["dispatch_targets_failed"] >= 1
        assert b["dispatch_targets_succeeded"] == 0
        assert b["dispatch_failure_reasons"]                 # populated, privacy-safe labels
        assert all(":" not in r or not r.startswith("climate.") for r in b["dispatch_failure_reasons"])
        assert b["heating_effect_confirmed"] is None

    async def test_partial_dispatch_is_distinguished(self):
        coord, out = await _run_cycle(
            climate_entities=["climate.a", "climate.b"],
            service_side_effect=[None, IOError("boom")])
        b = out["dispatch"]
        assert b["dispatch_status"] == "partially_succeeded"
        assert b["service_call_succeeded"] is False          # not fully succeeded
        assert b["dispatch_targets_total"] == 2
        assert b["dispatch_targets_succeeded"] == 1
        assert b["dispatch_targets_failed"] == 1

    async def test_already_held_setpoint_no_write(self):
        # D5a: the device already holds exactly the requested setpoint (28.0 °C), so no
        # new service call is issued and the device is accounted as held.
        coord, out = await _run_cycle(
            climate_states={"climate.trv_test": {"temperature": 28.0}})
        b = out["dispatch"]
        assert b["requested_setpoint_c"] == 28.0              # guards the held-value premise
        assert b["dispatch_attempted"] is True               # the dispatch path DID run
        assert b["dispatch_status"] == "already_satisfied"   # D5a: distinct from not_attempted
        assert b["dispatch_targets_total"] == 0              # no NEW per-device command was queued
        assert b["dispatch_targets_held"] == 1               # ...the device is accounted as held
        assert b["dispatch_targets_considered"] == 1
        assert b["dispatch_write_issued"] is False
        assert b["requested_state_already_satisfied"] is True
        assert b["service_call_succeeded"] is None           # no call attempted -> tri-state null
        assert coord._service_calls == []                    # real path issued nothing
        assert b["heating_effect_confirmed"] is None         # held != physical heating proof

    async def test_active_control_off_no_dispatch_attempted(self):
        coord, out = await _run_cycle(
            active=False,
            mode=LearningRuntimeMode.SHADOW)
        b = out["dispatch"]
        assert b["dispatch_attempted"] is False
        assert b["dispatch_status"] == "not_attempted"
        assert b["dispatch_targets_total"] == 0
        assert b["service_call_succeeded"] is None           # tri-state null: no call attempted
        assert b["dispatch_write_issued"] is False
        assert coord._service_calls == []                    # real path issued nothing

# ── I4: real preheat cycles (learned vs deterministic) ────────────────────────

async def _run_preheat(learned: bool):
    clock = FakeClock(_START)
    coord = make_dispatching_coordinator({"schedule_enabled": False}, indoor="17.5")
    coord._clock = clock
    coord.set_active_control(True)
    shadow = attach_shadow(coord, mode=LearningRuntimeMode.CONTROL, store=FakeStore(),
                           clock=clock)
    await shadow.async_setup()
    if learned:
        inject_learned_thermal_state(shadow)
    coord._resolve_base_target = MagicMock(return_value=17.0)
    coord._minutes_until_next_comfort = lambda cfg: 45.0
    _orig = coord.hass.states.get.side_effect

    def _get(eid):
        if eid == "sensor.test_temp":
            return make_state("17.5")
        return _orig(eid)

    coord.hass.states.get = MagicMock(side_effect=_get)
    zone = {}
    for _ in range(3):           # let last_predictions populate across cycles
        zone = (await coord._async_update_data())["zone"]
        clock.advance(300)
    coord.data = {"zone": zone}
    return zone, _learning_application_export(coord)["preheat"]


class TestRealPreheat:
    async def test_learned_preheat_reported_as_learned(self):
        zone, ph = await _run_preheat(learned=True)
        assert zone["preheat_status"] in ("valid", "valid_hl_prior")
        assert ph["source"] == "learned"
        assert ph["status"] == zone["preheat_status"]        # authoritative passthrough
        # baseline is the coordinator's OWN same-cycle baseline, not recomputed,
        # and the learned selection differs from it (not a mere echo).
        assert ph["baseline_minutes"] == zone["preheat_baseline_minutes"]
        assert ph["selected_minutes"] == zone["preheat_minutes"]
        assert ph["selected_minutes"] != ph["baseline_minutes"]

    async def test_deterministic_preheat_reported_as_baseline(self):
        zone, ph = await _run_preheat(learned=False)
        assert zone["preheat_status"] == "deterministic_baseline"
        assert ph["source"] == "deterministic_baseline"
        assert ph["status"] == "deterministic_baseline"
        assert ph["baseline_minutes"] == zone["preheat_baseline_minutes"]
        # deterministic selection equals the baseline it fell back to
        assert ph["selected_minutes"] == ph["baseline_minutes"]

    async def test_learned_preheat_exposes_no_heat_rate_source(self):
        # R1: a learned preheat must never carry a heat-rate *source* field — the
        # only candidate (LiveDecisionRecord.heat_rate_source) is the TPI
        # coefficient source, not the heat-rate model's, and exposing it risks a
        # self-contradictory block. Assert the field is gone and the remaining
        # keys are exactly the authoritative set.
        zone, ph = await _run_preheat(learned=True)
        assert ph["source"] == "learned"                     # preheat IS learned
        assert "heat_rate_source" not in ph                  # misleading field removed
        assert ph["status"] in ("valid", "valid_hl_prior")
        assert set(ph) == {
            "available", "source", "status", "selected_minutes", "baseline_minutes",
            "onset_delay_source", "calculated", "active_window",
            "conditioned",   # D2-C1c-A: additive conditioned-Preheat observability block
        }


# ── I4: real TPI selection through a cycle ────────────────────────────────────

class TestRealTpi:
    async def test_coef_source_is_authoritative_from_real_cycle(self):
        coord, out = await _run_cycle()
        tpi = out["tpi"]
        assert tpi["available"] is True
        assert tpi["coef_source"] == coord.data["zone"]["tpi_coef_source"]
        assert tpi["coef_int_selected"] == coord.data["zone"]["tpi_coef_int"]
        assert tpi["is_selection_only"] is True

    async def test_coef_step_limit_progression_across_cycles(self):
        # PB4: the learned TPI coef_int override is disabled for control. A trained zone's
        # SELECTED coefficient stays at the configured/default value on every cycle (no
        # learned convergence), the control source is always the deterministic baseline, and
        # the diagnostic never claims the learned override was applied — while the learned
        # read status remains observable in the diag (read_status).
        clock = FakeClock(_START)
        coord = make_dispatching_coordinator({"schedule_enabled": False}, indoor="20.4")
        coord._clock = clock
        coord.set_active_control(True)
        shadow = attach_shadow(coord, mode=LearningRuntimeMode.CONTROL,
                               store=FakeStore(), clock=clock)
        await shadow.async_setup()
        inject_learned_thermal_state(shadow)
        from custom_components.thermosmart.const import TPI_COEF_INT_DEFAULT
        seen = []
        read_states = []
        for _ in range(4):
            zone = (await coord._async_update_data())["zone"]
            coord.data = {"zone": zone}
            tpi = _learning_application_export(coord)["tpi"]
            assert tpi["coef_int_selected"] == zone["tpi_coef_int"]   # still mirrors the zone
            assert zone["tpi_coef_int"] == TPI_COEF_INT_DEFAULT        # default, not learned
            seen.append(tpi["coef_source"])
            read_states.append((zone.get("tpi_coef_diag") or {}).get("read_status"))
            clock.advance(300)
        assert all(s == "deterministic_baseline" for s in seen)   # override never applied
        assert any(rs == "valid_learning" for rs in read_states)  # learning still observable


# ── I4: diagnostics must not mutate control / ledger / counters ───────────────

class TestDiagnosticsAreInert:
    async def test_export_does_not_mutate_or_dispatch(self):
        coord, _ = await _run_cycle()
        shadow = coord._learning_shadow
        before_health = _learning_health_data(coord)
        before_zone = dict(coord.data["zone"])
        before_calls = len(coord._service_calls)
        before_ldr = coord._last_live_decision

        # Repeated downloads are pure reads and byte-identical.
        out1 = _learning_application_export(coord)
        out2 = _learning_application_export(coord)
        assert out1 == out2

        after_health = _learning_health_data(coord)
        assert coord.data["zone"] == before_zone             # recommendation untouched
        assert len(coord._service_calls) == before_calls     # no new actuator write
        assert coord._last_live_decision is before_ldr       # LDR identity unchanged
        # ledger size, model-update counts and restore counters are unchanged
        for key in ("prediction_snapshots", "model_update_total", "model_update_counts",
                    "restore_errors"):
            assert after_health[key] == before_health[key]

    async def test_privacy_clean_on_real_cycle(self):
        coord, out = await _run_cycle(
            climate_entities=["climate.a", "climate.b"],
            service_side_effect=[None, IOError("boom")])
        assert scan_payload(out) == []
        assert scan_payload(_learning_health_data(coord)) == []


# ── I4: multi-zone isolation at the diagnostic level ──────────────────────────

class TestMultiZoneIsolation:
    async def test_two_coordinators_report_independently(self):
        ok_coord, ok_out = await _run_cycle()
        fail_coord, fail_out = await _run_cycle(
            service_side_effect=[IOError("boom")])
        assert ok_out["dispatch"]["dispatch_status"] == "fully_succeeded"
        assert fail_out["dispatch"]["dispatch_status"] == "failed"
        assert ok_out["dispatch"]["service_call_succeeded"] is True
        assert fail_out["dispatch"]["service_call_succeeded"] is False
        # one coordinator's outcome never bleeds into the other's diagnostic
        assert ok_coord._last_live_decision is not fail_coord._last_live_decision


# ── I4: missing / unavailable runtime state through the real path ─────────────

class TestMissingRuntimeState:
    async def test_no_cycle_run_dispatch_unavailable(self):
        # Real coordinator constructed but no decision cycle has run yet:
        # there is no LiveDecisionRecord, so the dispatch block is unavailable
        # (never fabricated) while the overall export still succeeds.
        coord = make_dispatching_coordinator({"schedule_enabled": False}, indoor="19.0")
        assert getattr(coord, "_last_live_decision", None) is None
        out = _learning_application_export(coord)
        assert out["available"] is True
        assert out["dispatch"]["available"] is False
        assert out["dispatch"]["reason"] == "no_decision_record"

    async def test_cycle_without_shadow_still_coherent(self):
        # A real completed cycle with no learning shadow attached still yields a
        # coherent dispatch block (the coordinator builds its own baseline decision
        # record).
        coord = make_dispatching_coordinator({"schedule_enabled": False}, indoor="19.0")
        coord.set_active_control(True)
        coord.data = await coord._async_update_data()
        b = _learning_application_export(coord)["dispatch"]
        assert b["available"] is True
        assert b["heating_effect_confirmed"] is None


# ── I4/I5: restore through the real store + health path ───────────────────────

async def _setup_runtime(store):
    coord = make_dispatching_coordinator({"schedule_enabled": False}, indoor="19.0")
    coord.set_active_control(True)
    shadow = attach_shadow(coord, mode=LearningRuntimeMode.CONTROL, store=store)
    await shadow.async_setup()
    return coord, shadow._runtime


class TestRestoreHealthPath:
    async def test_clean_store_reports_zero_errors(self):
        coord, rt = await _setup_runtime(FakeStore(data=None))
        h = rt.health()
        assert h.restore_errors == 0
        assert h.restore_error_reasons == ()
        assert h.restore_schema_mismatch is False

    async def test_store_load_failure_is_surfaced(self):
        coord, rt = await _setup_runtime(FakeStore(fail_load=True))
        h = rt.health()
        assert h.restore_errors >= 1
        assert any(r.startswith("store:load_failed:") for r in h.restore_error_reasons)
        # the existing persistence warning is preserved (not replaced)
        assert h.storage_warnings >= 1
        assert rt._initialized is True                       # setup stays non-fatal

    async def test_populated_payload_restores_without_errors(self):
        # Round-trip: a payload the runtime itself serialized restores clean.
        coord, rt = await _setup_runtime(FakeStore(data=None))
        payload = rt._build_payload()
        coord2, rt2 = await _setup_runtime(FakeStore(data=payload))
        h = rt2.health()
        assert h.restore_errors == 0
        assert h.restore_schema_mismatch is False

    async def test_corrupt_segment_surfaced_but_isolated(self):
        bad = {"runtime_schema_version": RUNTIME_SCHEMA_VERSION,
               "zones": {"z": {"models": {"heat_rate": "corrupt-state"}}}}
        coord, rt = await _setup_runtime(FakeStore(data=bad))
        h = rt.health()
        assert h.restore_errors >= 1
        assert any("heat_rate" in r for r in h.restore_error_reasons)

    async def test_schema_mismatch_discards_payload(self):
        bad = {"runtime_schema_version": RUNTIME_SCHEMA_VERSION + 999,
               "zones": {"z": {"models": {}}}}
        coord, rt = await _setup_runtime(FakeStore(data=bad))
        h = rt.health()
        assert h.restore_schema_mismatch is True
        assert "schema_version_mismatch" in h.restore_error_reasons

    async def test_health_export_exposes_restore_fields(self):
        coord, rt = await _setup_runtime(FakeStore(fail_load=True))
        hd = _learning_health_data(coord)
        assert hd["restore_errors"] >= 1
        assert any(r.startswith("store:load_failed:") for r in hd["restore_error_reasons"])
        assert scan_payload(hd) == []


# ── R4: the three previously swallowed pending-entry restore error paths ──────

# ── R4: calculated preheat duration vs actual active preheat window ───────────

class TestCalculatedVsActiveWindow:
    async def test_calculated_duration_does_not_imply_active_window(self):
        # A learned preheat duration is CALCULATED (> 0) this cycle, but whether
        # the zone is actually inside a preheat window is reported independently
        # from the coordinator's own ``preheat_active`` flag — the two are never
        # conflated.
        zone, ph = await _run_preheat(learned=True)
        assert ph["calculated"] is True                      # a duration was computed
        assert ph["selected_minutes"] > 0
        # active_window reflects the coordinator's own flag, not "calculated".
        assert ph["active_window"] == bool(zone.get("preheat_active", False))
        assert ph["calculated"] is not None
        # They are distinct keys with distinct meaning.
        assert "calculated" in ph and "active_window" in ph
