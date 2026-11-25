"""Phase D2-C1c-A — conditioned-Preheat decision observability + outdoor freshness.

Observability-only. Asserts the current-cycle diagnostic captures the ACTUAL intermediate
values (never reconstructed from the rounded selected value), distinguishes unavailable
(None) from a real 0.0, never retains stale values across paths, exposes outdoor liveness /
unverified freshness, flows through the real coordinator recommendation into the application
export, stays privacy-clean and finite, isolates export failures, and — crucially — does NOT
change the selected Preheat duration or status versus the D2-C1b baseline (differential
control invariance).
"""
from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import pytest

from custom_components.thermosmart.export import (
    _learning_application_export,
    _preheat_conditioned_block,
)
from custom_components.thermosmart.learning.contracts import PredictionType
from custom_components.thermosmart.learning.models.heat_rate import HeatRateBucket
from custom_components.thermosmart.learning.privacy import scan_payload
from tests.test_conditioned_preheat_d2c1b import (
    _activate,
    _bucket,
    _published,
    _read,
    _setup,
    _ts,
)
from tests.test_learned_state_golden import _zone


def _diag(sh):
    return sh.read_conditioned_preheat_diag()


# ── actual intermediate values on activation (not reconstructed) ──────────────────

class TestActivationCapture:
    async def test_general_conditioned_selected_and_deltas(self):
        # a_general = 3.5/4*60 + 5 = 57.5 ; a_cond(rate 5) = 3.5/5*60 + 5 = 47.0
        # blended = 57.5 + 0.5*(47-57.5) = 52.25 ; bound none ; selected = round(52.25,1)
        _c, sh, clk, _zr = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        minutes, status = _activate(sh, clk)
        d = _diag(sh)
        assert d["available"] is True and d["status"] == "activated"
        assert d["general_preheat_minutes"] == 57.5            # raw a_general, not reconstructed
        assert d["conditioned_preheat_minutes_before_blend"] == 47.0
        assert d["raw_duration_delta_minutes"] == -10.5        # a_cond - a_general
        assert d["applied_duration_delta_minutes"] == -5.25    # a_final - a_general
        assert d["applied_bound"] == "none"
        assert d["selected_outdoor_band"] == 3
        assert d["selected_preheat_minutes"] == minutes        # equals the control return
        assert d["general_heat_rate_c_per_h"] == 4.0
        assert d["conditioned_heat_rate_c_per_h"] == 5.0
        assert d["general_confidence"] == pytest.approx(0.9, abs=0.001)
        assert d["conditioned_confidence"] == pytest.approx(0.855, abs=0.01)
        assert d["conditioned_evidence_count"] == 20

    async def test_general_not_reconstructed_from_selected(self):
        # If general were reconstructed from the rounded selected value it would NOT be the
        # exact raw a_general. Pin both the raw general and the delta that can only come from
        # the un-rounded intermediates.
        _c, sh, clk, _zr = await _setup(buckets={"outdoor:3": _bucket(rate=4.5, n=20)})
        _activate(sh, clk)
        d = _diag(sh)
        a_cond = 3.5 / 4.5 * 60.0 + 5.0
        assert d["general_preheat_minutes"] == 57.5
        assert d["conditioned_preheat_minutes_before_blend"] == pytest.approx(round(a_cond, 3))
        assert d["raw_duration_delta_minutes"] == pytest.approx(round(a_cond - 57.5, 3))

    async def test_lower_bound_delta(self):
        _c, sh, clk, _zr = await _setup(buckets={"outdoor:3": _bucket(rate=12.0, n=20)})
        _activate(sh, clk)
        d = _diag(sh)
        assert d["applied_bound"] == "lower"
        assert d["applied_duration_delta_minutes"] == pytest.approx(-10.0, abs=0.01)

    async def test_upper_bound_delta(self):
        _c, sh, clk, _zr = await _setup(buckets={"outdoor:3": _bucket(rate=1.0, n=20)})
        _activate(sh, clk)
        d = _diag(sh)
        assert d["applied_bound"] == "upper"
        assert d["applied_duration_delta_minutes"] == pytest.approx(15.0, abs=0.01)

    async def test_zero_delta_is_observable_not_none(self):
        # conditioned rate == general rate -> a_cond == a_general -> delta is a REAL 0.0.
        _c, sh, clk, _zr = await _setup(buckets={"outdoor:3": _bucket(rate=4.0, n=20)})
        _activate(sh, clk)
        d = _diag(sh)
        assert d["status"] == "activated"
        assert d["raw_duration_delta_minutes"] == 0.0           # zero, NOT None
        assert d["applied_duration_delta_minutes"] == 0.0


# ── unavailable (None) vs zero; per-path capture; no stale values ─────────────────

class TestPathCapture:
    async def test_stabilizing_has_general_and_conditioned_but_no_blend(self):
        _c, sh, clk, _zr = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        _read(sh, clk)                                          # first obs -> stabilizing
        d = _diag(sh)
        assert d["status"] == "general:stabilizing" and d["available"] is True
        assert d["general_preheat_minutes"] == 57.5
        assert d["conditioned_heat_rate_c_per_h"] == 5.0        # gate 2 passed, captured
        assert d["conditioned_evidence_count"] == 20
        assert d["conditioned_preheat_minutes_before_blend"] is None  # blend not computed
        assert d["raw_duration_delta_minutes"] is None
        assert d["applied_duration_delta_minutes"] is None
        assert d["selected_preheat_minutes"] == pytest.approx(57.5, abs=0.05)

    async def test_cond_gate_captures_conditioned_candidate(self):
        _c, sh, clk, _zr = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=9)})
        _read(sh, clk)
        d = _diag(sh)
        assert d["status"] == "general:cond_gate" and d["available"] is True
        assert d["conditioned_evidence_count"] == 9             # captured even though rejected
        assert d["conditioned_preheat_minutes_before_blend"] is None

    async def test_edge_guard_no_band_no_conditioned(self):
        _c, sh, clk, _zr = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        _read(sh, clk, outdoor=0.3)
        d = _diag(sh)
        assert d["status"] == "general:edge_guard" and d["available"] is True
        assert d["selected_outdoor_band"] is None
        assert d["conditioned_heat_rate_c_per_h"] is None       # gate 2 never reached
        assert d["general_preheat_minutes"] == 57.5

    async def test_activation_then_every_fallback_no_stale(self):
        _c, sh, clk, _zr = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        _activate(sh, clk)
        assert _diag(sh)["status"] == "activated"
        # target_reached early return -> available False, decision fields cleared
        _read(sh, clk, current=20.8, comfort=21.0)
        d = _diag(sh)
        assert d["status"] == "target_reached" and d["available"] is False
        assert d["general_preheat_minutes"] is None
        assert d["conditioned_heat_rate_c_per_h"] is None
        assert d["applied_bound"] is None

    async def test_learning_disabled_available_false(self):
        _c, sh, clk, _zr = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        sh._enabled = False
        sh.read_preheat_minutes_safe(17.5, 21.0, outdoor_temp=2.0, outdoor_source="sensor",
                                     outdoor_last_updated=_ts(clk, 60))
        d = _diag(sh)
        assert d["status"] == "general:disabled" and d["available"] is False
        assert d["general_preheat_minutes"] is None


# ── outdoor liveness + unverified freshness ───────────────────────────────────────

class TestOutdoorObservability:
    async def test_live_fresh_but_unverified(self):
        _c, sh, clk, _zr = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        _activate(sh, clk)
        d = _diag(sh)
        assert d["outdoor_source_available"] is True
        assert d["outdoor_timestamp_liveness"] == "live"
        assert d["outdoor_freshness"] == "ha_state_timestamp"
        assert d["is_verified_fresh"] is False                 # HA liveness != physical freshness

    async def test_stale_timestamp_liveness(self):
        _c, sh, clk, _zr = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        _read(sh, clk, age_s=14400)                            # 4 h old
        d = _diag(sh)
        assert d["status"] == "general:ts_stale"
        assert d["outdoor_timestamp_liveness"] == "stale"
        assert d["is_verified_fresh"] is False

    async def test_missing_source_liveness_na(self):
        _c, sh, clk, _zr = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        _read(sh, clk, source=None)
        d = _diag(sh)
        assert d["status"] == "general:no_source"
        assert d["outdoor_source_available"] is False
        assert d["outdoor_timestamp_liveness"] == "n/a"


# ── differential control invariance (selected duration + status unchanged) ─────────

class TestControlInvariance:
    @pytest.mark.parametrize("rate,exp_minutes,exp_bound", [
        (5.0, 52.25, "none"), (12.0, 47.5, "lower"), (1.0, 72.5, "upper"), (4.0, 57.5, "none")])
    async def test_selected_duration_matches_baseline(self, rate, exp_minutes, exp_bound):
        _c, sh, clk, _zr = await _setup(buckets={"outdoor:3": _bucket(rate=rate, n=20)})
        minutes, status = _activate(sh, clk)
        assert status == "valid"                               # status unchanged by observability
        assert minutes == pytest.approx(exp_minutes, abs=0.05)  # control value unchanged
        assert _diag(sh)["applied_bound"] == exp_bound

    async def test_published_predictions_untouched(self):
        _c, sh, clk, zr = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        pid = id(zr.last_predictions)
        hr_before = zr.last_predictions[PredictionType.HEAT_RATE]
        hr_read_before = sh.read_heat_rate_safe()
        tpi_before = sh.read_tpi_coefficients_safe()
        _activate(sh, clk)
        assert id(zr.last_predictions) == pid
        assert zr.last_predictions[PredictionType.HEAT_RATE] is hr_before
        assert sh.read_heat_rate_safe() == hr_read_before
        assert sh.read_tpi_coefficients_safe() == tpi_before

    async def test_general_fallback_value_unchanged(self):
        # no conditioned bucket -> returns the exact general duration + status.
        _c, sh, clk, _zr = await _setup(buckets={})
        minutes, status = _activate(sh, clk)
        assert (round(minutes, 1), status) == (57.5, "valid")


# ── privacy + finite-value handling + export-failure isolation ────────────────────

class TestPrivacyAndSerialization:
    def test_block_malformed_inputs_safe(self):
        assert _preheat_conditioned_block(None) == {"available": False, "status": "unavailable"}
        assert _preheat_conditioned_block("garbage") == {
            "available": False, "status": "unavailable"}
        assert _preheat_conditioned_block(42) == {"available": False, "status": "unavailable"}

    def test_block_coerces_nonfinite_to_none(self):
        raw = {
            "available": True, "status": "activated", "selected_outdoor_band": 3,
            "general_preheat_minutes": float("nan"),
            "conditioned_heat_rate_c_per_h": float("inf"),
            "general_confidence": float("-inf"),
            "selected_preheat_minutes": 52.2, "applied_bound": "none",
            "conditioned_evidence_count": 20, "outdoor_source_available": True,
            "outdoor_timestamp_liveness": "live", "outdoor_freshness": "ha_state_timestamp",
            "is_verified_fresh": False,
        }
        out = _preheat_conditioned_block(raw)
        assert out["general_preheat_minutes"] is None           # NaN -> None
        assert out["conditioned_heat_rate_c_per_h"] is None     # inf -> None
        assert out["general_confidence"] is None                # -inf -> None
        assert out["selected_preheat_minutes"] == 52.2
        # the resulting block passes the privacy scanner (no non-finite, no forbidden keys)
        assert scan_payload({"conditioned": out}) == []

    def test_block_allowlist_drops_unknown_keys(self):
        raw = {"available": True, "status": "activated",
               "entity_id": "sensor.secret", "decision_id": "d1", "raw_outdoor_temp_c": 2.0}
        out = _preheat_conditioned_block(raw)
        assert "entity_id" not in out and "decision_id" not in out
        assert "raw_outdoor_temp_c" not in out
        assert scan_payload({"conditioned": out}) == []


# ── real coordinator -> application-export wiring ─────────────────────────────────

async def _zone_with_bucket():
    coord, shadow, clock, room = await _zone(17.5, learned=True)
    zr = shadow._runtime._zone(shadow._zone)
    m = zr.orchestrator.models["heat_rate"]
    ts = shadow._utcnow_iso()
    m._state = dataclasses.replace(
        m._state, buckets={"outdoor:3": HeatRateBucket("outdoor:3", 5.0, 20.0, 0.2, 20, ts)})
    return coord, shadow, clock, room


class TestExportWiring:
    async def test_application_export_has_conditioned_block(self):
        coord, _shadow, _clk, _room = await _zone_with_bucket()
        # HA's DataUpdateCoordinator sets coord.data from the return; replicate that so the
        # read-only export sees this cycle's recommendation.
        coord.data = await coord._async_update_data()
        app = _learning_application_export(coord)
        cond = app["preheat"]["conditioned"]
        # the allowlisted public fields are present; status is a real string (flows from the
        # runtime diag via recommendation), not missing.
        assert "available" in cond and "status" in cond and isinstance(cond["status"], str)
        for k in ("general_preheat_minutes", "selected_preheat_minutes",
                  "outdoor_timestamp_liveness", "is_verified_fresh"):
            assert k in cond
        # existing published preheat fields are preserved alongside the new block.
        assert "source" in app["preheat"] and "status" in app["preheat"]
        assert "selected_minutes" in app["preheat"]

    async def test_export_payload_is_privacy_clean(self):
        coord, _shadow, _clk, _room = await _zone_with_bucket()
        coord.data = await coord._async_update_data()
        app = _learning_application_export(coord)
        assert scan_payload(app) == []
