"""Phase D2-C1c-A audit hardening (N1-N4 + T1).

Proves diagnostic failure isolation (N3), export failure isolation (N1), strict value-level
validation (N2), the N4 error-path control-state semantics, and kills the four surviving
audit mutations. Observability failures must never change the selected Preheat duration or
status, never reset control-relevant stability state, never trigger a control fallback, and
never escape a safe reader.
"""
from __future__ import annotations

import dataclasses

import pytest

from custom_components.thermosmart.export import (
    _CP_STATUS_VOCAB,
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


def _boom(*_a, **_k):
    raise RuntimeError("injected diagnostic failure")


def _diag(sh):
    return sh.read_conditioned_preheat_diag()


def _stability(sh):
    return (sh._cp_band, sh._cp_band_first_ts, sh._cp_band_last_ts)


# ── N3: diagnostic failure isolation ──────────────────────────────────────────────

class TestN3DiagnosticFailureIsolation:
    async def test_template_failure_does_not_change_control_or_escape(self):
        # Baseline: a clean activation returns 52.2 / "valid".
        _c, sh, clk, _z = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        _read(sh, clk)
        clk.advance(300)
        before = _stability(sh)
        sh._cp_diag_template = _boom          # inject diagnostic-template failure
        m, status = _read(sh, clk)            # must NOT escape, must NOT change control
        assert (round(m, 1), status) == (52.2, "valid")
        # diagnostic degraded safely (never raised); control stability intact.
        assert _stability(sh)[0] == 3

    async def test_outdoor_diag_failure_does_not_change_duration(self):
        # Audit repro: injected _cp_outdoor_diag failure previously flipped 52.2 -> 145.0 and
        # cleared the stability tracker. It must now be swallowed.
        _c, sh, clk, _z = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        _read(sh, clk)
        clk.advance(300)
        sh._cp_outdoor_diag = _boom
        m, status = _read(sh, clk)
        assert (round(m, 1), status) == (52.2, "valid")   # NOT the 145.0 deterministic baseline
        assert sh._cp_band == 3                            # stability tracker intact

    async def test_diagnostic_failure_during_early_return_does_not_escape(self):
        _c, sh, clk, _z = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        sh._cp_diag_template = _boom
        # target_reached early return still returns cleanly despite the diag fault.
        assert _read(sh, clk, current=20.8, comfort=21.0) == (0.0, "target_reached")

    async def test_stability_preserved_under_diagnostic_failure(self):
        _c, sh, clk, _z = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        _read(sh, clk)                        # stabilizing streak started
        before = _stability(sh)
        sh._cp_outdoor_diag = _boom           # diagnostic-only failure on the next read
        clk.advance(100)
        _read(sh, clk)
        # the continuity timer advanced normally (control), proving the fault didn't reset it
        assert sh._cp_band == before[0] == 3
        assert sh._cp_band_first_ts == before[1]   # streak start unchanged


# ── N4: control-state error-path semantics (baseline preserved) ───────────────────

class TestN4ControlStateErrorPath:
    async def test_genuine_control_failure_matches_baseline_reset(self):
        # Force a GENUINE control failure (band index raises) after a streak is established,
        # then assert the baseline reset semantics: _cp_band and _cp_band_first_ts cleared,
        # _cp_band_last_ts left as-is (control-inert), general duration returned.
        _c, sh, clk, _z = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        _read(sh, clk)
        last_ts_before = sh._cp_band_last_ts
        sh._cp_band_index = _boom             # genuine control-path failure
        m, status = _read(sh, clk)
        assert (round(m, 1), status) == (57.5, "valid")   # fail closed to general
        assert sh._cp_band is None and sh._cp_band_first_ts is None
        assert sh._cp_band_last_ts == last_ts_before       # N4: NOT cleared (baseline)
        d = _diag(sh)
        assert d["status"] == "general:error" and d["available"] is False
        assert d["general_preheat_minutes"] is None        # no stale/partial values


# ── T1 mutation kills ─────────────────────────────────────────────────────────────

class TestT1MutationKills:
    async def test_abort_path_general_confidence_is_none_not_zero(self):
        # Mutation 1: abort-path general_confidence must be None (unavailable), never 0.0.
        _c, sh, clk, _z = await _setup(published=_published(hr_fallback=True),
                                       buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        _read(sh, clk)
        d = _diag(sh)
        assert d["status"] == "general:hr_fallback" and d["available"] is False
        assert d["general_confidence"] is None
        assert d["general_heat_rate_c_per_h"] is None

    async def test_exception_path_has_no_partial_or_stale_values(self):
        # Mutation 2: after a genuine control exception, the snapshot must be fresh (no
        # activated leftovers, no partial facts).
        _c, sh, clk, _z = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        _activate(sh, clk)
        assert _diag(sh)["status"] == "activated"
        sh._cp_band_index = _boom
        _read(sh, clk)
        d = _diag(sh)
        assert d["status"] == "general:error" and d["available"] is False
        for k in ("general_preheat_minutes", "conditioned_preheat_minutes_before_blend",
                  "raw_duration_delta_minutes", "applied_duration_delta_minutes",
                  "applied_bound", "conditioned_heat_rate_c_per_h", "selected_outdoor_band"):
            assert d[k] is None

    def test_missing_numeric_export_value_stays_none(self):
        # Mutation 3: a None numeric must stay None in the export, never 0.
        raw = {"available": True, "status": "general:stabilizing",
               "general_preheat_minutes": None, "selected_preheat_minutes": None,
               "conditioned_evidence_count": None}
        out = _preheat_conditioned_block(raw)
        assert out["general_preheat_minutes"] is None
        assert out["selected_preheat_minutes"] is None
        assert out["conditioned_evidence_count"] is None

    async def test_trace_general_minutes_is_general_not_selected(self):
        # Mutation 4: the trace's preheat_general_minutes must read general_preheat_minutes,
        # not selected_preheat_minutes (which differ on an activation).
        coord, shadow, clock, _room = await _zone(17.5, learned=True)
        zr = shadow._runtime._zone(shadow._zone)
        m = zr.orchestrator.models["heat_rate"]
        ts = shadow._utcnow_iso()
        m._state = dataclasses.replace(
            m._state, buckets={"outdoor:3": HeatRateBucket("outdoor:3", 5.0, 20.0, 0.2, 20, ts)})

        class _FakeTrace:
            decision_id = "dec_fake"

            def support_dict(self):
                return {}

        shadow._build_trace_from_live_record = lambda *a, **k: _FakeTrace()
        rec = {"preheat_conditioned": {
            "status": "activated", "band": 3, "general_preheat_minutes": 57.5,
            "selected_preheat_minutes": 52.2, "conditioned_preheat_minutes_before_blend": 47.0,
            "applied_duration_delta_minutes": -5.25, "applied_bound": "none"}}
        shadow.compute_decision_trace_safe(rec, live_record=object())
        tr = shadow.last_decision_trace
        assert tr["preheat_general_minutes"] == 57.5          # general, NOT 52.2 selected
        assert tr["preheat_selected_minutes"] == 52.2


# ── N1: export failure isolation ──────────────────────────────────────────────────

class TestN1ExportFailureIsolation:
    def test_overflow_typeerror_valueerror_extreme_values(self):
        raw = {
            "available": True, "status": "activated", "selected_outdoor_band": 3,
            "general_preheat_minutes": 10 ** 400,          # OverflowError on float()
            "conditioned_heat_rate_c_per_h": "not-a-number",
            "general_confidence": object(),                # TypeError
            "selected_preheat_minutes": float("nan"),      # non-finite
            "conditioned_evidence_count": 3.5,             # fractional -> rejected
            "applied_bound": "none", "outdoor_timestamp_liveness": "live",
            "outdoor_freshness": "ha_state_timestamp", "is_verified_fresh": False,
        }
        out = _preheat_conditioned_block(raw)
        # each invalid value -> None, the rest survive; block is intact and finite.
        assert out["general_preheat_minutes"] is None
        assert out["conditioned_heat_rate_c_per_h"] is None
        assert out["general_confidence"] is None
        assert out["selected_preheat_minutes"] is None
        assert out["conditioned_evidence_count"] is None
        assert out["selected_outdoor_band"] == 3           # valid value preserved
        assert out["applied_bound"] == "none"
        assert scan_payload({"conditioned": out}) == []

    async def test_conditioned_block_failure_preserves_other_blocks(self, monkeypatch):
        import custom_components.thermosmart.export as export_mod
        monkeypatch.setattr(export_mod, "_preheat_conditioned_block", _boom)
        coord, shadow, _clk, _room = await _zone(17.5, learned=True)
        zr = shadow._runtime._zone(shadow._zone)
        mdl = zr.orchestrator.models["heat_rate"]
        ts = shadow._utcnow_iso()
        mdl._state = dataclasses.replace(
            mdl._state, buckets={"outdoor:3": HeatRateBucket("outdoor:3", 5.0, 20.0, 0.2, 20, ts)})
        coord.data = await coord._async_update_data()
        app = _learning_application_export(coord)
        # a conditioned-block fault must NOT remove preheat / tpi / dispatch blocks.
        assert "preheat" in app and "tpi" in app and "dispatch" in app
        assert app["preheat"]["conditioned"] == {"available": False, "status": "unavailable"}


# ── N2: strict value-level validation + privacy ───────────────────────────────────

class TestN2StrictValidation:
    def test_vocab_and_type_rejection(self):
        raw = {
            "available": 1,                        # not a real bool
            "status": "sensor.secret_entity",      # not in status vocab
            "applied_bound": "sideways",           # not in bound vocab
            "outdoor_timestamp_liveness": "2026-01-01T00:00:00+00:00",  # a raw ts, not vocab
            "outdoor_freshness": {"nested": "obj"},               # nested object
            "selected_outdoor_band": 99,           # out of bucket range
            "conditioned_evidence_count": -3,      # negative
            "general_confidence": 1.7,             # out of [0,1]
            "conditioned_confidence": True,        # bool rejected for numeric
            "is_verified_fresh": True,             # must be forced False
        }
        out = _preheat_conditioned_block(raw)
        assert out["available"] is None            # non-bool -> None
        assert out["status"] is None               # out-of-vocab (entity id) dropped
        assert out["applied_bound"] is None
        assert out["outdoor_timestamp_liveness"] is None   # raw ts cannot leak
        assert out["outdoor_freshness"] is None            # nested object cannot leak
        assert out["selected_outdoor_band"] is None
        assert out["conditioned_evidence_count"] is None
        assert out["general_confidence"] is None
        assert out["conditioned_confidence"] is None
        assert out["is_verified_fresh"] is False
        assert scan_payload({"conditioned": out}) == []    # nothing leaked

    def test_valid_runtime_values_preserved(self):
        raw = {"available": True, "status": "activated", "applied_bound": "lower",
               "outdoor_timestamp_liveness": "live", "outdoor_freshness": "ha_state_timestamp",
               "selected_outdoor_band": 3, "conditioned_evidence_count": 20,
               "general_confidence": 0.9, "conditioned_confidence": 0.855,
               "general_preheat_minutes": 57.5, "is_verified_fresh": False}
        out = _preheat_conditioned_block(raw)
        assert out["available"] is True and out["status"] == "activated"
        assert out["applied_bound"] == "lower" and out["outdoor_timestamp_liveness"] == "live"
        assert out["selected_outdoor_band"] == 3 and out["conditioned_evidence_count"] == 20
        assert out["general_confidence"] == 0.9 and out["general_preheat_minutes"] == 57.5

    async def test_produced_statuses_are_all_in_vocab(self):
        # Drift guard: exercise representative paths and assert every produced status is a
        # member of the export vocabulary (so the vocab cannot silently fall out of sync).
        seen = set()
        # activation + stabilizing + a gate fail + each early return
        _c, sh, clk, _z = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        _read(sh, clk); seen.add(_diag(sh)["status"])          # stabilizing
        _activate(sh, clk); seen.add(_diag(sh)["status"])      # activated
        for kw, _exp in [
                (dict(outdoor=0.3), None), (dict(source=None), None),
                (dict(age_s=14400), None), (dict(age_s=-200), None), (dict(age_s=None), None),
                (dict(outdoor=999.0), None)]:
            _c2, sh2, clk2, _z2 = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
            _read(sh2, clk2, **kw); seen.add(_diag(sh2)["status"])
        for pub in [_published(hr_fallback=True), _published(hr_conf=0.2)]:
            _c3, sh3, clk3, _z3 = await _setup(published=pub,
                                               buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
            _read(sh3, clk3); seen.add(_diag(sh3)["status"])
        _c4, sh4, clk4, _z4 = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=9)})
        _read(sh4, clk4); seen.add(_diag(sh4)["status"])       # cond_gate
        assert seen <= _CP_STATUS_VOCAB, f"statuses not in vocab: {seen - _CP_STATUS_VOCAB}"


# ── §5: same-cycle liveness consistency + initial/disabled representation ─────────

class TestLivenessAndStateRepresentation:
    def test_outdoor_diag_uses_captured_gate_verdict(self):
        # The diagnostic liveness is the gate's captured verdict (one clock read), not a
        # second recomputation: a passed-in 'stale' verdict is reported even though the ts
        # itself would classify differently.
        from custom_components.thermosmart.learning.runtime.ha_integration import (
            LearningShadowController)
        od = LearningShadowController._cp_outdoor_diag(
            LearningShadowController.__new__(LearningShadowController),
            "sensor", "2026-01-01T00:00:00+00:00", gate_liveness="stale")
        assert od["outdoor_timestamp_liveness"] == "stale"
        assert od["is_verified_fresh"] is False

    def test_gate_not_evaluated_liveness_is_na_not_invented(self):
        from custom_components.thermosmart.learning.runtime.ha_integration import (
            LearningShadowController)
        od = LearningShadowController._cp_outdoor_diag(
            LearningShadowController.__new__(LearningShadowController),
            "sensor", "2026-01-01T00:00:00+00:00", gate_liveness=None)
        assert od["outdoor_timestamp_liveness"] == "n/a"

    async def test_initial_state_full_template(self):
        _c, sh, _clk, _z = await _setup(buckets={})
        # read the diag BEFORE any preheat read — must be the consistent full-key template.
        d = sh.read_conditioned_preheat_diag()
        # a fresh controller would be "inactive"; here _setup ran no cycle, so the initial
        # snapshot is the template. Assert full-key shape + unavailable representation.
        for k in ("available", "status", "general_preheat_minutes", "is_verified_fresh"):
            assert k in d
        assert d["available"] is False

    async def test_learning_disabled_representation(self):
        _c, sh, clk, _z = await _setup(buckets={"outdoor:3": _bucket(rate=5.0, n=20)})
        sh._enabled = False
        sh.read_preheat_minutes_safe(17.5, 21.0, outdoor_temp=2.0, outdoor_source="sensor",
                                     outdoor_last_updated=_ts(clk, 60))
        d = sh.read_conditioned_preheat_diag()
        assert d["status"] == "general:disabled" and d["available"] is False
        assert d["general_preheat_minutes"] is None
