"""PBH4 L7 — learning freshness/applicability gate at the active control consumers.

Freshness (age of the confirming evidence) is distinct from maturity (amount of evidence) and
confidence (consistency). Evidence that is stale, future-dated, malformed or without a
timestamp must not drive active control; the deterministic path takes over, the stored model
is untouched, and a new valid observation makes the evidence applicable again.
"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta, timezone

import pytest

from custom_components.thermosmart.learning.models.base import (
    FRESHNESS_FLOOR, assess_freshness, freshness_from_age,
)
from tests.test_learned_state_golden import _START, _cycle, _zone

NOW = "2026-12-02T12:00:00+00:00"


def _ago(days=0.0, seconds=0.0):
    return (datetime.fromisoformat(NOW) - timedelta(days=days, seconds=seconds)).isoformat()


# ── pure assessment ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("ts, reason, applicable", [
    (_ago(0), "fresh", True),
    (_ago(14), "fresh", True),
    (_ago(30), "aging", True),
    (_ago(55), "aging", True),
    (_ago(60), "stale", False),
    (_ago(400), "stale", False),
    (_ago(seconds=-60), "fresh", True),       # small clock skew tolerated
    (_ago(seconds=-299), "fresh", True),
    (_ago(seconds=-301), "future", False),
    (_ago(days=-1), "future", False),
    (_ago(days=-3650), "future", False),
    ("garbage", "invalid", False),
    ("", "invalid", False),
    ("2026-12-02T12:00:00", "invalid", False),  # naive vs aware
    (None, "missing", False),
])
def test_assess_freshness_table(ts, reason, applicable):
    a = assess_freshness(NOW, ts)
    assert (a.reason, a.applicable) == (reason, applicable)


def test_future_and_invalid_timestamps_are_never_reported_fresh():
    for ts in (_ago(days=-1), "garbage", "2026-12-02T12:00:00"):
        f, status = freshness_from_age(NOW, ts)
        assert f == FRESHNESS_FLOOR and status == "stale"
    assert freshness_from_age(NOW, None) == (1.0, None)  # cold start: no invented staleness


def test_confidence_decay_is_unchanged_for_valid_timestamps():
    assert freshness_from_age(NOW, _ago(1)) == (1.0, None)
    f, s = freshness_from_age(NOW, _ago(30))
    assert 0.7 < f < 1.0 and s is None
    f, s = freshness_from_age(NOW, _ago(80))
    assert f < 0.7 and s == "stale"


# ── consumer level: real orchestrator predictions + real read gates ──────────

def _set_ts(shadow, key, ts):
    models = shadow._runtime._zone(shadow._zone).orchestrator.models
    models[key]._state = dataclasses.replace(models[key]._state, last_update_ts=ts)


async def _learned(**kw):
    coord, shadow, clock, room = await _zone(17.5, learned=True, base_target=17.0,
                                             minutes_until_comfort=45.0, **kw)
    await _cycle(coord, clock)  # publishes the predictions the read gates consume
    return coord, shadow, clock


def _read(shadow):
    return shadow.read_preheat_minutes_safe(17.5, 21.0)


@pytest.mark.asyncio
async def test_fresh_learned_evidence_drives_preheat():
    _c, shadow, _ = await _learned()
    minutes, status = _read(shadow)
    base, _s = shadow.compute_deterministic_preheat_baseline(17.5, 21.0)
    assert status in ("valid", "valid_hl_prior") and minutes != base
    assert shadow.freshness_gate_snapshot()["heat_rate"] == "fresh"


def _bad_ts_cases(now_iso):
    n = datetime.fromisoformat(now_iso)
    return {
        "stale": (n - timedelta(days=90)).isoformat(),
        "future": (n + timedelta(days=1)).isoformat(),
        "malformed": "not-a-timestamp",
        "naive": n.replace(tzinfo=None).isoformat(),
        "missing": None,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["stale", "future", "malformed", "naive", "missing"])
async def test_unfresh_heat_rate_falls_back_to_deterministic_and_is_consistent(case):
    _c, shadow, _ = await _learned()
    now = shadow._utcnow_iso()
    learned_minutes, _ = _read(shadow)
    before = shadow._runtime._zone(shadow._zone).orchestrator.models["heat_rate"]._state
    _set_ts(shadow, "heat_rate", _bad_ts_cases(now)[case])
    minutes, status = _read(shadow)
    assert (minutes, status) == shadow.compute_deterministic_preheat_baseline(17.5, 21.0)
    assert minutes != learned_minutes
    # diagnostics agree with what was actually applied: the gate reports the rejection
    assert shadow.freshness_gate_snapshot()["heat_rate"] != "fresh"
    assert status not in ("valid", "valid_hl_prior")
    # stored evidence is kept, not deleted
    after = shadow._runtime._zone(shadow._zone).orchestrator.models["heat_rate"]._state
    assert after.general == before.general


@pytest.mark.asyncio
async def test_new_valid_observation_restores_applicability():
    _c, shadow, _ = await _learned()
    now = shadow._utcnow_iso()
    learned_minutes, learned_status = _read(shadow)
    _set_ts(shadow, "heat_rate", (datetime.fromisoformat(now) - timedelta(days=120)).isoformat())
    assert _read(shadow)[1] == "deterministic_baseline"
    _set_ts(shadow, "heat_rate", now)  # a new valid observation refreshes last_update_ts
    assert _read(shadow) == (learned_minutes, learned_status)


@pytest.mark.asyncio
async def test_stale_onset_delay_uses_prior_and_is_labelled():
    _c, shadow, _ = await _learned(onset_delay_min=12.0)
    assert shadow.read_onset_delay_safe() == (12.0, "valid")
    now = shadow._utcnow_iso()
    _set_ts(shadow, "onset_delay", (datetime.fromisoformat(now) - timedelta(days=90)).isoformat())
    assert shadow.read_onset_delay_safe() == (shadow._ONSET_DELAY_PRIOR_MIN, "stale_evidence_prior")


@pytest.mark.asyncio
async def test_stale_afterheat_no_longer_shortens_preheat():
    _c, shadow, _ = await _learned(afterheat_rise_c=1.0)
    fresh_minutes, _ = _read(shadow)
    now = shadow._utcnow_iso()
    _set_ts(shadow, "afterheat", (datetime.fromisoformat(now) - timedelta(days=90)).isoformat())
    stale_minutes, status = _read(shadow)
    assert stale_minutes > fresh_minutes  # no afterheat credit any more
    assert status in ("valid", "valid_hl_prior")  # HeatRate itself is still fresh and applied


@pytest.mark.asyncio
async def test_learning_off_preheat_is_deterministic_and_unaffected():
    from tests.helpers import make_coordinator, make_state, set_hass_states
    from custom_components.thermosmart.learning.clock import FakeClock
    from custom_components.thermosmart.const import HEATING_MODE_AUTO
    coord = make_coordinator({"learning_enabled": False}, clock=FakeClock(_START))
    set_hass_states(coord, {"sensor.test_temp": make_state("17.5")})
    r = await coord._compute_recommendation(coord.zone_cfg, {"temperature": 5.0}, HEATING_MODE_AUTO)
    assert r["preheat_status"] == "deterministic_baseline" and r["preheat_minutes"] > 0


@pytest.mark.asyncio
async def test_stale_forecast_trust_and_bias_are_not_applied():
    from types import SimpleNamespace
    from custom_components.thermosmart.learning.contracts import PredictionType
    _c, shadow, _ = await _learned()
    zr = shadow._runtime._zone(shadow._zone)
    zr.last_predictions[PredictionType.FORECAST_TRUST] = SimpleNamespace(
        fallback_used=False, values={"forecast_trust": 0.8}, confidence=0.8)
    zr.last_predictions[PredictionType.FORECAST_BIAS] = SimpleNamespace(
        fallback_used=False, values={"forecast_bias": 1.2}, confidence=0.8)
    now = shadow._utcnow_iso()
    _set_ts(shadow, "forecast", now)
    assert shadow.read_forecast_trust_safe() == (0.8, "valid")
    assert shadow.read_forecast_bias_safe() == 1.2
    _set_ts(shadow, "forecast", (datetime.fromisoformat(now) - timedelta(days=90)).isoformat())
    assert shadow.read_forecast_trust_safe() == (0.0, "stale")
    assert shadow.read_forecast_bias_safe() == 0.0
    _set_ts(shadow, "forecast", (datetime.fromisoformat(now) + timedelta(days=2)).isoformat())
    assert shadow.read_forecast_trust_safe() == (0.0, "stale")
    assert shadow.read_forecast_bias_safe() == 0.0
