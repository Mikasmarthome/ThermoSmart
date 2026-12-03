"""The learned Boost is retired: a store that still holds a trained one loads cleanly,
keeps the state unread and never lets it act again.

``fixtures/learning_store_with_boost.json`` was written by the last version that had the
Boost. Its zone holds an eligible Boost model which was raising the radiator setpoint from
28 to 29 °C, an open boost decision and the pending attribution records of that decision.
"""
from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from custom_components.thermosmart.export import _learning_application_export
from custom_components.thermosmart.learning.clock import FakeClock
from custom_components.thermosmart.learning.contracts import PredictionType
from custom_components.thermosmart.learning.runtime.capture import DecisionType
from custom_components.thermosmart.learning.runtime.lifecycle import LearningRuntimeMode
from tests.helpers_ha_runtime import FakeStore, attach_shadow, make_dispatching_coordinator

_STORE = json.loads((Path(__file__).parent / "fixtures" / "learning_store_with_boost.json").read_text("utf-8"))
_ZONE = "test_zone_001"
_NOW = datetime(2026, 12, 3, 17, 14, tzinfo=timezone.utc)
_BOOST_KEYS = ("pending_boost_outcome", "pending_boost_contexts", "pending_dispatch_records",
               "pending_baseline_ctx", "baseline_store")


async def _zone(data, cfg=None, indoor="19.5"):
    clock = FakeClock(_NOW)
    store = FakeStore(data=copy.deepcopy(data))
    coord = make_dispatching_coordinator({"schedule_enabled": False, **(cfg or {})}, indoor=indoor)
    coord._clock = clock
    coord.set_active_control(True)
    shadow = attach_shadow(coord, mode=LearningRuntimeMode.CONTROL, store=store, clock=clock)
    await shadow.async_setup()
    return coord, shadow, store, clock


async def _cycles(coord, clock, n=3):
    out = []
    for _ in range(n):
        out.append((await coord._async_update_data())["zone"])
        clock.advance(300)
    return out


def _without_boost():
    data = copy.deepcopy(_STORE)
    zone = data["zones"][_ZONE]
    del zone["models"]["boost"]
    for key in _BOOST_KEYS:
        del zone[key]
    zone["ledger"] = [s for s in zone["ledger"] if s["prediction_type"] != "boost_factor"]
    return data


def test_the_fixture_holds_a_boost_that_was_really_applied():
    zone = _STORE["zones"][_ZONE]
    assert zone["models"]["boost"] and set(_BOOST_KEYS) <= set(zone)
    record = next(iter(zone["pending_dispatch_records"].values()))
    assert record["boost_applied_c"] == 1.0 and record["final_setpoint_c"] == 29.0


async def test_the_store_loads_without_errors_and_keeps_the_other_models():
    _, shadow, _, _ = await _zone(_STORE)
    h = shadow._runtime.health()
    assert h.restore_errors == 0 and h.restore_error_reasons == () and h.storage_warnings == 0
    zr = shadow._runtime._zones[_ZONE]
    assert "boost" not in zr.orchestrator.models
    assert zr.model_update_counts == {"heat_rate": 25}
    assert zr.capture._open.decision_type is DecisionType.NORMAL
    rate = zr.orchestrator.collect_predictions()[PredictionType.HEAT_RATE]
    assert not rate.fallback_used and rate.values["heat_rate"] == pytest.approx(4.0)


async def test_the_stored_boost_does_not_change_any_command():
    results = []
    for data, cfg in ((_STORE, {"boost_bootstrap_prior_c": 1.5}), (_without_boost(), {})):
        coord, _, _, clock = await _zone(data, cfg)
        rows = await _cycles(coord, clock)
        results.append(([r["trv_setpoint"] for r in rows], [r["preheat_minutes"] for r in rows],
                        [(c["service"], c["data"]) for c in coord._service_calls]))
    assert results[0] == results[1]
    assert results[0][0] == [28.0] * 3, "the ordinary recovery setpoint, without the stored +1 K"


async def test_the_trained_state_is_written_back_unread_and_the_rest_is_dropped():
    coord, shadow, store, clock = await _zone(_STORE)
    await _cycles(coord, clock)
    shadow._runtime.mark_dirty(important=True)
    await shadow._runtime.async_flush()
    saved = store.data["zones"][_ZONE]
    assert saved["models"]["boost"] == _STORE["zones"][_ZONE]["models"]["boost"]
    assert not set(_BOOST_KEYS) & set(saved)
    # and the written store loads again
    _, shadow2, _, _ = await _zone(store.data)
    assert shadow2._runtime.health().restore_errors == 0


@pytest.mark.parametrize("junk", [None, "corrupt", 7, [1], {"x": {}}])
async def test_damaged_boost_remains_never_block_the_store(junk):
    data = copy.deepcopy(_STORE)
    zone = data["zones"][_ZONE]
    zone["models"]["boost"] = junk
    for key in _BOOST_KEYS:
        zone[key] = junk
    coord, shadow, _, clock = await _zone(data)
    assert shadow._runtime.health().restore_errors == 0
    assert (await _cycles(coord, clock, 1))[0]["trv_setpoint"] == 28.0


async def test_nothing_reports_a_learned_boost_any_more():
    coord, _, _, clock = await _zone(_STORE)
    row = (await _cycles(coord, clock, 1))[0]
    coord.data = {"zone": row}
    assert not [k for k in row if "boost_offset" in k or "boost_factor" in k or k.startswith("_boost_")]
    out = _learning_application_export(coord)
    assert "boost" not in out and out["dispatch"]["requested_setpoint_c"] == 28.0
    assert not hasattr(PredictionType, "BOOST_FACTOR")
