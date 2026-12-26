"""Regression coverage for MaintenanceMixin's Active Control gate.

Defect covered here: _async_valve_maintenance() checked
valve_likely_idle = is_summer or in_vacation without ever checking
active_control, so the weekly valve-exercise routine could dispatch a real
climate.set_temperature call even with Active Control switched off, as long
as the zone was in summer or vacation mode. Fixed by adding a hard
active_control gate alongside the existing early-exit checks.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone

import pytest

from custom_components.thermosmart import maintenance
from custom_components.thermosmart.learning.clock import FakeClock
from tests.helpers import make_coordinator, make_state, set_hass_states

_SUNDAY_3AM = datetime(2025, 1, 12, 3, 0, tzinfo=timezone.utc)  # matches VALVE_MAINTENANCE_WEEKDAY/HOUR


async def _run_maintenance(coord, cfg: dict, rec: dict) -> list[dict]:
    """Run _async_valve_maintenance() and collect any dispatched service calls."""
    calls: list[dict] = []

    async def _svc(domain, service, data, *, blocking=True, **kw):
        calls.append(data)

    coord.hass.services.async_call = _svc
    coord.hass.async_create_task = lambda coro: asyncio.ensure_future(coro)
    set_hass_states(coord, {
        "climate.trv": make_state("heat", {
            "temperature": 19.0, "min_temp": 5.0, "max_temp": 35.0, "target_temp_step": 0.5,
        }),
    })
    coord._device_profiles = {}
    coord._maintenance_running = False
    coord._last_maintenance = None
    coord._clock = FakeClock(_SUNDAY_3AM)

    await coord._async_valve_maintenance(cfg, rec)
    task = coord._maintenance_task
    if task is not None:
        await task
    return calls


def _cfg() -> dict:
    return {
        "climate_entities": ["climate.trv"],
        "valve_maintenance": True,
        "vacation_temp": 12.0,
        "comfort_temp": 21.0,
    }


class TestValveMaintenanceActiveControlGate:
    async def test_active_control_off_in_summer_dispatches_nothing(self):
        coord = make_coordinator()
        coord._is_summer = True
        coord._active_control = False
        calls = await _run_maintenance(coord, _cfg(), {"mode": "auto", "adjusted_target": 21.0})
        assert calls == []
        assert coord._maintenance_task is None

    async def test_active_control_off_in_vacation_dispatches_nothing(self):
        coord = make_coordinator()
        coord._is_summer = False
        coord._active_control = False
        rec = {"mode": "vacation", "adjusted_target": 12.0}
        calls = await _run_maintenance(coord, _cfg(), rec)
        assert calls == []
        assert coord._maintenance_task is None

    async def test_active_control_on_in_summer_still_dispatches(self):
        coord = make_coordinator()
        coord._is_summer = True
        coord._active_control = True
        calls = await _run_maintenance(coord, _cfg(), {"mode": "auto", "adjusted_target": 21.0})
        assert len(calls) == 2  # boost dispatch + return dispatch
        assert calls[0]["entity_id"] == "climate.trv"

    async def test_active_control_on_in_vacation_still_dispatches(self):
        coord = make_coordinator()
        coord._is_summer = False
        coord._active_control = True
        rec = {"mode": "vacation", "adjusted_target": 12.0}
        calls = await _run_maintenance(coord, _cfg(), rec)
        assert len(calls) == 2  # boost dispatch + return dispatch

    async def test_neither_summer_nor_vacation_dispatches_nothing_regardless_of_active_control(self):
        coord = make_coordinator()
        coord._is_summer = False
        coord._active_control = True
        rec = {"mode": "auto", "adjusted_target": 21.0}
        calls = await _run_maintenance(coord, _cfg(), rec)
        assert calls == []
        assert coord._maintenance_task is None


# ── The last run in the diagnostics, kept across restarts ────────────────────

_SUMMER = {"mode": "auto", "adjusted_target": 12.0}


def _summer_zone():
    coord = make_coordinator()
    coord._is_summer = coord._active_control = True
    return coord


def _after_restart(coord):
    """A new session that got the stored state (it goes through JSON on disk)."""
    new = make_coordinator()
    new._active_control = True
    new.handover_restore(json.loads(json.dumps(coord.handover_persist())))
    return new


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(maintenance, "VALVE_MAINTENANCE_DURATION_SUMMER_SEC", 0)


async def _start(coord, svc, states=("heat",)):
    """Start a run whose service calls go to ``svc`` and return its task."""
    coord.hass.services.async_call = svc
    coord.hass.async_create_task = lambda coro: asyncio.ensure_future(coro)
    ids = [f"climate.trv{i}" for i in range(len(states))]
    set_hass_states(coord, {e: make_state(s, {
        "temperature": 19.0, "min_temp": 5.0, "max_temp": 35.0, "target_temp_step": 0.5})
        for e, s in zip(ids, states)})
    coord._device_profiles = {}
    coord._clock = FakeClock(_SUNDAY_3AM)
    await coord._async_valve_maintenance({**_cfg(), "climate_entities": ids}, _SUMMER)
    return coord._maintenance_task


async def test_a_run_is_shown_and_survives_a_restart(quick):
    coord = _summer_zone()
    assert coord.maintenance_snapshot() is None

    async def svc(domain, service, data, **kw):
        coord._clock.advance(4)
        assert coord.maintenance_snapshot()["status"] == "running"

    await (await _start(coord, svc))
    expected = {"status": "completed", "started": _SUNDAY_3AM.isoformat(), "duration_s": 8.0,
                "devices": 1, "open_failed": 0, "return_failed": 0, "cancelled": False}
    assert coord.maintenance_snapshot() == expected
    again = _after_restart(coord)
    assert again.maintenance_snapshot() == expected
    assert _after_restart(again).maintenance_snapshot() == expected
    assert "climate." not in json.dumps(expected)


@pytest.mark.parametrize("fail_at, opened, returned", [(28.0, 1, 0), (12.0, 0, 1)])
async def test_a_failed_command_is_named(quick, fail_at, opened, returned):
    coord = _summer_zone()

    async def svc(domain, service, data, **kw):
        if data["entity_id"] == "climate.trv1" and data["temperature"] == fail_at:
            raise RuntimeError("no answer")

    await (await _start(coord, svc, ("heat", "heat")))
    run = coord.maintenance_snapshot()
    assert (run["status"], run["devices"], run["open_failed"], run["return_failed"]) == (
        "failed", 2, opened, returned)
    assert not run["cancelled"]


async def test_without_a_reachable_thermostat_nothing_is_called_completed(quick):
    coord = _summer_zone()

    async def svc(*args, **kw):
        raise AssertionError("no device to command")

    await (await _start(coord, svc, ("unavailable",)))
    assert coord.maintenance_snapshot()["status"] == "no_device"


@pytest.mark.parametrize("how", ["active_control", "unload", "generation"])
async def test_an_aborted_run_is_reported_as_cancelled(monkeypatch, how):
    monkeypatch.setattr(maintenance, "VALVE_MAINTENANCE_DURATION_SUMMER_SEC",
                        0.05 if how == "generation" else 3600)
    coord = _summer_zone()
    sent = []

    async def svc(domain, service, data, **kw):
        if service == "set_temperature":
            sent.append(data["temperature"])

    task = await _start(coord, svc)
    while not sent:
        await asyncio.sleep(0)
    if how == "active_control":
        coord.set_active_control(False)
    elif how == "unload":
        await coord.async_cancel_maintenance()
    else:
        coord._control_generation += 1
    await asyncio.wait({task}, timeout=5)
    run = coord.maintenance_snapshot()
    assert run["status"] == "cancelled" and run["cancelled"] and sent == [28.0]
    assert not coord._maintenance_running
    assert _after_restart(coord).maintenance_snapshot() == run


async def test_a_run_cut_off_by_a_restart_is_interrupted(monkeypatch):
    monkeypatch.setattr(maintenance, "VALVE_MAINTENANCE_DURATION_SUMMER_SEC", 3600)
    coord = _summer_zone()

    async def svc(*args, **kw):
        return None

    await _start(coord, svc)
    run = _after_restart(coord).maintenance_snapshot()
    await coord.async_cancel_maintenance()
    assert run["status"] == "interrupted" and run["cancelled"] and run["duration_s"] is None


@pytest.mark.parametrize("bad", [
    None, 5, {}, {"status": "completed"}, {"status": "x", "started": _SUNDAY_3AM.isoformat()},
    {"status": ["completed"], "started": _SUNDAY_3AM.isoformat()},
    {"status": "completed", "started": 5}, {"status": "completed", "started": "2025-01-12T03:00:00"}])
async def test_a_malformed_stored_run_is_ignored(bad):
    coord = make_coordinator()
    coord.maintenance_restore(bad)
    assert coord.maintenance_snapshot() is None


async def test_a_stored_run_never_replaces_a_newer_one(quick):
    coord = _summer_zone()

    async def svc(*args, **kw):
        return None

    await (await _start(coord, svc))
    run = coord.maintenance_snapshot()
    coord.maintenance_restore({**run, "status": "failed"})
    assert coord.maintenance_snapshot() == run
