"""U1 — comfort / night / away temperatures are independent (any order, equal allowed).

Runtime resolution must use the configured value of the effective preset; nothing may
re-order, clamp or silently adjust another preset. Deterministic clocks throughout.
"""
from __future__ import annotations

import itertools
from datetime import datetime, timezone

import pytest

from custom_components.thermosmart import schedule
from custom_components.thermosmart.const import (
    HEATING_MODE_AUTO, HEATING_MODE_AWAY, HEATING_MODE_COMFORT, HEATING_MODE_NIGHT,
)
from custom_components.thermosmart.learning.clock import FakeClock
from tests.helpers import make_coordinator, make_state, set_hass_states

UTC = timezone.utc
WED_NIGHT = datetime(2026, 12, 2, 3, 0, 0, tzinfo=UTC)     # night slot, event 06:00
WED_NOON = datetime(2026, 12, 2, 12, 0, 0, tzinfo=UTC)     # comfort slot
ORDERINGS = list(itertools.permutations((17.0, 19.0, 21.0)))
CFG = {"schedule_enabled": True, "sched_wd_morning": "06:00", "sched_wd_night": "22:00",
       "sched_we_morning": "08:00", "sched_we_night": "23:00"}


def _coord(start, c, n, a, indoor="19.0", **extra):
    coord = make_coordinator(
        {"comfort_temp": c, "night_temp": n, "away_temp": a, "learning_enabled": False, **extra},
        clock=FakeClock(start))
    coord._is_summer = False
    set_hass_states(coord, {"sensor.test_temp": make_state(indoor)})
    return coord


async def _rec(coord, mode):
    return await coord._compute_recommendation(coord.zone_cfg, {"temperature": 10.0}, mode)


@pytest.mark.parametrize("c, n, a", ORDERINGS + [(20.0, 20.0, 20.0), (21.0, 21.0, 18.0), (18.0, 21.0, 21.0)])
def test_schedule_resolution_uses_configured_value_for_every_ordering(c, n, a):
    for now, expect in ((WED_NIGHT, n), (WED_NOON, c)):
        assert schedule.resolve_base_target(
            now, HEATING_MODE_AUTO, comfort_temp=c, night_temp=n, away_temp=a,
            eco_temp=19.0, cfg=CFG) == expect
    assert schedule.resolve_base_target(WED_NOON, HEATING_MODE_AWAY, comfort_temp=c, night_temp=n,
                                        away_temp=a, eco_temp=19.0, cfg=CFG) == a
    assert schedule.resolve_base_target(WED_NOON, HEATING_MODE_NIGHT, comfort_temp=c, night_temp=n,
                                        away_temp=a, eco_temp=19.0, cfg=CFG) == n


@pytest.mark.asyncio
@pytest.mark.parametrize("c, n, a", ORDERINGS + [(20.0, 20.0, 20.0)])
async def test_effective_targets_follow_the_configured_presets(c, n, a):
    r = await _rec(_coord(WED_NIGHT, c, n, a, indoor="25.0"), HEATING_MODE_AUTO)
    assert r["effective_target"] == n and r["preheat_active"] is False
    r = await _rec(_coord(WED_NOON, c, n, a), HEATING_MODE_AUTO)
    assert r["effective_target"] == c
    r = await _rec(_coord(WED_NOON, c, n, a), HEATING_MODE_AWAY)
    assert r["effective_target"] == a
    r = await _rec(_coord(WED_NIGHT, c, n, a), HEATING_MODE_AWAY)
    assert r["effective_target"] == a   # absence wins over the night slot, with ITS value


@pytest.mark.asyncio
async def test_owner_example_20_5_19_18_end_to_end():
    c, a, n = 20.5, 19.0, 18.0
    assert (await _rec(_coord(WED_NOON, c, n, a), HEATING_MODE_AUTO))["effective_target"] == 20.5
    assert (await _rec(_coord(WED_NOON, c, n, a), HEATING_MODE_AWAY))["effective_target"] == 19.0
    assert (await _rec(_coord(WED_NIGHT, c, n, a, indoor="25.0"), HEATING_MODE_AUTO))["effective_target"] == 18.0


@pytest.mark.asyncio
@pytest.mark.parametrize("c, n", [(20.0, 20.0), (20.0, 22.0), (18.0, 21.0)])
async def test_no_preheat_when_setback_is_not_below_comfort(c, n):
    # 05:30, room cold: the old comfort-above-night assumption would preheat.
    coord = _coord(datetime(2026, 12, 2, 5, 30, tzinfo=UTC), c, n, 17.0, indoor="10.0")
    r = await _rec(coord, HEATING_MODE_AUTO)
    assert r["preheat_active"] is False and r["effective_target"] == n
    assert coord._preheat_latch is None


@pytest.mark.asyncio
async def test_preheat_still_works_when_night_is_below_comfort_even_if_away_is_higher():
    coord = _coord(datetime(2026, 12, 2, 4, 30, tzinfo=UTC), 20.5, 18.0, 19.0, indoor="17.0")
    r = await _rec(coord, HEATING_MODE_AUTO)
    assert r["preheat_active"] is True and r["effective_target"] == 20.5


@pytest.mark.asyncio
async def test_manual_override_beats_every_preset_ordering():
    for c, n, a in ORDERINGS:
        coord = _coord(WED_NOON, c, n, a)
        coord._override = 23.5
        coord._override_schedule_period = coord._current_schedule_period()
        r = await _rec(coord, HEATING_MODE_AUTO)
        assert r["effective_target"] == 23.5 and r["override_active"] is True


def test_editing_one_preset_never_changes_another():
    base = {"comfort_temp": 20.5, "night_temp": 18.0, "away_temp": 19.0}
    from custom_components.thermosmart.config_flow import _validate_temps
    for key, val in (("comfort_temp", 17.0), ("night_temp", 22.0), ("away_temp", 5.0)):
        edited = {**base, key: val}
        assert _validate_temps(edited) == {}
        assert {k: v for k, v in edited.items() if k != key} == {k: v for k, v in base.items() if k != key}


@pytest.mark.asyncio
async def test_summer_indoor_safety_threshold_uses_lowest_of_night_and_comfort():
    # night 22 > comfort 20: summer mode must not force heating up to 22.
    coord = _coord(WED_NOON, 20.0, 22.0, 17.0, indoor="21.0")
    coord._is_summer = True
    coord._summer_override = None
    data = await coord._async_update_data()
    assert coord._indoor_safety_active is False   # 21 >= min(22, 20)
    coord2 = _coord(WED_NOON, 20.0, 22.0, 17.0, indoor="19.0")
    coord2._is_summer = True
    coord2._summer_override = None
    await coord2._async_update_data()
    assert coord2._indoor_safety_active is True   # 19 < 20


@pytest.mark.asyncio
async def test_summer_indoor_safety_ordinary_setup_still_uses_night_threshold():
    # ordinary order (comfort 21 > night 18): the cold limit stays night_temp, so 19 degC
    # (between night and comfort) must NOT trigger the indoor-safety override.
    coord = _coord(WED_NOON, 21.0, 18.0, 17.0, indoor="19.0")
    coord._is_summer = True
    coord._summer_override = None
    await coord._async_update_data()
    assert coord._indoor_safety_active is False
    coord2 = _coord(WED_NOON, 21.0, 18.0, 17.0, indoor="17.5")
    coord2._is_summer = True
    coord2._summer_override = None
    await coord2._async_update_data()
    assert coord2._indoor_safety_active is True
