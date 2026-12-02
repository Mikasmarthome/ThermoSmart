"""U2 — configurable absence delay, end to end through the real recommendation path.

Owner scenario: delay 30 min; the last person leaves; the normal target is retained until
the delay expires; a return before expiry cancels; continued absence applies the away target.
Schedule, safety and override priorities keep working during the pending phase.
"""
from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from custom_components.thermosmart.learning.clock import FakeClock
from tests.helpers import make_coordinator, make_state, set_hass_states

UTC = timezone.utc
A, B = "person.a", "person.b"


class Timers:
    def __init__(self):
        self.items = []

    def __call__(self, hass, delay, cb):
        e = {"delay": delay, "cb": cb, "cancelled": False}
        self.items.append(e)
        return lambda: e.__setitem__("cancelled", True)

    @property
    def active(self):
        return [t for t in self.items if not t["cancelled"]]


def rig(start, *, departure=30, arrival=0, persons=(A,), c=20.5, n=18.0, a=19.0, indoor="20.0", **extra):
    clock = FakeClock(start)
    coord = make_coordinator({
        "presence_persons": list(persons), "home_zone": "zone.home",
        "presence_departure_delay": departure, "presence_arrival_delay": arrival,
        "comfort_temp": c, "night_temp": n, "away_temp": a, "learning_enabled": False, **extra}, clock=clock)
    coord._is_summer = False
    coord.hass.async_create_task = MagicMock(side_effect=lambda co: getattr(co, "close", lambda: None)())
    timers = Timers()
    p = patch("custom_components.thermosmart.coordinator.async_call_later", timers)
    p.start()
    return coord, clock, timers, p, indoor


def put(coord, indoor, **people):
    set_hass_states(coord, {"sensor.test_temp": make_state(indoor),
                            **{k: make_state(v) for k, v in people.items()}})


async def cycle(coord):
    from custom_components.thermosmart.const import HEATING_MODE_AUTO  # noqa: F401
    presence = coord._get_presence_state()
    mode = coord._effective_mode(presence)
    rec = await coord._compute_recommendation(coord.zone_cfg, {"temperature": 10.0}, mode)
    return presence, mode, rec


NOON = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)  # Wednesday, comfort slot


@pytest.mark.asyncio
async def test_thirty_minute_absence_delay_owner_scenario():
    coord, clock, timers, p, ind = rig(NOON)
    try:
        put(coord, ind, **{A: "home"})
        _, mode, rec = await cycle(coord)
        assert rec["effective_target"] == 20.5
        put(coord, ind, **{A: "not_home"})            # the last person leaves
        _, mode, rec = await cycle(coord)
        assert mode == "auto" and rec["effective_target"] == 20.5   # previous target retained
        assert [t["delay"] for t in timers.active] == [1800]
        clock.advance(29 * 60)
        _, mode, rec = await cycle(coord)
        assert rec["effective_target"] == 20.5 and len(timers.active) == 1
        clock.advance(61)
        _, mode, rec = await cycle(coord)             # delay elapsed: away target (19.0 > night 18.0)
        assert mode == "away" and rec["effective_target"] == 19.0 and timers.active == []
    finally:
        p.stop()


@pytest.mark.asyncio
async def test_return_before_expiry_cancels_and_returns_after_expiry_use_arrival_semantics():
    coord, clock, timers, p, ind = rig(NOON, arrival=10)
    try:
        put(coord, ind, **{A: "home"}); await cycle(coord)
        put(coord, ind, **{A: "not_home"}); await cycle(coord)
        clock.advance(20 * 60)
        put(coord, ind, **{A: "home"})                # back before expiry
        _, mode, rec = await cycle(coord)
        assert mode == "auto" and rec["effective_target"] == 20.5 and timers.active == []
        clock.advance(40 * 60)
        _, mode, rec = await cycle(coord)
        assert mode == "auto"                         # nothing pending any more
        put(coord, ind, **{A: "not_home"}); await cycle(coord)
        clock.advance(31 * 60)
        _, mode, _ = await cycle(coord)
        assert mode == "away"
        put(coord, ind, **{A: "home"})                # arrival delay (10 min) still applies
        _, mode, _ = await cycle(coord)
        assert mode == "away"
        clock.advance(11 * 60)
        _, mode, _ = await cycle(coord)
        assert mode == "auto"
    finally:
        p.stop()


@pytest.mark.asyncio
async def test_zero_delay_is_immediate_like_before():
    coord, clock, timers, p, ind = rig(NOON, departure=0)
    try:
        put(coord, ind, **{A: "home"}); await cycle(coord)
        put(coord, ind, **{A: "not_home"})
        _, mode, rec = await cycle(coord)
        assert mode == "away" and rec["effective_target"] == 19.0 and timers.items == []
    finally:
        p.stop()


@pytest.mark.asyncio
async def test_multiple_persons_delay_starts_when_the_last_one_leaves():
    coord, clock, timers, p, ind = rig(NOON, persons=(A, B))
    try:
        put(coord, ind, **{A: "home", B: "home"}); await cycle(coord)
        put(coord, ind, **{A: "not_home", B: "home"}); await cycle(coord)
        assert timers.items == []                      # B still home: nothing pending
        clock.advance(10 * 60)
        put(coord, ind, **{A: "not_home", B: "not_home"}); await cycle(coord)
        assert [t["delay"] for t in timers.active] == [1800]   # starts NOW, not at A's departure
        clock.advance(25 * 60)
        _, mode, _ = await cycle(coord)
        assert mode == "auto"
        clock.advance(6 * 60)
        _, mode, _ = await cycle(coord)
        assert mode == "away"
    finally:
        p.stop()


@pytest.mark.asyncio
async def test_repeated_identical_reports_do_not_extend_or_duplicate():
    coord, clock, timers, p, ind = rig(NOON)
    try:
        put(coord, ind, **{A: "home"}); await cycle(coord)
        put(coord, ind, **{A: "not_home"})
        for _ in range(6):
            await cycle(coord); clock.advance(4 * 60)
        assert len(timers.items) == 1                  # one timer for the whole pending phase
        clock.advance(10 * 60)
        _, mode, _ = await cycle(coord)
        assert mode == "away"                          # deadline from the FIRST report (24+10 > 30)
    finally:
        p.stop()


@pytest.mark.asyncio
async def test_rapid_leave_return_leave_is_deterministic():
    coord, clock, timers, p, ind = rig(NOON)
    try:
        put(coord, ind, **{A: "home"}); await cycle(coord)
        for _ in range(3):
            put(coord, ind, **{A: "not_home"}); await cycle(coord); clock.advance(60)
            put(coord, ind, **{A: "home"}); await cycle(coord); clock.advance(60)
        assert len(timers.active) == 0 and all(t["cancelled"] for t in timers.items)
        put(coord, ind, **{A: "not_home"}); await cycle(coord)
        assert len(timers.active) == 1                 # exactly one live timer, fresh deadline
        clock.advance(29 * 60)
        assert (await cycle(coord))[1] == "auto"
    finally:
        p.stop()


@pytest.mark.asyncio
async def test_schedule_transition_continues_during_pending_absence():
    # 21:50 -> night starts at 22:00 while the absence delay (until 22:10) is pending.
    coord, clock, timers, p, ind = rig(datetime(2026, 12, 2, 21, 40, tzinfo=UTC))
    try:
        put(coord, ind, **{A: "home"}); await cycle(coord)
        put(coord, ind, **{A: "not_home"})
        _, mode, rec = await cycle(coord)
        assert rec["effective_target"] == 20.5
        clock.advance(25 * 60)                          # 22:05: schedule moved to night, still pending
        _, mode, rec = await cycle(coord)
        assert mode == "auto" and rec["effective_target"] == 18.0
        clock.advance(10 * 60)
        _, mode, rec = await cycle(coord)
        assert mode == "away" and rec["effective_target"] == 19.0
    finally:
        p.stop()


@pytest.mark.asyncio
async def test_pending_absence_does_not_override_manual_override_or_vacation():
    from custom_components.thermosmart.const import HEATING_MODE_VACATION
    coord, clock, timers, p, ind = rig(NOON)
    try:
        put(coord, ind, **{A: "home"}); await cycle(coord)
        coord._override = 23.0
        coord._override_schedule_period = coord._current_schedule_period()
        put(coord, ind, **{A: "not_home"})
        _, mode, rec = await cycle(coord)
        assert rec["effective_target"] == 23.0 and rec["override_active"] is True
        coord._override = None
        coord._mode = HEATING_MODE_VACATION            # explicit non-auto mode keeps precedence
        _, mode, rec = await cycle(coord)
        assert mode == HEATING_MODE_VACATION
    finally:
        p.stop()


@pytest.mark.asyncio
async def test_pending_absence_does_not_cancel_a_running_preheat():
    coord, clock, timers, p, ind = rig(datetime(2026, 12, 2, 4, 30, tzinfo=UTC), indoor="17.0")
    try:
        put(coord, "17.0", **{A: "home"})
        _, _, rec = await cycle(coord)
        assert rec["preheat_active"] is True
        put(coord, "17.5", **{A: "not_home"})
        clock.advance(300)
        _, mode, rec = await cycle(coord)
        assert mode == "auto" and rec["preheat_active"] is True and rec["effective_target"] == 20.5
    finally:
        p.stop()


@pytest.mark.asyncio
async def test_unknown_and_unavailable_are_treated_as_not_home_but_debounced():
    coord, clock, timers, p, ind = rig(NOON)
    try:
        put(coord, ind, **{A: "home"}); await cycle(coord)
        put(coord, ind, **{A: "unavailable"})          # entity flicker
        _, mode, _ = await cycle(coord)
        assert mode == "auto" and len(timers.active) == 1
        clock.advance(60)
        put(coord, ind, **{A: "home"})                  # recovers inside the delay
        _, mode, _ = await cycle(coord)
        assert mode == "auto" and timers.active == []
    finally:
        p.stop()


@pytest.mark.asyncio
async def test_unload_cancels_timer_and_wakeup_after_shutdown_issues_no_refresh():
    coord, clock, timers, p, ind = rig(NOON)
    try:
        put(coord, ind, **{A: "home"}); await cycle(coord)
        put(coord, ind, **{A: "not_home"}); await cycle(coord)
        assert len(timers.active) == 1
        coord.cleanup_event_listeners()
        assert timers.active == []
        coord.hass.async_create_task.reset_mock()
        coord._shutting_down = True
        coord._presence_delay_expired(None)             # a late callback must be inert
        coord.hass.async_create_task.assert_not_called()
    finally:
        p.stop()


@pytest.mark.asyncio
async def test_follow_up_refresh_when_the_wakeup_fires_during_a_cycle():
    coord, clock, timers, p, ind = rig(NOON)
    try:
        put(coord, ind, **{A: "home"}); await cycle(coord)
        put(coord, ind, **{A: "not_home"}); await cycle(coord)
        coord.hass.async_create_task.reset_mock()
        coord._cycle_running = True                     # slow coordinator cycle in progress
        coord._presence_delay_expired(None)
        coord.hass.async_create_task.assert_not_called()
        assert coord._followup_pending is True          # coalesced into the follow-up refresh
    finally:
        p.stop()


@pytest.mark.asyncio
async def test_config_change_while_pending_is_discarded_by_reload_semantics():
    coord, clock, timers, p, ind = rig(NOON)
    try:
        put(coord, ind, **{A: "home"}); await cycle(coord)
        put(coord, ind, **{A: "not_home"}); await cycle(coord)
        coord.cleanup_event_listeners()                 # what the update listener's reload does
        coord2 = make_coordinator({"presence_persons": [A], "home_zone": "zone.home",
                                   "presence_departure_delay": 5}, clock=clock)
        set_hass_states(coord2, {A: make_state("not_home")})
        assert coord2._get_presence_state()["all_away"] is True   # restart adopts reality, no stale pending
    finally:
        p.stop()
