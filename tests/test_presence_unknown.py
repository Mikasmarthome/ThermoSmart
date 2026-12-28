"""Unknown or unavailable presence is not confirmed absence.

Confirmed presence and absence keep the existing handling (including the configured delays). Without a usable
person state the last confirmed decision is kept for PRESENCE_UNKNOWN_RETENTION_SECONDS, counted from the
first cycle without usable state; without a confirmed decision, or after the retention, the regular schedule
applies.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest
from homeassistant.util import dt as dt_util

from custom_components.thermosmart.const import PRESENCE_UNKNOWN_RETENTION_SECONDS as RET

from tests.test_presence_delay_runtime import _A, _B, _rig, _set, _state

LONG = timedelta(seconds=RET)


def _advance(clock, delta):
    clock.advance(delta.total_seconds())


def _away(coord):
    return coord._get_presence_state()["all_away"]


class TestConfirmedStatesKeepTheirHandling:
    def test_confirmed_absence_without_delay_is_immediate(self):
        coord, clock, timers, p = _rig(states={_A: "not_home"})
        try:
            assert _away(coord) is True
        finally:
            p.stop()

    def test_confirmed_departure_still_waits_for_the_delay(self):
        coord, clock, timers, p = _rig(departure=5, states={_A: "home"})
        try:
            assert _away(coord) is False
            _state(coord, a="not_home")
            assert _away(coord) is False
            _advance(clock, timedelta(minutes=5))
            assert _away(coord) is True
        finally:
            p.stop()


class TestUnknownIsNotAbsence:
    def test_unknown_after_confirmed_presence_stays_present(self):
        coord, clock, timers, p = _rig(states={_A: "home"})
        try:
            assert _away(coord) is False
            for value in ("unknown", "unavailable"):
                _state(coord, a=value)
                assert _away(coord) is False
        finally:
            p.stop()

    def test_unknown_after_confirmed_absence_keeps_the_absence_for_a_while(self):
        coord, clock, timers, p = _rig(states={_A: "not_home"})
        try:
            assert _away(coord) is True
            _state(coord, a="unavailable")
            assert _away(coord) is True
            assert coord._get_presence_state()["presence_reliability"] == "retained"
        finally:
            p.stop()

    def test_missing_entity_counts_as_unknown(self):
        from tests.helpers import set_hass_states
        coord, clock, timers, p = _rig(states={_A: "not_home"})
        try:
            assert _away(coord) is True
            set_hass_states(coord, {})
            assert _away(coord) is True
            assert coord._get_presence_state()["presence_reliability"] == "retained"
        finally:
            p.stop()

    def test_without_a_confirmed_decision_the_regular_schedule_applies(self):
        coord, clock, timers, p = _rig(departure=5, states={_A: "unavailable"})
        try:
            state = coord._get_presence_state()
            assert state["all_away"] is False and state["presence_reliability"] == "unknown"
            assert coord._presence_all_away_confirmed is None
        finally:
            p.stop()

    def test_unknown_never_starts_a_departure_delay(self):
        coord, clock, timers, p = _rig(departure=5, states={_A: "home"})
        try:
            _away(coord)
            _state(coord, a="unavailable")
            _away(coord)
            assert timers.scheduled == [] or all(t["delay"] > 60 * 60 for t in timers.scheduled)
            assert coord._presence_pending_target is None
        finally:
            p.stop()


class TestRetentionIsBounded:
    def test_retained_absence_ends_after_the_retention_and_falls_back_to_the_schedule(self):
        coord, clock, timers, p = _rig(states={_A: "not_home"})
        try:
            assert _away(coord) is True
            _state(coord, a="unavailable")
            assert _away(coord) is True              # first cycle without a usable state starts the period
            _advance(clock, LONG - timedelta(seconds=1))
            assert _away(coord) is True
            _advance(clock, timedelta(seconds=2))
            state = coord._get_presence_state()
            assert state["all_away"] is False and state["presence_reliability"] == "unknown"
        finally:
            p.stop()

    def test_repeated_unknown_events_do_not_extend_the_retention(self):
        coord, clock, timers, p = _rig(states={_A: "not_home"})
        try:
            _away(coord)
            _state(coord, a="unavailable")
            step = timedelta(minutes=20)
            for _ in range(5):                       # 100 min of unknown/unavailable flapping between unusable states
                _away(coord)
                _state(coord, a="unknown")
                _away(coord)
                _state(coord, a="unavailable")
                _advance(clock, step)
            _advance(clock, timedelta(minutes=21))
            assert _away(coord) is False, "the retention counts from the first unusable cycle"
        finally:
            p.stop()

    def test_one_wake_up_ends_the_retention_without_waiting_for_the_next_poll(self):
        coord, clock, timers, p = _rig(states={_A: "not_home"})
        try:
            _away(coord)
            _state(coord, a="unavailable")
            _away(coord)
            _away(coord)
            wakeups = [t for t in timers.active if t["delay"] > 60 * 60]
            assert len(wakeups) == 1 and abs(wakeups[0]["delay"] - RET) <= 2
        finally:
            p.stop()

    def test_unload_cancels_the_retention_wake_up(self):
        coord, clock, timers, p = _rig(states={_A: "not_home"})
        try:
            _away(coord)
            _state(coord, a="unavailable")
            _away(coord)
            assert timers.active
            coord.cleanup_event_listeners()
            assert timers.active == []
        finally:
            p.stop()


class TestRecovery:
    def test_usable_state_during_the_retention_resets_it_and_uses_the_normal_handling(self):
        coord, clock, timers, p = _rig(departure=5, states={_A: "home"})
        try:
            _away(coord)
            _state(coord, a="unavailable")
            _away(coord)
            _state(coord, a="not_home")              # real departure: the configured delay applies
            assert _away(coord) is False
            assert coord._presence_unknown_since is None
            assert coord._presence_pending_target is True
        finally:
            p.stop()

    def test_state_after_an_expired_retention_is_adopted_like_at_start_up(self):
        coord, clock, timers, p = _rig(departure=5, states={_A: "not_home"})
        try:
            _away(coord)
            _state(coord, a="unavailable")
            _away(coord)
            _advance(clock, LONG + timedelta(minutes=1))
            assert _away(coord) is False
            _state(coord, a="not_home")
            assert _away(coord) is True              # adopted at once, no delay: same as after a restart
            _state(coord, a="home")
            assert _away(coord) is False
        finally:
            p.stop()

    def test_a_pending_departure_is_dropped_when_the_state_becomes_unusable(self):
        coord, clock, timers, p = _rig(departure=10, states={_A: "home"})
        try:
            _away(coord)
            _state(coord, a="not_home")
            _away(coord)
            assert coord._presence_pending_target is True
            _state(coord, a="unavailable")
            assert _away(coord) is False             # the retained decision is "home"
            assert coord._presence_pending_target is None
            assert coord._presence_delay_cancel is None
        finally:
            p.stop()


class TestSeveralPersons:
    def test_one_home_one_unknown_is_present(self):
        coord, clock, timers, p = _rig(persons=(_A, _B), states={_A: "home", _B: "unavailable"})
        try:
            state = coord._get_presence_state()
            assert state["all_away"] is False and state["presence_reliability"] == "known"
        finally:
            p.stop()

    def test_one_away_one_unknown_is_not_confirmed_absence(self):
        coord, clock, timers, p = _rig(persons=(_A, _B), states={_A: "home", _B: "home"})
        try:
            assert _away(coord) is False
            _set(coord, **{_A: "not_home", _B: "unavailable"})
            assert _away(coord) is False             # B may be home: the decision stays "present"
            assert coord._get_presence_state()["presence_reliability"] == "retained"
        finally:
            p.stop()

    def test_all_known_and_away_is_absence(self):
        coord, clock, timers, p = _rig(persons=(_A, _B), states={_A: "not_home", _B: "not_home"})
        try:
            assert _away(coord) is True
        finally:
            p.stop()

    def test_everyone_unknown_without_decision_is_schedule(self):
        coord, clock, timers, p = _rig(persons=(_A, _B), states={_A: "unknown", _B: "unavailable"})
        try:
            assert _away(coord) is False
        finally:
            p.stop()

    def test_no_persons_configured_is_never_away(self):
        coord, clock, timers, p = _rig(persons=(), states={})
        try:
            assert _away(coord) is False
            assert coord._get_presence_state()["presence_reliability"] == "known"
        finally:
            p.stop()


@pytest.mark.parametrize("change", [
    datetime(2027, 3, 28, 1, 0, tzinfo=timezone.utc),
    datetime(2026, 10, 25, 1, 0, tzinfo=timezone.utc),
    datetime(2027, 1, 13, 1, 0, tzinfo=timezone.utc),
], ids=["spring", "autumn", "ordinary_night"])
@patch.object(dt_util, "DEFAULT_TIME_ZONE", ZoneInfo("Europe/Berlin"))
def test_retention_is_not_changed_by_daylight_saving(change):
    coord, clock, timers, p = _rig(states={_A: "not_home"})
    try:
        clock.set_utc(change - timedelta(minutes=30))
        assert _away(coord) is True
        _state(coord, a="unavailable")
        seen = []
        for _ in range(40):                                  # 5-minute cycles
            seen.append(_away(coord))
            _advance(clock, timedelta(minutes=5))
        assert seen.index(False) * 5 * 60 == RET
    finally:
        p.stop()
