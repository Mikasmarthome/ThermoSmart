"""Window contacts across HA restart, integration reload and delayed entity creation.

Real-world finding (2026-12-10): after an HA restart ThermoSmart reported windows as open. The
poll path reconstructs an in-progress close delay from HA's ``last_changed`` so a reload inside a
real close delay keeps it; after a restart that timestamp is the contact's initialisation (or its
``unavailable``/``unknown`` placeholder), not a window closing. Rules under test:

* a close delay is reconstructed only from a confirmed ``off`` while HA is running;
* ``unavailable``/``unknown`` is never a close and never an open;
* a contact first looked at during startup (present or not yet created) is startup-initialised;
* entity creation (``old_state is None``) is not a close;
* genuine open/close events and configured delays are unchanged.

Pure-Python harness (MagicMock hass, FakeClock); runs on the Windows host and in Docker.
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest
from homeassistant.core import CoreState
from homeassistant.util import dt as dt_util

from custom_components.thermosmart.export import _learning_research_daily_export
from custom_components.thermosmart.learning.clock import FakeClock
from custom_components.thermosmart.learning.storage.research_daily_serialization import (
    deserialize_research_daily_bucket,
)
from custom_components.thermosmart.window import PAUSE_LOG_ENTRIES, WindowPauseLog
from tests.helpers import make_coordinator, make_state
from tests.test_switch_safety_handover import T, world  # noqa: F401  (fixture)

_T0 = datetime(2026, 12, 10, 7, 0, tzinfo=timezone.utc)
W1, W2, W3 = "binary_sensor.w1", "binary_sensor.w2", "binary_sensor.w3"


def _st(value, changed):
    s = make_state(value)
    s.last_changed = changed
    return s


class _Zone:
    def __init__(self, phase, sensors=(W1,), open_delay=5, close_delay=2):
        self.clock = FakeClock(_T0)
        self.c = make_coordinator({"window_sensors": list(sensors), "window_open_delay": open_delay,
                                   "window_close_delay": close_delay}, clock=self.clock)
        self.c.hass.state = phase
        # Refresh requests from the listener: close the coroutine (the mock loop never runs it).
        self.c.hass.async_create_task.side_effect = lambda coro, *a, **k: coro.close()
        self.states: dict = {}
        self.c.hass.states.get.side_effect = lambda eid: self.states.get(eid)
        self._cb = None

    @property
    def now(self):
        return self.clock.now_utc()

    def ago(self, **kw):
        return self.now - timedelta(**kw)

    def set(self, eid, value, changed=None):
        self.states[eid] = _st(value, changed if changed is not None else self.now)

    def remove(self, eid):
        self.states.pop(eid, None)

    def advance(self, **kw):
        self.clock.set_utc(self.now + timedelta(**kw))

    def running(self):
        self.c.hass.state = CoreState.running

    def open(self) -> bool:
        return self.c._check_window_open(self.c.zone_cfg)

    def listener(self):
        captured = {}

        def _fake_track(hass, entity_ids, cb):
            captured[tuple(entity_ids)] = cb
            return lambda: None

        with patch("custom_components.thermosmart.coordinator.async_track_state_change_event",
                   side_effect=_fake_track):
            self.c.setup_event_listeners()
        for ents, cb in captured.items():
            if W1 in ents:
                self._cb = cb
                return cb
        raise AssertionError("no window listener registered")

    def event(self, eid, old, new):
        """Apply a state change: update the state machine, then fire the listener."""
        if new is None:
            self.remove(eid)
        else:
            self.set(eid, new)
        e = MagicMock()
        e.data = {"entity_id": eid,
                  "old_state": None if old is None else MagicMock(state=old),
                  "new_state": None if new is None else self.states[eid]}
        self._cb(e)


# ───────────────────────── restart ─────────────────────────

class TestRestartAllClosed:
    def test_single_closed_contact_fresh_init_is_closed(self):
        z = _Zone(CoreState.starting)
        z.set(W1, "off", z.ago(seconds=20))
        assert z.open() is False

    def test_not_running_phase_counts_as_startup(self):
        z = _Zone(CoreState.not_running)
        z.set(W1, "off", z.ago(seconds=1))
        assert z.open() is False

    def test_all_closed_multiple_contacts_stay_closed_through_running(self):
        z = _Zone(CoreState.starting, sensors=(W1, W2, W3))
        for w in (W1, W2, W3):
            z.set(w, "off", z.ago(seconds=10))
        assert z.open() is False
        z.running()
        z.advance(seconds=30)
        assert z.open() is False
        z.advance(minutes=5)
        assert z.open() is False


class TestTemporaryUnknownUnavailable:
    def test_unavailable_during_startup_then_off_is_never_open(self):
        z = _Zone(CoreState.starting)
        z.listener()
        z.set(W1, "unavailable", z.ago(seconds=5))
        assert z.open() is False
        z.advance(seconds=40)
        z.event(W1, "unavailable", "off")
        z.running()
        assert z.open() is False

    def test_unknown_during_startup_is_not_open(self):
        z = _Zone(CoreState.starting)
        z.set(W1, "unknown", z.ago(seconds=5))
        assert z.open() is False

    def test_unknown_or_unavailable_on_reload_is_not_a_close(self):
        for value in ("unknown", "unavailable"):
            z = _Zone(CoreState.running)
            z.set(W1, value, z.ago(seconds=30))
            assert z.open() is False, value

    def test_contact_that_stays_unavailable_is_never_open(self):
        z = _Zone(CoreState.running)
        z.set(W1, "unavailable", z.ago(seconds=30))
        for _ in range(4):
            assert z.open() is False
            z.advance(minutes=5)

    def test_short_dropout_of_a_closed_contact_in_operation_is_not_open(self):
        z = _Zone(CoreState.running)
        z.set(W1, "off", z.ago(days=1))
        z.listener()
        assert z.open() is False
        z.event(W1, "off", "unavailable")
        assert z.open() is False
        z.advance(seconds=40)
        z.event(W1, "unavailable", "off")
        assert z.open() is False


class TestDelayedEntityCreation:
    def test_missing_at_startup_created_closed_after_running(self):
        z = _Zone(CoreState.starting)
        assert z.open() is False                         # entity does not exist yet
        z.running()
        z.advance(seconds=60)
        z.set(W1, "off", z.ago(seconds=20))              # created by MQTT/ZHA after start
        assert z.open() is False

    def test_missing_at_startup_created_unavailable_after_running(self):
        z = _Zone(CoreState.starting)
        assert z.open() is False
        z.running()
        z.advance(seconds=60)
        z.set(W1, "unavailable", z.ago(seconds=10))
        assert z.open() is False

    def test_creation_event_while_running_is_not_a_close(self):
        # Contact integration reloaded while ThermoSmart keeps running: entity removed and recreated.
        z = _Zone(CoreState.running)
        z.listener()
        z.event(W1, None, "off")                         # creation: old_state is None
        assert z.open() is False
        z.advance(seconds=30)
        assert z.open() is False

    def test_created_open_contact_still_gets_open_protection(self):
        z = _Zone(CoreState.starting)
        assert z.open() is False
        z.running()
        z.set(W1, "on", z.ago(seconds=5))
        assert z.open() is False                         # configured open delay still applies
        z.advance(minutes=5)
        assert z.open() is True


# ───────────────────────── genuine events ─────────────────────────

class TestGenuineOpenClose:
    def test_open_window_during_restart_is_open_immediately_when_long_open(self):
        z = _Zone(CoreState.starting)
        z.set(W1, "on", z.ago(hours=1))
        assert z.open() is True

    def test_open_window_freshly_initialised_keeps_the_open_delay(self):
        z = _Zone(CoreState.starting)
        z.set(W1, "on", z.ago(seconds=10))
        assert z.open() is False
        z.advance(minutes=5)
        assert z.open() is True

    def test_live_open_and_close_keep_both_configured_delays(self):
        z = _Zone(CoreState.running)
        z.set(W1, "off", z.ago(days=1))
        z.listener()
        z.event(W1, "off", "on")
        assert z.open() is False
        z.advance(minutes=5)
        assert z.open() is True
        z.event(W1, "on", "off")
        assert z.open() is True                          # close delay holds
        z.advance(minutes=1, seconds=59)
        assert z.open() is True
        z.advance(seconds=2)
        assert z.open() is False

    def test_short_airing_after_restart_starts_no_close_delay(self):
        z = _Zone(CoreState.starting)
        z.set(W1, "off", z.ago(seconds=10))
        z.listener()
        z.running()
        z.event(W1, "off", "on")
        z.advance(minutes=1)
        z.event(W1, "on", "off")
        assert z.open() is False


class TestReload:
    def test_reload_inside_a_real_close_delay_keeps_it(self):
        z = _Zone(CoreState.running)
        z.set(W1, "off", z.ago(seconds=30))
        assert z.open() is True
        z.advance(seconds=89)
        assert z.open() is True
        z.advance(seconds=2)
        assert z.open() is False

    def test_reload_inside_a_long_configured_close_delay_keeps_the_remainder(self):
        z = _Zone(CoreState.running, close_delay=15)
        z.set(W1, "off", z.ago(minutes=5))
        assert z.open() is True
        z.advance(minutes=9, seconds=59)
        assert z.open() is True
        z.advance(seconds=2)
        assert z.open() is False

    def test_reload_long_after_close_is_closed(self):
        z = _Zone(CoreState.running, close_delay=15)
        z.set(W1, "off", z.ago(minutes=16))
        assert z.open() is False


class TestLongCloseDelay:
    def test_restart_with_long_close_delay_and_unavailable_contact(self):
        z = _Zone(CoreState.starting, close_delay=30)
        z.set(W1, "unavailable", z.ago(seconds=2))
        assert z.open() is False
        z.running()
        z.set(W1, "off", z.ago(seconds=0))
        z.advance(minutes=1)
        assert z.open() is False

    def test_restart_with_long_close_delay_and_closed_contact(self):
        z = _Zone(CoreState.starting, close_delay=30)
        z.set(W1, "off", z.ago(seconds=2))
        assert z.open() is False
        z.running()
        z.advance(minutes=10)
        assert z.open() is False


class TestMultipleContacts:
    def test_reload_with_one_unavailable_contact_does_not_open_the_zone(self):
        z = _Zone(CoreState.running, sensors=(W1, W2))
        z.set(W1, "off", z.ago(days=1))
        z.set(W2, "unavailable", z.ago(seconds=15))
        assert z.open() is False

    def test_one_genuinely_open_contact_opens_the_zone_despite_unavailable_others(self):
        z = _Zone(CoreState.starting, sensors=(W1, W2, W3))
        z.set(W1, "on", z.ago(hours=2))
        z.set(W2, "unavailable", z.ago(seconds=3))
        z.set(W3, "off", z.ago(seconds=3))
        assert z.open() is True

    def test_contacts_becoming_available_at_different_times(self):
        z = _Zone(CoreState.starting, sensors=(W1, W2, W3))
        z.listener()
        z.set(W1, "off", z.ago(seconds=5))               # missing unavailable
        z.set(W3, "unavailable", z.ago(seconds=5))
        assert z.open() is False
        z.running()
        z.advance(seconds=30)
        z.event(W3, "unavailable", "off")
        assert z.open() is False
        z.advance(seconds=30)
        z.event(W2, None, "off")                         # created late
        assert z.open() is False
        z.advance(seconds=30)
        assert z.open() is False

    def test_contacts_are_decided_independently_after_restart(self):
        z = _Zone(CoreState.starting, sensors=(W1, W2))
        z.set(W1, "off", z.ago(seconds=10))
        z.set(W2, "on", z.ago(hours=2))
        assert z.open() is True
        z.set(W2, "off", z.now)                          # genuine close seen by the poll first
        assert z.open() is True                          # configured close delay
        z.advance(minutes=2, seconds=1)
        assert z.open() is False


# ───────────────────────── shared close transition ─────────────────────────

class TestW2SharedTransition:
    """A genuine open -> closed transition starts the configured close delay exactly once, whether
    the poll or the event listener sees it first; duplicates never extend it."""

    def _open_confirmed(self, close_delay=2):
        z = _Zone(CoreState.running, close_delay=close_delay)
        z.set(W1, "off", z.ago(days=1))
        z.listener()
        z.event(W1, "off", "on")
        z.advance(minutes=5)
        assert z.open() is True
        z.advance(minutes=1)
        return z

    def _close_state_only(self, z):
        z.set(W1, "off")                                 # state machine updated, listener not yet run

    def _fire_close_event(self, z):
        e = MagicMock()
        e.data = {"entity_id": W1, "old_state": MagicMock(state="on"), "new_state": z.states[W1]}
        z._cb(e)

    def test_poll_first_then_listener_starts_the_delay_once(self):
        z = self._open_confirmed()
        self._close_state_only(z)
        assert z.open() is True                          # poll saw the close first: delay runs
        closed_at = z.c._window_close_at[W1]
        z.advance(seconds=30)
        self._fire_close_event(z)                        # listener arrives late
        assert z.c._window_close_at[W1] == closed_at     # not restarted, not extended
        z.advance(minutes=1, seconds=29)
        assert z.open() is True
        z.advance(seconds=2)
        assert z.open() is False

    def test_listener_first_then_poll(self):
        z = self._open_confirmed()
        z.event(W1, "on", "off")
        closed_at = z.c._window_close_at[W1]
        assert z.open() is True
        assert z.open() is True                          # repeated polls: same delay
        assert z.c._window_close_at[W1] == closed_at
        z.advance(minutes=2, seconds=1)
        assert z.open() is False

    def test_duplicate_observations_do_not_extend_the_delay(self):
        z = self._open_confirmed()
        self._close_state_only(z)
        assert z.open() is True
        closed_at = z.c._window_close_at[W1]
        for _ in range(3):
            z.advance(seconds=20)
            self._fire_close_event(z)
            assert z.open() is True
        assert z.c._window_close_at[W1] == closed_at
        z.advance(minutes=1, seconds=1)
        assert z.open() is False

    def test_reopening_cancels_the_close_delay_on_either_path(self):
        for poll_first in (True, False):
            z = self._open_confirmed()
            z.event(W1, "on", "off")
            z.advance(seconds=30)
            if poll_first:
                z.set(W1, "on")                          # poll sees the reopening first
                assert z.open() is False                 # new opening: open delay again
                assert W1 not in z.c._window_close_at
            else:
                z.event(W1, "off", "on")
                assert W1 not in z.c._window_close_at and z.open() is False
            z.advance(minutes=5)
            assert z.open() is True

    def test_short_airing_starts_no_close_delay_on_either_path(self):
        for poll_first in (True, False):
            z = _Zone(CoreState.running)
            z.set(W1, "off", z.ago(days=1))
            z.listener()
            z.event(W1, "off", "on")
            z.advance(minutes=2)
            if poll_first:
                self._close_state_only(z)
                assert z.open() is False
                self._fire_close_event(z)
            else:
                z.event(W1, "on", "off")
            assert z.open() is False and W1 not in z.c._window_close_at

    def test_unavailable_while_open_is_no_closing_event(self):
        z = self._open_confirmed()
        z.event(W1, "on", "unavailable")
        assert z.open() is True                          # last reliable state: still open
        assert W1 not in z.c._window_close_at
        z.advance(minutes=30)
        assert z.open() is True
        z.event(W1, "unavailable", "off")                # the real close
        assert z.open() is True
        z.advance(minutes=2, seconds=1)
        assert z.open() is False

    def test_unknown_during_close_delay_neither_extends_nor_cancels_it(self):
        z = self._open_confirmed()
        z.event(W1, "on", "off")
        closed_at = z.c._window_close_at[W1]
        z.advance(seconds=30)
        z.event(W1, "off", "unknown")
        assert z.open() is True and z.c._window_close_at[W1] == closed_at
        z.advance(minutes=1, seconds=31)
        assert z.open() is False

    def test_long_close_delay_poll_first(self):
        z = self._open_confirmed(close_delay=20)
        self._close_state_only(z)
        assert z.open() is True
        self._fire_close_event(z)
        z.advance(minutes=19, seconds=59)
        assert z.open() is True
        z.advance(seconds=2)
        assert z.open() is False


# ── Detection without a window contact: it always ends, and the same fall never restarts it ──

class _SlopeZone(_Zone):
    """No contact. The room temperature follows the given slope (°C/min) from cycle to cycle."""

    def __init__(self, sensors=()):
        super().__init__(CoreState.running, sensors=sensors)
        self.temp = 100.0                                    # far enough to fall for hours
        self.c._check_window_open(self.c.zone_cfg, current_temp=self.temp)

    def cycle(self, slope, known=True, minutes=5.0):
        self.advance(minutes=minutes)
        self.temp += slope * minutes
        return self.c._check_window_open(
            self.c.zone_cfg, current_temp=self.temp if known else None)

    def trigger(self):
        assert [self.cycle(-0.1) for _ in range(3)] == [False, False, True]


def test_slope_detection_closes_at_a_constant_temperature():
    z = _SlopeZone()
    z.trigger()
    seen = [z.cycle(0.0) for _ in range(72)]             # 6 h constant
    assert seen.index(False) <= 5
    assert not any(seen[seen.index(False):])


def test_slope_detection_keeps_a_real_fall_until_the_maximum_duration():
    z = _SlopeZone()
    z.trigger()
    assert all(z.cycle(-0.1) for _ in range(11))         # 55 min after the trigger
    assert z.cycle(-0.1) is False                        # 60 min


def test_slope_detection_ends_a_slow_cool_down_at_the_maximum_duration():
    # Cooling at 0.02 °C/min after a false alarm is above the close tolerance: only the limit ends it.
    z = _SlopeZone()
    z.trigger()
    seen = [z.cycle(-0.02) for _ in range(24)]
    assert seen.index(False) == 11
    assert not any(seen[11:])


def test_same_old_slope_does_not_trigger_again_after_the_maximum_duration():
    z = _SlopeZone()
    z.trigger()
    for _ in range(12):
        z.cycle(-0.1)
    # The same fall goes on: normal cycles, cycles seconds apart, and a fall that only slows down.
    assert not any(z.cycle(-0.1) for _ in range(48))
    assert not any(z.cycle(-0.1, minutes=0.2) for _ in range(20))
    assert not any(z.cycle(-0.03) for _ in range(12))
    assert not any(z.cycle(-0.1) for _ in range(12))


def test_a_new_fall_after_the_temperature_settled_is_detected_again():
    z = _SlopeZone()
    z.trigger()
    for _ in range(20):
        z.cycle(-0.1)
    assert not any(z.cycle(0.0) for _ in range(6))
    # The smoothed slope starts near zero now, so a new detection needs three fresh points.
    assert [z.cycle(-0.1) for _ in range(3)] == [False, False, True]
    assert all(z.cycle(-0.1) for _ in range(11))         # and gets the full duration again
    assert z.cycle(-0.1) is False


def test_maximum_duration_holds_without_a_room_temperature():
    z = _SlopeZone()
    z.trigger()
    seen = [z.cycle(-0.1, known=False) for _ in range(14)]
    assert seen.index(False) == 11 and not any(seen[11:])
    assert z.cycle(-0.1) is False                        # reading back, still falling


def test_maximum_duration_survives_a_clock_set_back():
    z = _SlopeZone()
    z.trigger()
    z.advance(hours=-5)
    seen = [z.cycle(-0.1) for _ in range(14)]
    assert seen.index(False) <= 12


def test_maximum_duration_is_not_changed_by_daylight_saving(monkeypatch):
    from zoneinfo import ZoneInfo
    berlin = ZoneInfo("Europe/Berlin")
    for start in (datetime(2026, 10, 25, 0, 20, tzinfo=timezone.utc),
                  datetime(2027, 3, 28, 0, 20, tzinfo=timezone.utc)):
        z = _SlopeZone()
        z.clock.set_utc(start)
        monkeypatch.setattr(z.c, "_now_local", lambda z=z: z.now.astimezone(berlin))
        z.cycle(0.0)                                     # measured from this time on
        z.trigger()
        assert [z.cycle(-0.1) for _ in range(12)].index(False) == 11


# ── Cycles seconds apart (an entity change triggers an extra cycle) ──────────

def _window_run(cycles):
    """Real temperature filter and window detection. ``cycles``: (second, sensor reading).
    Returns the second of the first detection, or None."""
    from tests import test_sensor_trust as sim

    c, sensor = sim._coord(learning=False), sim.Sensor(cycles[0][1])
    c._resolve_base_target = lambda mode, cfg: 20.0
    for second, reading in cycles:
        now = sim.T0 + timedelta(seconds=second)
        c._clock.set_utc(now)
        sensor.tick(reading, now)
        table = {sim.T: sensor.state(), sim.TRV: sim._trv_state(reading, 20.0)}
        c.hass.states.get = lambda eid, _t=table: _t.get(eid)
        sim._arun(c._compute_recommendation(
            c.zone_cfg, sim.make_weather_data(outdoor_temp=5.0), sim.HEATING_MODE_COMFORT))
        if c._slope_window_active:
            return second
    return None


def _with_extra(regular, extra):
    """Every regular cycle is followed by extra cycles after ``extra`` seconds."""
    return sorted({t + d for t in regular for d in (0, *extra)})


@pytest.mark.parametrize("extra", [
    (87, 112, 117, 123), (30, 47, 78, 112), (18, 77, 121, 129), (70, 75, 80, 85, 90, 95)])
def test_one_small_step_and_extra_cycles_are_no_window(extra):
    """A steady room reports one step of 0.2 °C; extra cycles follow within the next minutes."""
    times = [*range(-1800, 0, 300), *sorted({0, 147, 215, 225, 275, *extra}), 575, 875]
    assert _window_run([(t, 20.9 if t < 0 else 20.7) for t in times]) is None


def test_extra_cycles_do_not_count_one_measurement_twice():
    z = _SlopeZone()
    assert [z.cycle(-0.1), z.cycle(-0.1)] == [False, False]
    for _ in range(20):                                  # 20 s: nothing new was measured
        assert z.cycle(0.0, minutes=1 / 60) is False
    assert z.cycle(-0.1) is True


@pytest.mark.parametrize("extra", [(), (5,), (5, 20), (10, 25, 50), tuple(range(40, 300, 40))],
                         ids=["none", "one", "two", "three", "every_40_s"])
@pytest.mark.parametrize("rate", [0.1, 0.15, 0.2])
def test_a_real_fall_is_detected_with_and_without_extra_cycles(rate, extra):
    times = _with_extra(range(-1200, 3600, 300), extra)
    detected = _window_run([(t, round(21.0 - rate * max(0, t) / 60, 1)) for t in times])
    assert detected is not None and detected <= 2700


@pytest.mark.parametrize("extra", [(), (5, 20), (60, 120, 180, 240), (70, 140, 210),
                                   tuple(range(40, 300, 40))])
@pytest.mark.parametrize("rate", [0.01, 0.02, 0.03])
def test_normal_cooling_is_no_window(rate, extra):
    times = _with_extra(range(-1200, 3 * 3600, 300), extra)
    assert _window_run([(t, round(21.0 - rate * max(0, t) / 60, 1)) for t in times]) is None


def _cycle_times(short, end, seed=0):
    """Cycle times (s): 5 minutes apart, but an extra cycle comes after 1-3 minutes for the given
    share of them; "burst": now and then ten cycles in a row, about a minute apart."""
    rng, t, burst, times = random.Random(seed), -3600.0, 0, []
    while t < end:
        times.append(round(t))
        if short == "burst" and not burst and rng.random() < 0.1:
            burst = 10
        if burst:
            burst -= 1
            t += rng.uniform(60, 75)
        elif short != "burst" and rng.random() < short:
            t += rng.uniform(60, 180)
        else:
            t += 300
    return times


def _falling(times, rate, resolution=0.1):
    """Sensor readings of a room that falls by ``rate`` °C/min from second 0 on."""
    return [(t, round(round((21.0 - rate * max(0, t) / 60) / resolution) * resolution, 1))
            for t in times]


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("short", [0.1, 0.3, 0.6, "burst"])
@pytest.mark.parametrize(("per_hour", "resolution"), [(1.2, 0.1), (1.5, 0.1), (1.8, 0.1), (1.2, 1.0)])
def test_cooling_is_no_window_however_far_apart_the_cycles_are(per_hour, resolution, short, seed):
    times = _cycle_times(short, 6 * 3600, seed)
    assert _window_run(_falling(times, per_hour / 60, resolution)) is None


@pytest.mark.parametrize(("rate", "minutes"), [(0.1, 30), (0.15, 25), (0.2, 20), (0.3, 15)])
def test_a_real_fall_is_detected_as_fast_as_before_at_normal_cycles(rate, minutes):
    times = range(-3600, 3600, 300)
    assert _window_run(_falling(times, rate)) == minutes * 60


@pytest.mark.parametrize("short", [0.1, 0.3, 0.6, "burst"])
@pytest.mark.parametrize(("rate", "minutes"), [(0.1, 45), (0.15, 32), (0.2, 27)])
def test_a_real_fall_is_detected_in_time_however_far_apart_the_cycles_are(rate, minutes, short):
    for seed in range(3):
        detected = _window_run(_falling(_cycle_times(short, 3600, seed), rate))
        assert detected is not None and detected <= minutes * 60


def test_a_gap_and_a_clock_set_back_count_as_no_measurement():
    for jump in (31.0, -300.0):
        z = _SlopeZone()
        z.cycle(-0.1)
        z.cycle(-0.1)
        ema = z.c._slope_win_ema
        z.advance(minutes=jump)
        z.temp -= 5.0
        assert z.cycle(0.0, minutes=0) is False and z.c._slope_win_ema == ema
        assert z.cycle(-0.1) is True, "measured again from there"


def test_a_contact_zone_ignores_the_slope_and_has_no_maximum_duration():
    z = _SlopeZone(sensors=(W1,))
    z.set(W1, "off", z.ago(hours=3))
    assert not any(z.cycle(-0.1) for _ in range(6))
    z.set(W1, "on")
    assert z.cycle(0.0) is True                          # open delay (5 min) elapsed
    assert all(z.cycle(0.0) for _ in range(24))          # 2 h open, constant temperature
    assert not z.c._slope_window_active and not z.c._slope_window_blocked


# ── After the maximum duration the window may still be open: control resumes, learning does not ──

def _learning_run(room, target, hours, *, contact=None, open_delay=5):
    """Real control cycle and real learning controller, 5-minute cycles.

    ``contact``: (hour, state) changes of a window contact, reported by event between the cycles."""
    from custom_components.thermosmart.const import HEATING_MODE_COMFORT
    from custom_components.thermosmart.coordinator import ThermoSmartCoordinator
    from tests import test_sensor_trust as sim
    from tests.helpers_ha_runtime import DispatchingCoordinator, attach_shadow

    class _Coordinator(DispatchingCoordinator):
        _check_heating_failure = ThermoSmartCoordinator._check_heating_failure

    async def _service(*_a, **_k):
        return None

    zone = {"temp_sensors": [sim.T], "climate_entities": [sim.TRV], "learning_enabled": True}
    if contact is not None:
        zone.update(window_sensors=[W1], window_open_delay=open_delay, window_close_delay=2)
    base = make_coordinator(zone)
    with patch("homeassistant.helpers.frame.report_usage"):
        c = _Coordinator(base.hass, base.entry, base.weather_engine)
    c._clock = FakeClock(sim.T0)
    c._last_written_setpoints = {}
    c._mode, c._is_summer = HEATING_MODE_COMFORT, False
    c._active_control = c._active_control_initialized = True
    c.hass.services.async_call = _service
    c.hass.async_create_task = lambda coro: coro.close() if hasattr(coro, "close") else None
    shadow = attach_shadow(c, clock=c._clock)
    cycles = []

    def _spy(name):
        real = getattr(shadow, name)

        def _call(*args, **kwargs):
            if name == "observe_safe":
                cycles.append({"ts": c._clock.now_utc(), "blocked": c._slope_window_blocked,
                               "learning_window": args[0]["window_open"], "disturbed": []})
            else:
                cycles[-1]["disturbed"].append(kwargs["disturbed"])
            return real(*args, **kwargs)
        setattr(shadow, name, _call)

    for name in ("observe_safe", "observe_preheat_timing_safe", "observe_setpoint_tpi_safe"):
        _spy(name)
    real_check = c._check_window_open
    control, pending = [], list(contact or ())
    now = {"state": _st("off", sim.T0 - timedelta(days=1))}
    if contact is not None:
        listeners = {}
        with patch("custom_components.thermosmart.coordinator.async_track_state_change_event",
                   side_effect=lambda _h, ids, cb: listeners.update(dict.fromkeys(ids, cb)) or (lambda: None)):
            c.setup_event_listeners()

    def _check(*args, **kwargs):
        if contact is not None:
            ts = c._clock.now_utc()
            while pending and sim.T0 + timedelta(hours=pending[0][0]) <= ts:
                hour, value = pending.pop(0)
                c._clock.set_utc(sim.T0 + timedelta(hours=hour))
                old, now["state"] = now["state"], _st(value, c._clock.now_utc())
                event = MagicMock()
                event.data = {"entity_id": W1, "old_state": old, "new_state": now["state"]}
                with patch("custom_components.thermosmart.coordinator.async_call_later"):
                    listeners[W1](event)
            c._clock.set_utc(ts)
            others = c.hass.states.get
            c.hass.states.get = lambda eid: now["state"] if eid == W1 else others(eid)
        control.append(real_check(*args, **kwargs))
        return control[-1]

    c._check_window_open = _check
    model = shadow._runtime._zone(shadow._zone).setpoint_tpi
    real_window, shadow.settled_windows = model._observe_window, []
    model._observe_window = lambda w: (
        shadow.settled_windows.append((w[0].ts, w[-1].ts)) or real_window(w))
    _c, log = sim.run(hours, room, target, coord=c, full_cycle=True, trv_temp=lambda h, r: r + 0.5)
    assert len(control) == len(cycles) == len(log) and shadow._errors == 0
    for cycle, window, entry in zip(cycles, control, log):
        cycle.update(window=window, h=entry["h"], command=(entry["trv_setpoint"], entry["duty"]))
    return shadow, cycles


def test_nothing_is_learned_while_the_window_may_still_be_open():
    # Window opened at 3 h: fast drop, then the room keeps cooling at 1.2 K/h above a low target.
    def room(h):
        t = max(0.0, h - 3.0)
        return 21.0 - 6.0 * min(t, 0.5) - 1.2 * max(0.0, t - 0.5)

    shadow, cycles = _learning_run(room, lambda h: 21.0 if h < 2.5 else 8.0, 9)
    blocked = [c for c in cycles if c["blocked"]]
    assert len(blocked) > 24                             # hours after the maximum duration
    assert not any(c["window"] for c in blocked)         # control: no window any more
    assert all(c["learning_window"] is True for c in blocked)
    assert all(c["disturbed"] == [True, True] for c in blocked)
    kinds = {e["episode_type"] for e in shadow.episode_history_snapshot().values()}
    assert "passive_cooling" not in kinds                # was learned as the room's heat loss
    assert shadow.read_heat_loss_rate_safe()[1] == "cold_start"


def test_learning_resumes_once_the_temperature_has_settled():
    def room(h):
        t = min(max(0.0, h - 3.0), 3.0)
        return 21.0 - 6.0 * min(t, 0.5) - 1.2 * max(0.0, t - 0.5)

    _shadow, cycles = _learning_run(room, lambda h: 21.0 if h < 2.5 else 8.0, 9)
    assert any(c["blocked"] for c in cycles)
    last = cycles[-12:]
    assert not any(c["blocked"] or c["learning_window"] for c in last)
    assert all(c["disturbed"] == [False, False] for c in last)


def test_learning_is_untouched_without_a_window_detection():
    # A slow cool-down never triggers: the same rate is learned as before.
    shadow, cycles = _learning_run(
        lambda h: 21.0 - 1.2 * max(0.0, h - 3.0), lambda h: 21.0 if h < 2.5 else 8.0, 9)
    assert not any(c["window"] or c["blocked"] or c["learning_window"] for c in cycles)
    assert shadow.read_heat_loss_rate_safe()[1] == "valid"


# ── An open contact disturbs learning at once, control only after the open delay ──

def _cooling(h):
    """Heated until 2.5 h; the window opened at 3 h cools the room by 1.2 K/h."""
    return 21.0 - 1.2 * max(0.0, h - 3.0)


def _learned_from(shadow, opened, closed):
    """Everything learned from a time in which the window was open (hours)."""
    from tests.test_sensor_trust import T0
    since, until = (T0 + timedelta(hours=h) for h in (opened, closed))
    spans = [("settled window", *w) for w in shadow.settled_windows]
    spans += [(e["episode_type"], *(datetime.fromisoformat(e[k]) for k in ("start_ts", "end_ts")))
              for e in shadow.episode_history_snapshot().values()]
    return [s for s in spans if s[1] < until and s[2] > since]


def test_nothing_is_learned_during_the_open_delay():
    shadow, cycles = _learning_run(_cooling, lambda h: 21.0 if h < 2.5 else 8.0, 4.0,
                                   contact=[(3.01, "on")], open_delay=60)
    delay = [c for c in cycles if c["h"] > 3.01]
    assert not any(c["window"] for c in delay)                    # control: delay not over
    assert all(c["learning_window"] is True for c in delay)
    assert _learned_from(shadow, 3.01, 4.0) == []


def test_a_short_airing_is_not_part_of_the_heat_loss():
    shadow, cycles = _learning_run(_cooling, lambda h: 21.0 if h < 2.5 else 8.0, 12,
                                   contact=[(7.52, "on"), (7.56, "off")])
    assert not any(c["window"] for c in cycles)
    assert _learned_from(shadow, 7.52, 7.56) == []
    assert shadow.read_heat_loss_rate_safe()[1] == "valid"        # learned from the time after it


@pytest.mark.parametrize("opened, closed", [(5.02, 5.06), (5.02, 5.1), (5.0, 5.07)],
                         ids=["between_two_cycles", "over_one_cycle", "on_a_cycle"])
def test_a_short_airing_is_in_no_settled_window_and_learning_goes_on(opened, closed):
    from tests.test_sensor_trust import T0
    shadow, cycles = _learning_run(lambda h: 21.0, lambda h: 21.0, 12,
                                   contact=[(opened, "on"), (closed, "off")])
    assert not any(c["window"] for c in cycles)
    assert _learned_from(shadow, opened, closed) == []
    assert any(end < T0 + timedelta(hours=opened) for _start, end in shadow.settled_windows)
    assert any(start > T0 + timedelta(hours=closed) for start, _end in shadow.settled_windows)
    assert not any(c["learning_window"] for c in cycles if c["h"] > closed + 0.1)


@pytest.mark.parametrize("contact", [[(1.27, "on"), (1.31, "off")], [(1.27, "on"), (1.34, "off")],
                                     [(1.27, "on")]],
                         ids=["between_two_cycles", "over_one_cycle", "stays_open"])
def test_the_open_delay_leaves_the_commands_of_a_recovery_unchanged(contact):
    # Warms up by 2 K/h: the end of the recovery depends on the rise the model has seen.
    def run(events):
        return _learning_run(lambda h: min(21.0, 18.0 + 2.0 * max(0.0, h - 0.25)),
                             lambda h: 18.0 if h < 0.25 else 21.0, 3, contact=events, open_delay=240)
    _s, plain = run([])
    _s, aired = run(contact)
    assert any(c["learning_window"] for c in aired) and not any(c["window"] for c in aired)
    assert len({c["command"] for c in plain}) > 3
    assert [c["command"] for c in aired] == [c["command"] for c in plain]


# ── Log of window pauses (diagnostics only) ──────────────────────────────────

def _saved(data):
    return json.loads(json.dumps(data))


def _pauses(log):
    return [(p["trigger"], p["duration_min"], p["ended_by"]) for p in log.snapshot()]


def _feed(log, start, triggers, step=5):
    for i, trigger in enumerate(triggers):
        log.observe(start + timedelta(minutes=i * step), trigger)
    return start + timedelta(minutes=(len(triggers) - 1) * step)


def test_log_shows_start_end_duration_and_trigger():
    log = WindowPauseLog()
    _feed(log, _T0, [None, "contact", "contact", "contact", None, "temperature_drop", None, "contact"])
    closed, drop, running = log.snapshot()
    assert closed == {"start": _T0 + timedelta(minutes=5), "end": _T0 + timedelta(minutes=20),
                      "duration_min": 15.0, "trigger": "contact", "ended_by": "closed", "gap": False}
    assert (drop["trigger"], drop["duration_min"]) == ("temperature_drop", 5.0)
    assert running["end"] is None and running["ended_by"] is None
    assert log.take_minutes() == {("2026-12-10", "contact"): 15.0, ("2026-12-10", "temperature_drop"): 5.0}
    assert log.take_minutes() == {}, "every minute is handed over once"


def test_minutes_are_split_at_midnight_utc():
    log = WindowPauseLog()
    _feed(log, datetime(2026, 12, 10, 23, 53, tzinfo=timezone.utc), ["contact", "contact", "contact", None])
    assert log.take_minutes() == {("2026-12-10", "contact"): 7.0, ("2026-12-11", "contact"): 8.0}


@pytest.mark.parametrize("jump", [timedelta(minutes=16), timedelta(hours=-5), timedelta(days=900)])
def test_a_gap_or_a_clock_change_is_marked_and_not_counted(jump):
    log = WindowPauseLog()
    last = _feed(log, _T0, ["contact", "contact"])
    _feed(log, last + jump, ["contact", None])
    (pause,) = log.snapshot()
    assert pause["duration_min"] == 10.0 and pause["gap"] is True
    assert sum(log.take_minutes().values()) == 10.0


@pytest.mark.parametrize("restore_first", [True, False])
@pytest.mark.parametrize(("minutes", "trigger", "expected"), [
    (3, "contact", [("contact", 18.0, "closed")]),                        # goes on: one pause
    (3, None, [("contact", 10.0, "restart")]),                            # not seen open any more
    (3, "temperature_drop", [("contact", 10.0, "restart"), ("temperature_drop", 5.0, "closed")]),
    (60, "contact", [("contact", 10.0, "restart"), ("contact", 5.0, "closed")]),
])
def test_restart_during_an_open_pause(restore_first, minutes, trigger, expected):
    old = WindowPauseLog()
    last = _feed(old, _T0, ["contact"] * 3)
    data, again = _saved(old.serialize()), last + timedelta(minutes=minutes)
    log = WindowPauseLog()
    if restore_first:
        log.restore(data, again)
        assert _saved(log.serialize())["run"] == data["run"], "a second restart loses nothing"
    log.observe(again, trigger)
    if not restore_first:                                # the first refresh runs before the switch
        log.restore(data, again)
    log.observe(again + timedelta(minutes=5), None)
    assert _pauses(log) == expected
    assert log.snapshot()[0]["start"] == _T0
    if expected[0][2] == "restart":
        assert log.snapshot()[0]["end"] == last, "the last time it was seen"
    log.restore(data, again)
    assert _pauses(log) == expected, "restoring twice adds nothing"
    assert sum(log.take_minutes().values()) == sum(e[1] for e in expected) - 10.0


def test_log_is_bounded_and_ages_like_the_episodes():
    log = WindowPauseLog()
    for hour in range(PAUSE_LOG_ENTRIES + 5):
        _feed(log, _T0 + timedelta(hours=hour), ["contact", None])
    assert len(log.entries) == PAUSE_LOG_ENTRIES and log.entries[0]["start"] == _T0 + timedelta(hours=5)

    log = WindowPauseLog()
    _feed(log, _T0, ["contact", None])
    for day in range(100, 106):
        _feed(log, _T0 + timedelta(days=day), ["contact", None])
    assert len(log.entries) == 7, "six days do not confirm the clock"
    for day in (106, 107):
        _feed(log, _T0 + timedelta(days=day), ["contact", None])
    assert [e["start"] for e in log.entries][0] == _T0 + timedelta(days=100)


def test_log_survives_damaged_data():
    good = WindowPauseLog()
    _feed(good, _T0, ["contact", None, "contact"])
    data = _saved(good.serialize())
    for bad in (None, 5, {}, {"entries": 5, "run": 5, "last": 5}, {"entries": [5, {}, {"trigger": "contact"}]},
                {"entries": [{**data["entries"][0], "trigger": W1}], "run": {**data["run"], "start": "x"},
                 "last": data["last"]},
                {"entries": [{**data["entries"][0], "ended_by": "x"}], "run": data["run"], "last": None}):
        log = WindowPauseLog()
        log.restore(bad, _T0)
        log.observe(_T0, None)
        assert log.snapshot() == []


def _exported(w):
    block = _learning_research_daily_export(w.c, now=w.clock.now_utc())
    assert block["available"], block
    return [d.get("window_pause_minutes") for d in block["daily"]], block["summary"].get("window_pause_minutes")


def _next_session(world, w, **kw):
    n = world(learning=True, now=w.clock.now_utc(), store=None, **kw)
    n.shadow._research_daily_buckets = w.shadow.research_daily_snapshot()
    n.states.update(w.states)
    n.c._active_control = True
    return n


@pytest.mark.parametrize("still_open", [True, False])
async def test_contact_pause_over_a_restart_in_the_real_cycle(world, still_open):  # noqa: F811
    cfg = {"window_sensors": [W1]}
    w = world(learning=True, cfg=cfg)
    w.c._active_control = True
    w.states[W1] = ["off", {}]
    await w.cycle()
    w.states[W1][0] = "on"
    for _ in range(4):
        assert (await w.cycle())["window_open"] is True
    n = _next_session(world, w, cfg=cfg)
    if not still_open:
        n.states[W1][0] = "unavailable"                  # not known yet after a restart
    assert (await n.cycle())["window_open"] is still_open     # runs before the switch is restored
    n.c.handover_restore(_saved(w.c.handover_persist()))
    n.states[W1][0] = "off"
    await n.cycle()                                      # close delay (2 min): still a pause
    await n.cycle()
    (pause,) = n.c.window_pause_snapshot()
    assert pause["trigger"] == "contact" and pause["gap"] is False
    assert (pause["duration_min"], pause["ended_by"]) == ((30.0, "closed") if still_open else (15.0, "restart"))
    assert _exported(n) == ([{"contact": pause["duration_min"]}], {"contact": pause["duration_min"]})
    assert W1 not in json.dumps(n.c.window_pause_snapshot()) + json.dumps(n.c.handover_persist()["window_pauses"])


@pytest.mark.parametrize("restart", [False, True])
async def test_temperature_drop_pause_in_the_real_cycle(world, restart):  # noqa: F811
    w = world(learning=True, room=21.0)
    w.c._active_control = True
    room, seen = 21.0, []
    for i in range(24):
        room -= 0.75 if 3 <= i < 9 else 0.0
        w.states[T][0] = str(round(room, 1))
        seen.append((await w.cycle())["window_open"])
        if restart and sum(seen) == 3:
            restart_at, old = i, w
            w = _next_session(world, w, room=room)
            w.c.handover_restore(_saved(old.c.handover_persist()))
            break
    if restart:
        assert (await w.cycle())["window_open"] is False, "the fall is measured anew"
        await w.cycle()
        assert restart_at and _pauses(w.c._window_pause_log) == [("temperature_drop", 10.0, "restart")]
        assert _exported(w)[1] == {"temperature_drop": 10.0}
        return
    (pause,) = w.c.window_pause_snapshot()
    assert (pause["trigger"], pause["ended_by"]) == ("temperature_drop", "closed")
    assert pause["duration_min"] == sum(seen) * 5.0 > 0
    assert _exported(w) == ([{"temperature_drop": pause["duration_min"]}],
                            {"temperature_drop": pause["duration_min"]})


async def test_watching_changes_neither_detection_nor_commands_nor_learning(world):  # noqa: F811
    async def run(how):
        w = world(learning=True, cfg={"window_sensors": [W1]})
        w.c._active_control = True
        if how == "off":
            w.c._note_window_pause = lambda *a: None
        elif how == "broken":
            w.c._window_pause_log = None
        out = []
        for i in range(20):
            w.states[W1] = ["on" if 5 <= i < 12 else "off", {}]
            zone = await w.cycle()
            out.append((zone["window_open"], zone["effective_target"], list(w.calls)))
        return out, w.zr.orchestrator.serialize_models()

    expected = await run("off")
    assert any(window for window, *_ in expected[0])
    assert await run("on") == expected
    assert await run("broken") == expected, "a failure of the log never reaches the cycle"


def test_damaged_stored_minutes_are_dropped_and_the_day_is_kept():
    raw = {"schema_version": 1, "bucket_date": "2026-01-13", "window_hold_count": 2}
    for bad, kept in (({"contact": 5, "temperature_drop": -1, W1: 3}, {"contact": 5.0}), (7, {}), (None, {}),
                      ({"contact": float("nan"), "temperature_drop": True}, {})):
        bucket = deserialize_research_daily_bucket({**raw, "window_pause_minutes": bad})
        assert bucket.window_hold_count == 2 and bucket.window_pause_minutes == kept


# ── Daylight saving: delays and the slope use real time, not wall-clock time ─────────

_CHANGES = pytest.mark.parametrize("change", [
    datetime(2027, 3, 28, 1, 0, tzinfo=timezone.utc),
    datetime(2026, 10, 25, 1, 0, tzinfo=timezone.utc),
    datetime(2027, 1, 13, 1, 0, tzinfo=timezone.utc),
], ids=["spring", "autumn", "ordinary_night"])


@pytest.fixture
def berlin():
    with patch.object(dt_util, "DEFAULT_TIME_ZONE", ZoneInfo("Europe/Berlin")):
        yield


def _dst_zone(start):
    """A closed contact with a listener, both delays 10 minutes."""
    z = _Zone(CoreState.running, open_delay=10, close_delay=10)
    z.clock.set_utc(start)
    z.set(W1, "off", z.ago(days=1))
    z.listener()
    return z


def _minutes_until(z, value):
    for minute in range(0, 91):
        if z.open() is value:
            return minute
        z.advance(minutes=1)
    return None


@_CHANGES
def test_open_delay_is_not_changed_by_daylight_saving(berlin, change):
    z = _dst_zone(change - timedelta(minutes=5))
    z.event(W1, "off", "on")
    assert _minutes_until(z, True) == 10


@_CHANGES
def test_close_delay_is_not_changed_by_daylight_saving(berlin, change):
    z = _dst_zone(change - timedelta(minutes=35))
    z.event(W1, "off", "on")
    z.advance(minutes=30)
    assert z.open() is True
    z.event(W1, "on", "off")                             # 5 minutes before the change
    assert _minutes_until(z, False) == 10


@_CHANGES
@pytest.mark.parametrize("minutes, confirmed", [(8, False), (30, True)], ids=["short", "long"])
def test_short_airing_is_not_changed_by_daylight_saving(berlin, change, minutes, confirmed):
    """Whether an opening was long enough for the close delay, with the change in between."""
    z = _dst_zone(change - timedelta(minutes=5))
    z.event(W1, "off", "on")
    z.advance(minutes=minutes)
    z.event(W1, "on", "off")
    assert (W1 in z.c._window_close_at) is confirmed


@_CHANGES
def test_window_wake_up_is_not_changed_by_daylight_saving(berlin, change):
    """The contact reports the same opening again after the change: only the rest is waited."""
    delays = []
    with patch("custom_components.thermosmart.coordinator.async_call_later",
               side_effect=lambda hass, delay, cb: delays.append(delay) or (lambda: None)):
        z = _dst_zone(change - timedelta(minutes=2))
        z.event(W1, "off", "on")
        z.advance(minutes=4)
        z.event(W1, "unavailable", "on")
    assert delays == [600.0, 360.0]


@_CHANGES
def test_room_temperature_slope_is_not_changed_by_daylight_saving(berlin, change):
    """Every 5-minute cycle measures the slope, also the first one after the change."""
    from tests import test_sensor_trust as sim

    c = sim._coord(learning=False)
    c._resolve_base_target = lambda mode, cfg: 20.0
    readings, slopes = [21.0, 21.0, 20.8, 20.8, 20.8], []
    c._read_room_temps = lambda sensors: (readings[len(slopes)],) * 2
    c.hass.states.get = {sim.TRV: sim._trv_state(21.0, 20.0)}.get
    for i in range(len(readings)):
        c._clock.set_utc(change + timedelta(minutes=5 * i - 7))
        sim._arun(c._compute_recommendation(
            c.zone_cfg, sim.make_weather_data(outdoor_temp=5.0), sim.HEATING_MODE_COMFORT))
        slopes.append(c._indoor_temp_slope)
    assert slopes[1:] == [0.0, -0.04, 0.0, 0.0]
