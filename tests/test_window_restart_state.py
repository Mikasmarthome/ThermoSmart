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

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest
from homeassistant.core import CoreState

from custom_components.thermosmart.learning.clock import FakeClock
from tests.helpers import make_coordinator, make_state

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

def _learning_run(room, target, hours):
    """Real control cycle and real learning controller, 5-minute cycles, no window contact."""
    from custom_components.thermosmart.const import HEATING_MODE_COMFORT
    from custom_components.thermosmart.coordinator import ThermoSmartCoordinator
    from tests import test_sensor_trust as sim
    from tests.helpers_ha_runtime import DispatchingCoordinator, attach_shadow

    class _Coordinator(DispatchingCoordinator):
        _check_heating_failure = ThermoSmartCoordinator._check_heating_failure

    async def _service(*_a, **_k):
        return None

    base = make_coordinator({"temp_sensors": [sim.T], "climate_entities": [sim.TRV],
                             "learning_enabled": True})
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
    control = []
    c._check_window_open = lambda *a, **k: control.append(real_check(*a, **k)) or control[-1]
    sim.run(hours, room, target, coord=c, full_cycle=True, trv_temp=lambda h, r: r + 0.5)
    assert len(control) == len(cycles) and shadow._errors == 0
    for cycle, window in zip(cycles, control):
        cycle["window"] = window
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
