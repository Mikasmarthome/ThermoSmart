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
        z.set(W1, "off", z.ago(seconds=5))               # W2 missing, W3 unavailable
        z.set(W3, "unavailable", z.ago(seconds=5))
        assert z.open() is False
        z.running()
        z.advance(seconds=30)
        z.event(W3, "unavailable", "off")
        assert z.open() is False
        z.advance(seconds=30)
        z.event(W2, None, "off")                         # W2 created late
        assert z.open() is False
        z.advance(seconds=30)
        assert z.open() is False

    def test_contacts_are_decided_independently_after_restart(self):
        z = _Zone(CoreState.starting, sensors=(W1, W2))
        z.set(W1, "off", z.ago(seconds=10))
        z.set(W2, "on", z.ago(hours=2))
        assert z.open() is True
        z.set(W2, "off", z.now)                          # unobserved change of a startup-initialised contact
        assert z.open() is False
