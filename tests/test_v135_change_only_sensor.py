"""v1.3.5: report silence only counts under elevated heating demand (change-only sensors).

Change-only integrations (MQTT/Zigbee2MQTT without force_update, ZHA) do not write an
unchanged value, so HA's last_reported stays put while a healthy sensor sits at a steady
temperature. v1.3.4 declared such a sensor silent after 2 h. v1.3.5 counts silence only
while the reading is more than ROOM_SENSOR_DEMAND_MARGIN_C below the heating target, latches
the suspicion until the sensor reports again, and never calls it a confirmed failure.

The sensor model below writes HA timestamps ONLY when the value changes (or, for the
force_update model, on every transmission), exactly like the real integrations.

Host-runnable: pytest -p no:homeassistant -o asyncio_mode=auto tests/test_v135_change_only_sensor.py
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.thermosmart.const import (
    HEATING_MODE_COMFORT,
    ROOM_SENSOR_DEMAND_MARGIN_C,
    ROOM_SENSOR_COOLING_MAX_SILENCE_SECONDS,
    ROOM_SENSOR_HOLD_MAX_SILENCE_SECONDS,
    ROOM_SENSOR_MAX_REPORT_AGE_SECONDS,
)
from custom_components.thermosmart.learning.clock import FakeClock
from tests.helpers import make_weather_data
from tests.test_coordinator_integration import _make_testable

T0 = datetime(2026, 1, 12, 0, 0, tzinfo=timezone.utc)
# One reusable event loop: creating a new loop per simulated cycle (thousands per run) can block
# in the Windows proactor's self-pipe socketpair handshake.
_LOOP = asyncio.new_event_loop()


def _arun(coro):
    return _LOOP.run_until_complete(coro)
T, T2, TRV, VALVE = "sensor.room", "sensor.room2", "climate.trv", "number.trv_valve"
STEP = 300
LIMIT_H = ROOM_SENSOR_MAX_REPORT_AGE_SECONDS / 3600
HOLD_H = ROOM_SENSOR_HOLD_MAX_SILENCE_SECONDS / 3600
COOL_H = ROOM_SENSOR_COOLING_MAX_SILENCE_SECONDS / 3600


class Sensor:
    """A room sensor as HA sees it. change_only: timestamps move only on a value change.
    force_update: every transmission (every ``period_h``) moves last_reported. dead: the device
    stopped, the entity stays available with its last value."""

    def __init__(self, value, *, period_h=None, change_only=True):
        self.value, self.ts = value, T0
        self.period_h, self.change_only, self.dead = period_h, change_only, False
        self._last_tx = T0
        self.available = True

    def tick(self, value, now):
        if self.dead:
            return
        changed = round(value, 1) != round(self.value, 1)
        due = self.period_h is not None and (now - self._last_tx) >= timedelta(hours=self.period_h)
        if changed or due:
            self._last_tx = now
        if changed or (due and not self.change_only):
            self.ts = now
        self.value = round(value, 1)

    def state(self):
        s = MagicMock()
        s.state = "unavailable" if not self.available else f"{self.value:.1f}"
        s.attributes = {"unit_of_measurement": "°C"}
        s.last_changed = s.last_updated = s.last_reported = self.ts
        return s


def _trv_state(current, setpoint=21.0):
    s = MagicMock()
    s.state = "heat"
    s.attributes = {"current_temperature": current, "temperature": setpoint,
                    "min_temp": 5.0, "max_temp": 30.0}
    s.last_changed = s.last_updated = s.last_reported = T0
    return s


def _coord(*, learning=True, valve=False, mixed=False, sensors=(T,)):
    trvs = [TRV, "climate.trv2"] if mixed else [TRV]
    c = _make_testable({"temp_sensors": list(sensors), "climate_entities": trvs,
                        "learning_enabled": learning})
    c._clock = FakeClock(T0)
    c._mode = HEATING_MODE_COMFORT
    c._is_summer = False
    # Observation mode: the stub dispatch returns no statistics; TPI demand and the TRV
    # setpoint are computed before dispatch, which is what these tests compare.
    c._active_control = False
    c.calls = []
    c.hass.async_create_task = lambda coro: coro.close() if hasattr(coro, "close") else None
    c.hass.services.async_call = lambda *a, **k: c.calls.append(a) or _noop()
    if valve or mixed:
        c._auto_valve_map = {TRV: VALVE}
    return c


async def _noop():
    return None


def run(hours, room, target, *, sensor=None, trv_temp=lambda h, room: room + 2.0,
        coord=None, start_h=0.0, full_cycle=False, dead_at=None, unavailable_at=None,
        weather=None):
    """Drive the coordinator cycle by cycle. Returns a per-cycle log of dicts."""
    c = coord or _coord()
    s = sensor or Sensor(room(start_h))
    log = []
    for i in range(int(start_h * 3600 / STEP), int(hours * 3600 / STEP) + 1):
        now = T0 + timedelta(seconds=i * STEP)
        h = i * STEP / 3600
        c._clock.set_utc(now)
        if dead_at is not None and h >= dead_at:
            s.dead = True
        if unavailable_at is not None and h >= unavailable_at:
            s.available = False
        s.tick(room(h), now)
        tgt = target(h)
        table = {T: s.state(), TRV: _trv_state(trv_temp(h, room(h)), tgt),
                 "climate.trv2": _trv_state(trv_temp(h, room(h)), tgt)}
        c.hass.states.get = lambda eid, _t=table: _t.get(eid)
        c.learning_engine.async_get_base_target = AsyncMock(return_value=tgt)
        wd = make_weather_data(outdoor_temp=5.0 if weather is None else weather)
        if full_cycle:
            c.weather_engine.async_get_data = AsyncMock(return_value=wd)
            rec = _arun(c._async_update_data())["zone"]
        else:
            rec = _arun(c._compute_recommendation(c.zone_cfg, wd, HEATING_MODE_COMFORT))
        log.append({"h": h, "state": rec.get("room_reference_state"),
                    "available": rec.get("room_reference_available"),
                    "current": rec.get("current_temp"), "sensor": s.value,
                    "trv_setpoint": rec.get("trv_setpoint"), "duty": rec.get("tpi_duty_cycle")})
    c.log = log
    return c, log


def first_suspect(log):
    return next((e["h"] for e in log if e["state"] == "stale"), None)


def notified(c):
    return any(a[:2] == ("persistent_notification", "create") for a in c.calls)


# ── 1/2: healthy change-only sensors and ordinary holding are never suspected ──

class TestHealthyChangeOnly:
    @pytest.mark.parametrize("room, target", [
        (20.5, 20.5),                              # holding exactly at target
        (19.0, 18.0),                              # basement warmer than its target
        (21.0, 20.5),                              # external gains above target
    ])
    @pytest.mark.parametrize("learning", [True, False])
    def test_constant_temperature_24h_never_suspected(self, room, target, learning):
        c, log = run(24, lambda h: room, lambda h: target, coord=_coord(learning=learning))
        assert first_suspect(log) is None and not notified(c)
        assert all(e["current"] == room and e["available"] for e in log)

    def test_holding_with_small_noise_never_suspected(self):
        noise = lambda h: 20.5 + (0.1 if int(h * 3) % 2 else -0.1)
        c, log = run(24, noise, lambda h: 20.5)
        assert first_suspect(log) is None and not notified(c)


# ── 3: slow and fast reporters under demand ──

class TestReportingCadence:
    def test_fast_reporter_rising_under_demand_never_suspected(self):
        c, log = run(6, lambda h: min(21.0, 18.0 + 0.5 * h), lambda h: 21.0)
        assert first_suspect(log) is None

    @pytest.mark.parametrize("period_h", [1.0, 1.66])
    def test_force_update_style_periodic_writer_flat_under_demand_never_suspected(self, period_h):
        s = Sensor(19.0, period_h=period_h, change_only=False)
        c, log = run(12, lambda h: 19.0, lambda h: 21.0, sensor=s)
        assert first_suspect(log) is None, "a write every <2 h is a report"

    def test_slow_change_only_reporter_flat_under_demand_is_suspected(self):
        """A change-only sensor that does not change for 2 h while the room is heated is
        suspected - documented boundary (it cannot be told apart from a dead one)."""
        c, log = run(4, lambda h: 19.0, lambda h: 21.0)
        assert first_suspect(log) == pytest.approx(LIMIT_H + 1 / 12, abs=1 / 12 + 1e-9)


# ── 4: actual silent failures during recovery and holding ──

class TestSilentFailures:
    def test_dead_during_recovery_is_suspected_after_2h_of_demand(self):
        c, log = run(5, lambda h: 18.0 + 0.5 * h, lambda h: 21.0, dead_at=0.5)
        fs = first_suspect(log)
        assert fs is not None and LIMIT_H <= fs <= 0.5 + LIMIT_H + 2 / 12
        assert notified(c)
        after = [e for e in log if e["h"] > fs]
        assert after and all(e["current"] != e["sensor"] for e in after), "falls back to the TRV"

    def test_dead_during_holding_is_not_suspected_while_holding(self):
        c, log = run(12, lambda h: 20.5, lambda h: 20.5, dead_at=1.0)
        assert first_suspect(log) is None   # holding: no hazard, nothing to detect

    def test_dead_during_holding_then_target_step_suspected_2h_after_demand(self):
        c, log = run(14, lambda h: 18.0, lambda h: 18.0 if h < 8 else 21.0, dead_at=1.0)
        fs = first_suspect(log)
        assert fs is not None and 8 + LIMIT_H <= fs <= 8 + LIMIT_H + 2 / 12

    def test_suspicion_is_latched_when_demand_ends(self):
        """A dead sensor must not get a new trusted heating period at every target step."""
        c, log = run(12, lambda h: 18.0, lambda h: 21.0 if h < 4 or h >= 8 else 18.0,
                     dead_at=0.25)
        states = {round(e["h"], 2): e["state"] for e in log}
        assert states[3.0] == "stale"
        assert states[6.0] == "stale", "still suspected while the target is low"
        assert states[8.5] == "stale", "no new trusted period at the next step"

    def test_new_report_clears_suspicion_immediately(self):
        s = Sensor(18.0)
        c, log = run(3, lambda h: 18.0, lambda h: 21.0, sensor=s)
        assert log[-1]["state"] == "stale"
        c, log = run(3.5, lambda h: 18.0 if h < 3.2 else 18.4, lambda h: 21.0,
                     sensor=s, coord=c, start_h=3.0)
        assert log[-1]["state"] == "fresh" and log[-1]["current"] == 18.4

    def test_demand_interrupted_before_the_limit_restarts_the_clock(self):
        tgt = lambda h: 21.0 if (h < 1.5 or h >= 2.5) else 18.0
        c, log = run(4.4, lambda h: 18.0, tgt, dead_at=0.25)
        assert first_suspect(log) is None, "1.5 h + 1.9 h of demand, each under the limit"


# ── 5/6: radiator size and heating supply (documented behaviour) ──

class TestPlantConditions:
    def test_oversized_radiator_rising_fast_never_suspected(self):
        c, log = run(4, lambda h: min(21.0, 17.0 + 3.0 * h), lambda h: 21.0)
        assert first_suspect(log) is None

    def test_undersized_radiator_slowly_rising_never_suspected(self):
        """0.1 degC per 30 min is enough: each change is a report."""
        c, log = run(10, lambda h: min(21.0, 18.0 + 0.2 * h), lambda h: 21.0)
        assert first_suspect(log) is None

    def test_central_heating_off_room_cooling_never_suspected(self):
        c, log = run(10, lambda h: 21.0 - 0.3 * h, lambda h: 21.0)
        assert first_suspect(log) is None

    def test_flat_room_below_target_is_suspected_and_degrades_boundedly(self):
        """Undersized radiator at equilibrium or no heating supply: a healthy flat sensor under
        demand is SUSPECTED (indistinguishable from a dead one). It is never reported as failed,
        and the fallback regulates on the thermostat temperature (bounded, like a TRV-only zone)."""
        c, log = run(4, lambda h: 18.5, lambda h: 21.0)
        assert first_suspect(log) is not None
        msg = [a[2] for a in c.calls if a[:2] == ("persistent_notification", "create")][0]
        assert "suspected" in msg["title"] and "failed" not in msg["message"].lower()


# ── 7: explicit unavailable is still a confirmed outage ──

class TestUnavailable:
    def test_unavailable_is_unavailable_immediately(self):
        c, log = run(1, lambda h: 20.5, lambda h: 20.5, unavailable_at=0.5)
        after = [e for e in log if e["h"] >= 0.5]
        assert all(e["state"] == "unavailable" and not e["available"] for e in after)


# ── 8: restart / restored-state replay (documented residual for stable) ──

class TestRestart:
    def test_restart_replay_restarts_the_demand_period(self):
        """A restart writes the restored value again (last_reported = start-up) and clears the
        in-memory record: the dead sensor gets one new 2 h demand period. Documented."""
        s = Sensor(18.0)
        c, log = run(3, lambda h: 18.0, lambda h: 21.0, sensor=s, dead_at=0.25)
        assert log[-1]["state"] == "stale"
        restart = T0 + timedelta(hours=3)
        s.ts = restart                               # replayed state at start-up
        c2, log2 = run(6, lambda h: 18.0, lambda h: 21.0, sensor=s, start_h=3.0)
        fs = first_suspect(log2)
        assert fs is not None and 3 + LIMIT_H <= fs <= 3 + LIMIT_H + 2 / 12

    def test_healthy_steady_sensor_after_restart_stays_trusted(self):
        s = Sensor(20.5)
        c, log = run(12, lambda h: 20.5, lambda h: 20.5, sensor=s, start_h=6.0)
        assert first_suspect(log) is None


# ── 10/11/12: calibration + learning flags, device types, Learning ON/OFF ──

class TestConsumers:
    @pytest.mark.parametrize("learning", [True, False])
    def test_reference_flag_drives_calibration_and_learning(self, learning):
        c, log = run(24, lambda h: 20.5, lambda h: 20.5, coord=_coord(learning=learning))
        assert all(e["available"] for e in log), "healthy steady: calibration/learning continue"
        c, log = run(4, lambda h: 18.0, lambda h: 21.0, coord=_coord(learning=learning),
                     dead_at=0.25)
        fs = first_suspect(log)
        assert all(not e["available"] for e in log if e["h"] > fs), "suspected: both paused"

    @pytest.mark.parametrize("kind", ["setpoint", "valve", "mixed"])
    def test_device_types_healthy_steady_unchanged_vs_dead_bounded(self, kind):
        valve, mixed = kind == "valve", kind == "mixed"
        c, log = run(24, lambda h: 20.5, lambda h: 20.5, full_cycle=True,
                     coord=_coord(valve=valve, mixed=mixed))
        assert first_suspect(log) is None
        assert len({e["trv_setpoint"] for e in log}) == 1, "steady healthy zone: steady command"
        # Dead sensor stuck at 17 degC while the room really warms: after suspicion the
        # controller works on the thermostat's own (warm) temperature, so demand falls.
        c, log = run(5, lambda h: 17.0, lambda h: 21.0, full_cycle=True,
                     coord=_coord(valve=valve, mixed=mixed), dead_at=0.1,
                     trv_temp=lambda h, room: 21.0 + min(3.0, h))
        fs = first_suspect(log)
        assert fs is not None
        before = [e["duty"] for e in log if e["h"] < fs][-1]
        after = [e["duty"] for e in log if e["h"] > fs + 0.5]
        assert after and max(after) < before, "demand falls once the stuck value is dropped"


# ── Multi-sensor zone ──

class TestMultiSensor:
    def test_quiet_and_fresh_sensor_both_used(self):
        c = _coord(sensors=(T, T2))
        s2 = Sensor(20.5)
        trv = _trv_state(22.5, 20.5)
        for i in range(int(24 * 3600 / STEP)):
            now = T0 + timedelta(seconds=i * STEP)
            c._clock.set_utc(now)
            table = {T: Sensor(20.5).state(), T2: s2.state(), TRV: trv}
            c.hass.states.get = lambda eid, _t=table: _t.get(eid)
            c.learning_engine.async_get_base_target = AsyncMock(return_value=20.5)
            rec = _arun(c._compute_recommendation(
                c.zone_cfg, make_weather_data(outdoor_temp=5.0), HEATING_MODE_COMFORT))
            assert rec["room_reference_state"] == "fresh" and rec["current_temp"] == 20.5


# ── Integration reload (options change): records survive via hass.data ──

class TestReload:
    def _live(self):
        from custom_components.thermosmart.coordinator import _freshness_memory
        c = _coord()
        c.hass.data = {}
        c._sensor_silence = _freshness_memory(c.hass, c.zone_id)
        return c

    def _reloaded(self, c):
        from custom_components.thermosmart.coordinator import _freshness_memory
        c2 = _coord()
        c2.hass.data = c.hass.data
        c2._sensor_silence = _freshness_memory(c2.hass, c2.zone_id)
        return c2

    def test_reload_while_suspected_keeps_the_suspicion(self):
        s = Sensor(18.0)
        c, log = run(3, lambda h: 18.0, lambda h: 21.0, sensor=s, coord=self._live(), dead_at=0.25)
        assert log[-1]["state"] == "stale"
        c2, log2 = run(3.5, lambda h: 18.0, lambda h: 21.0, sensor=s, coord=self._reloaded(c),
                       start_h=3.0)
        assert all(e["state"] == "stale" for e in log2), "a reload grants no new trusted period"

    def test_reload_during_demand_keeps_the_clock(self):
        s = Sensor(18.0)
        c, _ = run(1.5, lambda h: 18.0, lambda h: 21.0, sensor=s, coord=self._live(), dead_at=0.25)
        c2, log2 = run(3.0, lambda h: 18.0, lambda h: 21.0, sensor=s, coord=self._reloaded(c),
                       start_h=1.5)
        fs = first_suspect(log2)
        assert fs is not None and fs <= 0.25 + LIMIT_H + 2 / 12

    def test_reload_with_healthy_steady_sensor(self):
        s = Sensor(20.5)
        c, _ = run(6, lambda h: 20.5, lambda h: 20.5, sensor=s, coord=self._live())
        c2, log2 = run(24, lambda h: 20.5, lambda h: 20.5, sensor=s, coord=self._reloaded(c),
                       start_h=6.0)
        assert first_suspect(log2) is None



class TestMarginBoundary:
    """Pins the 0.3 degC margin with literal values (strict: exactly 0.3 below is the hold tier)."""

    def test_exactly_margin_below_uses_the_longer_hold_limit(self):
        c, log = run(HOLD_H + 1, lambda h: 20.2, lambda h: 20.5)
        assert first_suspect(log) == pytest.approx(HOLD_H + 1 / 12, abs=1 / 12 + 1e-9)

    def test_beyond_margin_is_demand(self):
        c, log = run(4, lambda h: 20.1, lambda h: 20.5)
        assert first_suspect(log) is not None

    def test_margin_constant(self):
        assert ROOM_SENSOR_DEMAND_MARGIN_C == 0.3


class TestHoldTier:
    """Audit 06 D1b: inside the 0.3 degC margin control still heats. Under direct valve control any
    deficit uses the 2 h limit; a setpoint thermostat, which caps overheating on its own sensor,
    uses the longer hold limit."""

    def test_limits(self):
        assert LIMIT_H == 2.0 and HOLD_H == 4.0 and COOL_H == 3.0

    def test_setpoint_mode_flat_inside_margin_is_trusted_until_the_hold_limit(self):
        c, log = run(HOLD_H + 1, lambda h: 20.8, lambda h: 21.0)
        fs = first_suspect(log)
        assert fs == pytest.approx(HOLD_H + 1 / 12, abs=1 / 12 + 1e-9)
        assert all(e["available"] and e["current"] == 20.8 for e in log if e["h"] < fs)
        assert all(not e["available"] and e["current"] != 20.8 for e in log if e["h"] >= fs)
        assert notified(c)                               # notice together with the fallback

    def test_valve_mode_uses_the_two_hour_limit(self):
        c, log = run(3, lambda h: 20.8, lambda h: 21.0, coord=_coord(valve=True), full_cycle=True)
        fs = first_suspect(log)
        assert fs is not None and fs <= LIMIT_H + 2 / 12 and notified(c)

    def test_dead_inside_margin_overheating_case_is_bounded(self):
        c, log = run(HOLD_H + 2, lambda h: 20.8 + 0.4 * h, lambda h: 21.0, dead_at=0.0)
        fs = first_suspect(log)
        assert fs == pytest.approx(HOLD_H + 1 / 12, abs=1 / 12 + 1e-9)
        assert all(not e["available"] for e in log if e["h"] >= fs)

    def test_material_deficit_keeps_two_hours(self):
        c, log = run(2.5, lambda h: 20.0, lambda h: 21.0)
        assert first_suspect(log) == pytest.approx(LIMIT_H + 1 / 12, abs=1 / 12 + 1e-9) and notified(c)

    def test_at_or_above_target_without_cooling_evidence_never_counts(self):
        for room in (21.0, 21.2):
            c, log = run(24, lambda h, r=room: r, lambda h: 21.0)
            assert first_suspect(log) is None and not notified(c)

    def test_hold_clock_resets_when_the_deficit_ends(self):
        c, log = run(24, lambda h: 20.8, lambda h: 21.0 if (h % 5) < 3.5 else 20.5)
        assert first_suspect(log) is None
        c, log = run(12, lambda h: 20.8, lambda h: 21.0 if (h % 3) < 1.5 else 20.5,
                     coord=_coord(valve=True), full_cycle=True)
        assert first_suspect(log) is None

    @pytest.mark.parametrize("learning", [True, False])
    def test_learning_state_does_not_change_the_rule(self, learning):
        c, log = run(HOLD_H + 1, lambda h: 20.8, lambda h: 21.0, coord=_coord(learning=learning))
        assert first_suspect(log) == pytest.approx(HOLD_H + 1 / 12, abs=1 / 12 + 1e-9)


class TestExpectedCooling:
    """Audit 06 D1a: a value frozen at or above target withholds heat while the real room cools.
    Own demand idle and clearly colder outside: a healthy sensor reports the cooling room."""

    def test_frozen_above_night_target_is_suspected(self):
        c, log = run(COOL_H + 1, lambda h: 21.0, lambda h: 18.0, full_cycle=True)
        fs = first_suspect(log)
        assert fs is not None and COOL_H <= fs <= COOL_H + 3 / 12 and notified(c)
        assert all(not e["available"] for e in log if e["h"] >= fs)

    def test_frozen_slightly_above_comfort_target_is_suspected(self):
        c, log = run(COOL_H + 1, lambda h: 21.2, lambda h: 21.0, full_cycle=True)
        fs = first_suspect(log)
        assert fs is not None and fs <= COOL_H + 3 / 12

    @pytest.mark.parametrize("learning", [True, False])
    def test_healthy_cooling_room_is_never_suspected(self, learning):
        c, log = run(8, lambda h: 21.5 - 0.3 * h, lambda h: 18.0, full_cycle=True,
                     coord=_coord(learning=learning))
        assert first_suspect(log) is None and not notified(c)

    def test_mild_weather_gives_no_cooling_evidence(self):
        c, log = run(24, lambda h: 21.0, lambda h: 18.0, full_cycle=True, weather=17.0)
        assert first_suspect(log) is None

    def test_holding_at_target_with_own_demand_is_not_idle(self):
        c, log = run(24, lambda h: 21.0, lambda h: 21.0, full_cycle=True)
        assert first_suspect(log) is None and not notified(c)
        assert all(e["duty"] is not None and e["duty"] >= 5.0 for e in log[1:])

    def test_no_current_demand_value_gives_no_cooling_check(self):
        s = Sensor(21.0)
        c, log = run(1, lambda h: 21.0, lambda h: 18.0, sensor=s, full_cycle=True)
        c, log = run(6, lambda h: 21.0, lambda h: 18.0, sensor=s, coord=c, start_h=1.0)
        assert first_suspect(log) is None                # an old idle value is not reused

    def test_cooling_clock_resets_on_a_report(self):
        room = lambda h: 21.0 if h < 2.5 else 20.9
        c, log = run(5, room, lambda h: 18.0, full_cycle=True)
        assert first_suspect(log) is None


class TestRev3:
    def test_setpoint_drive_far_above_target_is_uncapped(self):
        seen = []
        for room in (20.3, 20.5, 20.7, 20.9):
            c, log = run(0.5, lambda h, r=room: r, lambda h: 21.0, full_cycle=True)
            e = log[-1]
            assert c._silence_ref_uncapped is (e["trv_setpoint"] >= 22.0 and e["duty"] < 95.0)
            seen.append(c._silence_ref_uncapped)
        assert any(seen)
        c, log = run(0.5, lambda h: 21.5, lambda h: 21.0, full_cycle=True)
        assert log[-1]["trv_setpoint"] < 22.0 and c._silence_ref_uncapped is False
        c, log = run(0.5, lambda h: 20.9, lambda h: 21.0, full_cycle=True)
        assert c._silence_ref_uncapped is (log[-1]["trv_setpoint"] >= 22.0)

    def test_saturated_drive_is_not_uncapped(self):
        # Undersized radiator / weak supply: full output, flat reading just below target.
        c, log = run(0.5, lambda h: 17.0, lambda h: 21.0, full_cycle=True)
        assert log[-1]["duty"] >= 95.0 and c._silence_ref_uncapped is False

    def test_uncapped_drive_inside_the_margin_uses_two_hours(self):
        c = _coord()
        c._silence_ref_uncapped = True          # e.g. setpoint pulses well above target
        c, log = run(3, lambda h: 20.8, lambda h: 21.0, coord=c)
        fs = first_suspect(log)
        assert fs is not None and fs <= LIMIT_H + 2 / 12

    def test_reference_switch_is_not_a_window_opening(self):
        # Frozen 21.0 above the night target; the thermostat reads the real 19.0 room.
        c, log = run(COOL_H + 2, lambda h: 19.0, lambda h: 18.0, full_cycle=True,
                     sensor=Sensor(21.0), trv_temp=lambda h, room: room, dead_at=0.0)
        fs = first_suspect(log)
        assert fs is not None
        after = [e for e in log if e["h"] >= fs]
        assert after and all(e["current"] == pytest.approx(19.0, abs=0.2) for e in after[1:])
        assert not c._slope_window_active
        assert all(e["trv_setpoint"] != 5.0 for e in after)


class TestSummerIsNoDemand:
    def test_summer_reading_below_comfort_is_never_suspected(self):
        c = _coord()
        c._is_summer = True
        c._summer_override = True                # summer mode set by the user (outdoor stays 5 degC)
        c, log = run(12, lambda h: 19.5, lambda h: 21.0, coord=c, full_cycle=True)
        assert first_suspect(log) is None and not notified(c)
        assert c._silence_ref_target is None

    def test_winter_same_reading_is_suspected(self):
        c, log = run(4, lambda h: 19.5, lambda h: 21.0, full_cycle=True)
        assert first_suspect(log) is not None
