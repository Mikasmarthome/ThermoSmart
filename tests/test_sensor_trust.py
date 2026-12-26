"""A valid, plausible room temperature reading is trusted however long it stays unchanged.

Change-only integrations (MQTT/Zigbee2MQTT without force_update, ZHA) do not write an unchanged
value, so HA's report time stays put while a healthy sensor sits at a steady temperature. A healthy
steady sensor and a frozen one are the same HA state. By owner decision (2026-12-11) ThermoSmart no
longer guesses: an unchanged reading is never, by itself or together with heating demand, expected
cooling or elapsed time, treated as a sensor failure. Only an explicitly unusable reading
(unavailable, unknown, missing, non-numeric, implausible) switches the zone to the thermostat's own
temperature and pauses calibration, external temperature input and Learning.

DOCUMENTED LIMITATION (TestFrozenReadingLimitation): a sensor that freezes at a plausible value is
not detected. Control keeps acting on that value; overheating or under-heating can follow. v1.3.4
detected silence after 2 h of no report; that protection is intentionally removed.

Host-runnable: pytest -p no:homeassistant -o asyncio_mode=auto tests/test_sensor_trust.py
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.thermosmart.const import HEATING_MODE_COMFORT, TEMP_SOURCE_SENSOR_GRACE_SECONDS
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
EXT, SEL = "number.trv_ext", "select.trv_src"
STEP = 300


class Sensor:
    """HA view of a room sensor: change-only timestamps unless force_update; dead keeps the
    entity available with its last value."""

    def __init__(self, value, *, period_h=None, change_only=True):
        self.value, self.ts = value, T0
        self.period_h, self.change_only, self.dead, self.available = period_h, change_only, False, True
        self._last_tx = T0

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
    c.calls = []
    c.hass.async_create_task = lambda coro: coro.close() if hasattr(coro, "close") else None
    c.hass.services.async_call = lambda *a, **k: c.calls.append(a) or _noop()
    if valve or mixed:
        c._auto_valve_map = {TRV: VALVE}
    return c


async def _noop():
    return None


def run(hours, room, target, *, sensor=None, coord=None, start_h=0.0, full_cycle=False,
        dead_at=None, unavailable_at=None, trv_temp=lambda h, room: room + 2.0, weather=None):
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
        c._resolve_base_target = lambda mode, cfg, _v=tgt: _v
        wd = make_weather_data(outdoor_temp=5.0 if weather is None else weather)
        if full_cycle:
            c.weather_engine.async_get_data = AsyncMock(return_value=wd)
            rec = _arun(c._async_update_data())["zone"]
        else:
            rec = _arun(c._compute_recommendation(c.zone_cfg, wd, HEATING_MODE_COMFORT))
        log.append({"h": h, "state": rec.get("room_reference_state"),
                    "available": rec.get("room_reference_available"),
                    "current": rec.get("current_temp"), "sensor": s.value,
                    "supply": c._room_sensors_fresh(c.zone_cfg),
                    "duty": rec.get("tpi_duty_cycle"), "trv_setpoint": rec.get("trv_setpoint")})
    return c, log


def never_distrusted(log):
    return all(e["state"] == "fresh" and e["available"] and e["supply"] for e in log)


def notified(c):
    return any(a[:2] == ("persistent_notification", "create") for a in c.calls)




def _raw(value, unit="°C", at=T0):
    s = MagicMock()
    s.state = value
    s.attributes = {"unit_of_measurement": unit}
    s.last_changed = s.last_updated = s.last_reported = at
    return s


# ── Healthy sensors: an unchanged value is never a failure ──

class TestHealthySensorsAreTrusted:
    @pytest.mark.parametrize("learning", [True, False])
    @pytest.mark.parametrize("room, target", [(20.5, 20.5), (21.0, 21.0), (19.0, 18.0), (20.9, 21.0)])
    def test_change_only_sensor_constant_for_72h(self, room, target, learning):
        c, log = run(72, lambda h: room, lambda h: target, coord=_coord(learning=learning))
        assert never_distrusted(log) and not notified(c)
        assert all(e["current"] == pytest.approx(room, abs=0.05) for e in log)

    def test_constant_reading_under_heavy_demand_for_24h(self):
        # Formerly "suspected" after 2 h (v1.3.4: any reading; v1.3.5 rev5: under demand).
        c, log = run(24, lambda h: 18.0, lambda h: 21.0, full_cycle=True)
        assert never_distrusted(log) and not notified(c)

    @pytest.mark.parametrize("kind", ["setpoint", "valve", "mixed"])
    def test_device_types_steady_and_demanding(self, kind):
        valve, mixed = kind == "valve", kind == "mixed"
        for room, target in ((20.5, 20.5), (20.9, 21.0), (19.5, 21.0)):
            c, log = run(12, lambda h: room, lambda h: target, full_cycle=True,
                         coord=_coord(valve=valve, mixed=mixed))
            assert never_distrusted(log) and not notified(c)
            assert len({e["trv_setpoint"] for e in log[3:]}) <= 2

    def test_no_freshness_state_or_notification_left(self):
        c = _coord()
        for attr in ("_report_is_stale", "_room_stale_notice", "_sensor_silence", "_silence_ref_target"):
            assert not hasattr(c, attr), attr


class TestReportingCadenceAndResolution:
    def test_coarse_resolution_sensor_flat_under_demand(self):
        # 0.5 K steps: the reading stays 20.5 while the room creeps 20.3 -> 20.7 for hours.
        c, log = run(12, lambda h: 20.5 if h < 10 else 21.0, lambda h: 21.0, full_cycle=True)
        assert never_distrusted(log) and not notified(c)

    def test_slow_change_only_reporter(self):
        c, log = run(24, lambda h: 20.0 + 0.1 * int(h / 4), lambda h: 21.0, full_cycle=True)
        assert never_distrusted(log) and not notified(c)

    @pytest.mark.parametrize("period_h", [0.5, 3.0])
    def test_periodic_writer(self, period_h):
        c, log = run(12, lambda h: 20.0, lambda h: 21.0, sensor=Sensor(20.0, period_h=period_h,
                     change_only=False), full_cycle=True)
        assert never_distrusted(log)


class TestPlantConditions:
    def test_undersized_radiator_flat_below_target_under_full_drive(self):
        c, log = run(24, lambda h: 20.9, lambda h: 21.0, full_cycle=True, coord=_coord(valve=True))
        assert never_distrusted(log) and not notified(c)

    def test_reduced_supply_room_slowly_falling_while_heated(self):
        c, log = run(24, lambda h: 20.0 - 0.05 * h, lambda h: 21.0, full_cycle=True)
        assert never_distrusted(log) and not notified(c)

    def test_heating_off_room_cooling(self):
        c, log = run(12, lambda h: 21.0 - 0.3 * h, lambda h: 16.0, full_cycle=True)
        assert never_distrusted(log)


# ── Explicitly unusable readings: immediate fallback, protection, recovery ──

class TestUnusableReadings:
    def test_unavailable_falls_back_immediately_and_recovers(self):
        s = Sensor(20.0)
        c, log = run(3, lambda h: 20.0, lambda h: 21.0, sensor=s, unavailable_at=1.0,
                     trv_temp=lambda h, room: 22.5)
        before = [e for e in log if e["h"] < 1.0]
        during = [e for e in log if e["h"] >= 1.0]
        assert all(e["state"] == "fresh" for e in before)
        assert all(e["state"] == "unavailable" and not e["available"] for e in during)
        assert during[0]["current"] == pytest.approx(22.5), "the thermostat's own reading, at once"
        s.available = True
        c, log = run(3.5, lambda h: 20.0, lambda h: 21.0, sensor=s, coord=c, start_h=3.0)
        assert log[-1]["state"] == "fresh" and log[-1]["available"]
        assert log[-1]["current"] == pytest.approx(20.0, abs=0.1)

    @pytest.mark.parametrize("value", ["unknown", "unavailable", "None", "abc", "127.0", "-100.0", "nan"])
    def test_invalid_or_implausible_reading_is_not_used(self, value):
        c = _coord()
        c.hass.states.get = lambda eid: _raw(value) if eid == T else None
        assert c._read_room_temps([T])[0] is None
        assert c._room_reference_state == "unavailable"

    def test_missing_entity_is_unavailable(self):
        c = _coord()
        c.hass.states.get = lambda eid: None
        assert c._read_room_temps([T])[0] is None
        assert c._room_reference_state == "unavailable"

    def test_no_sensor_configured_is_none(self):
        c = _coord(sensors=())
        c.hass.states.get = lambda eid: None
        assert c._read_room_temps([])[0] is None
        assert c._room_reference_state == "none"

    def test_one_unavailable_of_two_uses_the_other(self):
        c = _coord(sensors=(T, T2))
        c.hass.states.get = lambda eid: {T: _raw("unavailable"), T2: _raw("20.4")}.get(eid)
        assert c._read_room_temps([T, T2])[0] == pytest.approx(20.4)
        assert c._room_reference_state == "fresh"

    def test_old_report_time_is_irrelevant(self):
        c = _coord()
        c._clock.set_utc(T0 + timedelta(days=30))
        c.hass.states.get = lambda eid: _raw("20.4", at=T0) if eid == T else None
        assert c._read_room_temps([T])[0] == pytest.approx(20.4)
        assert c._room_reference_state == "fresh"

    def test_humidity_and_fahrenheit_unchanged(self):
        c = _coord()
        c.hass.states.get = lambda eid: _raw("68.0", unit="°F") if eid == T else None
        assert c._read_room_temps([T])[0] == pytest.approx(20.0, abs=0.1)
        c.hass.states.get = lambda eid: _raw("55", unit="%")
        assert c._read_avg_sensor(["sensor.hum"]) == pytest.approx(55.0)

    def test_reference_switch_is_not_a_window_opening(self):
        # Sensor at 19.0 goes unavailable while the thermostat reads 17.0: a -2 K step, no window.
        c, log = run(3, lambda h: 19.0, lambda h: 21.0, full_cycle=True,
                     trv_temp=lambda h, room: 17.0, unavailable_at=1.0)
        after = [e for e in log if e["h"] >= 1.0]
        assert after and all(e["current"] == pytest.approx(17.0, abs=0.2) for e in after)
        assert not c._slope_window_active
        assert all(e["trv_setpoint"] != 5.0 for e in after)

    def test_window_detection_ends_after_a_drop_to_a_constant_reading(self):
        # Fast drop, then a constant reading for hours, through the real slope calculation.
        c, held = _coord(), []
        check = c._check_window_open

        def _record(cfg, current_temp=None):
            result = check(cfg, current_temp=current_temp)
            if result:
                held.append((c._clock.now_utc() - T0).total_seconds() / 3600)
            return result

        c._check_window_open = _record
        run(8, lambda h: max(17.7, 20.5 - max(0.0, h - 1.0) * 9.0), lambda h: 21.0,
            full_cycle=True, coord=c)
        assert held and held[-1] - held[0] < 1.0
        assert not c._slope_window_active


class TestConsumers:
    @pytest.mark.parametrize("learning", [True, False])
    def test_reference_flag_for_calibration_and_learning(self, learning):
        c, log = run(24, lambda h: 20.5, lambda h: 20.5, coord=_coord(learning=learning))
        assert all(e["available"] for e in log), "steady healthy sensor: both continue"
        c, log = run(2, lambda h: 20.5, lambda h: 20.5, coord=_coord(learning=learning),
                     unavailable_at=1.0)
        assert all(not e["available"] for e in log if e["h"] >= 1.0), "unavailable: both paused"


def _device_coord(**cfg):
    from tests.helpers import make_coordinator
    c = make_coordinator({"temp_sensors": [T], "climate_entities": [TRV], **cfg}, clock=FakeClock(T0))
    c.hass.async_create_task = lambda coro: asyncio.ensure_future(coro)
    c._active_control = True
    return c


class TestDevicePaths:
    @pytest.mark.parametrize("available, writes", [(True, 1), (False, 0)])
    async def test_external_temperature_written_only_with_a_usable_reference(self, available, writes):
        c = _device_coord()
        c._auto_ext_temp_map = {TRV: EXT}
        c.hass.states.get = lambda eid: {EXT: MagicMock(state="15.0", attributes={"unit_of_measurement": "°C"})}.get(eid)
        c.hass.services.async_call = AsyncMock()
        await c._async_write_external_temp(
            c.zone_cfg, {"current_temp": 24.0, "room_reference_available": available})
        await asyncio.sleep(0)
        assert c.hass.services.async_call.await_count == writes

    @pytest.mark.parametrize("available, writes", [(True, True), (False, False)])
    async def test_calibration_only_with_a_usable_reference(self, available, writes):
        c = _device_coord(calibration_entities=["number.cal"])
        c._auto_calibration_map = {TRV: "number.cal"}
        trv = MagicMock(state="heat", attributes={"current_temperature": 22.0, "temperature": 21.0})
        cal = MagicMock(state="0.0", attributes={"min": -5, "max": 5, "step": 0.1})
        c.hass.states.get = lambda eid: {TRV: trv, "number.cal": cal}.get(eid)
        c._get_trv_state = lambda cid: trv
        c.hass.services.async_call = AsyncMock()
        await c._async_calibrate_trvs(
            c.zone_cfg, {"current_temp": 20.0, "room_reference_available": available})
        await asyncio.sleep(0)
        assert (c.hass.services.async_call.await_count > 0) == writes

    # Beta: an unusable reference hands the source back through sensor_outage.py
    # (tests/test_sensor_outage.py); here only the quiet valid sensor.
    @pytest.mark.parametrize("sensor_state, handed_back", [("19.0", False)])
    async def test_owned_external_source_handback(self, sensor_state, handed_back):
        c = _device_coord(manage_temp_source=True)
        c._auto_temp_source_map = {TRV: SEL}
        c._auto_ext_temp_map = {TRV: EXT}
        c._temp_source_owned = {SEL: "external"}
        table = {T: _raw(sensor_state, at=T0 - timedelta(days=2)),   # report time does not matter
                 TRV: MagicMock(state="heat", attributes={}),
                 SEL: MagicMock(state="external", attributes={"options": ["internal", "external"]}),
                 EXT: MagicMock(state="19.0", attributes={})}
        c.hass.states.get = lambda eid: table.get(eid)
        sent = []
        c._set_temp_source = AsyncMock(side_effect=lambda s, o, cl: sent.append(o))
        await c._async_manage_temp_source(c.zone_cfg, {"is_summer": False})
        assert sent == []
        c._clock.advance(TEMP_SOURCE_SENSOR_GRACE_SECONDS + 1)
        await c._async_manage_temp_source(c.zone_cfg, {"is_summer": False})
        assert sent == (["internal"] if handed_back else [])


class TestSummer:
    def test_summer_reading_below_comfort_is_trusted(self):
        c = _coord()
        c._is_summer = True
        c._summer_override = True
        c, log = run(12, lambda h: 19.5, lambda h: 21.0, coord=c, full_cycle=True)
        assert never_distrusted(log) and not notified(c)


# ── Documented limitation: a frozen plausible reading is not detected ──

class TestFrozenReadingLimitation:
    """The owner accepts this (2026-12-11). These tests pin the behaviour so it is not mistaken
    for an accident: nothing is detected, nothing is notified, control acts on the frozen value."""

    def test_frozen_below_target_keeps_driving_heat(self):
        # The room has really reached 24 degC; the sensor froze at 19.0.
        c, log = run(12, lambda h: 19.0 + min(5.0, h), lambda h: 21.0, full_cycle=True,
                     sensor=Sensor(19.0), dead_at=0.0)
        assert never_distrusted(log) and not notified(c)
        assert all(e["current"] == pytest.approx(19.0, abs=0.05) for e in log)
        assert min(e["duty"] for e in log[1:]) > 0, "control keeps heating on the frozen value"

    def test_frozen_at_target_does_not_heat_a_cooling_room(self):
        c, log = run(12, lambda h: 21.0 - 0.5 * h, lambda h: 21.0, full_cycle=True,
                     sensor=Sensor(21.0), dead_at=0.0)
        assert never_distrusted(log) and not notified(c)
        assert all(e["current"] == pytest.approx(21.0, abs=0.05) for e in log)
