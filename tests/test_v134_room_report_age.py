"""v1.3.4: a room sensor that stays available but has stopped reporting is no longer trusted.

Host-runnable (mocked hass):  pytest -p no:homeassistant --asyncio-mode=auto tests/test_v134_room_report_age.py
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.thermosmart.const import (
    ROOM_SENSOR_MAX_REPORT_AGE_SECONDS, TEMP_SOURCE_SENSOR_GRACE_SECONDS,
)
from custom_components.thermosmart.learning.clock import FakeClock
from tests.helpers import make_coordinator

NOW = datetime(2026, 1, 12, 8, 0, tzinfo=timezone.utc)
LIMIT = ROOM_SENSOR_MAX_REPORT_AGE_SECONDS
T, T2, TRV, EXT, SEL = "sensor.t", "sensor.t2", "climate.trv", "number.ext", "select.src"


def _coord(**cfg):
    c = make_coordinator({"temp_sensors": [T], "climate_entities": [TRV], **cfg}, clock=FakeClock(NOW))
    c.hass.async_create_task = lambda coro: coro.close() if hasattr(coro, "close") else None
    # v1.3.5: report silence only counts under ELEVATED heating demand. These tests model a zone
    # heating towards 21 degC: a 19 degC reading is elevated demand, 22 degC is not.
    c._silence_ref_target = 21.0
    c._silence_ref_known = True
    return c


def _sensor(value="19.0", reported_ago=0, changed_ago=0, updated_ago=None, unit="°C"):
    s = MagicMock()
    s.state = value
    s.attributes = {"unit_of_measurement": unit}
    s.last_reported = NOW - timedelta(seconds=reported_ago)
    s.last_updated = NOW - timedelta(seconds=reported_ago if updated_ago is None else updated_ago)
    s.last_changed = NOW - timedelta(seconds=changed_ago)
    return s


def _states(c, table):
    c.hass.states.get = lambda eid: table.get(eid)
    # The demand is taken to have run continuously since each sensor's last report (the
    # situation the v1.3.4 rule was written for), so the 2 h clock started at that report.
    for eid, st in table.items():
        token = c._report_token(st)
        if token is not None and c._sensor_silence.get(eid, {}).get("token") != token:
            c._sensor_silence[eid] = {"token": token, "since": token, "suspect": False}


def _read(c, *sensors):
    ids = [T, T2][:len(sensors)]
    _states(c, dict(zip(ids, sensors)))
    return c._read_avg_sensor(ids, is_temperature=True)


class TestReportAge:
    def test_fresh_report_is_used(self):
        c = _coord()
        assert _read(c, _sensor(reported_ago=60)) == 19.0 and c._room_reference_state == "fresh"

    def test_limit_boundary(self):
        c = _coord()
        assert _read(c, _sensor(reported_ago=LIMIT)) == 19.0
        c = _coord()
        assert _read(c, _sensor(reported_ago=LIMIT + 1)) is None
        assert c._room_reference_state == "stale" and c._room_stale_count == 1

    def test_unchanged_value_reported_recently_is_fresh(self):
        c = _coord()
        assert _read(c, _sensor(reported_ago=30, changed_ago=3 * LIMIT)) == 19.0   # last_changed is not the clock

    def test_last_changed_alone_never_makes_a_sensor_stale(self):
        c = _coord()
        assert _read(c, _sensor(reported_ago=10, changed_ago=10 * LIMIT)) == 19.0

    def test_falls_back_to_last_updated_when_last_reported_is_missing(self):
        c = _coord()
        s = _sensor(updated_ago=LIMIT + 60)
        s.last_reported = None
        assert _read(c, s) is None and c._room_reference_state == "stale"

    @pytest.mark.parametrize("token", [None, "yesterday", MagicMock()])
    def test_no_usable_timestamp_is_trusted(self, token):
        c = _coord()
        s = _sensor()
        s.last_reported = s.last_updated = token
        assert _read(c, s) == 19.0

    def test_a_timestamp_in_the_future_is_trusted(self):
        c = _coord()
        assert _read(c, _sensor(reported_ago=-3600)) == 19.0

    def test_unavailable_is_unavailable_not_stale(self):
        c = _coord()
        assert _read(c, _sensor("unavailable", reported_ago=3 * LIMIT)) is None
        assert c._room_reference_state == "unavailable" and c._room_stale_count == 0

    def test_no_sensor_configured_is_none(self):
        c = _coord(temp_sensors=[])
        c.hass.states.get = lambda eid: None
        assert c._read_avg_sensor([], is_temperature=True) is None and c._room_reference_state == "none"

    def test_one_silent_sensor_is_ignored_while_another_reports(self):
        c = _coord()
        assert _read(c, _sensor("19.0", reported_ago=3 * LIMIT), _sensor("22.0", reported_ago=10)) == 22.0
        assert c._room_reference_state == "fresh" and c._room_stale_count == 1

    def test_a_silent_and_an_unavailable_sensor_are_not_a_silent_reference(self):
        c = _coord()
        assert _read(c, _sensor("19.0", reported_ago=3 * LIMIT), _sensor("unavailable")) is None
        assert c._room_reference_state == "unavailable"

    def test_humidity_sensors_are_not_subject_to_the_rule(self):
        c = _coord()
        _states(c, {"sensor.h": _sensor("45", reported_ago=5 * LIMIT, unit="%")})
        assert c._read_avg_sensor(["sensor.h"]) == 45.0

    def test_fahrenheit_sensor_still_converted(self):
        c = _coord()
        assert _read(c, _sensor("68.0", reported_ago=10, unit="°F")) == pytest.approx(20.0, abs=0.1)

    def test_recovery_after_a_long_silence_is_not_rejected_as_a_spike(self):
        c = _coord()
        assert _read(c, _sensor("19.0", reported_ago=60)) == 19.0
        assert _read(c, _sensor("19.0", reported_ago=3 * LIMIT)) is None
        assert "sensor.t" not in c._sensor_ema, "the old baseline is dropped"
        assert _read(c, _sensor("25.0", reported_ago=5)) == 25.0, "first fresh value after the silence is taken"

    def test_display_cache_does_not_show_a_silent_sensor(self):
        c = _coord()
        _states(c, {T: _sensor("19.0", reported_ago=LIMIT + 60)})
        assert c._read_raw_avg_sensor([T]) is None
        _states(c, {T: _sensor("19.0", reported_ago=60)})
        assert c._read_raw_avg_sensor([T]) == 19.0


class TestDevicePaths:
    @pytest.mark.parametrize("available, writes", [(True, 1), (False, 0)])
    async def test_external_temperature_is_never_written_without_a_usable_reference(self, available, writes):
        c = _coord()
        c._active_control = True
        c._auto_ext_temp_map = {TRV: EXT}
        _states(c, {EXT: MagicMock(state="15.0", attributes={"unit_of_measurement": "°C"})})
        c.hass.services.async_call = AsyncMock()
        c.hass.async_create_task = lambda coro: asyncio.ensure_future(coro)
        await c._async_write_external_temp(
            c.zone_cfg, {"current_temp": 24.0, "room_reference_available": available})
        await asyncio.sleep(0)
        assert c.hass.services.async_call.await_count == writes

    @pytest.mark.parametrize("available, writes", [(True, 1), (False, 0)])
    async def test_calibration_is_skipped_without_a_usable_reference(self, available, writes):
        c = _coord(calibration_entities=["number.cal"])
        c._active_control = True
        c._auto_calibration_map = {TRV: "number.cal"}
        trv = MagicMock(state="heat", attributes={"current_temperature": 22.0, "temperature": 21.0})
        cal = MagicMock(state="0.0", attributes={"min": -5, "max": 5, "step": 0.1})
        _states(c, {TRV: trv, "number.cal": cal})
        c._get_trv_state = lambda cid: trv
        c.hass.services.async_call = AsyncMock()
        c.hass.async_create_task = lambda coro: asyncio.ensure_future(coro)
        await c._async_calibrate_trvs(
            c.zone_cfg, {"current_temp": 20.0, "room_reference_available": available})
        await asyncio.sleep(0)
        assert (c.hass.services.async_call.await_count > 0) == bool(writes)

    async def test_owned_external_source_goes_back_to_the_own_sensor_when_the_reference_is_silent(self):
        c = _coord(manage_temp_source=True)
        c._active_control = True
        c._auto_temp_source_map = {TRV: SEL}
        c._auto_ext_temp_map = {TRV: EXT}
        c._temp_source_owned = {SEL: "external"}
        _states(c, {
            T: _sensor("19.0", reported_ago=LIMIT + 60),
            TRV: MagicMock(state="heat", attributes={}),
            SEL: MagicMock(state="external", attributes={"options": ["internal", "external"]}),
            EXT: MagicMock(state="19.0", attributes={}),
        })
        sent = []
        c._set_temp_source = AsyncMock(side_effect=lambda s, o, cl: sent.append(o))
        await c._async_manage_temp_source(c.zone_cfg, {"is_summer": False})
        assert sent == [], "the grace period must pass first"
        c._clock.advance(TEMP_SOURCE_SENSOR_GRACE_SECONDS + 1)
        await c._async_manage_temp_source(c.zone_cfg, {"is_summer": False})
        assert sent == ["internal"]

    async def test_a_reporting_sensor_keeps_the_external_source(self):
        c = _coord(manage_temp_source=True)
        c._active_control = True
        c._auto_temp_source_map = {TRV: SEL}
        c._auto_ext_temp_map = {TRV: EXT}
        c._temp_source_owned = {SEL: "external"}
        _states(c, {
            T: _sensor("19.0", reported_ago=60),
            TRV: MagicMock(state="heat", attributes={}),
            SEL: MagicMock(state="external", attributes={"options": ["internal", "external"]}),
            EXT: MagicMock(state="19.0", attributes={}),
        })
        c._set_temp_source = AsyncMock()
        c._clock.advance(TEMP_SOURCE_SENSOR_GRACE_SECONDS + 1)
        await c._async_manage_temp_source(c.zone_cfg, {"is_summer": False})
        c._set_temp_source.assert_not_awaited()


class TestNotification:
    def _record(self, c):
        calls = []
        c.hass.async_create_task = lambda coro: coro.close() if hasattr(coro, "close") else None
        c.hass.services.async_call = lambda *a, **k: calls.append((a[1], a[2]))
        return calls

    def test_one_notification_per_episode_and_dismissed_on_recovery(self):
        c = _coord()
        calls = self._record(c)
        for _ in range(5):
            c._room_stale_notice("stale")
        assert [x[0] for x in calls] == ["create"], "once, not on every cycle"
        c._room_stale_notice("unavailable")
        assert len(calls) == 1
        c._room_stale_notice("fresh")
        assert [x[0] for x in calls] == ["create", "dismiss"]
        c._room_stale_notice("stale")
        assert [x[0] for x in calls] == ["create", "dismiss", "create"], "a new episode warns again"


class TestNotificationAdvice:
    def _message(self, c):
        calls = []
        c.hass.async_create_task = lambda coro: coro.close() if hasattr(coro, "close") else None
        c.hass.services.async_call = lambda *a, **k: calls.append(a[2])
        c._room_stale_notice("stale")
        return calls[0]["message"]

    def test_device_with_external_input_gets_the_actionable_hint(self):
        c = _coord()
        c._auto_ext_temp_map = {TRV: EXT}
        assert "set its temperature source to internal" in self._message(c)

    def test_zone_without_external_input_gets_no_hint(self):
        c = _coord()
        c._auto_ext_temp_map = {}
        assert "temperature source" not in self._message(c)
