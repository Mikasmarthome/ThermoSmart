"""A05-01/A05-02: report-age handling of the room reference (host-runnable, mocked hass).

    pytest -p no:homeassistant --asyncio-mode=auto tests/test_a05r_room_report_age.py
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from custom_components.thermosmart.const import ROOM_SENSOR_MAX_REPORT_AGE_SECONDS
from custom_components.thermosmart.learning.clock import FakeClock
from tests.helpers import make_coordinator, make_state, set_hass_states

NOW = datetime(2026, 1, 12, 8, 0, tzinfo=timezone.utc)
LIMIT = ROOM_SENSOR_MAX_REPORT_AGE_SECONDS
T = "sensor.test_temp"


def _coord(**cfg):
    c = make_coordinator({"temp_sensors": [T], **cfg}, clock=FakeClock(NOW))
    # Report silence only counts under ELEVATED heating demand. These tests model a zone heating
    # towards 21 degC: a 19 degC reading is elevated demand, 22 degC is not.
    c._silence_ref_target = 21.0
    c._silence_ref_known = True
    return c


def _sensor(value="19.0", reported_ago=0, changed_ago=0, updated_ago=None):
    s = MagicMock()
    s.state = value
    s.attributes = {"unit_of_measurement": "°C"}
    s.last_reported = NOW - timedelta(seconds=reported_ago)
    s.last_updated = NOW - timedelta(seconds=reported_ago if updated_ago is None else updated_ago)
    s.last_changed = NOW - timedelta(seconds=changed_ago)
    return s


def _read(c, *states):
    ids = []
    for i, s in enumerate(states):
        sid = T if i == 0 else f"sensor.t{i}"
        ids.append(sid)
        c.hass.states.get = _lookup(c, dict(zip(ids, states)))
    return c._read_room_temps(ids)


def _lookup(c, table):
    # The demand is taken to have run continuously since each sensor's last report (the situation
    # the report-age rule was written for), so the 2 h clock started at that report.
    for eid, st in table.items():
        token = c._report_token(st)
        if token is not None and (c._sensor_silence.get(eid) or {}).get("token") != token:
            try:
                value = float(st.state)
            except (TypeError, ValueError):
                value = None
            c._sensor_silence[eid] = {"token": token, "value": value, "since": token,
                                      "suspect": False}
    return lambda eid: table.get(eid)


class TestReportAge:
    def test_fresh_report_is_used(self):
        c = _coord()
        assert _read(c, _sensor(reported_ago=60))[0] == 19.0
        assert c._room_reference_state == "fresh"

    def test_limit_boundary(self):
        c = _coord()
        assert _read(c, _sensor(reported_ago=LIMIT))[0] == 19.0               # exactly at the limit: fresh
        c = _coord()
        assert _read(c, _sensor(reported_ago=LIMIT + 1)) == (None, None)
        assert c._room_reference_state == "stale" and c._room_stale_count == 1

    def test_unchanged_value_with_recent_report_is_fresh(self):
        """last_changed is old (value repeats), last_reported is recent: not a dead sensor."""
        c = _coord()
        assert _read(c, _sensor(reported_ago=300, changed_ago=3 * LIMIT))[0] == 19.0

    def test_old_last_reported_is_stale_even_if_last_changed_is_recent(self):
        c = _coord()
        assert _read(c, _sensor(reported_ago=LIMIT + 60, changed_ago=0)) == (None, None)

    def test_last_updated_is_the_fallback_without_last_reported(self):
        c = _coord()
        s = _sensor(updated_ago=LIMIT + 60)
        s.last_reported = None
        assert _read(c, s) == (None, None)

    def test_no_usable_timestamp_is_not_proof_of_silence(self):
        c = _coord()
        s = MagicMock(); s.state = "19.0"; s.attributes = {"unit_of_measurement": "°C"}
        s.last_reported = None; s.last_updated = None
        assert _read(c, s)[0] == 19.0

    def test_future_timestamp_is_not_stale(self):
        c = _coord()
        assert _read(c, _sensor(reported_ago=-3600))[0] == 19.0

    def test_unavailable_is_unavailable_not_stale(self):
        c = _coord()
        assert _read(c, _sensor(value="unavailable", reported_ago=3 * LIMIT)) == (None, None)
        assert c._room_reference_state == "unavailable" and c._room_stale_count == 0

    def test_no_sensor_configured_is_none(self):
        c = make_coordinator({"temp_sensors": []}, clock=FakeClock(NOW))
        assert c._read_room_temps([]) == (None, None)
        assert c._room_reference_state == "none"

    def test_one_silent_sensor_is_ignored_while_another_reports(self):
        c = _coord()
        ema, fast = _read(c, _sensor("19.0", reported_ago=3 * LIMIT), _sensor("22.0", reported_ago=10))
        assert (ema, fast) == (22.0, 22.0)
        assert c._room_reference_state == "fresh" and c._room_stale_count == 1

    def test_a_silent_and_an_unavailable_sensor_are_not_a_silent_reference(self):
        """Only when every configured sensor is silent is the reference 'stale' (kills mutant Mu4)."""
        c = _coord()
        ema, fast = _read(c, _sensor("19.0", reported_ago=3 * LIMIT), _sensor("unavailable"))
        assert (ema, fast) == (None, None)
        assert c._room_reference_state == "unavailable" and c._room_stale_count == 1
        assert c._room_reference_silent({"room_reference_state": c._room_reference_state}) is False

    def test_recovery_reseeds_after_a_long_silence(self):
        c = _coord()
        _read(c, _sensor("19.0", reported_ago=10))
        c._clock.advance(3 * 3600)
        silent = _sensor("19.0", reported_ago=3 * 3600)
        assert _read(c, silent) == (None, None)
        back = _sensor("23.0")
        back.last_reported = back.last_updated = c._clock.now_utc()
        c.hass.states.get = _lookup(c, {T: back})
        ema, _ = c._read_room_temps([T])
        assert ema == pytest.approx(23.0, abs=0.01), "the old baseline is not blended with the new value"


class TestCalibrationGate:
    """The guard stands on its own: it does not depend on the room-reference flag or a source map."""

    @pytest.mark.asyncio
    async def test_silent_reference_blocks_calibration_without_a_source_selector(self):
        c = _coord(climate_entities=["climate.test_trv"], comfort_temp=21.0)
        c._auto_calibration_map = {"climate.test_trv": "number.test_cal"}
        c._auto_temp_source_map = {}
        c._device_profiles = {}
        c._calibration_offsets = {}
        c._trv_offline = set()
        set_hass_states(c, {"climate.test_trv": make_state("heat", {"current_temperature": 18.0}),
                            "number.test_cal": make_state("0.0")})
        rec = {"current_temp": 20.0, "room_reference_available": True}
        await c._async_calibrate_trvs(c.zone_cfg, {**rec, "room_reference_state": "fresh"})
        assert c.hass.services.async_call.called, "precondition: a fresh reference calibrates"
        c.hass.services.async_call.reset_mock()
        c._calibration_offsets = {}
        await c._async_calibrate_trvs(c.zone_cfg, {**rec, "room_reference_state": "stale"})
        assert not c.hass.services.async_call.called

    def test_silent_helper_reads_both_witnesses(self):
        c = _coord()
        assert c._room_reference_silent({"room_reference_state": "stale"}) is True
        assert c._room_reference_silent({"sensor_outage": {"reference_usable": False}}) is True
        assert c._room_reference_silent({"room_reference_state": "fresh"}) is False
        assert c._room_reference_silent({}) is False


class TestDisplayCache:
    def test_the_displayed_temperature_does_not_show_a_silent_sensor(self):
        c = _coord()
        c.hass.states.get = _lookup(c, {T: _sensor("19.0", reported_ago=LIMIT + 60)})
        assert c._read_raw_avg_sensor([T]) is None
        c.hass.states.get = _lookup(c, {T: _sensor("19.0", reported_ago=60)})
        assert c._read_raw_avg_sensor([T]) == 19.0
