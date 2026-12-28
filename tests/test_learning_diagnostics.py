"""Learning status, heating activity and what the entities say about them."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from custom_components.thermosmart import activity
from custom_components.thermosmart.learning.runtime import learning_progress as lp
from custom_components.thermosmart.learning.runtime.learning_status import (
    AREA_STATES, OVERALL_STATES, applied_this_cycle, build_learning_status)

MODELS = {name: {"accepted_updates": 12, "confidence": 0.8, "last_update_age_s": 3600.0}
          for name in ("heat_rate", "onset_delay", "afterheat", "heat_loss")}
VALVE_ADAPTIVE = {"hold_source": "adaptive", "lead_source": "adaptive", "windows": 6, "recoveries": 4,
                  "trial_open": False, "hold_per_k": 0.03, "lead_min": 6.0}
SETPOINT_ACTIVE = {"applied": True, "reason": "adaptive", "phase": "active", "mode": "smooth",
                   "windows": 9, "recoveries": 5, "lead_min": 5.0, "last_end": "",
                   "commands_per_day": 40.0, "baseline_commands_per_day": 36.0,
                   "recent_error_k": 0.08, "recent_error_results": 14, "recent_error_meaningful": True,
                   "baseline_error_k": 0.2}


# What a cycle records when it used the learned values.
CYCLE_VALVE = {"tpi_valve_adaptation": VALVE_ADAPTIVE, "tpi_anticipation_c": 0.4, "outdoor_temp": 3.0}


def status(**kw):
    base = dict(learning_on=True, active_control=True, summer=False, has_direct_valve=False,
                has_setpoint_trv=True, outdoor_available=True, zone={}, models={}, gate={}, valve=None,
                setpoint=None, preheat_factor=1.0, preheat_events={}, application={})
    base.update(kw)
    return build_learning_status(**base)


def test_learning_off_is_reported_as_such_and_nothing_counts_as_learned():
    s = status(learning_on=False, models=MODELS, setpoint=SETPOINT_ACTIVE)
    assert s["overall"] == "learning_disabled" and s["maturity_pct"] == 0.0
    assert all(a["state"] in ("disabled", "not_applicable") for a in s["areas"].values())


def test_active_control_off_means_nothing_is_applied():
    s = status(active_control=False, models=MODELS, setpoint=SETPOINT_ACTIVE)
    assert s["overall"] == "active_control_disabled"
    assert not any(a["state"] == "applying" for a in s["areas"].values())


def test_an_empty_room_has_insufficient_evidence_and_zero_maturity():
    s = status()
    assert s["overall"] == "insufficient_evidence" and s["maturity_pct"] == 0.0


def test_some_evidence_is_learning_in_progress_not_applied():
    s = status(models={"heat_rate": {"accepted_updates": 2, "confidence": 0.1, "last_update_age_s": 10.0}})
    assert s["overall"] == "learning_in_progress"
    assert s["areas"]["heat_rate"]["state"] == "collecting"


def test_areas_that_do_not_apply_are_left_out_of_the_maturity():
    """A direct-valve room has no setpoint areas; they must not hold the value down."""
    s = status(has_direct_valve=True, has_setpoint_trv=False, models=MODELS, valve=VALVE_ADAPTIVE,
               zone={**CYCLE_VALVE, "preheat_status": "valid", "preheat_minutes": 40})
    assert s["areas"]["setpoint_regulation"]["state"] == "not_applicable"
    assert s["areas"]["valve_holding"]["state"] == "applying"
    assert s["overall"] == "applying"
    assert s["maturity_pct"] > 60.0


def test_maturity_is_not_a_plateau():
    values = set()
    for updates in (0, 3, 12):
        for valve in (None, VALVE_ADAPTIVE):
            m = {n: {"accepted_updates": updates, "confidence": 0.8, "last_update_age_s": 5.0} for n in MODELS}
            s = status(has_direct_valve=True, has_setpoint_trv=False, models=m, valve=valve)
            values.add(s["maturity_pct"])
    assert len(values) >= 3 and max(values) > 35.0


@pytest.mark.parametrize(("setpoint", "state"), [
    ({**SETPOINT_ACTIVE, "applied": False, "reason": "paused:worse", "last_end": "worse"}, "rolled_back"),
    ({**SETPOINT_ACTIVE, "applied": False, "reason": "paused:commands", "last_end": "commands"}, "rolled_back"),
    ({**SETPOINT_ACTIVE, "applied": False, "reason": "paused:no_benefit", "last_end": "no_benefit"}, "ineffective"),
    ({**SETPOINT_ACTIVE, "applied": False, "reason": "unconfirmed"}, "candidate"),
    ({**SETPOINT_ACTIVE, "applied": False, "reason": "other_devices"}, "suspended"),
    ({**SETPOINT_ACTIVE, "applied": False, "reason": "no_outdoor_temperature"}, "suspended"),
    ({**SETPOINT_ACTIVE, "applied": False, "reason": "learning", "phase": "baseline", "windows": 0}, "collecting"),
])
def test_setpoint_regulation_states(setpoint, state):
    s = status(setpoint=setpoint)
    assert s["areas"]["setpoint_regulation"]["state"] == state


def test_regulation_mode_and_efficiency_are_visible():
    s = status(setpoint=SETPOINT_ACTIVE)
    assert s["areas"]["setpoint_regulation"]["regulation"] == "smooth"
    assert s["command_efficiency"] == {"commands_per_day": 40.0, "baseline_commands_per_day": 36.0,
                                       "recent_error_k": 0.08, "recent_error_results": 14,
                                       "recent_error_meaningful": True, "baseline_error_k": 0.2}


def test_stale_evidence_is_not_applied_and_says_so():
    s = status(models=MODELS, gate={"heat_rate": "stale"},
               zone={"preheat_status": "valid", "preheat_minutes": 30})
    assert s["areas"]["heat_rate"]["state"] == "stale"
    assert s["areas"]["heat_rate"]["reason"] == "stale"


def test_a_learned_preheat_is_applying_and_a_missing_outdoor_temperature_is_a_limit():
    s = status(models=MODELS, zone={"preheat_status": "valid", "preheat_minutes": 30}, outdoor_available=False)
    assert s["areas"]["heat_rate"]["state"] == "applying"
    assert "no_outdoor_temperature" in s["limits"]


def test_preheat_correction_follows_the_factor():
    planned = {"preheat_minutes": 30}
    s = status(preheat_events={"learned": 4}, preheat_factor=1.2, zone=planned)
    assert s["areas"]["preheat_correction"]["state"] == "applying"
    s = status(preheat_events={"learned": 4}, preheat_factor=1.2)
    assert s["areas"]["preheat_correction"]["state"] == "ready", "a stored factor without a planned start"
    s = status(preheat_events={"learned": 4}, preheat_factor=1.0)
    assert s["areas"]["preheat_correction"]["state"] == "ready"


def test_mature_stored_values_are_ready_not_applying_without_a_cycle_that_used_them():
    s = status(has_direct_valve=True, models=MODELS, valve=VALVE_ADAPTIVE,
               setpoint={**SETPOINT_ACTIVE, "lead_confirmed": True}, preheat_events={"learned": 4},
               preheat_factor=1.3)
    assert not [k for k, a in s["areas"].items() if a["state"] == "applying"]
    assert s["overall"] == "mature_not_applied"
    for key in ("valve_holding", "valve_anticipation", "setpoint_regulation", "setpoint_anticipation"):
        assert s["areas"][key]["state"] == "ready", key
        assert s["areas"][key]["reason"] == "not_used_in_the_last_cycle", key


def test_the_deterministic_anticipation_is_not_a_learned_one():
    """A setpoint TRV ends its recovery early by the fixed default: that is not learning."""
    s = status(setpoint={**SETPOINT_ACTIVE, "applied": False, "reason": "learning", "recoveries": 0},
               zone={"tpi_anticipation_c": 0.5, "tpi_setpoint_lead_learned": False})
    assert s["areas"]["setpoint_anticipation"]["state"] == "collecting"
    s = status(setpoint={**SETPOINT_ACTIVE, "lead_confirmed": True},
               zone={"tpi_anticipation_c": 0.5, "tpi_setpoint_lead_learned": True})
    assert s["areas"]["setpoint_anticipation"]["state"] == "applying"


@pytest.mark.parametrize("override", ["is_summer", "window_open"])
def test_nothing_counts_as_applied_while_summer_or_an_open_window_overrides(override):
    zone = {**CYCLE_VALVE, override: True, "preheat_status": "valid", "preheat_minutes": 40,
            "tpi_setpoint_adaptive": True, "tpi_setpoint_lead_learned": True}
    s = status(has_direct_valve=True, models=MODELS, valve=VALVE_ADAPTIVE, setpoint=SETPOINT_ACTIVE,
               zone=zone, preheat_events={"learned": 4}, preheat_factor=1.3)
    assert not [k for k, a in s["areas"].items() if a["state"] == "applying"]
    assert not any(applied_this_cycle(zone).values())


def test_a_holding_value_without_outdoor_temperature_was_not_used():
    assert not applied_this_cycle({**CYCLE_VALVE, "outdoor_temp": None})["valve_holding"]


def test_application_coverage_comes_from_counted_cycles():
    s = status(application={"eligible_cycles": 100, "setpoint_regulation": 60, "preheat": 10})
    assert s["application"]["share_applied"] == 0.6
    assert s["application"]["since_restart"] is True


def test_every_state_is_a_documented_one_and_nothing_identifies_a_device():
    s = status(has_direct_valve=True, models=MODELS, valve=VALVE_ADAPTIVE, setpoint=SETPOINT_ACTIVE)
    assert s["overall"] in OVERALL_STATES
    assert all(a["state"] in AREA_STATES for a in s["areas"].values())
    text = json.dumps(s)
    assert "climate." not in text and "sensor." not in text and "number." not in text


def test_a_failing_input_does_not_raise():
    s = status(models={"heat_rate": None}, valve={"windows": "x", "hold_source": None},
               has_direct_valve=True, preheat_events={"learned": "many"})
    assert s["overall"] in OVERALL_STATES


# ── the percentage shows what is learned, not what the last cycle used ─────────

_PREHEATING = {"preheat_status": "valid", "preheat_minutes": 40}
_SETPOINT_CYCLE = {"tpi_setpoint_adaptive": True, "tpi_setpoint_lead_learned": True, "tpi_anticipation_c": 0.4}
_CYCLES = {
    "idle": {},
    "regulating": {**CYCLE_VALVE, **_SETPOINT_CYCLE},
    "preheating": {**CYCLE_VALVE, **_SETPOINT_CYCLE, **_PREHEATING},
    "window_open": {**CYCLE_VALVE, **_SETPOINT_CYCLE, **_PREHEATING, "window_open": True},
    "summer": {**CYCLE_VALVE, **_SETPOINT_CYCLE, **_PREHEATING, "is_summer": True},
    "no_outdoor": {**CYCLE_VALVE, "outdoor_temp": None},
}


def _models(**confidence):
    return {name: {"accepted_updates": 12, "confidence": confidence.get(name, 0.8), "last_update_age_s": 60.0}
            for name in MODELS}


@pytest.mark.parametrize("learned", [
    pytest.param(dict(models=_models(onset_delay=0.25)), id="onset_low_confidence"),
    pytest.param(dict(models=_models(onset_delay=0.4)), id="onset_confident"),
    pytest.param(dict(setpoint={**SETPOINT_ACTIVE, "windows": 0}), id="setpoint_just_stepped"),
    pytest.param(dict(setpoint={**SETPOINT_ACTIVE, "lead_confirmed": True, "recoveries": 0}), id="lead_confirmed"),
    pytest.param(dict(setpoint={**SETPOINT_ACTIVE, "applied": False, "reason": "paused:worse",
                                "last_end": "worse", "phase": "baseline"}), id="rolled_back"),
    pytest.param(dict(has_direct_valve=True, has_setpoint_trv=False,
                      valve={**VALVE_ADAPTIVE, "windows": 0, "recoveries": 0}), id="valve_just_stepped"),
    pytest.param(dict(has_direct_valve=True, has_setpoint_trv=False,
                      valve={**VALVE_ADAPTIVE, "trial_open": True}), id="valve_trial"),
])
@pytest.mark.parametrize("active_control", [True, False])
def test_the_same_learning_has_the_same_percentage_in_every_cycle(learned, active_control):
    # A recommendation only claims what the model offered: no lead without a confirmed one.
    sp = learned.get("setpoint") or {}
    offered = {"tpi_setpoint_adaptive": bool(sp.get("applied")), "tpi_setpoint_lead_learned": bool(sp.get("lead_confirmed")),
               "tpi_valve_adaptation": learned.get("valve")}
    seen = {name: status(**learned, active_control=active_control, preheat_events={"learned": 4}, preheat_factor=1.2,
                         zone={**cycle, **{k: v for k, v in offered.items() if k in cycle}},
                         outdoor_available=cycle.get("outdoor_temp", 1.0) is not None)["maturity_pct"]
            for name, cycle in _CYCLES.items()}
    assert len(set(seen.values())) == 1, seen


def test_a_room_with_an_open_window_keeps_its_percentage():
    """Airing takes the regulation out of use and may start a pre-heating; neither is learning."""
    models = {"heat_rate": {"accepted_updates": 9, "confidence": 0.2, "last_update_age_s": 60.0},
              "onset_delay": {"accepted_updates": 9, "confidence": 0.25, "last_update_age_s": 60.0},
              "afterheat": {"accepted_updates": 9, "confidence": 0.39, "last_update_age_s": 60.0}}
    room = dict(models=models, gate={"afterheat": "unconfirmed"}, preheat_events={"learned": 4},
                setpoint={**SETPOINT_ACTIVE, "windows": 0})
    airing = status(**room, zone={"window_open": True})
    later = status(**room, zone={**_PREHEATING, "tpi_setpoint_adaptive": True})
    assert airing["maturity_pct"] == later["maturity_pct"] == 47.4
    # The areas still tell what the last cycle did.
    assert airing["areas"]["setpoint_regulation"]["state"] == "collecting"
    assert later["areas"]["setpoint_regulation"]["state"] == "applying"
    assert later["areas"]["onset_delay"]["state"] == "applying"


def test_the_onset_delay_counts_from_enough_confidence_like_the_others():
    def pct(confidence, **kw):
        return status(models=_models(onset_delay=confidence), zone=_PREHEATING, **kw)["maturity_pct"]
    assert pct(0.39) < pct(0.4) == pct(0.8)
    assert pct(0.39, gate={"onset_delay": "unconfirmed"}) == pct(0.39), "too little confidence is no candidate"


# ── L6: ordinary rejections are not confounders ──────────────────────────────

def test_rejections_are_called_rejections():
    sig = {"heat_rate": lp.ModelSignal(accepted_updates=3, rejection_counts={"too_short": 9})}
    _, attrs = lp.compute_learning_progress(sig)
    assert "confounder_penalty" not in attrs and "rejection_share" in attrs
    assert attrs["main_blocker"] == "high_rejection_share"
    assert "confound" not in attrs["next_needed"]


# ── Heating activity ─────────────────────────────────────────────────────────

class _St:
    def __init__(self, state, **attrs):
        self.state, self.attributes = state, attrs


def _coord(states, *, active=True, direct=()):
    hass = SimpleNamespace(states=SimpleNamespace(get=lambda e: states.get(e)))
    return SimpleNamespace(hass=hass, _active_control=active, _direct_valve=lambda c: c in direct,
                           _auto_valve_map={"climate.a": "number.valve"},
                           _auto_valve_limit_map={"climate.a": {"opening": "number.open", "closing": "number.close"}})


CFG = {"climate_entities": ["climate.a", "climate.b"]}


def test_a_demand_without_a_report_is_inferred_and_labelled_so():
    c = _coord({"climate.a": _St("heat"), "climate.b": _St("heat")})
    a = activity.build_heating_activity(c, CFG, {"current_temp": 19.0, "effective_target": 21.0,
                                                  "tpi_duty_cycle": 50.0, "trv_setpoint": 22.0})
    assert a["heating_source"] == "inferred_from_demand" and a["heating"] is True
    assert a["reported_hvac_action"] is None and a["delivered_heat"] == "not_measured"
    assert a["commanded"] == {"kind": "setpoint", "setpoint_c": 22.0}


def test_a_stored_tolerance_of_older_versions_does_not_change_the_demand():
    c = _coord({"climate.a": _St("heat"), "climate.b": _St("heat")})
    for room, below in ((20.4, True), (20.6, False)):
        rec = {"current_temp": room, "effective_target": 21.0, "tpi_duty_cycle": 0.0}
        a = activity.build_heating_activity(c, {**CFG, "temp_tolerance": 2.0}, rec)
        assert a["requested_demand"]["room_below_target"] is below
        assert a == activity.build_heating_activity(c, CFG, rec)


def test_a_device_report_wins_over_the_demand():
    c = _coord({"climate.a": _St("heat", hvac_action="idle"), "climate.b": _St("heat", hvac_action="heating")})
    a = activity.build_heating_activity(c, CFG, {"current_temp": 21.0, "effective_target": 21.0,
                                                  "tpi_duty_cycle": 0.0})
    assert a["reported_hvac_action"] == "heating" and a["heating_source"] == "device_reported"
    assert a["devices_reporting"] == 2 and a["requested_demand"]["active"] is False
    assert a["heating"] is True, "a device that reports heating is heating, whatever the demand says"


def test_valve_position_and_limits_are_kept_apart():
    states = {"climate.a": _St("heat"), "climate.b": _St("heat"),
              "number.valve": _St("128", min=0, max=255),
              "number.open": _St("100", min=0, max=100), "number.close": _St("60", min=0, max=100)}
    c = _coord(states, direct=("climate.a",))
    a = activity.build_heating_activity(c, CFG, {"current_temp": 19.0, "effective_target": 21.0,
                                                  "tpi_duty_cycle": 30.0})
    assert a["commanded"] == {"kind": "valve_position", "valve_pct": 30.0}
    assert a["reported_valve_position_pct"] == 50.2
    assert a["configured_valve_limits_pct"] == {"opening": 100.0, "closing": 60.0}


def test_an_entity_without_a_range_has_no_position():
    c = _coord({"climate.a": _St("heat"), "climate.b": _St("heat"), "number.valve": _St("50")},
               direct=("climate.a",))
    a = activity.build_heating_activity(c, CFG, {"current_temp": 19.0, "effective_target": 21.0,
                                                  "tpi_duty_cycle": 30.0})
    assert a["reported_valve_position_pct"] is None


def test_observation_mode_commands_nothing():
    c = _coord({"climate.a": _St("heat"), "climate.b": _St("heat")}, active=False)
    a = activity.build_heating_activity(c, CFG, {"current_temp": 19.0, "effective_target": 21.0,
                                                  "tpi_duty_cycle": 50.0, "trv_setpoint": 22.0})
    assert a["commanded"] == {"kind": None} and a["heating_source"] == "unknown"


def test_the_result_has_no_entity_ids():
    c = _coord({"climate.a": _St("heat", hvac_action="heating"), "climate.b": _St("heat")})
    text = json.dumps(activity.build_heating_activity(c, CFG, {"current_temp": 19.0, "effective_target": 21.0}))
    assert "climate." not in text and "number." not in text


# ── the climate entity does not show a demand as heating ─────────────────

def _climate(zone, active=True):
    from custom_components.thermosmart.climate import ThermoSmartClimate
    obj = object.__new__(ThermoSmartClimate)
    obj.coordinator = SimpleNamespace(_active_control=active, data={"zone": zone})
    return obj


def test_hvac_action_follows_the_devices_report():
    from homeassistant.components.climate import HVACAction
    assert _climate({"heating_activity": {"reported_hvac_action": "heating"}}).hvac_action == HVACAction.HEATING
    assert _climate({"heating_activity": {"reported_hvac_action": "idle"}}).hvac_action == HVACAction.IDLE
    assert _climate({"heating_activity": {"reported_hvac_action": "heating"}}, active=False).hvac_action == HVACAction.OFF


def test_a_demand_nobody_confirmed_is_not_heating():
    zone = {"current_temp": 18.0, "effective_target": 21.0,
            "heating_activity": {"reported_hvac_action": None, "heating": True,
                                 "heating_source": "inferred_from_demand"}}
    assert _climate(zone).hvac_action is None


def test_the_status_sensor_tells_demand_from_heating():
    from custom_components.thermosmart.sensor import ThermoSmartStatusSensor
    from tests.test_learning_switch_restore_ordering import _real_coordinator, _entry
    coord = _real_coordinator()
    coord._active_control = True
    coord.set_learning_switch(True)
    zone = {"current_temp": 18.0, "effective_target": 21.0}
    coord.data = {"zone": {**zone, "heating_activity": {"reported_hvac_action": None}}}
    assert ThermoSmartStatusSensor(coord, _entry()).native_value == "heating_demand"
    coord.data = {"zone": {**zone, "heating_activity": {"reported_hvac_action": "heating"}}}
    assert ThermoSmartStatusSensor(coord, _entry()).native_value == "heating"
