"""What ThermoSmart has learned about THIS room and whether it is being used right now (pure).

One global percentage cannot represent this. The learned parts are independent: pre-heat duration,
holding of a direct valve, the setpoint regulation of other TRVs, the anticipation at the end of a
recovery, the correction of measured comfort starts. Each one has its own evidence, its own device
requirement and its own reasons to be set aside. A room can have a mature pre-heat model and still
have no direct valve to apply anything to. So the result is a set of AREAS, each in exactly one
state, and an overall state derived from them. The single number (``maturity_pct``) is the share of
the areas that APPLY to this room that are mature, not a progress towards an unreachable total.
It follows what is learned, not what the last cycle used: an open window, summer mode or a cycle
without pre-heating changes the area states, not the number.

Area states
    not_applicable   the room, the device or the mode does not offer this area (the reason says why)
    disabled         Learning or Active Control is off: nothing is applied
    collecting       evidence is being gathered; the deterministic controller is in charge
    candidate        a learned value is being checked (confirmation or trial) and not yet applied
    ready            mature and valid; not applied this cycle (the reason says why not, e.g. no demand)
    applying         applied to the devices in the last cycle
    suspended        paused after a failed trial or a disturbance; deterministic until it ends
    stale            the evidence is too old to be applied
    ineffective      a trial showed no benefit; deterministic control keeps going
    rolled_back      a trial made things worse (or cost too many commands) and was undone

Overall state, in this order of precedence: learning_disabled, active_control_disabled,
unsupported, applying, candidate_evaluation, mature_not_applied, rolled_back, ineffective, suspended,
stale_evidence, learning_in_progress, insufficient_evidence.

Nothing here is measured heat. ``applying`` means the parameter was used for a command decision;
it does not mean the room responded as hoped. No entity ids, no personal data.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

AREA_STATES = ("not_applicable", "disabled", "collecting", "candidate", "ready", "applying",
               "suspended", "stale", "ineffective", "rolled_back")
OVERALL_STATES = ("learning_disabled", "active_control_disabled", "unsupported", "applying",
                  "candidate_evaluation", "mature_not_applied", "rolled_back", "ineffective",
                  "suspended", "stale_evidence", "learning_in_progress", "insufficient_evidence")

_MIN_CONFIDENCE = 0.4                 # an episode model below it is still collecting

# Share of an area's maturity that each state stands for (``maturity_pct``).
_MATURITY = {"applying": 100.0, "ready": 100.0, "candidate": 66.0, "collecting": 0.0,
             "suspended": 33.0, "stale": 33.0, "ineffective": 33.0, "rolled_back": 33.0}

_FRESH_DAYS = 14.0                    # an area whose newest accepted evidence is older reads as ageing
_ROLLBACK_REASONS = ("worse", "commands")
_INEFFECTIVE_REASONS = ("no_benefit", "no_effect")


def _i(value: Any) -> int:
    """An integer, 0 for anything else (a malformed piece reads as no data)."""
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _f(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _area(state: str, reason: str = "", **extra: Any) -> dict[str, Any]:
    return {"state": state, "reason": reason, **extra}


def _evidence_area(name: str, models: Mapping[str, Any], gate: Mapping[str, str],
                   applied: Optional[bool], used_for: str) -> dict[str, Any]:
    """An area backed by one of the episode models (heat rate, onset, afterheat, heat loss)."""
    entry = models.get(name) or {}
    updates = _i(entry.get("accepted_updates"))
    confidence = entry.get("confidence")
    age_s = entry.get("last_update_age_s")
    info = {"accepted_updates": updates, "confidence": confidence,
            "last_accepted_age_days": None if age_s is None else round(age_s / 86400.0, 2),
            "used_for": used_for}
    reason = gate.get(name)
    if updates == 0:
        return _area("collecting", "no_accepted_episode_yet", **info)
    if reason in ("stale", "future", "invalid", "missing", "error"):
        return _area("stale", reason, **info)
    if reason == "unconfirmed":
        return _area("candidate", "awaiting_confirmation", **info)
    mature = confidence is not None and confidence >= _MIN_CONFIDENCE
    if applied and (mature or name == "onset_delay"):
        return _area("applying", "", **info)       # onset is always added; afterheat needs confidence
    if applied is None:
        return _area("ready" if mature else "collecting", "evidence_only" if mature else "low_confidence", **info)
    return _area("ready" if mature else "collecting", "" if mature else "low_confidence", **info)


def _adaptive_area(diag: Optional[Mapping[str, Any]], *, applied: bool, reason: str, windows: int,
                   last_end: str = "", trial: bool = False, **info: Any) -> dict[str, Any]:
    """An area backed by one of the adaptive controllers (valve or setpoint)."""
    info.update(windows=windows)
    if reason == "adaptive" or (not reason and not applied and windows > 0):
        reason = "" if applied else "not_used_in_the_last_cycle"
    if diag is None:
        return _area("collecting", "no_data", **info)
    if applied:
        return _area("applying", "", **info)
    if reason.startswith("paused:") or reason == "suspended":
        why = last_end or reason.partition(":")[2] or "suspended"
        if why in _ROLLBACK_REASONS:
            return _area("rolled_back", why, **info)
        if why in _INEFFECTIVE_REASONS:
            return _area("ineffective", why, **info)
        return _area("suspended", why, **info)
    if reason in ("no_outdoor_temperature", "other_devices"):
        return _area("suspended", reason, **info)
    if reason == "unconfirmed" or trial:
        return _area("candidate", reason or "trial", **info)
    if reason in ("stale", "future", "invalid"):
        return _area("stale", reason, **info)
    if reason in ("learning", "") and windows <= 0:
        return _area("collecting", "no_settled_window_yet", **info)
    return _area("collecting" if windows <= 0 else "ready", reason, **info)


def applied_this_cycle(zone: Mapping[str, Any]) -> dict[str, bool]:
    """Which learned parameters the last cycle's decision really used (callers check the switches).

    Read from the cycle's own recommendation only. A stored mature value, or a model that would be
    applicable, is not an application; neither is the deterministic anticipation. While summer mode
    or an open window overrides the devices, nothing learned reaches them."""
    nothing = dict.fromkeys(("valve_holding", "valve_anticipation", "setpoint_regulation",
                             "setpoint_anticipation", "preheat"), False)
    if zone.get("is_summer") or zone.get("window_open"):
        return nothing
    valve = zone.get("tpi_valve_adaptation") or {}
    anticipating = _f(zone.get("tpi_anticipation_c")) > 0.0
    return {
        "valve_holding": valve.get("hold_source") == "adaptive" and zone.get("outdoor_temp") is not None,
        "valve_anticipation": valve.get("lead_source") == "adaptive" and anticipating,
        "setpoint_regulation": bool(zone.get("tpi_setpoint_adaptive")),
        "setpoint_anticipation": bool(zone.get("tpi_setpoint_lead_learned")) and anticipating,
        "preheat": str(zone.get("preheat_status") or "") in ("valid", "valid_hl_prior")
        and bool(zone.get("preheat_minutes")),
    }


def _usable(valve: Optional[Mapping[str, Any]], setpoint: Optional[Mapping[str, Any]]) -> dict[str, bool]:
    """Which learned parameters the controllers offer now, whether or not a cycle used them.

    Pre-heating has no such answer: its areas count by their own confidence."""
    valve, setpoint = valve or {}, setpoint or {}
    return {
        "valve_holding": valve.get("hold_source") == "adaptive",
        "valve_anticipation": valve.get("lead_source") == "adaptive",
        "setpoint_regulation": bool(setpoint.get("applied")),
        "setpoint_anticipation": bool(setpoint.get("lead_confirmed")),
        "preheat": False,
    }


def _maturity_gate(models: Mapping[str, Any], evidence: Mapping[str, str]) -> dict[str, str]:
    """The evidence checks for the percentage. An onset delay without enough confidence is not
    checked at all (as in the control), so it is no candidate either."""
    confidence = (models.get("onset_delay") or {}).get("confidence")
    low = confidence is None or confidence < _MIN_CONFIDENCE
    return {k: v for k, v in evidence.items() if not (low and k == "onset_delay")}


def _build_areas(*, learning_on: bool, active_control: bool, has_direct_valve: bool, has_setpoint_trv: bool,
                 outdoor_available: bool, zone: Mapping[str, Any], models: Mapping[str, Any],
                 gate: Mapping[str, str], valve: Optional[Mapping[str, Any]],
                 setpoint: Optional[Mapping[str, Any]], preheat_factor: Optional[float],
                 preheat_events: Mapping[str, int], used: Mapping[str, bool]) -> dict[str, dict[str, Any]]:
    """Every area with its state; ``used`` says which learned parameters count as applied."""
    effective = learning_on and active_control
    areas: dict[str, dict[str, Any]] = {}

    areas["heat_rate"] = _evidence_area(
        "heat_rate", models, gate, used["preheat"], "duration of the pre-heating")
    areas["onset_delay"] = _evidence_area(
        "onset_delay", models, gate, used["preheat"], "delay until the room reacts (added to the pre-heating)")
    areas["afterheat"] = _evidence_area(
        "afterheat", models, gate, used["preheat"],
        "heat that follows after the demand ends (shortens the pre-heating)")
    areas["heat_loss"] = _evidence_area(
        "heat_loss", models, gate, None, "cooling rate of the room (evidence only)")

    events = max(_i(preheat_events.get("learned")), _i(preheat_events.get("baseline")))
    if events == 0:
        areas["preheat_correction"] = _area("collecting", "no_comfort_start_measured", events=0)
    else:
        factor = preheat_factor if preheat_factor is not None else 1.0
        planned = effective and bool(zone.get("preheat_minutes")) \
            and not (zone.get("is_summer") or zone.get("window_open"))
        areas["preheat_correction"] = _area(
            "applying" if planned and abs(factor - 1.0) > 0.01 else "ready",
            "" if abs(factor - 1.0) > 0.01 else "no_correction_needed", events=events,
            factor=round(factor, 2))

    if has_direct_valve:
        diag = valve or None
        hold_src = str((diag or {}).get("hold_source", ""))
        lead_src = str((diag or {}).get("lead_source", ""))
        windows = _i((diag or {}).get("windows"))
        recov = _i((diag or {}).get("recoveries"))
        trial = bool((diag or {}).get("trial_open"))
        areas["valve_holding"] = _adaptive_area(
            diag, applied=used["valve_holding"],
            reason=hold_src.partition(":")[2], windows=windows, trial=trial,
            hold_per_k=(diag or {}).get("hold_per_k"))
        areas["valve_anticipation"] = _adaptive_area(
            diag, applied=used["valve_anticipation"],
            reason=lead_src.partition(":")[2], windows=recov,
            lead_min=(diag or {}).get("lead_min"))
        if hold_src == "deterministic:unchanged":
            areas["valve_holding"]["reason"] = "no_correction_needed"
    else:
        areas["valve_holding"] = _area("not_applicable", "no_direct_valve")
        areas["valve_anticipation"] = _area("not_applicable", "no_direct_valve")

    if has_setpoint_trv:
        diag = setpoint or None
        reason = str((diag or {}).get("reason", ""))
        mode = (diag or {}).get("mode")
        areas["setpoint_regulation"] = _adaptive_area(
            diag, applied=used["setpoint_regulation"], reason=reason,
            windows=_i((diag or {}).get("windows")), last_end=str((diag or {}).get("last_end") or ""),
            trial=(diag or {}).get("phase") == "active" and not (diag or {}).get("applied")
            and not used["setpoint_regulation"],
            regulation=mode if mode in ("smooth", "pulse") else None,
            phase=(diag or {}).get("phase"))
        areas["setpoint_anticipation"] = _adaptive_area(
            diag, applied=used["setpoint_anticipation"],
            reason="" if (diag or {}).get("lead_confirmed")
            else "unconfirmed" if _i((diag or {}).get("recoveries")) else "learning",
            windows=_i((diag or {}).get("recoveries")), lead_min=(diag or {}).get("lead_min"))
    else:
        areas["setpoint_regulation"] = _area("not_applicable", "no_setpoint_trv")
        areas["setpoint_anticipation"] = _area("not_applicable", "no_setpoint_trv")

    if not outdoor_available:
        for key in ("valve_holding", "setpoint_regulation"):
            if areas[key]["state"] not in ("not_applicable", "applying"):
                areas[key] = {**areas[key], "limit": "no_outdoor_temperature"}

    if not learning_on:
        for a in areas.values():
            if a["state"] != "not_applicable":
                a["state"], a["reason"] = "disabled", "learning_off"
    elif not active_control:
        for a in areas.values():
            if a["state"] in ("applying", "ready", "candidate"):
                a["state"], a["reason"] = "disabled", "active_control_off"
    return areas


def build_learning_status(*, learning_on: bool, active_control: bool, summer: bool,
                          has_direct_valve: bool, has_setpoint_trv: bool, outdoor_available: bool,
                          zone: Mapping[str, Any], models: Mapping[str, Any],
                          gate: Mapping[str, str], valve: Optional[Mapping[str, Any]],
                          setpoint: Optional[Mapping[str, Any]], preheat_factor: Optional[float],
                          preheat_events: Mapping[str, int], application: Mapping[str, Any],
                          evidence: Optional[Mapping[str, str]] = None) -> dict[str, Any]:
    """The status block (see module docstring). Pure; malformed pieces read as no data.

    ``gate`` holds the evidence checks the control made last, ``evidence`` the same checks made now."""
    effective = learning_on and active_control
    room = dict(learning_on=learning_on, active_control=active_control, has_direct_valve=has_direct_valve,
                has_setpoint_trv=has_setpoint_trv, outdoor_available=outdoor_available, models=models,
                valve=valve, setpoint=setpoint, preheat_factor=preheat_factor, preheat_events=preheat_events)
    areas = _build_areas(
        **room, zone=zone, gate=gate,
        used={k: effective and v for k, v in applied_this_cycle(zone).items()})
    # The same areas without the last cycle: only these count for the percentage.
    learned = _build_areas(
        **room, zone={}, gate=_maturity_gate(models, gate if evidence is None else evidence),
        used=_usable(valve, setpoint))

    live = [a for a in areas.values() if a["state"] not in ("not_applicable", "disabled")]
    states = {a["state"] for a in live}
    if not learning_on:
        overall, why = "learning_disabled", "the Learning switch is off"
    elif not active_control:
        overall, why = "active_control_disabled", "Active Control is off: learning only observes"
    elif not live:
        overall, why = "unsupported", "nothing here can be learned and applied with these devices"
    else:
        order = (("applying", "applying"), ("candidate", "candidate_evaluation"),
                 ("ready", "mature_not_applied"), ("rolled_back", "rolled_back"),
                 ("ineffective", "ineffective"), ("suspended", "suspended"), ("stale", "stale_evidence"))
        overall = next((o for s, o in order if s in states), None)
        if overall is None:
            accepted = sum(_i(a.get("accepted_updates")) + _i(a.get("windows"))
                           + _i(a.get("events")) for a in areas.values())
            overall = "learning_in_progress" if accepted > 0 else "insufficient_evidence"
        why = ""
    scored = [a for a in learned.values() if a["state"] not in ("not_applicable", "disabled")]
    maturity = round(sum(_MATURITY.get(a["state"], 0.0) for a in scored) / len(scored), 1) if scored else 0.0

    def _count(key: str) -> int:
        return _i(application.get(key))

    eligible = _count("eligible_cycles")
    coverage = {
        "since_restart": True,
        "eligible_cycles": eligible,
        "cycles_applied": {k: _count(k) for k in ("valve_holding", "valve_anticipation",
                                                   "setpoint_regulation", "setpoint_anticipation",
                                                   "preheat")},
        "share_applied": None if eligible <= 0 else round(
            max(_count(k) for k in ("valve_holding", "valve_anticipation", "setpoint_regulation",
                                    "setpoint_anticipation", "preheat")) / eligible, 3),
    }
    efficiency = None
    sp = setpoint or {}
    if sp.get("commands_per_day") is not None and sp.get("baseline_commands_per_day") is not None:
        efficiency = {"commands_per_day": sp.get("commands_per_day"),
                      "baseline_commands_per_day": sp.get("baseline_commands_per_day"),
                      "recent_error_k": sp.get("recent_error_k"),
                      "recent_error_results": sp.get("recent_error_results"),
                      "recent_error_meaningful": sp.get("recent_error_meaningful"),
                      "baseline_error_k": sp.get("baseline_error_k")}
    limits = []
    if not outdoor_available:
        limits.append("no_outdoor_temperature")
    if summer:
        limits.append("summer_mode")
    return {
        "overall": overall,
        "overall_reason": why,
        "learning_switch": learning_on,
        "active_control": active_control,
        "maturity_pct": maturity,
        "maturity_meaning": "share of the areas that apply to this room that are mature",
        "areas": areas,
        "application": coverage,
        "command_efficiency": efficiency,
        "limits": limits,
    }
