"""What the heating is doing, as far as it is known: demand, command, report, inference.

Five different things are easily confused and are kept apart here:

  requested demand      what ThermoSmart's controller asks for (duty cycle, room below target)
  commanded             what ThermoSmart sent: a setpoint, or a valve position for a direct valve
  reported              what the devices say: ``hvac_action`` and, where a device offers it, a valve position
  configured limits     the opening and closing limits some TRVs expose (SONOFF TRVZB): they bound the
                        valve, they are not its position
  inferred activity     a conclusion from demand and report. It is never a measurement

Heat that reached the room is not measured by any of these and is reported as ``not_measured``. A
successful service call proves nothing about the device, and a reported activity is the device's claim.
The result contains no entity ids.
"""
from __future__ import annotations

from typing import Any

from .temperature_units import finite_float

SOURCE_REPORTED = "device_reported"
SOURCE_INFERRED = "inferred_from_demand"
SOURCE_UNKNOWN = "unknown"


def _percent(state: Any) -> float | None:
    """A position entity as percent of its own range, None when it has no usable range."""
    if state is None:
        return None
    value = finite_float(state.state)
    low = finite_float(state.attributes.get("min"))
    high = finite_float(state.attributes.get("max"))
    if value is None or low is None or high is None or high <= low:
        return None
    return round(max(0.0, min(100.0, (value - low) / (high - low) * 100.0)), 1)


def reported_hvac_action(hass: Any, climate_entities: list[str]) -> tuple[str | None, int, int]:
    """Aggregate the TRVs' own ``hvac_action``: heating if any device reports it.

    Returns (action or None when no device reports one, devices reporting, devices configured)."""
    action, reporting, total = None, 0, 0
    for entity_id in climate_entities:
        if not entity_id:
            continue
        total += 1
        state = hass.states.get(entity_id)
        value = state.attributes.get("hvac_action") if state is not None else None
        if not isinstance(value, str) or not value:
            continue
        reporting += 1
        if value == "heating":
            action = "heating"
        elif action is None:
            action = value
    return action, reporting, total


def build_heating_activity(coordinator: Any, cfg: dict, recommendation: dict) -> dict[str, Any]:
    """The activity block of a cycle (diagnostics and the climate entity's ``hvac_action``)."""
    hass = coordinator.hass
    climate = [c for c in cfg.get("climate_entities", []) if c]
    duty = finite_float(recommendation.get("tpi_duty_cycle"))
    current = finite_float(recommendation.get("current_temp"))
    target = finite_float(recommendation.get("effective_target"))
    if target is None:
        target = finite_float(recommendation.get("adjusted_target"))
    tolerance = finite_float(cfg.get("temp_tolerance"))
    tolerance = 0.5 if tolerance is None else tolerance
    below = None if current is None or target is None else current < target - tolerance
    demand = None
    if coordinator._active_control:
        demand = bool(below) if duty is None else (duty > 0.0 or bool(below))

    action, reporting, total = reported_hvac_action(hass, climate)
    direct = [c for c in climate if coordinator._direct_valve(c)]
    commanded: dict[str, Any] = {"kind": None}
    if coordinator._active_control and not recommendation.get("is_summer"):
        if direct and duty is not None:
            commanded = {"kind": "valve_position", "valve_pct": round(duty, 1)}
        elif recommendation.get("trv_setpoint") is not None:
            commanded = {"kind": "setpoint", "setpoint_c": recommendation.get("trv_setpoint")}

    valve_reports = [p for c in direct
                     if (p := _percent(hass.states.get(coordinator._auto_valve_map.get(c, "")))) is not None]
    limits = {}
    for climate_id in climate:
        entities = getattr(coordinator, "_auto_valve_limit_map", {}).get(climate_id) or {}
        for name, entity in entities.items():
            value = _percent(hass.states.get(entity))
            if value is not None:
                limits.setdefault(name, []).append(value)

    if action is not None:
        source, inferred = SOURCE_REPORTED, action == "heating"
    elif demand is not None and coordinator._active_control:
        source, inferred = SOURCE_INFERRED, demand
    else:
        source, inferred = SOURCE_UNKNOWN, None
    return {
        "requested_demand": {"active": demand, "duty_pct": None if duty is None else round(duty, 1),
                             "room_below_target": below},
        "commanded": commanded,
        "reported_hvac_action": action,
        "devices_reporting": reporting,
        "devices_total": total,
        "reported_valve_position_pct": round(max(valve_reports), 1) if valve_reports else None,
        "configured_valve_limits_pct": {k: round(max(v), 1) for k, v in limits.items()} or None,
        "heating": inferred,
        "heating_source": source,
        "delivered_heat": "not_measured",
    }
