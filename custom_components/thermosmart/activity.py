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

from collections import deque
from datetime import datetime
import re
from typing import Any

from .temperature_units import finite_float

# About two hours of regular cycles. Kept in memory only.
DECISION_LOG_ENTRIES = 24

SOURCE_REPORTED = "device_reported"
SOURCE_INFERRED = "inferred_from_demand"
SOURCE_UNKNOWN = "unknown"


# How a switch for the device's own (PID) temperature control is called, whatever the device.
_DEVICE_PID_NAME = re.compile(
    r"(?:^|[._ ])(?:smart[_ ]temperature[_ ]control|pid(?:[_ ](?:control|mode|regulation))?)(?:_\d+)?$")


def is_device_pid_switch(entry: Any) -> bool:
    """Whether a registry entry is the switch of a thermostat's own PID control."""
    if not entry.entity_id.startswith("switch."):
        return False
    names = (entry.entity_id, getattr(entry, "translation_key", None), getattr(entry, "original_name", None))
    return any(isinstance(n, str) and _DEVICE_PID_NAME.search(n.strip().lower()) for n in names)


class DecisionLog:
    """The last control decisions of a zone, for the diagnostics. Nothing reads it to control anything."""

    def __init__(self) -> None:
        self._entries: deque[dict[str, Any]] = deque(maxlen=DECISION_LOG_ENTRIES)

    def add(self, ts: datetime, *, trigger: str, reason: str, target: Any, room: Any, setpoint: Any,
            last_sent: list[Any], command: str | None, valve_pct: Any = None) -> None:
        def rounded(value: Any) -> float | None:
            number = finite_float(value)
            return None if number is None else round(number, 2)

        entry = {"time": ts, "trigger": trigger, "reason": reason, "target_c": rounded(target),
                 "room_c": rounded(room), "setpoint_c": rounded(setpoint),
                 "trv_setpoints_c": [rounded(v) for v in last_sent]}
        if command is not None:
            entry["command"] = command
        if valve_pct is not None:
            entry["valve_pct"] = rounded(valve_pct)
        self._entries.append(entry)

    def snapshot(self) -> list[dict[str, Any]]:
        """Newest last."""
        return [dict(e) for e in self._entries]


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


def _heating_state(action: str | None, demand: bool | None) -> tuple[bool | None, str]:
    """(heating, where that comes from). A demand is only known under Active Control."""
    if action is not None:
        return action == "heating", SOURCE_REPORTED
    if demand is not None:
        return demand, SOURCE_INFERRED
    return None, SOURCE_UNKNOWN


def refresh_reported_action(hass: Any, climate_entities: list[str], zone: dict) -> bool:
    """Bring what the devices report in a zone's activity block up to date, for display only.

    Returns whether anything changed. The block is replaced, not edited: the entity's previous
    state still refers to the old one, and Home Assistant would see no difference."""
    old = zone.get("heating_activity")
    if not old:
        return False
    action, reporting, total = reported_hvac_action(hass, climate_entities)
    heating, source = _heating_state(action, old["requested_demand"]["active"])
    new = {**old, "reported_hvac_action": action, "devices_reporting": reporting,
           "devices_total": total, "heating": heating, "heating_source": source}
    if new == old:
        return False
    zone["heating_activity"] = new
    return True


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

    inferred, source = _heating_state(action, demand)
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
