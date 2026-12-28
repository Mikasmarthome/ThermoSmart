"""Zone-level view of what Learning does for this room (sensor attributes and diagnostics).

One place composes the status so the confidence sensor, the climate attribute and the diagnostics
export cannot disagree: they all read ``learning_status_snapshot``. What counts as applied is
taken from the cycle's own recommendation (what the controller actually used), never from stored
parameters alone. Session counters tell how many cycles since the last restart used each area.
"""
from __future__ import annotations

from typing import Any

from .learning.runtime.learning_status import applied_this_cycle, build_learning_status


class LearningStatusMixin:
    """Learning status part of the zone coordinator."""

    def _init_learning_status(self) -> None:
        self._learning_application: dict[str, int] = {}

    def _note_learning_application(self, recommendation: dict) -> None:
        """Count, per area, the cycles whose decision really used a learned parameter."""
        if not self._learning_effective() or recommendation.get("is_summer"):
            return
        counts = self._learning_application
        counts["eligible_cycles"] = counts.get("eligible_cycles", 0) + 1
        for key, flag in applied_this_cycle(recommendation).items():
            if flag:
                counts[key] = counts.get(key, 0) + 1

    def learning_status_snapshot(self) -> dict[str, Any]:
        """The status block of the zone (``learning_status.build_learning_status``). Never raises."""
        zone = (getattr(self, "data", None) or {}).get("zone") or {}
        cfg = self.zone_cfg
        climate = [c for c in cfg.get("climate_entities", []) if c]
        direct = [c for c in climate if self._direct_valve(c)]
        shadow = self._learning_shadow
        inputs: dict[str, Any] = {}
        if shadow is not None:
            try:
                inputs = shadow.learning_status_inputs_safe(zone.get("preheat_status"))
            except Exception:
                inputs = {}
        try:
            return build_learning_status(
                learning_on=self._learning_mode_enabled(cfg) and shadow is not None,
                active_control=bool(self._active_control),
                summer=bool(zone.get("is_summer")),
                has_direct_valve=bool(direct),
                has_setpoint_trv=len(direct) < len(climate),
                outdoor_available=zone.get("outdoor_temp") is not None,
                zone=zone,
                models=inputs.get("models") or {},
                gate=inputs.get("gate") or {},
                evidence=inputs.get("evidence"),
                valve=inputs.get("valve"),
                setpoint=inputs.get("setpoint"),
                preheat_factor=inputs.get("preheat_factor"),
                preheat_events=inputs.get("preheat_events") or {},
                application=self._learning_application,
            )
        except Exception:
            return {"overall": "unavailable", "overall_reason": "status_error", "areas": {},
                    "maturity_pct": 0.0}
