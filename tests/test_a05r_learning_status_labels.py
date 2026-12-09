"""A05-08: onset delay and afterheat change the pre-heating time, so the status must not call them
"evidence only"; heat loss really has no control effect and stays evidence only."""
from __future__ import annotations

from custom_components.thermosmart.learning.runtime.learning_status import build_learning_status


def _status(preheat_applied: bool, afterheat_confidence: float):
    models = {name: {"accepted_updates": 5, "confidence": c, "last_update_age_s": 60.0}
              for name, c in (("heat_rate", 0.8), ("onset_delay", 0.7),
                              ("afterheat", afterheat_confidence), ("heat_loss", 0.8))}
    zone = {"preheat_status": "valid" if preheat_applied else "", "preheat_minutes": 40 if preheat_applied else 0}
    return build_learning_status(
        learning_on=True, active_control=True, summer=False, has_direct_valve=False,
        has_setpoint_trv=True, outdoor_available=True, zone=zone, models=models, gate={}, valve=None,
        setpoint=None, preheat_factor=1.0, preheat_events={}, application={})["areas"]


def test_onset_and_afterheat_are_applying_when_the_preheat_uses_them():
    areas = _status(True, 0.8)
    assert areas["onset_delay"]["state"] == "applying"
    assert areas["afterheat"]["state"] == "applying"
    assert "evidence only" not in areas["afterheat"]["used_for"]


def test_afterheat_needs_confidence_to_count_as_applied():
    assert _status(True, 0.1)["afterheat"]["state"] != "applying"


def test_nothing_is_applying_without_an_applied_preheat():
    areas = _status(False, 0.8)
    assert areas["onset_delay"]["state"] != "applying" and areas["afterheat"]["state"] != "applying"


def test_heat_loss_stays_evidence_only():
    areas = _status(True, 0.8)
    assert areas["heat_loss"]["state"] == "ready" and areas["heat_loss"]["reason"] == "evidence_only"
