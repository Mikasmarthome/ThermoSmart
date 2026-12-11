"""Control-mode fields of the learning health and controller diagnostics."""
from __future__ import annotations

from custom_components.thermosmart.learning.runtime import (
    LearningRuntime, LearningRuntimeConfig, LearningRuntimeMode)
from tests.helpers_ha_runtime import attach_shadow, make_recording_coordinator


def test_health_reports_the_control_mode():
    rt = LearningRuntime(LearningRuntimeConfig(mode=LearningRuntimeMode.CONTROL, startup_grace_cycles=0),
                         clock=lambda: "2025-01-01T00:00:00+00:00")
    assert rt.health().control_enabled is True


async def test_controller_diagnostics_report_the_control_mode():
    sh = attach_shadow(make_recording_coordinator())  # SHADOW
    await sh.async_setup()
    assert sh.diagnostics()["control_enabled"] is False
