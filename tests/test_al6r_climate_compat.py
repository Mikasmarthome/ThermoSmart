"""The climate entity offers exactly one generation of temperature names (HA native_* rename)."""
from __future__ import annotations

import pytest

from custom_components.thermosmart.climate import ThermoSmartClimate
from custom_components.thermosmart.climate_compat import build_temperature_mixin, has_native_temperature_api


class _Host:
    def _current_temperature_value(self):
        return 19.5

    def _target_temperature_value(self):
        return 21.0


def test_the_legacy_generation_uses_only_the_old_names():
    host = type("Host", (build_temperature_mixin(False), _Host), {})()
    assert host.current_temperature == 19.5 and host.target_temperature == 21.0
    assert host._attr_temperature_unit == "°C"
    assert not hasattr(host, "native_current_temperature")
    assert not hasattr(host, "_attr_native_temperature_unit")


def test_the_native_generation_uses_only_the_new_names():
    host = type("Host", (build_temperature_mixin(True), _Host), {})()
    assert host.native_current_temperature == 19.5 and host.native_target_temperature == 21.0
    assert host._attr_native_temperature_unit == "°C"
    assert not hasattr(host, "current_temperature")
    assert not hasattr(host, "_attr_temperature_unit")


def test_the_entity_matches_the_installed_home_assistant():
    native = has_native_temperature_api()
    names = ("native_current_temperature", "native_target_temperature") if native \
        else ("current_temperature", "target_temperature")
    for name in names:
        assert name in vars(next(c for c in ThermoSmartClimate.__mro__ if name in vars(c)))
    assert ("_attr_native_temperature_unit" in dir(ThermoSmartClimate)) is native
    assert "_current_temperature_value" in vars(ThermoSmartClimate)
