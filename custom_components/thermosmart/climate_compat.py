"""Temperature API of the climate entity, for Home Assistant before and after the native_* rename.

Newer Home Assistant versions deprecate ``_attr_temperature_unit`` and the ``current_temperature`` /
``target_temperature`` properties of a climate entity in favour of ``_attr_native_temperature_unit``,
``native_current_temperature`` and ``native_target_temperature`` (support ends in 2027.11). Older
versions, down to the supported minimum, know only the old names. The mixin provides exactly one
generation of names, chosen from what the installed ``ClimateEntity`` offers, so neither version
logs a deprecation and the minimum version does not change.
"""
from __future__ import annotations

from homeassistant.components.climate import ClimateEntity
from homeassistant.const import UnitOfTemperature


def has_native_temperature_api(entity_class: type = ClimateEntity) -> bool:
    return hasattr(entity_class, "native_current_temperature")


def build_temperature_mixin(native: bool) -> type:
    """A mixin whose host class implements ``_current_temperature_value`` and ``_target_temperature_value``."""
    if native:
        class _Native:
            _attr_native_temperature_unit = UnitOfTemperature.CELSIUS

            @property
            def native_current_temperature(self) -> float | None:
                return self._current_temperature_value()

            @property
            def native_target_temperature(self) -> float | None:
                return self._target_temperature_value()

        return _Native

    class _Legacy:
        _attr_temperature_unit = UnitOfTemperature.CELSIUS

        @property
        def current_temperature(self) -> float | None:
            return self._current_temperature_value()

        @property
        def target_temperature(self) -> float | None:
            return self._target_temperature_value()

    return _Legacy


TemperatureApi = build_temperature_mixin(has_native_temperature_api())
