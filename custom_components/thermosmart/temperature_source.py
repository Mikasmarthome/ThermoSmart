"""Which temperature a TRV regulates on: its own sensor or a value supplied to it.

Integrations represent the same choice differently. This is the single place that knows the
documented representations, so source management, calibration, handover and restoration all
interpret a device the same way. An undocumented representation is not interpreted at all.

  select  ``internal`` / ``external``                        Aqara SRTS-A01 (Zigbee2MQTT)
  select  ``local_temperature`` / ``remote_temperature``     SONOFF TRVZB (Zigbee2MQTT)
  switch  ``off`` / ``on``                                   SONOFF TRVZB (ZHA)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .device_commands import async_device_command

# Documented option pairs of temperature-source selects: (device's own sensor, external).
SOURCE_OPTIONS = (
    ("internal", "external"),
    ("local_temperature", "remote_temperature"),
)
_SWITCH_PAIR = ("off", "on")
# The external source is still selected, but the device has fallen back to its own sensor
# because the supplied value stopped. It returns by itself with the next value.
SOURCE_FALLBACK = "remote_source_offline"


def option_pair(options: Any, pairs: tuple) -> tuple[str, str] | None:
    """The documented (own, external/manual) pair a select offers, else None."""
    offered = set(options or ())
    return next((p for p in pairs if offered.issuperset(p)), None)


@dataclass(frozen=True)
class TemperatureSource:
    """The device's own report of its temperature source."""

    entity_id: str
    own: str
    external: str
    state: str

    @property
    def known(self) -> bool:
        return self.state not in ("unavailable", "unknown")

    @property
    def is_own(self) -> bool:
        return self.state == self.own

    @property
    def is_external(self) -> bool:
        """External is selected and in use."""
        return self.state == self.external

    @property
    def fallen_back(self) -> bool:
        return self.state == SOURCE_FALLBACK


def read_source(hass: Any, entity_id: str | None) -> TemperatureSource | None:
    """The source behind ``entity_id``, or None if it has no documented representation."""
    state = hass.states.get(entity_id) if entity_id else None
    if state is None:
        return None
    pair = (_SWITCH_PAIR if entity_id.startswith("switch.")
            else option_pair(state.attributes.get("options"), SOURCE_OPTIONS))
    return TemperatureSource(entity_id, *pair, state.state) if pair else None


async def async_set_option(owner: Any, entity_id: str, option: str, **kwargs: Any) -> None:
    """Switch a select or switch entity to ``option`` (bounded, see device_commands)."""
    if entity_id.startswith("switch."):
        await async_device_command(
            owner, "switch", "turn_on" if option == "on" else "turn_off",
            {"entity_id": entity_id}, **kwargs)
    else:
        await async_device_command(
            owner, "select", "select_option",
            {"entity_id": entity_id, "option": option}, **kwargs)
