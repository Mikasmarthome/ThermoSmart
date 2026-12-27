"""Summer mode detection and frost protection – ThermoSmart SeasonMixin."""
from __future__ import annotations

import asyncio
import logging

from .const import SUMMER_THRESHOLD, WINTER_THRESHOLD, TEMP_FROST_PROTECTION
from .device_commands import async_device_command
from .temperature_units import from_internal_temperature_c, to_internal_temperature_c

_LOGGER = logging.getLogger(__name__)


class SeasonMixin:
    """Sommer-Erkennung (rollierender Puffer bis zu 72h) und Frostschutz im Sommer."""

    def _update_summer_mode(self, weather_data: dict) -> None:
        """Sommer-Erkennung: rollierender Temperatur-Puffer oder globaler Sommer-Schalter."""
        # Globaler Override aktiv → bereits in set_summer_override() gesetzt
        if self._summer_override is not None:
            return

        prev_summer = self._is_summer

        outdoor = weather_data.get("temperature")
        if outdoor is None:
            return
        self._outdoor_temp_history.append(outdoor)

        if len(self._outdoor_temp_history) < 3:
            return

        avg = sum(self._outdoor_temp_history) / len(self._outdoor_temp_history)

        if avg >= SUMMER_THRESHOLD:
            self._is_summer = True
        elif avg <= WINTER_THRESHOLD:
            self._is_summer = False

        if self._is_summer != prev_summer:
            if self._is_summer and self._override is not None:
                _LOGGER.debug(
                    "ThermoSmart '%s': clearing manual override due to automatic summer mode",
                    self.zone_name,
                )
                self._override = None
                self._override_schedule_period = None
            _LOGGER.warning(
                "ThermoSmart '%s': season change – %s (72 h mean %.1f°C)",
                self.zone_name,
                "SUMMER – heating disabled" if self._is_summer else "WINTER – heating active",
                avg,
            )

    async def _apply_frost_protection(self, cfg: dict) -> None:
        """Im Sommer: TRVs auf Frostschutztemperatur (12°C) setzen.

        Fehler eines einzelnen TRVs (z. B. ZigBee-Dropout nach dem
        Verfügbarkeits-Check) brechen den Frostschutz der übrigen TRVs
        nicht ab. Jede Exception wird mit der zugehörigen Entity-ID
        geloggt; der Coordinator bleibt weiterhin funktionsfähig.
        """
        tasks: list = []
        task_ids: list[str] = []

        for entity_id in cfg.get("climate_entities", []):
            state = self.hass.states.get(entity_id)
            if not state or state.state in ("unavailable", "unknown"):
                continue
            current_setpoint = to_internal_temperature_c(self.hass, state.attributes.get("temperature"))
            if (not self.maintenance_return_due(entity_id, TEMP_FROST_PROTECTION, current_setpoint)
                    and current_setpoint is not None
                    and abs(current_setpoint - TEMP_FROST_PROTECTION) < 0.5):
                continue
            self._last_written_setpoints[entity_id] = TEMP_FROST_PROTECTION
            tasks.append(async_device_command(
                self, "climate", "set_temperature",
                {"entity_id": entity_id,
                 "temperature": from_internal_temperature_c(self.hass, TEMP_FROST_PROTECTION)},
                kind="season",
            ))
            task_ids.append(entity_id)

        if not tasks:
            return

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for entity_id, result in zip(task_ids, results):
            if isinstance(result, asyncio.CancelledError):
                raise result
            if isinstance(result, Exception):
                _LOGGER.warning(
                    "ThermoSmart '%s': frost protection for %s failed: %s",
                    self.zone_name, entity_id, result,
                )
