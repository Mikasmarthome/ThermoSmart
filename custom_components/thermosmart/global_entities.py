"""Zone-hosted global entities for installations without a system entry."""
from __future__ import annotations

from collections.abc import Callable

from homeassistant.config_entries import (
    SIGNAL_CONFIG_ENTRY_CHANGED,
    ConfigEntry,
    ConfigEntryChange,
    ConfigEntryState,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.entity import Entity
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .const import DOMAIN


@callback
def async_host_global_entity(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
    marker: str,
    factory: Callable[[], Entity],
) -> None:
    """Let this zone host a global entity, now or when its current host goes away.

    Exactly one loaded zone hosts it, recorded in ``hass.data[DOMAIN][marker]``.
    When the hosting zone is removed or disabled, another loaded zone takes over
    without being reloaded.
    """

    def _has_system_entry() -> bool:
        return any(
            e.data.get("entry_type") == "system"
            for e in hass.config_entries.async_entries(DOMAIN)
        )

    @callback
    def _release() -> None:
        hass.data[DOMAIN].pop(marker, None)

    @callback
    def _claim() -> None:
        if marker in hass.data[DOMAIN] or _has_system_entry():
            return
        hass.data[DOMAIN][marker] = True
        entry.async_on_unload(_release)
        async_add_entities([factory()])

    @callback
    def _on_entry_change(change: ConfigEntryChange, changed: ConfigEntry) -> None:
        if changed.domain != DOMAIN or changed.entry_id == entry.entry_id:
            return
        # Both signals arrive after the departing zone has released its marker.
        if change is ConfigEntryChange.REMOVED or (
            changed.disabled_by is not None
            and changed.state is ConfigEntryState.NOT_LOADED
        ):
            _claim()

    if _has_system_entry():
        return
    entry.async_on_unload(
        async_dispatcher_connect(hass, SIGNAL_CONFIG_ENTRY_CHANGED, _on_entry_change)
    )
    _claim()
