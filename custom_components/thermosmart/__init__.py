"""ThermoSmart – Self-learning, weather-aware heating control for Home Assistant.

Architektur:
  - Ein "system" Config-Eintrag: Globale Schalter (Sommer, Urlaub) – kein TRV nötig
  - Je ein "zone" Config-Eintrag pro Heizzone mit TRV-Steuerung und Lernalgorithmus

Modulstruktur:
  coordinator.py  – Hauptkoordinator (Update-Zyklus, Berechnung, Präsenz)
  trv_control.py  – TRV-Steuerung, Kalibrierung, Quirk-Management
  maintenance.py  – Wöchentliche Ventilübung
  season.py       – Sommer-Erkennung, Frostschutz
  window.py       – Fenstererkennung
  weather_engine.py – Wetterdaten und Außentemperatur-Korrektur
  learning/       – Lern-Runtime (Modelle, Speicher, Shadow-Controller)
  schedule.py     – reine Zeitplan-Auflösung
"""
from __future__ import annotations

import asyncio
import logging
import os

from homeassistant.components import persistent_notification
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_HOMEASSISTANT_STOP
from homeassistant.core import HassJob, HomeAssistant, callback
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import restore_state
from homeassistant.helpers.event import async_call_later
from homeassistant.helpers.start import async_at_started

from .const import (
    DOMAIN,
    PLATFORMS,
    CONF_WEATHER_ENTITY,
    CONF_OUTDOOR_TEMP_SENSOR,
    CONF_OUTDOOR_HUMIDITY_SENSOR,
    CONF_OUTDOOR_WIND_SENSOR,
    CONF_OUTDOOR_SOLAR_SENSOR,
    CONF_OUTDOOR_RAIN_SENSOR,
    DOMAIN_GLOBAL_SUMMER,
    CARD_FILENAME,
    CARD_URL_PATH,
    CARD_ASSET_VERSION,
    MISSING_ENTITY_REPORT_SECONDS,
)
from .coordinator import ThermoSmartCoordinator
from .handover import (
    async_hand_back_temperature_sources, async_lower_setpoints, notify_sources_unconfirmed,
)
from .learning.research_daily_schemas import CYCLE_GLOBAL_MODE
from .weather_engine import WeatherEngine

_LOGGER = logging.getLogger(__name__)

CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)

ZONE_PLATFORMS = PLATFORMS               # ["climate", "sensor", "switch", "select"]
SYSTEM_PLATFORMS = ["switch", "select"]  # System-Entry: globale Schalter + Sommer-Select


def _migrate_old_summer_switch(hass: HomeAssistant) -> None:
    """Entfernt veraltete Summer-Switch-Entity aus der HA Entity-Registry (Migration beta.23).

    In beta.23 wurde der globale Summer-Schalter (switch) durch einen dreistufigen
    Select (Automatic / On / Off) ersetzt. Die alte Switch-Entity mit unique_id
    DOMAIN_GLOBAL_SUMMER wird einmalig pro Session automatisch aus der Registry entfernt,
    damit keine verwaiste "unavailable"-Entity zurückbleibt.
    """
    from homeassistant.helpers import entity_registry as er  # lokaler Import – vermeidet Zyklen
    entity_reg = er.async_get(hass)
    old_entity_id = entity_reg.async_get_entity_id("switch", DOMAIN, DOMAIN_GLOBAL_SUMMER)
    if old_entity_id:
        entity_reg.async_remove(old_entity_id)
        _LOGGER.info(
            "ThermoSmart: migration beta.23 – "
            "removed old summer switch entity '%s' from the registry",
            old_entity_id,
        )


async def _async_register_card(hass: HomeAssistant) -> None:
    """Serve the bundled Lovelace card and register it as a frontend module URL.

    Registration is idempotent and retryable. Two independent, non-fatal steps:

    1. Static path: custom_components/thermosmart/www/thermosmart-card.js is
       exposed at CARD_URL_PATH via the async, non-blocking HA 2024.x static
       path API (StaticPathConfig) — no synchronous file I/O on the event loop.
    2. Frontend module URL: add_extra_js_url() registers the same URL so every
       dashboard loads it automatically, in both storage-mode and YAML-mode —
       no .storage/lovelace_resources entry is written or managed. The helper
       stores URLs in a set, so calling it again (e.g. a second HA session)
       never creates a duplicate <script> tag.

    A `?v=<CARD_ASSET_VERSION>` query string on the frontend URL only busts the browser
    cache after a ThermoSmart update; it does not affect static-path routing
    (aiohttp matches on path, not query string), so it is safe to combine
    with cache_headers=True on the static route itself.
    """
    hass.data.setdefault(DOMAIN, {})
    card_state = hass.data[DOMAIN]
    if card_state.get("card_registered"):
        return

    www_dir = os.path.join(os.path.dirname(__file__), "www")
    card_path = os.path.join(www_dir, CARD_FILENAME)

    if not card_state.get("card_static_registered"):
        try:
            from homeassistant.components.http import StaticPathConfig
            await hass.http.async_register_static_paths([
                StaticPathConfig(CARD_URL_PATH, card_path, True)
            ])
            card_state["card_static_registered"] = True
        except Exception as err:  # http component missing/unavailable is non-fatal
            _LOGGER.warning("ThermoSmart: card static path registration skipped: %s", err)
            return

    if not card_state.get("card_frontend_registered"):
        try:
            from homeassistant.components.frontend import add_extra_js_url
            add_extra_js_url(hass, f"{CARD_URL_PATH}?v={CARD_ASSET_VERSION}")
            card_state["card_frontend_registered"] = True
        except Exception as err:  # frontend component missing/unavailable is non-fatal
            _LOGGER.warning("ThermoSmart: card frontend registration skipped: %s", err)
            return

    card_state["card_registered"] = True


async def async_setup(hass: HomeAssistant, config: dict) -> bool:
    """Register the bundled card before config entries are loaded."""
    hass.data.setdefault(DOMAIN, {})
    await _async_register_card(hass)
    return True


def _restored_learning_switch_state(hass: HomeAssistant, entry: ConfigEntry) -> bool | None:
    """Learning switch state from the previous run, or None if there is none.

    The switch entity is only created after the first coordinator refresh, so
    its own restore would come too late for the first control cycle after a
    start. Both read the same Home Assistant restore data, so the zone starts in
    the state the switch is about to report.
    """
    entity_id = er.async_get(hass).async_get_entity_id(
        "switch", DOMAIN, f"{entry.entry_id}_learning"
    )
    if entity_id is None:
        return None
    data = restore_state.async_get(hass)
    # Home Assistant 2026.12 indexes stored states by registry entry and offers
    # an accessor; earlier versions only have the mapping by entity_id.
    lookup = getattr(data, "async_get_stored_state", None)
    stored = lookup(entity_id) if lookup is not None else data.last_states.get(entity_id)
    if stored is None:
        return None
    return stored.state.state == "on"


# Configuration keys naming entities a zone reads or controls: (key, label, note in the warning)
_CHECKED_ENTITIES = (
    (CONF_OUTDOOR_TEMP_SENSOR,     "outdoor temperature sensor", " – value is ignored"),
    (CONF_OUTDOOR_HUMIDITY_SENSOR, "outdoor humidity sensor",    " – value is ignored"),
    (CONF_OUTDOOR_WIND_SENSOR,     "wind sensor",                " – value is ignored"),
    (CONF_OUTDOOR_SOLAR_SENSOR,    "solar sensor",               " – value is ignored"),
    (CONF_OUTDOOR_RAIN_SENSOR,     "rain sensor",                " – value is ignored"),
    ("temp_sensors",     "room temperature sensor", ""),
    ("humidity_sensors", "room humidity sensor",    ""),
    ("window_sensors",   "window sensor",           ""),
    ("climate_entities", "climate entity (TRV)",    ""),
)
_MISSING_ENTITY_CHECK = "missing_entity_check"


class _MissingEntityCheck:
    """Report configured entities that do not exist, once each for all waiting zones.

    While Home Assistant starts, most entities are created after the zones are loaded. The
    check therefore waits, and all zones loaded in the meantime share it. Log only.
    """

    def __init__(self, hass: HomeAssistant) -> None:
        self._hass = hass
        self._zones: dict[str, dict] = {}       # entry id -> configuration
        self._unsubs: list = []

    @callback
    def async_add(self, entry_id: str, cfg: dict) -> None:
        self._zones[entry_id] = cfg
        self._cancel()
        self._unsubs.append(async_at_started(self._hass, self._start_wait))

    @callback
    def async_remove(self, entry_id: str) -> None:
        self._zones.pop(entry_id, None)
        if not self._zones:
            self._cancel()

    @callback
    def _cancel(self) -> None:
        while self._unsubs:
            self._unsubs.pop()()

    @callback
    def _start_wait(self, _hass: HomeAssistant) -> None:
        self._unsubs.append(async_call_later(
            self._hass, MISSING_ENTITY_REPORT_SECONDS,
            HassJob(self._report, "thermosmart missing entity check", cancel_on_shutdown=True),
        ))

    @callback
    def _report(self, _now) -> None:
        self._unsubs.clear()
        zones, self._zones = self._zones, {}
        missing: dict[str, tuple[str, str, list[str]]] = {}
        for cfg in zones.values():
            name = f"'{cfg.get('name', '?')}'"
            for key, label, note in _CHECKED_ENTITIES:
                configured = cfg.get(key) or []
                for entity_id in [configured] if isinstance(configured, str) else configured:
                    if not entity_id or self._hass.states.get(entity_id) is not None:
                        continue
                    names = missing.setdefault(entity_id, (label, note, []))[2]
                    if name not in names:
                        names.append(name)
        for entity_id, (label, note, names) in missing.items():
            _LOGGER.warning("ThermoSmart %s: %s '%s' not found%s",
                            ", ".join(names), label, entity_id, note)


# Upper bound for the Learning flush during entry unload. Home Assistant bounds
# its own shutdown stages but not the unload of a single entry.
LEARNING_UNLOAD_TIMEOUT_SECONDS: float = 30
_UNFINISHED_UNLOADS = "unfinished_learning_unloads"
_LEFT_ELEVATED = "left_elevated_setpoints"      # entry id -> {climate entity: ordinary setpoint}
_LEFT_SOURCES = "left_temperature_sources"      # entry id -> {"release": {...}, "check": {...}}


def _listen_stop(hass: HomeAssistant, handler):
    """Run ``handler`` once when Home Assistant stops. Returns a safe unsubscribe."""
    fired = False

    async def _on_stop(event) -> None:
        nonlocal fired
        fired = True
        await handler(event)

    unsub = hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STOP, _on_stop)

    @callback
    def _remove() -> None:
        # A one-time listener removes itself when it fires; removing it a
        # second time makes Home Assistant log an error.
        if not fired:
            unsub()

    return _remove


async def _async_unload_learning(hass: HomeAssistant, entry_id: str, shadow) -> None:
    """Flush and unload Learning without letting storage block the entry forever.

    A write that is still running is never cancelled (the storage thread would
    keep going and a later write could overlap it). It is left to finish, and
    until it has, a new runtime for this zone must not write.
    """
    task = hass.async_create_task(shadow.async_unload())
    done, _ = await asyncio.wait({task}, timeout=LEARNING_UNLOAD_TIMEOUT_SECONDS)
    if done:
        task.result()
        return
    hass.data[DOMAIN].setdefault(_UNFINISHED_UNLOADS, {})[entry_id] = task
    _LOGGER.warning(
        "ThermoSmart: Learning data not confirmed saved after %s s; "
        "unload continues and the write keeps running",
        LEARNING_UNLOAD_TIMEOUT_SECONDS,
    )


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    hass.data.setdefault(DOMAIN, {})
    cfg = {**entry.data, **entry.options}

    # Einmalige Migration pro HA-Session: alte Summer-Switch-Entity entfernen (beta.23)
    if "summer_switch_migrated" not in hass.data[DOMAIN]:
        hass.data[DOMAIN]["summer_switch_migrated"] = True
        _migrate_old_summer_switch(hass)

    # Retry if early integration setup could not register the card yet.
    await _async_register_card(hass)

    # ── System-Entry: nur globale Schalter, kein Coordinator ────────
    if cfg.get("entry_type") == "system":
        hass.data[DOMAIN][entry.entry_id] = {"type": "system"}
        await hass.config_entries.async_forward_entry_setups(entry, SYSTEM_PLATFORMS)

        _LOGGER.info("ThermoSmart system loaded (global switches)")
        return True

    # ── Zone-Entry: vollständiger Coordinator ───────────────────────
    # Heating failures are no longer notified: close a notification left by an earlier version.
    persistent_notification.async_dismiss(hass, f"thermosmart_heating_failure_{entry.entry_id}")

    def _sensor(key: str) -> str | None:
        return cfg.get(key) or None

    weather_engine = WeatherEngine(
        hass,
        cfg.get(CONF_WEATHER_ENTITY) or "weather.home",
        outdoor_temp_sensor=_sensor(CONF_OUTDOOR_TEMP_SENSOR),
        outdoor_humidity_sensor=_sensor(CONF_OUTDOOR_HUMIDITY_SENSOR),
        outdoor_wind_sensor=_sensor(CONF_OUTDOOR_WIND_SENSOR),
        outdoor_solar_sensor=_sensor(CONF_OUTDOOR_SOLAR_SENSOR),
        outdoor_rain_sensor=_sensor(CONF_OUTDOOR_RAIN_SENSOR),
    )

    # Learning switch state restored from the last run. Applied to the
    # coordinator (the single runtime owner) BEFORE the first refresh, so the
    # first control cycle already sees the correct effective-learning state —
    # the switch entity itself is created only after setup. The config flag is
    # combined with this switch inside coordinator._learning_mode_enabled().
    restored_switch = _restored_learning_switch_state(hass, entry)

    check = hass.data[DOMAIN].setdefault(_MISSING_ENTITY_CHECK, _MissingEntityCheck(hass))
    check.async_add(entry.entry_id, cfg)
    entry.async_on_unload(lambda: check.async_remove(entry.entry_id))

    coordinator = ThermoSmartCoordinator(
        hass, entry,
        weather_engine=weather_engine,
    )
    if restored_switch is not None:
        coordinator.set_learning_switch(restored_switch)
    await coordinator.async_config_entry_first_refresh()

    # Apply global overrides that were already restored by the system entry
    # before this zone loaded (race condition fix: system entry may load first).
    _SUMMER_OPT_MAP: dict[str, bool | None] = {"automatic": None, "on": True, "off": False}
    _needs_refresh = False
    if hass.data[DOMAIN].get("global_vacation_override"):
        coordinator.set_vacation_override(True)
        _needs_refresh = True
    _summer_opt = hass.data[DOMAIN].get("global_summer_override")
    if _summer_opt is not None:
        coordinator.set_summer_override(_SUMMER_OPT_MAP.get(_summer_opt))
        _needs_refresh = True
    if _needs_refresh:
        coordinator.note_cycle_trigger(CYCLE_GLOBAL_MODE)
        await coordinator.async_request_refresh()

    await coordinator.async_detect_device_entities()
    coordinator.setup_event_listeners()
    entry.async_on_unload(coordinator.cleanup_event_listeners)
    hass.data[DOMAIN].get(_LEFT_ELEVATED, {}).pop(entry.entry_id, None)
    hass.data[DOMAIN].get(_LEFT_SOURCES, {}).pop(entry.entry_id, None)

    async def _release_valves_on_stop(_event) -> None:
        # Without Home Assistant a directly controlled valve would keep its opening.
        if coordinator.maintenance_open():
            coordinator.async_begin_shutdown()
            await coordinator.async_leave_maintenance()
        if coordinator.direct_valves():
            coordinator.async_begin_shutdown()
            await coordinator.async_release_valves()

    entry.async_on_unload(_listen_stop(hass, _release_valves_on_stop))

    entry_store: dict = {
        "coordinator": coordinator,
        "weather_engine": weather_engine,
    }
    hass.data[DOMAIN][entry.entry_id] = entry_store

    # ── Learning learning runtime (supports adaptive control) ─────────
    # The runtime is started with CONTROL capability, but its EFFECTIVE
    # behavior each cycle is gated by the two user-visible switches (Learning,
    # Active Control) via ControlAdaptationMode.derive() in coordinator.py:
    # Active Control OFF -> shadow-only (observe/learn, no service calls);
    # Active Control ON + Learning OFF -> deterministic TPI-only control;
    # Active Control ON + Learning ON -> adaptive control.
    # Setup failure here must never fail the zone or affect heating.
    try:
        from .learning.runtime.ha_integration import LearningShadowController
        from .learning.runtime.lifecycle import LearningRuntimeMode

        learning_shadow = LearningShadowController(
            hass, entry.entry_id,
            clock=coordinator._clock,
            mode=LearningRuntimeMode.CONTROL,
        )
        previous = hass.data[DOMAIN].get(_UNFINISHED_UNLOADS, {}).get(entry.entry_id)
        from .learning.runtime.write_guard import in_flight_keys, reopen_keys
        from .learning.storage.naming import zone_segment as _segment
        # A zone re-created with the id of a removed one may write again (unless a write
        # of the removed zone is still running; then its keys stay closed).
        reopen_keys(hass, entry.entry_id, _segment(entry.entry_id))
        if (previous is not None and not previous.done()) or in_flight_keys(
                hass, entry.entry_id, _segment(entry.entry_id)):
            # An earlier session's write to one of this zone's stores is still running:
            # it may still change what is on disk, so this session must not write over it.
            learning_shadow.block_all_persistence("previous_write_pending")
        await learning_shadow.async_setup()
        coordinator.attach_learning_shadow(learning_shadow)
        entry_store["learning_shadow"] = learning_shadow
        # Flush dirty Learning state on a full Home Assistant shutdown (a STOP that
        # never calls async_unload_entry). The flush goes through async_flush ->
        # PersistenceOrchestrator, so the L2 write-safety gate still applies — a session that
        # blocked writes after a failed/incompatible load will NOT flush (no new overwrite
        # path). async_listen_once auto-unsubscribes after firing, and registering the
        # unsubscribe via entry.async_on_unload removes the listener on unload/reload — so
        # there is no listener leak and no duplicate/conflicting save across reload or
        # between unload and shutdown. A single awaited flush bounds the shutdown delay.
        async def _async_flush_learning_on_stop(_event) -> None:
            try:
                await learning_shadow.async_flush()
            except Exception:  # shutdown flush is best-effort; never block HA stop
                pass

        entry.async_on_unload(_listen_stop(hass, _async_flush_learning_on_stop))
        # NOTE: the flush/unload happens via the awaited call in async_unload_entry
        # (block-on-finish), never as a fire-and-forget task, so pending state is
        # guaranteed written by the time the unload completes.
        _LOGGER.debug(
            "ThermoSmart: Learning runtime attached; effective adaptation is "
            "gated by Learning and Active Control switches"
        )
    except Exception as err:  # learning is strictly optional; setup failure is non-fatal
        _LOGGER.warning("ThermoSmart: Learning Engine setup skipped: %s", type(err).__name__)

    await hass.config_entries.async_forward_entry_setups(entry, ZONE_PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(_async_update_listener))

    _LOGGER.info(
        "ThermoSmart zone '%s' loaded – the effective adaptation mode is derived each cycle "
        "from the Learning and Active Control switches",
        cfg.get("name", entry.entry_id),
    )
    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    cfg = {**entry.data, **entry.options}
    platforms = SYSTEM_PLATFORMS if cfg.get("entry_type") == "system" else ZONE_PLATFORMS

    # Best-effort restore of temperature_sensor selects before entity teardown
    coordinator = None
    if cfg.get("entry_type") != "system":
        entry_data = hass.data.get(DOMAIN, {}).get(entry.entry_id, {})
        if coordinator := entry_data.get("coordinator"):
            # End a running valve maintenance and give the setpoints back first (guarded: must
            # never block the unload, and a run must never outlive its entry).
            try:
                await coordinator.async_leave_maintenance()
            except Exception as err:
                _LOGGER.warning("ThermoSmart '%s': valve maintenance not ended: %s",
                                coordinator.zone_name, err)
            # From here on only what gives control back may reach devices.
            elevated = coordinator.elevated_setpoints()
            # A source the user selected but ThermoSmart supplies is left only when the zone goes for
            # good (disabled or removed), never on a reload.
            release = coordinator.temperature_sources_to_hand_back()
            coordinator.async_begin_shutdown()
            check = await coordinator._async_restore_temp_source()
            await coordinator.async_release_valves()
            # A reload takes over again at once. A zone that is disabled or removed does not
            # come back, so its boosted setpoints are taken back (see async_remove_entry).
            if entry.disabled_by is not None:
                await async_lower_setpoints(hass, elevated)
                unconfirmed = await async_hand_back_temperature_sources(hass, release, check)
                if unconfirmed:
                    notify_sources_unconfirmed(hass, entry.entry_id, coordinator.zone_name, unconfirmed)
            else:
                hass.data[DOMAIN].setdefault(_LEFT_ELEVATED, {})[entry.entry_id] = elevated
                hass.data[DOMAIN].setdefault(_LEFT_SOURCES, {})[entry.entry_id] = {
                    "release": release, "check": check, "zone": coordinator.zone_name}
        # flush + unload the Learning learning runtime (guarded)
        if learning_shadow := entry_data.get("learning_shadow"):
            try:
                await _async_unload_learning(hass, entry.entry_id, learning_shadow)
            except Exception:  # never block unload on learning
                pass

    if unload_ok := await hass.config_entries.async_unload_platforms(entry, platforms):
        hass.data[DOMAIN].pop(entry.entry_id, {})
    elif coordinator is not None:
        coordinator.async_abort_shutdown()
    return unload_ok


async def _async_purge_learning_zone_storage(
    hass: HomeAssistant, entry_id: str, *, last_zone: bool
) -> None:
    """Delete all Learning storage for one removed zone.

    On the last remaining zone, also removes the shared store left behind by
    earlier versions (``thermosmart_learning_data``, written by the learning
    engine that no longer exists). It is zone-independent, so it is only ever
    removed once no ThermoSmart zone remains at all. Only ever
    called from ``async_remove_entry`` (real removal) — never from
    ``async_unload_entry`` (reload/restart/unload must never lose data).
    Best-effort: a failure here is logged but never raised further up.
    """
    from homeassistant.helpers.storage import Store as _HAStore

    from .const import STORAGE_KEY, STORAGE_VERSION
    from .learning.reset import async_purge_zone_storage
    from .learning.runtime.ha_store import HomeAssistantStoreAdapter
    from .learning.storage.stores import HomeAssistantStoreFactory

    from .learning.runtime.write_guard import close_keys
    from .learning.storage.naming import zone_segment as _segment_for_close

    # No new write for this zone from now on, and a write that is still running is
    # followed by one more delete so it cannot bring the file back.
    close_keys(hass, entry_id, _segment_for_close(entry_id))
    factory = HomeAssistantStoreFactory(hass)
    result = await async_purge_zone_storage(factory, entry_id)
    if result.errors:
        _LOGGER.warning(
            "ThermoSmart: learning storage cleanup for zone %s partly failed: %s",
            entry_id, result.errors,
        )

    # Same hash the shadow controller uses to key its store (ha_integration.py's
    # _zone_segment(), which now delegates to this same consolidated helper).
    # naming.py is already pulled in transitively via storage.stores above —
    # importing it directly here still avoids any dependency on the heavier
    # live runtime module (ha_integration.py), matching the original intent.
    from .learning.storage.naming import zone_segment as _zone_segment_fn
    zone_segment = _zone_segment_fn(entry_id)
    await HomeAssistantStoreAdapter(hass, zone_segment).async_delete()

    if last_zone:
        await _HAStore(hass, STORAGE_VERSION, STORAGE_KEY).async_remove()


async def async_remove_entry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Lerndaten der entfernten Zone sofort bereinigen.

    Wird von HA aufgerufen NACHDEM die Zone vollständig aus config_entries entfernt
    wurde – zu diesem Zeitpunkt ist die zone_id bereits aus dem Entry-Register verschwunden,
    sodass prune_orphaned_zones sie korrekt als verwaist erkennt.

    Only ever called on REAL removal — never on unload/reload/restart, which
    must never delete learning/support/research storage.
    """
    if entry.data.get("entry_type") == "system":
        return

    elevated = hass.data.get(DOMAIN, {}).get(_LEFT_ELEVATED, {}).pop(entry.entry_id, None)
    if elevated:
        await async_lower_setpoints(hass, elevated)
    sources = hass.data.get(DOMAIN, {}).get(_LEFT_SOURCES, {}).pop(entry.entry_id, None)
    if sources and (sources["release"] or sources["check"]):
        unconfirmed = await async_hand_back_temperature_sources(hass, sources["release"], sources["check"])
        if unconfirmed:
            notify_sources_unconfirmed(hass, entry.entry_id, sources["zone"], unconfirmed)

    active_zone_ids = {
        e.entry_id
        for e in hass.config_entries.async_entries(DOMAIN)
        if e.data.get("entry_type") != "system"
    }

    try:
        await _async_purge_learning_zone_storage(
            hass, entry.entry_id, last_zone=not active_zone_ids
        )
    except Exception as err:
        _LOGGER.warning(
            "ThermoSmart: zone '%s' learning storage cleanup failed: %s",
            entry.data.get("name", entry.entry_id), type(err).__name__,
        )

    _LOGGER.info(
        "ThermoSmart: zone '%s' removed – learning data cleaned up",
        entry.data.get("name", entry.entry_id),
    )


async def _async_update_listener(hass: HomeAssistant, entry: ConfigEntry) -> None:
    if {**entry.data, **entry.options}.get("entry_type") != "system":
        _LOGGER.info(
            "ThermoSmart '%s': Options updated — reloading entry",
            entry.data.get("name", entry.entry_id),
        )
        try:
            await hass.config_entries.async_reload(entry.entry_id)
        except Exception as err:
            _LOGGER.error(
                "ThermoSmart '%s': Reload after options update failed: %s",
                entry.data.get("name", entry.entry_id), err,
            )
