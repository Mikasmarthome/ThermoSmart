"""Controlled device handover when Active Control is switched off.

ThermoSmart drives a setpoint TRV with a temporarily raised setpoint, and for the end of
a recovery with one below the target. Switching Active Control off must not leave that
control signal on the device, because nothing would ever correct it. The handover replaces
it ONCE by the ordinary target, and then ThermoSmart sends nothing more.

Contract
  * Runs inside a regular, serialized control cycle with Active Control off, so it
    can neither overlap nor be overtaken by a command of an earlier cycle. A command
    that is still running on a device keeps that device blocked (device_commands).
  * A device at or below the ordinary target is untouched, unless it still holds the lower
    setpoint ThermoSmart itself sent for this very target.
  * An open window keeps the window setpoint, summer keeps the frost setpoint.
  * Bounded: at most HANDOVER_MAX_ATTEMPTS per device. Afterwards the device is
    reported as incomplete; there is no endless retry with Active Control off.
  * Switching Active Control on again supersedes a pending handover immediately.
  * A temperature source is returned to the device's own sensor first when ThermoSmart
    selected it. A source selected by the user is returned only if the user has declared
    that ThermoSmart manages the source (``manage_temp_source``) AND ThermoSmart supplied
    the reading AND nothing points to another supplier. A matching value alone proves
    nothing: another supplier may send the same one. Otherwise the source is reported.
  * A directly controlled valve is returned to the device's automatic mode where the
    device documents one. A position is never invented: neither 0 nor 100 % is safe.
  * What was changed on a select or switch entity is remembered and put back when Active
    Control is switched on again.
  * Unload and Home Assistant stop: a directly controlled valve goes back to its automatic
    mode, because it would otherwise keep its opening for as long as nobody controls it.
    Disabling or removing the zone also takes back a boosted setpoint, once.
  * An accepted service call is not a confirmation. Only the device's own report is.
  * A handover interrupted by a restart or reload is resumed with a new, equally bounded
    budget (``handover_persist`` / ``handover_restore``, stored with the switch state). The
    stored state is written to disk when a handover starts and ends, not only periodically.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

from homeassistant.core import callback
from homeassistant.helpers import restore_state
from homeassistant.helpers.event import async_call_later
from homeassistant.helpers.translation import async_get_translations

from .const import (
    CONF_MANAGE_TEMP_SOURCE, CONF_WINDOW_OPEN_TEMP, DOMAIN, TEMP_FROST_PROTECTION, WINDOW_OPEN_SETPOINT,
)
from .device_commands import (
    DeviceCommandPending, async_device_command, is_command_running, is_dispatch_revoked,
    is_shutting_down,
)
from .learning.research_daily_schemas import CYCLE_HANDOVER, CYCLE_MAINTENANCE
from .temperature_source import async_set_option, option_pair, read_source
from .temperature_units import (
    finite_float, from_internal_temperature_c, to_internal_temperature_c,
)
from .trv_control import VALVE_MODE_OPTIONS

_LOGGER = logging.getLogger(__name__)

HANDOVER_MAX_ATTEMPTS = 3
HANDOVER_RETRY_SECONDS = 30
# A device counts as elevated only above this margin (covers 0.1 °C rounding).
HANDOVER_TOLERANCE_C = 0.1
# A handover whose cycles never get to run (no data) must not linger for hours.
HANDOVER_MAX_AGE = timedelta(minutes=15)

# Per-device result
CONFIRMED = "confirmed"                # device reports an ordinary setpoint
PENDING = "pending"                    # command accepted, device has not reported it yet
FAILED = "failed"                      # command failed or timed out (outcome unknown)
UNAVAILABLE = "unavailable"            # device not reachable
BLOCKED = "blocked"                    # an earlier command to the device is still running
NOT_CONTROLLED = "not_controlled"      # observe-only profile / no single setpoint
# Aspects that were not handed over. "unsupported" = no known way on this device,
# "failed" = the command failed, "unconfirmed" = accepted but never reported.
VALVE_UNSUPPORTED = "valve_release_unsupported"
VALVE_FAILED = "valve_release_failed"
VALVE_UNCONFIRMED = "valve_release_unconfirmed"
EXTERNAL_UNSUPPORTED = "external_temperature_unsupported"
EXTERNAL_UNCLEAR = "external_temperature_supplier_unclear"
SOURCE_FAILED = "temperature_source_failed"
SOURCE_UNCONFIRMED = "temperature_source_unconfirmed"
_RETRYABLE = (VALVE_FAILED, VALVE_UNCONFIRMED, SOURCE_FAILED, SOURCE_UNCONFIRMED)

# How far the device's report may differ from the value written, beyond half its step.
_SUPPLY_ECHO_MARGIN_C = 0.03
# Evidence of another supplier is forgotten after this time without new evidence.
_FOREIGN_MEMORY = timedelta(hours=24)
# A restart may resume an interrupted handover this often.
HANDOVER_MAX_RESUMES = 2


_FINAL = (CONFIRMED, NOT_CONTROLLED)


async def async_lower_setpoints(hass: Any, setpoints: dict[str, float]) -> None:
    """One command per device that ThermoSmart leaves for good (zone disabled or removed)."""
    owner = SimpleNamespace(hass=hass)
    results = await asyncio.gather(*[
        async_device_command(owner, "climate", "set_temperature", {
            "entity_id": entity, "temperature": from_internal_temperature_c(hass, value)},
            kind="handover")
        for entity, value in setpoints.items()], return_exceptions=True)
    for entity, result in zip(setpoints, results):
        if isinstance(result, BaseException):
            _LOGGER.warning("ThermoSmart: %s keeps a temporary setpoint, please check it: %s",
                            entity, result)


# A removed or disabled zone: how long the device's report is awaited after a source change.
SOURCE_HANDBACK_WAIT_SECONDS = 5


async def async_hand_back_temperature_sources(
    hass: Any, release: dict[str, dict], check: dict[str, dict],
) -> list[str]:
    """Return the temperature source of devices a removed or disabled zone leaves, and say what is open.

    ``release``: sources ThermoSmart did not select but demonstrably supplies (the user declared
    ``manage_temp_source``): one command each. ``check``: sources ThermoSmart returned during the unload:
    one more command if the device does not report its own sensor yet. Success is only the device's own
    report of the source (Home Assistant's state, not proof of what the radiator valve does). Bounded:
    one command and ``SOURCE_HANDBACK_WAIT_SECONDS`` of waiting per source. Returns the selects that are
    not confirmed on the device's own sensor; nothing is invented and no value is written.
    """
    owner = SimpleNamespace(hass=hass)
    todo = {**check, **release}
    for select, info in todo.items():
        state = hass.states.get(select)
        if state is not None and state.state == info["own"]:
            continue
        if state is None or state.state in ("unavailable", "unknown"):
            continue                                    # nothing to command; reported below
        try:
            await async_set_option(owner, select, info["own"], kind="handover")
        except Exception as err:                        # refused, timed out, device unreachable
            _LOGGER.warning("ThermoSmart: %s could not be set to its own sensor: %s", select, err)
    unconfirmed: list[str] = []
    for waited in range(SOURCE_HANDBACK_WAIT_SECONDS + 1):
        unconfirmed = [s for s, info in todo.items()
                       if getattr(hass.states.get(s), "state", None) != info["own"]]
        if not unconfirmed or waited == SOURCE_HANDBACK_WAIT_SECONDS:
            break
        await asyncio.sleep(1)
    return unconfirmed


# English texts of the notifications, used when the translations cannot be loaded: these messages
# ask the user to act, so they must not get lost. Same wording as "exceptions" in strings.json.
_NOTIFICATION_TEXTS: dict[str, str] = {
    "notify_source_title": (
        "ThermoSmart: please check the temperature source"),
    "notify_source": (
        "Zone **{zone}** was removed or disabled, but these devices did not report that they use "
        "their own temperature sensor again: {devices}.\n\nA thermostat that still uses the external "
        "temperature input keeps regulating on the last temperature ThermoSmart sent. Please switch "
        "its temperature source to the internal sensor yourself. A reported state is what Home "
        "Assistant knows about the device, not proof of what the valve does."),
    "notify_handover": (
        "Active Control is off for **{zone}**, but not every device could be returned to normal "
        "operation:\n\n{reasons}"),
    "notify_handover_setpoint": (
        "A thermostat did not confirm its normal setpoint. Check its target temperature."),
    "notify_handover_valve": (
        "A valve controlled directly by ThermoSmart keeps its last opening. Return it to its own "
        "control."),
    "notify_handover_external": (
        "A thermostat may still use an external room temperature that ThermoSmart no longer updates. "
        "Set its temperature sensor to internal unless something else supplies it."),
    "notify_handover_source": (
        "A thermostat's temperature source was not confirmed to be internal again."),
}


async def _async_notification_texts(hass: Any) -> dict[str, str]:
    """The notification texts in the language of this Home Assistant instance."""
    texts = dict(_NOTIFICATION_TEXTS)
    try:
        translations = await async_get_translations(hass, hass.config.language, "exceptions", {DOMAIN})
        for key in texts:
            translated = translations.get(f"component.{DOMAIN}.exceptions.{key}.message")
            if translated:
                texts[key] = translated
    except Exception as err:                            # never lose the notification itself
        _LOGGER.debug("ThermoSmart: notification texts not translated: %s", err)
    return texts


async def async_create_notification(
    hass: Any, notification_id: str, key: str, placeholders: dict[str, str], *,
    reasons: Iterable[str] = (), still_wanted: Callable[[], bool] = lambda: True,
) -> None:
    """Create a persistent notification from the translated text ``key``.

    ``reasons`` are keys of further texts, listed at the placeholder ``{reasons}``.
    ``still_wanted`` is asked after the texts are loaded, so a notification that was
    withdrawn in the meantime does not appear.
    """
    texts = await _async_notification_texts(hass)
    if not still_wanted():
        return
    values = {**placeholders, "reasons": "\n".join(f"- {texts[reason]}" for reason in reasons)}
    await hass.services.async_call("persistent_notification", "create", {
        "title": texts.get(f"{key}_title", "ThermoSmart").format(**values),
        "message": texts[key].format(**values),
        "notification_id": notification_id,
    }, blocking=False)


def notify_sources_unconfirmed(hass: Any, entry_id: str, zone_name: str, selects: list[str]) -> None:
    """Persistent notification and warning: the device may keep regulating on our last value."""
    _LOGGER.warning(
        "ThermoSmart: zone '%s' left, but %s did not report its own temperature sensor; the device may "
        "keep regulating on the last temperature ThermoSmart supplied", zone_name, ", ".join(selects))
    hass.async_create_task(async_create_notification(
        hass, f"thermosmart_source_handback_{entry_id}", "notify_source",
        {"zone": zone_name, "devices": ", ".join(selects)}))


class HandoverMixin:
    """Handover part of the zone coordinator."""

    def _init_handover(self) -> None:
        self._handover: dict[str, Any] | None = None
        self._handover_retry_cancel = None
        self._handover_notified = False
        # Select and switch entities changed by a handover: entity -> (option set, original option).
        self._released_selects: dict[str, tuple[str, str]] = {}
        self._restore_attempts: dict[str, int] = {}
        self._summer_attempts: dict[str, int] = {}
        # Last setpoint ISSUED per device, whatever became of the command: a failed or
        # timed-out command may still have reached the device (see device_commands).
        self._last_commanded_setpoints: dict[str, float] = {}
        # The target for which devices were last given a setpoint BELOW it, until none holds it.
        self._lowered_for: float | None = None
        # Evidence of who supplies a TRV's external temperature input, per TRV:
        # {"value": last value written, "before": older values its report may still show,
        #  "seen": the device's report of it, "foreign": time another supplier was noticed}
        self._external_supply: dict[str, dict[str, Any]] = {}

    # ── Lifecycle ────────────────────────────────────────────────────

    def _begin_handover(self, resumes: int = 0) -> None:
        self._handover = {
            "status": "pending",
            "started": self._clock.now_utc(),
            "resumes": resumes,
            "attempts": {},
            "devices": {},
            "unresolved": [],
        }
        self._save_handover_state()

    def _save_handover_state(self) -> None:
        """Write the restore states to disk now: a crash must not lose an open handover or a valve maintenance run."""
        async def _dump() -> None:
            await asyncio.sleep(0)               # the switch entity shows its new state first
            await self._async_write_handover_state()
        self.hass.async_create_task(_dump())

    async def _async_write_handover_state(self) -> None:
        try:
            await restore_state.async_get(self.hass).async_dump_states()
        except Exception as err:                 # the periodic dump remains
            _LOGGER.debug("ThermoSmart '%s': handover state not saved early: %s",
                          self.zone_name, err)

    def _supersede_handover(self) -> None:
        """Active Control is on again: regular control owns the devices."""
        self._cancel_handover_retry()
        if self._handover is not None and self._handover["status"] == "pending":
            self._handover["status"] = "superseded"
        self._notify_handover(None)

    def _cancel_handover_retry(self) -> None:
        cancel, self._handover_retry_cancel = self._handover_retry_cancel, None
        if cancel is not None:
            cancel()

    def handover_snapshot(self) -> dict[str, Any] | None:
        """Privacy-safe result (counts and reasons, no entity ids)."""
        h = self._handover
        if h is None:
            return None
        results = list(h["devices"].values())
        return {
            "status": h["status"],
            "devices": {r: results.count(r) for r in sorted(set(results))},
            "attempts": max(h["attempts"].values(), default=0),
            "unresolved": sorted(set(h["unresolved"])),
        }

    # ── Execution ────────────────────────────────────────────────────

    async def _async_run_handover(self, cfg: dict, recommendation: dict) -> None:
        """One bounded handover pass. Called only in cycles with Active Control off."""
        h = self._handover
        if h is None or h["status"] != "pending" or self._active_control:
            return
        self._cancel_handover_retry()

        target = self._handover_target(cfg, recommendation)
        entities = [e for e in cfg.get("climate_entities", []) if e]
        h["unresolved"] = []
        h["waiting"] = False
        for entity_id in entities:
            await self._handover_source(h, entity_id)
            if self._handover_obsolete(h):
                return
            await self._handover_valve(h, entity_id)
            if self._handover_obsolete(h):
                return

        for entity_id in entities:
            if self._handover_obsolete(h):
                return
            if target is None:
                h["devices"][entity_id] = FAILED
                continue
            await self._handover_setpoint(h, entity_id, target)
        if self._handover_obsolete(h):
            return
        open_devices = [e for e in entities if h["devices"].get(e) not in _FINAL]
        retryable = any(u in _RETRYABLE for u in h["unresolved"])
        expired = self._clock.now_utc() - h["started"] >= HANDOVER_MAX_AGE
        # Waiting (unreachable device, earlier command still running) sends nothing and is
        # limited by time only.
        waiting = h["waiting"] or (bool(open_devices) and all(
            h["devices"].get(e) in (UNAVAILABLE, BLOCKED) for e in open_devices))
        if not waiting:
            h["passes"] = h.get("passes", 0) + 1
        # One pass more than commands: the last one only reads the device's report.
        if (open_devices or retryable) and h.get("passes", 0) <= HANDOVER_MAX_ATTEMPTS \
                and not expired:
            self._schedule_handover_retry()
        else:
            h["status"] = "incomplete" if (open_devices or h["unresolved"]) else "completed"
            self._log_handover(h)
            self._save_handover_state()
        recommendation["handover"] = self.handover_snapshot()

    def _handover_obsolete(self, h: dict) -> bool:
        return h is not self._handover or h["status"] != "pending" or is_dispatch_revoked(self)

    def _handover_target(self, cfg: dict, recommendation: dict) -> float | None:
        """Ordinary, non-boosted setpoint for the current situation."""
        if recommendation.get("is_summer"):
            return TEMP_FROST_PROTECTION
        if recommendation.get("window_open"):
            return finite_float(cfg.get(CONF_WINDOW_OPEN_TEMP, WINDOW_OPEN_SETPOINT))
        target = finite_float(recommendation.get("effective_target"))
        if target is None:
            target = finite_float(recommendation.get("adjusted_target"))
        return target

    def _note_control_setpoint(self, recommendation: dict) -> None:
        """Called right before the setpoint of a control cycle is dispatched."""
        target = finite_float(recommendation.get("effective_target"))
        setpoint = finite_float(recommendation.get("trv_setpoint"))
        lowered = (target is not None and setpoint is not None
                   and not recommendation.get("window_open")
                   and setpoint < target - HANDOVER_TOLERANCE_C)
        if lowered:
            self._lowered_for = target
        elif self._lowered_for is not None and not (setpoint is not None and any(
                self._reports_below(e, min(setpoint, self._lowered_for))
                for e in self.zone_cfg.get("climate_entities", []) if e)):
            self._lowered_for = None
        if self._lowered_for is not None:
            # Neither the way down nor the way back may get lost in a wide configured tolerance.
            recommendation["_setpoint_tolerance"] = min(
                0.25, finite_float(self.zone_cfg.get("temp_tolerance")) or 0.25)

    def _reports_below(self, entity_id: str, setpoint: float) -> bool:
        state = self.hass.states.get(entity_id)
        reported = None if state is None else to_internal_temperature_c(
            self.hass, state.attributes.get("temperature"))
        return reported is not None and reported < setpoint - HANDOVER_TOLERANCE_C

    def _holds_our_lowered_setpoint(self, entity_id: str, reported: float | None,
                                    target: float, ordinary: float) -> bool:
        # The way back may have been commanded already without having arrived.
        ours = [v for v in (self._last_commanded_setpoints.get(entity_id),
                            self._last_written_setpoints.get(entity_id)) if v is not None]
        return (self._lowered_for is not None and abs(self._lowered_for - target) < 0.05
                and reported is not None and any(abs(reported - v) <= 0.3 for v in ours)
                and reported < ordinary - HANDOVER_TOLERANCE_C)

    async def _handover_setpoint(self, h: dict, entity_id: str, target: float) -> None:
        profile = self._device_profiles.get(entity_id)
        if profile is not None and not profile.is_active:
            h["devices"][entity_id] = NOT_CONTROLLED
            return
        state = self.hass.states.get(entity_id)
        if state is None or state.state in ("unavailable", "unknown"):
            h["devices"][entity_id] = UNAVAILABLE
            return
        if not self._supports_single_setpoint(entity_id, state):
            h["devices"][entity_id] = NOT_CONTROLLED
            return
        ordinary = self.resolve_device_effective_setpoint(entity_id, state, target, profile)
        limit = ordinary + HANDOVER_TOLERANCE_C
        reported = to_internal_temperature_c(self.hass, state.attributes.get("temperature"))
        # The report can lag behind the last command, and a command with an unknown
        # outcome may still have arrived: both count as "possibly elevated".
        commanded = [v for v in (self._last_written_setpoints.get(entity_id),
                                 self._last_commanded_setpoints.get(entity_id)) if v is not None]
        # A raised device is confirmed by its report only, as a lowered one.
        raised = h.setdefault("raised", set())
        # A valve maintenance was cut off: the device may be fully open or closed.
        maintained = entity_id in self._maintenance_due
        if maintained:
            raised.add(entity_id)
        elif self._holds_our_lowered_setpoint(entity_id, reported, target, ordinary):
            raised.add(entity_id)
        elif entity_id in raised and reported is not None and reported >= ordinary - HANDOVER_TOLERANCE_C:
            raised.discard(entity_id)
        if (entity_id not in raised and not maintained
                and reported is not None and reported <= limit and all(v <= limit for v in commanded)):
            h["devices"][entity_id] = CONFIRMED
            return
        attempts = h["attempts"].get(entity_id, 0)
        if attempts >= HANDOVER_MAX_ATTEMPTS:
            return
        h["attempts"][entity_id] = attempts + 1
        _LOGGER.info(
            "ThermoSmart '%s': handover of %s → %.1f°C (Active Control off)",
            self.zone_name, entity_id, ordinary,
        )
        try:
            await async_device_command(
                self, "climate", "set_temperature",
                {"entity_id": entity_id,
                 "temperature": from_internal_temperature_c(self.hass, ordinary)},
                kind="handover",
            )
        except DeviceCommandPending:             # nothing was sent: wait, costs no attempt
            h["attempts"][entity_id] = attempts
            h["devices"][entity_id] = BLOCKED
            return
        except Exception as err:                 # incl. timeout
            _LOGGER.debug(
                "ThermoSmart '%s': handover command for %s failed: %s",
                self.zone_name, entity_id, err,
            )
            h["devices"][entity_id] = FAILED
            return
        self._last_written_setpoints[entity_id] = ordinary
        self._maintenance_due.pop(entity_id, None)
        h["devices"][entity_id] = PENDING

    async def _switch_select(self, h: dict, select_entity: str, target: str, original: str,
                             *, failed: str, unconfirmed: str) -> None:
        """One bounded attempt to switch a select; result is the device's own report."""
        attempts = h["attempts"].get(select_entity, 0)
        rejected = h.setdefault("rejected", set())   # result of the last command per select
        if attempts < HANDOVER_MAX_ATTEMPTS:
            h["attempts"][select_entity] = attempts + 1
            # Remembered before the command: it may take effect even if it fails here.
            self._released_selects.setdefault(select_entity, (target, original))
            try:
                await async_set_option(self, select_entity, target, kind="handover")
                rejected.discard(select_entity)
            except DeviceCommandPending:
                h["attempts"][select_entity] = attempts
                h["waiting"] = True
                rejected.add(select_entity)
            except Exception as err:
                rejected.add(select_entity)
                _LOGGER.debug("ThermoSmart '%s': handover of %s failed: %s",
                              self.zone_name, select_entity, err)
        state = self.hass.states.get(select_entity)
        if state is None or state.state != target:
            h["unresolved"].append(failed if select_entity in rejected else unconfirmed)

    async def _handover_source(self, h: dict, entity_id: str) -> None:
        """Return the TRV to its own temperature sensor if our reading would freeze."""
        profile = self._device_profiles.get(entity_id)
        supply = self._external_supply.get(entity_id)
        select_entity = self._auto_temp_source_map.get(entity_id)
        owned = self._temp_source_owned.get(select_entity) if select_entity else None
        if profile is not None and not (profile.allow_external_temp_input
                                        and profile.allow_temp_source_select):
            return
        if supply is None and owned is None and not select_entity:
            return                                  # nothing external on this TRV
        source = read_source(self.hass, select_entity)
        if source is None:
            # Without a known switch the reading we supplied stays on the device.
            if supply is not None:
                h["unresolved"].append(EXTERNAL_UNSUPPORTED)
            return
        if is_command_running(self, select_entity):
            h["waiting"] = True                     # its report is not final yet
            h["unresolved"].append(SOURCE_UNCONFIRMED)
            return
        own, external = source.own, source.external
        if source.is_own or source.fallen_back:     # regulates on its own sensor
            self._temp_source_owned.pop(select_entity, None)
            return
        if not source.known:
            if supply is not None or owned is not None:
                h["unresolved"].append(SOURCE_UNCONFIRMED)
            return
        if not source.is_external:
            return                                  # some other documented mode: not ours
        if owned is None and not (self.zone_cfg.get(CONF_MANAGE_TEMP_SOURCE, False)
                                  and self._supplies_external_temperature(entity_id)):
            h["unresolved"].append(EXTERNAL_UNCLEAR)
            return
        already = self._released_selects.get(select_entity)
        await self._switch_select(h, select_entity, own, external,
                                  failed=SOURCE_FAILED, unconfirmed=SOURCE_UNCONFIRMED)
        state = self.hass.states.get(select_entity)
        if owned is not None:
            # manage_temp_source sets its own sources again when Active Control returns.
            if already is None:
                self._released_selects.pop(select_entity, None)
            if state is not None and state.state == own:
                self._temp_source_owned.pop(select_entity, None)

    async def _handover_valve(self, h: dict, entity_id: str) -> None:
        """Return a directly controlled valve to the device's automatic mode."""
        if not self._auto_valve_map.get(entity_id):
            return
        mode_entity = self._auto_valve_mode_map.get(entity_id)
        state = self.hass.states.get(mode_entity) if mode_entity else None
        pair = option_pair(state.attributes.get("options"), VALVE_MODE_OPTIONS) if state else None
        if state is None or pair is None:
            h["unresolved"].append(VALVE_UNSUPPORTED)
            return
        if is_command_running(self, mode_entity):
            h["waiting"] = True
            h["unresolved"].append(VALVE_UNCONFIRMED)
            return
        automatic, manual = pair
        if state.state == automatic:
            return
        if state.state != manual:                   # unavailable / unknown
            h["unresolved"].append(VALVE_UNCONFIRMED)
            return
        await self._switch_select(h, mode_entity, automatic, manual,
                                  failed=VALVE_FAILED, unconfirmed=VALVE_UNCONFIRMED)

    # ── Who supplies the external temperature? ───────────────────────

    def _track_external_supply(self, entity_id: str, reported: float | None,
                               step: float | None = None) -> None:
        """Compare the device's report with what ThermoSmart wrote.

        Our value, rounded to the step of the entity, is the echo. Until it arrives the report
        may still show an older value. Anything else was written by someone else."""
        supply = self._external_supply.get(entity_id)
        if supply is None or reported is None:
            return
        if supply["foreign"] is not None \
                and not timedelta(0) <= self._clock.now_utc() - supply["foreign"] < _FOREIGN_MEMORY:
            supply["foreign"] = None
        echo = max(step or 0.0, 0.1) / 2 + _SUPPLY_ECHO_MARGIN_C
        if abs(reported - supply["value"]) <= echo:
            supply["seen"] = reported
            supply["before"] = []
        elif not (supply["seen"] is None
                  and any(abs(reported - old) <= echo for old in supply["before"])):
            supply["foreign"] = self._clock.now_utc()

    def _record_external_write(self, entity_id: str, value: float,
                               reported: float | None = None) -> None:
        last = self._external_supply.get(entity_id)
        before = [] if reported is None else [reported]
        if last is not None:
            before += [last["value"], *last["before"]]
        self._external_supply[entity_id] = {
            "value": value, "before": before[:3], "seen": None,
            "foreign": last["foreign"] if last is not None else None}

    def temperature_sources_to_hand_back(self) -> dict[str, dict]:
        """Sources the user selected that ThermoSmart supplies and should leave when the zone goes.

        Same rule as the handover with Active Control off: the user declared that ThermoSmart manages
        the source, the device is on the external source, the reading on it demonstrably is ThermoSmart's
        and the device offers a documented source selection. A source selected by ThermoSmart itself is
        returned by the unload; a source someone else supplies is never touched.
        """
        if not self._active_control or not self.zone_cfg.get(CONF_MANAGE_TEMP_SOURCE, False):
            return {}
        out: dict[str, dict] = {}
        for climate_id, select in self._auto_temp_source_map.items():
            profile = self._device_profiles.get(climate_id)
            if profile is not None and not (profile.allow_external_temp_input
                                            and profile.allow_temp_source_select):
                continue
            if not select or self._temp_source_owned.get(select) or select in out:
                continue
            source = read_source(self.hass, select)
            if source is None or not source.is_external:
                continue
            if self._supplies_external_temperature(climate_id):
                out[select] = {"climate": climate_id, "own": source.own}
        return out

    def _supplies_external_temperature(self, entity_id: str) -> bool:
        """True only when the reading on the device demonstrably is ThermoSmart's."""
        state = self.hass.states.get(self._auto_ext_temp_map.get(entity_id) or "")
        if state is None:
            return False
        reported = to_internal_temperature_c(
            self.hass, state.state, unit=state.attributes.get("unit_of_measurement"))
        self._track_external_supply(
            entity_id, reported, finite_float(state.attributes.get("step")))
        supply = self._external_supply.get(entity_id)
        return (supply is not None and supply["foreign"] is None
                and supply["seen"] is not None and reported is not None)

    # ── Active Control on again ──────────────────────────────────────

    async def _async_restore_released_selects(self, cfg: dict, recommendation: dict) -> None:
        """Put back what a handover changed. Bounded; a change by the user wins.

        A temperature source goes back to ``external`` only like after a sensor outage: with a
        usable room reference and a current value the device's input reports. With
        ``manage_temp_source`` that option selects the source, with its own limit; a second
        series of attempts here would only double the commands."""
        for select_entity, (released, original) in list(self._released_selects.items()):
            state = self.hass.states.get(select_entity)
            if state is None or state.state in ("unavailable", "unknown"):
                continue                            # the next cycle tries again
            if state.state != released:             # already original, or changed by the user
                self._released_selects.pop(select_entity, None)
                self._restore_attempts.pop(select_entity, None)
                continue
            climate_id = next((c for c, s in self._auto_temp_source_map.items()
                               if s == select_entity), None)
            if climate_id is not None and cfg.get(CONF_MANAGE_TEMP_SOURCE, False):
                continue                            # selected by _async_manage_temp_source
            attempts = self._restore_attempts.get(select_entity, 0)
            if attempts >= HANDOVER_MAX_ATTEMPTS:
                continue
            if climate_id is not None \
                    and not self._room_reference_trusted(cfg, recommendation):
                continue                            # no usable reading: stay on the own sensor
            self._restore_attempts[select_entity] = attempts + 1
            if climate_id is not None:
                if not await self._outage_write_current(recommendation, climate_id):
                    continue
                if not self._active_control or self.cycle_obsolete or is_dispatch_revoked(self):
                    return
            try:
                await async_set_option(self, select_entity, original, kind="handover")
            except Exception as err:
                _LOGGER.warning("ThermoSmart '%s': %s could not be set back to '%s': %s",
                                self.zone_name, select_entity, original, err)

    # ── Restart and reload ───────────────────────────────────────────

    def handover_persist(self) -> dict[str, Any]:
        """What a later session needs to finish or undo a handover (stored with the switch)."""
        h = self._handover or {}
        return {
            "version": 2,
            "open": h.get("status") == "pending",
            "resumes": h.get("resumes", 0),
            "commanded": dict(self._last_commanded_setpoints),
            "lowered_for": self._lowered_for,
            "released": {k: list(v) for k, v in self._released_selects.items()},
            "supply": {k: {"value": v["value"], "seen": v["seen"],
                           "foreign": v["foreign"].isoformat() if v["foreign"] else None}
                       for k, v in self._external_supply.items()},
            "owned": dict(self._temp_source_owned),
            "fallback": self.outage_persist(),
            "maintenance": self.maintenance_snapshot(),
            "maintenance_state": self.maintenance_persist(),
            "comfort_starts": self._comfort_start_log.serialize(),
            "window_pauses": self._window_pause_log.serialize(),
        }

    def handover_restore(self, data: Any) -> None:
        """Take over a previous session's handover state. Malformed parts are ignored."""
        if not isinstance(data, dict) or data.get("version") not in (1, 2):
            return

        def part(key: str) -> dict:
            value = data.get(key)
            return {k: v for k, v in value.items() if isinstance(k, str)} \
                if isinstance(value, dict) else {}

        for entity, value in part("commanded").items():
            number = finite_float(value)
            if number is not None:
                self._last_commanded_setpoints.setdefault(entity, number)
        if self._lowered_for is None:
            self._lowered_for = finite_float(data.get("lowered_for"))
        for entity, value in part("released").items():
            if isinstance(value, (list, tuple)) and len(value) == 2 \
                    and all(isinstance(v, str) for v in value):
                self._released_selects.setdefault(entity, (value[0], value[1]))
        # Version 1 judged the supplier by a rule that accepted and rejected wrong reports.
        for entity, value in part("supply").items() if data["version"] == 2 else ():
            if not isinstance(value, dict):
                continue
            written, seen = finite_float(value.get("value")), finite_float(value.get("seen"))
            foreign = value.get("foreign")
            try:
                foreign = None if foreign is None else datetime.fromisoformat(foreign)
                if foreign is not None and foreign.tzinfo is None:
                    raise ValueError("naive timestamp")
            except (TypeError, ValueError):
                foreign = self._clock.now_utc()
            if written is not None:
                self._external_supply.setdefault(entity, {
                    "value": written, "before": [], "seen": seen, "foreign": foreign})
        for entity, value in part("owned").items():
            if isinstance(value, str):
                self._temp_source_owned.setdefault(entity, value)
        self.outage_restore(data.get("fallback"))
        self.maintenance_restore(data.get("maintenance"), data.get("maintenance_state"))
        self._comfort_start_log.restore(data.get("comfort_starts"))
        self._window_pause_log.restore(data.get("window_pauses"), self._clock.now_utc())
        if self._active_control:
            if self._maintenance_due:
                self._request_event_refresh(CYCLE_MAINTENANCE)        # a valve maintenance was cut off
            return
        resumes = data.get("resumes")
        resumes = resumes if isinstance(resumes, int) and not isinstance(resumes, bool) else 0
        if (data.get("open") is True or self._maintenance_due) and self._handover is None and resumes < HANDOVER_MAX_RESUMES:
            _LOGGER.info("ThermoSmart '%s': resuming an interrupted handover", self.zone_name)
            self._begin_handover(resumes + 1)
            self._request_event_refresh(CYCLE_HANDOVER)

    # ── Leaving the devices ──────────────────────────────────────────

    async def async_release_valves(self) -> None:
        """Give directly controlled valves back to the device (unload, Home Assistant stop).

        Remembered like a handover, so the next session puts the mode back."""
        if not self._active_control:
            return                                   # a handover already took care of it
        async def _release(entity_id: str) -> None:
            mode_entity = self._auto_valve_mode_map.get(entity_id)
            state = self.hass.states.get(mode_entity) if mode_entity else None
            pair = option_pair(state.attributes.get("options"), VALVE_MODE_OPTIONS) \
                if state else None
            if pair is None or state.state != pair[1]:
                return
            self._released_selects.setdefault(mode_entity, pair)
            try:
                await async_set_option(
                    self, mode_entity, pair[0], kind="handover", allow_during_shutdown=True)
            except Exception as err:
                _LOGGER.warning("ThermoSmart '%s': valve of %s not released: %s",
                                self.zone_name, entity_id, err)

        await asyncio.gather(*map(_release, self.direct_valves()))

    async def _async_summer_valves(self, cfg: dict, room: float | None) -> Any:
        """Summer: a valve controlled by its position ignores the frost setpoint.

        It is closed as the law would do for the frost temperature, then given back to the
        device, which keeps the frost protection itself. Bounded; the next winter takes it again
        like after a handover."""
        stats = None
        if room is not None and room >= TEMP_FROST_PROTECTION and self.direct_valves():
            stats = await self._async_set_valve_percent(cfg, 0.0, kind="season")
        for entity_id in self.direct_valves():
            mode_entity = self._auto_valve_mode_map.get(entity_id)
            state = self.hass.states.get(mode_entity) if mode_entity else None
            pair = option_pair(state.attributes.get("options"), VALVE_MODE_OPTIONS)                 if state else None
            if pair is None or state.state != pair[1] or is_command_running(self, mode_entity):
                continue
            attempts = self._summer_attempts.get(mode_entity, 0)
            if attempts >= HANDOVER_MAX_ATTEMPTS:
                continue
            self._summer_attempts[mode_entity] = attempts + 1
            self._released_selects.setdefault(mode_entity, pair)
            try:
                await async_set_option(self, mode_entity, pair[0], kind="season")
            except Exception as err:
                _LOGGER.warning("ThermoSmart '%s': valve of %s not given back for the summer: %s",
                                self.zone_name, entity_id, err)
        return stats

    def direct_valves(self) -> list[str]:
        return [e for e in self._auto_valve_map if self._direct_valve(e)]

    def elevated_setpoints(self) -> dict[str, float]:
        """Devices still holding a raised or lowered setpoint of ours -> their ordinary setpoint.

        Empty unless Active Control is on. A setpoint the user changed on the device is not
        ours any more and is left alone."""
        data = (self.data or {}).get("zone") or {}
        target = self._handover_target(self.zone_cfg, data) if self._active_control else None
        result: dict[str, float] = {}
        if target is None:
            return result
        for entity_id in self.zone_cfg.get("climate_entities", []):
            state = self.hass.states.get(entity_id) if entity_id else None
            profile = self._device_profiles.get(entity_id)
            if (state is None or state.state in ("unavailable", "unknown")
                    or (profile is not None and not profile.is_active)
                    or not self._supports_single_setpoint(entity_id, state)):
                continue
            ordinary = self.resolve_device_effective_setpoint(entity_id, state, target, profile)
            reported = to_internal_temperature_c(self.hass, state.attributes.get("temperature"))
            ours = self._last_commanded_setpoints.get(entity_id)
            if (reported is not None and ours is not None and abs(reported - ours) <= 0.3
                    and reported > ordinary + HANDOVER_TOLERANCE_C
                    or self._holds_our_lowered_setpoint(entity_id, reported, target, ordinary)):
                result[entity_id] = ordinary
        return result

    # ── Retry and reporting ──────────────────────────────────────────

    def _schedule_handover_retry(self) -> None:
        if is_shutting_down(self):
            return

        @callback
        def _retry(_now) -> None:
            self._handover_retry_cancel = None
            self._request_event_refresh(CYCLE_HANDOVER)

        self._handover_retry_cancel = async_call_later(
            self.hass, HANDOVER_RETRY_SECONDS, _retry)

    def _log_handover(self, h: dict) -> None:
        snapshot = self.handover_snapshot()
        if h["status"] == "completed":
            _LOGGER.info("ThermoSmart '%s': handover completed %s", self.zone_name, snapshot)
            self._notify_handover(None)
            return
        _LOGGER.warning(
            "ThermoSmart '%s': handover NOT complete – check the devices manually: %s",
            self.zone_name, snapshot,
        )
        reasons = []
        if any(r not in _FINAL for r in h["devices"].values()):
            reasons.append("notify_handover_setpoint")
        open_aspects = set(h["unresolved"])
        if open_aspects & {VALVE_UNSUPPORTED, VALVE_FAILED, VALVE_UNCONFIRMED}:
            reasons.append("notify_handover_valve")
        if open_aspects & {EXTERNAL_UNSUPPORTED, EXTERNAL_UNCLEAR}:
            reasons.append("notify_handover_external")
        if open_aspects & {SOURCE_FAILED, SOURCE_UNCONFIRMED}:
            reasons.append("notify_handover_source")
        self._notify_handover(reasons)

    def _notify_handover(self, reasons: list[str] | None) -> None:
        """Create (or with None: dismiss) the handover notification."""
        if reasons is None and not self._handover_notified:
            return
        self._handover_notified = reasons is not None
        notification_id = f"thermosmart_handover_{self.zone_id}"
        if reasons is None:
            self.hass.async_create_task(self.hass.services.async_call(
                "persistent_notification", "dismiss", {"notification_id": notification_id}, blocking=False))
            return
        self.hass.async_create_task(async_create_notification(
            self.hass, notification_id, "notify_handover", {"zone": self.zone_name},
            reasons=reasons, still_wanted=lambda: self._handover_notified))
