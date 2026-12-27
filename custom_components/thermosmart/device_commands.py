"""Bounded, shutdown-aware execution of blocking device service calls."""
from __future__ import annotations

import asyncio
import weakref
from typing import Any

from homeassistant.exceptions import HomeAssistantError

from .temperature_units import to_internal_temperature_c

# Upper bound for one blocking device command. Same bound as the weather forecast
# call; long enough for a slow mesh round trip, short enough that a silent device
# cannot stall its zone beyond one control interval. Not user-configurable.
DEVICE_COMMAND_TIMEOUT_SECONDS: float = 10
# Time a cancelled call gets to actually end before it counts as still running.
_CANCEL_GRACE_SECONDS: float = 1

# Per Home Assistant instance: device -> call that did not end when cancelled.
_UNFINISHED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


class DeviceCommandRefused(HomeAssistantError):
    """A device command was requested without (or after losing) its authorization."""


class DeviceCommandPending(TimeoutError):
    """An earlier command to this device has still not ended."""


def is_shutting_down(owner: Any) -> bool:
    """True once the owning zone has started to unload."""
    return getattr(owner, "_shutting_down", False) is True


def is_dispatch_revoked(owner: Any) -> bool:
    """True when the running cycle's decision must not reach a device any more.

    Either the zone is unloading, or the Active Control / Learning switch changed
    after the cycle took its decision, which makes that decision obsolete.
    """
    return is_shutting_down(owner) or getattr(owner, "cycle_obsolete", False) is True


def is_command_running(owner: Any, device: str) -> bool:
    """True while an earlier, timed-out command may still change this device."""
    return device in _UNFINISHED.get(owner.hass, {})


async def async_wait_command_ended(hass: Any, device: str) -> None:
    """Wait, without a limit, until an earlier, abandoned command cannot change this device any more."""
    while (task := _UNFINISHED.get(hass, {}).get(device)) is not None:
        await asyncio.wait({task})


def _abandon(unfinished: dict, device: str, task: asyncio.Future) -> None:
    """Cancel a call and remember it until it has really ended."""
    task.cancel()
    unfinished[device] = task

    def _ended(ended: asyncio.Future) -> None:
        if unfinished.get(device) is ended:
            del unfinished[device]
        if not ended.cancelled():
            ended.exception()  # retrieved so it is not reported as unhandled

    task.add_done_callback(_ended)


def count_device_command(owner: Any, kind: str, device: str) -> None:
    """Count one command that is being sent now. A zone that is already gone has no counter."""
    note = getattr(owner, "note_device_command", None)
    if note is not None:
        note(kind, device)


async def async_device_command(
    owner: Any,
    domain: str,
    service: str,
    data: dict,
    *,
    kind: str,
    allow_during_shutdown: bool = False,
) -> None:
    """Run one blocking device service call with a bounded wait.

    Raises ``TimeoutError`` when the call does not finish in time. The call is
    then cancelled, and a handler that ignores cancellation cannot keep the
    caller blocked. While such a call is still running, no further blocking
    command is issued to the same device (``DeviceCommandPending``), so calls
    neither pile up nor overtake each other. A timed-out command may still reach
    the device; callers must treat its outcome as unknown.

    ``kind`` (one of ``COMMAND_KINDS``) says why the command is sent; it is only counted.
    """
    if not allow_during_shutdown:
        if is_shutting_down(owner):
            raise DeviceCommandRefused("zone is shutting down")
        if is_dispatch_revoked(owner):
            raise DeviceCommandRefused("a switch changed; this decision is obsolete")
    unfinished = _UNFINISHED.setdefault(owner.hass, {})
    device = str(data.get("entity_id"))
    if device in unfinished:
        raise DeviceCommandPending(f"previous command to {device} has not ended")
    if service == "set_temperature":
        commanded = getattr(owner, "_last_commanded_setpoints", None)
        value = to_internal_temperature_c(owner.hass, data.get("temperature"))
        if isinstance(commanded, dict) and value is not None:
            commanded[device] = value
    count_device_command(owner, kind, device)
    task = asyncio.ensure_future(
        owner.hass.services.async_call(domain, service, data, blocking=True)
    )
    try:
        done, _ = await asyncio.wait({task}, timeout=DEVICE_COMMAND_TIMEOUT_SECONDS)
    except asyncio.CancelledError:
        _abandon(unfinished, device, task)
        raise
    if not done:
        _abandon(unfinished, device, task)
        await asyncio.wait({task}, timeout=_CANCEL_GRACE_SECONDS)
        raise TimeoutError(
            f"{domain}.{service} did not finish within "
            f"{DEVICE_COMMAND_TIMEOUT_SECONDS} s"
        )
    task.result()
