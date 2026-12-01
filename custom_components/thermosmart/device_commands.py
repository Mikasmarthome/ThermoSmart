"""Bounded, shutdown-aware execution of blocking device service calls."""
from __future__ import annotations

import asyncio
from typing import Any

from homeassistant.exceptions import HomeAssistantError

# Upper bound for one blocking device command. Same bound as the weather forecast
# call; long enough for a slow mesh round trip, short enough that a silent device
# cannot stall its zone beyond one control interval. Not user-configurable.
DEVICE_COMMAND_TIMEOUT_SECONDS: float = 10


class DeviceCommandRefused(HomeAssistantError):
    """A device command was requested after the zone started shutting down."""


def is_shutting_down(owner: Any) -> bool:
    """True once the owning zone has started to unload."""
    return getattr(owner, "_shutting_down", False) is True


def _discard_outcome(task: asyncio.Future) -> None:
    if not task.cancelled():
        task.exception()


async def async_device_command(
    owner: Any,
    domain: str,
    service: str,
    data: dict,
    *,
    allow_during_shutdown: bool = False,
) -> None:
    """Run one blocking device service call with a bounded wait.

    Raises ``TimeoutError`` when the call does not finish in time. The call is
    then cancelled without waiting for it, so a handler that ignores
    cancellation cannot keep the caller blocked. A timed-out command may still
    reach the device; callers must treat its outcome as unknown.
    """
    if not allow_during_shutdown and is_shutting_down(owner):
        raise DeviceCommandRefused("zone is shutting down")
    task = asyncio.ensure_future(
        owner.hass.services.async_call(domain, service, data, blocking=True)
    )
    try:
        done, _ = await asyncio.wait({task}, timeout=DEVICE_COMMAND_TIMEOUT_SECONDS)
    except asyncio.CancelledError:
        task.cancel()
        raise
    if not done:
        task.cancel()
        task.add_done_callback(_discard_outcome)
        raise TimeoutError(
            f"{domain}.{service} did not finish within "
            f"{DEVICE_COMMAND_TIMEOUT_SECONDS} s"
        )
    task.result()
