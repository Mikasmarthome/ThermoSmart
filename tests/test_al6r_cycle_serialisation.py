"""Control cycles never overlap, also where Home Assistant does not serialise refreshes (2024.12)."""
from __future__ import annotations

import asyncio

from tests.test_coordinator_integration import _make_testable

_CFG = {"temp_sensors": ["sensor.test_temp"], "climate_entities": ["climate.test_trv"]}


async def test_two_refreshes_run_one_after_the_other():
    coordinator = _make_testable(_CFG)
    running = peak = entered = 0
    gate = asyncio.Event()
    real = coordinator._async_run_cycle

    async def counted():
        nonlocal running, peak, entered
        entered += 1
        running += 1
        peak = max(peak, running)
        try:
            await gate.wait()
            return await real()
        finally:
            running -= 1

    coordinator._async_run_cycle = counted
    cycles = [asyncio.ensure_future(coordinator._async_update_data()) for _ in range(3)]
    for _ in range(10):
        await asyncio.sleep(0)
    assert entered == 1, "the others wait for the running cycle"
    gate.set()
    await asyncio.wait_for(asyncio.gather(*cycles), 5)
    assert entered == 3 and peak == 1
