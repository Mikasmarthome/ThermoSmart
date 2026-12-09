"""A05-13: the restore after a handover stops as soon as its decision became obsolete.

With two or more released selects the check after the first write matters: without it the first
select is switched although Active Control was turned off meanwhile, and the others consume attempts.
"""
from __future__ import annotations

import pytest

from custom_components.thermosmart import handover
from tests.helpers import make_coordinator, make_state, set_hass_states

C1, C2 = "climate.trv_1", "climate.trv_2"
S1, S2 = "select.trv_1_source", "select.trv_2_source"


@pytest.mark.asyncio
async def test_no_select_is_switched_after_active_control_went_off_during_the_restore(monkeypatch):
    c = make_coordinator({"climate_entities": [C1, C2], "temp_sensors": ["sensor.test_temp"]})
    c._auto_temp_source_map = {C1: S1, C2: S2}
    c._released_selects = {S1: ("local_temperature", "remote_temperature"),
                           S2: ("local_temperature", "remote_temperature")}
    set_hass_states(c, {S1: make_state("local_temperature"), S2: make_state("local_temperature")})
    c._active_control = True
    monkeypatch.setattr(c, "_room_reference_trusted", lambda cfg, rec: True)
    written, switched = [], []

    async def write_current(rec, climate_id):
        written.append(climate_id)
        c._active_control = False                 # the owner turns Active Control off meanwhile
        return True

    async def set_option(owner, entity, option, **kw):
        switched.append(entity)

    monkeypatch.setattr(c, "_outage_write_current", write_current)
    monkeypatch.setattr(handover, "async_set_option", set_option)
    await c._async_restore_released_selects({}, {})
    assert written == [C1], "the restore stops after the write that made it obsolete"
    assert switched == [], "nothing is switched on an obsolete decision"
    assert S2 not in c._restore_attempts, "the other select keeps its attempts"
