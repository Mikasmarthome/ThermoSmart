"""R1 (independent audit of the HACS remediation): a restart must not strand a supplied temperature source.

A thermostat that ThermoSmart put on the supplied (external) room temperature keeps using the last value it
was given if that supply stops. After a Home Assistant restart or a config-entry reload the new coordinator
has to know that the source is ThermoSmart's, or the hand-back to the device's own sensor never happens.

Beta keeps that knowledge with the Active Control switch (``handover_persist`` / ``handover_restore``): the
ownership, plus the record of what ThermoSmart wrote. A source nobody can show to be ThermoSmart's is never
touched, with or without a restart.
"""
from __future__ import annotations

import pytest

from custom_components.thermosmart import sensor_outage as so
from tests.test_device_semantics import NUM, SEL, SWI, world  # noqa: F401
from tests.test_sensor_outage import (
    KINDS, build, outage, settle, source_of, step, T,
)

SEL_KIND, SWI_KIND = KINDS
INVALID = ["unavailable", "unknown", "None", "", "abc", "nan", "inf", "-inf", "127.0", "127", "-100.0", "999"]


def restart(world, kind, saved, **kw):
    """A new coordinator on the same device; the saved state (or None) is what the switch restored."""
    kw.setdefault("cfg", {"manage_temp_source": True})
    w2 = build(world, kind, **kw)
    if saved is not None:
        w2.c.handover_restore(saved)
    return w2


async def running(world, kind, **kw):
    """ThermoSmart itself switched the device to the supplied temperature (the usual way)."""
    w = build(world, kind, state=kind[2], cfg={"manage_temp_source": True}, **kw)
    await settle(w, 4)
    assert source_of(w, kind) == kind[1] and w.c._temp_source_owned
    return w


async def fall_back(w, kind, cycles=14):
    for _ in range(cycles):
        await step(w)
    return source_of(w, kind)


# ── With the stored state ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("bad", INVALID)
async def test_the_reference_is_invalid_when_ha_restarts_and_the_device_still_gets_its_own_sensor_back(
        world, kind, bad):
    w = await running(world, kind)
    saved = w.c.handover_persist()
    assert saved["owned"], "ownership is stored"
    w2 = restart(world, kind, saved)
    w2.states[T][0] = bad
    assert await fall_back(w2, kind) == kind[2]


@pytest.mark.parametrize("kind", KINDS)
async def test_the_reference_becomes_invalid_after_the_restart(world, kind):
    w = await running(world, kind)
    w2 = restart(world, kind, w.c.handover_persist())
    await settle(w2)
    w2.states[T][0] = "127.0"
    assert await fall_back(w2, kind) == kind[2]


@pytest.mark.parametrize("kind", KINDS)
async def test_valid_reference_recovers_after_a_restart_fallback(world, kind):
    w = await running(world, kind)
    w2 = restart(world, kind, w.c.handover_persist())
    w2.states[T][0] = "unavailable"
    assert await fall_back(w2, kind) == kind[2]
    w2.states[T][0] = "21.0"
    for _ in range(10):
        await step(w2)
    assert source_of(w2, kind) == kind[1] and not w2.c._outage


async def test_a_reload_is_a_restart(world):
    w = await running(world, SEL_KIND)
    saved = w.c.handover_persist()
    for _ in range(3):                                   # repeated reloads keep the knowledge
        w = restart(world, SEL_KIND, saved)
        await settle(w, 1)
        saved = w.c.handover_persist()
    w.states[T][0] = "unavailable"
    assert await fall_back(w, SEL_KIND) == SEL_KIND[2]


async def test_repeated_fallback_and_recovery_send_no_extra_commands(world):
    w = await running(world, SEL_KIND)
    w = restart(world, SEL_KIND, w.c.handover_persist())
    commands = []
    w.states[T][0] = "unavailable"
    for _ in range(14):
        commands += (await step(w))[1]
    assert [c[3] for c in commands if c[1] == "select_option"] == [SEL_KIND[2]]
    commands.clear()
    for _ in range(14):                                  # nothing happens while it stays that way
        commands += (await step(w))[1]
    assert not [c for c in commands if c[1] == "select_option"]


async def test_a_failed_service_call_is_bounded_after_a_restart(world):
    w = await running(world, SEL_KIND)
    w = restart(world, SEL_KIND, w.c.handover_persist())
    seen = []

    def refuse(domain, service, data):
        if service == "select_option":
            seen.append(data["option"])
            raise RuntimeError("refused")
    w.on_call = refuse
    w.states[T][0] = "unavailable"
    for _ in range(60):
        await step(w)
    assert len(seen) == so.SENSOR_OUTAGE_MAX_ATTEMPTS
    assert source_of(w, SEL_KIND) == SEL_KIND[1]


# ── Without stored state (no knowledge that the source is ThermoSmart's) ────────────────────────

async def test_a_source_nobody_can_show_to_be_ours_is_left_alone_after_a_restart(world):
    w = restart(world, SEL_KIND, None)
    w.states[T][0] = "unavailable"
    for _ in range(14):
        _, commands = await step(w)
        assert not commands
    assert source_of(w, SEL_KIND) == SEL_KIND[1]
    assert outage(w)["state"] == so.STATE_NOT_AUTHORIZED


async def test_a_value_ThermoSmart_supplies_again_after_a_restart_proves_the_supply(world):
    w = restart(world, SEL_KIND, None)
    await settle(w, 3)                                    # valid reference: the value is written and echoed
    w.states[T][0] = "127.0"
    assert await fall_back(w, SEL_KIND) == SEL_KIND[2]


async def test_a_value_someone_else_writes_is_never_ours(world):
    w = restart(world, SEL_KIND, None)
    await settle(w, 3)
    w.states[NUM][0] = "19.4"                             # a foreign writer
    w.states[T][0] = "unavailable"
    for _ in range(14):
        _, commands = await step(w)
        assert not [c for c in commands if c[1] == "select_option"]
    assert source_of(w, SEL_KIND) == SEL_KIND[1]


async def test_a_source_the_user_chose_is_not_ours_after_a_restart(world):
    w = await running(world, SEL_KIND)
    saved = w.c.handover_persist()
    w2 = restart(world, SEL_KIND, saved, state=SEL_KIND[2])   # the user switched it back while down
    w2.states[T][0] = "unavailable"
    for _ in range(8):
        _, commands = await step(w2)
        assert not commands
    assert source_of(w2, SEL_KIND) == SEL_KIND[2]


# ── Active Control / Learning ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("learning", [False, True])
@pytest.mark.parametrize("active", [False, True])
async def test_all_four_active_control_learning_combinations(world, active, learning):
    w = await running(world, SEL_KIND, learning=learning)
    w2 = restart(world, SEL_KIND, w.c.handover_persist(), learning=learning)
    w2.c.set_active_control(active)
    w2.states[T][0] = "unavailable"
    commands = []
    for _ in range(14):
        commands += (await step(w2))[1]
    selects = [c for c in commands if c[1] == "select_option" and c[3] == SEL_KIND[2]]
    if active:
        assert len(selects) == 1 and source_of(w2, SEL_KIND) == SEL_KIND[2]
    else:
        assert not selects or active is False
        assert not [c for c in commands if c[1] == "set_value"]


async def test_no_external_write_without_a_valid_reference(world):
    w = await running(world, SEL_KIND)
    w = restart(world, SEL_KIND, w.c.handover_persist())
    w.states[T][0] = "nan"
    writes = []
    for _ in range(14):
        writes += (await step(w))[0]
    assert not writes
