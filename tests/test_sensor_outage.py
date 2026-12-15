"""A TRV on a ThermoSmart-supplied temperature does not keep heating on a dead value.

In-memory devices (documented representations, no hardware evidence): SONOFF TRVZB with a
Zigbee2MQTT select and with a ZHA switch. Learning does not take part in this safety layer; the
Learning ON case is covered below."""
from __future__ import annotations

from datetime import timedelta

import pytest

from custom_components.thermosmart import device_commands
from custom_components.thermosmart import sensor_outage as so
from tests.test_switch_safety_handover import TRV, T
from tests.test_device_semantics import NUM, SEL, SWI, TRVZB, external, world  # noqa: F401

KINDS = [(SEL, "remote_temperature", "local_temperature"), (SWI, "on", "off")]


def wire(w):
    """Switches report what they were told; selects are handled by the test world itself."""
    def on(domain, service, data):
        if domain == "switch":
            w.states[data["entity_id"]][0] = service.removeprefix("turn_")
    w.on_call = on


def build(world, kind, **kw):
    source, state, own = kind
    state = kw.pop("state", state)
    w = external(world, source=source, state=state, **kw)
    wire(w)
    return w


async def step(w, report=True, minutes=5):
    """One cycle; returns (external value writes, source commands)."""
    await w.cycle(report=report, minutes=minutes)
    calls = list(w.calls)
    writes = [c for c in calls if c[1] == "set_value" and c[2] == NUM]
    commands = [c for c in calls if c[1] in ("select_option", "turn_on", "turn_off")]
    return writes, commands


def source_of(w, kind):
    return w.states[kind[0]][0]


def outage(w):
    return w.c.data["zone"]["sensor_outage"]


async def settle(w, cycles=3):
    for _ in range(cycles):
        await step(w)


@pytest.mark.parametrize("kind", KINDS)
async def test_unavailable_room_sensor_returns_the_device_to_its_own_sensor(world, kind):
    w = build(world, kind)
    await settle(w)
    assert source_of(w, kind) == kind[1] and outage(w)["state"] == so.STATE_NORMAL
    w.states[T][0] = "unavailable"
    writes, commands = await step(w)
    assert not commands and outage(w)["state"] == so.STATE_DEGRADED, "not before the confirmation"
    writes, commands = await step(w)
    assert len(commands) == 1 and source_of(w, kind) == kind[2]
    assert outage(w)["state"] == so.STATE_FALLBACK
    for _ in range(6):                                # no further commands, no value for the device
        writes, commands = await step(w)
        assert not writes and not commands


@pytest.mark.parametrize("kind", KINDS)
# Every kind of unusable reading: implausible (the reviewer's 127), NaN, infinity, non-numeric, empty.
@pytest.mark.parametrize("value", ["127.0", "127", "-100.0", "999", "nan", "NaN", "inf", "-inf",
                                   "not_a_number", "", "None", "unknown"])
async def test_an_invalid_reading_counts_as_an_outage(world, kind, value):
    """Numeric but implausible, or not a number: no usable reference, the device goes back."""
    w = build(world, kind)
    await settle(w)
    w.states[T][0] = value
    for _ in range(3):
        await step(w)
    assert source_of(w, kind) == kind[2] and outage(w)["state"] == so.STATE_FALLBACK


@pytest.mark.parametrize("kind", KINDS)
async def test_a_quiet_numeric_sensor_is_no_outage(world, kind):
    """A valid reading that does not change is trusted however long (owner decision 2026-12-11)."""
    w = build(world, kind)
    await settle(w)
    for _ in range(72):                               # 6 h without a report
        await step(w, report=False)
    assert source_of(w, kind) == kind[1] and outage(w)["state"] == so.STATE_NORMAL


async def test_a_stale_value_is_never_refreshed_while_the_reference_is_unusable(world):
    w = build(world, KINDS[0])
    await settle(w)
    w.states[T][0] = "unavailable"
    sent = 0
    for _ in range(40):
        writes, _ = await step(w)
        sent += len(writes)
    assert sent == 0


@pytest.mark.parametrize("kind", KINDS)
async def test_recovery_is_validated_and_writes_a_current_value_first(world, kind):
    w = build(world, kind)
    await settle(w)
    w.states[T][0] = "unavailable"
    await step(w); await step(w)
    assert source_of(w, kind) == kind[2]
    w.states[T][0] = "21.0"
    w.c._ema_temps = {}
    order = []
    for _ in range(8):
        writes, commands = await step(w)
        order += [("write", c[3]) for c in writes] + [("source", c[1]) for c in commands]
        if source_of(w, kind) == kind[1]:
            break
    assert source_of(w, kind) == kind[1], "returns after the validation period"
    assert [kind_ for kind_, _ in order][-2:] == ["write", "source"], order
    assert float(order[-2][1]) == 21.0
    assert outage(w)["state"] == so.STATE_NORMAL
    assert sum(1 for k, _ in order if k == "source") == 1


async def test_recovery_needs_an_uninterrupted_reference(world):
    w = build(world, KINDS[0])
    await settle(w)
    w.states[T][0] = "unavailable"
    await step(w); await step(w)
    for _ in range(12):                               # flickering: trusted, lost, trusted, lost ...
        w.states[T][0] = "21.0"
        await step(w)
        w.states[T][0] = "unavailable"
        await step(w)
    assert source_of(w, KINDS[0]) == "local_temperature"


async def test_repeated_fallbacks_lengthen_the_hold(world):
    w = build(world, KINDS[0])
    await settle(w)
    for episode in range(so.SENSOR_OUTAGE_FLAP_COUNT):
        w.states[T][0] = "unavailable"
        await step(w); await step(w)
        assert source_of(w, KINDS[0]) == "local_temperature"
        w.states[T][0] = "21.0"
        for _ in range(8):
            await step(w)
            if source_of(w, KINDS[0]) == "remote_temperature":
                break
        if episode < so.SENSOR_OUTAGE_FLAP_COUNT - 1:
            assert source_of(w, KINDS[0]) == "remote_temperature", episode
    # the shorter hold would have returned the device by now
    assert source_of(w, KINDS[0]) == "local_temperature"
    for _ in range(14):
        await step(w)
    assert source_of(w, KINDS[0]) == "remote_temperature"


async def test_a_source_supplied_by_someone_else_is_not_touched(world):
    w = build(world, KINDS[0])
    await settle(w)
    w.states[NUM][0] = "19.4"                         # a value we did not write
    w.states[T][0] = "unavailable"
    for _ in range(4):
        _, commands = await step(w)
        assert not commands
    assert source_of(w, KINDS[0]) == "remote_temperature"
    assert outage(w)["state"] == so.STATE_NOT_AUTHORIZED


async def test_a_device_on_its_own_sensor_gets_no_command(world):
    w = build(world, KINDS[0], state="local_temperature")
    w.states[T][0] = "unavailable"
    for _ in range(4):
        _, commands = await step(w)
        assert not commands
    assert outage(w)["state"] == so.STATE_NORMAL


async def test_a_device_that_reports_its_own_fallback_is_left_alone(world):
    w = build(world, KINDS[0], state="remote_source_offline")
    w.states[T][0] = "unavailable"
    for _ in range(4):
        _, commands = await step(w)
        assert not commands
    assert outage(w)["state"] == so.STATE_DEVICE_FALLBACK


async def test_a_profile_that_forbids_source_changes_is_not_commanded(world):
    import dataclasses
    w = build(world, KINDS[0], profile=dataclasses.replace(TRVZB, allow_temp_source_select=False))
    await settle(w)
    w.states[T][0] = "unavailable"
    for _ in range(4):
        _, commands = await step(w)
        assert not commands
    assert outage(w)["state"] == so.STATE_UNSUPPORTED and source_of(w, KINDS[0]) == "remote_temperature"


async def test_commands_are_bounded_when_the_device_refuses(world):
    w = build(world, KINDS[0])
    await settle(w)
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
    assert outage(w)["state"] == so.STATE_FALLBACK_FAILED
    assert source_of(w, KINDS[0]) == "remote_temperature"


async def test_a_late_report_is_not_commanded_twice(world):
    w = build(world, KINDS[0])
    await settle(w)
    first = []

    def late(domain, service, data):
        if service == "select_option":
            first.append(data["option"])
    w.on_call = late
    real = w.states
    original_call = w.c.hass.services.async_call

    async def call(domain, service, data=None, blocking=False, **kw):
        if service == "select_option":
            first.append(data["option"])
            w.calls.append((domain, service, data.get("entity_id"), data.get("option")))
            return                                      # accepted, the device reports nothing yet
        return await original_call(domain, service, data, blocking=blocking, **kw)
    w.c.hass.services.async_call = call
    w.states[T][0] = "unavailable"
    await step(w); await step(w)
    assert len(first) == 1 and outage(w)["state"] == so.STATE_DEGRADED, "not confirmed yet"
    real[SEL][0] = "local_temperature"                  # the report arrives
    await step(w)
    assert len(first) == 1 and outage(w)["state"] == so.STATE_FALLBACK


async def test_an_unavailable_device_is_not_commanded(world):
    w = build(world, KINDS[0])
    await settle(w)
    w.states[TRV][0] = "unavailable"
    w.states[T][0] = "unavailable"
    for _ in range(4):
        _, commands = await step(w)
        assert not commands
    w.states[TRV][0] = "heat"
    await step(w)
    assert source_of(w, KINDS[0]) == "local_temperature"


async def test_observation_mode_and_summer_leave_the_devices_alone(world):
    w = build(world, KINDS[0])
    await settle(w)
    w.c.set_active_control(False)
    w.states[T][0] = "unavailable"
    for _ in range(5):
        await step(w)
        assert outage(w)["state"] == so.STATE_NORMAL


async def test_a_change_by_the_user_during_the_fallback_ends_it(world):
    w = build(world, KINDS[0])
    await settle(w)
    w.states[T][0] = "unavailable"
    await step(w); await step(w)
    assert source_of(w, KINDS[0]) == "local_temperature"
    w.states[SEL][0] = "remote_temperature"             # the user chose it again
    w.states[T][0] = "21.0"
    for _ in range(6):
        _, commands = await step(w)
        assert not commands
    assert not w.c._outage and source_of(w, KINDS[0]) == "remote_temperature"


async def test_the_fallback_survives_a_restart_and_the_recovery_is_still_validated(world):
    w = build(world, KINDS[0])
    await settle(w)
    w.states[T][0] = "unavailable"
    await step(w); await step(w)
    saved = w.c.handover_persist()
    assert saved["fallback"]
    w2 = build(world, KINDS[0], state="local_temperature")
    w2.c.handover_restore(saved)
    await settle(w2, 1)
    assert source_of(w2, KINDS[0]) == "local_temperature", "no immediate return"
    for _ in range(8):
        await step(w2)
    assert source_of(w2, KINDS[0]) == "remote_temperature" and not w2.c._outage


async def test_malformed_stored_fallback_is_ignored(world):
    w = build(world, KINDS[0])
    w.c.outage_restore({"x": 1, "select.y": {"climate": 3}, 4: {}})
    w.c.outage_restore("junk")
    assert not w.c._outage


async def test_an_obsolete_cycle_sends_no_source_command(world):
    w = build(world, KINDS[0])
    await settle(w)
    w.states[T][0] = "unavailable"
    await step(w)
    from unittest.mock import PropertyMock, patch
    with patch.object(type(w.c), "cycle_obsolete", new_callable=PropertyMock, return_value=True):
        _, commands = await step(w)
    assert not commands


async def test_learning_does_not_change_the_fallback(world):
    w = build(world, KINDS[0], learning=True)
    await settle(w)
    w.states[T][0] = "unavailable"
    await step(w); await step(w)
    assert source_of(w, KINDS[0]) == "local_temperature"
    w.states[T][0] = "21.0"
    for _ in range(8):
        await step(w)
    assert source_of(w, KINDS[0]) == "remote_temperature"


async def test_a_pending_command_blocks_a_second_one(world):
    w = build(world, KINDS[0])
    await settle(w)
    w.states[T][0] = "unavailable"
    await step(w)
    original = device_commands.is_command_running
    try:
        so.is_command_running = lambda owner, device: True
        _, commands = await step(w)
        assert not commands
    finally:
        so.is_command_running = original


async def test_the_device_stays_on_its_own_sensor_for_the_minimum_dwell(world):
    """The reference is back at once, and the recovery hold (10 min) passes before the minimum
    dwell on the own sensor (15 min) does: the switch back waits for the dwell (no flapping)."""
    w = build(world, KINDS[0])
    await settle(w)
    w.states[T][0] = "unavailable"
    for _ in range(12):
        await step(w, minutes=1)
        if source_of(w, KINDS[0]) == "local_temperature":
            break
    assert source_of(w, KINDS[0]) == "local_temperature"
    entered = w.c._outage[KINDS[0][0]]["since"]
    w.states[T][0] = "21.0"
    w.c._ema_temps = {}
    returned = None
    for _ in range(40):
        await step(w, minutes=1)
        if source_of(w, KINDS[0]) == "remote_temperature":
            returned = w.clock.now_utc()
            break
    assert returned is not None
    assert (returned - entered).total_seconds() >= so.SENSOR_OUTAGE_MIN_DWELL_SECONDS


async def test_a_switch_back_the_device_does_not_confirm_is_not_reported_as_done(world):
    """Success is the source reading back as selected, not a successful service call."""
    w = build(world, KINDS[0])
    await settle(w)
    seen = []

    def deaf(domain, service, data):
        if service == "select_option" and data["option"] == "remote_temperature":
            seen.append(data["option"])
            raise RuntimeError("the device does not accept it")
    w.on_call = deaf
    w.states[T][0] = "unavailable"
    await step(w); await step(w)
    w.states[T][0] = "21.0"
    w.c._ema_temps = {}
    for _ in range(80):
        await step(w, minutes=5)
    assert source_of(w, KINDS[0]) == "local_temperature"
    assert outage(w)["state"] == so.STATE_RESTORE_FAILED
    assert len(seen) == so.SENSOR_OUTAGE_MAX_ATTEMPTS
