"""The external source is taken again only when the device's input reports a current value.

Adverse delivery conditions for every path that selects the external source: recovery after a sensor
outage, the restore after an Active Control handover, and ``manage_temp_source``. A completed Home
Assistant service call is not delivery; the strongest observable is the input entity's own report,
which is still not proof that the physical device received it. In-memory devices, no hardware.

The room temperature returns unchanged on purpose: then the regular supply writes nothing while the
device is on its own sensor, and the recovery's own write is the only one.
"""
from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

from custom_components.thermosmart import device_commands
from custom_components.thermosmart import sensor_outage as so
from tests.test_switch_safety_handover import TRV, T
from tests.test_sensor_outage import KINDS, build, outage, settle, source_of, step
from tests.test_device_semantics import NUM, SEL, world  # noqa: F401

MODES = [pytest.param(kind, learning, id=f"{'z2m' if kind[0] == SEL else 'zha'}-learning_{learning}")
         for kind in KINDS for learning in (False, True)]


class _Silent(list):
    """An input entity whose report never follows a write (completed call, nothing reported)."""

    def __setitem__(self, index, value):
        if index != 0:
            super().__setitem__(index, value)

    def report(self, value):
        super().__setitem__(0, value)


async def fallen_back(world, kind, learning):
    w = build(world, kind, learning=learning)
    await settle(w)
    room = w.states[T][0]
    w.states[T][0] = "unavailable"
    await step(w)
    await step(w)
    assert source_of(w, kind) == kind[2]
    w.states[T][0] = room
    return w, room


async def run(w, cycles=16, minutes=5):
    writes, commands = [], []
    for _ in range(cycles):
        a, b = await step(w, minutes=minutes)
        writes += a
        commands += b
    return writes, commands


@pytest.mark.parametrize(("kind", "learning"), MODES)
async def test_a_failed_write_keeps_the_device_on_its_own_sensor(world, kind, learning):
    w, _ = await fallen_back(world, kind, learning)

    def fail(domain, service, data):
        if data.get("entity_id") == NUM:
            raise RuntimeError("write failed")
        if domain == "switch":
            w.states[data["entity_id"]][0] = service.removeprefix("turn_")
    w.on_call = fail
    writes, commands = await run(w, cycles=40)
    assert writes, "the recovery did try to write"
    assert not commands and source_of(w, kind) == kind[2]
    assert outage(w)["state"] == so.STATE_RESTORE_FAILED
    assert len(writes) <= so.SENSOR_OUTAGE_MAX_ATTEMPTS


@pytest.mark.parametrize(("kind", "learning"), MODES)
async def test_a_write_that_does_not_finish_in_time_does_not_allow_the_switch(
        world, monkeypatch, kind, learning):
    monkeypatch.setattr(device_commands, "DEVICE_COMMAND_TIMEOUT_SECONDS", 0.01)
    w, _ = await fallen_back(world, kind, learning)
    inner = w.on_call

    def slow(domain, service, data):
        if data.get("entity_id") == NUM:
            return asyncio.sleep(5)
        return inner(domain, service, data)
    w.on_call = slow
    _, commands = await run(w, cycles=40)
    assert not commands and source_of(w, kind) == kind[2]


@pytest.mark.parametrize(("kind", "learning"), MODES)
async def test_a_completed_write_the_input_never_reports_does_not_allow_the_switch(
        world, kind, learning):
    w, _ = await fallen_back(world, kind, learning)
    w.states[NUM] = _Silent(["17.0", w.states[NUM][1]])
    writes, commands = await run(w, cycles=40)
    assert writes and not commands and source_of(w, kind) == kind[2]
    assert outage(w)["state"] == so.STATE_RESTORE_FAILED


@pytest.mark.parametrize(("kind", "learning"), MODES)
async def test_a_late_report_of_the_input_allows_the_switch_afterwards(world, kind, learning):
    w, room = await fallen_back(world, kind, learning)
    w.states[NUM] = _Silent(["17.0", w.states[NUM][1]])
    order = []
    for _ in range(20):
        writes, commands = await step(w)
        assert not commands
        if writes:
            break
    assert writes
    w.states[NUM].report(room)
    for _ in range(6):
        _, commands = await step(w)
        order += commands
    assert len(order) == 1 and source_of(w, kind) == kind[1]


@pytest.mark.parametrize("entity", [TRV, NUM])
async def test_an_unavailable_device_or_input_is_not_switched(world, entity):
    kind = KINDS[0]
    w, _ = await fallen_back(world, kind, False)
    state = w.states[entity][0]
    w.states[entity][0] = "unavailable"
    _, commands = await run(w, cycles=8)
    assert not commands and source_of(w, kind) == kind[2]
    w.states[entity][0] = state
    await run(w, cycles=8)
    if entity == TRV:
        assert source_of(w, kind) == kind[1], "no attempt was used up while it was away"


@pytest.mark.parametrize("pending", ["reported_late", "never"])
async def test_a_fallback_reported_after_the_sensor_returned_is_not_forgotten(world, pending):
    """The switch to the own sensor was accepted but is reported only after the sensor is back."""
    kind = KINDS[0]
    w = build(world, kind)
    await settle(w)
    w.states[SEL] = _Silent(w.states[SEL])
    room = w.states[T][0]
    w.states[T][0] = "unavailable"
    await step(w)
    _, commands = await step(w)
    assert commands and source_of(w, kind) == kind[1]
    w.states[T][0] = room
    await step(w)
    assert w.c._outage, "kept while the report may be on the way"
    if pending == "never":
        await run(w, cycles=6)
        assert not w.c._outage and source_of(w, kind) == kind[1]
        return
    w.states[SEL] = [kind[2], w.states[SEL][1]]
    await run(w, cycles=12)
    assert source_of(w, kind) == kind[1], "restored after validation, not stranded on its own sensor"


async def test_a_restart_between_write_and_switch_writes_again_before_switching(world):
    kind = KINDS[0]
    w, room = await fallen_back(world, kind, False)
    w.states[NUM] = _Silent(["17.0", w.states[NUM][1]])
    for _ in range(20):
        writes, _ = await step(w)
        if writes:
            break
    saved = w.c.handover_persist()
    w2 = build(world, kind, state=kind[2])
    w2.c.handover_restore(saved)
    w2.states[NUM] = _Silent(["17.0", w2.states[NUM][1]])
    writes, commands = await run(w2, cycles=12)
    assert writes and not commands, "the earlier session's write is not taken as delivery"


async def test_a_restart_while_the_fallback_command_was_unconfirmed_keeps_the_record(world):
    kind = KINDS[0]
    w = build(world, kind)
    await settle(w)
    w.states[SEL] = _Silent(w.states[SEL])
    w.states[T][0] = "unavailable"
    await step(w)
    await step(w)
    saved = w.c.handover_persist()
    assert saved["fallback"][SEL]["phase"] == "entering"
    w2 = build(world, kind, state=kind[1])                     # the report has not arrived yet
    w2.c.handover_restore(saved)
    await run(w2, cycles=1)
    assert w2.c._outage, "an unconfirmed switch survives the restart"
    w2.states[SEL] = [kind[2], w2.states[SEL][1]]             # now it does
    await run(w2, cycles=12)
    assert source_of(w2, kind) == kind[1] and not w2.c._outage


@pytest.mark.parametrize("learning", [False, True])
async def test_active_control_off_during_the_recovery_write_prevents_the_switch(world, learning):
    kind = KINDS[0]
    w, _ = await fallen_back(world, kind, learning)

    def switch_off(domain, service, data):
        if data.get("entity_id") == NUM:
            w.c.set_active_control(False)
    w.on_call = switch_off
    _, commands = await run(w, cycles=10)
    assert not [c for c in commands if c[3] == kind[1]]
    assert source_of(w, kind) == kind[2]


async def test_active_control_off_and_on_does_not_shorten_the_validation(world):
    kind = KINDS[0]
    w = build(world, kind)
    await settle(w)
    w.states[T][0] = "unavailable"
    await step(w)
    await step(w)
    w.c.set_active_control(False)
    await run(w, cycles=2)
    w.c.set_active_control(True)
    _, commands = await run(w, cycles=4)
    assert not commands and source_of(w, kind) == kind[2], "the room sensor is still dead"


@pytest.mark.parametrize(("kind", "learning"), MODES)
async def test_the_handover_restore_waits_for_a_reference_and_a_reported_value(world, kind, learning):
    """Active Control on again after a handover released the source."""
    w = build(world, kind, state=kind[2], learning=learning)
    await settle(w, 1)
    w.c._outage.clear()
    w.c._released_selects[kind[0]] = (kind[2], kind[1])
    room = w.states[T][0]
    w.states[T][0] = "unavailable"
    _, commands = await run(w, cycles=4)
    assert not commands and source_of(w, kind) == kind[2], "no usable reference"
    w.states[T][0] = room
    w.states[NUM] = _Silent(["17.0", w.states[NUM][1]])
    _, commands = await run(w, cycles=2)
    assert not commands and source_of(w, kind) == kind[2], "the input does not report the value"
    w.states[NUM].report(room)
    await run(w, cycles=2)
    assert source_of(w, kind) == kind[1]


async def test_manage_temp_source_selects_only_once_the_input_reports(world):
    kind = KINDS[0]
    w = build(world, kind, state=kind[2], cfg={"manage_temp_source": True})
    w.states[NUM] = _Silent(["17.0", w.states[NUM][1]])
    writes, commands = await run(w, cycles=4)
    assert writes and not commands
    w.states[NUM].report(w.states[T][0])
    _, commands = await run(w, cycles=2)
    assert len(commands) == 1 and source_of(w, kind) == kind[1]


# ── The device names no source (select "unknown") ────────────────────────────

def unnamed(world, kind=KINDS[0], **kw):
    """Reachable TRV and valid room sensor, but the source entity has no usable state."""
    kw.setdefault("cfg", {"manage_temp_source": True})
    return build(world, kind, state="unknown", **kw)


@pytest.mark.parametrize("kind", KINDS)
async def test_unknown_source_is_selected_once_and_reported(world, caplog, kind):
    w = unnamed(world, kind)
    w.states[NUM][0] = "10.0"
    writes, commands = await step(w)
    assert writes and not commands, "the room temperature is supplied; a restart may still settle"
    writes, commands = await run(w, cycles=12)
    assert len(commands) == 1 and source_of(w, kind) == kind[1]
    assert w.c._temp_source_owned[kind[0]] == kind[1], "selected by ThermoSmart, so it is given back"
    assert outage(w)["state"] == so.STATE_NORMAL
    assert len([r for r in caplog.records if "names no temperature source" in r.message
                and r.levelname == "WARNING"]) == 1


async def test_short_unknown_after_a_restart_is_left_alone(world, caplog):
    w = unnamed(world)
    await step(w, minutes=2)
    await step(w, minutes=2)
    w.states[SEL][0] = "remote_temperature"
    _, commands = await run(w, cycles=3)
    assert not commands and SEL not in w.c._temp_source_owned, "the user's selection stays theirs"
    assert "names no temperature source" not in caplog.text


@pytest.mark.parametrize("case", ["trv", "select", "sensor", "input", "option", "summer", "observation"])
async def test_unknown_source_is_not_selected_without_the_conditions(world, caplog, case):
    w = unnamed(world, cfg={"manage_temp_source": case != "option"})
    if case == "input":
        w.states[NUM] = _Silent(["10.0", w.states[NUM][1]])
    elif case == "summer":
        w.c.set_summer_override(True)
    elif case == "observation":
        w.c.set_active_control(False)
    elif case != "option":
        w.states[{"trv": TRV, "select": SEL, "sensor": T}[case]][0] = "unavailable"
    _, commands = await run(w, cycles=6)
    assert not commands
    warned = "names no temperature source" in caplog.text
    assert warned == (case in ("sensor", "input", "option"))
    if case in ("input", "option"):
        assert outage(w)["state"] == so.STATE_SOURCE_UNKNOWN
        assert outage(w)["devices"] == {"trv_1": so.STATE_SOURCE_UNKNOWN}


async def test_unknown_source_that_never_answers_gets_three_commands(world, caplog):
    w = unnamed(world, learning=True)
    w.states[SEL] = _Silent(["unknown", w.states[SEL][1]])
    _, commands = await run(w, cycles=40)
    assert len(commands) == so.SENSOR_OUTAGE_MAX_ATTEMPTS
    assert outage(w)["state"] == so.STATE_SOURCE_UNKNOWN, "stays visible"
    assert caplog.text.count("names no temperature source") == 1
    (day,) = w.shadow.research_daily_snapshot().values()
    assert day["trv_commands"]["trv_1"]["temperature_source"] == so.SENSOR_OUTAGE_MAX_ATTEMPTS

    w.states[TRV][0] = "unavailable"                 # a device out of reach starts no new series
    await run(w, cycles=2)
    w.states[TRV][0] = "heat"
    _, commands = await run(w, cycles=6)
    assert not commands
    w.states[SEL].report("remote_temperature")       # neither does a short report in between ...
    await step(w)
    w.states[SEL].report("unknown")
    _, commands = await run(w, cycles=6)
    assert not commands
    w.states[SEL].report("remote_temperature")       # ... only a source that was stable for a while
    await run(w, cycles=14)
    w.states[SEL].report("unknown")
    _, commands = await run(w, cycles=40)
    assert len(commands) == so.SENSOR_OUTAGE_MAX_ATTEMPTS


async def test_source_selected_from_unknown_is_given_back_with_active_control_off(world):
    w = unnamed(world)
    await run(w, cycles=4)
    assert w.states[SEL][0] == "remote_temperature"
    w.c.set_active_control(False)
    await step(w)
    assert w.states[SEL][0] == "local_temperature"


# ── The number of attempts is limited, whatever the source reports ───────────

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("between", ["external", "own", "unavailable", "missing"])
@pytest.mark.parametrize("readable", [1, 6])
async def test_a_flapping_source_gets_three_commands(world, kind, between, readable):
    """Unknown long enough for a command, then readable (or gone) for a moment, over and over."""
    w = unnamed(world, kind)
    w.states[kind[0]] = _Silent(w.states[kind[0]])
    entity, total = w.states[kind[0]], []
    for _ in range(12):
        entity.report("unknown")
        total += (await run(w, cycles=3))[1]
        if between == "missing":
            del w.states[kind[0]]
        else:
            entity.report({"external": kind[1], "own": kind[2]}.get(between, between))
        total += (await run(w, cycles=readable))[1]
        w.states[kind[0]] = entity
    assert len(total) == so.SENSOR_OUTAGE_MAX_ATTEMPTS


@pytest.mark.parametrize("kind", KINDS)
async def test_a_source_that_falls_back_to_its_own_sensor_gets_three_commands(world, kind):
    """The selection is confirmed each time, but does not last."""
    w = build(world, kind, state=kind[2], cfg={"manage_temp_source": True})
    total = []
    for _ in range(12):
        total += (await run(w, cycles=3))[1]
        w.states[kind[0]][0] = kind[2]
    assert len(total) == so.SENSOR_OUTAGE_MAX_ATTEMPTS


@pytest.mark.parametrize("answer", ["silent", "refused"])
@pytest.mark.parametrize(("kind", "learning"), MODES)
async def test_a_source_that_stays_on_its_own_sensor_gets_three_commands(
        world, caplog, kind, learning, answer):
    w = build(world, kind, state=kind[2], learning=learning, cfg={"manage_temp_source": True})
    w.states[kind[0]] = _Silent(w.states[kind[0]])
    if answer == "refused":
        def refuse(domain, service, data):
            if data.get("entity_id") == kind[0]:
                raise RuntimeError("no")
        w.on_call = refuse
    commands, at = [], []
    for minute in range(0, 24 * 60, 2):              # a day, with cycles closer than the pause
        _, sent = await step(w, minutes=2)
        commands += sent
        at += [minute] * len(sent)
    assert len(commands) == so.SENSOR_OUTAGE_MAX_ATTEMPTS
    assert min(b - a for a, b in zip(at, at[1:])) * 60 >= so.SENSOR_OUTAGE_RETRY_SECONDS
    assert outage(w)["state"] == so.STATE_RESTORE_FAILED, "visible in the diagnostics"
    assert outage(w)["devices"] == {"trv_1": so.STATE_RESTORE_FAILED}
    assert len([r for r in caplog.records if r.levelname == "WARNING"
                and "stops selecting it" in r.message]) == 1


async def test_a_late_answer_is_still_thermosmarts_selection(world):
    """The device switches after the last attempt: it is given back like any other selection."""
    kind = KINDS[0]
    w = build(world, kind, state=kind[2], cfg={"manage_temp_source": True})
    w.states[SEL] = _Silent(w.states[SEL])
    await run(w, cycles=10)
    w.states[SEL] = [kind[1], w.states[SEL][1]]
    await run(w, cycles=1)
    assert outage(w)["state"] == so.STATE_NORMAL
    assert w.c._temp_source_owned == {SEL: kind[1]}
    w.c.set_active_control(False)
    await step(w)
    assert source_of(w, kind) == kind[2]


@pytest.mark.parametrize("first", ["unknown", "own"])
async def test_after_a_stable_time_the_attempts_start_anew(world, first):
    kind = KINDS[0]
    w = build(world, kind, state="unknown" if first == "unknown" else kind[2],
              cfg={"manage_temp_source": True})
    w.states[SEL] = _Silent(w.states[SEL])
    assert len((await run(w, cycles=20))[1]) == so.SENSOR_OUTAGE_MAX_ATTEMPTS
    w.states[SEL].report(kind[1])
    await run(w, cycles=14)                          # more than an hour
    w.states[SEL].report(kind[2])
    assert len((await run(w, cycles=40))[1]) == so.SENSOR_OUTAGE_MAX_ATTEMPTS


async def test_a_device_that_names_its_source_again_gets_a_new_chance(world):
    """Three commands went unanswered while it was unknown; now it reads its own sensor for good."""
    kind = KINDS[0]
    w = unnamed(world)
    w.states[SEL] = _Silent(w.states[SEL])
    assert len((await run(w, cycles=20))[1]) == so.SENSOR_OUTAGE_MAX_ATTEMPTS
    w.states[SEL] = [kind[2], w.states[SEL][1]]
    _, commands = await run(w, cycles=11)
    assert not commands, "not before it was stable"
    _, commands = await run(w, cycles=5)
    assert len(commands) == 1 and source_of(w, kind) == kind[1]


async def test_a_clock_that_is_set_back_does_not_block_the_attempts(world):
    kind = KINDS[0]
    w = build(world, kind, state=kind[2], cfg={"manage_temp_source": True})
    w.states[SEL] = _Silent(w.states[SEL])
    assert len((await run(w, cycles=1))[1]) == 1
    record = w.c._source_watch[SEL]
    record["last_attempt"] = record["reported_since"] = w.clock.now_utc() + timedelta(days=200)
    assert len((await run(w, cycles=40))[1]) == so.SENSOR_OUTAGE_MAX_ATTEMPTS - 1


async def test_with_the_option_the_users_own_choice_is_overruled(world):
    """Owner decision: the option means that ThermoSmart selects the external source."""
    kind = KINDS[0]
    w = build(world, kind, cfg={"manage_temp_source": True})
    await run(w, cycles=14)
    w.states[SEL][0] = kind[2]
    _, commands = await run(w, cycles=2)
    assert len(commands) == 1 and source_of(w, kind) == kind[1]
    w = build(world, kind, cfg={"manage_temp_source": False})
    await run(w, cycles=2)
    w.states[SEL][0] = kind[2]
    _, commands = await run(w, cycles=4)
    assert not commands and source_of(w, kind) == kind[2]


# ── Active Control off and on again with the option enabled ──────────────────

async def given_back_and_on_again(world, kind, learning):
    """The user's external source, given back by the handover; Active Control is on again."""
    w = build(world, kind, learning=learning, cfg={"manage_temp_source": True})
    await settle(w)
    assert source_of(w, kind) == kind[1] and not w.c._temp_source_owned
    w.c.set_active_control(False)
    _, commands = await run(w, cycles=2)
    assert len(commands) == 1 and source_of(w, kind) == kind[2]
    assert w.c._released_selects == {kind[0]: (kind[2], kind[1])}
    w.c.set_active_control(True)
    return w


@pytest.mark.parametrize("minutes", [2, 5])
@pytest.mark.parametrize(("kind", "learning"), MODES)
async def test_a_source_that_does_not_follow_after_a_handover_gets_three_commands(
        world, kind, learning, minutes):
    """Undoing the switch-off and the option share one limit."""
    w = await given_back_and_on_again(world, kind, learning)
    w.states[kind[0]] = _Silent(w.states[kind[0]])
    at = []
    for minute in range(0, 12 * 60, minutes):
        _, sent = await step(w, minutes=minutes)
        at += [minute] * len(sent)
    assert len(at) == so.SENSOR_OUTAGE_MAX_ATTEMPTS, at
    assert min(b - a for a, b in zip(at, at[1:])) * 60 >= so.SENSOR_OUTAGE_RETRY_SECONDS, at
    assert outage(w)["state"] == so.STATE_RESTORE_FAILED


@pytest.mark.parametrize("room", ["unchanged", "changed"])
@pytest.mark.parametrize(("kind", "learning"), MODES)
async def test_a_source_that_follows_after_a_handover_gets_one_command(world, kind, learning, room):
    w = await given_back_and_on_again(world, kind, learning)
    if room == "changed":
        w.states[T][0] = str(float(w.states[T][0]) + 1.0)
    _, commands = await run(w, cycles=12)
    assert len(commands) == 1 and source_of(w, kind) == kind[1]
    assert not w.c._released_selects and outage(w)["state"] == so.STATE_NORMAL


# ── The device names no source after a sensor outage ─────────────────────────

class _NamesNoOwnSource(list):
    """Selecting the device's own sensor leaves the source entity on ``unknown``."""

    def __init__(self, value, own):
        super().__init__(value)
        self.own = own

    def __setitem__(self, index, value):
        super().__setitem__(index, "unknown" if index == 0 and value == self.own else value)


async def unnamed_after_outage(world, kind, reported="at_once", manage=True, learning=False):
    """Sensor outage; the device given back to its own sensor reports ``unknown``."""
    w = build(world, kind, learning=learning, cfg={"manage_temp_source": manage})
    await settle(w)
    if reported == "at_once":
        w.states[kind[0]] = _NamesNoOwnSource(w.states[kind[0]], kind[2])
    room = w.states[T][0]
    w.states[T][0] = "unavailable"
    total = (await run(w, cycles=2))[1]
    if reported == "later":
        assert source_of(w, kind) == kind[2]
        w.states[kind[0]][0] = "unknown"
    total += (await run(w, cycles=4))[1]
    assert len(total) == 1 and source_of(w, kind) == "unknown" and w.c._outage
    return w, room


@pytest.mark.parametrize("manage", [True, False])
@pytest.mark.parametrize("reported", ["at_once", "later"])
@pytest.mark.parametrize(("kind", "learning"), MODES)
async def test_a_device_without_a_named_source_returns_after_an_outage(
        world, kind, learning, reported, manage):
    """ThermoSmart gave the source back itself, so it restores it with and without the option."""
    w, room = await unnamed_after_outage(world, kind, reported, manage, learning)
    w.states[T][0] = room
    _, commands = await run(w, cycles=2)
    assert not commands, "the recovery is validated as usual"
    writes, commands = await run(w, cycles=12)
    assert writes and len(commands) == 1 and source_of(w, kind) == kind[1]
    assert not w.c._outage and outage(w)["state"] == so.STATE_NORMAL
    assert w.c._temp_source_owned[kind[0]] == kind[1]


@pytest.mark.parametrize("manage", [True, False])
@pytest.mark.parametrize("reported", ["at_once", "later"])
@pytest.mark.parametrize("kind", KINDS)
async def test_a_device_without_a_named_source_gets_three_commands_after_an_outage(
        world, caplog, kind, reported, manage):
    w, room = await unnamed_after_outage(world, kind, reported, manage)
    w.states[kind[0]] = _Silent(w.states[kind[0]])
    w.states[T][0] = room
    at = []
    for minute in range(0, 12 * 60, 2):
        _, sent = await step(w, minutes=2)
        at += [minute] * len(sent)
    assert len(at) == so.SENSOR_OUTAGE_MAX_ATTEMPTS
    assert min(b - a for a, b in zip(at, at[1:])) * 60 >= so.SENSOR_OUTAGE_RETRY_SECONDS
    assert outage(w)["state"] == so.STATE_RESTORE_FAILED
    assert caplog.text.count("stops selecting it") == 1


async def test_the_attempts_after_an_outage_and_of_the_option_are_counted_together(world):
    """The selection is confirmed each time, but the source becomes unknown again."""
    kind = KINDS[0]
    w, room = await unnamed_after_outage(world, kind)
    w.states[T][0] = room
    total = []
    for _ in range(12):
        total += (await run(w, cycles=5))[1]
        w.states[SEL][0] = "unknown"
    assert len(total) == so.SENSOR_OUTAGE_MAX_ATTEMPTS


@pytest.mark.parametrize("case", ["trv", "select", "sensor", "input", "summer", "observation"])
async def test_no_selection_after_an_outage_without_the_conditions(world, case):
    w, room = await unnamed_after_outage(world, KINDS[0])
    w.states[T][0] = room
    if case == "input":
        w.states[NUM] = _Silent(["10.0", w.states[NUM][1]])
    elif case == "summer":
        w.c.set_summer_override(True)
    elif case == "observation":
        w.c.set_active_control(False)
    else:
        w.states[{"trv": TRV, "select": SEL, "sensor": T}[case]][0] = "unavailable"
    _, commands = await run(w, cycles=12)
    assert not [c for c in commands if c[3] == "remote_temperature"]


async def test_a_short_unknown_during_the_recovery_is_no_reason_to_select(world):
    kind = KINDS[0]
    w, room = await fallen_back(world, kind, False)
    await run(w, cycles=1)
    for _ in range(10):                              # never unknown for five minutes
        w.states[SEL][0] = "unknown"
        _, commands = await step(w, minutes=2)
        assert not commands
        w.states[SEL][0] = "unavailable"
        await step(w, minutes=2)


async def test_a_restart_with_an_unnamed_source_after_an_outage(world):
    kind = KINDS[0]
    w, _ = await unnamed_after_outage(world, kind, manage=False)
    saved = w.c.handover_persist()
    w2 = build(world, kind, state="unknown", cfg={"manage_temp_source": False})
    w2.c.handover_restore(saved)
    _, commands = await run(w2, cycles=12)
    assert len(commands) == 1 and source_of(w2, kind) == kind[1] and not w2.c._outage
