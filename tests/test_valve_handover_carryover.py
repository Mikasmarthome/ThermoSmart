"""Carry-over safety: external source, direct valve, restart, late commands."""
from __future__ import annotations

import asyncio

import pytest

from custom_components.thermosmart import device_commands, handover as ho
from tests.test_switch_safety_handover import EXT, SRC, TRV, VALVE, T, World, _boosted

MODE = "select.a_trv_mode"
NAMES = [("internal", "external"), ("local_temperature", "remote_temperature")]


@pytest.fixture
def world():
    made = []

    def make(**kw):
        made.append(World(**kw))
        return made[-1]
    yield make
    for w in reversed(made):  # stacked patches must be undone last-in, first-out
        w.close()


def add_external(w, *, own="internal", ext="external", state=None, reading="15.0"):
    w.states[SRC] = [state or ext, {"options": [own, ext]}]
    w.states[EXT] = [reading, {"unit_of_measurement": "°C"}]
    w.c._auto_temp_source_map = {TRV: SRC}
    w.c._auto_ext_temp_map = {TRV: EXT}


async def supplied(world, **kw):
    """ThermoSmart has written the external reading and the device reports it. The user has
    declared that ThermoSmart manages the source, but selected it on the device."""
    w = world(room=18.0, cfg={"manage_temp_source": True})
    add_external(w, **kw)
    w.c.set_active_control(True)
    await w.cycle()
    await w.cycle()
    assert float(w.states[EXT][0]) == 18.0
    return w


# ── external temperature ─────────────────────────────────────────────────

@pytest.mark.parametrize(("own", "ext"), NAMES)
async def test_source_we_supply_goes_back_to_the_device_sensor_and_returns(world, own, ext):
    w = await supplied(world, own=own, ext=ext)
    w.c.set_active_control(False)
    await w.cycle(0)
    assert [c[1] for c in w.sent()] == ["select_option", "set_temperature"], "source before setpoint"
    assert w.states[SRC][0] == own
    await w.cycle(0)
    assert w.h()["status"] == "completed" and not w.sent()
    w.c.set_active_control(True)
    await w.cycle()
    assert w.states[SRC][0] == ext, "the user's configuration is back"
    await w.cycle()                              # confirmed by the device's own report
    assert not w.c._released_selects


async def test_matching_value_alone_is_no_proof_of_ownership(world):
    w = await supplied(world)
    w.c.entry.data = {**w.c.entry.data, "manage_temp_source": False}
    w.c.set_active_control(False)
    for _ in range(5):
        await w.cycle(0)
        assert not w.sent("select_option")
    assert w.h()["unresolved"] == [ho.EXTERNAL_UNCLEAR]


async def test_source_supplied_by_something_else_is_not_touched(world):
    w = await supplied(world)
    w.states[EXT][0] = "18.4"                    # changed without a write of ours
    await w.cycle()
    w.states[EXT][0] = "18.2"
    w.c.set_active_control(False)
    for _ in range(5):
        await w.cycle(0)
        assert not w.sent("select_option")
    assert w.states[SRC][0] == "external"
    assert w.h()["unresolved"] == [ho.EXTERNAL_UNCLEAR] and w.h()["status"] == "incomplete"


async def test_foreign_change_is_noticed_even_between_the_last_cycle_and_the_handover(world):
    w = await supplied(world)
    w.states[EXT][0] = "18.1"
    w.c.set_active_control(False)
    await w.cycle(0)
    assert not w.sent("select_option")


async def test_rounded_echo_of_the_device_is_still_our_reading(world):
    w = world(room=18.3)
    add_external(w)
    w.states[EXT][1]["step"] = 0.5
    w.c.set_active_control(True)
    await w.cycle()
    w.states[EXT][0] = "18.5"                    # device rounds to 0.5
    await w.cycle()
    await w.cycle()
    assert w.c._supplies_external_temperature(TRV)


async def test_reading_that_never_arrived_proves_nothing(world):
    w = world(room=18.0)
    add_external(w, reading="25.0")
    w.c._auto_ext_temp_map = {TRV: EXT}
    w.c._record_external_write(TRV, 18.0)
    assert not w.c._supplies_external_temperature(TRV)


async def test_zone_without_any_external_input_reports_nothing(world):
    w = await _boosted(world)
    w.states[SRC] = ["internal", {"options": ["internal", "external"]}]
    w.c._auto_temp_source_map = {TRV: SRC}
    w.c.set_active_control(False)
    await w.cycle(0)
    await w.cycle(0)
    assert w.h()["status"] == "completed"


@pytest.mark.parametrize("state", ["local_temperature", "remote_source_offline"])
async def test_device_already_on_its_own_sensor_needs_nothing(world, state):
    w = await supplied(world, own="local_temperature", ext="remote_temperature")
    w.states[SRC][0] = state
    w.c.set_active_control(False)
    await w.cycle(0)
    await w.cycle(0)
    assert w.states[SRC][0] == state and w.h()["status"] == "completed"


async def test_unknown_source_options_are_unsupported(world):
    w = await supplied(world)
    w.states[SRC][1]["options"] = ["a", "b"]
    w.c.set_active_control(False)
    for _ in range(3):
        await w.cycle(0)
    assert w.h()["unresolved"] == [ho.EXTERNAL_UNSUPPORTED] and not w.sent("select_option")


async def test_failed_and_unconfirmed_are_different_results(world):
    w = await supplied(world)

    def refuse(d, s, data):
        if s == "select_option":
            raise RuntimeError("no")
    w.on_call = refuse
    w.c.set_active_control(False)
    n = 0
    for _ in range(8):
        await w.cycle(0)
        n += len(w.sent("select_option"))
    assert n == ho.HANDOVER_MAX_ATTEMPTS
    assert w.h()["unresolved"] == [ho.SOURCE_FAILED]
    w2 = await supplied(world)
    real = w2.c.hass.states.get
    w2.c.hass.states.get = lambda e: type("S", (), dict(
        state="external", attributes={"options": ["internal", "external"]}))() if e == SRC else real(e)
    w2.c.set_active_control(False)
    for _ in range(8):
        await w2.cycle(0)
    assert w2.h()["unresolved"] == [ho.SOURCE_UNCONFIRMED], "an accepted call is no confirmation"


async def test_user_choice_made_while_off_wins_over_restoring(world):
    w = await supplied(world, own="local_temperature", ext="remote_temperature")
    w.c.set_active_control(False)
    await w.cycle(0)
    w.states[SRC][0] = "remote_source_offline"
    w.c.set_active_control(True)
    await w.cycle()
    assert not w.sent("select_option") and not w.c._released_selects


async def test_restoring_the_valve_mode_is_bounded(world):
    w = await valve_world(world)
    w.c.set_active_control(False)
    await w.cycle(0)
    w.c.set_active_control(True)

    def refuse(d, s, data):
        if s == "select_option":
            raise RuntimeError("no")
    w.on_call = refuse
    n = 0
    for _ in range(8):
        await w.cycle()
        n += len(w.sent("select_option"))
    assert n == ho.HANDOVER_MAX_ATTEMPTS


async def test_late_switch_to_external_cannot_undo_the_handover(world):
    """The regular switch to ``external`` still runs when Active Control goes off."""
    release = asyncio.Event()
    w = world(room=18.0, cfg={"manage_temp_source": True})
    add_external(w, state="internal")
    w.c.set_active_control(True)

    async def slow():                            # ignores its first cancellation only
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()
    w.on_call = lambda d, s, data: slow() if data.get("option") == "external" else None
    from unittest.mock import patch
    with patch.object(device_commands, "DEVICE_COMMAND_TIMEOUT_SECONDS", 0.01), \
         patch.object(device_commands, "_CANCEL_GRACE_SECONDS", 0.01):
        await w.cycle(0)
        w.c.set_active_control(False)
        for _ in range(6):                       # waits as long as the old command runs
            await w.cycle(0)
        assert w.h()["status"] == "pending"
        release.set()
        for _ in range(6):
            await asyncio.sleep(0)
        assert w.states[SRC][0] == "external", "the old command did arrive"
        for _ in range(3):
            await w.cycle(0)
    assert w.states[SRC][0] == "internal" and w.h()["status"] == "completed"


# ── direct valve ─────────────────────────────────────────────────────────

async def valve_world(world, mode="1", options=("1", "2")):
    w = world(room=18.0)
    w.states[VALVE] = ["0", {"min": 0, "max": 100}]
    w.c._auto_valve_map = {TRV: VALVE}
    if mode is not None:
        w.states[MODE] = [mode, {"options": list(options)}]
        w.c._auto_valve_mode_map = {TRV: MODE}
    w.c.set_active_control(True)
    await w.cycle()
    return w


async def test_valve_returns_to_the_documented_automatic_mode_and_back(world):
    w = await valve_world(world)
    w.c.set_active_control(False)
    await w.cycle(0)
    assert ("select", "select_option", MODE, "2") in w.sent()
    assert not w.sent("set_value"), "no position is invented"
    await w.cycle(0)
    assert w.h()["status"] == "completed"
    w.c.set_active_control(True)
    await w.cycle()
    assert w.states[MODE][0] == "1"


async def test_valve_already_in_automatic_mode_needs_nothing(world):
    w = await valve_world(world, mode="2")
    w.c.set_active_control(False)
    await w.cycle(0)
    await w.cycle(0)
    assert not w.sent("select_option") and w.h()["status"] == "completed"


@pytest.mark.parametrize("position", ["0", "100"])
@pytest.mark.parametrize(("mode", "options"), [(None, ()), ("x", ("x", "y"))])
async def test_valve_without_known_release_is_reported_for_any_position(world, position, mode, options):
    w = await valve_world(world, mode=mode, options=options)
    w.states[VALVE][0] = position
    w.c.set_active_control(False)
    for _ in range(3):
        await w.cycle(0)
        assert not w.sent("set_value", "select_option")
    assert w.h()["unresolved"] == [ho.VALVE_UNSUPPORTED] and w.h()["status"] == "incomplete"


# ── Summer: a valve on its position ignores the frost setpoint ────────────────

async def summer_world(world):
    w = await valve_world(world)
    w.states[VALVE][0] = "100"
    w.c.set_summer_override(True)
    return w


async def test_in_summer_the_valve_is_closed_and_given_back_to_the_device(world):
    w = await summer_world(world)
    await w.cycle()
    assert w.sent("set_value")[-1][2:] == (VALVE, 0) and w.states[VALVE][0] == "0"
    assert ("select", "select_option", MODE, "2") in w.sent()
    for _ in range(3):
        await w.cycle()
        assert not w.sent("set_value", "select_option"), "the device has it now"
    w.c.set_summer_override(False)
    await w.cycle()
    assert w.states[MODE][0] == "1", "winter takes it again"


async def test_a_valve_that_cannot_be_given_back_still_does_not_heat_the_summer(world):
    w = await summer_world(world)
    w.on_call = lambda d, s, data: (_ for _ in ()).throw(RuntimeError("no"))         if s == "select_option" else None
    n = 0
    for _ in range(8):
        await w.cycle()
        n += len(w.sent("select_option"))
    assert n == ho.HANDOVER_MAX_ATTEMPTS and w.states[VALVE][0] == "0"
    w.on_call = None
    w.c.set_summer_override(False)
    await w.cycle()
    w.c.set_summer_override(True)
    await w.cycle()
    assert w.states[MODE][0] == "2", "the next summer tries again"


async def test_active_control_switched_on_in_summer_leaves_the_valve_with_the_device(world):
    w = await valve_world(world)
    w.c.set_active_control(False)
    await w.cycle(0)
    w.c.set_summer_override(True)
    w.c.set_active_control(True)
    for _ in range(3):
        await w.cycle()
    assert w.states[MODE][0] == "2" and not w.sent("select_option")


# ── Restart and reload ───────────────────────────────────────────────────────

async def test_interrupted_handover_is_resumed_once_the_device_is_back(world):
    w = await supplied(world)
    w.c.set_active_control(False)
    saved = w.c.handover_persist()
    assert saved["open"] and saved["commanded"][TRV] > 25
    w2 = world(room=18.0, cfg={"manage_temp_source": True})
    w2.states.update({k: [v[0], dict(v[1])] for k, v in w.states.items()})
    w2.states[TRV][0] = "unavailable"
    w2.c._auto_temp_source_map, w2.c._auto_ext_temp_map = {TRV: SRC}, {TRV: EXT}
    w2.c.set_active_control(False)
    w2.c.handover_restore(saved)
    assert w2.h()["status"] == "pending"
    await w2.cycle(1)
    assert not w2.sent("set_temperature")
    w2.states[TRV][0] = "heat"
    for _ in range(3):
        await w2.cycle(1)
    assert w2.sp() == 21.0 and w2.states[SRC][0] == "internal" and w2.h()["status"] == "completed"


async def test_resuming_is_bounded_and_needs_active_control_off(world):
    w = await _boosted(world)
    w.c.set_active_control(False)
    data = w.c.handover_persist()
    for resumes, active, expected in ((0, False, "pending"), (1, False, "pending"),
                                      (2, False, None), (0, True, None), (True, False, "pending")):
        c = world().c
        c.set_active_control(active)
        c.handover_restore({**data, "resumes": resumes})
        assert (c.handover_snapshot() or {}).get("status") == expected, (resumes, active)
        if expected:
            assert c.handover_persist()["resumes"] == int(resumes is not True and resumes) + 1


async def test_original_valve_mode_survives_a_restart(world):
    w = await valve_world(world)
    w.c.set_active_control(False)
    await w.cycle(0)
    await w.cycle(0)
    saved = w.c.handover_persist()
    assert not saved["open"]
    w2 = world(room=18.0)
    w2.states[MODE] = ["2", {"options": ["1", "2"]}]
    w2.c._auto_valve_mode_map = {TRV: MODE}
    w2.c.set_active_control(False)
    w2.c.handover_restore(saved)
    assert w2.h() is None
    w2.c.set_active_control(True)
    await w2.cycle()
    assert w2.states[MODE][0] == "1"


@pytest.mark.parametrize("bad", [None, [], {}, {"version": 2}, {"version": 1, "commanded": 5, "released": [1],
    "supply": {"a": 3, "b": {"value": "x"}, "c": {"value": float("nan")}}, "open": "yes", "resumes": "a",
    "owned": {"x": 1}}, {"version": 1, "released": {"s": ["a"]}, "commanded": {"e": "inf"}}])
async def test_malformed_persisted_state_is_ignored(world, bad):
    c = world().c
    c.set_active_control(False)
    c.handover_restore(bad)
    assert c.handover_snapshot() is None and not c._released_selects
    assert not c._external_supply and not c._last_commanded_setpoints


async def test_unreadable_supplier_evidence_after_restart_counts_as_foreign(world):
    for foreign in ("yesterday", True, "2026-01-01T00:00:00", 5):
        c = world().c
        c.set_active_control(False)
        c.handover_restore({"version": 2, "supply": {
            TRV: {"value": 18.0, "seen": 18.0, "foreign": foreign}}})
        assert c._external_supply[TRV]["foreign"] is not None


async def test_supplier_evidence_of_the_earlier_rule_is_not_taken_over(world):
    c = world().c
    c.set_active_control(False)
    c.handover_restore({"version": 1, "commanded": {TRV: 25.0},
                        "supply": {TRV: {"value": 18.0, "seen": 18.0, "foreign": False}}})
    assert not c._external_supply and c._last_commanded_setpoints == {TRV: 25.0}


async def test_observation_gap_boundary(world):
    from custom_components.thermosmart.learning.runtime.pipeline import MAX_OBSERVATION_GAP_S
    from tests.test_switch_safety_handover import _open_heating_episode
    for extra, kept in ((0, True), (1, False)):
        w = await _open_heating_episode(world)
        ep = w.zr.pipeline._builders["heating"]._episode_id
        w.clock.advance(MAX_OBSERVATION_GAP_S - 300 + extra)
        w.room += 0.3
        w.states[T][0] = str(round(w.room, 2))
        await w.cycle()
        assert (w.zr.pipeline._builders["heating"]._episode_id == ep) is kept
