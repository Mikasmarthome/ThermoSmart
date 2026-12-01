"""PBH2 closure: global ownership, related stores, hanging storage and devices, events."""
from __future__ import annotations

import asyncio
import gc

import pytest
from homeassistant.config_entries import ConfigEntryDisabler, ConfigEntryState
from homeassistant.core import State
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.storage import Store
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    mock_restore_cache,
)

import custom_components.thermosmart as integration
from custom_components.thermosmart import device_commands
from custom_components.thermosmart.const import (
    CONF_PRESENCE_PERSONS,
    DOMAIN,
    DOMAIN_GLOBAL_SUMMER,
    DOMAIN_GLOBAL_VACATION,
)
from custom_components.thermosmart.learning.clock import SystemClock
from custom_components.thermosmart.learning.runtime.ha_integration import (
    LearningShadowController,
)
from tests.helpers_pbh2_ha import (
    add_trvs,
    advance,
    call,
    coordinator_of,
    entity_id,
    setup_entry,
    spin,
    zone_entry,
)
from tests.test_pbh2_ha_real_lifecycle import (
    _activate,
    _SlowCycle,
    _stale,
    _switch,
    _unload_all,
)

SHORT = 0.2
_RUNTIME_KEY = __import__("re").compile(r"^thermosmart_learning__[0-9a-f]{16}$")


@pytest.fixture(autouse=True)
def _custom(enable_custom_integrations):
    yield


@pytest.fixture
def short_timeout(monkeypatch):
    monkeypatch.setattr(device_commands, "DEVICE_COMMAND_TIMEOUT_SECONDS", SHORT)
    monkeypatch.setattr(device_commands, "_CANCEL_GRACE_SECONDS", SHORT)


# ── R5: ownership after the hosting zone goes away ──────────────────

def _state(hass, platform, unique_id):
    found = er.async_get(hass).async_get_entity_id(platform, DOMAIN, unique_id)
    state = hass.states.get(found) if found else None
    return None if state is None else state.state


def _globals(hass):
    return (_state(hass, "switch", DOMAIN_GLOBAL_VACATION),
            _state(hass, "select", DOMAIN_GLOBAL_SUMMER))


def _global_registry_entries(hass):
    return [e for e in er.async_get(hass).entities.values()
            if e.unique_id in (DOMAIN_GLOBAL_VACATION, DOMAIN_GLOBAL_SUMMER)]


async def _zones(hass, *names):
    trvs = await add_trvs(hass, *(f"trv_{n}" for n in names))
    entries = [zone_entry(hass, n) for n in names]
    for entry in entries:
        await setup_entry(hass, entry)
    return trvs, entries


async def _remove(hass, entry):
    await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()


async def _disable(hass, entry, disabled=True):
    await hass.config_entries.async_set_disabled_by(
        entry.entry_id, ConfigEntryDisabler.USER if disabled else None)
    await hass.async_block_till_done()


@pytest.mark.parametrize("gone", [_remove, _disable])
async def test_global_controls_move_to_a_remaining_zone(hass, gone):
    trvs, (a, b, c) = await _zones(hass, "a", "b", "c")
    vacation = entity_id(hass, "switch", DOMAIN_GLOBAL_VACATION)
    summer = entity_id(hass, "select", DOMAIN_GLOBAL_SUMMER)
    coordinator_b = coordinator_of(hass, b)
    coordinator_b.set_mode("comfort")
    await call(hass, "select", "select_option", summer, option="off")
    await call(hass, "switch", "turn_on", vacation)
    await hass.async_block_till_done()
    coordinator_b.set_override(19.0)

    await gone(hass, a)

    assert _globals(hass) == ("on", "off")
    assert entity_id(hass, "switch", DOMAIN_GLOBAL_VACATION) == vacation
    owners = _global_registry_entries(hass)
    assert len(owners) == 2
    assert {e.config_entry_id for e in owners} <= {b.entry_id, c.entry_id}
    # Nothing was reloaded or reset to get there.
    assert coordinator_of(hass, b) is coordinator_b
    assert coordinator_b._override == 19.0 and coordinator_b._mode == "vacation"

    # Still controllable, and the previous mode comes back.
    await call(hass, "switch", "turn_off", vacation)
    await hass.async_block_till_done()
    assert coordinator_b._mode == "comfort"
    await call(hass, "switch", "turn_on", vacation)
    await call(hass, "select", "select_option", summer, option="on")
    await hass.async_block_till_done()
    assert coordinator_of(hass, c)._mode == "vacation"
    assert coordinator_of(hass, c)._is_summer

    # The next host can go too.
    host = next(e for e in (b, c)
                if e.entry_id == _global_registry_entries(hass)[0].config_entry_id)
    other = c if host is b else b
    await gone(hass, host)
    assert _globals(hass) == ("on", "on")
    assert len(_global_registry_entries(hass)) == 2
    assert coordinator_of(hass, other)._mode == "vacation"
    await _unload_all(hass, *trvs)


async def test_reenabled_zone_does_not_duplicate_global_controls(hass):
    trvs, (a, b) = await _zones(hass, "a", "b")
    await _disable(hass, a)
    await _disable(hass, a, disabled=False)
    assert a.state is ConfigEntryState.LOADED
    assert _globals(hass) == ("off", "automatic")
    entries = _global_registry_entries(hass)
    assert len(entries) == 2
    assert {e.config_entry_id for e in entries} == {b.entry_id}
    assert all(e.disabled_by is None for e in entries)
    await _unload_all(hass, *trvs)


async def test_removing_the_last_zone_leaves_no_marker(hass):
    trvs, (a, b) = await _zones(hass, "a", "b")
    await _remove(hass, a)
    await _remove(hass, b)
    assert "global_switches_created" not in hass.data[DOMAIN]
    assert "global_summer_select_created" not in hass.data[DOMAIN]
    again = zone_entry(hass, "a")
    await setup_entry(hass, again)
    assert _globals(hass)[0] is not None
    await _unload_all(hass, *trvs)


async def test_owner_reload_during_vacation_keeps_other_overrides(hass):
    trvs, (a, b) = await _zones(hass, "a", "b")
    vacation = entity_id(hass, "switch", DOMAIN_GLOBAL_VACATION)
    await call(hass, "switch", "turn_on", vacation)
    await hass.async_block_till_done()
    coordinator_of(hass, b).set_override(19.0)
    await hass.config_entries.async_reload(a.entry_id)
    await hass.async_block_till_done()
    assert hass.states.get(vacation).state == "on"
    assert coordinator_of(hass, a)._mode == "vacation"
    assert coordinator_of(hass, b)._override == 19.0
    await _unload_all(hass, *trvs)


async def test_owner_reload_during_forced_summer_keeps_other_overrides(hass):
    trvs, (a, b) = await _zones(hass, "a", "b")
    summer = entity_id(hass, "select", DOMAIN_GLOBAL_SUMMER)
    await call(hass, "select", "select_option", summer, option="on")
    await hass.async_block_till_done()
    coordinator_of(hass, b).set_override(19.0)
    await hass.config_entries.async_reload(a.entry_id)
    await hass.async_block_till_done()
    assert hass.states.get(summer).state == "on"
    assert coordinator_of(hass, a)._summer_override is True
    assert coordinator_of(hass, b)._override == 19.0
    await _unload_all(hass, *trvs)


async def test_restart_restores_zone_hosted_global_state(hass):
    trvs = await add_trvs(hass, "trv_a", "trv_b")
    a, b = zone_entry(hass, "a"), zone_entry(hass, "b")
    er.async_get(hass).async_get_or_create(
        "switch", DOMAIN, DOMAIN_GLOBAL_VACATION, suggested_object_id="ts_vacation")
    mock_restore_cache(hass, [State("switch.ts_vacation", "on")])
    await setup_entry(hass, a)
    await setup_entry(hass, b)
    assert hass.states.get("switch.ts_vacation").state == "on"
    assert coordinator_of(hass, a)._mode == coordinator_of(hass, b)._mode == "vacation"
    await _unload_all(hass, *trvs)


async def test_system_entry_installation_is_unaffected(hass):
    trvs = await add_trvs(hass, "trv_a", "trv_b")
    system = MockConfigEntry(
        domain=DOMAIN, data={"entry_type": "system"}, entry_id="system")
    system.add_to_hass(hass)
    a, b = zone_entry(hass, "a"), zone_entry(hass, "b")
    await setup_entry(hass, system)
    await setup_entry(hass, a)
    await setup_entry(hass, b)
    await _remove(hass, a)
    await _disable(hass, b)
    entries = _global_registry_entries(hass)
    assert {e.config_entry_id for e in entries} == {"system"} and len(entries) == 2
    assert "global_switches_created" not in hass.data[DOMAIN]
    await _unload_all(hass, *trvs)


# ── L2: related stores with an invalid top-level structure ──────────

_STORES = ("episodes", "events", "buckets")


def _controller(hass):
    return LearningShadowController(hass, "zonex", clock=SystemClock())


def _keys(controller):
    stores = controller._capture_stores
    return {"episodes": stores.episodes_store().key,
            "events": stores.support_critical_events_store().key,
            "buckets": stores.research_daily_store().key}


def _blocked(controller):
    return {"episodes": controller._episode_store_blocked,
            "events": controller._support_events_store_blocked,
            "buckets": controller._research_store_blocked}


def _errors(controller):
    return {"episodes": controller.episode_last_error(),
            "events": controller.support_critical_events_last_error(),
            "buckets": controller.research_daily_last_error()}


def _put(hass_storage, key, envelope):
    hass_storage[key] = {"version": 1, "minor_version": 1, "key": key, "data": envelope}


async def _force_save_all(controller):
    controller._episode_save_needed = True
    controller._support_critical_events_save_needed = True
    controller._research_daily_save_needed = True
    await controller.async_unload()


@pytest.mark.parametrize("payload", [
    {"unexpected": [1, 2]}, ["a", "b"], "text", {}, None,
    {"episodes": [1], "events": [1], "buckets": [1]},
])
async def test_invalid_structure_is_never_overwritten(hass, hass_storage, payload):
    keys = _keys(_controller(hass))
    envelope = {"store_schema_version": 1, "data": payload}
    for key in keys.values():
        _put(hass_storage, key, dict(envelope))
    controller = _controller(hass)
    await controller.async_setup()
    assert _blocked(controller) == dict.fromkeys(_STORES, True)
    await _force_save_all(controller)
    for name, key in keys.items():
        assert hass_storage[key]["data"] == envelope, name
    if payload is not None:
        assert _errors(controller) == dict.fromkeys(_STORES, "invalid_structure")


@pytest.mark.parametrize("present", [False, True])
async def test_missing_and_valid_stores_keep_working(hass, hass_storage, present):
    keys = _keys(_controller(hass))
    if present:
        # A valid structure with one malformed entry: skipped, never blocking.
        for name, key in keys.items():
            _put(hass_storage, key,
                 {"store_schema_version": 1, "data": {name: {"bad": 5}}})
    controller = _controller(hass)
    await controller.async_setup()
    assert _blocked(controller) == dict.fromkeys(_STORES, False)
    await _force_save_all(controller)
    for name, key in keys.items():
        assert name in hass_storage[key]["data"]["data"]
        assert "bad" not in hass_storage[key]["data"]["data"][name]


async def test_repaired_store_persists_again_in_a_later_session(hass, hass_storage):
    keys = _keys(_controller(hass))
    _put(hass_storage, keys["episodes"], {"store_schema_version": 1, "data": [1]})
    first = _controller(hass)
    await first.async_setup()
    assert first._episode_store_blocked
    _put(hass_storage, keys["episodes"],
         {"store_schema_version": 1, "data": {"episodes": {}}})
    second = _controller(hass)
    await second.async_setup()
    assert not second._episode_store_blocked
    hass_storage.pop(keys["episodes"])
    await _force_save_all(second)
    assert hass_storage[keys["episodes"]]["data"]["data"] == {"episodes": {}}


# ── R4: storage that does not return ────────────────────────────────

class _HangingStorage:
    def __init__(self, monkeypatch):
        self.gate = asyncio.Event()
        self.waiting: list[str] = []
        self.written: list[str] = []
        real = Store.async_save
        hanging = self

        async def save(store, data):
            if store.key.startswith("thermosmart_learning"):
                hanging.waiting.append(store.key)
                await hanging.gate.wait()
                hanging.written.append(store.key)
            return await real(store, data)

        monkeypatch.setattr(Store, "async_save", save)


async def test_unload_is_bounded_and_never_overlaps_writes(
        hass, monkeypatch, caplog):
    monkeypatch.setattr(integration, "LEARNING_UNLOAD_TIMEOUT_SECONDS", SHORT)
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    await _activate(hass, entry)
    old = hass.data[DOMAIN][entry.entry_id]["learning_shadow"]
    saves_before = old.runtime._persistence.save_count
    storage = _HangingStorage(monkeypatch)
    old.runtime.mark_dirty(important=True)

    assert await asyncio.wait_for(
        hass.config_entries.async_unload(entry.entry_id), 5)
    assert entry.state is ConfigEntryState.NOT_LOADED
    assert "not confirmed saved" in caplog.text
    assert storage.written == []  # nothing is claimed to be on disk ...
    assert old.runtime._persistence.save_count == saves_before
    runtime_keys = [k for k in storage.waiting if _RUNTIME_KEY.match(k)]
    assert len(runtime_keys) == 1

    # ... and a new session must not write while that write is still running.
    # (async_block_till_done would wait for the pending write, so it is avoided.)
    assert await asyncio.wait_for(
        hass.config_entries.async_setup(entry.entry_id), 5)
    await spin()
    new = hass.data[DOMAIN][entry.entry_id]["learning_shadow"]
    health = new.runtime.health()
    assert health.persistence_writes_blocked
    assert health.persistence_block_reason == "previous_write_pending"
    assert new._episode_store_blocked and new._research_store_blocked
    coordinator = await _activate(hass, entry)
    new.runtime.mark_dirty(important=True)
    await asyncio.wait_for(coordinator.async_refresh(), 5)
    await asyncio.wait_for(new.async_flush(), 5)
    assert [k for k in storage.waiting if _RUNTIME_KEY.match(k)] == runtime_keys
    assert len(storage.waiting) == len(set(storage.waiting))  # no key written twice
    assert trv.target_temperature != 15.0

    # The write was not cancelled: it completes once storage answers.
    storage.gate.set()
    await hass.async_block_till_done()
    # (the unconfirmed write is not counted as a confirmed save by the old session)
    assert old.runtime._persistence.save_count == saves_before
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    healthy = hass.data[DOMAIN][entry.entry_id]["learning_shadow"]
    assert not healthy.runtime.health().persistence_writes_blocked
    await _unload_all(hass, trv)


# ── C3: handler that ignores cancellation ───────────────────────────

class _Stubborn:
    def __init__(self, trv, *, fail_when_released=False):
        self.release = asyncio.Event()
        self.started: list[float] = []
        self.running = 0
        self._real = trv.async_set_temperature
        self._trv = trv
        self._fail = fail_when_released
        trv.async_set_temperature = self.call

    async def call(self, **kwargs):
        self.started.append(kwargs["temperature"])
        self.running += 1
        try:
            while not self.release.is_set():
                try:
                    await self.release.wait()
                except asyncio.CancelledError:
                    pass
            if self._fail:
                raise RuntimeError("late failure")
        finally:
            self.running -= 1

    def recover(self):
        self.release.set()
        self._trv.async_set_temperature = self._real


async def test_resistant_handler_gets_at_most_one_command(hass, short_timeout):
    bad, good = await add_trvs(hass, "trv_a", "trv_a2")
    entry = zone_entry(hass, "a", trvs=["trv_a", "trv_a2"])
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    stubborn = _Stubborn(bad)
    coordinator.set_mode("night")
    for _ in range(4):
        _stale(bad)
        await asyncio.wait_for(coordinator.async_refresh(), 5)
    assert len(stubborn.started) == 1 and stubborn.running == 1
    assert coordinator._dispatch_consecutive_failures["climate.trv_a"] >= 4
    assert good.target_temperature == stubborn.started[0]

    # Neither a reload nor an unload adds a second one.
    assert await asyncio.wait_for(
        hass.config_entries.async_reload(entry.entry_id), 10)
    await hass.async_block_till_done()
    fresh = await _activate(hass, entry)
    _stale(bad)
    await asyncio.wait_for(fresh.async_refresh(), 5)
    assert len(stubborn.started) == 1 and stubborn.running == 1

    # Once the old call ends, the current intent is sent.
    stubborn.recover()
    await spin()
    assert stubborn.running == 0
    _stale(bad)
    await fresh.async_refresh()
    await hass.async_block_till_done()
    assert bad.target_temperature == good.target_temperature
    await _unload_all(hass, bad, good)


async def test_late_failure_of_an_abandoned_call_is_retrieved(hass, short_timeout):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    unhandled = []
    hass.loop.set_exception_handler(lambda loop, context: unhandled.append(context))
    stubborn = _Stubborn(trv, fail_when_released=True)
    coordinator.set_mode("night")
    await asyncio.wait_for(coordinator.async_refresh(), 5)
    stubborn.recover()
    await spin()
    gc.collect()
    await spin()
    assert stubborn.running == 0 and unhandled == []
    assert device_commands._UNFINISHED[hass] == {}
    await _unload_all(hass, trv)


async def test_cooperative_timeout_leaves_nothing_behind(hass, short_timeout):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a")
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    trv.hang = True
    coordinator.set_mode("night")
    writes = len(trv.calls)
    for _ in range(3):
        await asyncio.wait_for(coordinator.async_refresh(), 5)
    assert len(trv.calls) == writes + 3 and trv.cancelled == 3
    assert device_commands._UNFINISHED[hass] == {}
    await _unload_all(hass, trv)


# ── R6: presence and manual events during a slow cycle ──────────────

async def _slow_zone(hass, **config):
    (trv,) = await add_trvs(hass, "trv_a")
    entry = zone_entry(hass, "a", **config)
    await setup_entry(hass, entry)
    coordinator = await _activate(hass, entry)
    return trv, entry, coordinator


async def _during_slow_cycle(hass, coordinator, action):
    slow = _SlowCycle(coordinator)
    running = hass.async_create_task(coordinator.async_refresh())
    await spin()
    action()
    await spin()
    await advance(hass, 1)
    await advance(hass, 12)
    slow.gate.set()
    await asyncio.wait_for(running, 5)
    await hass.async_block_till_done()
    assert slow.max_running == 1
    return slow


async def test_presence_change_during_slow_cycle_is_applied(hass):
    hass.states.async_set("person.p", "home")
    trv, _entry, coordinator = await _slow_zone(
        hass, **{CONF_PRESENCE_PERSONS: ["person.p"]})
    coordinator.set_mode("auto")
    await coordinator.async_refresh()
    await advance(hass, 15)
    await advance(hass, 30)
    slow = await _during_slow_cycle(
        hass, coordinator, lambda: hass.states.async_set("person.p", "not_home"))
    assert slow.entered == 2
    assert coordinator.data["zone"]["mode"] == "away"
    assert trv.target_temperature == coordinator.data["zone"]["trv_setpoint"]
    await _unload_all(hass, trv)


async def test_presence_delay_expiry_during_slow_cycle_is_not_lost(hass):
    trv, _entry, coordinator = await _slow_zone(hass)
    slow = await _during_slow_cycle(
        hass, coordinator, lambda: coordinator._presence_delay_expired(None))
    assert slow.entered == 2
    await _unload_all(hass, trv)


async def test_manual_trv_change_during_slow_cycle_is_corrected(hass):
    trv, _entry, coordinator = await _slow_zone(hass)
    ours = trv.target_temperature
    slow = await _during_slow_cycle(hass, coordinator, lambda: _stale(trv, 16.0))
    assert slow.entered == 2
    assert trv.target_temperature == ours
    assert coordinator._override is None
    await _unload_all(hass, trv)


async def test_own_command_echo_during_cycle_adds_no_cycle(hass):
    trv, _entry, coordinator = await _slow_zone(hass)
    before = trv.target_temperature
    coordinator.set_mode("night")
    slow = await _during_slow_cycle(hass, coordinator, lambda: None)
    assert trv.target_temperature != before  # the cycle itself changed the device
    assert slow.entered == 1
    await _unload_all(hass, trv)


async def test_manual_change_without_active_control_stays(hass):
    trv, entry, coordinator = await _slow_zone(hass)
    await call(hass, "switch", "turn_off", _switch(hass, entry))
    await advance(hass, 15)
    await advance(hass, 30)
    writes = len(trv.calls)
    await _during_slow_cycle(hass, coordinator, lambda: _stale(trv, 16.0))
    assert trv.target_temperature == 16.0 and len(trv.calls) == writes
    await _unload_all(hass, trv)
