"""AL2a: D1 switch semantics, obsolete decisions, device handover, episode continuity.

Real coordinator, real dispatch and real Learning runtime; only Home Assistant's
state machine and service registry are replaced by an in-memory device.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from custom_components.thermosmart import device_commands, handover as ho
from custom_components.thermosmart.coordinator import ThermoSmartCoordinator
from custom_components.thermosmart.learning.clock import FakeClock
from custom_components.thermosmart.learning.runtime.lifecycle import LearningRuntimeMode
from custom_components.thermosmart.learning.runtime.pipeline import MAX_OBSERVATION_GAP_S
from tests.helpers import make_coordinator, make_weather_data
from tests.helpers_ha_runtime import (
    FakeStore, attach_shadow, inject_learned_thermal_state,
)

T = "sensor.test_temp"
TRV, TRV2 = "climate.a", "climate.b"
VALVE = "number.a_valve_position"
EXT = "number.a_external_temperature_input"
SRC = "select.a_temperature_sensor"


class _State:
    def __init__(self, state, attributes):
        self.state, self.attributes = state, attributes


class World:
    """Devices plus coordinator. ``on_call`` can hang, fail or toggle switches."""

    def __init__(self, *, room=18.0, trvs=(TRV,), now=datetime(2026, 1, 13, 9, 0, tzinfo=timezone.utc),
                 cfg=None, store=None, learning=False, trv_temp=20.0):
        self.clock = FakeClock(now)
        conf = {"climate_entities": list(trvs), "temp_sensors": [T], "window_sensors": [],
                "schedule_enabled": False, **(cfg or {})}
        base = make_coordinator(conf, clock=self.clock)
        with patch("homeassistant.helpers.frame.report_usage"):
            self.c = c = ThermoSmartCoordinator(
                base.hass, base.entry, base.weather_engine, clock=self.clock)
        c.set_mode("comfort")
        self.states = {T: [str(room), {}]}
        for e in trvs:
            self.states[e] = ["heat", {"temperature": trv_temp, "min_temp": 5.0, "max_temp": 35.0,
                                       "target_temp_step": 0.5, "hvac_modes": ["heat", "off"],
                                       "current_temperature": room, "hvac_action": "heating"}]
        self.calls: list[tuple] = []
        self.on_call = None
        self.tasks: list = []
        c.hass.states.get = lambda e: _State(*self.states[e]) if e in self.states else None

        async def call(domain, service, data=None, blocking=False, **_):
            data = data or {}
            self.calls.append((domain, service, data.get("entity_id"),
                               data.get("temperature", data.get("value", data.get("option")))))
            if self.on_call is not None:
                r = self.on_call(domain, service, data)
                if asyncio.iscoroutine(r):
                    await r
            e = data.get("entity_id")
            if service == "set_temperature":
                self.states[e][1]["temperature"] = data["temperature"]
            elif service in ("set_value", "select_option"):
                self.states[e][0] = str(data.get("value", data.get("option")))
        c.hass.services.async_call = call
        c.hass.async_create_task = lambda coro, *a, **k: self.tasks.append(
            asyncio.ensure_future(coro)) or self.tasks[-1]
        self.refreshes = 0

        async def refresh():
            self.refreshes += 1
        c.async_request_refresh = refresh
        c.async_refresh = refresh
        self.timers: list = []

        def later(hass, delay, action):
            item = [delay, action]
            self.timers.append(item)
            return lambda: self.timers.remove(item) if item in self.timers else None
        self._later = patch.object(ho, "async_call_later", later)
        self._later.start()
        self.shadow = None
        if learning:
            self.shadow = attach_shadow(c, store=store or FakeStore(), clock=self.clock,
                                        mode=LearningRuntimeMode.CONTROL)

    def close(self):
        self._later.stop()

    async def cycle(self, minutes=5):
        self.calls.clear()
        data = await self.c._async_update_data()
        self.c.data = data
        for t in list(self.tasks):
            if not t.done():
                await asyncio.wait({t}, timeout=0.2)
        self.clock.advance(minutes * 60)
        return data["zone"]

    def sent(self, *services):
        services = services or ("set_temperature", "set_value", "select_option", "set_hvac_mode")
        return [c for c in self.calls if c[1] in services]

    def sp(self, e=TRV):
        return self.states[e][1]["temperature"]

    def h(self):
        return self.c.handover_snapshot()

    @property
    def zr(self):
        return self.shadow._runtime._zone(self.shadow._zone)


@pytest.fixture
def world():
    made = []

    def make(**kw):
        w = World(**kw)
        made.append(w)
        return w
    yield make
    for w in made:
        w.close()


# ── D1: the one predicate ────────────────────────────────────────────────────

@pytest.mark.parametrize("active", [True, False])
@pytest.mark.parametrize("learning", [True, False])
@pytest.mark.parametrize("config", [True, False])
async def test_learning_effective_needs_config_both_switches_and_restore(world, active, learning, config):
    w = world(cfg={"learning_enabled": config})
    w.c.set_learning_switch(learning)
    w.c._active_control = True
    assert w.c._learning_effective() is False, "Active Control not restored yet"
    w.c._active_control = False
    w.c.set_active_control(active)
    assert w.c._learning_effective() is (config and learning and active)
    w.c._shutting_down = True
    assert w.c._learning_effective() is False


@pytest.mark.parametrize(("active", "learning"), [(a, l) for a in (True, False) for l in (True, False)])
async def test_training_and_learned_influence_only_with_both_switches(world, active, learning):
    """2 days of cycles with a mature model: nothing trains and nothing learned is used
    unless both switches are on; with both on, both happen."""
    w = world(learning=True, cfg={"schedule_enabled": True},
              now=datetime(2026, 1, 13, 3, 0, tzinfo=timezone.utc))
    await w.shadow.async_setup()
    inject_learned_thermal_state(w.shadow, heat_rate_c_per_h=0.6, samples=30)
    w.c.set_mode("auto")
    w.c.set_active_control(active)
    w.c.set_learning_switch(learning)
    before = w.zr.orchestrator.serialize_models()
    statuses, cycles0 = set(), w.zr.cycles
    room = 18.0
    for i in range(60):
        room += 0.06 if w.sp() > room else -0.05
        w.states[T][0] = str(round(room, 1))
        z = await w.cycle()
        statuses.add(z["preheat_status"])
    both = active and learning
    assert z["learning_effective"] is both
    assert (w.zr.cycles > cycles0) is both
    assert any(s.startswith("valid") for s in statuses) is both
    if not both:
        assert w.zr.orchestrator.serialize_models() == before, "stored models must not change"
    assert bool(w.c._last_written_setpoints) is active


async def test_status_fields_stay_truthful(world):
    w = world(learning=True)
    await w.shadow.async_setup()
    w.c.set_active_control(False)
    z = await w.cycle()
    assert z["adaptation_mode"] == "shadow_only" and z["learning_effective"] is False
    assert z["_boost_rejection_reason"] == "active_control_off"


async def test_persistence_of_existing_data_continues_while_paused(world):
    store = FakeStore()
    w = world(learning=True, store=store)
    await w.shadow.async_setup()
    inject_learned_thermal_state(w.shadow, heat_rate_c_per_h=2.0)
    w.c.set_active_control(True)
    await w.cycle()
    w.c.set_learning_switch(False)
    for _ in range(3):
        await w.cycle()
    assert store.saves >= 1
    model = next(iter(store.data["zones"].values()))["models"]["heat_rate"]
    assert model["general"]["rate_c_per_h"] == pytest.approx(2.0)


# ── Learned preheat provenance ───────────────────────────────────────────────

async def _preheating_world(world, minutes_before):
    # comfort at 06:00 local (= UTC in tests); learned rate 0.6 °C/h => long learned lead
    start = datetime(2026, 1, 13, 6, 0, tzinfo=timezone.utc) - timedelta(minutes=minutes_before)
    w = world(learning=True, room=19.0, now=start, cfg={"schedule_enabled": True})
    await w.shadow.async_setup()
    inject_learned_thermal_state(w.shadow, heat_rate_c_per_h=0.9, samples=30, afterheat_rise_c=0.0)
    w.c.set_mode("auto")
    w.c.set_active_control(True)
    w.c._now_local = lambda: w.clock.now_utc()
    await w.cycle(0)
    return w


async def test_learned_preheat_ends_when_learning_is_switched_off(world):
    w = await _preheating_world(world, 115)      # deterministic lead for 2 °C is 85 min
    z = await w.cycle()
    assert z["preheat_active"] and z["preheat_source"] == "learned"
    w.c.set_learning_switch(False)
    z = await w.cycle()
    assert not z["preheat_active"] and z["effective_target"] == pytest.approx(18.0)
    assert w.c._preheat_latch is None


async def test_preheat_justified_deterministically_survives_learning_off(world):
    w = await _preheating_world(world, 115)
    for _ in range(8):                           # into the deterministic 85 min window
        z = await w.cycle()
    assert z["preheat_source"] == "deterministic"
    w.states[T][0] = "20.0"                      # the shrinking duration must not end it either
    w.c.set_learning_switch(False)
    for _ in range(3):
        z = await w.cycle()
        assert z["preheat_active"] and z["effective_target"] == pytest.approx(21.0)


# ── Obsolete decisions ───────────────────────────────────────────────────────

@pytest.mark.parametrize("switch", ["learning", "active"])
async def test_toggle_during_dispatch_stops_further_commands_and_training(world, switch):
    w = world(learning=True, trvs=(TRV, TRV2))
    await w.shadow.async_setup()
    from custom_components.thermosmart.device_profiles.capabilities import DeviceProfile
    for e in (TRV, TRV2):                        # sequential writes: an await between devices
        w.c._device_profiles[e] = DeviceProfile("x", "x", setpoint_method="hvac_then_setpoint")
    w.c.set_active_control(True)

    def toggle(domain, service, data):
        if service == "set_temperature" and data["entity_id"] == TRV:
            (w.c.set_learning_switch if switch == "learning" else w.c.set_active_control)(False)
    w.on_call = toggle
    cycles = w.zr.cycles
    z = await w.cycle()
    assert [c[2] for c in w.sent("set_temperature")] == [TRV], "second device must not be commanded"
    assert z["cycle_obsolete"] is True
    assert w.zr.cycles == cycles, "no training from a half-executed decision"
    assert w.refreshes == 1, "a follow-up cycle must run"
    assert w.c._dispatch_consecutive_failures.get(TRV2, 0) == 0, "a refused command is no device failure"


async def test_toggle_before_dispatch_prevents_every_command(world):
    w = world(learning=True)
    await w.shadow.async_setup()
    w.c.set_active_control(True)
    orig = w.c._async_manage_temp_source

    async def toggled(cfg, rec):
        await orig(cfg, rec)
        w.c.set_learning_switch(False)
    w.c._async_manage_temp_source = toggled
    z = await w.cycle()
    assert z["cycle_obsolete"] and not w.sent("set_temperature")
    assert "_boost_rejection_reason" not in z, "an obsolete decision is not developed further"


async def test_toggle_while_waiting_for_weather_uses_the_new_state(world):
    w = world(learning=True)
    await w.shadow.async_setup()
    w.c.set_active_control(True)

    async def weather():
        w.c.set_learning_switch(False)
        return make_weather_data(outdoor_temp=5.0)
    w.c.weather_engine.async_get_data = weather
    z = await w.cycle()
    assert "cycle_obsolete" not in z and z["learning_effective"] is False
    assert w.sent("set_temperature"), "the deterministic decision is valid and is sent"


async def test_rapid_off_on_makes_the_running_decision_obsolete(world):
    w = world(trvs=(TRV, TRV2))
    w.c.set_active_control(True)
    seen = []

    def toggle(domain, service, data):
        if service == "set_temperature" and not seen:
            seen.append(1)
            w.c.set_active_control(False)
            w.c.set_active_control(True)
    w.on_call = toggle
    z = await w.cycle()
    assert z["cycle_obsolete"] and w.refreshes == 1
    assert w.h()["status"] == "superseded"
    w.on_call = None
    z = await w.cycle()
    assert "cycle_obsolete" not in z and w.h()["status"] == "superseded"


async def test_unchanged_switch_calls_do_not_obsolete_a_cycle(world):
    w = world()
    w.c.set_active_control(True)
    g = w.c._control_generation
    w.c.set_active_control(True)
    w.c.set_learning_switch(True)
    assert w.c._control_generation == g


async def test_started_valve_move_is_completed_not_left_wider_open(world):
    w = world(room=20.5)
    w.states[VALVE] = ["80", {"min": 0, "max": 100, "step": 1}]
    w.c._auto_valve_map = {TRV: VALVE}
    w.c.set_active_control(True)

    async def no_sleep(_):
        w.c.set_active_control(False)            # during the bump pause
    with patch("custom_components.thermosmart.trv_control.asyncio.sleep", no_sleep):
        await w.cycle()
    values = [c[3] for c in w.sent("set_value")]
    assert values[0] == 90 and values[-1] < 80


# ── Handover ─────────────────────────────────────────────────────────────────

async def _boosted(world, **kw):
    w = world(**kw)
    w.c.set_active_control(True)
    await w.cycle()
    return w


async def test_handover_replaces_the_boost_once_and_then_stays_silent(world):
    w = await _boosted(world)
    assert w.sp() > 25
    w.c.set_active_control(False)
    await w.cycle(0)
    assert w.sent() == [("climate", "set_temperature", TRV, 21.0)]
    assert w.h()["status"] == "pending" and w.timers[0][0] == ho.HANDOVER_RETRY_SECONDS
    await w.cycle()
    assert not w.sent() and w.h() == {
        "status": "completed", "devices": {"confirmed": 1}, "attempts": 1, "unresolved": []}
    assert not w.timers
    for _ in range(20):
        w.states[T][0] = "15.0"
        await w.cycle()
        assert not w.sent(), "no regulation with Active Control off"


async def test_handover_never_raises_a_setpoint(world):
    w = await _boosted(world, room=22.0)
    w.c._last_written_setpoints.clear()
    w.c._last_commanded_setpoints.clear()
    w.states[TRV][1]["temperature"] = 18.0       # e.g. lowered by hand
    w.c.set_active_control(False)
    await w.cycle()
    assert not w.sent() and w.h()["status"] == "completed"


async def test_no_handover_without_a_transition(world):
    w = world(trv_temp=28.0)
    w.c.set_active_control(False)                # restore of an already inactive zone
    await w.cycle()
    assert w.h() is None and not w.sent()


async def test_open_window_keeps_the_window_setpoint(world):
    w = await _boosted(world, cfg={"window_sensors": ["binary_sensor.w"], "window_open_delay": 0})
    w.states["binary_sensor.w"] = ["on", {}]
    w.c._check_window_open = lambda *a, **k: True
    w.c.set_active_control(False)
    await w.cycle(0)
    await w.cycle()
    assert w.sp() == 5.0 and w.h()["status"] == "completed"


async def test_summer_hands_over_the_frost_setpoint(world):
    w = await _boosted(world, trv_temp=20.0)
    w.c.set_summer_override(True)
    w.c.set_active_control(False)
    await w.cycle(0)
    assert w.sp() == 12.0


async def test_device_limits_apply(world):
    w = await _boosted(world, cfg={"comfort_temp": 21.3})
    w.c.set_active_control(False)
    await w.cycle()
    assert w.sp() == 21.5                        # device step
    w2 = await _boosted(world)
    w2.states[TRV][1]["min_temp"] = 23.0
    w2.c.set_active_control(False)
    await w2.cycle(0)
    assert w2.sp() == 23.0


async def test_failing_device_is_bounded_and_reported(world):
    w = await _boosted(world, trvs=(TRV, TRV2))
    w.c.set_active_control(False)

    def fail(domain, service, data):
        if service == "set_temperature" and data["entity_id"] == TRV2:
            raise RuntimeError("no route")
    w.on_call = fail
    sent = 0
    for _ in range(10):
        await w.cycle(0)
        sent += len([c for c in w.sent("set_temperature") if c[2] == TRV2])
    assert sent == ho.HANDOVER_MAX_ATTEMPTS
    assert w.h()["status"] == "incomplete"
    assert w.h()["devices"] == {"confirmed": 1, "failed": 1}
    assert not w.timers
    w.on_call = None
    w.c.set_active_control(True)                 # notification is withdrawn, control resumes
    assert w.h()["status"] == "incomplete" and w.c._handover_notified is False


async def test_unavailable_device_is_reported_not_retried_forever(world):
    w = await _boosted(world)
    w.states[TRV][0] = "unavailable"
    w.c.set_active_control(False)
    for _ in range(8):
        await w.cycle(0)
    assert w.h()["status"] == "pending", "waiting costs no command, only time limits it"
    for _ in range(4):
        await w.cycle(5)
    assert w.h()["status"] == "incomplete" and w.h()["devices"] == {"unavailable": 1}
    assert not w.timers
    w.states[TRV][0] = "heat"
    await w.cycle()
    assert not w.sent(), "no late write once the handover has ended"


async def test_accepted_but_never_reported_is_incomplete(world):
    w = await _boosted(world)
    w.c.set_active_control(False)

    def swallow(domain, service, data):
        if service == "set_temperature":
            raise_after.append(dict(w.states[TRV][1]))
    raise_after: list = []
    w.on_call = swallow
    # the device keeps reporting its old setpoint
    real = w.c.hass.states.get
    frozen = {**w.states[TRV][1]}
    w.c.hass.states.get = lambda e: _State("heat", frozen) if e == TRV else real(e)
    for _ in range(8):
        await w.cycle(0)
    assert w.h()["status"] == "incomplete" and w.h()["devices"] == {"pending": 1}
    assert len(raise_after) == ho.HANDOVER_MAX_ATTEMPTS


async def test_report_lagging_behind_the_last_boost_command_is_not_trusted(world):
    w = await _boosted(world)
    frozen = {**w.states[TRV][1], "temperature": 18.0}       # old report, device really at 28
    real = w.c.hass.states.get
    w.c.hass.states.get = lambda e: _State("heat", frozen) if e == TRV else real(e)
    w.c.set_active_control(False)
    await w.cycle(0)
    assert w.sent("set_temperature") == [("climate", "set_temperature", TRV, 21.0)]


async def test_handover_waits_for_a_command_that_is_still_running(world):
    """A timed-out boost command that ignores cancellation must not arrive after the handover."""
    release = asyncio.Event()
    w = world()
    w.c.set_active_control(True)

    async def hang():
        for _ in range(3):                       # ignores cancellation (bounded for teardown)
            try:
                await release.wait()
                return
            except asyncio.CancelledError:
                pass
    w.on_call = lambda d, s, data: hang() if s == "set_temperature" and not release.is_set() else None
    with patch.object(device_commands, "DEVICE_COMMAND_TIMEOUT_SECONDS", 0.01), \
         patch.object(device_commands, "_CANCEL_GRACE_SECONDS", 0.01):
        await w.cycle(0)
        w.c.set_active_control(False)
        for _ in range(ho.HANDOVER_MAX_ATTEMPTS + 2):    # waiting costs no attempt
            await w.cycle(0)
        assert w.sp() == 20.0 and not w.sent("set_temperature"), "blocked by the running command"
        assert w.h()["devices"] == {"blocked": 1}
        release.set()
        for _ in range(5):
            await asyncio.sleep(0)
        assert w.sp() > 25, "the late command reached the device"
        await w.cycle(0)
        assert w.sp() == 21.0
        await w.cycle(0)
    assert w.h()["status"] == "completed"


async def test_active_control_on_during_handover_stops_it(world):
    w = await _boosted(world, trvs=(TRV, TRV2))
    w.c.set_active_control(False)

    def on(domain, service, data):
        if service == "set_temperature":
            w.c.set_active_control(True)
    w.on_call = on
    z = await w.cycle(0)
    assert len(w.sent("set_temperature")) == 1
    assert z["cycle_obsolete"] and w.h()["status"] == "superseded" and not w.timers
    assert list(w.h()["devices"].values()) == [1], "the second device was not even tried"


async def test_owned_temperature_source_is_released_first_and_retried(world):
    w = await _boosted(world, cfg={"manage_temp_source": True})
    w.states[SRC] = ["external", {"options": ["internal", "external"]}]
    w.c._auto_temp_source_map = {TRV: SRC}
    w.c._temp_source_owned = {SRC: "external"}
    w.c._external_supply = {TRV: {"value": 18.0, "seen": 18.0, "foreign": False}}
    w.c.set_active_control(False)
    fails = [1]

    def fail_once(domain, service, data):
        if service == "select_option" and fails:
            fails.pop()
            raise RuntimeError("busy")
    w.on_call = fail_once
    await w.cycle(0)
    assert [c[1] for c in w.sent()] == ["select_option", "set_temperature"]
    assert w.c._temp_source_owned == {SRC: "external"}, "ownership kept until it succeeded"
    await w.cycle(0)
    assert w.states[SRC][0] == "internal" and w.c._temp_source_owned == {}
    await w.cycle(0)
    assert w.h()["status"] == "completed" and w.h()["unresolved"] == []


@pytest.mark.parametrize(("source", "reason"), [
    ("external", ho.EXTERNAL_UNCLEAR), (None, ho.EXTERNAL_UNSUPPORTED)])
async def test_unowned_external_temperature_is_reported_not_changed(world, source, reason):
    w = await _boosted(world)
    if source:
        w.states[SRC] = [source, {"options": ["internal", "external"]}]
        w.c._auto_temp_source_map = {TRV: SRC}
    w.c._external_supply = {TRV: {"value": 18.0, "seen": 18.0, "foreign": True}}
    w.c.set_active_control(False)
    for _ in range(3):
        await w.cycle(0)
        assert not w.sent("select_option")
    assert w.h()["status"] == "incomplete" and w.h()["unresolved"] == [reason]
    assert w.c._handover_notified


async def test_direct_valve_position_is_never_invented(world):
    w = world()
    w.states[VALVE] = ["0", {"min": 0, "max": 100, "step": 1}]
    w.c._auto_valve_map = {TRV: VALVE}
    w.c.set_active_control(True)
    await w.cycle()
    assert float(w.states[VALVE][0]) == 100
    w.c.set_active_control(False)
    for _ in range(3):
        await w.cycle(0)
        assert not w.sent("set_value")
    assert w.h()["status"] == "incomplete" and w.h()["unresolved"] == [ho.VALVE_UNSUPPORTED]


async def test_unload_cancels_the_pending_handover_timer(world):
    w = await _boosted(world)
    w.c.set_active_control(False)
    await w.cycle(0)
    assert w.timers
    w.c.cleanup_event_listeners()
    assert not w.timers


async def test_running_valve_maintenance_stops_and_is_handed_over(world):
    w = await _boosted(world, room=21.5)
    started = asyncio.Event()

    async def maintenance():
        await device_commands.async_device_command(
            w.c, "climate", "set_temperature", {"entity_id": TRV, "temperature": 30.0})
        started.set()
        await asyncio.sleep(3600)
        raise AssertionError("must have been cancelled")
    w.c._maintenance_task = asyncio.ensure_future(maintenance())
    await asyncio.wait_for(started.wait(), 5)
    w.c.set_active_control(False)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert w.c._maintenance_task.cancelled()
    await w.cycle(0)
    assert w.sp() == 21.0


# ── Episode continuity ───────────────────────────────────────────────────────

async def _open_heating_episode(world, **kw):
    w = world(learning=True, room=17.0, **kw)
    await w.shadow.async_setup()
    w.c.set_active_control(True)
    room = 17.0
    for _ in range(14):
        room += 0.12
        w.states[T][0] = str(round(room, 2))
        await w.cycle()
    assert w.zr.pipeline._builders["heating"]._active
    w.room = room
    return w


def _record_updates(w):
    seen = []
    for name, model in w.zr.orchestrator.models.items():
        orig = model.update

        def upd(ep, *a, _o=orig, _n=name, **k):
            r = _o(ep, *a, **k)
            seen.append((_n, r.accepted, (ep.end_ts - ep.start_ts).total_seconds() / 60))
            return r
        model.update = upd
    return seen


@pytest.mark.parametrize("switch", ["learning", "active"])
@pytest.mark.parametrize("pause_min", [10, 600])
async def test_a_pause_never_becomes_part_of_an_episode(world, switch, pause_min):
    w = await _open_heating_episode(world)
    seen = _record_updates(w)
    models = w.zr.orchestrator.serialize_models()
    toggle = w.c.set_learning_switch if switch == "learning" else w.c.set_active_control
    toggle(False)
    assert not any(b._active for b in w.zr.pipeline._builders.values())
    assert w.zr.pipeline._traj == []
    assert w.zr.orchestrator.serialize_models() == models
    w.clock.advance(pause_min * 60)
    toggle(True)
    for i in range(24):
        w.room += 0.12 if i < 6 else -0.02
        w.states[T][0] = str(round(w.room, 2))
        w.states[TRV][1]["hvac_action"] = "heating" if i < 6 else "idle"
        await w.cycle()
    assert all(mins < pause_min + 5 or mins <= 24 * 5 for _, _, mins in seen)
    assert all(mins <= 24 * 5 for _, _, mins in seen), seen


async def test_pause_clears_pending_boost_attribution_and_the_applied_boost(world):
    w = world(learning=True, room=18.0, cfg={"comfort_temp": 19.0, "boost_bootstrap_prior_c": 1.5,
                                               "schedule_enabled": True})
    w.c.set_mode("auto")
    w.c._now_local = lambda: w.clock.now_utc()
    await w.shadow.async_setup()
    w.c.set_active_control(True)
    z = await w.cycle()
    z = await w.cycle()
    assert z["_boost_applied_c"] and w.zr.pending_dispatch_records
    factor = w.shadow._boost_model()._state.general.effective_factor
    w.c.set_learning_switch(False)
    assert not w.zr.pending_boost_contexts and not w.zr.pending_dispatch_records
    assert w.zr.pending_boost_outcome is None
    assert w.shadow._boost_model()._state.lifecycle.value not in ("applied", "active")
    assert w.shadow._boost_model()._state.general.effective_factor == factor
    z = await w.cycle()
    assert not z["_boost_applied_c"] and z["trv_setpoint"] <= 28.0


@pytest.mark.parametrize(("gap_min", "kept"), [(5, True), (14, True), (16, False), (2880, False)])
async def test_restart_gap(world, gap_min, kept):
    """A restart may continue an episode only when no more than one cycle was missed."""
    store = FakeStore()
    w = await _open_heating_episode(world, store=store)
    await w.shadow.async_flush()
    w2 = world(learning=True, store=store, now=w.clock.now_utc() + timedelta(minutes=gap_min - 5),
               room=w.room)
    await w2.shadow.async_setup()
    w2.c.set_active_control(True)
    # A known trend, so that only the gap rule decides (without one the first cycle after
    # a start counts as possible heating failure and aborts the episode anyway).
    w2.c._indoor_temp_prev = (w2.c._now_local() - timedelta(minutes=5), w.room - 0.1)
    ep = w2.zr.pipeline._builders["heating"]._episode_id
    assert ep is not None
    await w2.cycle()
    assert (w2.zr.pipeline._builders["heating"]._episode_id == ep) is kept


async def test_silent_sensor_ends_the_episode_even_though_cycles_continue(world):
    w = await _open_heating_episode(world)
    ep = w.zr.pipeline._builders["heating"]._episode_id
    w.states[T][0] = "unavailable"
    for _ in range(int(MAX_OBSERVATION_GAP_S / 300) + 1):
        await w.cycle()
    assert w.zr.pipeline._builders["heating"]._episode_id != ep
    assert not w.zr.pipeline._builders["heating"]._active, "TRV fallback readings are no room data"


async def test_one_missed_cycle_keeps_the_episode(world):
    w = await _open_heating_episode(world)
    ep = w.zr.pipeline._builders["heating"]._episode_id
    w.clock.advance(300)
    w.room += 0.24
    w.states[T][0] = str(round(w.room, 2))
    await w.cycle()
    assert w.zr.pipeline._builders["heating"]._episode_id == ep


async def test_clock_going_backwards_ends_the_episode(world):
    w = await _open_heating_episode(world)
    ep = w.zr.pipeline._builders["heating"]._episode_id
    w.clock.set_utc(w.clock.now_utc() - timedelta(minutes=62))
    await w.cycle()
    assert w.zr.pipeline._builders["heating"]._episode_id != ep


async def test_pause_never_raises(world):
    w = world(learning=True)
    await w.shadow.async_setup()
    w.c.set_active_control(True)
    with patch.object(w.shadow._runtime, "discard_in_progress", side_effect=RuntimeError("x")):
        w.c.set_active_control(False)
    assert w.c._active_control is False and w.shadow.errors >= 1
