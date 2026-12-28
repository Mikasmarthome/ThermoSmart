"""Switch semantics, obsolete decisions, device handover, episode continuity.

Real coordinator, real dispatch and real Learning runtime; only Home Assistant's
state machine and service registry are replaced by an in-memory device.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from custom_components.thermosmart import (
    device_commands, handover as ho, maintenance, trv_control,
)
from custom_components.thermosmart.coordinator import ThermoSmartCoordinator
from custom_components.thermosmart.device_profiles import DeviceProfile
from custom_components.thermosmart.device_profiles.profiles import EUROTRONIC_SPIRIT
from custom_components.thermosmart.export import _learning_research_daily_export
from custom_components.thermosmart.learning.clock import FakeClock
from custom_components.thermosmart.learning.research_daily_schemas import add_trv_commands
from custom_components.thermosmart.learning.runtime.lifecycle import LearningRuntimeMode
from custom_components.thermosmart.learning.runtime.pipeline import MAX_OBSERVATION_GAP_S
from custom_components.thermosmart.learning.storage.research_daily_serialization import (
    deserialize_research_daily_bucket,
)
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
    def __init__(self, state, attributes, reported=None):
        self.state, self.attributes = state, attributes
        self.last_reported = self.last_updated = reported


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
        # Entities report with every cycle unless a test makes one silent (``self.reported[e]``).
        self.reported: dict[str, datetime] = {}
        c.hass.states.get = lambda e: (
            _State(*self.states[e], self.reported.get(e, self.clock.now_utc()))
            if e in self.states else None)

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
    for w in reversed(made):  # stacked patches must be undone last-in, first-out
        w.close()


# ── the one predicate ────────────────────────────────────────────────────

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
    assert w.c._last_live_decision is None, "an obsolete decision is not developed further"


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
            w.c, "climate", "set_temperature", {"entity_id": TRV, "temperature": 30.0},
            kind="maintenance")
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


# ── HVAC watchdog ────────────────────────────────────────────────────────────

WATCHDOG_MODES = ["off", "auto", "heat", "heat_cool", "cool", "dry", "fan_only"]


def _watchdog_world(world, monkeypatch, mode, **kw):
    """Record what the watchdog hands to the command layer, and what reaches the service."""
    w = world(**kw)
    w.c._active_control = True
    for e in w.c.zone_cfg["climate_entities"]:
        w.states[e][0] = mode
        w.states[e][1]["hvac_modes"] = list(WATCHDOG_MODES)
    layer = []
    real = trv_control.async_device_command

    async def spy(owner, domain, service, data, **kwargs):
        layer.append((domain, service, dict(data), kwargs))
        await real(owner, domain, service, data, **kwargs)
    monkeypatch.setattr(trv_control, "async_device_command", spy)
    return w, layer


@pytest.mark.parametrize(("mode", "corrected"), [
    ("auto", True), ("off", True), ("heat_cool", True), ("cool", True), ("dry", True),
    ("fan_only", True), ("heat", False),
])
async def test_watchdog_corrects_the_same_modes_through_the_command_layer(
        world, monkeypatch, mode, corrected):
    w, layer = _watchdog_world(world, monkeypatch, mode, trvs=(TRV, TRV2))
    await w.c._watchdog_hvac(w.c.zone_cfg, {})
    expected = [("climate", "set_hvac_mode", {"entity_id": e, "hvac_mode": "heat"},
                 {"kind": "watchdog"})
                for e in (TRV, TRV2)] if corrected else []
    assert layer == expected
    assert len(w.sent("set_hvac_mode")) == len(expected), "no command bypasses the layer"


@pytest.mark.parametrize("case", ["window", "forecast", "profile", "no_heat", "unavailable"])
async def test_watchdog_conditions_are_unchanged(world, monkeypatch, case):
    w, layer = _watchdog_world(world, monkeypatch, "auto")
    recommendation = {"window": {"window_open": True},
                      "forecast": {"forecast_suppression": 100}}.get(case, {})
    if case == "profile":
        w.c._device_profiles[TRV] = DeviceProfile(
            identifier="t", display_name="t", hvac_watchdog=False)
    elif case == "no_heat":
        w.states[TRV][1]["hvac_modes"] = ["auto", "off"]
    elif case == "unavailable":
        w.states[TRV][0] = "unavailable"
    await w.c._watchdog_hvac(w.c.zone_cfg, recommendation)
    assert not layer and not w.calls


@pytest.mark.parametrize("reason", ["switch", "shutdown"])
async def test_watchdog_sends_nothing_once_the_decision_is_revoked(world, monkeypatch, reason):
    w, _ = _watchdog_world(world, monkeypatch, "auto", trvs=(TRV, TRV2))
    if reason == "shutdown":
        w.c._shutting_down = True
    else:
        monkeypatch.setattr(type(w.c), "cycle_obsolete", True)
    await w.c._watchdog_hvac(w.c.zone_cfg, {})
    assert not w.calls


async def test_watchdog_failure_stays_with_its_device(world, monkeypatch):
    """One device hangs, one refuses, one answers: the cycle goes on and writes setpoints."""
    third = "climate.c"
    monkeypatch.setattr(device_commands, "DEVICE_COMMAND_TIMEOUT_SECONDS", 0.05)
    w, _ = _watchdog_world(world, monkeypatch, "auto", trvs=(TRV, TRV2, third))

    def answer(domain, service, data):
        if service != "set_hvac_mode":
            return None
        if data["entity_id"] == TRV:
            return asyncio.sleep(30)
        if data["entity_id"] == TRV2:
            raise RuntimeError("rejected")
        w.states[third][0] = data["hvac_mode"]
        return None
    w.on_call = answer
    await asyncio.wait_for(w.cycle(), 5)
    assert w.states[third][0] == "heat"
    assert {c[2] for c in w.sent("set_temperature")} == {TRV, TRV2, third}
    await w.cycle()
    assert [c[2] for c in w.sent("set_hvac_mode")] == [TRV, TRV2], "retried, the third is fine"


async def test_watchdog_keeps_the_pause_before_the_setpoint(world, monkeypatch):
    """A device that needs its mode first gets the pause even if it reports the mode at once."""
    w, _ = _watchdog_world(world, monkeypatch, "off")
    w.c._device_profiles[TRV] = EUROTRONIC_SPIRIT
    order = []

    def record(domain, service, data):
        order.append(service)
        if service == "set_hvac_mode":
            w.states[TRV][0] = data["hvac_mode"]
    w.on_call = record
    real_sleep = asyncio.sleep

    async def sleep(seconds, *args):
        if seconds == EUROTRONIC_SPIRIT.setpoint_delay_seconds:
            order.append("pause")
            seconds = 0
        await real_sleep(seconds, *args)
    monkeypatch.setattr(trv_control.asyncio, "sleep", sleep)
    await w.cycle()
    assert order[:3] == ["set_hvac_mode", "pause", "set_temperature"]


# ── Command counters ─────────────────────────────────────────────────────────

CAL, QUIRK, VMODE = "number.a_local_temperature_calibration", "switch.a_open_window", "select.a_trv_mode"


def _counted(w):
    """Counts of today's bucket; every service call the devices saw must be in it exactly once."""
    buckets = w.shadow.research_daily_snapshot()
    total = add_trv_commands(*(b.get("trv_commands") for b in buckets.values()))
    assert sum(n for kinds in total.values() for n in kinds.values()) == len(w.every_call)
    return total


def _counting_world(world, **kw):
    w = world(learning=True, **kw)
    w.every_call = []
    service = w.c.hass.services.async_call

    async def call(domain, name, data=None, blocking=False, **rest):
        w.every_call.append((name, data["entity_id"]))
        await service(domain, name, data, blocking, **rest)
        if name == "turn_off":
            w.states[data["entity_id"]][0] = "off"
        elif name == "set_hvac_mode":
            w.states[data["entity_id"]][0] = data["hvac_mode"]
    w.c.hass.services.async_call = call
    w.c._active_control = True
    return w


def _full_device(w):
    w.states[CAL] = ["0", {}]
    w.states[EXT] = ["15.0", {"unit_of_measurement": "°C"}]
    w.states[SRC] = ["internal", {"options": ["internal", "external"]}]
    w.states[QUIRK] = ["on", {}]
    w.states[VALVE] = ["50", {"min": 0, "max": 100, "step": 1}]
    w.states[VMODE] = ["1", {"options": ["1", "2"]}]
    w.c._auto_calibration_map = {TRV: CAL}
    w.c._auto_ext_temp_map = {TRV: EXT}
    w.c._auto_temp_source_map = {TRV: SRC}
    w.c._auto_valve_map = {TRV: VALVE}
    w.c._auto_valve_mode_map = {TRV: VMODE}
    w.c._auto_quirk_entities = [QUIRK]


REC = {"adjusted_target": 21.0, "trv_setpoint": 21.0, "current_temp": 18.0,
       "fast_room_temp": 18.0, "room_reference_available": True}


@pytest.mark.parametrize(("kind", "count", "send"), [
    ("setpoint", 1, lambda c: c._apply_temperature(c.zone_cfg, dict(REC))),
    ("window_frost", 1, lambda c: c._apply_temperature(c.zone_cfg, {"adjusted_target": None, "window_open": True})),
    ("season", 1, lambda c: c._apply_frost_protection(c.zone_cfg)),
    ("season", 1, lambda c: c._async_summer_valves(c.zone_cfg, None)),
    ("external_temperature", 1, lambda c: c._async_write_external_temp(c.zone_cfg, dict(REC))),
    ("external_temperature", 1, lambda c: c._outage_write_current(dict(REC), TRV)),
    ("temperature_source", 1, lambda c: c._set_temp_source(SRC, "external", TRV)),
    ("calibration", 1, lambda c: c._async_calibrate_trvs(c.zone_cfg, dict(REC))),
    ("device_setting", 1, lambda c: c._async_apply_quirks(c.zone_cfg)),
    ("valve", 1, lambda c: c._async_set_valve_percent(c.zone_cfg, 80.0)),
    ("valve", 2, lambda c: c._async_set_valve_percent(c.zone_cfg, 10.0)),    # opens first, then closes
    ("handover", 1, lambda c: c.async_release_valves()),
])
async def test_every_command_path_is_counted_once_in_its_kind(world, monkeypatch, kind, count, send):
    monkeypatch.setattr(trv_control, "TPI_VALVE_BUMP_DELAY", 0)
    w = _counting_world(world, trv_temp=16.0)
    _full_device(w)
    if kind == "calibration":
        w.states[TRV][1].update(current_temperature=20.0, hvac_action="idle")
    await send(w.c)
    assert _counted(w) == {"trv_1": {kind: count}}


async def test_watchdog_and_mode_commands_are_counted_apart(world):
    w = _counting_world(world, trvs=(TRV, TRV2))
    w.states[TRV2][0] = "off"
    await w.c._watchdog_hvac(w.c.zone_cfg, {})
    assert _counted(w) == {"trv_2": {"watchdog": 1}}, "the thermostat is known by its position"
    w.states[TRV][0], w.c._device_profiles[TRV] = "off", EUROTRONIC_SPIRIT
    await w.c._apply_temperature({**w.c.zone_cfg, "climate_entities": [TRV]}, dict(REC))
    assert _counted(w) == {"trv_1": {"setpoint": 1, "mode": 1}, "trv_2": {"watchdog": 1}}


async def test_returned_source_and_setpoint_count_as_handover(world):
    w = _counting_world(world, trv_temp=26.0)
    _full_device(w)
    w.states[SRC][0], w.states[VMODE][0] = "external", "2"
    w.c._temp_source_owned[SRC] = "external"
    w.c._last_written_setpoints[TRV] = 26.0
    w.c.set_active_control(False)
    await w.cycle()
    assert set(_counted(w)["trv_1"]) == {"handover"}
    assert {name for name, _ in w.every_call} == {"select_option", "set_temperature"}

    w = _counting_world(world)
    _full_device(w)
    w.states[SRC][0] = "external"
    w.c._temp_source_owned[SRC] = "external"
    await w.c._async_restore_temp_source()                        # unload
    assert _counted(w) == {"trv_1": {"handover": 1}}


async def test_maintenance_commands_are_counted(world, monkeypatch):
    monkeypatch.setattr(maintenance, "VALVE_MAINTENANCE_HOLD_SEC", 0)
    monkeypatch.setattr(maintenance, "VALVE_MAINTENANCE_CONFIRM_SEC", 0)
    w = _counting_world(world)
    del w.states[TRV][1]["hvac_action"]
    w.c._is_summer = True
    w.c._now_local = lambda: datetime(2026, 1, 4, maintenance.VALVE_MAINTENANCE_HOUR)
    await w.c._async_valve_maintenance(w.c.zone_cfg, {"adjusted_target": 12.0})
    await w.c._maintenance_task
    assert _counted(w) == {"trv_1": {"maintenance": 2}}


async def test_failed_commands_count_and_refused_ones_do_not(world):
    w = _counting_world(world)

    def fail(*_):
        raise RuntimeError("rejected")
    w.on_call = fail
    await w.c._apply_temperature(w.c.zone_cfg, {**REC, "trv_setpoint": 25.0})
    assert _counted(w) == {"trv_1": {"setpoint": 1}}, "it was sent"
    w.c._shutting_down = True
    await w.c._apply_temperature(w.c.zone_cfg, {**REC, "trv_setpoint": 25.0})
    assert _counted(w) == {"trv_1": {"setpoint": 1}}


async def test_counts_are_kept_per_day_and_exported_without_entity_ids(world):
    w = _counting_world(world)
    w.c.note_device_command("setpoint", TRV)
    w.c.note_device_command("unknown kind", TRV)
    w.clock.advance(24 * 3600)
    w.c.note_device_command("setpoint", TRV)
    w.c.note_device_command("watchdog", TRV)
    block = _learning_research_daily_export(w.c, now=w.clock.now_utc())
    assert [d.get("trv_commands") for d in block["daily"]] == [
        {"trv_1": {"setpoint": 1, "watchdog": 1}}, {"trv_1": {"setpoint": 1}}]
    assert block["summary"]["trv_commands"] == {"trv_1": {"setpoint": 2, "watchdog": 1}}
    assert "climate." not in str(block) and block["available"]


def test_damaged_stored_counts_are_dropped_and_the_day_is_kept():
    raw = {"schema_version": 1, "bucket_date": "2026-01-13", "window_hold_count": 2, "trv_commands": {
        "trv_1": {"setpoint": 3, "watchdog": -1, "valve": True, "x": 4}, "climate.a": {"setpoint": 1},
        "trv_2": "broken"}}
    bucket = deserialize_research_daily_bucket(raw)
    assert bucket.window_hold_count == 2 and bucket.trv_commands == {"trv_1": {"setpoint": 3}}
    assert deserialize_research_daily_bucket({**raw, "trv_commands": 5}).trv_commands == {}


# ── No heat for a while: shown after an hour, learning pauses earlier ─────

async def _no_heat(world, *, cold_min, valve):
    w = world(learning=True, room=19.0)
    if valve:
        w.states[VALVE] = ["20", {"min": 0, "max": 100}]
        w.c._auto_valve_map = {TRV: VALVE}
    await w.shadow.async_setup()
    w.c.set_active_control(True)
    seen: dict[str, list] = {"episodes": [], "adaptation": [], "preheat": [], "comfort_log": []}

    def spy(owner, name, key, arg):
        real = getattr(owner, name)

        def wrapped(*a, **k):
            seen[key].append(k[arg])
            return real(*a, **k)
        setattr(owner, name, wrapped)
    spy(w.shadow, "observe_safe", "episodes", "heating_failure")
    spy(w.shadow, "observe_valve_tpi_safe" if valve else "observe_setpoint_tpi_safe", "adaptation", "disturbed")
    spy(w.shadow, "observe_preheat_timing_safe", "preheat", "disturbed")
    spy(w.c._comfort_start_log, "observe", "comfort_log", "heating_failure")
    room, shown, commands = 19.0, [], []
    for i in range(40):
        z = await w.cycle()
        shown.append(z["heating_failure"])
        commands.append((z["trv_setpoint"], z["tpi_duty_cycle"], list(w.calls)))
        room = room - 0.2 if (i + 1) * 5 <= cold_min else min(21.0, room + 0.3)
        w.states[T][0] = str(round(room, 1))
    learned = (w.zr.valve_tpi if valve else w.zr.setpoint_tpi).serialize()
    return shown, seen, commands, learned


def _minutes_until(flags, suspected):
    """From the start of the suspicion to the first cycle in which the flag is set."""
    first = flags.index(True)
    start = first
    while start and suspected[start - 1]:
        start -= 1
    return (first - start) * 5


@pytest.mark.parametrize("valve", [False, True])
async def test_heating_failure_is_shown_after_an_hour_and_pauses_learning_after_35_minutes(
        world, monkeypatch, caplog, valve):
    from custom_components.thermosmart import coordinator as mod
    shown, seen, commands, learned = await _no_heat(world, cold_min=80, valve=valve)
    assert _minutes_until(shown, seen["episodes"]) == 60 and caplog.text.count("HEATING FAILURE") == 1
    assert shown[-1] is False, "ends when the room is warm again"
    for key in ("adaptation", "preheat", "comfort_log"):
        assert _minutes_until(seen[key], seen["episodes"]) == 35, key
    # The time until it is shown changes nothing but the display.
    monkeypatch.setattr(mod, "HEATING_FAILURE_DELAY_MIN", 35)
    earlier = await _no_heat(world, cold_min=80, valve=valve)
    assert _minutes_until(earlier[0], earlier[1]["episodes"]) == 35
    assert earlier[1:] == (seen, commands, learned)


async def test_no_heat_for_less_than_an_hour_is_never_shown(world, caplog):
    shown, seen, _, _ = await _no_heat(world, cold_min=55, valve=False)
    assert not any(shown) and "HEATING FAILURE" not in caplog.text
    assert _minutes_until(seen["comfort_log"], seen["episodes"]) == 35 and seen["comfort_log"][-1] is False


CONTACT = "binary_sensor.window"


async def _room_follows(world, room_at, *, hours=6, contact_open=False):
    """The room temperature is ``room_at(minutes)``, whatever the heating does. One cycle every 5 min.

    Returns per cycle: shown as heating failure, heat requested, window open."""
    w = world(room=room_at(0), cfg={"window_sensors": [CONTACT]} if contact_open else None)
    if contact_open:
        w.states[CONTACT] = ["off", {}]
    w.c.set_active_control(True)
    for _ in range(3):
        await w.cycle()
    if contact_open:
        w.states[CONTACT][0] = "on"
    seen = []
    for minutes in range(0, hours * 60 + 1, 5):
        w.states[T][0] = str(round(room_at(minutes), 1))
        z = await w.cycle()
        seen.append((z["heating_failure"], z["trv_setpoint"] - z["current_temp"] >= 2.0, z["window_open"]))
    return seen


def _falling(rate_per_hour):
    return lambda minutes: 20.0 - rate_per_hour * minutes / 60


@pytest.mark.parametrize("rate", [1.5, 2.0, 3.0])
async def test_a_room_that_cools_fast_without_heat_is_shown_as_heating_failure(world, rate):
    seen = await _room_follows(world, _falling(rate))
    first = [failure for failure, _, _ in seen].index(True) * 5
    assert 60 <= first <= 120
    assert all(failure for failure, _, _ in seen[first // 5:]), "shown as long as the room keeps cooling"


@pytest.mark.parametrize("rate", [0.6, 1.0])
async def test_a_room_that_cools_slowly_has_a_heat_request_and_no_window_all_the_time(world, rate):
    """Nothing but the rate itself keeps the slow rooms of the next test from being shown."""
    seen = await _room_follows(world, _falling(rate))
    assert all(requested and not window for _, requested, window in seen)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "Known gap: the slope comes from values rounded to 0.1 °C, and one cycle without a step "
    "starts the waiting time anew. Below about 1.2 °C per hour the time is never reached."))
@pytest.mark.parametrize("rate", [0.6, 1.0])
async def test_a_room_that_cools_slowly_without_heat_is_shown_as_heating_failure(world, rate):
    seen = await _room_follows(world, _falling(rate))
    assert any(failure for failure, _, _ in seen)


@pytest.mark.parametrize("room_at", [
    pytest.param(lambda m: 18.0 - 0.01 * m if m < 30 else min(21.0, 17.7 + 0.03 * (m - 30)), id="start of heating"),
    pytest.param(lambda m: 20.0 - 0.025 * m if m < 60 else min(21.0, 18.5 + 0.03 * (m - 60)), id="hot water for an hour"),
    pytest.param(lambda m: 20.0 - 0.1 * m if m < 20 else min(21.0, 18.0 + 0.05 * (m - 20)), id="airing without a contact"),
    pytest.param(lambda m: 18.5 + 1.5 * 0.5 ** (m / 40), id="radiator too small, the room settles lower"),
])
async def test_a_harmless_drop_is_not_shown_as_heating_failure(world, room_at):
    seen = await _room_follows(world, room_at)
    assert any(requested for _, requested, _ in seen)
    assert not any(failure for failure, _, _ in seen)


async def test_a_room_that_cools_with_an_open_window_contact_is_not_shown_as_heating_failure(world):
    seen = await _room_follows(world, _falling(2.0), contact_open=True)
    assert seen[-1][2] and not any(failure for failure, _, _ in seen)
