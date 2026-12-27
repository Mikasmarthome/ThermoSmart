"""Switch handover with real Home Assistant entries: switches, climate card, restore, reload."""
from __future__ import annotations

import pytest
from homeassistant.core import State
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import mock_restore_cache

from custom_components.thermosmart import device_commands, handover as ho
from tests.helpers_real_ha import (
    add_trvs, advance, call, coordinator_of, entity_id, set_sensor, setup_entry, spin, zone_entry,
)

pytestmark = pytest.mark.usefixtures("enable_custom_integrations")


async def _zone(hass, name="one", *, trvs=None, **cfg):
    assert await async_setup_component(hass, "persistent_notification", {})
    devices = await add_trvs(hass, *(trvs or [f"trv_{name}"]))
    entry = zone_entry(hass, name, trvs=trvs, schedule_enabled=False, **cfg)
    await setup_entry(hass, entry)
    c = coordinator_of(hass, entry)
    c.set_mode("comfort")
    return entry, c, devices


def _switch(hass, entry, what):
    return entity_id(hass, "switch", f"{entry.entry_id}_{what}")


async def _on(hass, entry):
    await call(hass, "switch", "turn_on", _switch(hass, entry, "active_control"))
    await advance(hass, 15)
    await hass.async_block_till_done()


async def _settle(hass, seconds=ho.HANDOVER_RETRY_SECONDS + 1):
    await advance(hass, seconds)
    await hass.async_block_till_done()


async def test_switch_off_lowers_the_boosted_trv_and_nothing_follows(hass):
    entry, c, (trv,) = await _zone(hass)
    await _on(hass, entry)
    assert trv.target_temperature > 25
    await call(hass, "switch", "turn_off", _switch(hass, entry, "active_control"))
    await _settle(hass, 15)
    assert trv.target_temperature == 21.0
    await _settle(hass)
    assert c.handover_snapshot()["status"] == "completed"
    sent = len(trv.calls)
    set_sensor(hass, "temp_one", 15.0)
    for _ in range(4):
        await _settle(hass, 301)
    assert len(trv.calls) == sent


async def test_climate_card_off_hands_over_too(hass):
    entry, c, (trv,) = await _zone(hass)
    await _on(hass, entry)
    climate = entity_id(hass, "climate", f"{entry.entry_id}_climate") \
        if False else next(s.entity_id for s in hass.states.async_all("climate")
                           if s.entity_id != trv.entity_id)
    await call(hass, "climate", "set_hvac_mode", climate, hvac_mode="off")
    await _settle(hass, 15)
    assert trv.target_temperature == 21.0


async def test_off_while_a_command_hangs_is_handed_over_after_it_ended(hass, monkeypatch):
    monkeypatch.setattr(device_commands, "DEVICE_COMMAND_TIMEOUT_SECONDS", 0.05)
    entry, c, (trv,) = await _zone(hass)
    trv.hang = True
    hass.async_create_task(
        call(hass, "switch", "turn_on", _switch(hass, entry, "active_control")))
    await spin()
    await advance(hass, 15)                      # the debounced refresh starts the cycle
    assert trv.calls and c._cycle_running
    trv.hang = False
    await call(hass, "switch", "turn_off", _switch(hass, entry, "active_control"))
    trv.release.set()
    await hass.async_block_till_done()
    for _ in range(3):
        await _settle(hass)
    assert c.handover_snapshot()["status"] == "completed"
    assert trv.target_temperature <= 21.0
    assert trv.calls[-1] == 21.0


async def test_failing_trv_creates_a_notification_and_on_dismisses_it(hass):
    entry, c, (good, bad) = await _zone(hass, trvs=["trv_good", "trv_bad"])
    await _on(hass, entry)
    bad.fail = True
    n = len(bad.calls)
    await call(hass, "switch", "turn_off", _switch(hass, entry, "active_control"))
    for _ in range(6):
        await _settle(hass)
    assert good.target_temperature == 21.0
    assert len(bad.calls) - n == ho.HANDOVER_MAX_ATTEMPTS
    assert c.handover_snapshot()["devices"] == {"confirmed": 1, "failed": 1}
    from homeassistant.components import persistent_notification as pn
    nid = f"thermosmart_handover_{entry.entry_id}"
    assert nid in pn._async_get_or_create_notifications(hass)
    bad.fail = False
    await _on(hass, entry)
    assert nid not in pn._async_get_or_create_notifications(hass)


async def test_restored_off_zone_never_writes(hass):
    mock_restore_cache(hass, [State("switch.thermosmart_one_active_control", "off")])
    entry, c, (trv,) = await _zone(hass)
    for _ in range(3):
        await _settle(hass, 301)
    assert trv.calls == [] and c.handover_snapshot() is None
    assert c._learning_effective() is False


async def test_reload_and_unload_do_not_write_to_the_trv(hass):
    entry, c, (trv,) = await _zone(hass)
    await _on(hass, entry)
    n, boosted = len(trv.calls), trv.target_temperature
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert len(trv.calls) == n and trv.target_temperature == boosted


async def test_unload_during_pending_handover_is_clean(hass):
    entry, c, (trv,) = await _zone(hass)
    await _on(hass, entry)
    trv.fail = True
    await call(hass, "switch", "turn_off", _switch(hass, entry, "active_control"))
    await _settle(hass, 1)
    assert await hass.config_entries.async_unload(entry.entry_id)
    n = len(trv.calls)
    await _settle(hass)
    assert len(trv.calls) == n and c._handover_retry_cancel is None


async def test_learning_pauses_and_resumes_with_real_switches_and_keeps_its_data(hass):
    entry, c, _ = await _zone(hass)
    await _on(hass, entry)
    shadow = c._learning_shadow
    zr = shadow._runtime._zone(shadow._zone)
    assert c._learning_effective() and zr.cycles > 0
    models = zr.orchestrator.serialize_models()
    for what in ("learning", "active_control"):
        await call(hass, "switch", "turn_off", _switch(hass, entry, what))
        await _settle(hass, 15)
        cycles = zr.cycles
        await _settle(hass, 301)
        assert zr.cycles == cycles, what
        assert zr.orchestrator.serialize_models() == models
        await call(hass, "switch", "turn_on", _switch(hass, entry, what))
        await _settle(hass, 15)
        await _settle(hass, 301)
        assert zr.cycles > cycles, what


async def test_learning_off_during_a_running_command_triggers_a_follow_up(hass):
    entry, c, (trv,) = await _zone(hass)
    await _on(hass, entry)
    trv.hang = True
    set_sensor(hass, "temp_one", 20.9)
    refresh = hass.async_create_task(c.async_refresh())
    await spin()
    assert c._cycle_running
    await call(hass, "switch", "turn_off", _switch(hass, entry, "learning"))
    assert c.cycle_obsolete
    trv.hang = False
    trv.release.set()
    await refresh
    await hass.async_block_till_done()
    assert c.data["zone"]["learning_effective"] is False
    assert "cycle_obsolete" not in c.data["zone"], "the follow-up cycle has decided anew"


async def test_reload_resumes_an_open_handover_with_real_restore_data(hass):
    entry, c, (trv,) = await _zone(hass)
    await _on(hass, entry)
    trv.fail = True
    await call(hass, "switch", "turn_off", _switch(hass, entry, "active_control"))
    await _settle(hass, 1)
    assert c.handover_snapshot()["status"] == "pending"
    trv.fail = False
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    fresh = coordinator_of(hass, entry)
    assert fresh is not c
    for _ in range(3):
        await _settle(hass)
    assert trv.target_temperature == 21.0
    assert fresh.handover_snapshot()["status"] == "completed"


async def test_reload_keeps_the_time_a_room_was_not_heated(hass, freezer):
    """Counted for the weekly valve maintenance; the devices come back later than the zone."""
    freezer.move_to("2026-12-09 09:00:00+00:00")
    entry, c, (trv,) = await _zone(hass)
    set_sensor(hass, "temp_one", 23.0)
    trv._attr_current_temperature = 23.0
    trv.async_write_ha_state()
    await _on(hass, entry)
    await c.async_refresh()
    since = c._last_heat
    assert since is not None
    freezer.tick(3 * 86400)
    await c.async_refresh()
    assert c._last_heat == since
    assert await hass.config_entries.async_unload(entry.entry_id)
    hass.states.async_set("sensor.temp_one", "unavailable")
    trv._attr_available = False
    trv.async_write_ha_state()
    freezer.tick(60)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    c = coordinator_of(hass, entry)
    await c.async_refresh()
    assert c._active_control and c.data["zone"]["current_temp"] is None
    assert c._last_heat == since
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


def _notification(hass, notification_id):
    from homeassistant.components import persistent_notification as pn
    return pn._async_get_or_create_notifications(hass).get(notification_id)


def _all_notifications(hass):
    from homeassistant.components import persistent_notification as pn
    return pn._async_get_or_create_notifications(hass)


async def _failure_alarm(hass, c, minutes=60):
    """The room has been falling for so many minutes although heat is requested."""
    from datetime import timedelta
    rec = {"trv_setpoint": 25.0, "current_temp": 18.0, "effective_target": 21.0}
    c._heating_failure_notified = False
    c._indoor_temp_slope = -0.05
    c._heating_failure_since = c._clock.now_utc() - timedelta(minutes=minutes)
    c._check_heating_failure(rec)
    return rec


async def test_heating_failure_is_shown_and_logged_but_not_notified(hass, caplog):
    entry, c, _ = await _zone(hass)
    await _on(hass, entry)
    set_sensor(hass, "temp_one", 18.0)
    rec = await _failure_alarm(hass, c)
    c._check_heating_failure(rec)
    assert c._heating_failure_notified is True and c._heating_failure_pauses_learning is True
    assert caplog.text.count("HEATING FAILURE") == 1
    await c.async_refresh()
    await hass.async_block_till_done()
    status = hass.states.get(entity_id(hass, "sensor", f"{entry.entry_id}_status"))
    assert status.state == "heating_failure" and status.attributes["heating_failure"] is True
    assert hass.states.get(entity_id(hass, "climate", f"{entry.entry_id}_climate")).attributes["heating_failure"] is True
    assert _all_notifications(hass) == {}

    c._check_heating_failure({**rec, "trv_setpoint": 21.0, "current_temp": 21.0})
    await hass.async_block_till_done()
    assert c._heating_failure_notified is False and c._heating_failure_pauses_learning is False
    assert _all_notifications(hass) == {}


async def test_heating_failure_is_not_shown_before_an_hour_but_learning_pauses(hass, caplog):
    entry, c, _ = await _zone(hass)
    await _on(hass, entry)
    set_sensor(hass, "temp_one", 18.0)
    await _failure_alarm(hass, c, minutes=34)
    assert c._heating_failure_pauses_learning is False
    for minutes in (35, 59):
        await _failure_alarm(hass, c, minutes=minutes)
        assert c._heating_failure_pauses_learning is True and c._heating_failure_notified is False
    await c.async_refresh()
    await hass.async_block_till_done()
    status = hass.states.get(entity_id(hass, "sensor", f"{entry.entry_id}_status"))
    assert status.state != "heating_failure" and status.attributes["heating_failure"] is False
    assert hass.states.get(entity_id(hass, "climate", f"{entry.entry_id}_climate")).attributes["heating_failure"] is False
    assert "HEATING FAILURE" not in caplog.text


async def test_heating_failure_notification_of_an_earlier_version_is_closed_at_setup(hass):
    from homeassistant.components import persistent_notification as pn
    assert await async_setup_component(hass, "persistent_notification", {})
    entry = zone_entry(hass, "one", schedule_enabled=False)
    kept = {f"thermosmart_handover_{entry.entry_id}", f"thermosmart_source_handback_{entry.entry_id}",
            "thermosmart_heating_failure_other_zone"}
    old = f"thermosmart_heating_failure_{entry.entry_id}"
    for nid in (old, *kept):
        pn.async_create(hass, "text", "title", nid)
    removed = []
    pn.async_register_callback(
        hass, lambda kind, notes: removed.extend(notes) if kind is pn.UpdateType.REMOVED else None)
    await add_trvs(hass, "trv_one")
    await setup_entry(hass, entry)
    assert removed == [old] and set(_all_notifications(hass)) == kept
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert removed == [old]


@pytest.mark.parametrize(("language", "title", "text"), [
    ("en", "ThermoSmart: please check the temperature source", "was removed or disabled"),
    ("de", "ThermoSmart: Bitte die Temperaturquelle prüfen", "Die Zone **Room** wurde entfernt"),
    ("xx", "ThermoSmart: please check the temperature source", "was removed or disabled"),
])
async def test_notification_is_in_the_language_of_the_instance(hass, language, title, text):
    await _zone(hass)
    hass.config.language = language
    ho.notify_sources_unconfirmed(hass, "gone", "Room", ["select.source"])
    await hass.async_block_till_done()
    shown = _notification(hass, "thermosmart_source_handback_gone")
    assert shown["title"] == title and text in shown["message"]
    assert "select.source" in shown["message"] and "{" not in shown["message"]


async def test_notification_is_not_lost_when_translations_cannot_be_loaded(hass, monkeypatch):
    async def broken(*_a, **_k):
        raise OSError("no translations")
    entry, c, _ = await _zone(hass)
    hass.config.language = "de"
    monkeypatch.setattr(ho, "async_get_translations", broken)
    c._notify_handover(["notify_handover_setpoint"])
    await hass.async_block_till_done()
    message = _notification(hass, f"thermosmart_handover_{entry.entry_id}")["message"]
    assert "Active Control is off" in message and "did not confirm its normal setpoint" in message


async def test_handover_notification_lists_translated_reasons(hass):
    entry, c, _ = await _zone(hass)
    hass.config.language = "de"
    c._notify_handover(["notify_handover_setpoint", "notify_handover_source"])
    await hass.async_block_till_done()
    message = _notification(hass, f"thermosmart_handover_{entry.entry_id}")["message"]
    assert "Die aktive Steuerung ist" in message and "\n- Ein Thermostat hat" in message
    assert message.count("\n- ") == 2 and "{" not in message


async def test_withdrawn_notification_does_not_appear_late(hass):
    entry, c, _ = await _zone(hass)
    c._notify_handover(["notify_handover_setpoint"])
    c._notify_handover(None)                      # withdrawn before the texts are loaded
    await hass.async_block_till_done()
    assert _notification(hass, f"thermosmart_handover_{entry.entry_id}") is None
