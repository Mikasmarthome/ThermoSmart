<p align="center">
  <img src="https://raw.githubusercontent.com/Mikasmarthome/ThermoSmart/main/custom_components/thermosmart/brand/logo.png" alt="ThermoSmart" width="256"/>
</p>

<h1 align="center">ThermoSmart</h1>
<p align="center"><strong>Self-learning, weather-aware heating control for Home Assistant</strong></p>

<p align="center">
  <a href="https://hacs.xyz"><img src="https://img.shields.io/badge/HACS-Custom-orange.svg" alt="HACS Custom"/></a>
  <a href="https://github.com/Mikasmarthome/ThermoSmart/releases/tag/v1.3.6"><img src="https://img.shields.io/badge/stable-v1.3.6-brightgreen.svg" alt="Stable Release"/></a>
  <a href="https://github.com/Mikasmarthome/ThermoSmart/releases/tag/v1.4.0-beta.4"><img src="https://img.shields.io/badge/pre--release-v1.4.0--beta.4-orange.svg" alt="Pre-release"/></a>
  <img src="https://img.shields.io/badge/status-beta-orange.svg" alt="Beta"/>
  <a href="https://www.home-assistant.io"><img src="https://img.shields.io/badge/HA-2024.12%2B-brightgreen.svg" alt="HA min"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License"/></a>
</p>

---

> ⚠️ **Use at your own risk.** ThermoSmart is not affiliated with Home Assistant or Nabu Casa. It controls physical heating devices. Always set a safe minimum temperature and verify behaviour in Observation mode before enabling Active Control.

---

ThermoSmart observes how your building heats and cools, then uses that data — together with the outdoor temperature and presence detection — to control your TRVs. **One config entry = one heating zone.**

## Why ThermoSmart?

- **Learns your building** — heating rate, heat loss and thermal response derived from real observations in your home, not factory defaults
- **Adapts to conditions** — the current outdoor temperature shapes the heating effort and the pre-heating time. Weather forecasts are not used for control. Wind and solar sensors are optional: they are only recorded as context for what the learning models observe and do not change the target temperature or the heating effort
- **Starts passively** — Observation mode collects data and sends no commands to your heating devices
- **Fully local** — no cloud, no subscription

**Features:** automatic pre-heating · TPI duty-cycle control · room-specific adaptive regulation (learned per room, applied only when it has proven itself) · slope-based window detection · safe fallback when a room sensor stops · diagnostics that show what was learned and what is applied

---

## Dashboard Card

A dedicated Lovelace card — temperature ring, drag-to-set, mode buttons, history sparkline, confidence bar — is bundled with the integration and registered automatically in Home Assistant. **No separate HACS installation is required.**

Add it to a dashboard like any other card:

```yaml
type: custom:thermosmart-card
entity: climate.thermosmart_living_room
```

The card updates together with the integration — there is no separate version to track.

---

## Screenshots

![Three ThermoSmart heating zones displayed in a Lovelace dashboard — each zone shows a temperature ring with current and target temperature, active mode indicator, outdoor temperature, humidity, and mode buttons for Auto, Eco, Night, Comfort, Away and Vacation](brand/screenshots/dashboard-zones.jpeg)

*Three heating zones managed by ThermoSmart. The temperature ring shows current and target temperature at a glance. Mode buttons, outdoor conditions, and a history graph (Actual / Target / Outdoor) are visible per zone. Screenshot uses the bundled ThermoSmart Card, described above.*

---

## Installation

### 1 — Add Custom Repository

HACS → Integrations → **⋮** → **Custom repositories** → URL: `https://github.com/Mikasmarthome/ThermoSmart` → Category: **Integration** → Add

### 2 — Download

HACS → Integrations → find **ThermoSmart** → **Download** → select the latest release → Download

### 3 — Restart and Add

Restart Home Assistant, then: **Settings → Integrations → Add Integration → ThermoSmart**

---

## Setup

Add **ThermoSmart System** first (Summer mode select + Vacation switch), then add each heating zone.

**Observation mode is recommended to start.** With Active Control off, ThermoSmart shows what it would do without sending any commands to your heating devices. Use the first day or two to verify that sensors, temperatures, and schedules are configured correctly — then enable Active Control whenever you're ready. Learning needs Active Control: it is paused in Observation mode, and Observation mode is not a prerequisite.

### Zone Configuration (4 steps)

| Step | Fields |
|---|---|
| **1 – Devices** | Zone name · TRVs · Temperature sensors *(optional)* · Humidity sensors · Window / door sensors · Window delays *(apply to window / door sensors; without one, ThermoSmart detects open windows from the temperature drop)* · Valve maintenance · Calibration invert |
| **2 – Temperatures** | Comfort · Night · Away · Vacation · Eco · Weekday/weekend schedule times |
| **3 – Presence** | Person entities · Home zone · Arrival delay · Departure delay *(minutes; 0 = react immediately)* |
| **4 – Weather** | Weather entity · Outdoor temp/humidity · Wind speed · Solar radiation · Precipitation |

> **Presence delays.** *Departure delay*: how long all selected persons must stay away before ThermoSmart switches to away mode; if someone returns earlier, nothing changes. *Arrival delay*: how long someone must stay home before ThermoSmart switches back to normal heating. Both default to 0 (immediate). The delays apply to real changes only: after a restart or reload ThermoSmart adopts the current presence right away.

> **External temperature sensors are optional.** Since v1.0.3, ThermoSmart automatically uses the TRV's built-in temperature sensor as fallback when no external sensor is configured. Adding a dedicated room sensor improves accuracy, but is not required to get started.

---

## Entities

The IDs below are what a new installation with English names gets. Home Assistant builds an ID from the names at the time the entity is first created, so installations in another language or set up with an earlier version can have different IDs; those are kept.

### Per Zone
| Entity | Description |
|---|---|
| `climate.thermosmart_*` | Virtual thermostat — target/current temp, HVAC mode, presets |
| `select.*_heating_mode` | Heating mode: Auto / Comfort / Eco / Night / Away / Vacation |
| `switch.*_active_control` | Active Control on/off |
| `switch.*_learning_mode` | Learning algorithm on/off |
| `sensor.*_status` | Zone status |
| `sensor.*_learning_progress` | Learning maturity: the share (0–100 %) of the learnable areas that apply to this room and are mature. The attributes say per area what is collected, ready or applied (see *How do I see what ThermoSmart learned?*) |
| `sensor.*_target_temperature` | Configured target temperature (schedule or mode) |
| `sensor.*_preheat_time` | Calculated preheat lead time in minutes |

Additional diagnostic sensors (disabled by default): TRV setpoint · TPI duty-cycle · Weather offset · Temperature slope · Heat loss · Heating power · Outcome score · Solar gain · TRV observations · Window cooling rate · EMA temperature

> **Note:** The learning progress sensor and the Heat Loss, Heating Power, Outcome Score, TRV Observations, and Window Cooling Rate diagnostic sensors are backed by the Learning Engine — their values and extra attributes reflect the Learning Engine's model state.

### Global (ThermoSmart System)
| Entity | Description |
|---|---|
| `select.thermosmart_system_summer_mode` | Summer mode — `automatic` / `on` / `off` |
| `switch.thermosmart_system_vacation_mode` | Vacation mode — all zones → vacation temperature |
| `switch.thermosmart_system_debug_log` | Debug Log — enables `DEBUG` logging for the integration at runtime |

---

## Device Compatibility

ThermoSmart includes a Device Profile system that enables correct behaviour across a wide range of TRVs out of the box. Each profile encodes the device's `target_temp_step`, temperature limits, and any quirks — so ThermoSmart can write precise setpoints without manual calibration.

For devices without a specific profile, ThermoSmart falls back to a generic profile that works with any `climate` entity supporting `set_temperature`.

### Reported working

Reported working with ThermoSmart 1.3.x. Not yet re-confirmed with the control laws, source handling and fallbacks of this release; nothing in this list is hardware-verified for the current version:

| Device | Protocol | Notes |
|---|---|---|
| SONOFF TRVZB | Zigbee (Z2M) | Setpoint control and external room temperature |
| Eve Thermo (SEA80x) | HomeKit | Observation mode only (read-only valve sensor); active control is not part of this report |

**Using a different TRV?** Open a [GitHub Discussion](https://github.com/Mikasmarthome/ThermoSmart/discussions) with your device model and protocol — real-world feedback is the fastest path to a dedicated profile.

### Actively supported — profile-specific behavior

These devices have a named profile with device-specific handling applied automatically.

| Device | Protocol | Profile-specific behavior |
|---|---|---|
| SONOFF TRVZB | Zigbee (Z2M / ZHA) | Controlled by its setpoint. `valve_opening_degree` is a maximum-opening limit and is not written. While Active Control is on, the room temperature is pushed to the external temperature input, and repeated every 30 minutes while the TRV uses it, because the TRV returns to its own sensor when no values arrive. The source selection is supported for Zigbee2MQTT (`temperature_sensor_select`) and ZHA (`external_temperature_sensor`). HVAC watchdog active. |
| Eurotronic Spirit | Zigbee (Z2M / ZHA) | The normal HVAC mode is written before each setpoint where needed: `auto` if the integration offers it, otherwise `heat`. |
| Eurotronic SPZB0001 | Zigbee (Z2M / ZHA) | Same workflow. In Zigbee2MQTT `heat` is the boost function of the device, so ThermoSmart uses `auto`. Direct valve control only while you have set `trv_mode` to `1` (see FAQ). |
| Eurotronic Comet COZB0001 | Zigbee (Z2M / ZHA) | Same mode handling as the SPZB0001. |
| Avatto ME167 | Zigbee (Z2M) | The zone option *Calibration invert* decides the sign of the calibration offset. It is off by default, so the offset is written with the normal sign. Only zones set up before this option existed, and not saved in the settings since, use the inverted sign of the profile. Which sign the device needs has not been confirmed on real hardware. |
| Eve Thermo (HomeKit / SEA80x) | HomeKit | The valve position is exposed as a read-only sensor; ThermoSmart neither writes nor uses it. External temperature, temperature source select, and calibration writes are disabled. |
| Beca BHT-002 | Zigbee (Z2M) | Calibration plausibility limit tightened to ±3 °C to account for known firmware offset behaviour on some revisions. |

### Prepared profiles — standard behavior

These devices have a named profile. Autodetection of valve, calibration, and quirk entities runs as normal. No device-specific overrides apply beyond what the hardware exposes. Dedicated profiles allow future device-specific optimizations and quirks handling while remaining compatible with generic climate devices.

| Device | Protocol |
|---|---|
| Tuya TS0601 | Zigbee (Z2M) |
| Moes TV02 | Zigbee (Z2M) |
| Aqara TRV (SRTS-A01) | Zigbee (Z2M / ZHA) |
| Danfoss Ally | Zigbee (Z2M / ZHA) |
| Bosch BTH-RA | Zigbee (Z2M / ZHA) |

### Warning profiles — observation only recommended

ThermoSmart can monitor these devices, but active setpoint control is not recommended. Cloud-based devices periodically override setpoints from external sources — ThermoSmart would learn the cloud's behaviour rather than your building's.

| Device | Reason |
|---|---|
| tado° | Relies on the tado° cloud API. External setpoints are routinely overridden by the cloud schedule. |
| Daikin Climate | Heat pump / multi-split system. ThermoSmart's TPI control targets single-zone radiator heating and is not designed for this device class. |
| Netatmo Smart Radiator Valve | Cloud connectivity required for primary control. Local entity availability varies by setup. |

### Generic fallback

Any `climate` entity supporting `set_temperature` that does not match a named profile receives the generic fallback profile. Setpoint boost and all auto-detected features (valve, calibration, quirk entities) apply as normal.

| Profile | Applies to |
|---|---|
| Generic TRV | All unrecognised `climate` entities |
| Generic Zigbee TRV | Prepared — platform detection planned |
| Generic HomeKit TRV | Prepared — platform detection planned |

### Protocol compatibility

| Protocol | Obs. Mode | Active Control | Direct Valve | Auto-Calibration |
|---|---|---|---|---|
| **Zigbee2MQTT** | ✅ | ✅ | ⚠️ Eurotronic SPZB0001 only¹ | ✅ auto-detected¹ |
| **ZHA** | ✅ | ✅ setpoint boost | ❌ | ⚠️ device-dependent |
| **Z-Wave JS** | ✅ | ✅ setpoint boost | ❌ | ⚠️ rarely exposed |
| **Matter** | ✅ | ✅ setpoint boost | ❌ | ❌ |
| **Homematic IP** (local) | ✅ | ✅ setpoint boost | ❌ | ⚠️ `temperature_offset` |
| **Fritz!DECT / Bosch** | ✅ | ✅ setpoint boost | ❌ | ❌ |
| **Tado / Netatmo** | ⚠️ | ⚠️ not recommended | ❌ | ❌ |

¹ Auto-detection finds a matching entity and writes values to it — it does not guarantee physical function on every device.

**Direct valve control** needs a valve position entity with a known range *and* a documented way to give the valve back to the TRV on the same device. Today that is only the Eurotronic SPZB0001 in Zigbee2MQTT. Entities such as `level`, `pi_heating_demand` or `heating_demand` are not written: their meaning differs between devices and nothing tells how the TRV takes over again. `valve_opening_degree` is a maximum-opening limit, not a position, and is not written either.

**Setpoint boost** converts TPI duty-cycle to `setpoint = target + duty% × 8 °C` via `climate.set_temperature`. Works on all devices; less precise than direct valve control. While the target stays the same, changes of less than 1.5 °C between two raised setpoints are not sent.

**End of a heat-up:** radiators stay warm after their valve has closed. In every room, also with Learning off, ThermoSmart therefore ends a heat-up a little early: it continues the current rise by 12 minutes and, once that reaches the target, lowers the demand or puts the setpoint below the room temperature for a while. With Learning the number of minutes becomes that of the room.

**Adaptive setpoint** (Learning and Active Control both on): a TRV does not expose how it turns a setpoint into heat, and every model does it differently. ThermoSmart first measures for at least three complete days how well the normal controller does in this room: temperature error, overshoot and number of commands. Then it learns two values from the room temperature, the setpoint offset this room and TRV need to hold the target, and how early a heat-up has to end, and applies them in small steps. If the result is worse or not clearly better than what was measured before, or takes too many commands, it returns to the normal controller and tries again later. The second value is used as soon as several heat-ups have confirmed it, also with the normal controller. Rooms that are already regulated well are otherwise left alone. The setpoint on the TRV can then be up to 2 °C below or a few degrees above your target while the room is on target. With Learning off, everything learned is kept but not used.

**Heat pulses** (part of the adaptive setpoint): many TRVs, for example the SONOFF TRVZB with its default settings, only open or close their valve, at a distance of up to 1 °C from each other. No setpoint can hold a room steady with such a device. If the fine setpoints above do not do well enough in a room, ThermoSmart tries short heating periods of the right length instead: the setpoint is 3 °C above the target for 5 to 30 minutes and then 1 °C below target and room until the next one is due. It keeps whichever of the two works better in this room, so you do not have to choose anything. Expect a setpoint that keeps changing, about 20 to 65 commands a day, and more complete openings and closings of the valve than before, which costs some battery. Rooms with a directly controlled valve are never pulsed.

**Rooms with both kinds of TRVs:** directly controlled valves receive the opening, setpoint TRVs the setpoint. Both follow the same room target and the same learned values.

---

## Summer & Vacation Mode

### Summer Mode (`select.thermosmart_system_summer_mode`)

| Option | Behaviour |
|---|---|
| `automatic` | Activates when the 72 h rolling outdoor average exceeds **18 °C**; deactivates below **15 °C** (3 °C hysteresis prevents rapid toggling) |
| `on` | Forces summer mode — heating disabled, frost protection (12 °C) active |
| `off` | Forces winter mode — normal heating regardless of outdoor temperature |

In summer mode all normal heating is suspended. TRVs are held at 12 °C to keep valves exercised. A directly controlled valve (see *Which TRVs use direct valve control?*) ignores that setpoint, so ThermoSmart closes it and returns it to the TRV's automatic mode, which then keeps the 12 °C itself; when summer mode ends, it takes the valve back. If the TRV refuses the mode change three times, the valve stays closed and under ThermoSmart's control.

### Vacation Mode (`switch.thermosmart_system_vacation_mode`)

Sets all zones to the configured vacation temperature (default 12 °C). Takes priority over schedule and presence detection. Independent of summer mode.

### Valve Maintenance

A valve that stands still for weeks can stick. With *Valve maintenance* enabled (default) and Active Control on, ThermoSmart moves the valves once a week, on Sunday between 03:00 and 04:00: in summer mode, in vacation mode, and in every room that has not been heated for 7 days. ThermoSmart has to observe those 7 days itself, so the first run in the heating season comes at least 7 days after this function was installed. Restarts and reloads do not start the count again, and neither does a gap of less than an hour without readings; switching Active Control off does.

- It opens the valve for 30 seconds and closes it for 30 seconds, using ordinary setpoints. Both times count from the moment the thermostat confirms the setpoint and, if it reports an activity, that it is heating or idle. Then the setpoint that applies at that moment is restored.
- Without a confirmation within 60 seconds it stops. It also stops when a window opens, a switch, the mode or the setpoint changes, or the thermostat or the room sensors fail. ThermoSmart then restores the setpoint, after a restart as well; a thermostat that cannot be reached gets it when it is back. If a command to the thermostat is still unfinished when you disable or remove the room, the setpoint follows as soon as that command has ended. If Home Assistant is stopped before that, the setpoint is restored after the next start, but not in a room that is disabled or removed: check that thermostat yourself. A run that stopped early is not repeated before the next week.
- Learning, window detection by temperature drop, heating failure detection and calibration ignore the run and the hour after its start. Window contacts keep working.
- Thermostats that are off, follow their own schedule, or whose valve position is controlled directly by the TRV's manual mode are left out; the result is then *incomplete*.

The zone's diagnostics show the last run. *completed* means that every thermostat reported all steps. Whether the valve pin really moved cannot be checked from Home Assistant; a thermostat that reports no activity confirms only its setpoint (`setpoint_only`).

---

## Status Values

| Status | Meaning |
|---|---|
| `observation_mode` | Active Control OFF, learning ON (paused) |
| `controlling_no_learning` | Active Control ON, learning OFF: deterministic control |
| `heating_demand` | The room is below target and ThermoSmart asks for heat; no device has confirmed that it is heating |
| `heating` | Below target and at least one TRV reports that it is heating (the device's own report, not a measurement of delivered heat) |
| `idle` | Target reached, maintaining |
| `preheating` | Heating before scheduled comfort time |
| `window_open` | Window detected (sensor or slope), heating paused |
| `away` | All persons away *(for longer than the departure delay)* |
| `vacation` | Vacation mode active |
| `summer` | Summer mode — frost protection only |
| `heating_failure` | Heating commanded but temperature falling 60+ min (shown here and logged as a warning; no notification is sent). Learning from setpoints, valve positions and comfort starts already pauses after 35 min |
| `disabled` | Active Control OFF, learning OFF |

---

## FAQ

**How do I update ThermoSmart?**  
HACS → Integrations → ThermoSmart → **Update** → Restart Home Assistant. Learning data is preserved across updates.

**What does Active Control change on my thermostats?**  
Only what ThermoSmart needs to regulate. With Active Control on it writes setpoints, the valve position and the external room temperature of the thermostats of a zone, and it adjusts the thermostat's calibration offset when a room sensor is configured. It also switches off two settings of the thermostat itself that compete with ThermoSmart, if they exist as switches on the device: **window detection** (`…window_detection…`) and the **internal schedule** (`…schedule…`). It does so whenever it finds one switched on, and it never switches them back on, not even when Active Control is turned off; the state before ThermoSmart changed them is not stored.

**ThermoSmart never changes your child lock or the thermostat's frost protection.** Switches with `child_lock` or `frost_protection` in their entity ID are left exactly as you set them; ThermoSmart does not turn them off, on or back. If the child lock is on and the thermostat then refuses commands, ThermoSmart simply cannot control that thermostat until you unlock it. Earlier versions (up to v1.3.5 and v1.4.0-beta.1) switched these two off automatically; v1.3.6 and v1.4.0-beta.2 no longer do. A child lock or frost protection that an earlier version switched off stays off until you switch it on again: ThermoSmart cannot know which state you had chosen.

**What happens without a room sensor?**  
A zone without a room temperature sensor regulates on the thermostat's own temperature. In that case ThermoSmart does not change the thermostat's calibration offset (your own offset stays as it is), does not write the thermostat's own temperature back to its external temperature input, does not switch its temperature source, and does not use that reading as learning evidence. The same applies while all room sensors of a zone are unusable (see below).

**What is Observation mode?**  
Active Control OFF: ThermoSmart monitors and shows its recommendation, but does not regulate — no setpoints, no `external_temperature_input`, no `valve_opening_degree`, no calibration — and it does not learn. Switch to Active Control when you're ready.

**What happens when I switch Active Control off?**

ThermoSmart drives many TRVs with a temporarily raised setpoint, or a lowered one at the end of a heat-up. When you switch Active Control off, it replaces that once by the normal target temperature (or the window / frost temperature while one of those applies), so the TRV is not left heating at full power. It raises a setpoint only if ThermoSmart itself had lowered it for the current target, tries at most three times per TRV, and then sends nothing more. This needs a running Home Assistant: if it crashes or loses power, every TRV keeps its last setpoint, which can be a raised or a lowered one, until Home Assistant is back. If a device could not be returned to normal operation you get a notification. Two cases always need your attention:

- **Directly controlled valves** (see *Which TRVs use direct valve control?*) are returned to the automatic mode of the TRV and back again when you switch Active Control on. If the TRV does not confirm that, return the valve to its own control.
- **External room temperature:** ThermoSmart stops updating it, so a TRV regulating on it would use a frozen reading. ThermoSmart switches the TRV to its own sensor if it selected the external source itself, or if you enabled *Automatically use external room temperature* and nothing else supplies the reading. Otherwise it leaves the source alone and tells you, because it cannot know whether something else supplies the same value.

A handover interrupted by a restart or reload is continued afterwards. Removing or disabling a zone while Active Control is on also takes back such a setpoint, once. Reloading a zone and stopping Home Assistant do not, because ThermoSmart takes over again. A directly controlled valve is given back to the TRV in all of these cases. If Home Assistant crashes or stays off, a TRV keeps its last setpoint or valve opening until ThermoSmart or you change it.

**Who decides the temperature source of the TRV?** If you enable *Automatically use external room temperature*, ThermoSmart does. While Active Control is on (not in summer mode) and a room sensor gives a valid value that the TRV's external input reports, it selects the external source, also if you or something else had set the TRV to its own sensor. To keep a TRV on its own sensor, turn the option off. If ThermoSmart itself switched a TRV's temperature source to `external` while Active Control was on, it switches that TRV back to `internal` when Active Control is turned off, in summer mode, or when the zone is unloaded. With the option off, ThermoSmart does not select the external source on its own; it only gives back, and later restores, a source as described above and under *A sensor goes offline — what happens?*

**My TRV names no temperature source (`unknown`) — what happens?**  
A TRV can be reachable while its temperature source shows `unknown` in Home Assistant, for example when it reports a value its integration does not offer. It may then regulate on its own sensor although ThermoSmart supplies the room temperature. After 5 minutes ThermoSmart logs one warning and shows `source_unknown` in the diagnostics (`sensor_outage`). If *Automatically use external room temperature* is enabled, it then selects the external source, with at most three attempts even if the source keeps changing between `unknown` and a readable value, and only while a room sensor gives a valid value and the TRV's external input reports it. If the option is off, the source is left alone and you have to select it yourself. The exception is a TRV that ThermoSmart itself gave back to its own sensor during a sensor outage: it is restored after the outage with or without the option, with the same limit of three attempts.

**What do the Learning and Active Control switches actually do together?**  
ThermoSmart combines two independent switches:

- **Learning enabled + Active Control off** — ThermoSmart only monitors. Learning is paused and resumes with Active Control; everything learned so far is kept.
- **Learning disabled + Active Control on** — ThermoSmart controls deterministically using TPI, without anything learned.
- **Learning enabled + Active Control on** — ThermoSmart controls adaptively: the Learning runtime supplies the preheat timing it has learned for the zone, falling back to deterministic defaults until there is enough evidence. It also checks at each start of a comfort period whether the room was warm in time, and lengthens or shortens the next pre-heatings accordingly (by a factor of 0.4 to 1.5, 4 hours at most). On zones whose TRVs are all controlled by valve position it also learns how far the valve must stay open to hold the temperature and how early it has to close before the target. Zones with setpoint TRVs learn the same for the setpoint (see *Adaptive setpoint* above).
- **Both off** — ThermoSmart only monitors that zone.

**Does ThermoSmart still use the outdoor temperature?**

Yes. The proportional TPI gain is fixed. The weight of the outdoor difference is learned within narrow limits where the adaptive valve or setpoint control is in use; everywhere else it is the default. Outdoor temperature still influences heating effort through TPI's built-in outdoor term and shortens or lengthens pre-heating, and the weather forecast is not used: ThermoSmart reacts to the outdoor temperature as it is now, it does not anticipate the weather. (A forecast model exists in the code but is not fed and has no effect on control.) Wind and solar sensors do not change the target or the effort. If the outdoor temperature is missing, the last value is used for up to 6 hours and a mild winter day (10 °C) after that; regulation is less precise then. ThermoSmart no longer applies a hidden outdoor-dependent offset to your desired room temperature; the number written to a TRV can still be a temporary *boosted setpoint* (a control signal to drive the valve harder), which is distinct from the room temperature you asked for.

**How long until the learning algorithm is effective?**  
It depends on the room, the devices and how often your heating runs; there is no fixed time. Learning builds from active heating while Active Control is on. The adaptive regulation of a room measures for at least three complete days how well the normal controller does, and only then tries a learned value; a learned value is applied only if the room confirms it, and is taken back if it does not help or costs too many commands. Until then ThermoSmart controls with its deterministic defaults.

**How do I see what ThermoSmart learned?**

The learning progress sensor (`sensor.*_learning_progress`) and the downloaded diagnostics (`learning_status`) show it, and they read the same data. The value is the share of the learnable areas that apply to this room and are mature; areas your devices cannot use (for example a direct valve in a room with only setpoint TRVs) are left out and say why. The value follows what is learned, not what the last cycle used: an open window or a cycle without pre-heating does not change it. The `learning_state` says where the room stands:

| Learning state | Meaning |
|---|---|
| `learning_disabled` | The Learning switch is off. Nothing learned is applied |
| `active_control_disabled` | Active Control is off. ThermoSmart observes; nothing is applied |
| `insufficient_evidence` / `learning_in_progress` | No or some accepted evidence yet; the deterministic controller is in charge |
| `candidate_evaluation` | A learned value is being confirmed or tried, not yet fully applied |
| `mature_not_applied` | Mature values exist; no cycle used them yet (for example no demand) |
| `applying` | At least one learned value was used for the last command decisions |
| `suspended` / `ineffective` / `rolled_back` | A trial was paused, showed no benefit, or made things worse (or cost too many commands) and was undone; deterministic control continues |
| `stale_evidence` | The evidence is too old to be applied; new observations make it usable again |
| `unsupported` | Nothing here can be learned and applied with these devices |

Per area the attributes show: pre-heating duration, onset delay, afterheat and heat loss (evidence), the correction of measured comfort starts, the holding opening and the anticipation of a direct valve, the smooth setpoint or heat-pulse regulation and its anticipation, the number of accepted observations, how old the newest one is, why something is not applied, and how many cycles since the last restart used each area. `command_efficiency` compares the commands per day and the temperature error of the adaptive regulation with the measured baseline. The value is not a percentage of energy saved or of comfort achieved, and a mature area does not prove that the room responded as hoped.

**Which heating state can I trust?**

ThermoSmart keeps five things apart (attribute `heating_activity` of the thermostat and in the diagnostics): the *requested demand* (what the controller asks for), the *commanded* setpoint or valve position, the *reported* `hvac_action` and valve position of the devices (the device's own claim), the *configured* opening and closing limits some TRVs expose (they bound the valve, they are not its position), and an *inferred* heating state. `hvac_action` of the thermostat entity is the device's report; without one it is unknown rather than guessed. This changed behaviour: see [the release notes](docs/release-notes-next.md) if you have automations on `hvac_action`, the status sensor or the learning progress value. Delivered heat is not measured and is reported as such. A successful service call does not prove that a device acted.

**My room is warm a little late with a direct valve and Learning off — why?**

Without Learning, ThermoSmart ends a heat-up a fixed 12 minutes of temperature rise before the target, because radiators keep heating after the valve closes. In simulations this removed most of the overshoot and about a third of the valve commands, but a standard direct-valve room was about 0.4 °C short when the comfort time started and reached the target about 40 minutes later. Shorter anticipation (4 or 8 minutes) was tried and mainly traded this lateness for overshoot with powerful or fast radiators. With Learning on, the anticipation is measured for your room and the lateness did not occur. You can also start the comfort time earlier. These are simulation results, not hardware measurements.

**A sensor goes offline — what happens?**  
ThermoSmart averages the remaining sensors. If no room sensor delivers a usable value for 5 minutes (unavailable, unknown, not a number, or rejected as implausible), ThermoSmart stops supplying a room temperature to the TRVs, writes nothing new, does not refresh the last value, and does not calibrate. A TRV that regulates on a room temperature supplied by ThermoSmart (for example the SONOFF TRVZB with its external sensor) would otherwise keep heating on the last value, so ThermoSmart gives it back to its own sensor, provided ThermoSmart demonstrably is the only supplier or selected the source itself. A source supplied by something else is never touched. What ThermoSmart selected and supplied is stored with the Active Control switch, so the fallback also works after a Home Assistant restart or reload; without such a record (for example a first start after an update from a version that did not store it) a source counts as ThermoSmart's only once the device's external input shows the value ThermoSmart wrote, and until then it is left alone. When the room sensors have reported again without interruption for 10 minutes (longer after repeated outages) and the TRV has been on its own sensor for at least 15 minutes, ThermoSmart writes a current value and selects the external source again, but only once the TRV's external input reports that value (within 0.3 °C). A successful service call alone is not enough, and the report is what Home Assistant knows about the device, not proof that the radiator valve received it. The same rule applies when Active Control is switched on again and when ThermoSmart selects the source itself. Commands are limited; after three unconfirmed attempts the TRV stays on its own sensor (diagnostics: `sensor_outage: restore_failed`) until the integration is reloaded, Home Assistant restarts, or you select the source yourself. The same limit applies whenever ThermoSmart selects the external source because of *Automatically use external room temperature*: if the TRV does not follow or does not stay on it, ThermoSmart stops after three attempts, logs one warning and shows `restore_failed`. New attempts follow only after the source was stable for an hour (external without interruption, or readable again after `unknown`), after Active Control was switched off and on, after summer mode, or after a reload or restart. The fallback needs a TRV with a documented source selection (Zigbee2MQTT select, ZHA switch of the SONOFF TRVZB, Aqara select). On a TRV without one nothing can be done and the TRV keeps its last value. These timings are ThermoSmart's own, not device timeouts, and the behaviour follows the converter documentation; it has not been confirmed on real hardware yet.

**A room sensor stays available but stops reporting — what happens?**
Nothing: ThermoSmart trusts a valid, plausible reading however long its value stays the same. Many Zigbee integrations (Zigbee2MQTT, ZHA) write nothing while the temperature is steady, so a healthy sensor in a steady room and a sensor that has frozen at its last value look exactly the same to Home Assistant. Earlier versions guessed from the report age and raised false alarms for healthy sensors; ThermoSmart no longer guesses. Only an explicitly unusable reading (see above) is set aside. **Limitation:** a sensor that freezes at a plausible value without becoming unavailable is not detected (in simulation, a reading frozen at a cold value held a thermostat at its 28 °C setpoint cap for 12 hours). ThermoSmart keeps regulating on that value, and keeps supplying it to a thermostat that uses an external temperature input, so the room can overheat (value frozen below the target) or cool down (value frozen at or above the target). There is no guaranteed temperature or frost protection during such a fault. Enable availability tracking in your Zigbee integration (Zigbee2MQTT: *Availability*) so that a dead sensor becomes unavailable and is handled.

**Where is the learning data stored?**  
Learning data is stored locally under Home Assistant's `/config/.storage/` directory. For debugging or support, download ThermoSmart's diagnostics (see below) instead of sharing raw storage files. Do not share or manually edit files under `/config/.storage` unless specifically asked by a maintainer.

**Which TRVs use direct valve control?**  
Currently the Eurotronic SPZB0001 in Zigbee2MQTT, and only while its `trv_mode` is set to `1` (manual). You decide this on the device: ThermoSmart does not switch a TRV into this mode by itself, because a manually controlled valve keeps its opening if Home Assistant fails. In mode `2` (default) the TRV is controlled by its setpoint. The opening is scaled to the range of the entity (0–255). This follows the Zigbee2MQTT documentation and has not been confirmed on a real device yet.

All other TRVs — including **SONOFF TRVZB** — are controlled via setpoint boost (`climate.set_temperature`). On SONOFF TRVZB, ThermoSmart additionally writes the room temperature to `external_temperature_input` while Active Control is on, which feeds the TRV's own internal controller for better accuracy (sent when the room temperature changes by at least 0.3 °C, and every 30 minutes while the TRV uses it and your room sensor keeps reporting). `valve_opening_degree` is intentionally not written: on this device it configures a maximum-opening limit, not the live valve position.

**SONOFF TRVZB via Zigbee2MQTT — `heat` vs `auto` mode and internal weekly schedule**  
Zigbee2MQTT exposes two HVAC modes on the SONOFF TRVZB:

- **`heat`** — manual setpoint mode: the TRV follows the setpoint written by ThermoSmart (or any other controller)
- **`auto`** — the TRV follows its own internal weekly schedule and ignores externally written setpoints

When ThermoSmart is in **Active Control**, it calls `climate.set_temperature` on every cycle. This automatically switches the TRV to `heat` mode, so the internal weekly schedule is bypassed — the TRV follows ThermoSmart's setpoints instead.

**You do not need to delete the internal schedule.** It has no effect while the TRV is in `heat` mode. If Active Control is ever disabled and the TRV is switched back to `auto` manually, the internal schedule becomes active again.

In **Observation mode** ThermoSmart does not write setpoints, so the TRV stays in whatever mode it was last set to (typically `auto` after initial pairing). Monitoring works regardless of the TRV's active mode.

---

## Diagnostics

ThermoSmart uses Home Assistant's built-in diagnostics download — no separate export button or service.

**How to download:**
- Home Assistant → **Settings** → **Devices & services** → **ThermoSmart** → select an entry (a heating zone, or the global "ThermoSmart System" entry) → **⋮** → **Download diagnostics**

Each heating zone's diagnostics include learning progress, episode history, research-daily buckets, storage health, the time, duration and result of the last valve maintenance (including why it ended early), the last ten comfort starts (planned and actual start of pre-heating, when the room was warm), the last 20 window pauses (start, end, duration, detected by a window contact or by a temperature drop) with the minutes per day, the minutes per day in which the room was more than 0.5 °C too cold or too warm during the comfort period, how often a control cycle was started by what (interval, window, presence, a change on the thermostat, …), the last 24 decisions since the start (room target, room temperature, setpoint, reason), whether the thermostat's own PID control is on (`on`, `off`, or `unknown` without such a switch; ThermoSmart only reads it and does not use it), and recent critical events for that zone — useful for debugging or for sharing with a maintainer. The "ThermoSmart System" entry's diagnostics are a brief overview (versions, configured zone count, and per day how many rooms were not warm in time).

**Privacy — diagnostics contain:**
- ThermoSmart version, zone count
- Per-zone: TRV count, sensor counts, feature flags (booleans only)
- Per-zone: times of the last comfort starts and of the last valve maintenance (they show your heating schedule)
- Per-zone: times of the last window pauses (they show when windows were open and can hint at when someone was home)
- Per-zone: aggregate learning diagnostics (confidence, learning progress, episode counts and relative ages, …)

**Privacy — diagnostics do NOT contain:**
- Passwords or authentication tokens of any kind
- Entity IDs, device names, or integration names
- Person names or user identifiers
- Street addresses or geographic coordinates

**Diagnostics stay strictly local until you choose to share the downloaded file.** No data is sent anywhere automatically. Review the file before sharing it with anyone.

---

## Languages

24 UI languages supported: BG · CA · CS · DA · DE · EL · EN · ES · FI · FR · HU · IT · NB · NL · PL · PT · RO · RU · SK · SL · SV · TR · UK · ZH-Hans

Additional languages welcome via Pull Request (`custom_components/thermosmart/translations/`).

---

## Contributing

**Bugs** → [GitHub Issues](https://github.com/Mikasmarthome/ThermoSmart/issues/new): HA version, ThermoSmart version, what happened, log lines (`Settings → System → Logs → thermosmart`). Please attach the diagnostics file of the affected room (ThermoSmart → **⋮** next to the room → **Download diagnostics**) and review it before posting, as issues are public.

**Feature ideas** → [GitHub Discussions](https://github.com/Mikasmarthome/ThermoSmart/discussions)

**Especially welcome:** Testing with more TRV models · Additional translations · Device quirk patterns

**New device?** If your TRV is not listed above or behaves unexpectedly, open a [GitHub Discussion](https://github.com/Mikasmarthome/ThermoSmart/discussions) with your device model, protocol, and HA log lines — this is the fastest path to getting a dedicated profile added.

[Discussions →](https://github.com/Mikasmarthome/ThermoSmart/discussions)

---

## License

MIT — see [LICENSE](LICENSE)
