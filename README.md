<p align="center">
  <img src="https://raw.githubusercontent.com/Mikasmarthome/ThermoSmart/main/custom_components/thermosmart/brand/logo.png" alt="ThermoSmart" width="256"/>
</p>

<h1 align="center">ThermoSmart</h1>
<p align="center"><strong>Self-learning, weather-aware heating control for Home Assistant</strong></p>

<p align="center">
  <a href="https://hacs.xyz"><img src="https://img.shields.io/badge/HACS-Custom-orange.svg" alt="HACS Custom"/></a>
  <a href="https://github.com/Mikasmarthome/ThermoSmart/releases/tag/v1.3.6"><img src="https://img.shields.io/badge/stable-v1.3.6-brightgreen.svg" alt="Stable Release"/></a>
  <img src="https://img.shields.io/badge/status-stable-brightgreen.svg" alt="Stable"/>
  <a href="https://www.home-assistant.io"><img src="https://img.shields.io/badge/HA-2024.12%2B-brightgreen.svg" alt="HA min"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License"/></a>
</p>

---

> ⚠️ **Use at your own risk.** ThermoSmart is not affiliated with Home Assistant or Nabu Casa. It controls physical heating devices. Always set a safe minimum temperature and verify behaviour in Observation mode before enabling Active Control.

---

ThermoSmart observes how your building heats and cools, then uses that data — together with weather forecasts and presence detection — to control your TRVs. **One config entry = one heating zone.**

## Why ThermoSmart?

- **Learns your building** — heating rate, heat loss and weather sensitivity derived from real observations in your home, not factory defaults
- **Adapts to conditions** — outdoor temperature, wind, solar radiation and forecasts feed into heating control decisions
- **Starts passively** — Observation mode collects data and sends no commands to your heating devices
- **Fully local** — no cloud, no subscription

**Features:** automatic pre-heating · TPI control with learned coefficients · weather-aware setpoints · slope-based window detection · outcome scoring to improve learning quality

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

**Observation mode is recommended to start.** With Active Control off, ThermoSmart watches your existing TRVs and builds an initial thermal model without sending any commands to your heating devices. Use the first day or two to verify that sensors, temperatures, and schedules are configured correctly — then enable Active Control whenever you're ready. Learning continues in both modes; Observation mode is not a prerequisite.

### Zone Configuration (4 steps)

| Step | Fields |
|---|---|
| **1 – Devices** | Zone name · TRVs · Temperature sensors *(optional)* · Humidity sensors · Window / door sensors · Window delays *(apply to window / door sensors; without one, ThermoSmart detects open windows from the temperature drop)* · Valve maintenance · Calibration invert |
| **2 – Temperatures** | Comfort · Night · Away · Vacation · Eco · Tolerance · Weekday/weekend schedule times |
| **3 – Presence** | Person entities · Home zone · Learning on/off |
| **4 – Weather** | Weather entity · Outdoor temp/humidity · Wind speed · Solar radiation · Precipitation |

> **External temperature sensors are optional.** Since v1.0.3, ThermoSmart automatically uses the TRV's built-in temperature sensor as fallback when no external sensor is configured. Adding a dedicated room sensor improves accuracy, but is not required to get started.

---

## Entities

### Per Zone
| Entity | Description |
|---|---|
| `climate.thermosmart_*` | Virtual thermostat — target/current temp, HVAC mode, presets |
| `select.*_mode` | Heating mode: Auto / Comfort / Eco / Night / Away / Vacation |
| `switch.*_active_control` | Active Control on/off |
| `switch.*_learning` | Learning algorithm on/off |
| `sensor.*_status` | Zone status |
| `sensor.*_confidence` | Learning progress 0–100 % |
| `sensor.*_adjusted_target` | Configured target temperature (schedule or mode) |
| `sensor.*_preheat_minutes` | Calculated preheat lead time in minutes |

Additional diagnostic sensors (disabled by default): TRV setpoint · TPI duty-cycle · Weather offset · Temperature slope · Heat loss · Heating power · Outcome score · Solar gain · TRV observations · Window cooling rate · EMA temperature

> **Note:** `sensor.*_confidence` and the Heat Loss, Heating Power, Outcome Score, TRV Observations, and Window Cooling Rate diagnostic sensors are backed by the Learning Engine — their values and extra attributes reflect the Learning Engine's model state.

### Global (ThermoSmart System)
| Entity | Description |
|---|---|
| `select.thermosmart_summer_mode` | Summer mode — `automatic` / `on` / `off` |
| `switch.thermosmart_vacation_mode` | Vacation mode — all zones → vacation temperature |
| `switch.thermosmart_global_debug` | Debug Log — enables `DEBUG` logging for the integration at runtime |

---

## Device Compatibility

ThermoSmart includes a Device Profile system that enables correct behaviour across a wide range of TRVs out of the box. Each profile encodes the device's `target_temp_step`, temperature limits, and any quirks — so ThermoSmart can write precise setpoints without manual calibration.

For devices without a specific profile, ThermoSmart falls back to a generic profile that works with any `climate` entity supporting `set_temperature`.

### Confirmed working

Real-world tested with active ThermoSmart control:

| Device | Protocol | Notes |
|---|---|---|
| SONOFF TRVZB | Zigbee (Z2M) | Fully tested — external temperature, valve control, motor-protection |
| Eve Thermo (SEA80x) | HomeKit | Fully tested — observation mode, read-only valve sensor |

**Using a different TRV?** Open a [GitHub Discussion](https://github.com/Mikasmarthome/ThermoSmart/discussions) with your device model and protocol — real-world feedback is the fastest path to a dedicated profile.

### Actively supported — profile-specific behavior

These devices have a named profile with device-specific handling applied automatically.

| Device | Protocol | Profile-specific behavior |
|---|---|---|
| SONOFF TRVZB | Zigbee (Z2M) | `valve_opening_degree` treated as max-opening limit (not written). While Active Control is on, the room temperature is pushed to `external_temperature_input` for improved TRV-internal accuracy. Motor-protection on valve close. HVAC watchdog active. |
| Eurotronic Spirit | Zigbee (Z2M / ZHA) | HVAC mode written to `heat` before each setpoint — required for the TRV to accept external setpoints reliably. |
| Eurotronic SPZB0001 | Zigbee (Z2M / ZHA) | Same HVAC-first setpoint workflow as Eurotronic Spirit. |
| Avatto ME167 | Zigbee (Z2M) | Calibration offset sign is inverted to match this device's firmware convention. |
| Eve Thermo (HomeKit / SEA80x) | HomeKit | Valve position exposed as read-only sensor — ThermoSmart reads it for learning but does not write to it. External temperature, temperature source select, and calibration writes are disabled. |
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
| Innr COZB001 | Zigbee (Z2M) |

### Warning profiles — observation only recommended

ThermoSmart can observe these devices and record learning data, but active setpoint control is not recommended. Cloud-based devices periodically override setpoints from external sources — ThermoSmart would learn the cloud's behaviour rather than your building's.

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
| **Zigbee2MQTT** | ✅ | ✅ | ✅ auto-detected¹ | ✅ auto-detected¹ |
| **ZHA** | ✅ | ✅ setpoint boost | ⚠️ device-dependent | ⚠️ device-dependent |
| **Z-Wave JS** | ✅ | ✅ setpoint boost | ❌ | ⚠️ rarely exposed |
| **Matter** | ✅ | ✅ setpoint boost | ❌ | ❌ |
| **Homematic IP** (local) | ✅ | ✅ setpoint boost | ⚠️ `level` pattern, untested | ⚠️ `temperature_offset` |
| **Fritz!DECT / Bosch** | ✅ | ✅ setpoint boost | ❌ | ❌ |
| **Tado / Netatmo** | ⚠️ | ⚠️ not recommended | ❌ | ❌ |

¹ Auto-detection finds a matching entity and writes values to it — it does not guarantee physical function on every device.

**Direct valve control** auto-detects writable `number` entities matching: `pi_heating_demand`, `valve_position`, `heating_demand`, or `level`. Note: `valve_opening_degree` (used on some devices as a max-opening limit, not a live position) is intentionally excluded and not written by ThermoSmart.

**Setpoint boost** converts TPI duty-cycle to `setpoint = target + duty% × 8 °C` via `climate.set_temperature`. Works on all devices; less precise than direct valve control.

---

## Summer & Vacation Mode

### Summer Mode (`select.thermosmart_summer_mode`)

| Option | Behaviour |
|---|---|
| `automatic` | Activates when the 72 h rolling outdoor average exceeds **18 °C**; deactivates below **15 °C** (3 °C hysteresis prevents rapid toggling) |
| `on` | Forces summer mode — heating disabled, frost protection (12 °C) active |
| `off` | Forces winter mode — normal heating regardless of outdoor temperature |

In summer mode all normal heating is suspended. TRVs are held at 12 °C to keep valves exercised.

### Vacation Mode (`switch.thermosmart_vacation_mode`)

Sets all zones to the configured vacation temperature (default 12 °C). Takes priority over schedule and presence detection. Independent of summer mode.

---

## Status Values

| Status | Meaning |
|---|---|
| `observation_mode` | Active Control OFF, learning ON |
| `heating` | Actively heating toward target |
| `idle` | Target reached, maintaining |
| `preheating` | Heating before scheduled comfort time |
| `window_open` | Window detected (sensor or slope), heating paused |
| `away` | All persons away |
| `vacation` | Vacation mode active |
| `summer` | Summer mode — frost protection only |
| `heating_failure` | Heating commanded but temperature falling 35+ min |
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
Active Control OFF: ThermoSmart reads what your existing controller does and learns from it — it sends no commands to your heating devices (no setpoints, no `external_temperature_input`, no `valve_opening_degree`, no calibration). Switch to Active Control when you're ready.

One thing is restored, never newly changed: if you enabled *Automatically use external room temperature* and ThermoSmart itself switched a TRV's temperature source to `external` while Active Control was on, it switches that TRV back to `internal` when Active Control is turned off, in summer mode, or when the zone is unloaded. A temperature source ThermoSmart did not set itself is never touched.

**What do the Learning and Active Control switches actually do together?**  
ThermoSmart combines two independent switches:

- **Learning enabled + Active Control off** — ThermoSmart observes and learns, but sends no commands to your heating devices.
- **Learning disabled + Active Control on** — ThermoSmart controls deterministically using TPI, without any adaptive learning adjustments.
- **Learning enabled + Active Control on** — ThermoSmart controls using TPI as usual, while Learning evaluates potential adaptive adjustments in the background (shadow-only, visible in diagnostics). This version does not yet apply those adjustments to control.
- **Both off** — ThermoSmart remains inactive for that zone.

**How long until the learning algorithm is effective?**  
Learning builds from active heating observations and works in both Observation mode and Active Control. The `sensor.*_confidence` value (0–100%) is a calibrated combination of how much data has accumulated, how diverse and clean it is, and how well outcomes have been validated — not a simple observation count. Early on, built-in physical defaults carry more weight; confidence rises steadily and learning takes over more of the decision as real heating cycles accumulate. How quickly this happens depends on how often your heating runs.

**A sensor goes offline — what happens?**  
ThermoSmart averages the remaining sensors. If every room sensor of a zone is unavailable, unknown, missing, not a number (including `NaN` and infinity) or physically implausible (for example 127 °C), the zone regulates on the thermostat's own temperature until a valid reading is back. Calibration, the external temperature input and learning pause meanwhile, and a thermostat that is on the temperature ThermoSmart supplies is returned to its own sensor (after a 5-minute grace period). This needs the zone option *Manage temperature source* and Active Control; ThermoSmart does this only for a thermostat whose external temperature input it feeds itself, also after a Home Assistant restart or reload, and never changes a source you selected for a thermostat it does not feed.

**A room sensor stays available but stops reporting — what happens?**
Nothing: ThermoSmart trusts a valid, plausible reading however long its value stays the same. Many Zigbee integrations (Zigbee2MQTT, ZHA) write nothing while the temperature is steady, so a healthy sensor in a steady room and a sensor that has frozen at its last value look exactly the same to Home Assistant. Earlier versions guessed (v1.3.4 distrusted any sensor after 2 hours without a report) and raised false alarms for healthy sensors; v1.3.5 no longer guesses. Only a reading that is explicitly unusable — unavailable, unknown, missing, not a number or physically implausible — is set aside at once: the zone then regulates on the thermostat's own temperature, calibration, the external temperature input and learning pause, and a thermostat that is on the temperature ThermoSmart supplies (zone option *Manage temperature source*, Active Control on) is switched back to its own sensor after a 5-minute grace period, also after a Home Assistant restart or reload. **Limitation:** a sensor that freezes at a plausible value without becoming unavailable is not detected (in simulation, a reading frozen at a cold value held a thermostat at its 28 °C setpoint cap for 12 hours). ThermoSmart keeps regulating on that value, so the room can overheat (value frozen below the target) or cool down (value frozen at or above the target); a thermostat that uses an external temperature input keeps regulating on the frozen value too. There is no guaranteed temperature or frost protection during such a fault. Enable availability tracking in your Zigbee integration (Zigbee2MQTT: *Availability*) so that a dead sensor becomes unavailable and is handled.

**Where is the learning data stored?**  
Learning data is stored locally under Home Assistant's `/config/.storage/` directory. For debugging or support, download ThermoSmart's diagnostics (see below) instead of sharing raw storage files. Do not share or manually edit files under `/config/.storage` unless specifically asked by a maintainer.

**Which TRVs use direct valve control?**  
ThermoSmart auto-detects a direct-valve entity on each TRV device and writes the TPI duty-cycle (0–100%) to it when one is found. Recognised patterns:

| Pattern | Example devices |
|---|---|
| `valve_position` | Eurotronic Spirit (SPZB0001) |
| `pi_heating_demand` | Tuya TS0601_3/5, some Danfoss |
| `heating_demand` | Alternative name for the above |
| `level` | Homematic IP (hahomematic, 0.0–1.0 scaled) |

TRVs without a recognised pattern — including **SONOFF TRVZB** — are controlled via setpoint boost (`climate.set_temperature`). On SONOFF TRVZB, ThermoSmart additionally writes the room temperature to `external_temperature_input` while Active Control is on, which feeds the TRV's own internal controller for better accuracy. `valve_opening_degree` is intentionally not written: on this device it configures a maximum-opening limit, not the live valve position.

**SONOFF TRVZB via Zigbee2MQTT — `heat` vs `auto` mode and internal weekly schedule**  
Zigbee2MQTT exposes two HVAC modes on the SONOFF TRVZB:

- **`heat`** — manual setpoint mode: the TRV follows the setpoint written by ThermoSmart (or any other controller)
- **`auto`** — the TRV follows its own internal weekly schedule and ignores externally written setpoints

When ThermoSmart is in **Active Control**, it calls `climate.set_temperature` on every cycle. This automatically switches the TRV to `heat` mode, so the internal weekly schedule is bypassed — the TRV follows ThermoSmart's setpoints instead.

**You do not need to delete the internal schedule.** It has no effect while the TRV is in `heat` mode. If Active Control is ever disabled and the TRV is switched back to `auto` manually, the internal schedule becomes active again.

In **Observation mode** ThermoSmart does not write setpoints, so the TRV stays in whatever mode it was last set to (typically `auto` after initial pairing). Observations and learning are recorded correctly regardless of the TRV's active mode.

---

## Diagnostics

ThermoSmart uses Home Assistant's built-in diagnostics download — no separate export button or service.

**How to download:**
- Home Assistant → **Settings** → **Devices & services** → **ThermoSmart** → select an entry (a heating zone, or the global "ThermoSmart System" entry) → **⋮** → **Download diagnostics**

Each heating zone's diagnostics include analytics, learning progress, episode history, storage health, and recent critical events for that zone — useful for debugging or for sharing with a maintainer. The "ThermoSmart System" entry's diagnostics are a brief overview (versions, configured zone count).

**Privacy — diagnostics contain:**
- ThermoSmart version, zone count
- Per-zone: TRV count, sensor counts, feature flags (booleans only)
- Per-zone: all numeric learning data (observations, rates, confidence, boost factor, …)
- Observation timestamps (required for longitudinal learning analysis)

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

**Bugs** → [GitHub Issues](https://github.com/Mikasmarthome/ThermoSmart/issues/new): HA version, ThermoSmart version, what happened, log lines (`Settings → System → Logs → thermosmart`)

**Features** → [Issues](https://github.com/Mikasmarthome/ThermoSmart/issues/new) with label `enhancement`

**Especially welcome:** Testing with more TRV models · Additional translations · Device quirk patterns

**New device?** If your TRV is not listed above or behaves unexpectedly, open a [GitHub Discussion](https://github.com/Mikasmarthome/ThermoSmart/discussions) with your device model, protocol, and HA log lines — this is the fastest path to getting a dedicated profile added.

[Discussions →](https://github.com/Mikasmarthome/ThermoSmart/discussions)

---

## License

MIT — see [LICENSE](LICENSE)
