# ThermoSmart v1.3.5 — release notes

Stable release. Previous stable release: v1.3.4. Entity IDs, unique IDs, configuration and stored learning
data are unchanged; nothing has to be recreated or deleted. Minimum Home Assistant version: 2024.12.0.

All performance and safety statements below come from simulation and tests with simulated devices.
Nothing in this release has been confirmed on real hardware.

## Read this first: frozen room sensors (change compared with v1.3.4)

**v1.3.5 can no longer detect a room sensor that silently freezes at a plausible value. Substantial
overheating or under-heating may occur in that case. ThermoSmart does not guarantee any temperature or
frost protection during such a fault.**

* v1.3.4 treated a room sensor as silent after 2 hours without a report and then regulated on the
  thermostat's own temperature. That rule also fired for healthy sensors: Zigbee2MQTT and ZHA write nothing
  while the temperature is steady, so a healthy sensor in a steady room and a sensor frozen at its last value
  look exactly the same to Home Assistant. It caused false "sensor silent" notifications and fallbacks.
  Attempts to condition the rule on heating demand or valve drive were not able to separate the two cases
  reliably; they were tested and are not part of this release.
* v1.3.5 removes the silence rule (and its notification). A valid reading is trusted however long its value
  stays the same.
* **This is a regression of the v1.3.4 protection.** With v1.3.5 the hazard returns that existed before
  v1.3.4: in a simulated cold room a sensor that stayed available but froze at a cold value kept a
  thermostat at its 28 °C setpoint cap for 12 hours (overheating). In a benchmark with a TRV zone at a
  21 °C target and a frozen cold reading, the room rose to about 26.3-26.6 °C without any notice. A sensor frozen at or above the target
  can keep the room from being heated (under-heating). A thermostat that uses an external temperature input
  keeps regulating on the frozen value too.
* **Still handled at once:** an unavailable, unknown, missing, non-numeric or physically implausible reading
  is set aside in every part (control, calibration, the supplied temperature, learning). The zone then
  regulates on the thermostat's own temperature, and a thermostat whose temperature source ThermoSmart
  switched to external is switched back to its own sensor after a 5-minute grace period.
* **What you can do:** enable availability tracking in your Zigbee integration (Zigbee2MQTT: *Availability*)
  so that a dead sensor becomes unavailable and is handled. Keep the thermostat's own safety limits and any
  boiler protections active.

## Fixed

* **Room sensor trust:** an unchanged valid reading is never treated as a sensor failure (see above).
* **Window contacts, restart:** no false "window open" after a Home Assistant restart, reload or late entity
  creation. A close delay is reconstructed from the last state change only for a confirmed "closed" state while
  Home Assistant is running; unavailable or unknown is never a close.
* **Window contacts, closing delay:** a real open-to-closed transition starts the configured close delay
  exactly once, whichever of the periodic check and the event listener sees it first. Reopening cancels it,
  duplicates do not extend it, and unknown or unavailable is no transition.
* **Reference-source switch:** switching the room reference between the room sensor and the thermostat's own
  temperature restarts the indoor temperature slope. Before, the jump between the two readings (for example a
  frozen 21 °C replaced by the real 18.8 °C) was read as a window opening and held the window setpoint.
* **HACS brand images:** `logo.png` is now 256x256 and `logo@2x.png` 512x512 (they were 512 and 1024 px), as
  the Home Assistant brand image rules require. Design, aspect ratio and colours are unchanged. This answers
  the HACS default-repository review of pull request 9081; the Hassfest brand check reports only warnings for
  custom integrations, which is why earlier Hassfest runs passed.

## Validation status (recorded as it is)

* An independent review of the earlier room-sensor freshness design (silence detection) **failed**, and a later
  re-check of a revised version of that design **also failed**. Both results stand and were not re-run to a pass.
  This release replaces that design with the simpler sensor-trust behaviour described above.
* The simplified sensor-trust design was then validated as an implementation by the regression, mutation and
  plant tests, which passed in three environments. The acknowledged residual risk is the frozen plausible
  reading described above; its acceptance is the owner's decision.
* Final candidate tests: 1188 passed on Python 3.12 / Home Assistant 2024.12, Python 3.13 and Python 3.14 /
  Home Assistant 2026.12.

## Upgrade

No action needed. Update through HACS and restart Home Assistant. Learning data is preserved.
