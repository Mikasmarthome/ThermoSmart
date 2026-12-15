# ThermoSmart v1.3.6 — release notes

Stable release. Previous stable release: v1.3.5. Entity IDs, unique IDs, configuration and stored learning
data are unchanged; nothing has to be recreated or deleted. Minimum Home Assistant version: 2024.12.0.

This release answers a review of the HACS default-repository request (hacs/default#9081) of what Active
Control writes to the thermostats. The control algorithms are not changed. All statements below come from tests with simulated devices;
nothing has been confirmed on real hardware.

## Changes

* **Child lock and frost protection are never switched.** Earlier versions switched off any thermostat switch
  whose entity ID contained `child_lock`, `frost_protection`, `window_detection` or `schedule`. ThermoSmart now
  leaves `child_lock` and `frost_protection` alone, whatever route a switch would take to the list (automatic
  detection or a hand-edited quirk list). It still switches off the thermostat's own **window detection** and
  **internal schedule**, which compete with ThermoSmart, and it still does not switch them back on. Nothing is
  restored when Active Control is turned off, and a child lock or frost protection that an earlier version
  switched off stays off until you switch it on again: the state you had chosen was never stored. The Aqara TRV
  profile no longer lists `child_lock` either. See the README FAQ "What does Active Control change on my thermostats?".
* **No calibration and no echo of the thermostat's own temperature without a room sensor.** A zone without a
  room temperature sensor regulates on the thermostat's own reading, but ThermoSmart no longer overwrites your
  calibration offset (it was reset to 0) and no longer writes the thermostat's own temperature to its external
  temperature input. With a valid room sensor nothing changes. The same zone no longer feeds the thermostat's
  radiator-biased reading to learning as evidence.
* **An implausible or non-numeric room reading now hands the thermostat back to its own sensor.** Before, only
  `unavailable`, `unknown` and missing readings did. A reading such as `127`, `NaN`, infinity, text or a value
  outside the plausible range stopped the room value from being sent but left the thermostat on its external
  source, so it kept regulating on the last value it had received. It now returns to its own sensor after the
  usual 5-minute grace period and takes the room value again once a valid reading is back.
* **The hand-back also works after a Home Assistant restart or a reload.** ThermoSmart remembered only in memory
  that it had put a thermostat on the supplied temperature, so after a restart the thermostat stayed on a stale
  value when the room reading was lost. With the zone option *Manage temperature source* on, Active Control on,
  and ThermoSmart feeding that thermostat's external temperature input, a thermostat found on the supplied
  source after a restart is now handed back like before. Nothing else changes: the 5-minute grace period, the
  recovery to a valid reading, no source writes while Active Control is off, nothing for a source ThermoSmart
  does not feed, and no new setting or stored data. A source taken over this way is not switched back at unload.

Unchanged: a valid, plausible reading is trusted however long its value stays the same. A frozen sensor that
stays available at a plausible value is still not detected (see the v1.3.5 notes); this release does not add
any time-based detection.

## Checks

The new tests assert, for every route, that no service call touches a child-lock or frost-protection switch and
that nothing is switched on again. They cover the unusable readings `unavailable`, `unknown`, `None`, empty text,
`abc`, `nan`, `inf`, `-inf`, `127`, `-100` and `999` for the room reference, the thermostat's source hand-back, the
external write and calibration. They also cover the recovery to a valid reading and the case without any room sensor.
