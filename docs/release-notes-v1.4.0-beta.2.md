# ThermoSmart v1.4.0-beta.2 — release notes

**Pre-release (beta).** Baseline: v1.4.0-beta.1. Everything in the v1.3.6 notes that applies to the beta is part of this beta.
Entity IDs, unique IDs, configuration, stored learning state and the adaptive baseline of a running beta.1
installation are preserved; updating restarts nothing in the learning process. Minimum Home Assistant version: 2024.12.0.

Every statement comes from tests with simulated devices; nothing has been confirmed on real hardware.

## What changed since beta.1

* **Child lock and frost protection are never switched.** beta.1 still switched off any thermostat switch whose
  entity ID contained `child_lock`, `frost_protection`, `window_detection` or `schedule`. beta.2 leaves
  `child_lock` and `frost_protection` alone, whatever route a switch would take to the list. It still switches off
  the thermostat's own window detection and internal schedule, which compete with ThermoSmart, and it does not
  switch them back on. Nothing is restored: a child lock or frost protection that beta.1 switched off stays off
  until you switch it on again, because the state you had chosen was never stored. The Aqara TRV profile no
  longer lists `child_lock`. See the README FAQ "What does Active Control change on my thermostats?".
* **Verified, no change needed:** a zone without a room sensor does not change the thermostat's calibration and
  does not write the thermostat's own temperature to its external input, and an implausible or non-numeric room
  reading (`127`, `NaN`, infinity, text) returns a supplied temperature source to the thermostat's own sensor.
  This also holds after a Home Assistant restart or reload: what ThermoSmart selected and supplied is stored with the
  Active Control switch (unchanged since beta.1). Without such a record a source is left alone until the device's
  external input shows ThermoSmart's own value. Covered by new restart tests; no code change was needed.
  beta.1 already behaved this way; beta.2 adds tests for each of these readings.

Not changed: adaptive setpoint and valve TPI, the baseline regulation, learning, preheat, presence, window
handling, rollback and recovery, and the storage format. A valid, plausible room reading is still trusted however
long it stays unchanged; a sensor frozen at a plausible value is still not detected (see the beta.1 notes).
