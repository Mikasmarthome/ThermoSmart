# ThermoSmart v1.4.0-beta.1 — release notes

**Pre-release (beta).** Baseline: the stable release **v1.3.5** (previous stable: v1.3.4). Everything in the
v1.3.5 notes (`docs/release-notes-v1.3.5.md` on the stable line) is part of this beta: simplified room sensor
trust, the window restart and closing-delay corrections, the reference-source-switch correction and the HACS
brand images. On top of that, this beta changes how the controller regulates and learns,
so please read "Check your automations", "What you may notice" and "Frozen room sensors" before updating.

Your existing configuration and learning history are preserved: entity IDs and unique IDs do not change, no
zone has to be recreated and no learning data has to be deleted. The minimum Home Assistant version stays
**2024.12.0**.

Every performance figure below comes from simulation with simulated devices. **Nothing in this beta has
been confirmed on real hardware**, and ThermoSmart makes no energy-saving or heating-cost promise: the
heat figures in the project are proxies, not energy measurements.

## Read this first: frozen room sensors

**A room sensor that silently freezes at a plausible value is not detected. Substantial overheating or
under-heating may occur in that case, and there is no guaranteed temperature or frost protection during such a
fault.** v1.3.4 had a 2-hour silence rule that gave partial protection but also raised false alarms; v1.3.5
and this beta no longer have it (details in "Frozen room sensors" at the end). The beta should not be used where
unattended heating protection matters.

## Validation status (recorded as it is)

* An independent review of the earlier room-sensor freshness design (silence detection) **failed**, and a later
  re-check of a revised version of that design **also failed**. Both results stand and were not re-run to a pass.
  This beta replaces that design with the simpler sensor-trust behaviour described in this document.
* The simplified sensor-trust design (the final design in this beta) was validated as an implementation: the
  regression passed in three environments, and an independent benchmark check of the sensor-trust beta candidate (25b7cc4)
  (14 simulated runs) found no implementation defects. Its acknowledged
  residual risk is the frozen plausible reading above; accepting that risk is the owner's decision.
* Final candidate tests: 2929 passed, 1 skipped on Python 3.12 / Home Assistant 2024.12, Python 3.13 and
  Python 3.14 / Home Assistant 2026.12. Simulated comparisons (adaptive control against the deterministic
  controller, changed-room recovery, upgrade from v1.3.4 and v1.3.5) are recorded in the project evidence.

## Check your automations and dashboards

* **`hvac_action` of the thermostat now says what your TRVs report.** It used to be derived from the
  temperature ("below target" meant `heating`). Now it is `heating` only if at least one TRV reports that
  it is heating, `idle` if they report something else, `off` with Active Control off, and absent (unknown)
  if no TRV reports an action. An automation that waits for `hvac_action: heating` will not trigger for
  TRVs that do not report one.
* **The zone status has a new value, `heating_demand`.** Below target without a device confirming it, the
  status sensor shows `heating_demand` where it showed `heating` before. If an automation means
  "ThermoSmart wants heat" (for example to switch a boiler), match both `heating` and `heating_demand`;
  if it means "a TRV says it is heating", `heating` alone is now accurate. Neither is a measurement of
  delivered heat.
* **The "Learning progress" sensor measures something else.** It is the share of the learnable areas that
  apply to the room and are mature, and it is no longer capped near 30-35 %. Expect a jump at the update;
  long-term statistics before and after are not comparable and thresholds in automations need a new look.
  It is not the confidence of a model: the per-area `confidence` values are in the sensor's attributes.
* **Climate attributes.** `learning_confidence` keeps its name and now holds the same maturity value;
  `learning_maturity` is the same value as a number. New: `learning_state`, `heating_activity`,
  `room_reference_state` (see "Room sensors") and `override_schedule_period`.
* **Diagnostics file.** New blocks `learning_status`, `heating_activity` and `sensor_outage`;
  `confounder_penalty` is now `rejection_share`. The export still contains no entity IDs or names.
* **Dashboard card 1.2.0.** The bundled card no longer shows "Off" for a zone whose TRVs report no
  `hvac_action`. It shows reported heating, idle and off as before, "heat demand" while ThermoSmart asks
  for heat and no device confirms it, and "unknown" when there is no information. Demand is never drawn
  as confirmed heating. The card's documentation links and the security-reporting address now point to
  the ThermoSmart repository. The card was checked with 64 runtime checks in a Node harness with a minimal DOM stand-in (syntax, element
  registration, every activity state, switches, links, version, translations); it has not been validated in a real
  browser.

## Learning Engine and adaptive learning (summary of this beta)

* **Initial adaptive learning period.** After an update, and for every new zone, adaptive control starts in a
  baseline phase: the deterministic controller runs and its error, overshoot and command count are measured
  (at least 12 measurement windows over at least 3 days) before any learned correction is tried. Nothing
  learned is applied until it has been qualified by measured temperatures, and a value that was not confirmed
  recently is not applied. Expect the first days after the update to behave like the deterministic controller.
* **Existing learning history is kept.** Stored episodes and the obsolete adaptation history are preserved, not
  deleted; legacy parameters are not activated automatically and must requalify. In the upgrade tests
  (v1.3.4 and v1.3.5 to this beta, with the switches on/on, on/off and off/on) configuration, entity IDs and
  both switch states came back unchanged.
* **Observation is truthful.** With Active Control off the beta records no heating episodes and sends no
  commands (v1.3.4 recorded heating episodes without any heating being commanded).
* **Slow rooms are given time.** A learned step is judged only once a slow room can show its effect (at least
  12 windows, about 13 hours), and a smooth step is compared with heat pulses only after the same wait. This
  fixes premature "no effect" verdicts after a room change that locked a mode and caused an undershoot of up to
  0.67 K in simulation; in the simulated room-change case (one scenario, one seed) the worst day after a change was then no worse than
  the deterministic controller.
* Adaptation and learned application still require Active Control **and** Learning to be on.

## Active Control, Learning and Observation Mode

Both switches are needed for anything that learns or applies learned values:

| Active Control | Learning | Behaviour |
|---|---|---|
| off | off | Observation only |
| off | on | Observation only; learning and learned application are paused |
| on | off | Deterministic control; learned values never influence a decision |
| on | on | Learning and adaptive control, subject to quality and safety checks |

* **Observation Mode** (Active Control off) never writes to your devices. Switching Active Control off
  hands the devices back: a setpoint ThermoSmart raised is taken back if the device still holds it for the
  same target, a temperature source ThermoSmart selected is returned to the device's own sensor, directly
  driven valves are released. The handover waits for commands that are still running and survives a restart.
* Switching Learning off restores deterministic control promptly. Learning data is kept when either switch
  is off and is not applied while it is stale.
* Switching Active Control on again selects the external source only after the TRV's external input reports a
  current room temperature.

## What you may notice (control behaviour)

* **Adaptive control.** With both switches on, ThermoSmart learns, per room, how the room and the radiator
  behave and uses it for: the opening that holds the temperature (direct valves) and the setpoint offset
  that holds it (setpoint TRVs); how early a heat-up is ended (anticipation); and a correction of the
  pre-heating time from measured comfort starts (factor 0.4-1.5). On/off TRVs can be driven by heat pulses
  (ordinary setpoint plus or minus 3 K, at most 32 a day, at least 5 minutes apart). A learned control that
  proves worse than the reference is left again; a changed room is followed (down at once, up within about
  two days).
* **Heat-ups end earlier everywhere**, also with Learning off: the recovery ends by a fixed anticipation of
  12 minutes of the measured temperature rise. In simulation this removed most overshoot of direct valves
  (about 1.5-2.2 K down to 0.3-0.9 K) at the price of reaching the target later: with Learning off a standard
  direct-valve room reached the target about 40 minutes after the comfort time began (about 0.4 K short at
  the start). With Learning on the anticipation is measured per room and this lateness did not occur.
* **Boost is retired.** The learned "Boost" and its prior are gone; old stored Boost state is kept unread and
  never applied, an old configuration key is ignored. The ordinary raising of the TRV setpoint of the control
  law remains: the number written to a TRV can still be a temporary boosted setpoint (a control signal to
  drive the valve harder), distinct from the room temperature you asked for.
* **More setpoint commands.** The control now also sends lower setpoints below the target to end a heat-up
  early ("coast"), and adaptive control may send more commands where it measurably helps. Simulated examples
  (commands per day, before to after): a powerful radiator with a proportional TRV 10 to 44, a fast zone
  27 to 51, a mixed zone with Learning off 4 to 35-96. Commands are not valve movements and not battery life;
  battery-powered TRVs may transmit more often. External-temperature writes use a 0.3 degC threshold
  (formerly 0.5).
* **Pre-heating.** HeatRate, onset delay and afterheat of the room determine the pre-heating time; heat loss
  is shown as evidence only. Outdoor temperature conditions the pre-heating where enough evidence exists.
  The learning status says per area whether a learned value was actually used in the last cycle.
* **The outdoor temperature is used as it is now; weather forecasts are not used for control.** A forecast
  model exists in the code but is not fed and has no effect (the earlier README statement that the forecast
  influences pre-heating was wrong and has been removed). The hidden outdoor-dependent offset on your target
  is gone, a learned override of the TPI coefficients is disabled, wind and solar sensors are recorded only.
  Without an outdoor temperature the last value is used for up to 6 hours, then 10 degC.
* **Summer mode** closes directly driven valves and gives them back to the device (formerly they stayed at
  their last opening).

## Room sensors, outages and device handover

* **A valid room temperature is trusted however long it stays unchanged.** Zigbee2MQTT and ZHA write nothing
  while the temperature is steady, so a healthy sensor in a steady room and a sensor frozen at its last value
  are the same Home Assistant state. v1.3.4 distrusted any sensor after 2 hours without a report and raised
  false alarms for healthy sensors; that rule and its notification are removed. An unavailable, unknown,
  non-numeric or implausible reading is still set aside at once in every part (control, calibration, the
  supplied temperature, the outage fallback and learning). **Limitation, by design:** a sensor that freezes
  at a plausible value without becoming unavailable is not detected; ThermoSmart keeps regulating on it (and
  supplying it to the TRV), so the room can overheat or cool down, with no guaranteed frost protection during
  such a fault. This removes the protection v1.3.4 gave against the 12-hour 28 degC hold described in "Frozen room
  sensors" below. Enable availability tracking in your Zigbee integration so that a dead sensor
  becomes unavailable.
* **Sensor outage fallback.** A TRV that regulates on a temperature supplied by ThermoSmart is returned to its
  own sensor when no usable room reference exists, and takes the supplied source again only after the room
  sensor has been reliable and the TRV's external input reports a current value. It applies only where
  ThermoSmart selected the source or is demonstrably the only supplier, and only with a documented source
  selection (Zigbee2MQTT select, ZHA switch, Aqara select). Unsupported TRVs cannot be handled.
* **Device commands are bounded** (10 seconds) and a hung device no longer blocks its zone or the global
  vacation switch. Direct-valve and calibration writes are now awaited, so a rejected write is counted as a
  failure instead of a success. Home Assistant stopping releases directly driven valves; raised setpoints stay
  until the next start (documented).
* **Calibration** no longer runs against the thermostat's own sensor or a silent reference.
* **Removing or disabling a zone** returns a temperature source that ThermoSmart supplies to the device's own
  sensor when the user declared that ThermoSmart manages the source, the device is on the external source and
  the reading on it demonstrably is ThermoSmart's (the same rule as the Active Control handover); a source
  ThermoSmart selected itself is returned as before. A source someone else supplies is never touched, and a
  plain reload changes nothing. Success is the device's own report within a short bounded wait. If the device
  does not report its own sensor, ThermoSmart logs a warning and shows one notification naming the device: it
  may keep regulating on the last temperature ThermoSmart sent. No temperature is written and no valve position
  is commanded. A removed zone cannot repeat the attempt.

## Window contacts and reference switch (also in v1.3.5)

* **Window restart:** no false "window open" after a Home Assistant restart, reload or late entity creation;
  unavailable or unknown is never a close.
* **Window closing delay:** a real open-to-closed transition starts the configured close delay exactly once,
  whichever of the periodic check and the event listener sees it first; reopening cancels it.
* **Reference-source switch:** switching the room reference between the room sensor and the thermostat's own
  temperature restarts the indoor slope, so the jump between the two readings is no longer read as a window
  opening.

## Presets, presence and schedule

* The comfort, night and away temperatures are independent: the old rule night <= comfort and away <= night
  is gone (existing values are unchanged). Pre-heating happens only when the setback is below the next comfort
  temperature.
* **Presence arrival and departure delay** (0-60 minutes each). Confirmed presence and absence keep the delays.
* **Unknown or unavailable presence is not absence.** A person without a usable state (unknown, unavailable or
  missing) is neither home nor confirmed away. If somebody is home the zone is present. If nobody is home but
  somebody is unknown, the last confirmed decision is kept for 2 hours, counted from the first moment without a
  usable state (repeated unknown events do not extend it); after that, and whenever no confirmed decision
  exists (for example right after a restart), the regular schedule applies, not the away temperature. 2 hours
  exceed the largest configurable delay (60 minutes) and the usual causes of a tracker gap (Home Assistant or
  router restart, a companion app that stops reporting for a while). A pending arrival or departure is dropped
  when the state becomes unusable. Manual overrides, vacation mode and the schedule are not affected. The
  diagnostics show `presence_reliability` (`known`, `retained`, `unknown`).
* Schedule fixes with changed behaviour: stable schedule identity, pre-heat lifecycle. A manual override
  remembers the schedule period it was set in, also across a restart, so an override set before a schedule
  boundary ends at that boundary.
* Optional sensor and person pickers can be cleared again in the configuration dialogs.

## Data and compatibility

* Existing learning data from v1.3.x is kept and not deleted. Legacy values are not applied while they are
  stale; control stays deterministic until fresh evidence exists. Stored data that cannot be read, a newer
  store version or a malformed segment never overwrites existing learning data.
* The old learning engine, its adaptation store and diagnostics are removed; the cleanup of its store is kept.
* Tested Home Assistant versions (final candidate): 2024.12.0 (Python 3.12), Python 3.13 and 2026.12.0
  (Python 3.14); earlier runs also 2026.2.3 and 2026.10.4. Official GitHub checks (HACS, Hassfest, tests) have not
  been run for this branch yet.
* **HACS brand images:** `logo.png` is 256x256 and `logo@2x.png` 512x512 as the Home Assistant brand image rules
  require.

## Known hardware uncertainties

Not confirmed on real devices: the range and mode order of SPZB0001 style valves, how long and how a
TRVZB holds an external temperature and how it reacts to a source change, the reaction of a TRV to a
calibration change, Aqara behaviour, and the last commanded state of a device after a Home Assistant crash.
ThermoSmart's fallback times are its own, not device timeouts. A completed service call is not proof that a
valve moved, and a reported state is the device's claim.

## Documented limitations (deterministic control and simulation)

* With Learning off, direct valves reach the target late after a comfort start (see above); a longer or
  shorter fixed anticipation did not remove the trade-off in simulation.
* Rooms with a radiator lag of about 45 minutes can still overshoot 1.4-1.9 K in the first week; fast rooms
  with on/off TRVs on an external sensor keep a mean error of about 0.5 K.
* Mixed zones with Learning off send many commands (about 212 a day in a simulated fast mixed zone).
* Simulation evidence uses a simplified controller test bed with instantly answering devices and a single
  kind of sensor fault; it supports relative comparison, not absolute guarantees.
* The weather forecast is not used for control (see above).
* If a stable v1.3.x installation is in use: see below.

## Frozen room sensors: v1.3.3, v1.3.4, v1.3.5 and this beta

* v1.3.2 and v1.3.3 trust a room sensor that stays available but stops reporting without a time limit; in a
  simulated cold room that held a TRV at the 28 degC cap for 12 hours.
* v1.3.4 limited the trust to 2 hours of silence, which also flagged healthy steady sensors (change-only
  Zigbee integrations write nothing while the temperature is steady).
* v1.3.5 and this beta, by owner decision, trust a valid reading without a time limit again (see "Room
  sensors"): the 12-hour hold is a documented limitation, not a defect that was overlooked. **Compared with
  v1.3.4 this is a regression of that protection: the frozen-sensor overheating hazard returns.** A reading
  frozen at or above the target can in the same way keep the room from being heated. In simulation with a
  frozen cold reading on a TRV zone the room rose to about 26.3-26.6 degC.
* Substantial overheating or under-heating may occur if a sensor silently freezes at a plausible value.
  ThermoSmart does not guarantee temperature or frost protection during such a fault. An unavailable, unknown
  or implausible reading is still handled at once. Enable availability tracking in your Zigbee integration and
  keep the thermostat's own safety limits and boiler protections active.
