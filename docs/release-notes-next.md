# Changes in the next release that you may notice

Applies to the next release after 1.3.2. No version bump is part of these changes. Entity IDs and
unique IDs of existing installations do not change, and no stored data needs a manual migration.

## Check your automations and dashboards

* **`hvac_action` of the thermostat now says what your TRVs report.** It used to be derived from the
  temperature ("below target" meant `heating`). Now it is `heating` only if at least one TRV reports
  that it is heating, `idle` if they report something else, `off` with Active Control off, and absent
  if no TRV reports an action. An automation that waits for `hvac_action: heating` will not trigger
  for TRVs that do not report one.
* **The zone status has a new value, `heating_demand`.** Below target without a device confirming it,
  the status sensor shows `heating_demand` where it showed `heating` before. If an automation means
  "ThermoSmart wants heat", match both `heating` and `heating_demand` (for example to switch a boiler);
  if it means "a TRV says it is heating", `heating` alone is now accurate. Neither is a measurement
  of delivered heat.
* **The "Learning progress" sensor measures something else.** It is now the share of the learnable
  areas that apply to the room and are mature, and it is no longer capped near 30-35 %. Expect a
  jump at the update. Long-term statistics before and after the update are not comparable. Thresholds
  in automations built on the old value need a new look. It is not the confidence of a model: the
  per-area `confidence` values are in the sensor's attributes.
* **Climate attributes.** `learning_confidence` keeps its name for existing automations and now holds
  the same maturity value; `learning_maturity` is the same value as a number. New: `learning_state`
  and `heating_activity`.
* **Diagnostics file.** New blocks `learning_status`, `heating_activity` and `sensor_outage`;
  `confounder_penalty` is now `rejection_share`.

## Behaviour

* **Room sensor outage.** A TRV that regulates on a temperature supplied by ThermoSmart is given back
  to its own sensor, and returns only after the room sensor is reliable again and the TRV's external
  input reports a current value. The same condition now applies when Active Control is switched on
  again and when ThermoSmart selects the external source itself.
* **Direct valves with Learning off** close earlier at the end of a heat-up (fixed 12 minutes of
  anticipation). In simulations this removed most overshoot and about a third of the valve commands,
  but a standard room reached the target about 40 minutes after the comfort time started
  (about 0.4 K short at the start). With Learning on, the anticipation is measured per room and this
  lateness did not occur. These are simulation results, not hardware measurements.
* **Optional sensors and persons** can be removed again in the configuration dialogs.
