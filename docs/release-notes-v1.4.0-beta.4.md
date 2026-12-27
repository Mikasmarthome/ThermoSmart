# ThermoSmart v1.4.0-beta.4 — release notes

**Pre-release (beta).** Baseline: v1.4.0-beta.3. The weekly valve maintenance has been rebuilt and now also covers unused
rooms in winter. A heating failure is shown later and without a notification. Learning ignores more misleading
data, and the diagnostics explain more. Your configuration, entities and learned values are kept.
Minimum Home Assistant version: 2024.12.0.

**How this was tested:** only with simulated thermostats and sensors. Nothing here has been confirmed on real hardware.
This matters most for the valve maintenance: the tests show which commands ThermoSmart sends and how it reacts to the
thermostat's reports. They do not show that a real valve moves, or that 30 seconds are enough for the full way.

## What you will notice

* **Valve maintenance gives the valves time to move, also in unused rooms in winter.** Before, ThermoSmart
  could take back the command to open almost at once, so the valve hardly had time to move, while the diagnostics said
  "completed". It also ran only in summer and vacation mode.
  * *When:* Sunday between 03:00 and 04:00, with Active Control on: in summer mode, in vacation mode and, new, in every
    room that has not been heated for 7 days. The count starts with this update, so the first run in winter comes after
    7 days at the earliest. Restarts do not start it again.
  * *What:* open for 30 seconds, close for 30 seconds, then back to the normal setpoint. You may hear the motor, and the
    radiator may get warm for a short time.
  * *If something is in the way:* the run stops when a window opens, you change something, or a device does not respond.
    The normal setpoint is restored, also after a restart; a thermostat that cannot be reached gets it when it is back.
    A run that stopped early is not repeated before the next week.
  * *Exception:* if you disable or remove the room during a run while a command to the thermostat is still unfinished, the
    valve can stay open or closed, and you have to set the thermostat yourself. If Home Assistant is stopped at such a
    moment, the setpoint is restored after the next start.
  * *Not included:* thermostats that are off, follow their own schedule or have their valve position controlled directly.
  * *To turn it off:* disable *valve maintenance* in the options of the room.
* **A heating failure is shown only after 60 minutes.** It used to be 35. Many heating systems also make hot water, and no
  heat reaches the radiators during that time. A real failure is therefore shown 25 minutes later. Part of learning still
  pauses after 35 minutes, as before.
* **No more notification about a heating failure.** It also appeared when a window was simply open for a long time. The
  failure is still shown in the status sensor, the attributes, the dashboard card, the diagnostics and the log. If you
  want a message, create an automation on the `heating_failure` attribute.
* **Fewer false alarms in rooms without a window contact.** Extra control cycles could count the same temperature drop
  several times and report an open window. Each measurement now counts once. A real drop is now also recognised when
  cycles follow each other closely.

## Thermostats with an external temperature source

* **A thermostat that names no temperature source is no longer ignored.** Some thermostats show `unknown` there and may
  regulate on their own sensor, although ThermoSmart supplies the room temperature. After 5 minutes ThermoSmart now writes
  a warning to the log. If *Automatically use external room temperature* is on, it also selects the external source.
* **The same after a sensor outage.** Such a thermostat could stay on its own sensor for good after the room sensor was
  back. ThermoSmart now selects the external source again, with or without that option.
* **No more endless commands.** ThermoSmart normally tries at most three times, at least 5 minutes apart. If the thermostat
  does not follow, you find a warning in the log and `restore_failed` in the diagnostics. It tries again after Active Control
  was switched off and on, after summer mode, or after a restart.
  * *Exception:* with the option on, switching Active Control off and on can lead to up to six commands, some of them right
    after each other. Undoing the switch-off and the option each have their own three attempts. A thermostat that follows
    the first command gets no more.
* **With the option on, ThermoSmart decides.** It selects the external source even if you had set the thermostat to its own
  sensor. This is not new, but the README now says so. To keep a thermostat on its own sensor, turn the option off.

## Learning

* **"Heating" is not always heating.** Some thermostats report "heating" for hours although they were told to close.
  Learning now ignores such a report. What is displayed does not change.
* **An open window contact counts at once.** Learning used to wait for the configured opening delay, so short airing went
  into the learned values. The regulation still uses the delay. Rooms that are aired often may learn more slowly.
* **Quick control cycles in a row disturb less.** Temperature jumps spread over several quick cycles are now recognised, and
  the measured heat after the valve closes is no longer distorted by them.
* **A wrong system clock no longer deletes stored episodes and daily records.** In return, they may stay for a few days longer
  than 90 days, or longer after a break such as summer. The learned values themselves are not protected yet, see
  *Known limits*.

## Diagnostics

New in the download of each room; there are no new entities:

* the last valve maintenance, with its result and the reason if it stopped early. "completed" means that the thermostats
  reported every step, not that the valve was seen moving;
* the last ten comfort starts: planned, started, warm at what time, how late. The system diagnostics show per day how many
  rooms were late;
* the last 20 window pauses, and what detected them;
* minutes per day in which the room was more than 0.5 °C too cold or too warm in the comfort period;
* commands per day, by kind and thermostat;
* how many results the recent control error is based on, and whether that is enough to judge it;
* the pause in learning after a sensor restart, as a separate reason.

These lists contain times that can show your heating schedule, or when somebody was at home. Look at the file before you
share it.

## Known limits

* A room that cools down slowly although it should be heated may not be reported as a heating failure at all.
* In the night of a clock change, the delays for windows and presence can be an hour too long or too short.
* In a room without a window contact, an open window is not detected in the hour after a valve maintenance started.
* A system clock that is wrong by weeks can still reset learned values, for example the learned preheat time. ThermoSmart
  then has to learn them again.
* A sensor that is stuck at a plausible value is still not detected.
