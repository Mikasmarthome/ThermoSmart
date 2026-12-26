# ThermoSmart v1.4.0-beta.3 — release notes

**Pre-release (beta).** Baseline: v1.4.0-beta.2. This release fixes long pauses in learning, makes notifications
readable in your language and the diagnostics more honest, and ends a window detection that could get stuck in rooms
without a window contact. The regulation itself is unchanged, except in rooms without a window contact around such a
detection (see window detection below). Entity IDs, unique IDs, configuration, stored learning state and the
adaptive baseline of a running beta.2 installation are preserved. Minimum Home Assistant version: 2024.12.0.

Every statement comes from tests with simulated devices; nothing has been confirmed on real hardware.

## What changed since beta.2

* **Learning no longer pauses for about 10 hours after two control cycles in quick succession.** Some thermostats briefly
  report the old setpoint after a command; ThermoSmart then runs an extra cycle within seconds. If the smoothed room
  temperature moved by just 0.1 °C between the two, it was treated as an implausible jump, and the room did not learn until
  that reading had left the history. The check now rates readings less than a minute apart as if they were one minute
  apart. A single jump of more than 0.5 °C between two readings less than a minute apart still pauses
  learning; a rise spread over several quick cycles may not be detected. Affected rooms collect more heating, afterheat and
  outcome data than before, so learned values, the preheat time and the regulation based on them can change sooner.
* **Notifications in your language.** The notification about a heating failure was always in German; those about an
  incomplete hand-over after switching Active Control off, and about the temperature source of a removed zone, were
  always in English. All three now follow the language of your Home Assistant instance (24 languages). If the
  translations cannot be loaded, the English text appears. The conditions for a notification have not changed; for rooms
  without a window contact, see the note on heating failures under window detection below.
* **"Reached" results that ended too warm are shown separately.** A heating result counts as reached once the room is at
  the target, even if it ends well above it. The diagnostics, and the attributes of the *Outcome Score* sensor, now also
  show how many reached results ended more than 0.5 °C above the target, and how many of those rooms were already that
  warm at the start (for example a cellar with a low target). This is display only: the score, the success count and what
  is learned from them are the same as before. Results already stored are included.
* **Preheat comparisons are marked as not evaluated.** ThermoSmart collects them but does not yet compare them with the
  real result. The diagnostics now say so instead of showing only a growing number of open comparisons.
* **Clearer rejection reason.** A heating phase in which the room warmed up too little to measure is now counted as
  `temp_rise_too_small`. It used to be counted as `implausible_rate`, which sounded like a faulty sensor. Such phases were
  not learned from before either. Counts from earlier versions stay under the old name.
* **Stored episodes older than 90 days are removed for every type.** The 90-day limit was applied only to the type of
  episode that had just been added, so rarely recorded types (for example in a cellar) could stay much longer. It now
  applies to all stored types each time an episode is added. Such old episodes were not used for learning or regulation;
  they only appeared in the export and the diagnostics. Episodes are removed from the storage file in use. If
  an older storage file from before the renaming (`thermosmart_le2__…`) exists, its copy stays until the zone is removed;
  it is read again only if the current file is missing. Apart from such a copy, removed episodes cannot be restored.
* **Why learning paused is shown.** The diagnostics now count, per reason, how often and how long a disturbance kept a
  room from learning. For an implausible temperature jump they also show the time gap and the temperature step that
  started it. This is display only.
* **Window detection without a window contact no longer gets stuck.** In rooms without a contact, ThermoSmart detects an
  open window from a fast temperature drop. The detection ended only once the temperature stopped falling completely in
  the calculation, which a constant reading never reached because of rounding. A room could stay at the window setpoint for
  hours. The detection now ends as soon as the temperature no longer clearly falls (less than 0.005 °C per minute), and at
  the latest at the first control cycle after 60 minutes. After those 60 minutes the same drop does not trigger it again;
  the temperature has to stop falling first. If the window really is still open by then, the room is heated again. If the
  window stays open longer than that and the room keeps cooling, a heating failure notification can appear. While the room
  keeps cooling by roughly 0.75 °C per hour or more, a newly opened window is not detected. Until the temperature has
  stopped falling, the room does not learn, and the diagnostics count this time as an open window. After this pause,
  the room may heat slightly more for up to about 25 minutes, because the anticipation of the temperature rise starts
  fresh. When the detection first triggers has not changed, and rooms with a window contact are not affected.
* **Log messages in English.** Messages in the Home Assistant log that were still in German are now in English.
* **No false "recommendation only" event at startup.** The event log noted `learning_recommendation_only` for each zone at
  every start, because the Active Control switch had not been restored yet. The event is now recorded only after that.

Not changed: adaptive setpoint and valve TPI, the baseline regulation (apart from the effect after a window
detection without a contact described above), the learning models and their limits, the preheat calculation, presence,
window handling with contacts, rollback and recovery, and the storage format (apart from the removal of old episodes
described above). The known limitations of beta.1 and beta.2 still apply; in particular, a sensor frozen at a
plausible value is not detected.
