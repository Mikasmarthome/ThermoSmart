"""Constants for the ThermoSmart integration."""

DOMAIN = "thermosmart"
VERSION = "1.4.0-beta.4"
CARD_ASSET_VERSION = "1.2.1" # Keep CARD_VERSION in the card's .js synchronized with this value

# Bundled Lovelace card (custom_components/thermosmart/www/thermosmart-card.js).
# Registered once per HA session as a static path + frontend module URL —
# see async_setup_entry(). No separate HACS plugin install needed anymore.
CARD_FILENAME = "thermosmart-card.js"
CARD_URL_PATH = f"/{DOMAIN}/{CARD_FILENAME}"

# Config entry keys
CONF_CLIMATE_ENTITIES = "climate_entities"
CONF_WEATHER_ENTITY = "weather_entity"
CONF_OUTDOOR_TEMP_SENSOR = "outdoor_temp_sensor"
CONF_OUTDOOR_HUMIDITY_SENSOR = "outdoor_humidity_sensor"
CONF_OUTDOOR_WIND_SENSOR = "outdoor_wind_sensor"
CONF_OUTDOOR_SOLAR_SENSOR = "outdoor_solar_sensor"
CONF_OUTDOOR_RAIN_SENSOR = "outdoor_rain_sensor"
CONF_LEARNING_ENABLED = "learning_enabled"
CONF_SCHEDULE_ENABLED = "schedule_enabled"
CONF_PRESENCE_PERSONS = "presence_persons"
CONF_HOME_ZONE = "home_zone"           # Welche Zone gilt als "zuhause"?
CONF_PRESENCE_ARRIVAL_DELAY = "presence_arrival_delay"     # Minuten, 0 = sofort
CONF_PRESENCE_DEPARTURE_DELAY = "presence_departure_delay" # Minuten, 0 = sofort
CONF_VACATION_BOOLEAN = "vacation_boolean"
CONF_CALIBRATION_ENTITIES = "calibration_entities"
CONF_QUIRK_ENTITIES = "quirk_entities"
CONF_VALVE_MAINTENANCE = "valve_maintenance"

# Switches of a thermostat that compete with ThermoSmart and are switched off automatically
# (and never switched back on).
AUTO_QUIRK_PATTERNS = [
    "window_detection",   # Sonoff TRVZB, Danfoss – eigene Fenstererkennung
    "schedule",           # Internes Wochenprogramm – überschreibt externe Setpoints
]

# The user's own protection settings. ThermoSmart never switches these, whatever the route
# (automatic detection, a hand-edited quirk list).
PROTECTED_USER_SWITCH_PATTERNS = [
    "child_lock",         # Kindersicherung
    "frost_protection",   # Frostschutz des Thermostats
]

# Muster für automatisch erkannte Kalibrierungs-Entities
# Als Liste damit mehrere Protokoll-Konventionen erkannt werden
AUTO_CALIBRATION_PATTERNS = [
    "local_temperature_calibration",   # Zigbee2MQTT (TRVZB, Danfoss, Tuya, ...)
    "temperature_offset",              # Homematic IP (hahomematic), some ZHA devices
    "temperature_calibration",         # some ZHA device quirks
]

# Muster für automatisch erkannte External-Temperature-Input-Entities (TRVZB)
AUTO_EXT_TEMP_PATTERNS = ["external_temperature_input", "external_temperature"]

# Number that takes a direct valve position (written with the TPI duty cycle, scaled to the
# range of the entity). Accepted only together with a mode select of the same device that has
# a documented manual/automatic pair (AUTO_VALVE_MODE_PATTERNS): without it the valve cannot
# be handed back to the device. Devices without one are controlled by their setpoint.
# valve_opening_degree is intentionally excluded: on SONOFF TRVZB (and similar devices)
# it configures the maximum opening limit, not the live valve position. Writing the TPI
# duty-cycle to it caps heating capacity instead of modulating it. Those devices are
# controlled via climate.set_temperature (setpoint boost) instead.
AUTO_VALVE_PATTERNS = ["valve_position"]          # Eurotronic SPZB0001 (Zigbee2MQTT)

# Kalibrierungs-Inversion (z.B. ME167 invertiert Offset-Vorzeichen)
CONF_CALIBRATION_INVERT = "calibration_invert"

# TRV temperature source management (external/internal select on SONOFF TRVZB etc.)
CONF_MANAGE_TEMP_SOURCE = "manage_temp_source"

# Temperature source of a TRV (representations: temperature_source.py)
AUTO_TEMP_SOURCE_PATTERNS = ["temperature_sensor"]
AUTO_TEMP_SOURCE_SWITCH_PATTERNS = ["external_temperature_sensor"]   # SONOFF TRVZB (ZHA)

# How long the last confirmed presence decision is kept while no configured person has a usable state
# (unknown, unavailable or missing). Longer than the largest configurable arrival/departure delay (60 min),
# so the delay setting cannot be circumvented, and long enough for the usual causes (Home Assistant or
# router restart, a companion app that stops reporting for a while); short enough that a lost tracker does
# not freeze the heating in "home" or "away" for a whole day. After it, the regular schedule applies.
PRESENCE_UNKNOWN_RETENTION_SECONDS = 7200
EXTERNAL_TEMP_CHANGE_C = 0.3   # an external input differing this much from the room is rewritten
# Shortest pause between two values while the device reports that it has fallen back.
EXTERNAL_TEMP_RETRY_SECONDS = 600
# A changed calibration needs time to show in the reported temperature.
CALIBRATION_SETTLE_SECONDS = 1800

# Select that switches a TRV between automatic regulation and direct valve control
# (option pairs: handover.VALVE_MODE_OPTIONS). ThermoSmart controls the valve directly only
# while the device reports the manual mode, which is the user's choice on the device.
AUTO_VALVE_MODE_PATTERNS = ["trv_mode"]           # Eurotronic SPZB0001 (Zigbee2MQTT)

# Configured entities that do not exist are reported this long after Home Assistant has started
# (or after a later reload): other integrations may add theirs late.
MISSING_ENTITY_REPORT_SECONDS = 120

# Seconds all external temp sensors must be unavailable before switching TRV to internal
TEMP_SOURCE_SENSOR_GRACE_SECONDS = 300

# Sensor-outage fallback (sensor_outage.py). Every value is a ThermoSmart decision, not a
# documented device timeout: devices differ and most do not document how long they keep using a
# supplied value, so none is assumed.
# The room reference must be unusable this long before a supplied source is given back.
SENSOR_OUTAGE_CONFIRM_SECONDS = 300
# ... and usable this long (and the device must have been on its own sensor for the minimum
# dwell) before the supplied source is taken again.
SENSOR_OUTAGE_RECOVERY_SECONDS = 600
SENSOR_OUTAGE_MIN_DWELL_SECONDS = 900
# After this many fallbacks within the flap window recovery needs the longer hold.
SENSOR_OUTAGE_FLAP_COUNT = 4
SENSOR_OUTAGE_FLAP_WINDOW_SECONDS = 21600
SENSOR_OUTAGE_FLAP_RECOVERY_SECONDS = 3600
# Source commands per episode and the pause between two of them.
SENSOR_OUTAGE_MAX_ATTEMPTS = 3
SENSOR_OUTAGE_RETRY_SECONDS = 300

# TPI-Regler Konstanten
TPI_COEF_INT_DEFAULT  = 0.6    # Duty-Cycle-Anteil pro °C Raumfehler (0→100%)
TPI_COEF_EXT_DEFAULT  = 0.01   # Duty-Cycle-Anteil pro °C Außentemperatur-Delta
# Central unit string for all Learning rate predictions (°C/h).
# Gate 4 in read_tpi_coefficients_safe() and all unit assertions use this constant.
UNIT_C_PER_H = "C/h"
TPI_MAX_BOOST_CELSIUS = 8.0    # max. °C über Zieltemp für Setpoint-Konvertierung
# Direct-valve control: smallest change of the opening worth a command (% points).
# 0 and 100 %, a changed target and a room clearly above target are always sent.
# A change below the second value must also point in the same direction for two cycles: the
# smoothed room temperature has 0.1 °C steps, and one step alone is 6 % points of opening.
TPI_VALVE_MIN_CHANGE_PCT = 3
TPI_VALVE_UNCONFIRMED_CHANGE_PCT = 10
TPI_VALVE_OVERHEAT_C = 0.3
# Outdoor temperature unavailable: last value for this long, then a mild winter day.
OUTDOOR_BRIDGE_S, OUTDOOR_MISSING_S = 6 * 3600, 24 * 3600
OUTDOOR_NOMINAL_C = 10.0
TPI_VALVE_BUMP_PCT    = 10     # % extra beim Schließen (TRVZB motor-workaround)
TPI_VALVE_BUMP_DELAY  = 5.0    # Sekunden zwischen Bump-Open und Zielwert

# Zeitplan-Konfiguration (HH:MM Strings)
CONF_VACATION_TEMP     = "vacation_temp"       # Urlaubstemperatur (Frostschutz)
CONF_WINDOW_OPEN_TEMP  = "window_open_temp"    # TRV-Setpoint bei geöffnetem Fenster (pro Zone)
CONF_ECO_TEMP          = "eco_temp"            # Eco-Preset Temperatur
CONF_SCHED_WD_MORNING  = "sched_wd_morning"   # Werktag: Aufwachen  → comfort_temp
CONF_SCHED_WD_NIGHT    = "sched_wd_night"     # Werktag: Nacht      → night_temp
CONF_SCHED_WE_MORNING  = "sched_we_morning"   # Wochenende: Aufwachen → comfort_temp
CONF_SCHED_WE_NIGHT    = "sched_we_night"     # Wochenende: Nacht     → night_temp

VALVE_MAINTENANCE_HOUR = 3     # 03:00 Uhr nachts
VALVE_MAINTENANCE_WEEKDAY = 6  # Sonntag (0=Mo … 6=So)
VALVE_MAINTENANCE_BOOST_TEMP = 28.0  # °C für Vollöffnung
VALVE_MAINTENANCE_HOLD_SEC = 30      # open and closed, each from the thermostat's confirmation
VALVE_MAINTENANCE_CONFIRM_SEC = 60   # how long a confirmation is awaited (sleepy battery devices)
VALVE_MAINTENANCE_IDLE_DAYS = 7      # rooms not heated for this long are maintained in winter too
VALVE_MAINTENANCE_UNKNOWN_MIN = 60   # without readings for this long counts as heated
VALVE_MAINTENANCE_SETTLE_MIN = 60    # the radiator still gives off the heat of a run

DOMAIN_GLOBAL_SUMMER   = f"{DOMAIN}_global_summer"
DOMAIN_GLOBAL_VACATION = f"{DOMAIN}_global_vacation"
DOMAIN_GLOBAL_DEBUG    = f"{DOMAIN}_global_debug"

# Default values
DEFAULT_WEATHER_ENTITY = "weather.home"
DEFAULT_LEARNING_ENABLED = True
DEFAULT_SCAN_INTERVAL = 300  # seconds

# Temperatur-Standardwerte (für Fallbacks)
TEMP_COMFORT = 21.0
TEMP_NIGHT = 18.0
TEMP_AWAY = 17.0
TEMP_FROST_PROTECTION = 12.0
TEMP_ECO = 19.0
INDOOR_SAFETY_TEMP = 16.0  # °C – below this, automatic summer mode is bypassed for one cycle
WINDOW_OPEN_SETPOINT = 5.0  # TRV-Setpoint bei geöffnetem Fenster

# Weather-based adjustments
WEATHER_COLD_THRESHOLD = 0.0     # °C outdoor — boost heating
WEATHER_MILD_THRESHOLD = 10.0   # °C outdoor — reduce heating
WEATHER_WARM_THRESHOLD = 18.0   # °C outdoor — consider disabling
WEATHER_HOT_THRESHOLD = 22.0    # °C outdoor — disable heating

WEATHER_BOOST_OFFSET = 1.5      # °C added when very cold
WEATHER_REDUCE_OFFSET = -1.0    # °C subtracted when mild

# Wind chill factor: extra boost when windy + cold
WIND_THRESHOLD_MS = 10.0        # m/s
WIND_CHILL_BOOST = 0.5          # °C extra when cold AND windy

# Prognose-Feedback-Loop
FORECAST_DELTA_FULL_HEAT = 3.0   # °C unter Ziel → vollständig heizen, Prognose ignorieren
FORECAST_DELTA_BLEND = 1.5       # °C unter Ziel → Übergang beginnt

# Solar-Einfluss auf Temperatur-Offset (compute_temperature_offset)
SOLAR_OFFSET_THRESHOLD_W = 400.0   # W/m² – Solar reduziert Heiz-Offset ab diesem Wert
SOLAR_OFFSET_MIN_OUTDOOR_C = 5.0   # °C – Solar-Offset nur bei wärmerer Außentemp

# Solar-Gain-Erkennung (SunIntensitySensor)
SOLAR_GAIN_THRESHOLD_W = 300.0   # W/m² – unterhalb kein relevanter Solar-Wärmeeintrag
SOLAR_GAIN_MIN_OUTDOOR_C = 3.0   # °C – bei Kälte trotz Sonne keinen Abzug
SOLAR_GAIN_MAX_REDUCTION = 0.30  # max. 30 % Reduktion des Heizbedarfs durch Sonne

# Sommer/Winter-Erkennung
SUMMER_THRESHOLD = 18.0   # °C Außentemperatur über X Stunden → Sommer
WINTER_THRESHOLD = 15.0   # °C Außentemperatur unter X Stunden → Heizung an
SEASON_HOURS = 72         # Stunden die der Schwellwert überschritten sein muss

# Sensor-Noise-Filter
NOISE_FILTER_SPIKE_THRESHOLD = 4.0  # °C – Abweichung > Wert vom EMA → Messung ignorieren
NOISE_FILTER_EMA_ALPHA = 0.2        # EMA-Glättungsfaktor (kleiner = träger/stabiler)

# Sensor recovery. A reading more than NOISE_FILTER_SPIKE_THRESHOLD away from
# the sensor's filter baseline is rejected as a spike. Without a way back, a wrong first
# value or a long outage would reject every valid reading for ever. A rejected value
# becomes a CANDIDATE; the baseline is re-seeded only on mutually consistent evidence:
#   * at least SENSOR_RECOVERY_MIN_REPORTS independent reports (distinct HA last_reported
#     timestamps - repeated coordinator reads of one state count once) that agree within
#     SENSOR_RECOVERY_SPREAD_C, or
#   * a change-only sensor whose single new value stays unchanged for
#     SENSOR_RECOVERY_HOLD_S (it will not report again until the room changes).
# In a multi-sensor zone the candidate must also agree (within twice the spike threshold)
# with the other sensors' baselines. A sensor missing for SENSOR_STALE_GAP_S has no
# trustworthy baseline any more and is seeded again like a new sensor.
SENSOR_RECOVERY_MIN_REPORTS = 3
SENSOR_RECOVERY_SPREAD_C = 1.0
SENSOR_RECOVERY_HOLD_S = 600
SENSOR_STALE_GAP_S = 1800

# Near-target boost hysteresis (°C).
# Once positive boost is suppressed because the validated FAST room signal has
# reached the effective target, it stays suppressed until the fast signal falls
# this far BELOW target again. Prevents setpoint/boost chatter from minor
# measurement noise around target (e.g. alternating 20.4/20.6°C) without
# restoring the EMA-induced overheating delay. Chosen small (one device step on
# a 0.5°C-step TRV) so genuine cooling below target still re-enables boost
# within one cycle.
NEAR_TARGET_BOOST_HYSTERESIS_C = 0.3
# Smallest difference between the setpoint a TRV reports and the wanted one that is worth a command.
# Not above 0.5: a target change of half a degree has to reach the TRV.
SETPOINT_TOLERANCE_C = 0.5

# Fast-signal transient guard (°C).
# The fast (unsmoothed) control signal has only the ±NOISE_FILTER_SPIKE_THRESHOLD
# (4°C) spike guard, which is designed for the EMA and lets smaller isolated
# measurement errors through. An isolated DOWNWARD step larger than this value
# (which would spuriously raise heating demand) is held at the previous reading
# for ONE cycle and only accepted once a second reading confirms it. Upward
# excursions (which reduce heating / release boost) are never delayed, so no
# latency is added to necessary reductions. A genuine sustained drop is accepted
# after a single confirmation cycle. The EMA/trend/Learning signal is unaffected.
FAST_SIGNAL_DROP_GUARD_C = 1.5

# Heizmodi
HEATING_MODE_AUTO     = "auto"
HEATING_MODE_COMFORT  = "comfort"
HEATING_MODE_ECO      = "eco"
HEATING_MODE_NIGHT    = "night"
HEATING_MODE_AWAY     = "away"
HEATING_MODE_VACATION = "vacation"
HEATING_MODES = [
    HEATING_MODE_AUTO,
    HEATING_MODE_COMFORT,
    HEATING_MODE_ECO,
    HEATING_MODE_NIGHT,
    HEATING_MODE_AWAY,
    HEATING_MODE_VACATION,
]

# EMA-Zeitkonstante für 1h-Trend-Sensor (α ≈ 1-e^(-5min/60min))
EMA_1H_ALPHA = 0.08

# Slope-basierte Fenstererkennung (ohne Sensor)
# Aktiviert wenn KEINE window_sensors konfiguriert sind
WINDOW_SLOPE_THRESHOLD = 0.06   # °C/min – Abfallrate die auf offenes Fenster hindeutet (= 3.6°C/h)
WINDOW_SLOPE_EMA_ALPHA = 0.5    # EMA-Glättung der Slope (träger = weniger Fehlalarme)
WINDOW_SLOPE_MIN_POINTS = 2     # Mindest-Messpunkte unter Schwellwert bevor Alarm
# One measurement spans at least this long: a cycle seconds after the last one adds nothing new, and
# after a longer gap than the maximum the measuring starts anew.
WINDOW_SLOPE_MIN_INTERVAL_MINUTES = 1.0
# A cycle counts by the time since the last one: fully from the normal distance on, less if it came
# earlier. So extra cycles neither speed up the smoothing nor add up to a detection.
WINDOW_SLOPE_FULL_INTERVAL_MINUTES = DEFAULT_SCAN_INTERVAL / 60
WINDOW_SLOPE_MAX_INTERVAL_MINUTES = 30.0
WINDOW_SLOPE_CLOSE_TOLERANCE = 0.005  # °C/min: no clear fall any more, the detection ends
WINDOW_SLOPE_MAX_MINUTES = 60   # Longest time one detection without a contact may last

# Heizungsausfall-Erkennung
# Minutes of falling temperature despite a heat request. Shown (status, attributes, log) only after the
# longer time: while the heat source makes hot water, no heat arrives for that long.
HEATING_FAILURE_DELAY_MIN = 60
HEATING_FAILURE_LEARNING_PAUSE_MIN = 35  # learning pause and log of comfort starts
HEATING_FAILURE_SLOPE_THRESH = -0.01  # °C/min – negativer Trend trotz aktivem Heizbefehl
HEATING_FAILURE_CMD_DELTA = 2.0     # °C – Mindest-Delta Setpoint > Ist für "Heizbefehl aktiv"

# Dispatch-Fehler-Erkennung (Command-Fehler-Zähler)
DISPATCH_FAILURE_SUPPORT_EVENT_THRESHOLD = 5  # aufeinanderfolgende Fehlschläge → Support-Event


# Storage keys
STORAGE_VERSION = 1
STORAGE_KEY = f"{DOMAIN}_learning_data"

# Platforms
PLATFORMS = ["climate", "sensor", "switch", "select"]

# Icons
ICON_ZONE = "mdi:home-thermometer"
ICON_LEARNING = "mdi:brain"
ICON_WEATHER_ADJUST = "mdi:weather-partly-cloudy"
ICON_PREHEAT = "mdi:timer-play"
