"""ThermoSmart Coordinator – Hauptkoordinator für eine Heizzone."""
from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any

from collections.abc import Callable

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.event import async_call_later, async_track_state_change_event
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed
from homeassistant.util import dt as dt_util

from .activity import DecisionLog, build_heating_activity, refresh_reported_action
from .learning_view import LearningStatusMixin
from .handover import HandoverMixin
from .sensor_outage import SensorOutageMixin
from .temperature_source import read_source
from .temperature_units import (
    finite_float,
    is_plausible_temperature_c,
    to_internal_temperature_c,
)
from .tpi import (
    AdaptiveSetpoint, CoastSetpoint, PulseSetpoint, Recovery, SetpointDeadband, compute_tpi,
    duty_to_setpoint,
)
from .const import (
    DOMAIN,
    PRESENCE_UNKNOWN_RETENTION_SECONDS,
    DEFAULT_SCAN_INTERVAL,
    CONF_PRESENCE_PERSONS,
    CONF_HOME_ZONE,
    CONF_PRESENCE_ARRIVAL_DELAY,
    CONF_PRESENCE_DEPARTURE_DELAY,
    CONF_VACATION_BOOLEAN,
    CONF_VACATION_TEMP,
    CONF_ECO_TEMP,
    CONF_SCHEDULE_ENABLED,
    NOISE_FILTER_SPIKE_THRESHOLD,
    NOISE_FILTER_EMA_ALPHA,
    SENSOR_RECOVERY_MIN_REPORTS,
    SENSOR_RECOVERY_SPREAD_C,
    SENSOR_RECOVERY_HOLD_S,
    SENSOR_STALE_GAP_S,
    NEAR_TARGET_BOOST_HYSTERESIS_C,
    FAST_SIGNAL_DROP_GUARD_C,
    TEMP_NIGHT,
    TEMP_ECO,
    TEMP_COMFORT,
    TEMP_AWAY,
    TEMP_FROST_PROTECTION,
    EMA_1H_ALPHA,
    FORECAST_DELTA_FULL_HEAT,
    FORECAST_DELTA_BLEND,
    SEASON_HOURS,
    HEATING_MODE_AUTO,
    HEATING_MODE_COMFORT,
    HEATING_MODE_NIGHT,
    HEATING_MODE_ECO,
    HEATING_MODE_AWAY,
    HEATING_MODE_VACATION,
    HEATING_FAILURE_DELAY_MIN,
    HEATING_FAILURE_LEARNING_PAUSE_MIN,
    HEATING_FAILURE_SLOPE_THRESH,
    HEATING_FAILURE_CMD_DELTA,
    DISPATCH_FAILURE_SUPPORT_EVENT_THRESHOLD,
    TPI_MAX_BOOST_CELSIUS,
    TPI_COEF_INT_DEFAULT,
    TPI_COEF_EXT_DEFAULT,
    TPI_VALVE_MIN_CHANGE_PCT,
    TPI_VALVE_UNCONFIRMED_CHANGE_PCT,
    TPI_VALVE_OVERHEAT_C,
    OUTDOOR_BRIDGE_S,
    OUTDOOR_MISSING_S,
    OUTDOOR_NOMINAL_C,
)
from .device_profiles import DeviceProfile
from .learning.clock import Clock, SystemClock
from .learning.models.preheat_timing import ComfortMinutes, ComfortStartLog
from .learning.research_daily_schemas import (
    CYCLE_GLOBAL_MODE, CYCLE_INTERVAL, CYCLE_PRESENCE, CYCLE_STARTUP, CYCLE_THERMOSTAT, CYCLE_WINDOW,
    WINDOW_CONTACT, WINDOW_TEMPERATURE_DROP,
)
from . import schedule
from .weather_engine import WeatherEngine
from .window import WindowMixin, WindowPauseLog, window_step_weight
from .season import SeasonMixin
from .trv_control import TRVControlMixin, _DispatchStats
from .maintenance import MaintenanceMixin

_LOGGER = logging.getLogger(__name__)

# Presence arrival/departure delay: wake-up timer vs. wall-clock jitter
_PRESENCE_DELAY_TOLERANCE = timedelta(seconds=1)

# Learning forecast bias application gates
_FORECAST_BIAS_MIN_TRUST = 0.35        # minimum trust to apply the °C bias correction
_FORECAST_BIAS_MIN_APPLY_C = 0.05     # noise floor – ignore sub-threshold corrections
_FORECAST_BIAS_CORRECTION_MAX_C = 2.0  # hard cap matching ForecastParameters.bias_correction_max_c

# TPI coef_int step-limiting — max change per coordinator cycle (~5 min).
# Derivation: at max 3 °C deficit, 0.10 step → 30 % duty change per cycle.  The
# full default→learned transition (|0.60 − 0.20| = 0.40) takes 4 cycles ≈ 20 min,
# which is well within a room's thermal time constant (30-120 min).
# Symmetric up/down: stepping up (more heating) is equally rate-limited to prevent
# abrupt duty increases on stale→valid recovery.
_TPI_COEF_INT_MAX_STEP_UP: float = 0.10
_TPI_COEF_INT_MAX_STEP_DOWN: float = 0.10
_TPI_COEF_INT_CLAMP_MIN: float = 0.15   # mirrors estimate_coefficients lower bound
_TPI_COEF_INT_CLAMP_MAX: float = 1.2    # mirrors estimate_coefficients upper bound
# A TRV that was told to close may go on reporting "heating" for hours. Learning ignores the
# report if the setpoint is this far below the TRV's own temperature for at least this long
# (a normal report follows within seconds, and the valve needs about a minute).
_FALSE_HEATING_MARGIN_C: float = 0.5
_FALSE_HEATING_AFTER_S: float = 120.0

class ControlAdaptationMode:
    """Derived control mode based on the two user-visible switches.

    Invariants (computed each cycle, never stored as state):
      INACTIVE           — Learning OFF + Active Control OFF: no ThermoSmart influence
      SHADOW_ONLY        — Learning ON  + Active Control OFF: monitoring only, Learning PAUSED
      DETERMINISTIC      — Learning OFF + Active Control ON:  TPI control, static defaults only
      ADAPTIVE           — Learning ON  + Active Control ON:  full adaptive Learning control
    """
    INACTIVE      = "inactive"
    SHADOW_ONLY   = "shadow_only"
    DETERMINISTIC = "deterministic"
    ADAPTIVE      = "adaptive"

    @staticmethod
    def derive(learning_mode_on: bool, active_control_on: bool) -> str:
        if learning_mode_on and active_control_on:
            return ControlAdaptationMode.ADAPTIVE
        if learning_mode_on:
            return ControlAdaptationMode.SHADOW_ONLY
        if active_control_on:
            return ControlAdaptationMode.DETERMINISTIC
        return ControlAdaptationMode.INACTIVE


async def async_apply_to_all_zones(coordinators, apply) -> None:
    """Apply one global change to every zone, then refresh them independently.

    All zones take over the new state before any device is contacted, so a slow
    or failing zone cannot delay or block the others.
    """
    zones = list(coordinators)
    for zone in zones:
        apply(zone)
    results = await asyncio.gather(
        *(zone.async_refresh_after_change(CYCLE_GLOBAL_MODE) for zone in zones),
        return_exceptions=True,
    )
    for zone, result in zip(zones, results):
        if isinstance(result, Exception):
            _LOGGER.warning(
                "ThermoSmart '%s': refresh after global change failed: %s",
                zone.zone_name, result,
            )


class ThermoSmartCoordinator(
    DataUpdateCoordinator,
    TRVControlMixin,
    MaintenanceMixin,
    SeasonMixin,
    WindowMixin,
    HandoverMixin,
    SensorOutageMixin,
    LearningStatusMixin,
):
    """Koordinator für eine einzelne Heizzone.

    Erbt von:
      TRVControlMixin    – Geräteerkennung, Kalibrierung, Quirks, Setpoint-Schreiben
      MaintenanceMixin   – wöchentliche Ventilübung
      SeasonMixin        – Sommer-Erkennung und Frostschutz
      WindowMixin        – Fenstererkennung mit Verzögerungslogik
      HandoverMixin      – geordnete Übergabe der Geräte bei Active Control AUS
    """

    def __init__(
        self,
        hass: HomeAssistant,
        entry: ConfigEntry,
        weather_engine: WeatherEngine,
        *,
        clock: "Clock | None" = None,
    ) -> None:
        super().__init__(
            hass, _LOGGER,
            name=f"{DOMAIN}_{entry.entry_id}",
            update_interval=timedelta(seconds=DEFAULT_SCAN_INTERVAL),
        )
        self.entry = entry
        self.weather_engine = weather_engine

        # Steuerungszustand
        self._active_control: bool = False
        # Increases with every Active Control / Learning switch change. A cycle
        # remembers the value its decision is based on; once it differs, the decision
        # is obsolete and must neither reach a device nor a model.
        self._control_generation: int = 0
        self._cycle_generation: int | None = None
        self._shutting_down: bool = False
        self._cycle_running: bool = False
        self._cycle_lock = asyncio.Lock()
        self._followup_pending: bool = False
        # TRVs whose setpoint changed while a cycle was running.
        self._trv_changes_in_cycle: set[str] = set()
        # Effective-learning switch state. The coordinator is the single runtime
        # owner: the Learning switch entity, integration setup (restore before
        # the first refresh) and the status sensor all read/write it here, not a
        # legacy engine flag. Defaults ON for a fresh install with no stored state.
        self._learning_switch_on: bool = True
        self._mode: str = HEATING_MODE_AUTO
        self._override: float | None = None
        self._override_schedule_period: str | None = None
        # In-memory preheat lifecycle, bound to ONE upcoming comfort event.
        # (event identity UTC ISO, comfort target at start). Deliberately NOT persisted:
        # a restart/reload re-evaluates from the plain start condition.
        self._preheat_latch: tuple[str, float] | None = None
        # True while the latched preheat is justified ONLY by a learned duration.
        # Cleared as soon as the deterministic rule would have started it as well.
        self._preheat_latch_learned: bool = False
        # TRV -> since when its "heating" contradicts its setpoint (see _learning_hvac_action).
        self._false_heating_since: dict[str, datetime] = {}
        # The last comfort starts and how warm the rooms were (diagnostics only).
        self._comfort_start_log = ComfortStartLog()
        # The last window pauses (diagnostics only).
        self._window_pause_log = WindowPauseLog()
        # How long the room was too cold or too warm in the comfort period (diagnostics only).
        self._comfort_minutes = ComfortMinutes()
        # What asked for the next cycle first, what started the current one, and the last
        # decisions (diagnostics only).
        self._next_cycle_trigger: str | None = None
        self._cycle_trigger: str = CYCLE_INTERVAL
        self._uncounted_cycles: deque[str] = deque(maxlen=10)   # before the daily data was attached
        self._decision_log = DecisionLog()
        self._init_handover()
        self._init_sensor_outage()
        self._init_learning_status()
        self._pre_vacation_mode: str | None = None
        self._summer_override: bool | None = None

        # Event-Listener
        self._event_unsub: list = []

        # Fenster-Tracking (genutzt von WindowMixin)
        self._window_open_at: dict[str, datetime] = {}
        self._window_close_at: dict[str, datetime] = {}
        # A contact was open since the last cycle that learning has seen (_take_window_airing).
        self._window_airing: bool = False
        # Sensors whose open/close transitions this coordinator has observed live
        # (event listener). For those, _window_open_at/_window_close_at are
        # authoritative; HA's last_changed is only used to reconstruct an
        # in-progress delay for sensors not yet observed (reload / HA restart).
        self._window_seen: set[str] = set()
        # Sensors first evaluated while HA was still starting.
        self._window_first_checked: set[str] = set()
        self._window_startup_initialised: set[str] = set()
        self._window_open_temp: dict[str, float] = {}
        # Cancel functions for scheduled delay-expiry refreshes (one slot per sensor)
        self._window_delay_cancel: dict[str, Callable[[], None]] = {}

        # Präsenz-Tracking (Anwesenheits-/Abwesenheitsverzögerung)
        # None = noch nicht initialisiert; erster Aufruf übernimmt den Rohzustand
        # sofort (kein künstlicher Verzögerungs-Bootstrap nach Neustart/Reload).
        self._presence_all_away_confirmed: bool | None = None
        self._presence_pending_target: bool | None = None
        self._presence_pending_since: datetime | None = None
        self._presence_delay_cancel: Callable[[], None] | None = None
        # Start of the current period without a usable person state (None = states usable) and the wake-up
        # that ends the retention of the last confirmed decision. The start is set once per period, so
        # repeated unknown events cannot extend the retention.
        self._presence_unknown_since: datetime | None = None
        self._presence_unknown_cancel: Callable[[], None] | None = None

        self._last_written_setpoints: dict[str, float] = {}
        # Per TRV (sent, reported, first, last): setpoint commands that did not change its report.
        self._unmet_setpoints: dict[str, tuple] = {}
        # Boost tracking per zone (keyed by zone_id; used by TRVControlMixin._apply_temperature).
        # Must be initialized before the first coordinator refresh to avoid AttributeError.
        self._boost_active: dict = {}

        # Learning Support Critical Event dedupe state — tracks the previous cycle's
        # window/summer/manual hold flags so _maybe_record_support_hold_events()
        # emits a landmark only on a genuine transition, never every cycle.
        # Event production only; never read by any control/decision path.
        self._support_event_window_hold_active: bool = False
        self._support_event_summer_hold_active: bool = False
        self._support_event_manual_override_active: bool = False
        # TRV dispatch event dedupe: fires only when the (event_type, reason,
        # setpoint) signature genuinely changes from the previous cycle —
        # a zone sitting at target for hours must not spam one event per
        # cycle. "Recommendation only" (active_control off) uses its own
        # transition flag, matching the hold-event pattern above.
        self._support_event_recommendation_only_active: bool = False
        self._support_event_last_trv_signature: tuple | None = None
        self._support_event_last_sent_setpoint: float | None = None
        # Room-temperature sensor dedupe: unavailable/restored follow a
        # boolean transition flag (True = last known state was available);
        # the fallback-in-use signal uses a small signature cache so it
        # records once per fallback episode, not once per cycle while the
        # room sensor stays unavailable.
        self._support_event_room_sensor_available: bool = True
        self._support_event_last_fallback_signature: tuple | None = None

        # Kalibrierung (genutzt von TRVControlMixin)
        self._calibration_offsets: dict[str, float] = {}
        self._auto_quirk_entities: list[str] = []
        self._auto_calibration_map: dict[str, str] = {}
        self._auto_ext_temp_map: dict[str, str] = {}
        self._auto_valve_map: dict[str, str] = {}
        self._auto_temp_source_map: dict[str, str] = {}
        self._auto_valve_mode_map: dict[str, str] = {}
        self._auto_valve_limit_map: dict[str, dict[str, str]] = {}   # read-only diagnostics
        self._valve_manual: set[str] = set()         # TRVs last seen in manual valve mode
        self._calibration_check: dict[str, dict] = {}
        self._external_sent_at: dict[str, datetime] = {}
        self._trv_offline: set[str] = set()
        # Per-entity consecutive setpoint-dispatch-failure counter (Device
        # Compatibility) — reset to 0 on any successful dispatch for that
        # entity; drives a single, rate-limited Support Critical Event after
        # DISPATCH_FAILURE_SUPPORT_EVENT_THRESHOLD consecutive failures.
        self._dispatch_consecutive_failures: dict[str, int] = {}
        # Entities already warned about missing TARGET_TEMPERATURE support
        # (dual-setpoint / HEAT_COOL-only devices) — warn once, not every cycle.
        self._dual_setpoint_warned: set[str] = set()

        # Device profiles — populated by async_detect_device_entities (TRVControlMixin)
        self._device_profiles: dict[str, DeviceProfile] = {}

        # Temperature source management (genutzt von TRVControlMixin)
        self._temp_source_owned: dict[str, str] = {}   # select_entity_id → "external"
        self._source_watch: dict[str, dict] = {}       # select_entity_id → see _track_sources
        self._temp_source_warn_ts: datetime | None = None

        # Sommer (genutzt von SeasonMixin)
        self._outdoor_temp_history: deque = deque(
            maxlen=int(SEASON_HOURS * 3600 / DEFAULT_SCAN_INTERVAL)
        )
        self._is_summer: bool = False
        self._indoor_safety_active: bool = False

        # Wartung (genutzt von MaintenanceMixin)
        self._init_maintenance()

        # Sensor-Filterung
        self._sensor_ema: dict[str, float] = {}
        # The same filter for the window detection by temperature, advanced by time, not per cycle.
        self._sensor_window_ema: dict[str, float] = {}
        self._room_window_temp: float | None = None
        self._sensor_noise_count: dict[str, int] = {}
        # Per-sensor recovery state (isolated per sensor id):
        #   _sensor_candidate    — rejected-but-consistent readings gathered as evidence.
        #   _sensor_last_seen_at — last time the sensor delivered ANY valid reading.
        # _sensor_reseeded is set when a baseline was re-seeded; the next cycle then
        # restarts slope/1h-EMA so the jump is not read as a real temperature trend.
        self._sensor_candidate: dict[str, dict] = {}
        self._sensor_last_seen_at: dict[str, datetime] = {}
        self._sensor_reseeded: bool = False
        # Sensors that formed the room temperature last time (Learning continuity only).
        self._room_sources: frozenset = frozenset()
        self._room_sources_changed: bool = False
        # Fast-signal transient guard state (per sensor):
        #   _sensor_fast_prev_raw   — last accepted raw reading (genuine-change ref).
        #   _sensor_fast_dip_pending — True while an unconfirmed large downward step
        #                              is being held for one-cycle confirmation.
        self._sensor_fast_prev_raw: dict[str, float] = {}
        self._sensor_fast_dip_pending: dict[str, bool] = {}
        # Near-target boost suppression hold (per zone — one coordinator per zone).
        # True while the fast signal is in the at/above-target regime (with
        # NEAR_TARGET_BOOST_HYSTERESIS_C hysteresis on the way back down).
        # _boost_hold_target is the effective target the hold was last evaluated
        # against; a material change clears the hold (§6 hysteresis lifecycle).
        self._boost_suppress_hold: bool = False
        self._boost_hold_target: float | None = None

        # Live-Cache für sofortige Card-Aktualisierung (unabhängig vom 5-min-Zyklus)
        self._live_temp: float | None = None
        self._live_humidity: float | None = None

        # Temperatur-Trend
        self._indoor_temp_prev: tuple[datetime, float] | None = None
        self._indoor_temp_slope: float | None = None
        self._ema_1h: float | None = None

        # Slope-basierte Fenstererkennung (genutzt von WindowMixin._check_window_slope)
        self._slope_win_ema: float | None = None
        self._slope_win_ref: tuple[datetime, float] | None = None   # last measurement (UTC, °C)
        self._slope_win_consec: float = 0.0          # measurements below the threshold, by weight
        self._slope_window_active: bool = False
        self._slope_window_since: datetime | None = None
        self._slope_window_blocked: bool = False

        # Heizungsausfall-Erkennung
        self._heating_failure_since: datetime | None = None
        # Shown failure: status, attributes and log warning (no notification is sent)
        self._heating_failure_notified: bool = False
        # Set earlier than the shown failure: learning pause and log of comfort starts
        self._heating_failure_pauses_learning: bool = False
        # State of the room reference: fresh (a configured sensor gives a valid reading),
        # unavailable (every configured sensor is unavailable, unknown, invalid or rejected) or
        # none. A valid, plausible reading is trusted however long its value stays unchanged.
        self._room_reference_state: str = "none"
        # Source of current_temp in the previous cycle ("room" sensor or "trv" fallback): a switch
        # is a step between two sensors, not a temperature trend.
        self._indoor_temp_src: str | None = None

        # Debug-Logging: Modus-Tracking für Wechsel-Erkennung
        self._last_effective_mode: str | None = None

        # Restore initialization barrier: set True the first time Active Control
        # RestoreEntity calls its setter after restore.
        # Learning mode is read from config (not a RestoreEntity) → not in barrier.
        self._active_control_initialized: bool = False

        # Learning runtime is attached with adaptive-control capability. The
        # effective adaptation mode is derived per cycle from the Learning
        # and Active Control switches; with Active Control off, it remains
        # shadow-only.
        self._learning_shadow = None
        # Authoritative live decision record for the last completed cycle.
        # Built pre-dispatch and completed post-dispatch; consumed by compute_decision_trace_safe().
        self._last_live_decision: object = None

        # Coordinator-level decision identity (baseline, Learning-independent).
        # Stable across cycles as long as the decision type and effective target don't
        # change materially (> 0.05 °C); resets on Reload/Unload (correct: new session).
        # Uses make_decision_id() from capture.py as the single ID authority.
        self._coord_decision_id: object = None      # Optional[DecisionId]
        self._coord_decision_target: object = None   # Optional[float]
        self._coord_decision_type: object = None     # Optional[str]

        # TPI coef_int step-limiting state (transient, per zone, resets on restart).
        # _tpi_coef_int_smoothed: last used coef_int; initialized to deterministic default
        # so the first cycle starts from a known safe state regardless of Learning predictions.
        # _tpi_duty_previous: last duty cycle for trace/audit (None before first cycle).
        self._tpi_coef_int_smoothed: float = TPI_COEF_INT_DEFAULT
        self._tpi_duty_previous: float | None = None
        self._valve_last_target: float | None = None
        # Adaptive direct valve: last opening a command was sent for, and the direction in
        # which the previous cycle wanted to change it (see _valve_min_change).
        self._valve_sent_duty: float | None = None
        self._valve_direction: int = 0
        # Adaptive setpoint TRVs: the last command and when it was decided (session only).
        self._adaptive_setpoint = AdaptiveSetpoint()
        self._pulse_setpoint = PulseSetpoint()
        self._coast_setpoint = CoastSetpoint()
        self._setpoint_deadband = SetpointDeadband()
        self._recovery = Recovery()
        self._outdoor_last: tuple[datetime, float] | None = None

        # Injectable clock — replaced by FakeClock in simulation/tests.
        # All fachliche Zeitaufrufe in this coordinator must go through self._clock.
        # Production callers pass nothing → SystemClock; tests/simulation pass FakeClock.
        self._clock: Clock = clock if clock is not None else SystemClock()

    # ── Eigenschaften ────────────────────────────────────────────────

    def attach_learning_shadow(self, shadow) -> None:
        """Attach the Learning runtime (adaptive-control capable; effective mode
        is derived per cycle from the Learning and Active Control switches)."""
        self._learning_shadow = shadow
        self._store_cycle_counts()

    def _now_local(self):
        """Return current local time derived from the injected clock.

        Uses dt_util.as_local() for timezone conversion only — not as a time source.
        All fachliche local-time calls in coordinator and its mixins must use this.
        For the schedule and the time of day only: durations are measured in UTC, because
        subtracting two local times is an hour off when the clocks change in between.
        """
        return dt_util.as_local(self._clock.now_utc())

    @property
    def zone_id(self) -> str:
        return self.entry.entry_id

    @property
    def zone_name(self) -> str:
        return self.entry.data.get("name", "Zone")

    @property
    def zone_cfg(self) -> dict:
        return {**self.entry.data, **self.entry.options}

    def _learning_mode_enabled(self, cfg: dict) -> bool:
        """True when Learning may influence control and observe.

        Effective learning = the zone config flag AND the user's Learning
        switch. The coordinator owns the switch state (``_learning_switch_on``);
        the switch entity and integration setup write it here, so a single
        source drives control, the status sensor and diagnostics alike.
        """
        if not cfg.get("learning_enabled", True):
            return False
        return self._learning_switch_on

    def set_learning_switch(self, on: bool) -> None:
        """Set the user-facing Learning switch state (the effective-learning
        owner). Called on restore (before the first refresh) and on every
        user toggle; combined with the config flag in _learning_mode_enabled()."""
        was_effective = self._learning_effective()
        if bool(on) != self._learning_switch_on:
            self._control_generation += 1
        self._learning_switch_on = bool(on)
        self._on_learning_effective_change(was_effective)

    def _learning_effective(self, cfg: dict | None = None) -> bool:
        """The ONE predicate for training and learned control influence.

        Both switches, the zone's config flag and a completed Active Control restore
        are required. Everything that trains a model or lets a learned value influence
        a decision asks this; ``_learning_mode_enabled`` only describes the user's
        Learning setting (status display).
        """
        return (self._active_control
                and self._active_control_initialized
                and not self._shutting_down
                and self._learning_mode_enabled(self.zone_cfg if cfg is None else cfg))

    @property
    def cycle_obsolete(self) -> bool:
        """True when a switch changed after the running cycle took its decision."""
        return (self._cycle_generation is not None
                and self._cycle_generation != self._control_generation)

    def _on_learning_effective_change(self, was_effective: bool) -> None:
        """Learning stopped being effective: drop everything that is still in progress.

        Trained models and their persistence are untouched."""
        if was_effective and not self._learning_effective() and self._learning_shadow is not None:
            self._learning_shadow.pause_safe()

    # ── Setter ──────────────────────────────────────────────────────

    def set_active_control(self, active: bool) -> None:
        """The single owner of the control-enabled state.

        The climate entity and the Active Control switch both read it from here
        and are notified so neither can drift from the other. Switching it off
        starts the bounded device handover, which the next cycle executes.
        """
        active = bool(active)
        was_active, was_effective = self._active_control, self._learning_effective()
        if active != was_active:
            self._control_generation += 1
        self._active_control = active
        if not self._active_control_initialized:
            # The first cycle after a start knew neither the switches nor the learned factor:
            # it must not decide for the whole pre-heating.
            self._preheat_latch = None
            self._preheat_latch_learned = False
        self._active_control_initialized = True
        if was_active and not active:
            if self._maintenance_task is not None and not self._maintenance_task.done():
                self._maintenance_task.cancel()
            self._begin_handover()
        elif active and not was_active:
            self._supersede_handover()
        self._on_learning_effective_change(was_effective)
        _LOGGER.info(
            "ThermoSmart '%s': Active Control %s",
            self.zone_name,
            "ON – thermostat is controlled" if active else "OFF – observation only",
        )
        self.async_update_listeners()

    # ── Lifecycle and follow-up refresh ─────────────────────────────

    def async_begin_shutdown(self) -> None:
        """Stop issuing device commands; called before the entry is unloaded.

        Commands already handed to Home Assistant cannot be recalled.
        """
        self._shutting_down = True
        self._followup_pending = False

    def async_abort_shutdown(self) -> None:
        """Resume normal operation when the unload did not succeed."""
        self._shutting_down = False

    def note_cycle_trigger(self, trigger: str) -> None:
        """Remember what asks for the next cycle (diagnostics only). The first one counts."""
        if self._next_cycle_trigger is None:
            self._next_cycle_trigger = trigger

    async def async_refresh_after_change(self, trigger: str) -> None:
        """Refresh so that an external change (window, global control) is applied.

        A debounced request made while a cycle is running can be dropped by
        Home Assistant when that cycle outlives the debounce cooldown. In that
        case remember it and run exactly one follow-up after the cycle.
        """
        if self._shutting_down:
            return
        self.note_cycle_trigger(trigger)
        if self._cycle_running:
            self._followup_pending = True
            return
        await self.async_request_refresh()

    @callback
    def _request_event_refresh(self, trigger: str) -> None:
        if self._shutting_down:
            return
        self.note_cycle_trigger(trigger)
        if self._cycle_running:
            self._followup_pending = True
            return
        self.hass.async_create_task(self.async_request_refresh())

    def _trv_differs_from_command(self, entity_id: str) -> bool:
        state = self.hass.states.get(entity_id)
        written = self._last_written_setpoints.get(entity_id)
        if state is None or written is None:
            return False
        try:
            reported = to_internal_temperature_c(self.hass, state.attributes.get("temperature"))
            return reported is not None and abs(reported - written) > 0.4
        except (TypeError, ValueError):
            return False

    def _finish_cycle(self) -> None:
        self._cycle_running = False
        if self.cycle_obsolete:
            self._followup_pending = True
        self._cycle_generation = None
        changed, self._trv_changes_in_cycle = self._trv_changes_in_cycle, set()
        if any(map(self._trv_differs_from_command, changed)):
            self.note_cycle_trigger(CYCLE_THERMOSTAT)
            self._followup_pending = True
        if self._followup_pending and not self._shutting_down:
            self._followup_pending = False
            # The new cycle waits for this one to release _cycle_lock: cycles never overlap.
            self.hass.async_create_task(self.async_refresh())

    def set_mode(self, mode: str) -> None:
        if mode != self._mode and self._override is not None:
            _LOGGER.debug(
                "ThermoSmart '%s': clearing manual override due to mode change %s → %s",
                self.zone_name, self._mode, mode,
            )
            self._override = None
            self._override_schedule_period = None
        self._mode = mode
        # Immediately patch adjusted_target with the preset base temperature so
        # that async_write_ha_state() in climate.py can expose the new target at
        # once – before async_request_refresh() runs the full weather/learning
        # recalculation.  The refresh will overwrite this value with the properly
        # adjusted figure shortly after.
        if self.data is not None and isinstance(self.data.get("zone"), dict):
            cfg = self.zone_cfg
            quick_target = {
                HEATING_MODE_COMFORT:  cfg.get("comfort_temp", TEMP_COMFORT),
                HEATING_MODE_NIGHT:    cfg.get("night_temp", TEMP_NIGHT),
                HEATING_MODE_ECO:      cfg.get(CONF_ECO_TEMP, TEMP_ECO),
                HEATING_MODE_AWAY:     cfg.get("away_temp", TEMP_AWAY),
                HEATING_MODE_VACATION: cfg.get(CONF_VACATION_TEMP, TEMP_FROST_PROTECTION),
                HEATING_MODE_AUTO:     cfg.get("comfort_temp", TEMP_COMFORT),
            }.get(mode)
            if quick_target is not None:
                self.data["zone"]["adjusted_target"] = quick_target

    def set_vacation_override(self, active: bool) -> None:
        """Globaler Urlaubs-Override – speichert/restauriert den bisherigen Modus."""
        if active:
            if self._override is not None:
                _LOGGER.debug(
                    "ThermoSmart '%s': clearing manual override due to vacation mode",
                    self.zone_name,
                )
                self._override = None
                self._override_schedule_period = None
            if self._mode != HEATING_MODE_VACATION:
                self._pre_vacation_mode = self._mode
            self._mode = HEATING_MODE_VACATION
        else:
            self._mode = self._pre_vacation_mode or HEATING_MODE_AUTO
            self._pre_vacation_mode = None
        _LOGGER.info(
            "ThermoSmart '%s': Vacation override %s (mode: %s)",
            self.zone_name, "ON" if active else "OFF", self._mode,
        )

    def set_summer_override(self, value: bool | None) -> None:
        """Globaler Sommer-Override vom domain-weiten Select.

        value=True  → Sommer erzwungen  (_is_summer = True)
        value=False → Winter erzwungen   (_is_summer = False)
        value=None  → Automatik          (_is_summer wird durch _update_summer_mode neu berechnet)
        """
        self._summer_override = value
        if value is True:
            if self._override is not None:
                _LOGGER.debug(
                    "ThermoSmart '%s': clearing manual override due to summer mode",
                    self.zone_name,
                )
                self._override = None
                self._override_schedule_period = None
            self._is_summer = True
        elif value is False:
            self._is_summer = False
        # value is None: _is_summer unverändert, nächster _update_summer_mode-Zyklus übernimmt
        _LOGGER.info(
            "ThermoSmart '%s': Summer override %s",
            self.zone_name,
            "ON (forced)" if value is True
            else ("OFF (forced)" if value is False else "automatic – 72 h detection active"),
        )

    def set_override(self, value: float, period: str | None = None) -> None:
        """Set the manual override. ``period`` is the schedule period it was set in (a restored one
        keeps its original period, so a boundary passed while Home Assistant was down ends it)."""
        self._override = value if value >= 5.0 else None
        self._override_schedule_period = (
            period or self._current_schedule_period()) if self._override else None

    def get_override(self) -> float | None:
        return self._override

    # ── Zeitplan-Helfer ──────────────────────────────────────────────

    def _resolve_base_target(self, mode: str, cfg: dict) -> float:
        """Base target temperature for the current mode/time — a thin binding of
        this zone's clock and config to the pure schedule component."""
        return schedule.resolve_base_target(
            self._now_local(), mode,
            comfort_temp=cfg.get("comfort_temp", 21.0),
            night_temp=cfg.get("night_temp", TEMP_NIGHT),
            away_temp=cfg.get("away_temp", 17.0),
            vacation_temp=cfg.get(CONF_VACATION_TEMP, 12.0),
            eco_temp=cfg.get(CONF_ECO_TEMP, TEMP_ECO),
            cfg=cfg,
        )

    def _current_schedule_period(self) -> str:
        return schedule.current_schedule_period(self._now_local(), self.zone_cfg)

    def _minutes_until_next_comfort(self, cfg: dict) -> int | None:
        """Minuten bis zur nächsten Komfortphase – None wenn bereits aktiv."""
        return schedule.minutes_until_next_comfort(self._now_local(), cfg)

    def _next_comfort_event(self, cfg: dict):
        """Stable instant of the upcoming comfort start (None when inside comfort).

        The identity of the event — NOT ``now + rounded minutes``, which
        drifts every cycle. Same value on every cycle until the event is reached.
        """
        return schedule.next_comfort_event(self._now_local(), cfg)

    # ── Event-Listener ───────────────────────────────────────────────

    def setup_event_listeners(self) -> None:
        cfg = self.zone_cfg
        window_sensors: set[str] = set(s for s in cfg.get("window_sensors", []) if s)
        presence: set[str] = set(p for p in cfg.get(CONF_PRESENCE_PERSONS, []) if p)
        # CONF_VACATION_BOOLEAN: planned per-zone vacation boolean input —
        # implemented here (tracks state changes) but NOT exposed in config_flow UI.
        vacation_entity = cfg.get(CONF_VACATION_BOOLEAN, "")
        if vacation_entity:
            presence.add(vacation_entity)
        climate_entities: set[str] = set(e for e in cfg.get("climate_entities", []) if e)

        all_tracked = window_sensors | presence
        if all_tracked:
            @callback
            def _handle_state_change(event) -> None:
                old = event.data.get("old_state")
                new = event.data.get("new_state")
                entity_id = event.data["entity_id"]
                if old is None and new is not None and entity_id in window_sensors:
                    self._window_seen.add(entity_id)  # entity creation is not a close
                if old is None or new is None or old.state == new.state:
                    return
                now = self._clock.now_utc()

                if entity_id in window_sensors:
                    self._window_seen.add(entity_id)
                    open_delay_td = timedelta(minutes=cfg.get("window_open_delay", 5))
                    close_delay_td = timedelta(minutes=cfg.get("window_close_delay", 2))

                    def _refresh_in(delay_td, _eid=entity_id):
                        @callback
                        def _expired(_now):
                            self._window_delay_cancel.pop(_eid, None)
                            self._request_event_refresh(CYCLE_WINDOW)

                        self._window_delay_cancel[_eid] = async_call_later(
                            self.hass, max(0.0, delay_td.total_seconds()), _expired)

                    if new.state == "on":
                        # Cancel any pending timer (leftover close-delay or open-delay)
                        _cancel = self._window_delay_cancel.pop(entity_id, None)
                        if _cancel is not None:
                            _cancel()
                        self._window_mark_open(entity_id, now)
                        current = self._read_avg_sensor(cfg.get("temp_sensors", []), is_temperature=True)
                        if current is not None:
                            self._window_open_temp[entity_id] = current
                        # Refresh exactly when the open delay expires so window-open mode activates
                        # at the configured time, not at the next regular coordinator cycle.
                        _refresh_in(open_delay_td - (now - self._window_open_at[entity_id]))
                    elif new.state == "off":
                        # Cancel any pending open-delay timer (sensor closed before delay elapsed)
                        _cancel = self._window_delay_cancel.pop(entity_id, None)
                        if _cancel is not None:
                            _cancel()
                        # Shared transition: whoever sees the close first starts the close
                        # delay; a close the poll already handled keeps its time, only the refresh
                        # timer for its expiry is (re)armed here.
                        self._window_mark_closed(entity_id, now, open_delay_td)
                        closed_at = self._window_close_at.get(entity_id)
                        if closed_at is not None:
                            _refresh_in(close_delay_td - (now - closed_at))
                        self._window_open_temp.pop(entity_id, None)
                    # unknown/unavailable: no transition, timers and state are kept.

                _LOGGER.info(
                    "ThermoSmart '%s': %s changed (%s → %s) – immediate update",
                    self.zone_name, entity_id, old.state, new.state,
                )
                self._request_event_refresh(
                    CYCLE_WINDOW if entity_id in window_sensors else CYCLE_PRESENCE)

            cancel = async_track_state_change_event(
                self.hass, list(all_tracked), _handle_state_change
            )
            self._event_unsub.append(cancel)

        if climate_entities:
            @callback
            def _handle_trv_change(event) -> None:
                new = event.data.get("new_state")
                show = self._refresh_reported_action(self.data)
                # TRV-only zone: keep display cache current when no external sensor.
                if new is not None and not temp_sensors:
                    trv_t = self._read_trv_avg_temp(list(climate_entities))
                    if trv_t is not None:
                        self._live_temp = trv_t
                        show = True
                if show:
                    self.async_update_listeners()
                if new is None:
                    return
                if not self._active_control:
                    return
                if self.maintenance_holds():
                    return                       # its own setpoints; the run watches them itself
                # During window-open, the TRV may echo its previous setpoint before
                # confirming the frost temp — suppress manual-change detection to
                # prevent ping-pong between frost temp and normal setpoint.
                if (self.data or {}).get("zone", {}).get("window_open", False):
                    return
                entity_id = event.data["entity_id"]
                new_setpoint = new.attributes.get("temperature")
                last_written = self._last_written_setpoints.get(entity_id)
                if new_setpoint is None or last_written is None:
                    return
                try:
                    new_setpoint = to_internal_temperature_c(self.hass, new_setpoint)
                    if new_setpoint is None:
                        return
                    if abs(new_setpoint - last_written) > 0.4:
                        if self._cycle_running:
                            # May be the echo of the command being sent right
                            # now; decide once the cycle has recorded it.
                            self._trv_changes_in_cycle.add(entity_id)
                            return
                        _LOGGER.info(
                            "ThermoSmart '%s': manual TRV change detected %s "
                            "(%.1f°C instead of %.1f°C) – immediate correction",
                            self.zone_name, entity_id, float(new_setpoint), last_written,
                        )
                        self._request_event_refresh(CYCLE_THERMOSTAT)
                except (TypeError, ValueError):
                    pass

            cancel_trv = async_track_state_change_event(
                self.hass, list(climate_entities), _handle_trv_change
            )
            self._event_unsub.append(cancel_trv)

        # Temp- und Feuchtigkeitssensoren: Live-Cache für sofortige Card-Aktualisierung
        temp_sensors: set[str] = set(s for s in cfg.get("temp_sensors", []) if s)
        humidity_sensors: set[str] = set(s for s in cfg.get("humidity_sensors", []) if s)
        all_indoor_sensors = temp_sensors | humidity_sensors
        if all_indoor_sensors:
            @callback
            def _handle_sensor_change(event) -> None:
                new = event.data.get("new_state")
                if new is None or new.state in ("unknown", "unavailable"):
                    return
                if temp_sensors:
                    val = self._read_raw_avg_sensor(list(temp_sensors))
                    if val is not None:
                        self._live_temp = val
                if humidity_sensors:
                    val = self._read_avg_sensor(list(humidity_sensors))
                    if val is not None:
                        self._live_humidity = val
                self.async_update_listeners()

            cancel_sensors = async_track_state_change_event(
                self.hass, list(all_indoor_sensors), _handle_sensor_change
            )
            self._event_unsub.append(cancel_sensors)

        _LOGGER.debug(
            "ThermoSmart '%s': event listeners registered (%d presence/window, %d TRVs)",
            self.zone_name, len(all_tracked), len(climate_entities),
        )

    def cleanup_event_listeners(self) -> None:
        for cancel in self._event_unsub:
            cancel()
        self._event_unsub.clear()
        for cancel in self._window_delay_cancel.values():
            cancel()
        self._window_delay_cancel.clear()
        self._cancel_presence_delay_timer()
        self._cancel_presence_unknown_timer()
        self._cancel_handover_retry()

    def _cancel_presence_delay_timer(self) -> None:
        if self._presence_delay_cancel is not None:
            self._presence_delay_cancel()
            self._presence_delay_cancel = None

    def _cancel_presence_unknown_timer(self) -> None:
        if self._presence_unknown_cancel is not None:
            self._presence_unknown_cancel()
            self._presence_unknown_cancel = None

    @callback
    def _presence_unknown_expired(self, _now) -> None:
        self._presence_unknown_cancel = None
        self._request_event_refresh(CYCLE_PRESENCE)

    def _presence_without_usable_state(self) -> bool:
        """Decision while no configured person has a usable state.

        Unknown or unavailable presence is not confirmed absence. The last confirmed decision is kept for
        ``PRESENCE_UNKNOWN_RETENTION_SECONDS`` counted from the first cycle without usable state; without a
        confirmed decision, or after the retention, the regular schedule applies (not away). A pending
        arrival or departure is dropped: it was not confirmed by a usable state.
        """
        now = self._clock.now_utc()
        if self._presence_pending_target is not None:
            self._cancel_presence_delay_timer()
            self._presence_pending_target = None
            self._presence_pending_since = None
        if self._presence_unknown_since is None:
            self._presence_unknown_since = now
        if self._presence_all_away_confirmed is None:
            return False
        remaining = PRESENCE_UNKNOWN_RETENTION_SECONDS - (now - self._presence_unknown_since).total_seconds()
        if remaining > 0:
            if self._presence_unknown_cancel is None:
                self._presence_unknown_cancel = async_call_later(
                    self.hass, remaining + 1, self._presence_unknown_expired)
            return self._presence_all_away_confirmed
        # Retention over: the old decision is not evidence any more. A later usable state is adopted like
        # at start-up.
        self._presence_all_away_confirmed = None
        self._cancel_presence_unknown_timer()
        return False

    @callback
    def _presence_delay_expired(self, _now) -> None:
        self._presence_delay_cancel = None
        self._request_event_refresh(CYCLE_PRESENCE)

    @staticmethod
    def _presence_delay_minutes(raw) -> float:
        """Configured delay in minutes, sanitised: the options selector allows 0-60
        min, but a stored value may be malformed (string, NaN, negative, huge). Anything
        that is not a finite number is 0 (= immediate, the pre-feature behaviour); the
        value is clamped to the supported 0-60 range. Never raises."""
        value = finite_float(raw)
        if value is None:
            return 0.0
        return max(0.0, min(60.0, value))

    def _resolve_presence_all_away(
        self, raw_all_away: bool, *, states_known: bool = True
    ) -> bool:
        """Debounce the raw aggregated presence signal with arrival/departure delays.

        Pure, timestamp-based evaluator re-run every coordinator cycle — mirrors
        window.py's _check_window_open(). An entity change already triggers an
        immediate refresh (setup_event_listeners' shared _handle_state_change),
        which re-enters here promptly; this method additionally schedules an
        async_call_later wake-up for the moment the delay elapses, so a
        confirmation does not have to wait for the next periodic poll.

        Bootstrap (first call after __init__, i.e. after startup/reload/
        reconfigure): adopts the current raw state immediately, no delay,
        but only once at least one configured person has a known state. Right
        after a Home Assistant start the person entities may still be missing
        or "unknown"/"unavailable", which reads as "everyone away"; adopting
        that would make the arrival delay hold the zone in away mode after
        every restart. Until a real state is seen the raw value is returned
        unchanged and nothing is latched.
        """
        now = self._clock.now_utc()

        if self._presence_all_away_confirmed is None:
            if not states_known:
                return False
            self._presence_all_away_confirmed = raw_all_away
            self._presence_pending_target = None
            self._presence_pending_since = None
            return raw_all_away

        if raw_all_away == self._presence_all_away_confirmed:
            if self._presence_pending_target is not None:
                self._cancel_presence_delay_timer()
                self._presence_pending_target = None
                self._presence_pending_since = None
            return self._presence_all_away_confirmed

        cfg = self.zone_cfg
        delay = timedelta(minutes=self._presence_delay_minutes(
            cfg.get(CONF_PRESENCE_DEPARTURE_DELAY, 0) if raw_all_away
            else cfg.get(CONF_PRESENCE_ARRIVAL_DELAY, 0)
        ))

        if self._presence_pending_target != raw_all_away:
            # New transition (or reversal of an in-progress one) — (re)start pending.
            self._cancel_presence_delay_timer()
            self._presence_pending_target = raw_all_away
            self._presence_pending_since = now
            if delay > timedelta(0):
                self._presence_delay_cancel = async_call_later(
                    self.hass, delay.total_seconds(), self._presence_delay_expired
                )

        # The wake-up timer runs on the event-loop clock, this check on the wall
        # clock; the tolerance keeps a wake-up that fires a hair early from
        # postponing the confirmation to the next periodic poll.
        if (
            delay <= timedelta(0)
            or now - self._presence_pending_since + _PRESENCE_DELAY_TOLERANCE >= delay
        ):
            self._presence_all_away_confirmed = raw_all_away
            self._presence_pending_target = None
            self._presence_pending_since = None
            self._cancel_presence_delay_timer()

        return self._presence_all_away_confirmed

    # ── Authoritative Live Decision Builder ──────────────────────────

    def _get_coord_decision_id(self, recommendation, *, ts: str) -> object:
        """Return a stable coordinator-level decision_id for the current cycle.

        Uses the canonical ``make_decision_id()`` from the capture module — the same
        function that Learning's CaptureCoordinator uses — so there is exactly one ID
        authority.  The ID is stable across successive cycles as long as the decision
        type and effective target don't change materially (>0.05 °C threshold mirrors
        CaptureCoordinator._decision_changed).  It resets on Reload/Unload, which is
        correct: a new HA session starts a new decision lineage.

        When Learning is present, enrich_live_decision_pre_dispatch() will replace this ID
        with the Learning-generated one (which may be the same or a continuation).  Without
        Learning, this ID is authoritative for the Record, Trace and any future Outcome binding.
        """
        try:
            from .learning.runtime.capture import make_decision_id, DecisionType
        except ImportError:
            return None
        target = recommendation.get("effective_target")
        # Map coordinator state to DecisionType for ID stability domain
        if recommendation.get("preheat_status") in ("heating", "preheating"):
            dec_type = DecisionType.PREHEAT
            dtype_str = "preheat"
        else:
            dec_type = DecisionType.NORMAL
            dtype_str = "normal"
        target_f = float(target) if target is not None else None
        # A new decision opens when type or target changes materially.
        # For no-target decisions (summer, window-open, absence) the type change is enough.
        type_changed = (dtype_str != self._coord_decision_type)
        target_changed = (
            self._coord_decision_id is None
            or target_f is None
            or self._coord_decision_target is None
            or abs(target_f - self._coord_decision_target) > 0.05
        )
        if self._coord_decision_id is None or type_changed or target_changed:
            self._coord_decision_id = make_decision_id(self.zone_id, dec_type, ts)
            self._coord_decision_target = target_f
            self._coord_decision_type = dtype_str
        return self._coord_decision_id

    def _build_baseline_live_decision(self, recommendation, *, ts, mode_str):
        """Create authoritative LiveDecisionRecord from coordinator recommendation dict.

        Always called regardless of Learning shadow presence.  Learning-specific fields
        (decision_id, onset_delay) remain None and are added by
        ``LearningShadowController.enrich_live_decision_pre_dispatch()`` when a shadow
        is attached.  Never raises — returns None on unexpected error.
        """
        try:
            from .learning.decision.contracts import LiveDecisionRecord
            setpoint = recommendation.get("trv_setpoint")
            setpoint = float(setpoint) if setpoint is not None else None
            _tpi_diag = recommendation.get("tpi_coef_diag") or {}
            return LiveDecisionRecord(
                decision_id=self._get_coord_decision_id(recommendation, ts=ts),
                zone_id=self.zone_id,
                ts=ts,
                mode=mode_str,
                baseline_setpoint_c=setpoint,
                final_setpoint_c=setpoint,
                preheat_minutes=float(recommendation.get("preheat_minutes") or 0.0),
                preheat_status=recommendation.get("preheat_status"),
                heat_rate_c_per_h=_tpi_diag.get("heat_rate_c_per_h"),
                heat_rate_confidence=_tpi_diag.get("hr_confidence"),
                heat_rate_source=recommendation.get("tpi_coef_source"),
                onset_delay_min=None,       # enriched by shadow if available
                onset_delay_source=None,    # enriched by shadow if available
            )
        except Exception:
            return None

    # ── Hauptschleife ────────────────────────────────────────────────

    async def _async_update_data(self) -> dict:
        """One control cycle at a time.

        Newer Home Assistant serialises refreshes itself; the supported minimum (2024.12) does not,
        so two cycles could otherwise run at once and command the same devices."""
        async with self._cycle_lock:
            data = await self._async_run_cycle()
            # A device may have answered this cycle's own command since the cycle read its report.
            self._refresh_reported_action(data)
            return data

    def _refresh_reported_action(self, data: dict | None) -> bool:
        """Show what the TRVs report now. No cycle, no command, nothing for Learning."""
        zone = (data or {}).get("zone")
        return bool(zone) and refresh_reported_action(
            self.hass, self.zone_cfg.get("climate_entities", []), zone)

    async def _async_run_cycle(self) -> dict:
        if self._shutting_down:
            return self.data
        if self.maintenance_holds() and self._active_control and self.data is not None:
            # The valve maintenance holds the thermostats for at most a few minutes. It notices
            # itself what must end it, and always requests a cycle when it is over.
            self._next_cycle_trigger = None
            return self.data
        self._cycle_running = True
        self._count_cycle()
        try:
            # Reset per-cycle live decision record — prevents cross-cycle staleness
            # when the shadow is absent or removed between cycles.
            self._last_live_decision = None
            cfg = self.zone_cfg

            weather_data = await self.weather_engine.async_get_data()
            # Everything from here on is decided on the switch state of this moment.
            self._cycle_generation = self._control_generation
            self._update_summer_mode(weather_data)

            presence = self._get_presence_state()
            mode = self._effective_mode(presence)
            if self._last_effective_mode is not None and mode != self._last_effective_mode:
                if presence.get("vacation"):
                    _reason = "vacation"
                elif self._mode != HEATING_MODE_AUTO:
                    _reason = "manual"
                elif presence.get("all_away"):
                    _reason = "presence"
                else:
                    _reason = "schedule"
                _LOGGER.debug(
                    "ThermoSmart '%s': effective mode changed %s → %s reason=%s",
                    self.zone_name, self._last_effective_mode, mode, _reason,
                )
            self._last_effective_mode = mode
            recommendation = await self._compute_recommendation(cfg, weather_data, mode)

            effective_summer = self._is_summer
            if self._is_summer and self._summer_override is None:
                current_indoor = recommendation.get("current_temp")
                # Presets are independent. The lowest of the day/night pair is the cold
                # limit (identical to night_temp for every ordinary night <= comfort setup).
                safety_threshold = min(cfg.get("night_temp", TEMP_NIGHT),
                                       cfg.get("comfort_temp", TEMP_COMFORT))
                if current_indoor is not None and current_indoor < safety_threshold:
                    effective_summer = False
                    if not self._indoor_safety_active:
                        self._indoor_safety_active = True
                        _LOGGER.warning(
                            "ThermoSmart '%s': Automatic summer mode temporarily bypassed "
                            "because indoor temperature %.1f°C is below night temperature %.1f°C",
                            self.zone_name,
                            current_indoor,
                            safety_threshold,
                        )
                elif self._indoor_safety_active and (
                    current_indoor is None or current_indoor >= safety_threshold + 0.5
                ):
                    self._indoor_safety_active = False
                    _LOGGER.info(
                        "ThermoSmart '%s': Automatic summer mode indoor safety cleared "
                        "(indoor %.1f°C ≥ night temp %.1f°C + 0.5°C hysteresis)",
                        self.zone_name,
                        current_indoor if current_indoor is not None else float("nan"),
                        safety_threshold,
                    )
            else:
                if self._indoor_safety_active:
                    self._indoor_safety_active = False

            recommendation["is_summer"] = effective_summer

            # Derive adaptation mode once per cycle from the two user-visible switches.
            # All Learning adaptive reads below are gated on _learning_mode_on (BOTH
            # switches), otherwise only deterministic defaults influence the decision.
            _learning_mode_on = self._learning_effective(cfg)
            _active_control_on = self._active_control
            _adaptation_mode = ControlAdaptationMode.derive(
                self._learning_mode_enabled(cfg), _active_control_on)
            recommendation["adaptation_mode"] = _adaptation_mode
            recommendation["learning_effective"] = _learning_mode_on

            # Use effective_target (weather-adjusted) for TPI/TRV calculations.
            # adjusted_target is only the display value.
            target = recommendation.get("effective_target")
            current_temp = recommendation.get("current_temp")
            _outdoor, _outdoor_learning = self._effective_outdoor(weather_data.get("temperature"))
            if target is not None:
                # TPI-Koeffizienten: Learning authoritative.
                # When the Learning shadow is not attached, deterministic TPI
                # defaults are used — never any legacy engine coefficients.
                if _learning_mode_on and self._learning_shadow is not None:
                    # The learned TPI coef_int OVERRIDE is DISABLED for actual control.
                    # The learned coef_int (heat_loss_rate / heat_rate, clamped and blended;
                    # see read_tpi_coefficients_safe) is a dimensionless rate ratio, not a
                    # proportional error-correction gain, and its application was found to
                    # weaken the proportional heating response with no demonstrated benefit.
                    # The configured/default coefficients are now authoritative regardless of
                    # Learning maturity or confidence. read_tpi_coefficients_safe() is still
                    # called — a pure read — so the learned value stays OBSERVABLE in
                    # diagnostics, but it NEVER reaches compute_tpi(). coef_ext was already
                    # always the static default (Variante A), so the outdoor contribution is
                    # unchanged. The step-limiting smoother is pinned to the default so the
                    # learned value cannot reach control indirectly through it either.
                    _coef_learned_obs, _coef_ext_obs, _tpi_hl_rate, _tpi_src_obs, _tpi_diag = (
                        self._learning_shadow.read_tpi_coefficients_safe()
                    )
                    coef_int = TPI_COEF_INT_DEFAULT      # authoritative — never the learned override
                    coef_ext = TPI_COEF_EXT_DEFAULT
                    self._tpi_coef_int_smoothed = TPI_COEF_INT_DEFAULT
                    # Diagnostics must stay TRUTHFUL: control uses the deterministic baseline,
                    # so report that as the source and as the selected/candidate coefficient —
                    # never claim the learned override was applied. The learned model output
                    # (coef_int_learned, blend_weight, heat_rate/heat_loss rates, confidences)
                    # is preserved from the read for pure observability, with an explicit
                    # ``learned_tpi_override_disabled`` marker so a consumer can tell the
                    # learned data exists but is deliberately not applied.
                    _tpi_diag = dict(_tpi_diag)
                    _tpi_diag.update({
                        "coef_int_candidate": TPI_COEF_INT_DEFAULT,
                        "coef_int_previous": TPI_COEF_INT_DEFAULT,
                        "transition_applied": False,
                        "transition_reason": "learned_tpi_override_disabled",
                        "coef_int_max_step_up": _TPI_COEF_INT_MAX_STEP_UP,
                        "coef_int_max_step_down": _TPI_COEF_INT_MAX_STEP_DOWN,
                        "learned_tpi_override_disabled": True,   #
                        # Preserve the learned read status (cold_start / valid_learning /
                        # low_confidence / …) for observability — it is NOT the control
                        # source (which is the deterministic baseline).
                        "read_status": _tpi_src_obs,
                    })
                    # tpi_coef_source reflects what DRIVES control (the deterministic
                    # baseline), not the learned read status (which is observability only).
                    recommendation["tpi_coef_source"] = "deterministic_baseline"
                    recommendation["tpi_hl_rate"] = _tpi_hl_rate   # observability only; no control effect
                    recommendation["tpi_coef_int"] = coef_int
                    recommendation["tpi_coef_ext"] = coef_ext
                    recommendation["tpi_coef_diag"] = _tpi_diag
                else:
                    # Learning shadow not attached (disabled). Deterministic defaults only —
                    # Legacy learning engine _heat_loss_ema must never be read for control.
                    coef_int, coef_ext = TPI_COEF_INT_DEFAULT, TPI_COEF_EXT_DEFAULT
                    self._tpi_coef_int_smoothed = TPI_COEF_INT_DEFAULT  # keep in sync
                    recommendation["tpi_coef_source"] = "deterministic_baseline"
                    recommendation["tpi_hl_rate"] = None
                    recommendation["tpi_coef_int"] = coef_int
                    recommendation["tpi_coef_ext"] = coef_ext
                    recommendation["tpi_coef_diag"] = {
                        "coef_int_default": TPI_COEF_INT_DEFAULT,
                        "coef_int_candidate": TPI_COEF_INT_DEFAULT,
                        "coef_int_previous": TPI_COEF_INT_DEFAULT,
                        "coef_int_learned": None, "blend_weight": 0.0,
                        "relative_only": False, "outdoor_context_available": False,
                        "heat_rate_c_per_h": None, "heat_loss_c_per_h": None,
                        "hr_confidence": None, "hl_confidence": None,
                        "transition_applied": False,
                        "transition_reason": "no_shadow",
                        "coef_int_max_step_up": _TPI_COEF_INT_MAX_STEP_UP,
                        "coef_int_max_step_down": _TPI_COEF_INT_MAX_STEP_DOWN,
                    }
                # Heating demand is a time-critical decision → drive TPI with the
                # validated FAST room signal (no EMA lag), falling back to the smoothed
                # value only when no fast signal exists. This removes the ~20–25 min
                # setpoint-reduction lag seen in simulation.
                # The fast signal is used for the SETPOINT-BOOST path (overshoot
                # prevention) and external-temperature sync. The DIRECT-VALVE path
                # keeps the production baseline EMA signal (see below).
                tpi_room = recommendation.get("fast_room_temp")
                if tpi_room is None:
                    tpi_room = current_temp
                if tpi_room is not None:
                    duty_cycle = compute_tpi(
                        target, tpi_room,
                        _outdoor,
                        coef_int, coef_ext,
                    )
                else:
                    duty_cycle = 0.0

                _setpoint_trvs = self._setpoint_trvs(cfg)
                has_valve = any(
                    self._direct_valve(eid)
                    for eid in cfg.get("climate_entities", [])
                )

                # The radiators keep heating after the valves have closed. Until (or without) Learning
                # knows this room better, a recovery ends by the default anticipation.
                self._recovery.update(
                    self._clock.now_utc(), target, recommendation.get("fast_room_temp"))

                # Zones with setpoint TRVs may use a learned holding offset and rise
                # anticipation (models/setpoint_tpi.py). Without effective Learning, without
                # enough evidence or without benefit they keep the deterministic controller.
                _setpoint_tpi = {}
                if _learning_mode_on and self._learning_shadow is not None and _setpoint_trvs:
                    _setpoint_tpi = self._learning_shadow.read_setpoint_tpi_safe(
                        target=target, fast=recommendation.get("fast_room_temp"),
                        outdoor=_outdoor,
                        devices=self._trv_kinds(cfg), recovering=self._recovery.active)
                    recommendation["tpi_setpoint_adaptation"] = _setpoint_tpi.get("diag")
                _grid = self._adaptive_setpoint_grid(_setpoint_trvs)
                _pulse = bool(_setpoint_tpi.get("pulse"))
                if _grid is None and _setpoint_tpi.get("adaptive") and not _pulse:
                    _setpoint_tpi["diag"].update(applied=False, reason="setpoint_steps_too_coarse")
                _adaptive_sp = bool(_setpoint_tpi.get("adaptive")) and (
                    _pulse or _grid is not None)
                if not _adaptive_sp or _pulse:
                    self._adaptive_setpoint.reset()
                if not _adaptive_sp or not _pulse:
                    self._pulse_setpoint.reset()
                recommendation["tpi_setpoint_adaptive"] = _adaptive_sp
                # The recovery of a setpoint TRV ends by a learned lead (not by the fixed default).
                recommendation["tpi_setpoint_lead_learned"] = bool(
                    _setpoint_trvs and _setpoint_tpi.get("lead_learned")
                    and "anticipation_c" in _setpoint_tpi)
                recommendation["tpi_setpoint_offset_c"] = (
                    _setpoint_tpi["offset_c"] if _adaptive_sp and not _pulse else 0.0)
                _coast_ant = 0.0
                if _setpoint_trvs and not _adaptive_sp:
                    _coast_ant = _setpoint_tpi.get("anticipation_c", self._recovery.anticipation)
                if tpi_room is not None:
                    tpi_room += _coast_ant
                    if _coast_ant > 0:
                        duty_cycle = compute_tpi(
                            target, tpi_room, _outdoor, coef_int, coef_ext)

                if has_valve:
                    # TRV mit Ventilsteuerung: Setpoint = Ziel (kein Boost nötig)
                    trv_setpoint = target
                    # Direct valve-POSITION regulation keeps the PRODUCTION
                    # BASELINE room signal (EMA / current_temp). The fast-signal
                    # change is scoped to setpoint-boost regulation and external
                    # temperature sync; it must not alter direct-valve demand, which
                    # the baseline computed from the EMA. For identical EMA inputs the
                    # valve duty is therefore byte-equivalent to the baseline. A
                    # maximum valve-opening-limit device (VALVE_MAX_LIMIT) is excluded
                    # from _auto_valve_map upstream and never reaches this path.
                    # Zones whose TRVs are ALL valve-controlled may use a learned holding
                    # coefficient and rise anticipation (models/valve_tpi.py). In mixed zones
                    # the valves follow the zone's setpoint adaptation, so that all radiators of
                    # the room work towards the same temperature. Every zone without effective
                    # Learning keeps the deterministic controller.
                    _valve_tpi = {}
                    if _adaptive_sp:
                        _valve_tpi = {
                            "adaptive": True, "anticipation_c": _setpoint_tpi["anticipation_c"],
                            "hold": _setpoint_tpi["valve_hold"]}
                    elif _setpoint_trvs:
                        _valve_tpi = {"anticipation_c": _coast_ant}
                    if (_learning_mode_on and self._learning_shadow is not None
                            and self._all_trvs_valve_controlled(cfg)):
                        _valve_tpi = self._learning_shadow.read_valve_tpi_safe(
                            fast=recommendation.get("fast_room_temp"),
                            outdoor=_outdoor,
                            recovering=self._recovery.active)
                        recommendation["tpi_valve_adaptation"] = _valve_tpi.get("diag")
                    _anticipation = _valve_tpi.get("anticipation_c", self._recovery.anticipation)
                    if _valve_tpi.get("hold") is not None:
                        coef_ext = _valve_tpi["hold"]
                    if _valve_tpi.get("adaptive"):
                        recommendation["tpi_coef_source"] = "adaptive_direct_valve"
                    recommendation["tpi_anticipation_c"] = round(_anticipation, 3)
                    # Small corrections are held back, but never after a target change and
                    # never while the room is clearly too warm.
                    _hold_back = (
                        self._valve_last_target is not None
                        and abs(target - self._valve_last_target) <= 0.05
                        and current_temp is not None
                        and current_temp < target + TPI_VALVE_OVERHEAT_C)
                    self._valve_last_target = target
                    if current_temp is not None:
                        # While the room rises the smoothed temperature is far behind it.
                        _valve_room = (max(current_temp, tpi_room - _coast_ant)
                                       if self._recovery.anticipation > 0 else current_temp)
                        dispatch_duty = compute_tpi(
                            target, _valve_room + _anticipation,
                            _outdoor,
                            coef_int, coef_ext,
                        )
                        recommendation["_valve_min_change_pct"] = (
                            self._valve_min_change(dispatch_duty) if _hold_back else 0)
                    else:
                        dispatch_duty = duty_cycle
                    diag_src = current_temp if current_temp is not None else tpi_room
                # What direct-valve TRVs get as setpoint. In a mixed zone the setpoint TRVs need
                # the setpoint law like in any other zone: at the bare target they leave the
                # whole recovery to the valves.
                recommendation["_direct_valve_setpoint"] = target
                if _setpoint_trvs or not has_valve:
                    # TRV ohne Ventilsteuerung: Duty-Cycle → Boost-Setpoint
                    trv_setpoint = duty_to_setpoint(target, duty_cycle, TPI_MAX_BOOST_CELSIUS)
                    if not has_valve:
                        dispatch_duty = duty_cycle
                        diag_src = tpi_room
                    # Overshoot guard: once the validated fast room signal has
                    # REACHED OR EXCEEDED the effective target, no positive boost is
                    # appropriate — the only remaining boost would be TPI residual
                    # (EMA rounding) or the outdoor feed-forward term, both of which
                    # merely drive overshoot above target. Remove positive boost only.
                    # Scope/justification:
                    #   • Applies to the setpoint TRVs only.
                    #   • NEVER lowers the setpoint below target and NEVER forces
                    #     setpoint == target while below target — legitimate heat-up
                    #     boost (fast_room < target) is fully preserved.
                    #   • The positive boost removed here is purely TPI-derived; device
                    #     calibration/compensation is a separate mechanism (calibration
                    #     entity / resolve_device_effective_setpoint) and is untouched.
                    #   • This is the single dispatched-setpoint computation; no later
                    #     stage re-inflates recommendation["trv_setpoint"].
                    #
                    # Near-target hysteresis: the suppression regime latches once
                    # the fast signal reaches target and only releases when it falls
                    # NEAR_TARGET_BOOST_HYSTERESIS_C below target again. This prevents
                    # boost/setpoint chatter from minor noise around target (e.g.
                    # 20.4/20.6°C alternation) without reintroducing the EMA overheating
                    # delay — the suppression still engages on the first at-target cycle.
                    #
                    # Hysteresis lifecycle (§6): a genuine effective-target change ends
                    # the current suppression regime so renewed heating for the NEW
                    # target is never blocked by a hold latched against the OLD target
                    # (e.g. a schedule setback→comfort step). Uses the existing
                    # effective target only; no new constant or predictive tuning.
                    if tpi_room is not None and target is not None:
                        if (self._boost_hold_target is None
                                or abs(target - self._boost_hold_target) > 0.05):
                            self._boost_suppress_hold = False
                        self._boost_hold_target = target
                        if tpi_room >= target:
                            self._boost_suppress_hold = True
                        elif tpi_room < target - NEAR_TARGET_BOOST_HYSTERESIS_C:
                            self._boost_suppress_hold = False
                        # within [target-hysteresis, target): keep previous hold state
                    else:
                        self._boost_suppress_hold = False
                        self._boost_hold_target = target
                    if (
                        self._boost_suppress_hold
                        and target is not None
                        and trv_setpoint > target
                    ):
                        trv_setpoint = target
                        recommendation["boost_suppressed_at_target"] = True
                    _coast = None
                    if _adaptive_sp or tpi_room is None:
                        self._coast_setpoint.reset()
                    else:
                        _coast = self._coast_setpoint.next(
                            target=target, room=tpi_room - _coast_ant, anticipation=_coast_ant)
                    if _coast is not None:
                        trv_setpoint = _coast
                    if _adaptive_sp:
                        self._setpoint_deadband.reset()
                    else:
                        trv_setpoint = self._setpoint_deadband.next(target, trv_setpoint)
                    if _coast_ant > 0:
                        recommendation["tpi_anticipation_c"] = round(_coast_ant, 3)
                    if _adaptive_sp:
                        if _pulse:
                            dispatch_duty = compute_tpi(
                                target, tpi_room + _setpoint_tpi["anticipation_c"],
                                _outdoor,
                                coef_int, _setpoint_tpi["hold"])
                            trv_setpoint = self._pulse_setpoint.next(
                                self._clock.now_utc(), target=target, room=tpi_room,
                                duty=dispatch_duty / 100.0,
                                anticipation=_setpoint_tpi["anticipation_c"],
                                pulse_min=_setpoint_tpi["pulse_min"])
                        else:
                            trv_setpoint = self._adaptive_setpoint.next(
                                self._clock.now_utc(), target=target, room=tpi_room,
                                offset=_setpoint_tpi["offset_c"],
                                anticipation=_setpoint_tpi["anticipation_c"],
                                grid=_grid)
                        recommendation["boost_suppressed_at_target"] = False
                        recommendation["tpi_anticipation_c"] = round(_setpoint_tpi["anticipation_c"], 3)
                        recommendation["tpi_coef_source"] = (
                            "adaptive_pulses" if _pulse else "adaptive_setpoint")
                        # The grid already limits the number of commands.
                        recommendation["_setpoint_tolerance"] = 0.25
                        if not has_valve and not _pulse:
                            # Heat is requested as far as the setpoint is above the room.
                            dispatch_duty = max(0.0, min(
                                100.0, (trv_setpoint - tpi_room) / TPI_MAX_BOOST_CELSIUS * 100.0))

                # Lets the dispatch release an obsolete raised setpoint even within the
                # tolerance (see _apply_temperature). Hysteresis-aware.
                recommendation["_at_target_boost_hold"] = bool(self._boost_suppress_hold)

                recommendation["trv_setpoint"] = trv_setpoint
                # tpi_duty_cycle reflects the DISPATCHED duty for this zone: the fast
                # signal for the setpoint-boost path, the baseline EMA signal for the
                # direct-valve path. _async_set_valve_percent reads this value.
                recommendation["tpi_duty_cycle"] = round(dispatch_duty, 1)
                recommendation["tpi_coef_int"] = round(coef_int, 3)
                recommendation["tpi_coef_ext"] = round(coef_ext, 5)
                recommendation["tpi_valve_direct"] = has_valve
                # Enrich tpi_coef_diag with duty-level trace for transition audit.
                # duty_candidate: duty that would result from using candidate coef_int directly.
                # duty_previous: duty from the previous cycle (for delta/stability verification).
                # duty_used: actual duty applied this cycle (with step-limited coef_int).
                _tpi_d = recommendation.get("tpi_coef_diag")
                if _tpi_d is not None and diag_src is not None:
                    _cand_ci = _tpi_d.get("coef_int_candidate", coef_int)
                    # Diag mirrors the actual DISPATCHED duty input (fast signal
                    # for the setpoint path, baseline EMA for the direct-valve path)
                    # so duty_candidate/duty_used stay comparable to the dispatched duty.
                    _duty_cand = compute_tpi(
                        target, diag_src, _outdoor,
                        _cand_ci, coef_ext)
                    _tpi_d["duty_previous"] = (round(self._tpi_duty_previous, 1)
                                               if self._tpi_duty_previous is not None else None)
                    _tpi_d["duty_candidate"] = round(_duty_cand, 1)
                    _tpi_d["duty_used"] = round(dispatch_duty, 1)
                self._tpi_duty_previous = dispatch_duty if diag_src is not None else (
                    self._tpi_duty_previous)

            # Display fallback: when no active heating target exists (summer, window-open,
            # away with adjusted_target=None), populate trv_setpoint for sensor display so
            # the sensor does not show Unknown after restart. Does not affect control logic,
            # TPI, learning, or boost tracking.
            if "trv_setpoint" not in recommendation:
                if recommendation.get("is_summer"):
                    # In summer mode the frost-protection value is always sent to the TRV.
                    # Use it directly so the sensor reflects the actually applied setpoint
                    # rather than a stale heating value from _last_written_setpoints.
                    recommendation["trv_setpoint"] = TEMP_FROST_PROTECTION
                else:
                    for _eid in cfg.get("climate_entities", []):
                        _last = self._last_written_setpoints.get(_eid)
                        if _last is not None:
                            recommendation["trv_setpoint"] = _last
                            break
                    if "trv_setpoint" not in recommendation:
                        for _eid in cfg.get("climate_entities", []):
                            _st = self.hass.states.get(_eid)
                            if _st is not None:
                                _t = to_internal_temperature_c(
                                    self.hass, _st.attributes.get("temperature"))
                                if _t is not None and _t > 0:
                                    recommendation["trv_setpoint"] = _t
                                    break

            # Nach trv_setpoint-Berechnung: Heizungsausfall-Erkennung
            self._check_heating_failure(recommendation)

            await self._async_observe_trv_setpoints(cfg, recommendation, weather_data)

            # Legacy learning engine outcome-scoring/observation was removed; the base target now
            # comes from the pure schedule component.
            indoor_humidity = self._read_avg_sensor(cfg.get("humidity_sensors", []))

            # Learning Support Critical Events: record window/summer/manual hold
            # transitions only (never every cycle) — pure event production,
            # no control effect. See _maybe_record_support_hold_events().
            self._maybe_record_support_hold_events(recommendation)
            self._note_window_pause(cfg, recommendation)

            # External Temperature Input: nur bei Active Control (die Methode prüft das
            # selbst) – im Beobachtungsmodus werden keine Geräte beschrieben.
            await self._async_write_external_temp(cfg, recommendation)

            # Temperature source select management (external/internal)
            # Must run after effective_summer is resolved so recommendation["is_summer"] is set.
            await self._async_manage_temp_source(cfg, recommendation)
            await self._async_sensor_outage(cfg, recommendation)
            recommendation["heating_activity"] = build_heating_activity(self, cfg, recommendation)
            self._note_learning_application(recommendation)

            if self.cycle_obsolete:
                return self._obsolete_cycle_result(weather_data, recommendation, presence)

            # ── Authoritative Live Decision Record ────────────────────
            # Baseline record is always built from coordinator-owned data, regardless of
            # whether Learning is attached.  The shadow optionally enriches with decision_id
            # and onset_delay from Learning predictions.  Neither build nor enrichment may
            # raise into the heating cycle.
            _cycle_ts = self._clock.now_utc().isoformat()
            _mode_str = "control" if self._active_control else "shadow"
            _live_dec_pre = self._build_baseline_live_decision(
                recommendation, ts=_cycle_ts, mode_str=_mode_str)
            if self._learning_shadow is not None and _live_dec_pre is not None:
                try:
                    _enriched = self._learning_shadow.enrich_live_decision_pre_dispatch(
                        _live_dec_pre, recommendation)
                    if _enriched is not None:
                        _live_dec_pre = _enriched
                except Exception:
                    pass  # baseline record remains authoritative

            # ── Dispatch ──────────────────────────────────────────────────────────
            # Actor/service failures are captured in _DispatchStats and do NOT
            # propagate as UpdateFailed — other control/diagnostic data must stay
            # available even when individual TRV service calls fail.
            duty = 0.0
            _sp_stats = _DispatchStats()   # setpoint/frost dispatch stats
            _vv_stats = _DispatchStats()   # direct valve dispatch stats
            # In summer a valve stays with the device (see _async_summer_valves).
            if self._active_control and self._released_selects and not effective_summer:
                await self._async_restore_released_selects(cfg, recommendation)
            if not effective_summer:
                self._summer_attempts.clear()
            if self._active_control and not effective_summer:
                await self._async_apply_quirks(cfg)
                await self._watchdog_hvac(cfg, recommendation)
                await self._async_calibrate_trvs(cfg, recommendation)
                self._note_control_setpoint(recommendation)
                _sp_stats = await self._apply_temperature(cfg, recommendation)
                if not self.cycle_obsolete:  # a refused obsolete command is no device failure
                    _dispatch_failure_crossed = self._update_dispatch_failure_counters(_sp_stats)
                    self._maybe_record_dispatch_failure_event(_dispatch_failure_crossed)
                # Direkte Ventilsteuerung nach Setpoint-Schreiben
                duty = recommendation.get("tpi_duty_cycle", 0.0)
                if recommendation.get("window_open"):
                    duty = 0.0
                _min_change = recommendation.get("_valve_min_change_pct", 0)
                _vv_stats = await (
                    self._async_set_valve_percent(cfg, duty, min_change_pct=_min_change)
                    if _min_change else self._async_set_valve_percent(cfg, duty))
                if _vv_stats.targets_total or self._valve_sent_duty is None:
                    self._valve_sent_duty = duty
                    self._valve_direction = 0
            elif self._active_control and effective_summer:
                await self._async_apply_quirks(cfg)
                await self._apply_frost_protection(cfg)
                _vv_stats = await self._async_summer_valves(
                    cfg, recommendation.get("current_temp")) or _vv_stats
                self._valve_sent_duty = None         # the device has moved it since
                recommendation["trv_setpoint"] = TEMP_FROST_PROTECTION
            else:
                await self._async_run_handover(cfg, recommendation)

            # An unload that started during dispatch ends the cycle here: a zone
            # being torn down records nothing and starts nothing new.
            if self._shutting_down:
                return self.data
            # So does a switch change: what was dispatched before it stays on the device,
            # nothing else is sent, and nothing is trained from a half-executed decision.
            # The follow-up cycle decides on the new switch state.
            if self.cycle_obsolete:
                return self._obsolete_cycle_result(weather_data, recommendation, presence)

            # ── Post-dispatch dispatch truth (before LiveDecisionRecord) ─────────────
            _disp_attempted = self._active_control and not effective_summer
            _combined = _sp_stats.merge(_vv_stats) if _disp_attempted else _DispatchStats()
            _disp_status = _combined.status if _disp_attempted else "not_attempted"
            _eff_sps = _sp_stats.effective_setpoints

            # Learning Support Critical Events: observe the TRV dispatch outcome
            # already decided above — pure observation, no influence on the
            # decision, the service-call payload, or any filter/throttle
            # logic. See _maybe_record_trv_dispatch_event().
            self._maybe_record_trv_dispatch_event(recommendation, _sp_stats, effective_summer)

            # ── Complete LiveDecisionRecord with dispatch truth ────────────────────
            if _live_dec_pre is not None:
                _disp_path = (
                    ("direct_valve" if recommendation.get("tpi_valve_direct") else "setpoint")
                    if _disp_attempted else "none"
                )
                _eff_min = float(min(_eff_sps)) if _eff_sps else None
                _eff_max = float(max(_eff_sps)) if _eff_sps else None
                try:
                    self._last_live_decision = dataclasses.replace(
                        _live_dec_pre,
                        dispatch_attempted=_disp_attempted,
                        dispatch_path=_disp_path,
                        dispatch_setpoint_c=(
                            float(recommendation["trv_setpoint"])
                            if recommendation.get("trv_setpoint") is not None else None),
                        dispatch_effective_setpoint_min_c=_eff_min,
                        dispatch_effective_setpoint_max_c=_eff_max,
                        dispatch_duty_pct=(float(duty) if _disp_path == "direct_valve" else None),
                        dispatch_succeeded=_disp_status == "fully_succeeded",
                        dispatch_status=_disp_status,
                        dispatch_targets_total=_combined.targets_total,
                        dispatch_targets_succeeded=_combined.targets_succeeded,
                        dispatch_targets_failed=_combined.targets_failed,
                        dispatch_failure_reasons=tuple(_combined.failure_reasons),
                        #/M3: multi-device accounting (counts only, no entity IDs),
                        # scoped to the SETPOINT dispatch path where "held" and "excluded"
                        # are defined. It is NOT merged with the direct-valve path, which
                        # iterates the same climate_entities and would double-count the
                        # same physical TRV. The aggregate targets_total/succeeded/failed
                        # above still include valve writes (unchanged); the valve path has
                        # no held/considered/excluded breakdown here.
                        dispatch_targets_held=_sp_stats.targets_held,
                        dispatch_targets_considered=_sp_stats.considered,
                        dispatch_targets_excluded=_sp_stats.targets_excluded,
                        dispatch_excluded_reasons=tuple(_sp_stats.excluded_reasons),
                        dispatch_ts=_cycle_ts if _disp_attempted else None,
                    )
                except Exception:
                    self._last_live_decision = None
            else:
                self._last_live_decision = None

            # ── Derive trace from live record ─────────────────────────────────────
            # Production coordinator always passes live_record; legacy resolver path
            # is never triggered.  When no live record, clear shadow's stale trace.
            if self._learning_shadow is not None:
                if self._last_live_decision is not None:
                    try:
                        self._learning_shadow.compute_decision_trace_safe(
                            recommendation,
                            active_control=self._active_control,
                            live_record=self._last_live_decision)
                    except Exception:
                        pass
                else:
                    self._learning_shadow.clear_last_trace()

            self._note_decision(cfg, recommendation, None if effective_summer else _sp_stats)

            # Weekly valve maintenance: decides itself whether it is due (never with Active
            # Control off). It runs in its own task after this cycle.
            await self._async_valve_maintenance(cfg, recommendation)

            recommendation["heating_failure"] = self._heating_failure_notified
            recommendation["indoor_humidity"] = indoor_humidity

            # Display cache: raw sensor average so climate.current_temperature
            # reflects the actual reading, not the EMA-smoothed control value.
            # Fallback: use TRV current_temperature when no external sensor.
            raw_temp = self._read_raw_avg_sensor(cfg.get("temp_sensors", []))
            if raw_temp is None:
                raw_temp = self._read_trv_avg_temp(cfg.get("climate_entities", []))
            if raw_temp is not None:
                self._live_temp = raw_temp
            if indoor_humidity is not None:
                self._live_humidity = indoor_humidity

            _ct = recommendation.get("current_temp")
            _et = recommendation.get("effective_target")
            _at = recommendation.get("adjusted_target")
            _ts = recommendation.get("trv_setpoint")
            _LOGGER.debug(
                "ThermoSmart '%s': cycle summary mode=%s current=%s°C"
                " target=%s°C adjusted=%s°C trv=%s°C duty=%s%% preheat=%dmin"
                " window=%s summer=%s active=%s",
                self.zone_name,
                mode,
                f"{_ct:.1f}" if _ct is not None else "n/a",
                f"{_et:.1f}" if _et is not None else "n/a",
                f"{_at:.1f}" if _at is not None else "n/a",
                f"{_ts:.1f}" if _ts is not None else "n/a",
                f"{recommendation.get('tpi_duty_cycle', 0.0):.0f}",
                recommendation.get("preheat_minutes", 0),
                recommendation.get("window_open", False),
                recommendation.get("is_summer", False),
                self._active_control,
            )

            # ── Learning: collect hvac_action for regime classifier ───────
            # Needed by both shadow and standalone ha_integration paths so that
            # the Learning regime classifier can confirm ACTIVE_HEATING without relying
            # solely on temperature slope.  "heating" wins if ANY TRV reports it.
            if _learning_mode_on:
                recommendation["_hvac_action"] = self._learning_hvac_action(cfg, recommendation)
            else:
                self._false_heating_since.clear()

            self._note_comfort_start(cfg, recommendation)
            self._note_comfort_minutes(cfg, recommendation)

            _window_airing = self._take_window_airing()

            # ── Learning passive shadow observation ───────────────────────
            # Runs AFTER the control decision is fully determined and applied.
            # Only when Learning Mode is ON — Learning OFF → no shadow observation.
            # Purely passive (diagnostics only); doubly guarded so a learning
            # failure can never become a heating failure or an UpdateFailed.
            # The heat of a valve maintenance is nothing to learn from.
            if (_learning_mode_on and self._learning_shadow is not None
                    and not self.maintenance_affects_room()):
                try:
                    _sched_time = _sched_temp = None
                    _comfort_event = self._next_comfort_event(cfg)
                    if _comfort_event is not None:
                        _sched_time = _comfort_event.astimezone(timezone.utc).isoformat()
                        _sched_temp = cfg.get("comfort_temp", 21.0)
                    # A detection without a contact that reached its maximum duration: the zone is
                    # heated again, but the window may still be open. Learning keeps treating it
                    # as open until the temperature has stopped falling.
                    _window_for_learning = bool(
                        recommendation.get("window_open") or self._slope_window_blocked)
                    self._learning_shadow.observe_safe(
                        {**recommendation, "window_open": True}
                        if self._slope_window_blocked or _window_airing else recommendation,
                        weather=weather_data,
                        schedule_comfort_time_utc=_sched_time,
                        schedule_comfort_temperature_c=_sched_temp,
                        heating_failure=self._heating_failure_since is not None)
                    _observed = dict(
                        target=recommendation.get("effective_target"),
                        room=recommendation.get("current_temp"),
                        fast=recommendation.get("fast_room_temp"),
                        outdoor=_outdoor_learning,
                        anticipation_c=recommendation.get("tpi_anticipation_c") or 0.0)
                    # Anything that breaks the link between demand and temperature.
                    _disturbed = bool(
                        _window_for_learning or effective_summer
                        # Confirmed only: at the start of a recovery the room still
                        # cools for a while, which already raises a suspicion.
                        or self._heating_failure_pauses_learning
                        or not recommendation.get("room_reference_available")
                        or self._room_reference_unusable(recommendation)
                        or recommendation.get("room_signal_discontinuity")
                        or _vv_stats.targets_failed)
                    self._learning_shadow.observe_preheat_timing_safe(
                        target=_observed["target"], room=_observed["fast"],
                        preheating=bool(recommendation.get("preheat_active")),
                        status=recommendation.get("preheat_status"),
                        planned_min=recommendation.get("preheat_minutes"),
                        disturbed=bool(_disturbed or _window_airing
                                       or recommendation.get("override_active")))
                    # Within the open delay control goes on, and it uses the rise of the room that
                    # these models follow: they learn nothing, but keep following it.
                    if self._all_trvs_valve_controlled(cfg):
                        self._learning_shadow.observe_valve_tpi_safe(
                            **_observed, disturbed=_disturbed, airing=_window_airing,
                            duty=(recommendation.get("tpi_duty_cycle") or 0.0) / 100.0,
                            hold_used=recommendation.get("tpi_coef_ext") or 0.0)
                    elif _trvs := self._setpoint_trvs(cfg):
                        self._learning_shadow.observe_setpoint_tpi_safe(
                            **_observed,
                            # A TRV that did not get its setpoint is not what the model judges.
                            disturbed=bool(_disturbed or _sp_stats.targets_failed
                                           or _sp_stats.targets_excluded),
                            airing=_window_airing,
                            setpoint=recommendation.get("trv_setpoint"),
                            offset_c=recommendation.get("tpi_setpoint_offset_c") or 0.0,
                            adaptive=bool(recommendation.get("tpi_setpoint_adaptive")),
                            recovering=self._adaptive_setpoint.recovering,
                            duty=(recommendation.get("tpi_duty_cycle") or 0.0) / 100.0,
                            fine_steps=self._adaptive_setpoint_grid(_trvs) is not None,
                            commands=sum(e in _sp_stats.effective_setpoints_by_entity
                                         for e in _trvs) / len(_trvs),
                            devices=self._trv_kinds(cfg))
                except Exception:  # never let Learning affect the heating path
                    pass

            # ── Learning periodic persistence ─────────────────────────────
            # Reachable every coordinator cycle regardless of the learning-mode
            # toggle above, so state left dirty from an earlier cycle still gets
            # flushed even if learning is disabled mid-session. async_save_if_due()
            # is internally debounced (30s, hourly safety net via
            # PersistenceOrchestrator) — a no-op on most cycles, never a second
            # parallel save mechanism. Awaited (not fire-and-forget); HA never runs
            # two _async_update_data cycles for the same coordinator concurrently,
            # so there is no save race. A save failure must never affect heating.
            if self._learning_shadow is not None:
                try:
                    await self._learning_shadow.async_save_if_due()
                except Exception:
                    pass

            return {
                "weather": weather_data,
                "zone": recommendation,
                "active_control": self._active_control,
                "presence": presence,
            }
        except Exception as err:
            raise UpdateFailed(f"ThermoSmart '{self.zone_name}': {err}") from err
        finally:
            self._finish_cycle()

    def _valve_min_change(self, duty: float) -> int:
        """Smallest change of the opening worth a command in this cycle (% points)."""
        sent = self._valve_sent_duty
        direction = 0 if sent is None else (duty > sent) - (duty < sent)
        confirmed = direction != 0 and direction == self._valve_direction
        self._valve_direction = direction
        return TPI_VALVE_MIN_CHANGE_PCT if confirmed else TPI_VALVE_UNCONFIRMED_CHANGE_PCT

    def _all_trvs_valve_controlled(self, cfg: dict) -> bool:
        trvs = [e for e in cfg.get("climate_entities", []) if e]
        return bool(trvs) and all(self._direct_valve(e) for e in trvs)

    def _setpoint_trvs(self, cfg: dict) -> list[str]:
        return [e for e in cfg.get("climate_entities", []) if e and not self._direct_valve(e)]

    def _trv_kinds(self, cfg: dict) -> list[str]:
        return [f"{e}:{self._direct_valve(e)}" for e in cfg.get("climate_entities", []) if e]

    def _adaptive_setpoint_grid(self, trvs: list[str]) -> float | None:
        """Smallest setpoint change worth a command, or None: too coarse for small corrections."""
        steps = [AdaptiveSetpoint.GRID_K]
        for entity_id in trvs:
            state = self.hass.states.get(entity_id)
            if state is not None:
                steps.append(finite_float(state.attributes.get("target_temp_step")) or 0.0)
        return max(steps) if max(steps) <= AdaptiveSetpoint.MAX_GRID_K else None

    def _effective_outdoor(self, measured: float | None) -> tuple[float, float | None]:
        """Outdoor temperature for (control, learning).

        Without one the demand would lack everything the room needs at its target. A gap is
        bridged with the last value, then with a mild winter day. A zone that never gets one
        learns what it needs relative to that day."""
        now = self._clock.now_utc()
        if measured is not None:
            self._outdoor_last = (now, measured)
            return measured, measured
        if self._outdoor_last is not None:
            since = (now - self._outdoor_last[0]).total_seconds()
            if since <= OUTDOOR_BRIDGE_S:
                return self._outdoor_last[1], None
            if since <= OUTDOOR_MISSING_S:
                return OUTDOOR_NOMINAL_C, None
        return OUTDOOR_NOMINAL_C, OUTDOOR_NOMINAL_C

    def _obsolete_cycle_result(self, weather_data: dict, recommendation: dict, presence) -> dict:
        """Result of a cycle whose decision became obsolete: display data only."""
        recommendation["heating_failure"] = self._heating_failure_notified
        recommendation["learning_effective"] = self._learning_effective()
        recommendation["cycle_obsolete"] = True
        if self._learning_shadow is not None:
            self._learning_shadow.clear_last_trace()
        return {
            "weather": weather_data,
            "zone": recommendation,
            "active_control": self._active_control,
            "presence": presence,
        }

    # ── Präsenz ──────────────────────────────────────────────────────

    def _is_person_home(self, person_state: str, zone_entity: str) -> bool:
        if not zone_entity or zone_entity in ("zone.home", "home"):
            return person_state == "home"

        zone_slug = zone_entity.replace("zone.", "").lower()
        if person_state.lower() == zone_slug:
            return True

        zone_state = self.hass.states.get(zone_entity)
        if zone_state:
            friendly = zone_state.attributes.get("friendly_name", "")
            if person_state.lower() == friendly.lower():
                return True

        return False

    def _get_presence_state(self) -> dict:
        cfg = self.zone_cfg
        home_zone = cfg.get(CONF_HOME_ZONE, "zone.home") or "zone.home"
        persons_home, persons_away, persons_unknown = [], [], []

        for person in cfg.get(CONF_PRESENCE_PERSONS, []):
            state = self.hass.states.get(person)
            if state is None or state.state in ("unknown", "unavailable"):
                persons_unknown.append(person)          # no usable state: neither home nor confirmed away
            elif self._is_person_home(state.state, home_zone):
                persons_home.append(person)
            else:
                persons_away.append(person)

        vacation = False
        # CONF_VACATION_BOOLEAN: planned per-zone vacation boolean input —
        # implemented here (reads state) but NOT exposed in config_flow UI.
        vacation_entity = cfg.get(CONF_VACATION_BOOLEAN, "")
        if vacation_entity:
            vs = self.hass.states.get(vacation_entity)
            if vs and vs.state == "on":
                vacation = True

        # Someone home -> present. Everybody known and away -> absent. Nobody home but at least one person
        # without a usable state -> undetermined (that person may be home).
        if not cfg.get(CONF_PRESENCE_PERSONS) or persons_home or not persons_unknown:
            self._presence_unknown_since = None
            self._cancel_presence_unknown_timer()
            all_away = self._resolve_presence_all_away(
                len(persons_home) == 0 and bool(cfg.get(CONF_PRESENCE_PERSONS)))
            reliability = "known"
        else:
            all_away = self._presence_without_usable_state()
            reliability = "retained" if self._presence_all_away_confirmed is not None else "unknown"

        return {
            "persons_home": persons_home,
            "all_away": all_away,
            "presence_reliability": reliability,
            "vacation": vacation,
        }

    def _effective_mode(self, presence: dict) -> str:
        if presence["vacation"]:
            return HEATING_MODE_VACATION
        if self._mode != HEATING_MODE_AUTO:
            return self._mode
        if presence["all_away"]:
            return HEATING_MODE_AWAY
        return HEATING_MODE_AUTO

    def _control_reason(self, recommendation: dict) -> str:
        """Determine the primary reason that governs the current heating target.

        Priority order ensures only one unambiguous reason is recorded:
          1. window_open    – heating suppressed due to open window
          2. manual_override – user set an explicit target temperature
          3. vacation       – vacation/frost-protection mode active
          4. summer_mode    – season-based heating suppression active
          5. presence       – away mode triggered by absence of all occupants
          6. schedule       – default: auto mode driven by time schedule
        Note: frost_protection is not a separate state; it is covered by summer_mode.
        Note: explicit eco/night/comfort mode selections are covered by schedule
              (they are schedule-like user preferences, not presence or override events).
        """
        if recommendation.get("window_open"):
            return "window_open"
        if recommendation.get("override_active"):
            return "manual_override"
        if recommendation.get("mode") == HEATING_MODE_VACATION:
            return "vacation"
        if recommendation.get("is_summer"):
            return "summer_mode"
        if recommendation.get("mode") == HEATING_MODE_AWAY:
            return "presence"
        return "schedule"

    def _schedule_period(self, recommendation: dict, cfg: dict) -> str | None:
        """Determine the active schedule period for observation context.

        Returns one of: "comfort", "night", "eco", "away", or None
        (vacation and summer_mode are captured by their own boolean fields).
        """
        mode = recommendation.get("mode", HEATING_MODE_AUTO)
        if recommendation.get("is_summer") or mode == HEATING_MODE_VACATION:
            return None
        if mode in (HEATING_MODE_COMFORT, HEATING_MODE_NIGHT, HEATING_MODE_ECO, HEATING_MODE_AWAY):
            return mode
        # AUTO mode: derive from the active schedule slot
        if not cfg.get(CONF_SCHEDULE_ENABLED, True):
            return "comfort"
        raw = self._current_schedule_period()
        return raw.split("_", 1)[1] if "_" in raw else "comfort"

    def _record_support_hold_event(self, event_type, severity, *, reason: str,
                                    summary: str, details: dict) -> None:
        """Build and hand off ONE Support Critical Event for a hold/release
        transition. Memory-only: record_support_critical_event_safe() never
        performs storage I/O, never awaits, never triggers a save directly —
        persistence happens later via the existing periodic save cycle.
        Never raises; a missing shadow or any internal failure is silently
        skipped (event production must never affect the control cycle).
        """
        if self._learning_shadow is None:
            return
        try:
            from .learning.support_event_schemas import SupportCriticalEvent
            from .learning.storage.support_event_serialization import SUPPORT_EVENT_SCHEMA_VERSION
            now = self._clock.now_utc()
            event_id = f"hold_{event_type.value}_{int(now.timestamp() * 1000)}"
            event = SupportCriticalEvent(
                schema_version=SUPPORT_EVENT_SCHEMA_VERSION, event_id=event_id,
                event_type=event_type, ts=now, severity=severity,
                reason=reason, summary=summary, details=details,
            )
            self._learning_shadow.record_support_critical_event_safe(event)
        except Exception:
            pass  # event production is best-effort; must never affect the control cycle

    def _maybe_record_support_hold_events(self, recommendation: dict) -> None:
        """Record Support Critical Events for window/summer/manual hold
        TRANSITIONS only — never every cycle. Compares this cycle's
        window_open/is_summer/override_active flags (already computed in
        ``recommendation``) against the previous cycle's own dedupe state;
        emits a landmark only when a flag actually flips. Pure event
        production: reads recommendation, never mutates it, never touches
        control state (setpoints, TPI, boost, preheat, TRV commands). Never
        raises — see _record_support_hold_event()'s own guard.
        """
        if self._learning_shadow is None:
            return
        try:
            from .learning.support_event_schemas import SupportEventSeverity, SupportEventType

            window_open = bool(recommendation.get("window_open", False))
            if window_open and not self._support_event_window_hold_active:
                self._record_support_hold_event(
                    SupportEventType.WINDOW_OPEN_HOLD, SupportEventSeverity.INFO,
                    reason="window_open",
                    summary="Heating held due to an open window",
                    details={"source": "window", "heating_allowed": False},
                )
            elif not window_open and self._support_event_window_hold_active:
                self._record_support_hold_event(
                    SupportEventType.WINDOW_CLOSED_RELEASE, SupportEventSeverity.INFO,
                    reason="window_closed",
                    summary="Window hold released",
                    details={"source": "window", "heating_allowed": True},
                )
            self._support_event_window_hold_active = window_open

            # No dedicated "summer mode release" event type exists in the
            # schema (unlike the window open/closed pair) — reusing
            # SUMMER_MODE_HOLD for both start and end, disambiguated by
            # reason + current_active, was preferred over adding a new event
            # type for a single asymmetric case (see report).
            summer_active = bool(recommendation.get("is_summer", False))
            if summer_active and not self._support_event_summer_hold_active:
                self._record_support_hold_event(
                    SupportEventType.SUMMER_MODE_HOLD, SupportEventSeverity.INFO,
                    reason="summer_mode_active",
                    summary="Heating held due to summer mode",
                    details={"mode": "summer", "previous_active": False, "current_active": True},
                )
            elif not summer_active and self._support_event_summer_hold_active:
                self._record_support_hold_event(
                    SupportEventType.SUMMER_MODE_HOLD, SupportEventSeverity.INFO,
                    reason="summer_mode_ended",
                    summary="Summer mode hold ended",
                    details={"mode": "summer", "previous_active": True, "current_active": False},
                )
            self._support_event_summer_hold_active = summer_active

            manual_active = bool(recommendation.get("override_active", False))
            if manual_active and not self._support_event_manual_override_active:
                self._record_support_hold_event(
                    SupportEventType.MANUAL_OVERRIDE_START, SupportEventSeverity.INFO,
                    reason="manual_override_start",
                    summary="Manual override started",
                    details={"source": "manual_override"},
                )
            elif not manual_active and self._support_event_manual_override_active:
                self._record_support_hold_event(
                    SupportEventType.MANUAL_OVERRIDE_END, SupportEventSeverity.INFO,
                    reason="manual_override_end",
                    summary="Manual override ended",
                    details={"source": "manual_override"},
                )
            self._support_event_manual_override_active = manual_active
        except Exception:
            pass  # event production is best-effort; must never affect the control cycle

    def _maybe_record_recommendation_only_event(self) -> None:
        """Record ONE learning_recommendation_only landmark on the transition
        into observation-only mode (active_control off) — not every cycle.
        Mirrors the hold-transition dedupe pattern from Increment 2.

        Waits until the Active Control switch has restored its state: before
        that, "off" is only the start-up default, not the user's setting.
        """
        if not self._active_control_initialized:
            return
        if self._support_event_recommendation_only_active:
            return
        self._support_event_recommendation_only_active = True
        from .learning.support_event_schemas import SupportEventSeverity, SupportEventType
        self._record_support_hold_event(
            SupportEventType.LEARNING_RECOMMENDATION_ONLY, SupportEventSeverity.INFO,
            reason="learning_recommendation_only",
            summary="Zone is in observation/recommendation mode (active control off)",
            details={"active_control": False},
        )

    def _maybe_record_trv_dispatch_event(
        self, recommendation: dict, sp_stats: _DispatchStats, effective_summer: bool,
    ) -> None:
        """Record ONE Support Critical Event observing the TRV setpoint
        dispatch OUTCOME already decided this cycle — pure observation, never
        influences the dispatch decision, the service-call payload, or any
        filter/throttle/setpoint logic. ``sp_stats`` is read-only here (the
        same ``_DispatchStats`` already computed by ``_apply_temperature()``,
        privacy-safe by construction — see trv_control.py).

        Deduped via a small in-memory "last signature" cache
        (event_type + reason + rounded requested setpoint) so an unchanged
        situation (e.g. a zone sitting at target for hours) records at most
        one event per genuinely new situation, never one per cycle — same
        intent as the foundation's time-window dedupe helper, but a cheaper same-cycle-chain
        check since this fires far more often (every control cycle) than the
        storage/setup landmarks that helper was built for.

        Only maps to a specific block reason when the EXISTING logic already
        makes that reason determinable at this zone level (same-setpoint
        match against ``_last_written_setpoints``, TRV unavailability via
        ``_trv_offline`` — both already-tracked coordinator state, read-only
        here). Falls back to the generic ``trv_command_blocked`` rather than
        guessing a more specific reason the current code cannot actually
        distinguish (e.g. "min interval" — no such gate exists in this
        codebase; not fabricated here, see the accompanying report).
        """
        if self._learning_shadow is None:
            return
        try:
            if not self._active_control:
                self._maybe_record_recommendation_only_event()
                return
            self._support_event_recommendation_only_active = False
            if effective_summer:
                return  # covered by the existing summer_mode_hold event (Increment 2)

            from .learning.support_event_schemas import SupportEventSeverity, SupportEventType

            requested = recommendation.get("trv_setpoint", recommendation.get("adjusted_target"))
            requested_rounded = round(float(requested), 1) if isinstance(requested, (int, float)) else None

            if sp_stats.effective_setpoints:
                event_type = SupportEventType.TRV_COMMAND_SENT
                severity = SupportEventSeverity.INFO
                reason = "trv_command_sent"
                summary = "TRV setpoint command sent"
                details: dict = {}
                if requested_rounded is not None:
                    details["requested_setpoint"] = requested_rounded
                if self._support_event_last_sent_setpoint is not None:
                    details["previous_setpoint"] = self._support_event_last_sent_setpoint
            elif self._trv_offline:
                event_type = SupportEventType.TRV_UNAVAILABLE
                severity = SupportEventSeverity.WARNING
                reason = "trv_unavailable"
                summary = "TRV setpoint command blocked: TRV unavailable"
                details = {"active_control": True}
            elif requested_rounded is not None and any(
                abs(v - requested_rounded) < 0.5 for v in self._last_written_setpoints.values()
            ):
                event_type = SupportEventType.SAME_SETPOINT_BLOCK
                severity = SupportEventSeverity.INFO
                reason = "same_setpoint_block"
                summary = "TRV setpoint command blocked: already at target"
                details = {"requested_setpoint": requested_rounded}
            elif sp_stats.status == "already_satisfied":
                # L1: introduced "already_satisfied" — every considered device
                # already holds the requested setpoint within tolerance. Semantically
                # this IS "already at target", so it maps to the existing
                # SAME_SETPOINT_BLOCK event even when no prior write by us matched (the
                # previous code reached this state only via the _last_written_setpoints
                # match above; a held-without-prior-write cycle used to fall through to
                # the misleading "not_attempted" event — now reported accurately).
                event_type = SupportEventType.SAME_SETPOINT_BLOCK
                severity = SupportEventSeverity.INFO
                reason = "same_setpoint_block"
                summary = "TRV setpoint command blocked: already at target"
                details = {"requested_setpoint": requested_rounded,
                           "devices_held": sp_stats.targets_held}
            elif sp_stats.status == "not_attempted":
                event_type = SupportEventType.TRV_COMMAND_BLOCKED
                severity = SupportEventSeverity.INFO
                reason = "not_attempted"
                summary = "TRV setpoint command not attempted"
                details = {"active_control": True}
            else:
                return  # failed/partially-succeeded dispatch: out of scope for this step

            signature = (event_type.value, reason, requested_rounded)
            if signature == self._support_event_last_trv_signature:
                return
            self._support_event_last_trv_signature = signature
            if event_type is SupportEventType.TRV_COMMAND_SENT and requested_rounded is not None:
                self._support_event_last_sent_setpoint = requested_rounded

            self._record_support_hold_event(
                event_type, severity, reason=reason, summary=summary, details=details,
            )
        except Exception:
            pass  # event production is best-effort; must never affect the control cycle

    def _update_dispatch_failure_counters(self, stats: _DispatchStats) -> bool:
        """Update per-entity consecutive setpoint-dispatch-failure counters
        from this cycle's ``_apply_temperature()`` stats (Device Compatibility
        ``_maybe_record_trv_dispatch_event()`` above deliberately left
        failed/partially-succeeded dispatch "out of scope"; this covers that
        gap without touching that method's existing behavior).

        A successful dispatch always resets that entity's counter to 0 —
        processed after failures so success wins even in the rare same-cycle
        edge case where an entity appears in both (e.g. two dispatch paths
        writing the same climate entity in one cycle).

        Returns True the cycle any entity's counter reaches exactly
        ``DISPATCH_FAILURE_SUPPORT_EVENT_THRESHOLD`` — a one-time crossing
        signal, not "still above threshold", so a persistent failure streak
        fires the caller's event once, not once per cycle.
        """
        crossed = False
        for eid in stats.failed_entity_ids:
            n = self._dispatch_consecutive_failures.get(eid, 0) + 1
            self._dispatch_consecutive_failures[eid] = n
            if n == DISPATCH_FAILURE_SUPPORT_EVENT_THRESHOLD:
                crossed = True
        for eid in stats.effective_setpoints_by_entity:
            self._dispatch_consecutive_failures[eid] = 0
        return crossed

    def _maybe_record_dispatch_failure_event(self, crossed: bool) -> None:
        """Fire ONE Support Critical Event the cycle a TRV's consecutive
        setpoint-dispatch failures first reach
        ``DISPATCH_FAILURE_SUPPORT_EVENT_THRESHOLD`` (see
        ``_update_dispatch_failure_counters()``). No entity id in the event
        (schema forbids it, see support_event_schemas.py) — this is a
        zone-level "a TRV command is persistently failing" signal, not a
        per-device diagnosis. Fires again only after that entity recovers
        (a success resets its counter to 0) and then fails
        ``DISPATCH_FAILURE_SUPPORT_EVENT_THRESHOLD`` times again — never once
        per cycle while a streak continues, never a command flood.
        """
        if not crossed or self._learning_shadow is None:
            return
        try:
            from .learning.support_event_schemas import SupportEventSeverity, SupportEventType
            self._record_support_hold_event(
                SupportEventType.TRV_COMMAND_FAILED, SupportEventSeverity.WARNING,
                reason="repeated_dispatch_failure",
                summary="TRV setpoint command failed repeatedly",
                details={"consecutive_failures": DISPATCH_FAILURE_SUPPORT_EVENT_THRESHOLD},
            )
        except Exception:
            pass  # event production is best-effort; must never affect the control cycle

    def _maybe_record_room_sensor_events(
        self, cfg: dict, primary_room_temp: float | None, resolved_current_temp: float | None,
    ) -> None:
        """Record Support Critical Events observing the room-temperature
        sensor / TRV-temperature fallback outcome already decided this cycle
        by the EXISTING read order (``_read_avg_sensor()`` then, only if
        that returned None, ``_read_trv_avg_temp()``) — pure observation,
        never influences sensor selection or the fallback itself.

        ``primary_room_temp`` is the room sensor's OWN reading (None when
        unavailable/unknown/non-numeric for every configured sensor —
        ``_read_avg_sensor()`` does not distinguish those sub-cases, so
        neither does this method; a ``temperature_invalid`` event is
        deliberately NOT produced in this step since no such distinct state
        exists anywhere in the current code — see the accompanying report).
        ``resolved_current_temp`` is the value actually used this cycle
        (room sensor value, or the TRV fallback, or still None if both
        failed).

        A zone with no ``temp_sensors`` configured at all is not "sensor
        unavailable" — it deliberately relies on the TRV fallback by design
        (see ``_read_trv_avg_temp()``'s own docstring) — no event is
        produced for that case, only for a genuine unavailable/restored
        TRANSITION on an actually-configured room sensor.

        sensor_unavailable/sensor_restored follow the SAME boolean-
        transition-flag pattern as the other hold/boost events. fallback_used
        uses a small (event_type, fallback_type, reason) signature cache so
        a room sensor staying unavailable for many cycles records the
        fallback once per episode, not once per cycle; the cache resets when
        the room sensor is available again, so a LATER new unavailable
        episode is still visible.
        """
        if self._learning_shadow is None:
            return
        try:
            if not cfg.get("temp_sensors"):
                return  # role not in use for this zone by design — nothing to observe

            from .learning.support_event_schemas import SupportEventSeverity, SupportEventType

            primary_available = primary_room_temp is not None

            if not primary_available and self._support_event_room_sensor_available:
                self._support_event_room_sensor_available = False
                self._record_support_hold_event(
                    SupportEventType.SENSOR_UNAVAILABLE, SupportEventSeverity.WARNING,
                    reason="room_sensor_unavailable",
                    summary="Room temperature sensor unavailable",
                    details={"sensor_role": "room_temperature", "state": "unavailable"},
                )
            elif primary_available and not self._support_event_room_sensor_available:
                self._support_event_room_sensor_available = True
                self._support_event_last_fallback_signature = None
                self._record_support_hold_event(
                    SupportEventType.SENSOR_RESTORED, SupportEventSeverity.INFO,
                    reason="room_sensor_restored",
                    summary="Room temperature sensor restored",
                    details={"sensor_role": "room_temperature"},
                )

            if not primary_available and resolved_current_temp is not None:
                signature = ("fallback_used", "trv_temperature", "room_sensor_unavailable")
                if signature != self._support_event_last_fallback_signature:
                    self._support_event_last_fallback_signature = signature
                    self._record_support_hold_event(
                        SupportEventType.FALLBACK_USED, SupportEventSeverity.INFO,
                        reason="room_sensor_unavailable",
                        summary="Using TRV temperature as fallback",
                        details={"fallback_type": "trv_temperature", "reason": "room_sensor_unavailable"},
                    )
        except Exception:
            pass  # event production is best-effort; must never affect the control cycle

    # ── Berechnung ───────────────────────────────────────────────────

    async def _compute_recommendation(self, cfg: dict, weather_data: dict, mode: str) -> dict:
        _learning_mode_on = self._learning_effective(cfg)
        # Dual room-temperature signal:
        #   ema  — EMA-smoothed; preserves the historical ``current_temp`` used for
        #          slope/trend/learning (identical to the prior
        #          _read_avg_sensor(..., is_temperature=True) result).
        #   fast — validated (plausible, non-spike) but UNsmoothed; used for
        #          time-critical heating-demand, overshoot prevention and
        #          external-temperature synchronization. Removes the ~EMA lag
        #          (NOISE_FILTER_EMA_ALPHA) that formerly delayed boost reduction.
        # _read_room_temps advances the temperature EMA exactly once per cycle.
        _primary_ema, _primary_fast = self._read_room_temps(cfg.get("temp_sensors", []))
        _primary_room_temp = _primary_ema
        current_temp = _primary_ema
        fast_temp = _primary_fast
        if current_temp is None:
            _trv_fallback = self._read_trv_avg_temp(cfg.get("climate_entities", []))
            current_temp = _trv_fallback
            if fast_temp is None:
                # No external sensor available: the TRV current_temperature fallback
                # is already an unsmoothed reading, so it also serves as the fast signal.
                fast_temp = _trv_fallback
        # Learning Support Critical Events: observe the room-sensor/fallback
        # outcome already decided above — pure observation, no influence on
        # sensor selection or the fallback itself. See
        # _maybe_record_room_sensor_events().
        self._maybe_record_room_sensor_events(cfg, _primary_room_temp, current_temp)

        now = self._clock.now_utc()
        _src = "room" if _primary_room_temp is not None else "trv"
        if current_temp is not None and _src != self._indoor_temp_src:
            if self._indoor_temp_src is not None:
                # Room sensor <-> thermostat fallback: restart the slope (and 1h EMA) from the new
                # source so the step is never read as a temperature drop (slope window detection).
                self._indoor_temp_prev = None
                self._indoor_temp_slope = 0.0
                self._slope_win_ref = None
                self._ema_1h = None
            self._indoor_temp_src = _src
        _room_discontinuity = self._sensor_reseeded or self._room_sources_changed
        if self._sensor_reseeded:
            # A sensor baseline was re-seeded: the jump is a sensor correction, not a
            # real temperature trend, so restart slope and 1h-EMA from the new value.
            self._sensor_reseeded = False
            self._indoor_temp_prev = None
            self._slope_win_ref = None
            self._ema_1h = None
        if current_temp is not None:
            if self._indoor_temp_prev is not None:
                prev_time, prev_temp = self._indoor_temp_prev
                elapsed_min = (now - prev_time).total_seconds() / 60
                if 1.0 <= elapsed_min <= 30.0:
                    self._indoor_temp_slope = round((current_temp - prev_temp) / elapsed_min, 4)
            self._indoor_temp_prev = (now, current_temp)
            if self._ema_1h is None:
                self._ema_1h = current_temp
            else:
                self._ema_1h = round(
                    EMA_1H_ALPHA * current_temp + (1 - EMA_1H_ALPHA) * self._ema_1h, 2
                )

        if self.maintenance_affects_room():
            # The reading cools down after the heat of the run: no slope, no open window.
            self._slope_win_ref = None
        window_open = self._check_window_open(
            cfg, current_temp=current_temp if _primary_room_temp is None else self._room_window_temp)

        comfort_temp = cfg.get("comfort_temp", 21.0)
        night_temp_cfg = cfg.get("night_temp", TEMP_NIGHT)
        base_target = self._resolve_base_target(mode, cfg)

        # The outdoor-temperature-dependent offset to the desired ROOM TARGET is
        # removed. Outdoor temperature still drives heating EFFORT (the TPI outdoor
        # term) and preheat duration, but it no longer silently redefines the user's
        # intended room target. weather_offset is held at 0.0 so the diagnostic
        # attribute and the weather_offset sensor stay compatible (reporting zero).
        # Forecast-based suppression (below) is a separate behaviour and is unchanged.
        weather_offset = 0.0

        # ── Preheat duration: Learning is the sole adaptive source ────────────
        # The legacy learning engine is NEVER read for preheat; its frozen store is historical.
        # When Learning has no evidence, or Learning Mode is OFF, the deterministic
        # baseline is used. Learning OFF → no adaptive preheat, no onset delay.
        # Onset delay is separate from HeatRate learning (never folded in).
        from .learning.runtime.ha_integration import LearningShadowController
        if _learning_mode_on and self._learning_shadow is not None:
            preheat_minutes, preheat_status = self._learning_shadow.read_preheat_minutes_safe(
                current_temp, comfort_temp,
                outdoor_temp=weather_data.get("temperature") if weather_data else None,
                # Current outdoor source + HA state timestamp from THIS cycle's
                # weather_data (never the previous snapshot) — provenance for the
                # conditioned-Preheat liveness gate; selection/control are unchanged.
                outdoor_source=weather_data.get("temperature_source") if weather_data else None,
                outdoor_last_updated=(
                    weather_data.get("temperature_last_updated") if weather_data else None),
            )
            _onset_delay_min, _onset_delay_status = self._learning_shadow.read_onset_delay_safe()
        else:
            # No shadow: deterministic baseline (1.5 °C/h prior; onset prior 5 min).
            preheat_minutes, preheat_status = (
                LearningShadowController.compute_deterministic_preheat_baseline(
                    current_temp, comfort_temp
                )
            )
            _onset_delay_min = LearningShadowController._ONSET_DELAY_PRIOR_MIN
            _onset_delay_status = "cold_start_prior"

        preheat_active = False
        preheat_latched = False
        _preheat_event_id: str | None = None
        if mode == HEATING_MODE_AUTO and base_target < comfort_temp:
            # Lifecycle: START when the (re)calculated heat-up time reaches the time
            # left to the upcoming comfort event; once started HOLD the comfort target
            # until that same event is reached or the context legitimately ends. The
            # recalculated duration shrinks as the room warms and must not end a started
            # preheat. Holding the target is NOT max heating: TPI keeps regulating to it.
            # Cancel (latch cleared): mode no longer AUTO, event reached/replaced/vanished
            # (schedule edit, disabled, other event), comfort target changed, night target
            # raised to/above comfort. Suspended (latch kept): window open, manual override,
            # frost/summer — those are applied downstream and have priority over the target.
            mins_until_comfort = self._minutes_until_next_comfort(cfg)
            _ev = self._next_comfort_event(cfg)
            _preheat_event_id = _ev.astimezone(timezone.utc).isoformat() if _ev is not None else None
            # Would the deterministic rule start (or have started) this preheat too?
            _det_minutes, _ = LearningShadowController.compute_deterministic_preheat_baseline(
                current_temp, comfort_temp)
            _det_start = (mins_until_comfort is not None and _det_minutes > 0
                          and 0 < mins_until_comfort <= _det_minutes)
            if self._preheat_latch is not None and self._preheat_latch_learned:
                if _det_start:
                    self._preheat_latch_learned = False   # now justified without Learning
                elif not _learning_mode_on:
                    # Only a learned duration started it and Learning no longer applies.
                    self._preheat_latch = None
                    self._preheat_latch_learned = False
            _latch = self._preheat_latch
            if (mins_until_comfort is not None and preheat_minutes > 0
                    and 0 < mins_until_comfort <= preheat_minutes):
                base_target = comfort_temp
                preheat_active = True
                if _preheat_event_id is not None:
                    _new_latch = (_preheat_event_id, float(comfort_temp))
                    if _latch != _new_latch:
                        self._preheat_latch_learned = not _det_start
                    self._preheat_latch = _new_latch
            elif (_latch is not None and _preheat_event_id is not None
                    and _latch == (_preheat_event_id, float(comfort_temp))
                    and mins_until_comfort is not None and mins_until_comfort > 0):
                base_target = comfort_temp
                preheat_active = True
                preheat_latched = True
            else:
                self._preheat_latch = None
                self._preheat_latch_learned = False
            if preheat_active:
                _LOGGER.debug(
                    "ThermoSmart '%s': Preheat%s – %d min until comfort period, %.1f min heat-up time [%s]",
                    self.zone_name, " (held)" if preheat_latched else "",
                    mins_until_comfort, preheat_minutes, preheat_status,
                )
        else:
            self._preheat_latch = None
            self._preheat_latch_learned = False

        if self._override is not None and self._override_schedule_period is not None:
            current_period = self._current_schedule_period()
            if current_period != self._override_schedule_period:
                _LOGGER.info(
                    "ThermoSmart '%s': Manual override expired (slot %s → %s)",
                    self.zone_name, self._override_schedule_period, current_period,
                )
                self._override = None
                self._override_schedule_period = None

        # Presence-aware override clearing: when presence detection switches to
        # all-away (AUTO mode only), a manual override must not block the away
        # temperature from taking effect.
        # VACATION mode has higher priority (set via set_vacation_override) and is
        # never reached as HEATING_MODE_AWAY here.
        # Non-AUTO modes (_mode != HEATING_MODE_AUTO) return their own mode via
        # _effective_mode(), never HEATING_MODE_AWAY, so this block is inert.
        if mode == HEATING_MODE_AWAY and self._override is not None:
            _LOGGER.info(
                "ThermoSmart '%s': Manual override cleared – all persons away",
                self.zone_name,
            )
            self._override = None
            self._override_schedule_period = None

        override = self.get_override()

        biased_suppression = 1.0
        # Learning forecast state – defaults represent "no evidence" (not "full trust")
        learning_forecast_trust = 0.0
        learning_forecast_bias_c = 0.0
        learning_forecast_trust_status = "not_available"
        learning_forecast_used = False

        # ── Effective target (internal) ────────────────────────────────────────
        # Incorporates weather offset + forecast suppression.
        # Used for TPI calculation and TRV setpoint – NOT shown to the user.
        #
        # ── Adjusted target (display) ──────────────────────────────────────────
        # Always the configured schedule / mode temperature, or the manual override.
        # This is what the climate entity and all UI elements show – no hidden offsets.

        if override is not None and not window_open:
            # Manual override: user set an explicit temp → show AND use it as-is
            effective_target = override
            adjusted_target = override
            override_active = True
        elif not window_open:
            # Weather_offset is always 0.0 (the room-target offset was removed),
            # so raw_target is the configured/scheduled base target. The former
            # negative-weather-offset guard — which existed only to stop that offset
            # from pulling the target below comfort and stalling heating, and which
            # itself caused warm-weather target oscillation and reset the boost-hold —
            # is now obsolete and removed. raw_target may still be adjusted below by the
            # separate forecast-bias / suppression path in the night/transition window.
            raw_target = round(base_target + weather_offset, 1)
            if mode == HEATING_MODE_AUTO:
                if preheat_active:
                    # Pre-heat window: always heat to full comfort target
                    biased_suppression = 1.0
                    effective_target = raw_target
                elif base_target >= comfort_temp:
                    # Active comfort window: always heat to configured comfort temperature.
                    # Forecast may influence WHEN we pre-heat, but not the comfort target itself.
                    biased_suppression = 1.0
                    effective_target = raw_target
                    _LOGGER.debug(
                        "ThermoSmart '%s': comfort period – forecast reduction disabled "
                        "(target: %.1f°C)",
                        self.zone_name, raw_target,
                    )
                else:
                    # Night/transition window: forecast suppression applies
                    raw_suppression = self.weather_engine.compute_forecast_suppression(
                        weather_data, raw_target, night_temp_cfg
                    )
                    # Learning: read FORECAST_TRUST and FORECAST_BIAS separately via Read Gate.
                    # Trust gates suppression strength; Bias corrects the °C target independently.
                    # Only bias reads when trust is "valid" (real evidence, not cold-start/stale).
                    # DORMANT. No production code feeds the forecast model, so trust is
                    # 0.0 (cold start) with Learning on AND off, 1-(1-raw)*0 = 1.0, i.e. no
                    # suppression, and the bias is never applied. The weather forecast has no
                    # effect on control; user-facing text says so. Removal is deferred (persisted
                    # model data, no safety impact: the result errs towards heating).
                    if _learning_mode_on and self._learning_shadow is not None:
                        learning_forecast_trust, learning_forecast_trust_status = (
                            self._learning_shadow.read_forecast_trust_safe())
                        if learning_forecast_trust_status == "valid":
                            learning_forecast_bias_c = self._learning_shadow.read_forecast_bias_safe()
                            learning_forecast_used = True
                    biased_suppression = 1.0 - (1.0 - raw_suppression) * learning_forecast_trust
                    # Bias correction: only when trust is sufficient and correction clears noise floor
                    if (learning_forecast_trust >= _FORECAST_BIAS_MIN_TRUST
                            and abs(learning_forecast_bias_c) >= _FORECAST_BIAS_MIN_APPLY_C):
                        _correction = max(-_FORECAST_BIAS_CORRECTION_MAX_C,
                                          min(_FORECAST_BIAS_CORRECTION_MAX_C, learning_forecast_bias_c))
                        raw_target = round(raw_target + _correction, 1)

                    if current_temp is not None:
                        delta = raw_target - current_temp
                        if delta >= FORECAST_DELTA_FULL_HEAT:
                            biased_suppression = 1.0
                        elif delta >= FORECAST_DELTA_BLEND:
                            blend = (delta - FORECAST_DELTA_BLEND) / (FORECAST_DELTA_FULL_HEAT - FORECAST_DELTA_BLEND)
                            biased_suppression = min(1.0, biased_suppression + blend * (1.0 - biased_suppression))

                    effective_target = round(
                        night_temp_cfg + biased_suppression * (raw_target - night_temp_cfg), 1
                    )

                    if current_temp is not None and biased_suppression < 0.95:
                        comfort_floor = round(current_temp - 0.5, 1)
                        if effective_target < comfort_floor:
                            _LOGGER.debug(
                                "ThermoSmart '%s': comfort floor applied (%.1f°C → %.1f°C)",
                                self.zone_name, effective_target, comfort_floor,
                            )
                            effective_target = comfort_floor

                    if biased_suppression < 0.95:
                        _LOGGER.debug(
                            "ThermoSmart '%s': forecast/weather correction active "
                            "raw_target=%.1f°C → effective=%.1f°C correction=%.1f°C suppression=%.0f%%",
                            self.zone_name, raw_target, effective_target,
                            effective_target - raw_target,
                            (1.0 - biased_suppression) * 100,
                        )

            else:
                effective_target = raw_target

            # Display: always show the configured base temperature (no offsets)
            adjusted_target = base_target
            override_active = False
        else:
            effective_target = None
            adjusted_target = None
            override_active = False

        if mode == HEATING_MODE_AUTO and not window_open and override is None:
            suppression_pct = round((1.0 - biased_suppression) * 100)
        else:
            suppression_pct = 0

        # Learning progress from real per-zone model updates (display value, 0.0–1.0).
        # Uses learning_progress_safe() so the value matches ThermoSmartConfidenceSensor.
        # Guarded: a learning failure must never become a heating failure -> neutral 0.0.
        learning_confidence = 0.0
        if self._learning_shadow is not None:
            try:
                _prog_pct, _ = self._learning_shadow.learning_progress_safe()
                learning_confidence = _prog_pct / 100.0
            except Exception:
                learning_confidence = 0.0

        return {
            "zone_name": self.zone_name,
            "mode": mode,
            "current_temp": current_temp,
            # Validated, UNsmoothed room signal for demand/overshoot/ext-temp sync.
            # None only when no valid sensor and no TRV fallback is available.
            "fast_room_temp": fast_temp,
            # True only when current_temp comes from an INDEPENDENT room sensor
            # (not the TRV current_temperature fallback). Calibration gates on this so a
            # TRV is never calibrated against its own sensor. Additive observability.
            "room_reference_available": _primary_room_temp is not None,
            # Room sensors ARE configured but none delivered a trusted reading
            # this cycle (unavailable / implausible / rejected). current_temp is then the
            # TRV's own fallback; Learning must not treat it as a room observation.
            "room_reference_state": self._room_reference_state,
            "room_reference_degraded": bool(
                [s for s in cfg.get("temp_sensors", []) if s]) and _primary_room_temp is None,
            "room_signal_discontinuity": _room_discontinuity,
            "window_open": window_open,
            "base_target": base_target,
            "weather_offset": weather_offset,
            "adjusted_target": adjusted_target,    # display value – no offsets
            "effective_target": effective_target,  # internal value – weather + suppression
            "override_active": override_active,
            "override_temp": override,
            "preheat_minutes": preheat_minutes,
            "preheat_active": preheat_active,
            "preheat_latched": preheat_latched,
            # What justifies the running preheat ("learned" | "deterministic").
            "preheat_source": (("learned" if self._preheat_latch_learned else "deterministic")
                               if preheat_active else None),
            "preheat_event_utc": _preheat_event_id if preheat_active else None,
            "preheat_status": preheat_status,
            # Additive, Preheat-ONLY conditioned-activation diagnostics for the
            # DecisionTrace (status/band/raw duration diff/applied bound). Distinct from the
            # published general HeatRate prediction/confidence; never replaces them. Empty
            # dict when Learning is off (deterministic baseline path).
            "preheat_conditioned": (
                self._learning_shadow.read_conditioned_preheat_diag()
                if (_learning_mode_on and self._learning_shadow is not None) else {}),
            # Onset delay and baseline for DecisionTrace (computed once above)
            "onset_delay_min": _onset_delay_min,
            "onset_delay_status": _onset_delay_status,
            "preheat_baseline_minutes": LearningShadowController.compute_deterministic_preheat_baseline(
                current_temp, comfort_temp)[0],
            "temperature_gap_c": ((comfort_temp - current_temp)
                                  if current_temp is not None else None),
            "forecast_suppression": suppression_pct,
            "forecast_trust": learning_forecast_trust,
            "forecast_bias_c": learning_forecast_bias_c,
            "forecast_used": learning_forecast_used,
            "forecast_trust_status": learning_forecast_trust_status,
            "learning_confidence": learning_confidence,
            "outdoor_temp": weather_data.get("temperature"),
            "forecast_high": weather_data.get("forecast_high"),
            "weather_condition": weather_data.get("condition"),
            "temp_slope": self._indoor_temp_slope,
            "temp_ema_1h": self._ema_1h,
        }

    # ── Sensor-Lesen ─────────────────────────────────────────────────

    def _read_raw_avg_sensor(self, sensor_ids: list[str]) -> float | None:
        """Raw average of available temperature sensors — no EMA smoothing, for display only.

        Filters out invalid states (unknown, unavailable, None) but does not
        apply EMA or spike detection. Used exclusively for _live_temp so that
        climate.current_temperature reflects the actual sensor reading instead
        of the EMA-smoothed value used by the control path. Each sensor's own
        unit_of_measurement is normalized to °C before averaging — a mix of
        °C and °F sensors is never averaged raw.
        """
        values = []
        seen: set[str] = set()
        for sid in sensor_ids:
            if not sid or sid in seen:
                continue
            seen.add(sid)
            state = self.hass.states.get(sid)
            if state and state.state not in ("unknown", "unavailable", "None"):
                c = to_internal_temperature_c(
                    self.hass, state.state, unit=state.attributes.get("unit_of_measurement"))
                if c is not None:
                    values.append(c)
        return round(sum(values) / len(values), 1) if values else None

    def _read_trv_avg_temp(self, climate_entity_ids: list[str]) -> float | None:
        """Average current_temperature from TRV entities — fallback when no external sensor.

        Reads the current_temperature attribute directly; no EMA, no spike filter.
        Used when temp_sensors is empty so TPI and the display cache have a valid value.
        External temp sensors always take priority — this method is only called as fallback.
        climate.current_temperature carries no unit attribute of its own — Home
        Assistant's climate platform already normalizes it to the HA system
        unit before it reaches state.attributes, so no explicit unit is passed
        here (to_internal_temperature_c falls back to the system unit).
        """
        values = []
        seen: set[str] = set()
        for eid in climate_entity_ids:
            if not eid or eid in seen:
                continue
            seen.add(eid)
            state = self.hass.states.get(eid)
            if state and state.state not in ("unknown", "unavailable"):
                if eid in self._external_supply:
                    # Regulating on the value we supplied, the TRV only repeats that value.
                    source = read_source(self.hass, self._auto_temp_source_map.get(eid))
                    if source is not None and source.is_external:
                        continue
                trv_t = state.attributes.get("current_temperature")
                c = to_internal_temperature_c(self.hass, trv_t)
                if c is None:
                    continue
                if not is_plausible_temperature_c(c, context=eid):
                    _LOGGER.debug(
                        "ThermoSmart '%s': TRV fallback %s implausible value discarded: %.1f°C",
                        self.zone_name, eid, c,
                    )
                    continue
                values.append(c)
        return round(sum(values) / len(values), 1) if values else None

    def _read_avg_sensor(self, sensor_ids: list[str], *, is_temperature: bool = False) -> float | None:
        """Durchschnitt über alle verfügbaren Sensoren – ignoriert Ausfälle automatisch.

        Used for both temperature and humidity sensors. ``is_temperature=True``
        normalizes each sensor's own unit_of_measurement to °C before EMA
        filtering — humidity (percent) is never unit-converted.
        """
        values = []
        seen: set[str] = set()
        for sid in sensor_ids:
            if not sid or sid in seen:
                continue
            seen.add(sid)
            state = self.hass.states.get(sid)
            if state and state.state not in ("unknown", "unavailable", "None"):
                try:
                    if is_temperature:
                        raw = to_internal_temperature_c(
                            self.hass, state.state,
                            unit=state.attributes.get("unit_of_measurement"))
                        if raw is None:
                            continue
                    else:
                        raw = finite_float(state.state)
                        if raw is None:
                            continue
                    ema, _fast = self._sensor_ema_step(
                        sid, raw, is_temperature=is_temperature, state=state)
                    filtered = ema
                    if filtered is not None:
                        values.append(filtered)
                except ValueError:
                    pass
        return round(sum(values) / len(values), 1) if values else None

    def _filter_sensor_value(
        self, sensor_id: str, raw: float, *, is_temperature: bool = True,
    ) -> float | None:
        """EMA-smoothed reading with spike rejection (scalar EMA value).

        Backward-compatible wrapper around :meth:`_sensor_ema_step`; returns ONLY
        the smoothed (EMA) value, preserving the historical signature and
        behaviour relied on by existing callers and unit tests. See
        :meth:`_sensor_ema_step` for the full plausibility/spike/EMA contract.
        """
        ema, _fast = self._sensor_ema_step(sensor_id, raw, is_temperature=is_temperature)
        return ema

    def _sensor_ema_step(
        self, sensor_id: str, raw: float, *, is_temperature: bool = True,
        state: Any = None, peer_ref: float | None = None,
    ) -> tuple[float | None, float | None]:
        """Shared sensor guard + EMA maintenance → ``(ema_value, fast_value)``.

        Exposes BOTH signals from a single, authoritative guard so the
        temperature EMA is advanced at most once per call:
          • ``ema_value``  — EMA-smoothed (trend/learning/slope; historical
            ``current_temp``).
          • ``fast_value`` — the validated (plausible, non-spike) raw reading,
            pre-EMA; used for time-critical demand, overshoot prevention and
            external-temperature synchronisation.

        Guard order is unchanged from the previous scalar implementation:
          1. plausibility (temperature only — ``is_temperature=False`` skips it so
             humidity/percent readings are never checked against a Celsius band);
             implausible → ``(None, None)`` and the EMA state is left untouched.
          2. first-seen → baseline set to ``raw`` → ``(raw, raw)``.
          3. spike vs current EMA (> ``NOISE_FILTER_SPIKE_THRESHOLD``) →
             ``(None, None)``, EMA left untouched.
          4. accepted → advance EMA; apply the fast-signal transient guard
             to the FAST value only (EMA untouched); return
             ``(round(ema, 1), round(fast_guarded, 1))``.
        """
        if is_temperature and not is_plausible_temperature_c(raw, context=sensor_id):
            count = self._sensor_noise_count.get(sensor_id, 0) + 1
            self._sensor_noise_count[sensor_id] = count
            if count == 1:
                _LOGGER.debug(
                    "ThermoSmart '%s': sensor %s implausible value discarded: %.1f°C",
                    self.zone_name, sensor_id, raw,
                )
            return None, None

        now = self._clock.now_utc()
        last_seen = self._sensor_last_seen_at.get(sensor_id)
        self._sensor_last_seen_at[sensor_id] = now
        if (
            sensor_id in self._sensor_ema and last_seen is not None
            and (now - last_seen).total_seconds() >= SENSOR_STALE_GAP_S
        ):
            # Missing for a long time: the old baseline is no longer trustworthy.
            self._sensor_ema.pop(sensor_id, None)
            self._sensor_candidate.pop(sensor_id, None)
            self._sensor_reseeded = True

        if sensor_id not in self._sensor_ema:
            self._seed_sensor(sensor_id, raw, is_temperature)
            return raw, raw

        ema = self._sensor_ema[sensor_id]
        if abs(raw - ema) > NOISE_FILTER_SPIKE_THRESHOLD:
            if self._sensor_recovery_ready(sensor_id, raw, state, now, peer_ref):
                self._seed_sensor(sensor_id, raw, is_temperature)
                self._sensor_reseeded = True
                _LOGGER.info(
                    "ThermoSmart '%s': sensor %s re-initialised at %.1f°C "
                    "(previous reference %.1f°C, consistent readings)",
                    self.zone_name, sensor_id, raw, ema,
                )
                return raw, raw
            count = self._sensor_noise_count.get(sensor_id, 0) + 1
            self._sensor_noise_count[sensor_id] = count
            if count == 1:
                _LOGGER.debug(
                    "ThermoSmart '%s': Sensor %s spike ignored %.1f°C (EMA=%.1f°C)",
                    self.zone_name, sensor_id, raw, ema,
                )
            return None, None

        self._sensor_noise_count[sensor_id] = 0
        self._sensor_candidate.pop(sensor_id, None)
        self._sensor_ema[sensor_id] = NOISE_FILTER_EMA_ALPHA * raw + (1 - NOISE_FILTER_EMA_ALPHA) * ema
        if is_temperature:
            minutes = (now - last_seen).total_seconds() / 60 if last_seen is not None else None
            alpha = window_step_weight(NOISE_FILTER_EMA_ALPHA, minutes)
            self._sensor_window_ema[sensor_id] = (
                alpha * raw + (1 - alpha) * self._sensor_window_ema.get(sensor_id, ema))
        fast_out = self._guard_fast_transient(sensor_id, raw) if is_temperature else raw
        return round(self._sensor_ema[sensor_id], 1), round(fast_out, 1)

    def _seed_sensor(self, sensor_id: str, raw: float, is_temperature: bool) -> None:
        """(Re-)initialise one sensor's filter baseline; other sensors are untouched."""
        self._sensor_ema[sensor_id] = raw
        self._sensor_window_ema[sensor_id] = raw
        self._sensor_noise_count[sensor_id] = 0
        self._sensor_candidate.pop(sensor_id, None)
        if is_temperature:
            self._sensor_fast_prev_raw[sensor_id] = raw
            self._sensor_fast_dip_pending[sensor_id] = False

    @staticmethod
    def _report_token(state: Any):
        """Identity of one sensor REPORT: HA's last_reported (changes on every report,
        even when the value is unchanged), else last_updated. None when unknown."""
        if state is None:
            return None
        for attr in ("last_reported", "last_updated"):
            token = getattr(state, attr, None)
            if isinstance(token, datetime):
                return token
        return None

    def _sensor_recovery_ready(
        self, sensor_id: str, raw: float, state: Any, now: datetime,
        peer_ref: float | None,
    ) -> bool:
        """Collect a rejected reading as evidence; True when the baseline may be re-seeded.

        Repeated coordinator reads of the SAME report count once. Readings that do not
        agree with the first candidate restart the evidence, so alternating or isolated
        values never accumulate. See SENSOR_RECOVERY_* in const.py.
        """
        cand = self._sensor_candidate.get(sensor_id)
        if cand is not None and abs(raw - cand["ref"]) > SENSOR_RECOVERY_SPREAD_C:
            cand = None
        if cand is None:
            cand = {"ref": raw, "tokens": [], "since": now}
            self._sensor_candidate[sensor_id] = cand
        token = self._report_token(state)
        if token is not None and token not in cand["tokens"]:
            cand["tokens"].append(token)
            del cand["tokens"][:-SENSOR_RECOVERY_MIN_REPORTS]
        if peer_ref is not None and abs(raw - peer_ref) > 2 * NOISE_FILTER_SPIKE_THRESHOLD:
            return False  # other sensors of the zone disagree: not mutually plausible
        if len(cand["tokens"]) >= SENSOR_RECOVERY_MIN_REPORTS:
            return True
        return (now - cand["since"]).total_seconds() >= SENSOR_RECOVERY_HOLD_S

    def _guard_fast_transient(self, sensor_id: str, raw: float) -> float:
        """Asymmetric transient guard for the FAST control signal.

        The fast signal carries only the ±``NOISE_FILTER_SPIKE_THRESHOLD`` (4°C)
        spike guard, which is tuned for the EMA and lets smaller isolated
        measurement errors through. An isolated DOWNWARD step larger than
        ``FAST_SIGNAL_DROP_GUARD_C`` would spuriously raise heating demand and
        write a too-low external temperature. Such a step is HELD at the previous
        reading for a single cycle; a second consecutive reading confirms a
        genuine change and is accepted (bounded one-cycle latency).

        Asymmetric by design: UPWARD excursions (which REDUCE heating / release
        boost) are never delayed, so no latency is added to necessary reductions.
        The EMA/trend/Learning signal is never touched — only the returned fast
        value is affected. ``_sensor_fast_prev_raw`` always stores the true raw
        reading so a sustained drop is detected (no further large step) and
        accepted on the next cycle.
        """
        prev = self._sensor_fast_prev_raw.get(sensor_id)
        pending = self._sensor_fast_dip_pending.get(sensor_id, False)
        if (
            prev is not None
            and (prev - raw) > FAST_SIGNAL_DROP_GUARD_C
            and not pending
        ):
            # Isolated large downward step, first occurrence → hold one cycle.
            self._sensor_fast_dip_pending[sensor_id] = True
            fast_out = prev
            _LOGGER.debug(
                "ThermoSmart '%s': Sensor %s fast-signal drop %.1f°C→%.1f°C held one"
                " cycle for confirmation (EMA unaffected)",
                self.zone_name, sensor_id, prev, raw,
            )
        else:
            # Upward move, small move, or already-confirmed drop → accept.
            self._sensor_fast_dip_pending[sensor_id] = False
            fast_out = raw
        self._sensor_fast_prev_raw[sensor_id] = raw
        return fast_out

    def _read_room_temps(self, sensor_ids: list[str]) -> tuple[float | None, float | None]:
        """Return ``(ema_avg, fast_avg)`` room temperature across valid sensors.

        dual-signal reader. BOTH signals pass through the exact same
        availability, plausibility and spike guards (:meth:`_sensor_ema_step`);
        the only difference is EMA smoothing:
          • ``ema_avg``  — smoothed; byte-for-byte equivalent to the previous
            ``_read_avg_sensor(..., is_temperature=True)`` result, so slope,
            trend and Learning input distributions are unchanged.
          • ``fast_avg`` — validated but UNsmoothed; for demand, overshoot
            prevention and external-temperature synchronisation.

        A sensor rejected by the guards (unavailable / implausible / spike)
        contributes to NEITHER average. Returns ``(None, None)`` when no valid
        sensor is available. This is the control path's single EMA-advancing
        temperature reader per cycle.
        """
        ema_vals: list[float] = []
        window_vals: list[float] = []
        fast_vals: list[float] = []
        sources: set[str] = set()
        seen: set[str] = set()
        readings: list[tuple[str, Any, float]] = []
        for sid in sensor_ids:
            if not sid or sid in seen:
                continue
            seen.add(sid)
            state = self.hass.states.get(sid)
            if not state or state.state in ("unknown", "unavailable", "None"):
                continue
            raw = to_internal_temperature_c(
                self.hass, state.state, unit=state.attributes.get("unit_of_measurement"))
            if raw is None:
                continue
            readings.append((sid, state, raw))
        for sid, state, raw in readings:
            # Baselines of the OTHER sensors, for the multi-sensor plausibility check.
            peers = [
                self._sensor_ema[o] for o, _s, _r in readings
                if o != sid and o in self._sensor_ema and o not in self._sensor_candidate
            ]
            peer_ref = sum(peers) / len(peers) if peers else None
            ema, fast = self._sensor_ema_step(
                sid, raw, is_temperature=True, state=state, peer_ref=peer_ref)
            if ema is not None:
                ema_vals.append(ema)
                window_vals.append(round(self._sensor_window_ema.get(sid, ema), 1))
                sources.add(sid)
            if fast is not None:
                fast_vals.append(fast)
        # A different set of sensors is a different measurement: the average can step
        # although the room did not change. A total outage is no step (nothing is read).
        self._room_sources_changed = bool(
            sources and self._room_sources and sources != self._room_sources)
        if sources:
            self._room_sources = frozenset(sources)
        ema_avg = round(sum(ema_vals) / len(ema_vals), 1) if ema_vals else None
        self._room_window_temp = (
            round(sum(window_vals) / len(window_vals), 1) if window_vals else None)
        fast_avg = round(sum(fast_vals) / len(fast_vals), 1) if fast_vals else None
        configured = any(sensor_ids)
        if ema_avg is not None:
            self._room_reference_state = "fresh"
        else:
            self._room_reference_state = "unavailable" if configured else "none"
        return ema_avg, fast_avg

    def _learning_hvac_action(self, cfg: dict, recommendation: dict) -> str | None:
        """What the TRVs report, for Learning only: "heating" if any TRV really may heat.

        A "heating" that contradicts the TRV's setpoint for a while counts as "idle". Display,
        control and the watchdogs use the report itself."""
        zone_action = None
        now = self._clock.now_utc()
        for entity_id in dict.fromkeys(e for e in cfg.get("climate_entities", []) if e):
            state = self.hass.states.get(entity_id)
            action = state.attributes.get("hvac_action") if state is not None else None
            if action == "heating" and self._heating_contradicts_setpoint(
                    entity_id, state, recommendation):
                since = self._false_heating_since.setdefault(entity_id, now)
                if since > now:                                  # the clock was set back
                    since = self._false_heating_since[entity_id] = now
                if (now - since).total_seconds() >= _FALSE_HEATING_AFTER_S:
                    action = "idle"
            else:
                self._false_heating_since.pop(entity_id, None)
            if action == "heating" or zone_action is None:
                zone_action = action
        return zone_action

    def _heating_contradicts_setpoint(self, entity_id: str, state, recommendation: dict) -> bool:
        """True only if nothing suggests that this TRV heats. Whatever is unknown speaks for heat.

        While ThermoSmart requests heat, a TRV with its own controller may heat although it is
        warmer than its setpoint (it sits at the radiator); the pause between two heat pulses
        requests none."""
        duty = finite_float(recommendation.get("tpi_duty_cycle"))
        target = finite_float(recommendation.get("effective_target"))
        sent = finite_float(recommendation.get("trv_setpoint"))
        pulse_pause = (recommendation.get("tpi_coef_source") == "adaptive_pulses"
                       and target is not None and sent is not None and sent < target)
        if duty is None or (duty > 0.0 and not pulse_pause):
            return False
        if self._direct_valve(entity_id) or str(state.attributes.get("preset_mode")).lower() == "boost":
            return False
        temperature = to_internal_temperature_c(self.hass, state.attributes.get("current_temperature"))
        setpoint = to_internal_temperature_c(self.hass, state.attributes.get("temperature"))
        if (temperature is None or setpoint is None
                or not is_plausible_temperature_c(temperature, context=entity_id)):
            return False
        written = self._last_written_setpoints.get(entity_id)
        highest = setpoint if written is None else max(setpoint, written)
        return highest <= temperature - _FALSE_HEATING_MARGIN_C + 1e-6

    def _count_cycle(self) -> None:
        """Count this cycle by what started it. Never affects the cycle."""
        trigger, self._next_cycle_trigger = self._next_cycle_trigger, None
        self._cycle_trigger = CYCLE_STARTUP if self.data is None else trigger or CYCLE_INTERVAL
        self._uncounted_cycles.append(self._cycle_trigger)
        self._store_cycle_counts()

    def _store_cycle_counts(self) -> None:
        """Hand the counted cycles to the daily data. The first one runs before it is attached."""
        try:
            while self._learning_shadow is not None and self._uncounted_cycles:
                self._learning_shadow.record_cycle_trigger_safe(self._uncounted_cycles.popleft())
        except Exception as err:
            _LOGGER.debug("ThermoSmart '%s': cycle not counted: %s", self.zone_name, err)

    def _decision_reason(self, recommendation: dict) -> str:
        """``_control_reason``, finer where the diagnostics need it."""
        reason = self._control_reason(recommendation)
        if reason in ("schedule", "presence"):
            if recommendation.get("effective_target") is None:
                return "no_target"
            if self._mode != HEATING_MODE_AUTO:
                return "selected_mode"
            if recommendation.get("preheat_active"):
                return "preheat"
        return reason

    def _note_decision(self, cfg: dict, recommendation: dict, stats: _DispatchStats | None) -> None:
        """Log of decisions for the diagnostics. Never affects the cycle.

        ``stats``: result of sending the setpoints, None where it is not known (summer)."""
        try:
            command = None
            if stats is not None:
                command = ("failed" if stats.targets_failed else "sent" if stats.targets_succeeded
                           else "unchanged" if stats.targets_held else "none")
            self._decision_log.add(
                self._clock.now_utc(), trigger=self._cycle_trigger,
                reason=self._decision_reason(recommendation),
                target=recommendation.get("effective_target"),
                room=room if (room := recommendation.get("fast_room_temp")) is not None
                else recommendation.get("current_temp"),
                setpoint=recommendation.get("trv_setpoint"),
                last_sent=[self._last_written_setpoints.get(e)
                           for e in cfg.get("climate_entities", []) if e],
                command=command,
                valve_pct=recommendation.get("tpi_duty_cycle")
                if self._active_control and recommendation.get("tpi_valve_direct") else None)
        except Exception as err:
            _LOGGER.debug("ThermoSmart '%s': decision not logged: %s", self.zone_name, err)

    def decision_snapshot(self) -> list[dict]:
        """The last decisions (diagnostics), the times in the time zone of Home Assistant."""
        return [{**e, "time": dt_util.as_local(e["time"]).isoformat(timespec="seconds")}
                for e in self._decision_log.snapshot()]

    def _note_comfort_start(self, cfg: dict, recommendation: dict) -> None:
        """Log of comfort starts for the diagnostics. Never affects the cycle."""
        try:
            event = self._next_comfort_event(cfg)
            self._comfort_start_log.observe(
                self._clock.now_utc(),
                event=None if event is None else event.astimezone(timezone.utc),
                applies=bool(self._active_control and cfg.get(CONF_SCHEDULE_ENABLED, True)
                             and recommendation.get("mode") == HEATING_MODE_AUTO
                             and not recommendation.get("is_summer")
                             and not recommendation.get("override_active")),
                target=cfg.get("comfort_temp", 21.0), goal=recommendation.get("effective_target"),
                room=None if recommendation.get("room_reference_degraded")
                else recommendation.get("fast_room_temp"),
                preheating=bool(recommendation.get("preheat_active")),
                planned_min=recommendation.get("preheat_minutes"),
                source=recommendation.get("preheat_source"),
                window_open=bool(recommendation.get("window_open")),
                heating_failure=self._heating_failure_pauses_learning)
        except Exception as err:
            _LOGGER.debug("ThermoSmart '%s': comfort start not logged: %s", self.zone_name, err)

    def _note_comfort_minutes(self, cfg: dict, recommendation: dict) -> None:
        """Minutes of the comfort period for the daily data. Never affects the cycle."""
        try:
            days = self._comfort_minutes.observe(
                self._clock.now_utc(),
                applies=bool(self._active_control
                             and recommendation.get("mode") == HEATING_MODE_AUTO
                             and not recommendation.get("is_summer")
                             and recommendation.get("override_temp") is None),
                target=cfg.get("comfort_temp", 21.0),
                room=None if recommendation.get("room_reference_degraded")
                else recommendation.get("fast_room_temp"),
                window_open=bool(recommendation.get("window_open")),
                in_comfort=lambda ts: schedule.current_schedule_period(
                    dt_util.as_local(ts), cfg).endswith("comfort"))
            if self._learning_shadow is not None:
                for day, minutes in days.items():
                    self._learning_shadow.record_comfort_minutes_safe(day, minutes)
        except Exception as err:
            _LOGGER.debug("ThermoSmart '%s': comfort minutes not logged: %s", self.zone_name, err)

    def _note_window_pause(self, cfg: dict, recommendation: dict) -> None:
        """Log of window pauses for the diagnostics. Never affects the cycle."""
        try:
            trigger = None
            if recommendation.get("window_open"):
                trigger = WINDOW_CONTACT if cfg.get("window_sensors") else WINDOW_TEMPERATURE_DROP
            self._window_pause_log.observe(self._clock.now_utc(), trigger)
            if self._learning_shadow is not None:
                for (day, kind), minutes in self._window_pause_log.take_minutes().items():
                    self._learning_shadow.record_window_pause_safe(day, kind, minutes)
        except Exception as err:
            _LOGGER.debug("ThermoSmart '%s': window pause not logged: %s", self.zone_name, err)

    def window_pause_snapshot(self) -> list[dict]:
        """The last window pauses (diagnostics), the times in the time zone of Home Assistant."""
        return [{**e, **{k: dt_util.as_local(e[k]).isoformat() for k in ("start", "end") if e[k]}}
                for e in self._window_pause_log.snapshot()]

    def comfort_start_snapshot(self) -> list[dict]:
        """The last comfort starts (diagnostics), the times in the time zone of Home Assistant."""
        return [{**e, **{k: dt_util.as_local(datetime.fromisoformat(e[k])).isoformat()
                         for k in ("comfort_start", "preheat_start", "reached") if e[k]}}
                for e in self._comfort_start_log.snapshot()]

    # ── Heizungsausfall-Erkennung ─────────────────────────────────────

    def _check_heating_failure(self, recommendation: dict) -> None:
        """Erkennt Heizungsausfall: TRV soll heizen, aber Raumtemperatur fällt.

        Bedingungen für Alarm:
          - Aktive Steuerung an (Beobachtungsmodus → kein Alarm, da ein externer Regler steuert)
          - TRV-Setpoint > aktuelle Temp + HEATING_FAILURE_CMD_DELTA (echter Heizbefehl)
          - Temperatur-Slope < –HEATING_FAILURE_SLOPE_THRESH (°C/min) für HEATING_FAILURE_DELAY_MIN
          - Kein offenes Fenster (das wäre erklärter Temperaturabfall)

        Alarm: Status, Attribute und Log-Warning (keine Benachrichtigung).
        Die Lernpause beginnt schon nach HEATING_FAILURE_LEARNING_PAUSE_MIN.
        Beides wird automatisch quittiert wenn Zieltemperatur erreicht ist.
        """
        if not self._active_control or self.maintenance_affects_room():
            self._heating_failure_since = None
            return

        trv_setpoint = recommendation.get("trv_setpoint")
        current_temp = recommendation.get("current_temp")
        target = recommendation.get("effective_target")   # use actual heating goal
        window_open = recommendation.get("window_open", False)

        if window_open or trv_setpoint is None or current_temp is None or target is None:
            self._heating_failure_since = None
            return

        is_heating_commanded = (trv_setpoint - current_temp) >= HEATING_FAILURE_CMD_DELTA
        slope = self._indoor_temp_slope

        if is_heating_commanded and (slope is None or slope < HEATING_FAILURE_SLOPE_THRESH):
            if self._heating_failure_since is None:
                self._heating_failure_since = self._clock.now_utc()
                _LOGGER.debug(
                    "ThermoSmart '%s': possible heating failure – "
                    "temperature falls despite heating demand (SP=%.1f°C, actual=%.1f°C, slope=%s°C/min)",
                    self.zone_name, trv_setpoint, current_temp,
                    f"{slope:.4f}" if slope is not None else "n/a",
                )

            elapsed_min = (self._clock.now_utc() - self._heating_failure_since).total_seconds() / 60
            if elapsed_min >= HEATING_FAILURE_LEARNING_PAUSE_MIN:
                self._heating_failure_pauses_learning = True
            if elapsed_min >= HEATING_FAILURE_DELAY_MIN and not self._heating_failure_notified:
                self._heating_failure_notified = True
                _LOGGER.warning(
                    "ThermoSmart '%s': HEATING FAILURE – SP=%.1f°C, actual=%.1f°C, "
                    "slope=%s°C/min, for %.0f min. Check the TRV or the heat source.",
                    self.zone_name, trv_setpoint, current_temp,
                    f"{slope:.4f}" if slope is not None else "n/a", elapsed_min,
                )
        else:
            self._heating_failure_since = None
            # Alarm und Lernpause quittieren sobald Zieltemperatur erreicht
            if current_temp >= target - 0.5:
                self._heating_failure_notified = False
                self._heating_failure_pauses_learning = False

    # ── TRV-Setpoint-Beobachtung ──────────────────────────────────────

    async def _async_observe_trv_setpoints(
        self, cfg: dict, recommendation: dict, weather_data: dict
    ) -> None:
        """No-op: existed solely to feed the removed legacy learning engine setpoint-efficiency
        learning, whose observations were never applied to control. Retained as
        an empty hook because the cycle and several tests still call it.
        """
        return
